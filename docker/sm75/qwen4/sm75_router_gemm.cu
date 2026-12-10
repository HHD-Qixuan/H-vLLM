// SPDX-License-Identifier: Apache-2.0
// Native SM75 (Turing / RTX 2080 Ti) Strictly-Lossless 1-Kernel FP16 MoE Router GEMM:
//   - Computes Y = X @ W^T where X is [M, K] FP16, W is [N, K] FP16 (K=2048, N=256, 1 <= M <= 32)
//   - M == 1      : 256 CTAs x 4 warps coalesced float4 SIMT (FP32 accumulate, exact __float2half_rn)
//   - 2 <= M <= 32: Native SM75 Tensor Core mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32
//                   with L2-coherent 1-kernel deterministic Split-K (st.global.cg + threadfence +
//                   syncthreads + ld.global.cg + atomicExch reset -> zero splitKreduce launch!)

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace sm75_router {

__device__ __forceinline__ float dot8_fp16_f32(const float4& a, const float4& b) {
  const __half2* ah = reinterpret_cast<const __half2*>(&a);
  const __half2* bh = reinterpret_cast<const __half2*>(&b);
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 af = __half22float2(ah[i]);
    const float2 bf = __half22float2(bh[i]);
    s = __fmaf_rn(af.x, bf.x, s);
    s = __fmaf_rn(af.y, bf.y, s);
  }
  return s;
}

__device__ __forceinline__ void st_global_cg(float* ptr, float val) {
  asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ float ld_global_cg(const float* ptr) {
  float val;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(val) : "l"(ptr) : "memory");
  return val;
}

__device__ __forceinline__ void mma_fp16_1688(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(b0));
}

template <int Warps>
__global__ void __launch_bounds__(Warps * 32) router_gemv_m1_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int K) {
  const int n = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int k_vec = K >> 3;

  const float4* w_row = reinterpret_cast<const float4*>(w + static_cast<size_t>(n) * K);
  const float4* x_row = reinterpret_cast<const float4*>(x);

  float acc = 0.0f;
  for (int kv = tid; kv < k_vec; kv += Warps * 32) {
    acc += dot8_fp16_f32(__ldg(x_row + kv), __ldg(w_row + kv));
  }
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, s);

  __shared__ float smem[Warps];
  if (lane == 0) smem[warp] = acc;
  __syncthreads();

  if (tid == 0) {
    float sum = smem[0];
#pragma unroll
    for (int w_i = 1; w_i < Warps; ++w_i) sum += smem[w_i];
    out[n] = __float2half_rn(sum);
  }
}

template <int Warps, int MGroups, int SplitK>
__global__ void __launch_bounds__(Warps * 32) router_gemm_mma_1k_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    float* __restrict__ workspace,  // [grid_n, SplitK, M, 16]
    int32_t* __restrict__ tile_done,
    int M,
    int N,
    int K) {
  const int tile = blockIdx.x;
  const int sk = blockIdx.y;
  const int n0 = tile * 16;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int total_k64 = K >> 6;
  const int sk_chunk = (total_k64 + SplitK - 1) / SplitK;
  const int k64_begin = sk * sk_chunk;
  const int k64_end = min(total_k64, k64_begin + sk_chunk);

  __shared__ __half sW[Warps][16][72];
  float acc[MGroups][4]{};

  const int load_r_base = lane >> 3;
  const int load_c_vec = lane & 7;

  const __half* x_ptrs[MGroups];
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int tok = min(mg * 8 + g, M - 1);
    x_ptrs[mg] = x + static_cast<size_t>(tok) * K + 2 * t;
  }

  for (int kb = k64_begin + warp; kb < k64_end; kb += Warps) {
    const int k_base = kb << 6;
#pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
      const int lr = load_r_base + r_it * 4;
      const int gr = n0 + lr;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gr < N) {
        v = __ldg(reinterpret_cast<const float4*>(w + static_cast<size_t>(gr) * K + k_base) + load_c_vec);
      }
      *reinterpret_cast<float4*>(&sW[warp][lr][load_c_vec * 8]) = v;
    }
    __syncwarp();

#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int kc = ks * 8 + 2 * t;
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sW[warp][g][kc]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sW[warp][g + 8][kc]);
      const int gx_off = k_base + ks * 8;
#pragma unroll
      for (int mg = 0; mg < MGroups; ++mg) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_ptrs[mg] + gx_off);
        mma_fp16_1688(acc[mg], a0, a1, b0);
      }
    }
    __syncwarp();
  }

  __syncthreads();
  float* red = reinterpret_cast<float*>(&sW[0][0][0]);
  auto red_at = [&](int w_i, int tok_i, int row_i) -> float& {
    return red[(w_i * 8 + tok_i) * 20 + row_i];
  };

  const int tok_in_g = 2 * t;
  const int tile_stride = M * 16;
  float* tile_ws = workspace + static_cast<size_t>(tile) * SplitK * tile_stride;

#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    red_at(warp, tok_in_g, g) = acc[mg][0];
    red_at(warp, tok_in_g + 1, g) = acc[mg][1];
    red_at(warp, tok_in_g, g + 8) = acc[mg][2];
    red_at(warp, tok_in_g + 1, g + 8) = acc[mg][3];
    __syncthreads();

    const int m_rem = min(8, M - mg * 8);
    if (m_rem > 0) {
      for (int i = tid; i < m_rem * 16; i += Warps * 32) {
        const int lt = i >> 4;
        const int col = i & 15;
        const int gn = n0 + col;
        if (gn < N) {
          float sum = red_at(0, lt, col);
#pragma unroll
          for (int w_i = 1; w_i < Warps; ++w_i) sum += red_at(w_i, lt, col);
          const int m_idx = mg * 8 + lt;
          if constexpr (SplitK == 1) {
            out[static_cast<size_t>(m_idx) * N + gn] = __float2half_rn(sum);
          } else {
            st_global_cg(&tile_ws[sk * tile_stride + m_idx * 16 + col], sum);
          }
        }
      }
    }
    if constexpr (MGroups > 1) __syncthreads();
  }

  if constexpr (SplitK > 1) {
    __threadfence();
    __syncthreads();
    __shared__ bool is_last;
    if (tid == 0) {
      int prev = atomicAdd(&tile_done[tile], 1);
      is_last = (prev == SplitK - 1);
    }
    __syncthreads();

    if (is_last) {
      for (int i = tid; i < M * 16; i += Warps * 32) {
        const int m_idx = i >> 4;
        const int col = i & 15;
        const int gn = n0 + col;
        if (gn < N) {
          float sum = ld_global_cg(&tile_ws[0 * tile_stride + i]);
#pragma unroll
          for (int s_i = 1; s_i < SplitK; ++s_i) {
            sum += ld_global_cg(&tile_ws[s_i * tile_stride + i]);
          }
          out[static_cast<size_t>(m_idx) * N + gn] = __float2half_rn(sum);
        }
      }
      __syncthreads();
      if (tid == 0) {
        atomicExch(&tile_done[tile], 0);
      }
    }
  }
}

torch::Tensor router_gemm(
    torch::Tensor x,
    torch::Tensor w,
    int64_t warps,
    int64_t split_k,
    c10::optional<torch::Tensor> workspace,
    c10::optional<torch::Tensor> tile_done) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(w.size(0));
  auto out = torch::empty({M, N}, x.options());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const __half* wp = reinterpret_cast<const __half*>(w.data_ptr<at::Half>());
  __half* op = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  if (M == 1) {
    if (warps == 8) router_gemv_m1_kernel<8><<<N, 256, 0, stream>>>(xp, wp, op, K);
    else router_gemv_m1_kernel<4><<<N, 128, 0, stream>>>(xp, wp, op, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }

  const int grid_n = (N + 15) / 16;
  float* ws_ptr = (split_k > 1 && workspace.has_value()) ? workspace->data_ptr<float>() : nullptr;
  int32_t* td_ptr = (split_k > 1 && tile_done.has_value()) ? tile_done->data_ptr<int32_t>() : nullptr;

#define RUN_R(W, MG, SK) \
  router_gemm_mma_1k_kernel<W, MG, SK><<<dim3(grid_n, SK), W * 32, 0, stream>>>(xp, wp, op, ws_ptr, td_ptr, M, N, K)

#define DISPATCH_SK(W, MG) \
  if (split_k == 1) RUN_R(W, MG, 1); \
  else if (split_k == 2) RUN_R(W, MG, 2); \
  else RUN_R(W, MG, 4);

  if (M <= 8) {
    if (warps == 4) { DISPATCH_SK(4, 1); } else { DISPATCH_SK(8, 1); }
  } else if (M <= 16) {
    if (warps == 4) { DISPATCH_SK(4, 2); } else { DISPATCH_SK(8, 2); }
  } else if (M <= 32) {
    if (warps == 4) { DISPATCH_SK(4, 4); } else { DISPATCH_SK(8, 4); }
  } else {
    TORCH_CHECK(false, "router_gemm supports M <= 32");
  }
#undef DISPATCH_SK
#undef RUN_R
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace sm75_router

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("router_gemm", &sm75_router::router_gemm, "SM75 1-kernel FP16 MoE Router GEMM (M<=32)");
}
