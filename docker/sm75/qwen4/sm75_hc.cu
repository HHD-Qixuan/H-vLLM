// SPDX-License-Identifier: Apache-2.0
// Native SM75 (Turing / RTX 2080 Ti) Strictly-Lossless Fused FP16 Hyper-Connection Kernels (v3):
//   - M == 1      : Coalesced float4 SIMT FP32-accumulated kernels (zero pad, zero intermediate gate!)
//   - 2 <= M <= 32: Native SM75 Tensor Core mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32
//                   with 1-KERNEL deterministic last-block Split-K reduction (eliminates 4us 2nd launch!)

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace sm75_hc {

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

// ---------------------------------------------------------------------------
// 1A. M == 1 HC Down + SiLU (SIMT float4, 260 CTAs)
// ---------------------------------------------------------------------------
template <int Warps>
__global__ void __launch_bounds__(Warps * 32) hc_down_silu_m1_kernel(
    const __half* __restrict__ xn,
    const __half* __restrict__ w,
    __half* __restrict__ lowrank,
    __half* __restrict__ injection,
    int K,
    int rank,
    int hc_count,
    bool use_combine) {
  const int n = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int k_vec = K >> 3;

  const float4* w_row = reinterpret_cast<const float4*>(w + static_cast<size_t>(n) * K);
  const float4* x_row = reinterpret_cast<const float4*>(xn);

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
    const __half raw_h = __float2half_rn(sum);
    if (n < rank) {
      const float x_val = __half2float(raw_h) * (1.0f / static_cast<float>(hc_count));
      const float y_val = x_val / (1.0f + expf(-x_val));
      lowrank[n] = __float2half_rn(y_val);
    } else if (use_combine) {
      injection[n - rank] = raw_h;
    }
  }
}

// ---------------------------------------------------------------------------
// 1B. 2 <= M <= 32 HC Down + SiLU via SM75 Tensor Core mma.sync.m16n8k8
//     SINGLE-KERNEL deterministic last-block Split-K reduction!
//     tile_done[tile] MUST be initialized to 0 once before first call; last block resets it to 0.
// ---------------------------------------------------------------------------
template <int Warps, int MGroups, int SplitK>
__global__ void __launch_bounds__(Warps * 32) hc_down_silu_mma_1k_kernel(
    const __half* __restrict__ xn,
    const __half* __restrict__ w,
    __half* __restrict__ lowrank,
    __half* __restrict__ injection,
    float* __restrict__ workspace,  // [SplitK, M, grid_n * 16]
    int32_t* __restrict__ tile_done,  // [grid_n], initialized to 0
    int M,
    int K,
    int rank,
    int hc_count,
    int N_eff,
    bool use_combine) {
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
    x_ptrs[mg] = xn + static_cast<size_t>(tok) * K + 2 * t;
  }

  for (int kb = k64_begin + warp; kb < k64_end; kb += Warps) {
    const int k_base = kb << 6;
#pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
      const int lr = load_r_base + r_it * 4;
      const int gr = n0 + lr;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (gr < N_eff) {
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
        if (gn < N_eff) {
          float sum = red_at(0, lt, col);
#pragma unroll
          for (int w_i = 1; w_i < Warps; ++w_i) sum += red_at(w_i, lt, col);
          const int m_idx = mg * 8 + lt;
          if constexpr (SplitK == 1) {
            const __half raw_h = __float2half_rn(sum);
            if (gn < rank) {
              const float x_val = __half2float(raw_h) * (1.0f / static_cast<float>(hc_count));
              const float y_val = x_val / (1.0f + expf(-x_val));
              lowrank[static_cast<size_t>(m_idx) * rank + gn] = __float2half_rn(y_val);
            } else if (use_combine) {
              injection[static_cast<size_t>(m_idx) * hc_count + (gn - rank)] = raw_h;
            }
          } else {
            st_global_cg(&tile_ws[sk * tile_stride + m_idx * 16 + col], sum);
          }
        }
      }
    }
    if constexpr (MGroups > 1) __syncthreads();
  }

  if constexpr (SplitK > 1) {
    // CRITICAL SM75 coherence protocol:
    // 1. Every thread flushes its own st.global.cg writes to L2 (__threadfence).
    // 2. __syncthreads() ensures ALL warps in this CTA finished writing AND flushing
    //    before tid==0 signals completion via atomicAdd!
    __threadfence();
    __syncthreads();
    __shared__ bool is_last;
    if (tid == 0) {
      int prev = atomicAdd(&tile_done[tile], 1);
      is_last = (prev == SplitK - 1);
    }
    __syncthreads();

    if (is_last) {
      // Deterministic fixed-order reduction reading from L2 via ld.global.cg (bypasses stale L1!)
      for (int i = tid; i < M * 16; i += Warps * 32) {
        const int m_idx = i >> 4;
        const int col = i & 15;
        const int gn = n0 + col;
        if (gn < N_eff) {
          float sum = ld_global_cg(&tile_ws[0 * tile_stride + i]);
#pragma unroll
          for (int s_i = 1; s_i < SplitK; ++s_i) {
            sum += ld_global_cg(&tile_ws[s_i * tile_stride + i]);
          }
          const __half raw_h = __float2half_rn(sum);
          if (gn < rank) {
            const float x_val = __half2float(raw_h) * (1.0f / static_cast<float>(hc_count));
            const float y_val = x_val / (1.0f + expf(-x_val));
            lowrank[static_cast<size_t>(m_idx) * rank + gn] = __float2half_rn(y_val);
          } else if (use_combine) {
            injection[static_cast<size_t>(m_idx) * hc_count + (gn - rank)] = raw_h;
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        atomicExch(&tile_done[tile], 0);  // L2-coherent reset for next CUDA Graph replay!
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2A. M == 1 HC Up + Gate Mix
// ---------------------------------------------------------------------------
template <int Warps, int HC>
__global__ void __launch_bounds__(Warps * 32) hc_up_gate_mix_m1_k256_kernel(
    const __half* __restrict__ lowrank,
    const __half* __restrict__ xn,
    const __half* __restrict__ w_up,
    __half* __restrict__ out,
    int H) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int col = blockIdx.x * Warps + warp;

  __shared__ float4 s_lr[32];
  if (tid < 32) {
    s_lr[tid] = __ldg(reinterpret_cast<const float4*>(lowrank) + tid);
  }
  __syncthreads();
  if (col >= H) return;

  const float4 lr_v = s_lr[lane];
  float mix_acc = 0.0f;
#pragma unroll
  for (int s = 0; s < HC; ++s) {
    const int w_row_idx = s * H + col;
    const float4 wv = __ldg(reinterpret_cast<const float4*>(w_up + static_cast<size_t>(w_row_idx) * 256) + lane);
    float g = dot8_fp16_f32(lr_v, wv);
#pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) g += __shfl_xor_sync(0xffffffffu, g, sh);
    if (lane == 0) {
      const float g_f = __half2float(__float2half_rn(g));
      const float sig = 1.0f / (1.0f + expf(-g_f));
      mix_acc = __fmaf_rn(sig, __half2float(xn[w_row_idx]), mix_acc);
    }
  }
  if (lane == 0) {
    out[col] = __float2half_rn(mix_acc * (1.0f / static_cast<float>(HC)));
  }
}

// ---------------------------------------------------------------------------
// 2B. 2 <= M <= 32 HC Up + Gate Mix via SM75 Tensor Core mma.sync.m16n8k8!
// ---------------------------------------------------------------------------
template <int Warps, int MGroups, int HC>
__global__ void __launch_bounds__(Warps * 32) hc_up_gate_mix_mma_k256_kernel(
    const __half* __restrict__ lowrank,
    const __half* __restrict__ xn,
    const __half* __restrict__ w_up,
    __half* __restrict__ out,
    int M,
    int H) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int c0 = (blockIdx.x * Warps + warp) * 16;

  __shared__ __half sLR[MGroups * 8][256];
  const float4* lr_src = reinterpret_cast<const float4*>(lowrank);
  const int total_lr_vec = M * 32;
  for (int idx = tid; idx < total_lr_vec; idx += Warps * 32) {
    const int lm = idx >> 5;
    const int lv = idx & 31;
    *reinterpret_cast<float4*>(&sLR[lm][lv * 8]) = __ldg(lr_src + idx);
  }
  __shared__ __half sW[Warps][16][72];
  __syncthreads();

  if (c0 >= H) return;

  const int load_r_base = lane >> 3;
  const int load_c_vec = lane & 7;
  const int tok_lo_off = 2 * t;

  float mix_acc[MGroups][4]{};

#pragma unroll
  for (int s = 0; s < HC; ++s) {
    float gate_acc[MGroups][4]{};
    const int row_base = s * H + c0;

#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int k_base = kt * 64;
#pragma unroll
      for (int r_it = 0; r_it < 4; ++r_it) {
        const int lr = load_r_base + r_it * 4;
        const float4 v = __ldg(
            reinterpret_cast<const float4*>(w_up + static_cast<size_t>(row_base + lr) * 256 + k_base) + load_c_vec);
        *reinterpret_cast<float4*>(&sW[warp][lr][load_c_vec * 8]) = v;
      }
      __syncwarp();

#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int kc = ks * 8 + 2 * t;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sW[warp][g][kc]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sW[warp][g + 8][kc]);
        const int lr_col = k_base + kc;
#pragma unroll
        for (int mg = 0; mg < MGroups; ++mg) {
          const int tok_b = min(mg * 8 + g, M - 1);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sLR[tok_b][lr_col]);
          mma_fp16_1688(gate_acc[mg], a0, a1, b0);
        }
      }
      __syncwarp();
    }

    const int x_col0 = row_base + g;
    const int x_col1 = row_base + g + 8;
    const int stride_x = HC * H;
#pragma unroll
    for (int mg = 0; mg < MGroups; ++mg) {
      const int t0 = mg * 8 + tok_lo_off;
      const int t1 = t0 + 1;
      if (t0 < M) {
        const float g0 = __half2float(__float2half_rn(gate_acc[mg][0]));
        const float g2 = __half2float(__float2half_rn(gate_acc[mg][2]));
        mix_acc[mg][0] = __fmaf_rn(1.0f / (1.0f + expf(-g0)), __half2float(xn[static_cast<size_t>(t0) * stride_x + x_col0]), mix_acc[mg][0]);
        mix_acc[mg][2] = __fmaf_rn(1.0f / (1.0f + expf(-g2)), __half2float(xn[static_cast<size_t>(t0) * stride_x + x_col1]), mix_acc[mg][2]);
      }
      if (t1 < M) {
        const float g1 = __half2float(__float2half_rn(gate_acc[mg][1]));
        const float g3 = __half2float(__float2half_rn(gate_acc[mg][3]));
        mix_acc[mg][1] = __fmaf_rn(1.0f / (1.0f + expf(-g1)), __half2float(xn[static_cast<size_t>(t1) * stride_x + x_col0]), mix_acc[mg][1]);
        mix_acc[mg][3] = __fmaf_rn(1.0f / (1.0f + expf(-g3)), __half2float(xn[static_cast<size_t>(t1) * stride_x + x_col1]), mix_acc[mg][3]);
      }
    }
  }

  const float inv_hc = 1.0f / static_cast<float>(HC);
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int t0 = mg * 8 + tok_lo_off;
    const int t1 = t0 + 1;
    if (t0 < M) {
      out[static_cast<size_t>(t0) * H + c0 + g] = __float2half_rn(mix_acc[mg][0] * inv_hc);
      out[static_cast<size_t>(t0) * H + c0 + g + 8] = __float2half_rn(mix_acc[mg][2] * inv_hc);
    }
    if (t1 < M) {
      out[static_cast<size_t>(t1) * H + c0 + g] = __float2half_rn(mix_acc[mg][1] * inv_hc);
      out[static_cast<size_t>(t1) * H + c0 + g + 8] = __float2half_rn(mix_acc[mg][3] * inv_hc);
    }
  }
}

// ---------------------------------------------------------------------------
// 3. PyTorch Wrappers
// ---------------------------------------------------------------------------
std::pair<torch::Tensor, c10::optional<torch::Tensor>> hc_down_silu(
    torch::Tensor xn, torch::Tensor w, int64_t rank, int64_t hc_count, bool use_combine,
    int64_t warps, int64_t split_k, c10::optional<torch::Tensor> workspace,
    c10::optional<torch::Tensor> tile_done) {
  const c10::cuda::CUDAGuard device_guard(xn.device());
  const int M = static_cast<int>(xn.size(0));
  const int K = static_cast<int>(xn.size(1));
  const int N_eff = static_cast<int>(use_combine ? (rank + hc_count) : rank);
  auto lowrank = torch::empty({M, rank}, xn.options());
  c10::optional<torch::Tensor> injection = c10::nullopt;
  __half* inj_ptr = nullptr;
  if (use_combine) {
    auto inj = torch::empty({M, hc_count}, xn.options());
    inj_ptr = reinterpret_cast<__half*>(inj.data_ptr<at::Half>());
    injection = inj;
  }

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const __half* xp = reinterpret_cast<const __half*>(xn.data_ptr<at::Half>());
  const __half* wp = reinterpret_cast<const __half*>(w.data_ptr<at::Half>());
  __half* lp = reinterpret_cast<__half*>(lowrank.data_ptr<at::Half>());

  if (M == 1) {
    if (warps == 4) hc_down_silu_m1_kernel<4><<<N_eff, 128, 0, stream>>>(xp, wp, lp, inj_ptr, K, rank, hc_count, use_combine);
    else if (warps == 16) hc_down_silu_m1_kernel<16><<<N_eff, 512, 0, stream>>>(xp, wp, lp, inj_ptr, K, rank, hc_count, use_combine);
    else hc_down_silu_m1_kernel<8><<<N_eff, 256, 0, stream>>>(xp, wp, lp, inj_ptr, K, rank, hc_count, use_combine);
    return {lowrank, injection};
  }

  const int grid_n = (N_eff + 15) / 16;
  float* ws_ptr = (split_k > 1 && workspace.has_value()) ? workspace->data_ptr<float>() : nullptr;
  int32_t* td_ptr = (split_k > 1 && tile_done.has_value()) ? tile_done->data_ptr<int32_t>() : nullptr;

#define RUN_DOWN_MMA(W, MG, SK)                                                                          \
  hc_down_silu_mma_1k_kernel<W, MG, SK><<<dim3(grid_n, SK), W * 32, 0, stream>>>(                        \
      xp, wp, lp, inj_ptr, ws_ptr, td_ptr, M, K, rank, hc_count, N_eff, use_combine)

#define DISPATCH_SK(W, MG)      \
  if (split_k == 1) RUN_DOWN_MMA(W, MG, 1);      \
  else if (split_k == 2) RUN_DOWN_MMA(W, MG, 2); \
  else if (split_k == 4) RUN_DOWN_MMA(W, MG, 4); \
  else RUN_DOWN_MMA(W, MG, 8);

  if (M <= 8) {
    if (warps == 4) { DISPATCH_SK(4, 1); } else { DISPATCH_SK(8, 1); }
  } else if (M <= 16) {
    if (warps == 4) { DISPATCH_SK(4, 2); } else { DISPATCH_SK(8, 2); }
  } else if (M <= 32) {
    if (warps == 4) { DISPATCH_SK(4, 4); } else { DISPATCH_SK(8, 4); }
  } else {
    TORCH_CHECK(false, "hc_down_silu supports M <= 32");
  }
#undef DISPATCH_SK
#undef RUN_DOWN_MMA
  return {lowrank, injection};
}

torch::Tensor hc_up_gate_mix(
    torch::Tensor lowrank, torch::Tensor xn, torch::Tensor w_up, int64_t hc_count, int64_t warps) {
  const c10::cuda::CUDAGuard device_guard(xn.device());
  TORCH_CHECK(lowrank.size(1) == 256 && hc_count == 4);
  const int M = static_cast<int>(xn.size(0));
  const int H = static_cast<int>(xn.size(1) / hc_count);
  auto out = torch::empty({M, H}, xn.options());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const __half* lp = reinterpret_cast<const __half*>(lowrank.data_ptr<at::Half>());
  const __half* xp = reinterpret_cast<const __half*>(xn.data_ptr<at::Half>());
  const __half* wp = reinterpret_cast<const __half*>(w_up.data_ptr<at::Half>());
  __half* op = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  if (M == 1) {
    if (warps == 1) hc_up_gate_mix_m1_k256_kernel<1, 4><<<H, 32, 0, stream>>>(lp, xp, wp, op, H);
    else if (warps == 2) hc_up_gate_mix_m1_k256_kernel<2, 4><<<(H + 1) / 2, 64, 0, stream>>>(lp, xp, wp, op, H);
    else hc_up_gate_mix_m1_k256_kernel<4, 4><<<(H + 3) / 4, 128, 0, stream>>>(lp, xp, wp, op, H);
    return out;
  }

  const int tiles = H / 16;
#define RUN_UP_MMA(W, MG)                                                                                \
  hc_up_gate_mix_mma_k256_kernel<W, MG, 4><<<(tiles + W - 1) / W, W * 32, 0, stream>>>(                  \
      lp, xp, wp, op, M, H)

  if (M <= 8) {
    if (warps == 1) RUN_UP_MMA(1, 1);
    else if (warps == 2) RUN_UP_MMA(2, 1);
    else RUN_UP_MMA(4, 1);
  } else if (M <= 16) {
    if (warps == 1) RUN_UP_MMA(1, 2);
    else if (warps == 2) RUN_UP_MMA(2, 2);
    else RUN_UP_MMA(4, 2);
  } else if (M <= 32) {
    if (warps == 1) RUN_UP_MMA(1, 4);
    else if (warps == 2) RUN_UP_MMA(2, 4);
    else RUN_UP_MMA(4, 4);
  } else {
    TORCH_CHECK(false, "hc_up_gate_mix supports M <= 32");
  }
#undef RUN_UP_MMA
  return out;
}

}  // namespace sm75_hc

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hc_down_silu", &sm75_hc::hc_down_silu, "SM75 Fused FP16 HC Down + SiLU + Inject (v3 1-kernel Split-K)");
  m.def("hc_up_gate_mix", &sm75_hc::hc_up_gate_mix, "SM75 Fused FP16 HC Up + Gate Mix (v3 MMA)");
}
