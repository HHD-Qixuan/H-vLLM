// SPDX-License-Identifier: Apache-2.0
// Phase 7 Step 2: SM75 Tensor-Core W8A16 (per-row INT8)
// Draft-Only Linear + Fused PrunedDraftLMHead Inline TopK-16 Kernels.
//
// Strictly lossless to target model output (applied ONLY to DFlash2 draft model;
// target verification remains exact over full 248,320 NF12 vocab).
// Compiled with strict IEEE-754 (ZERO --use_fast_math).

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "hvllm_arch.cuh"

#include <algorithm>
#include <cfloat>
#include <cstdint>

namespace sm75_draft_quant {

__device__ __forceinline__ void mma_fp16_1688(
    float (&acc)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
      : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void st_global_cg_f32(float* ptr, float val) {
  asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ float ld_global_cg_f32(const float* ptr) {
  float val;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(val) : "l"(ptr) : "memory");
  return val;
}

__device__ __forceinline__ int32_t atom_acq_rel_add_s32(int32_t* ptr, int32_t v) {
  int32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old) : "l"(ptr), "r"(v) : "memory");
  return old;
}

// =============================================================================
// 1. Offline GPU Encoder (W8A16 per-row)
// =============================================================================

// W8A16 layout:
//   scales: [N] float32
//   packed: [N/16, K/32, 32] uint4 (stored as uint8 [N/16 * K/32 * 512])
//   Each 16x32 tile = 512 bytes = 32 lanes x 16 bytes (uint4):
//     u4.x = row g   atoms 0,1 (4 biased uint8 = q + 128)
//     u4.y = row g   atoms 2,3
//     u4.z = row g+8 atoms 0,1
//     u4.w = row g+8 atoms 2,3
__global__ void encode_w8_scales_kernel(
    const __half* __restrict__ w,
    float* __restrict__ scales,
    int N, int K) {
  const int row = blockIdx.x;
  if (row >= N) return;
  const __half* wp = w + static_cast<size_t>(row) * K;
  float mx = 0.0f;
  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    mx = fmaxf(mx, fabsf(__half2float(wp[k])));
  }
  #pragma unroll
  for (int s = 16; s >= 1; s >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s));
  __shared__ float s_mx[8];
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) s_mx[wid] = mx;
  __syncthreads();
  if (threadIdx.x == 0) {
    float gmx = 0.0f;
    for (int i = 0; i < (blockDim.x >> 5); ++i) gmx = fmaxf(gmx, s_mx[i]);
    scales[row] = fmaxf(gmx / 127.0f, 1e-8f);
  }
}

__global__ void encode_w8_pack_kernel(
    const __half* __restrict__ w,
    const float* __restrict__ scales,
    uint4* __restrict__ packed,
    int N, int K) {
  const int tn = blockIdx.y;
  const int tk = blockIdx.x;
  const int lane = threadIdx.x;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = tn * 16 + g;
  const int r1 = r0 + 8;
  const int k0 = tk * 32;
  const float inv0 = 1.0f / scales[r0];
  const float inv1 = 1.0f / scales[r1];

  auto pack4 = [&](int row, int kb, float inv_s) -> uint32_t {
    const __half* rp = w + static_cast<size_t>(row) * K + kb;
    uint32_t res = 0u;
    const int offs[4] = {2 * t, 2 * t + 1, 8 + 2 * t, 8 + 2 * t + 1};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float qf = rintf(__half2float(rp[offs[i]]) * inv_s);
      int qi = static_cast<int>(fminf(fmaxf(qf, -127.0f), 127.0f));
      uint32_t u = static_cast<uint32_t>(qi + 128);
      res |= (u << (i * 8));
    }
    return res;
  };

  uint4 out;
  out.x = pack4(r0, k0, inv0);
  out.y = pack4(r0, k0 + 16, inv0);
  out.z = pack4(r1, k0, inv1);
  out.w = pack4(r1, k0 + 16, inv1);
  const int kt_total = K >> 5;
  packed[(static_cast<size_t>(tn) * kt_total + tk) * 32 + lane] = out;
}

// =============================================================================
// 2. Register Dequantization Helper (exact IEEE-754 FP16, zero LUTs, zero SMEM)
// =============================================================================

__device__ __forceinline__ void dequant_w8_u32_to_2h2(
    uint32_t q4, uint32_t& h0_out, uint32_t& h1_out) {
  const __half2 c1152 = __halves2half2(__ushort_as_half(0x6480u), __ushort_as_half(0x6480u));
  const uint32_t raw0 = __byte_perm(q4, 0x00006464u, 0x5140u);
  const uint32_t raw1 = __byte_perm(q4, 0x00006464u, 0x5342u);
  const __half2 d0 = __hsub2(*reinterpret_cast<const __half2*>(&raw0), c1152);
  const __half2 d1 = __hsub2(*reinterpret_cast<const __half2*>(&raw1), c1152);
  h0_out = *reinterpret_cast<const uint32_t*>(&d0);
  h1_out = *reinterpret_cast<const uint32_t*>(&d1);
}

// =============================================================================
// 3. General Small-M Tensor Core Linear (W8A16, 1 <= M <= 32)
// =============================================================================

template <int Warps, int SplitK, int MGroups>
__global__ void __launch_bounds__(Warps * 32) draft_w8_linear_kernel(
    const __half* __restrict__ x,
    int M,
    const uint4* __restrict__ packed,
    const float* __restrict__ scales,
    const __half* __restrict__ bias,
    __half* __restrict__ y,
    int N, int K,
    float* __restrict__ ws,
    int32_t* __restrict__ td) {
  const int tn = blockIdx.x;
  const int sk = (SplitK > 1) ? blockIdx.y : 0;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_tiles = N >> 4;
  if (tn >= n_tiles) return;

  const int kt_total = K >> 5;
  const int chunk = (kt_total + SplitK - 1) / SplitK;
  const int k_begin = sk * chunk;
  const int k_end = min(kt_total, k_begin + chunk);

  float acc[MGroups][4]{};
  const uint4* tile_base = packed + static_cast<size_t>(tn) * kt_total * 32 + lane;

  const __half* x_rows[MGroups];
  #pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int tok = min(mg * 8 + g, M - 1);
    x_rows[mg] = x + static_cast<size_t>(tok) * K + 2 * t;
  }

  uint4 cur{};
  if (k_begin + warp < k_end) {
    cur = __ldcs(tile_base + static_cast<size_t>(k_begin + warp) * 32);
  }
  for (int kt = k_begin + warp; kt < k_end; kt += Warps) {
    uint4 nxt{};
    if (kt + Warps < k_end) {
      nxt = __ldcs(tile_base + static_cast<size_t>(kt + Warps) * 32);
    }
    uint32_t a0[4], a1[4];
    dequant_w8_u32_to_2h2(cur.x, a0[0], a0[1]);
    dequant_w8_u32_to_2h2(cur.y, a0[2], a0[3]);
    dequant_w8_u32_to_2h2(cur.z, a1[0], a1[1]);
    dequant_w8_u32_to_2h2(cur.w, a1[2], a1[3]);
    #pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int k_off = kt * 32 + atom * 8;
      #pragma unroll
      for (int mg = 0; mg < MGroups; ++mg) {
        const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(x_rows[mg] + k_off));
        mma_fp16_1688(acc[mg], a0[atom], a1[atom], b0);
      }
    }
    cur = nxt;
  }

  __shared__ float s_part[Warps][MGroups * 8][16];
  #pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    s_part[warp][mg * 8 + 2 * t][g] = acc[mg][0];
    s_part[warp][mg * 8 + 2 * t + 1][g] = acc[mg][1];
    s_part[warp][mg * 8 + 2 * t][g + 8] = acc[mg][2];
    s_part[warp][mg * 8 + 2 * t + 1][g + 8] = acc[mg][3];
  }
  __syncthreads();

  const int total_out = M * 16;
  const int col = tid & 15;  // invariant across idx += Warps * 32 (multiple of 16)
  const float sc_val = __ldg(scales + tn * 16 + col);
  float bias_val = 0.0f;
  if (bias != nullptr) {
    bias_val = __half2float(bias[tn * 16 + col]);
  }
  if constexpr (SplitK == 1) {
    for (int idx = tid; idx < total_out; idx += Warps * 32) {
      const int m_i = idx >> 4;
      float sum = s_part[0][m_i][col];
      #pragma unroll
      for (int w = 1; w < Warps; ++w) sum += s_part[w][m_i][col];
      sum = sum * sc_val + bias_val;
      y[static_cast<size_t>(m_i) * N + tn * 16 + col] = __float2half_rn(sum);
    }
  } else {
    const int tile_stride = M * 16;
    float* my_ws = ws + (static_cast<size_t>(tn) * SplitK + sk) * tile_stride;
    for (int idx = tid; idx < total_out; idx += Warps * 32) {
      const int m_i = idx >> 4;
      float sum = s_part[0][m_i][col];
      #pragma unroll
      for (int w = 1; w < Warps; ++w) sum += s_part[w][m_i][col];
      st_global_cg_f32(&my_ws[idx], sum);
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (tid == 0) {
      const int prev = atom_acq_rel_add_s32(td + tn, 1);
      s_last = (prev == SplitK - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;
    float* base_ws = ws + static_cast<size_t>(tn) * SplitK * tile_stride;
    for (int idx = tid; idx < total_out; idx += Warps * 32) {
      const int m_i = idx >> 4;
      float sum = 0.0f;
      #pragma unroll
      for (int s = 0; s < SplitK; ++s) {
        sum += ld_global_cg_f32(&base_ws[static_cast<size_t>(s) * tile_stride + idx]);
      }
      sum = sum * sc_val + bias_val;
      y[static_cast<size_t>(m_i) * N + tn * 16 + col] = __float2half_rn(sum);
    }
    __syncthreads();
    if (tid == 0) atomicExch(td + tn, 0);
  }
}

// =============================================================================
// 4. Fused PrunedDraftLMHead GEMM + Inline Per-CTA TopK-16 (ZERO logits HBM!)
//    Stage 1: dynamic num_ctas (2*SM, multiple of 4, <= 256) x 4 warps over N/16 tiles
//             Each CTA emits its exact top-16 (val, local_pos) per token M <= 8
//    Stage 2: M CTAs x 128 threads reduce num_ctas * 16 -> exact top-K
//             + local_d2t gather into (global_ids [M, K], vals [M, K] fp32)
// =============================================================================

__device__ __forceinline__ bool val_pos_better(float va, int32_t pa, float vb, int32_t pb) {
  if (va != vb) return va > vb;
  return pa < pb;
}

// Warp-parallel insert of up to 16 new candidates (in lanes 0..15) into a 16-entry top-k
// held in lanes 0..15 (`top_v`, `top_i`, sorted descending with `top_v` at lane 15 = min).
__device__ __forceinline__ void warp_merge_top16(
    float& top_v, int32_t& top_i, float cand_v, int32_t cand_i, int lane) {
  const float thresh = __shfl_sync(0xffffffffu, top_v, 15);
  const uint32_t hit_mask = __ballot_sync(0xffffffffu, (lane < 16) && (cand_v >= thresh));
  if (hit_mask == 0u) return;

  // Combine lanes 0..15 (current top-16) and lanes 16..31 (new 16 candidates) -> 32-lane bitonic sort!
  const float mv = __shfl_sync(0xffffffffu, cand_v, lane & 15);
  const int32_t mi = __shfl_sync(0xffffffffu, cand_i, lane & 15);
  float v = (lane < 16) ? top_v : mv;
  int32_t p = (lane < 16) ? top_i : mi;

  #pragma unroll
  for (int size = 2; size <= 32; size <<= 1) {
    const bool dir_asc = ((lane & size) != 0);
    #pragma unroll
    for (int stride = size >> 1; stride >= 1; stride >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, stride);
      const int32_t op = __shfl_xor_sync(0xffffffffu, p, stride);
      const bool is_hi = ((lane & stride) != 0);
      const bool ob = val_pos_better(ov, op, v, p);
      const bool want_better = (is_hi == dir_asc);
      if (want_better ? ob : !ob) {
        v = ov;
        p = op;
      }
    }
  }
  if (lane < 16) {
    top_v = v;
    top_i = p;
  }
}

template <int MGroups>
__global__ void __launch_bounds__(128) draft_w8_lmhead_topk16_stage1_kernel(
    const __half* __restrict__ x,        // [M, K]
    int M,
    const uint4* __restrict__ packed,
    const float* __restrict__ scales,
    float* __restrict__ cta_vals,        // [kLmhCtas, M, 16]
    int32_t* __restrict__ cta_pos,       // [kLmhCtas, M, 16]
    int N, int K) {
  const int cta = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_tiles = N >> 4;
  const int kt_total = K >> 5;

  __shared__ float s_batch[4][8][16];
  __shared__ int32_t s_tile_base[4];

  // Each warp owns 2 tokens per MGroup: m = mg * 8 + warp, mg * 8 + warp + 4
  float top_v[MGroups * 2];
  int32_t top_i[MGroups * 2];
  #pragma unroll
  for (int slot = 0; slot < MGroups * 2; ++slot) {
    top_v[slot] = -FLT_MAX;
    top_i[slot] = 0x7fffffff;
  }

  const __half* x_ptrs[MGroups];
  #pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int tok_x = min(mg * 8 + g, M - 1);
    x_ptrs[mg] = x + static_cast<size_t>(tok_x) * K + 2 * t;
  }

  const int wave_stride = gridDim.x * 4;
  for (int base_t = cta * 4; base_t < n_tiles; base_t += wave_stride) {
    const int tn = base_t + warp;
    if (lane == 0) s_tile_base[warp] = (tn < n_tiles) ? (tn * 16) : -1;
    float acc[MGroups][4]{};
    float sc0 = 1.0f, sc1 = 1.0f;
    if (tn < n_tiles) {
      const uint4* tile_base = packed + static_cast<size_t>(tn) * kt_total * 32 + lane;
      uint4 cur = __ldcs(tile_base);
      for (int kt = 0; kt < kt_total; ++kt) {
        uint4 nxt{};
        if (kt + 1 < kt_total) nxt = __ldcs(tile_base + static_cast<size_t>(kt + 1) * 32);
        uint32_t a0[4], a1[4];
        dequant_w8_u32_to_2h2(cur.x, a0[0], a0[1]);
        dequant_w8_u32_to_2h2(cur.y, a0[2], a0[3]);
        dequant_w8_u32_to_2h2(cur.z, a1[0], a1[1]);
        dequant_w8_u32_to_2h2(cur.w, a1[2], a1[3]);
        #pragma unroll
        for (int atom = 0; atom < 4; ++atom) {
          const int k_off = kt * 32 + atom * 8;
          #pragma unroll
          for (int mg = 0; mg < MGroups; ++mg) {
            const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(x_ptrs[mg] + k_off));
            mma_fp16_1688(acc[mg], a0[atom], a1[atom], b0);
          }
        }
        cur = nxt;
      }
      sc0 = __ldg(scales + tn * 16 + g);
      sc1 = __ldg(scales + tn * 16 + g + 8);
    }

    // Reuse 2 KiB s_batch one MGroup (8 tokens) at a time to merge top-16
    #pragma unroll
    for (int mg = 0; mg < MGroups; ++mg) {
      if (tn < n_tiles) {
        s_batch[warp][2 * t][g] = acc[mg][0] * sc0;
        s_batch[warp][2 * t + 1][g] = acc[mg][1] * sc0;
        s_batch[warp][2 * t][g + 8] = acc[mg][2] * sc1;
        s_batch[warp][2 * t + 1][g + 8] = acc[mg][3] * sc1;
      }
      __syncthreads();
      #pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int slot = mg * 2 + s;
        const int m_i = mg * 8 + warp + s * 4;
        if (m_i < M) {
          #pragma unroll
          for (int src_w = 0; src_w < 4; ++src_w) {
            const int row_base = s_tile_base[src_w];
            if (row_base >= 0) {
              const float cv = (lane < 16) ? s_batch[src_w][warp + s * 4][lane] : -FLT_MAX;
              const int32_t ci = (lane < 16) ? (row_base + lane) : 0x7fffffff;
              warp_merge_top16(top_v[slot], top_i[slot], cv, ci, lane);
            }
          }
        }
      }
      __syncthreads();
    }
  }

  // Write this CTA's top-16 for each token to workspace
  #pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    #pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int slot = mg * 2 + s;
      const int m_i = mg * 8 + warp + s * 4;
      if (m_i < M && lane < 16) {
        const size_t off = (static_cast<size_t>(cta) * M + m_i) * 16 + lane;
        cta_vals[off] = top_v[slot];
        cta_pos[off] = top_i[slot];
      }
    }
  }
}

__global__ void __launch_bounds__(128) draft_lmhead_topk16_stage2_kernel(
    const float* __restrict__ cta_vals,      // [num_ctas, M, 16]
    const int32_t* __restrict__ cta_pos,     // [num_ctas, M, 16]
    const int64_t* __restrict__ local_d2t,   // [N] or nullptr
    float* __restrict__ out_vals,            // [M, K_top]
    int64_t* __restrict__ out_ids,           // [M, K_top]
    int num_ctas, int M, int K_top) {
  const int m_i = blockIdx.x;
  if (m_i >= M) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // 4 warps each reduce num_ctas/4 CTAs -> 4 top-16 lists -> warp 0 merges 4 lists -> final top-K!
  float top_v = -FLT_MAX;
  int32_t top_i = 0x7fffffff;
  for (int cta = warp; cta < num_ctas; cta += 4) {
    const size_t off = (static_cast<size_t>(cta) * M + m_i) * 16;
    const float cv = (lane < 16) ? cta_vals[off + lane] : -FLT_MAX;
    const int32_t ci = (lane < 16) ? cta_pos[off + lane] : 0x7fffffff;
    warp_merge_top16(top_v, top_i, cv, ci, lane);
  }

  __shared__ float s_v[4][16];
  __shared__ int32_t s_i[4][16];
  if (lane < 16) {
    s_v[warp][lane] = top_v;
    s_i[warp][lane] = top_i;
  }
  __syncthreads();

  if (warp == 0) {
    for (int w = 1; w < 4; ++w) {
      const float cv = (lane < 16) ? s_v[w][lane] : -FLT_MAX;
      const int32_t ci = (lane < 16) ? s_i[w][lane] : 0x7fffffff;
      warp_merge_top16(top_v, top_i, cv, ci, lane);
    }
    if (lane < K_top) {
      out_vals[m_i * K_top + lane] = top_v;
      out_ids[m_i * K_top + lane] = (local_d2t != nullptr) ? local_d2t[top_i] : static_cast<int64_t>(top_i);
    }
  }
}

// =============================================================================
// 4b. Fast Dequant-to-Scratch Kernels (for M > 32 prefill cuBLAS path)
// =============================================================================

__global__ void decode_w8_into_kernel(
    const uint4* __restrict__ packed,
    const float* __restrict__ scales,
    __half* __restrict__ out_w,
    int N, int K) {
  const int tn = blockIdx.y;
  const int tk = blockIdx.x;
  const int lane = threadIdx.x;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int kt_total = K >> 5;
  const uint4 q = packed[(static_cast<size_t>(tn) * kt_total + tk) * 32 + lane];
  uint32_t a0[4], a1[4];
  dequant_w8_u32_to_2h2(q.x, a0[0], a0[1]);
  dequant_w8_u32_to_2h2(q.y, a0[2], a0[3]);
  dequant_w8_u32_to_2h2(q.z, a1[0], a1[1]);
  dequant_w8_u32_to_2h2(q.w, a1[2], a1[3]);
  const int r0 = tn * 16 + g;
  const int r1 = r0 + 8;
  const __half2 sc0 = __float2half2_rn(scales[r0]);
  const __half2 sc1 = __float2half2_rn(scales[r1]);
  #pragma unroll
  for (int a = 0; a < 4; ++a) {
    const int col = tk * 32 + a * 8 + 2 * t;
    *reinterpret_cast<__half2*>(out_w + static_cast<size_t>(r0) * K + col) =
        __hmul2(*reinterpret_cast<const __half2*>(&a0[a]), sc0);
    *reinterpret_cast<__half2*>(out_w + static_cast<size_t>(r1) * K + col) =
        __hmul2(*reinterpret_cast<const __half2*>(&a1[a]), sc1);
  }
}

// =============================================================================
// 5. PyTorch Bindings (W8A16 only)
// =============================================================================

std::tuple<torch::Tensor, torch::Tensor> encode_w8(torch::Tensor w) {
  const c10::cuda::CUDAGuard guard(w.device());
  TORCH_CHECK(w.is_cuda() && w.dtype() == torch::kFloat16 && w.dim() == 2 && w.is_contiguous());
  const int N = static_cast<int>(w.size(0));
  const int K = static_cast<int>(w.size(1));
  TORCH_CHECK((N % 16) == 0 && (K % 32) == 0);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  auto scales = torch::empty({N}, w.options().dtype(torch::kFloat32));
  auto packed = torch::empty({N / 16, K / 32, 32 * 16}, w.options().dtype(torch::kUInt8));
  encode_w8_scales_kernel<<<N, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(w.data_ptr<at::Half>()),
      scales.data_ptr<float>(), N, K);
  encode_w8_pack_kernel<<<dim3(K / 32, N / 16), 32, 0, stream>>>(
      reinterpret_cast<const __half*>(w.data_ptr<at::Half>()),
      scales.data_ptr<float>(),
      reinterpret_cast<uint4*>(packed.data_ptr<uint8_t>()), N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {packed, scales};
}

void w8_linear_sm75(
    torch::Tensor x, torch::Tensor packed, torch::Tensor scales,
    c10::optional<torch::Tensor> bias_opt, torch::Tensor y,
    int64_t N, int64_t K, int64_t warps, int64_t split_k,
    c10::optional<torch::Tensor> ws_opt, c10::optional<torch::Tensor> td_opt) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  TORCH_CHECK(M >= 1 && M <= 32);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const uint4* pp = reinterpret_cast<const uint4*>(packed.data_ptr<uint8_t>());
  const float* sp = scales.data_ptr<float>();
  const __half* bp = (bias_opt.has_value() && bias_opt->defined())
                         ? reinterpret_cast<const __half*>(bias_opt->data_ptr<at::Half>())
                         : nullptr;
  __half* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
  float* wsp = (ws_opt.has_value() && ws_opt->defined()) ? ws_opt->data_ptr<float>() : nullptr;
  int32_t* tdp = (td_opt.has_value() && td_opt->defined()) ? td_opt->data_ptr<int32_t>() : nullptr;
  const int n_tiles = static_cast<int>(N / 16);

#define DISP_LIN(W, SK, MG) \
  draft_w8_linear_kernel<W, SK, MG><<<dim3(n_tiles, SK), W * 32, 0, stream>>>( \
      xp, M, pp, sp, bp, yp, static_cast<int>(N), static_cast<int>(K), wsp, tdp)

  if (M <= 8) {
    if (split_k == 4) { DISP_LIN(4, 4, 1); }
    else if (split_k == 2) { DISP_LIN(4, 2, 1); }
    else if (warps == 2) { DISP_LIN(2, 1, 1); }
    else if (warps == 8) { DISP_LIN(8, 1, 1); }
    else { DISP_LIN(4, 1, 1); }
  } else if (M <= 16) {
    if (split_k == 2) { DISP_LIN(4, 2, 2); }
    else { DISP_LIN(4, 1, 2); }
  } else {
    DISP_LIN(4, 1, 4);
  }
#undef DISP_LIN
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<torch::Tensor, torch::Tensor> w8_lmhead_topk16(
    torch::Tensor x, torch::Tensor packed, torch::Tensor scales,
    c10::optional<torch::Tensor> local_d2t_opt,
    torch::Tensor ws_vals, torch::Tensor ws_pos,
    int64_t N, int64_t K, int64_t k_top) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  TORCH_CHECK(M >= 1 && M <= 32 && k_top >= 1 && k_top <= 16);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  auto out_vals = torch::empty({M, k_top}, x.options().dtype(torch::kFloat32));
  auto out_ids = torch::empty({M, k_top}, x.options().dtype(torch::kInt64));
  const int64_t* d2t_ptr = (local_d2t_opt.has_value() && local_d2t_opt->defined())
                               ? local_d2t_opt->data_ptr<int64_t>()
                               : nullptr;

  const int ws_cap = static_cast<int>(ws_vals.size(0));
  const int ws_m_cap = static_cast<int>(ws_vals.size(1));
  TORCH_CHECK(ws_m_cap >= M, "w8_lmhead_topk16 workspace M dim too small");
  const int target_ctas = hvllm::scaled_sm_ctas(2, 4, hvllm::kMaxGridCtas);
  const int num_ctas = (std::min(ws_cap, target_ctas) / 4) * 4;
  TORCH_CHECK(num_ctas >= 4, "w8_lmhead_topk16 workspace first dim must be >= 4");

  const auto* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const auto* pp = reinterpret_cast<const uint4*>(packed.data_ptr<uint8_t>());
  const float* sp = scales.data_ptr<float>();
  float* wvp = ws_vals.data_ptr<float>();
  int32_t* wpp = ws_pos.data_ptr<int32_t>();

  if (M <= 8) {
    draft_w8_lmhead_topk16_stage1_kernel<1><<<num_ctas, 128, 0, stream>>>(
        xp, M, pp, sp, wvp, wpp, static_cast<int>(N), static_cast<int>(K));
  } else if (M <= 16) {
    draft_w8_lmhead_topk16_stage1_kernel<2><<<num_ctas, 128, 0, stream>>>(
        xp, M, pp, sp, wvp, wpp, static_cast<int>(N), static_cast<int>(K));
  } else if (M <= 24) {
    draft_w8_lmhead_topk16_stage1_kernel<3><<<num_ctas, 128, 0, stream>>>(
        xp, M, pp, sp, wvp, wpp, static_cast<int>(N), static_cast<int>(K));
  } else {
    draft_w8_lmhead_topk16_stage1_kernel<4><<<num_ctas, 128, 0, stream>>>(
        xp, M, pp, sp, wvp, wpp, static_cast<int>(N), static_cast<int>(K));
  }

  draft_lmhead_topk16_stage2_kernel<<<M, 128, 0, stream>>>(
      ws_vals.data_ptr<float>(), ws_pos.data_ptr<int32_t>(),
      d2t_ptr, out_vals.data_ptr<float>(), out_ids.data_ptr<int64_t>(),
      num_ctas, M, static_cast<int>(k_top));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_vals, out_ids};
}

void decode_w8_into(torch::Tensor packed, torch::Tensor scales, torch::Tensor out_w) {
  const c10::cuda::CUDAGuard guard(out_w.device());
  const int N = static_cast<int>(out_w.size(0));
  const int K = static_cast<int>(out_w.size(1));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  decode_w8_into_kernel<<<dim3(K / 32, N / 16), 32, 0, stream>>>(
      reinterpret_cast<const uint4*>(packed.data_ptr<uint8_t>()),
      scales.data_ptr<float>(),
      reinterpret_cast<__half*>(out_w.data_ptr<at::Half>()), N, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace sm75_draft_quant

#include "draft_w8_medm_v2.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("encode_w8", &sm75_draft_quant::encode_w8);
  m.def("decode_w8_into", &sm75_draft_quant::decode_w8_into);
  m.def("w8_linear_sm75", &sm75_draft_quant::w8_linear_sm75);
  m.def("w8_lmhead_topk16", &sm75_draft_quant::w8_lmhead_topk16);
  m.def("w8_linear_medm_v2", &sm75_draft_quant::w8_linear_medm_v2);
  m.def("w8_lmhead_topk16_v2", &sm75_draft_quant::w8_lmhead_topk16_v2);
}
