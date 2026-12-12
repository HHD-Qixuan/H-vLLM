// SPDX-License-Identifier: Apache-2.0
// Phase 9 Wave 3C-2: N-Split SMEM-Staged Draft W8A16 Linear + LMHead TopK-16 V2 (M=9..32)
// Upgrades over draft_w8_linear_kernel & draft_w8_lmhead_topk16_stage1_kernel:
//   - N-split 4 warps/CTA share a single 2.5 KB bank-conflict-free SMEM tile s_x[32][40]
//     (stride 40 halfs = 20 u32s -> 0-way bank conflict across all 32 lanes, 16B aligned).
//   - Replaces 16 scalar __ldg loads/warp/tile (which thrashed L1 at M=32) with 1 coalesced
//     128-bit uint4 load per thread (4x SMEM reuse across 4 n-tiles!).
//   - Supports SplitK = 1, 2, 4, 8 for N=2048 shapes (fc, down, o_proj, kv_ctx).
// Strictly IEEE-754 exact (zero --use_fast_math), 0-ULP bit-exact for SplitK=1.
#pragma once

namespace sm75_draft_quant {

// N-split 4-warp W8A16 GEMM (each warp owns 1 n-tile of 16 rows -> 64 rows/CTA)
template <int SplitK, int MGroups>
__global__ void __launch_bounds__(128) draft_w8_linear_medm_v2_kernel(
    const __half* __restrict__ x,
    int M,
    const uint4* __restrict__ packed,
    const float* __restrict__ scales,
    const __half* __restrict__ bias,
    __half* __restrict__ y,
    int N, int K,
    float* __restrict__ ws,
    int32_t* __restrict__ td) {
  constexpr int Warps = 4;
  constexpr int kMMax = MGroups * 8;
  const int cta_n = blockIdx.x;  // owns 4 n-tiles = 64 rows
  const int sk = (SplitK > 1) ? blockIdx.y : 0;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int n_tiles = N >> 4;
  const int tn = cta_n * Warps + warp;
  const bool valid_tn = (tn < n_tiles);

  const int kt_total = K >> 5;
  const int chunk = (kt_total + SplitK - 1) / SplitK;
  const int k_begin = sk * chunk;
  const int k_end = min(kt_total, k_begin + chunk);

  // 40 halfs = 80 bytes = 5*16B (16B aligned, 20 u32s -> gcd(5,8)=1 -> 0-way bank conflict!)
  __shared__ __align__(16) __half s_x[kMMax][40];

  float acc[MGroups][4]{};
  const uint4* tile_base = valid_tn ? (packed + static_cast<size_t>(tn) * kt_total * 32 + lane) : nullptr;

  uint4 cur{};
  if (valid_tn && k_begin < k_end) {
    cur = __ldcs(tile_base + static_cast<size_t>(k_begin) * 32);
  }

  // Load 1 uint4 (8 halfs) per thread per tile when kMMax == 32 (4 uint4s/row * 32 rows = 128 uint4s)
  const int ld_tok = tid >> 2;       // 0..31
  const int ld_c4 = tid & 3;         // 0..3 (x8 halfs = 0..24)
  const bool do_ld = (ld_tok < M);
  const uint4* x_ld_base = do_ld ? (reinterpret_cast<const uint4*>(x + static_cast<size_t>(ld_tok) * K) + ld_c4) : nullptr;

  for (int kt = k_begin; kt < k_end; ++kt) {
    if (do_ld) {
      reinterpret_cast<uint4*>(&s_x[ld_tok][0])[ld_c4] = __ldg(x_ld_base + static_cast<size_t>(kt) * 4);
    }
    __syncthreads();

    uint4 nxt{};
    if (valid_tn && kt + 1 < k_end) {
      nxt = __ldcs(tile_base + static_cast<size_t>(kt + 1) * 32);
    }
    if (valid_tn) {
      uint32_t a0[4], a1[4];
      dequant_w8_u32_to_2h2(cur.x, a0[0], a0[1]);
      dequant_w8_u32_to_2h2(cur.y, a0[2], a0[3]);
      dequant_w8_u32_to_2h2(cur.z, a1[0], a1[1]);
      dequant_w8_u32_to_2h2(cur.w, a1[2], a1[3]);
      #pragma unroll
      for (int atom = 0; atom < 4; ++atom) {
        const int c_off = atom * 8 + 2 * t;
        #pragma unroll
        for (int mg = 0; mg < MGroups; ++mg) {
          const int tok_x = min(mg * 8 + g, M - 1);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[tok_x][c_off]);
          mma_fp16_1688(acc[mg], a0[atom], a1[atom], b0);
        }
      }
    }
    cur = nxt;
    if (kt + 1 < k_end) __syncthreads();
  }

  if (!valid_tn && SplitK == 1) return;

  if constexpr (SplitK == 1) {
    const float sc0 = __ldg(scales + tn * 16 + g);
    const float sc1 = __ldg(scales + tn * 16 + g + 8);
    const float b0 = (bias != nullptr) ? __half2float(bias[tn * 16 + g]) : 0.0f;
    const float b1 = (bias != nullptr) ? __half2float(bias[tn * 16 + g + 8]) : 0.0f;
    __shared__ __align__(16) __half s_out[Warps][8][16];
    #pragma unroll
    for (int mg = 0; mg < MGroups; ++mg) {
      const int m_rem = min(8, M - mg * 8);
      if (m_rem <= 0) break;
      s_out[warp][2 * t][g] = __float2half_rn(acc[mg][0] * sc0 + b0);
      s_out[warp][2 * t + 1][g] = __float2half_rn(acc[mg][1] * sc0 + b0);
      s_out[warp][2 * t][g + 8] = __float2half_rn(acc[mg][2] * sc1 + b1);
      s_out[warp][2 * t + 1][g + 8] = __float2half_rn(acc[mg][3] * sc1 + b1);
      __syncwarp();
      if (lane < m_rem * 2) {
        const int m_i = lane >> 1;
        const int u2 = lane & 1;
        const uint4 v = reinterpret_cast<const uint4*>(&s_out[warp][m_i][0])[u2];
        reinterpret_cast<uint4*>(y + static_cast<size_t>(mg * 8 + m_i) * N + tn * 16)[u2] = v;
      }
      __syncwarp();
    }
  } else {
    // Workspace layout: [cta_n, SplitK, 4 (warps), M, 16] = cta_n * SplitK * M * 64
    const int cta_stride = M * 64;
    if (valid_tn) {
      float* my_ws = ws + (static_cast<size_t>(cta_n) * SplitK + sk) * cta_stride + static_cast<size_t>(warp) * M * 16;
      #pragma unroll
      for (int mg = 0; mg < MGroups; ++mg) {
        const int r0 = mg * 8 + 2 * t;
        const int r1 = r0 + 1;
        if (r0 < M) {
          st_global_cg_f32(my_ws + r0 * 16 + g, acc[mg][0]);
          st_global_cg_f32(my_ws + r0 * 16 + g + 8, acc[mg][2]);
        }
        if (r1 < M) {
          st_global_cg_f32(my_ws + r1 * 16 + g, acc[mg][1]);
          st_global_cg_f32(my_ws + r1 * 16 + g + 8, acc[mg][3]);
        }
      }
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (tid == 0) {
      const int prev = atom_acq_rel_add_s32(td + cta_n, 1);
      s_last = (prev == SplitK - 1) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;

    const int valid_cols = min(64, N - cta_n * 64);
    const float* base_ws = ws + static_cast<size_t>(cta_n) * SplitK * cta_stride;
    // 128 threads -> 2 rows of 64 cols per iteration
    for (int idx = tid; idx < M * 64; idx += 128) {
      const int m_i = idx >> 6;
      const int c64 = idx & 63;
      if (c64 < valid_cols) {
        const int w_i = c64 >> 4;
        const int c16 = c64 & 15;
        const int off_in_sk = w_i * M * 16 + m_i * 16 + c16;
        float sum = 0.0f;
        #pragma unroll
        for (int s = 0; s < SplitK; ++s) {
          sum += ld_global_cg_f32(base_ws + static_cast<size_t>(s) * cta_stride + off_in_sk);
        }
        const int global_col = cta_n * 64 + c64;
        const float sc = __ldg(scales + global_col);
        const float bv = (bias != nullptr) ? __half2float(bias[global_col]) : 0.0f;
        y[static_cast<size_t>(m_i) * N + global_col] = __float2half_rn(sum * sc + bv);
      }
    }
    __syncthreads();
    if (tid == 0) atomicExch(td + cta_n, 0);
  }
}

// SMEM-staged Draft LMHead TopK-16 Stage 1 (shares s_x[32][40] across all 4 warps -> 0 L1 thrash!)
template <int MGroups>
__global__ void __launch_bounds__(128) draft_w8_lmhead_topk16_stage1_v2_kernel(
    const __half* __restrict__ x,        // [M, K]
    int M,
    const uint4* __restrict__ packed,
    const float* __restrict__ scales,
    float* __restrict__ cta_vals,        // [kLmhCtas, M, 16]
    int32_t* __restrict__ cta_pos,       // [kLmhCtas, M, 16]
    int N, int K) {
  constexpr int kMMax = MGroups * 8;
  const int cta = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int n_tiles = N >> 4;
  const int kt_total = K >> 5;

  __shared__ __align__(16) __half s_x[kMMax][40];
  __shared__ float s_batch[4][8][16];
  __shared__ int32_t s_tile_base[4];

  float top_v[MGroups * 2];
  int32_t top_i[MGroups * 2];
  #pragma unroll
  for (int slot = 0; slot < MGroups * 2; ++slot) {
    top_v[slot] = -FLT_MAX;
    top_i[slot] = 0x7fffffff;
  }

  const int ld_tok = tid >> 2;
  const int ld_c4 = tid & 3;
  const bool do_ld = (ld_tok < M);
  const uint4* x_ld_base = do_ld ? (reinterpret_cast<const uint4*>(x + static_cast<size_t>(ld_tok) * K) + ld_c4) : nullptr;

  const int wave_stride = gridDim.x * 4;
  for (int base_t = cta * 4; base_t < n_tiles; base_t += wave_stride) {
    const int tn = base_t + warp;
    if (lane == 0) s_tile_base[warp] = (tn < n_tiles) ? (tn * 16) : -1;
    float acc[MGroups][4]{};
    float sc0 = 1.0f, sc1 = 1.0f;
    const bool valid_tn = (tn < n_tiles);
    const uint4* tile_base = valid_tn ? (packed + static_cast<size_t>(tn) * kt_total * 32 + lane) : nullptr;
    uint4 cur{};
    if (valid_tn) cur = __ldcs(tile_base);

    for (int kt = 0; kt < kt_total; ++kt) {
      if (do_ld) {
        reinterpret_cast<uint4*>(&s_x[ld_tok][0])[ld_c4] = __ldg(x_ld_base + static_cast<size_t>(kt) * 4);
      }
      __syncthreads();
      uint4 nxt{};
      if (valid_tn && kt + 1 < kt_total) nxt = __ldcs(tile_base + static_cast<size_t>(kt + 1) * 32);
      if (valid_tn) {
        uint32_t a0[4], a1[4];
        dequant_w8_u32_to_2h2(cur.x, a0[0], a0[1]);
        dequant_w8_u32_to_2h2(cur.y, a0[2], a0[3]);
        dequant_w8_u32_to_2h2(cur.z, a1[0], a1[1]);
        dequant_w8_u32_to_2h2(cur.w, a1[2], a1[3]);
        #pragma unroll
        for (int atom = 0; atom < 4; ++atom) {
          const int c_off = atom * 8 + 2 * t;
          #pragma unroll
          for (int mg = 0; mg < MGroups; ++mg) {
            const int tok_x = min(mg * 8 + g, M - 1);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[tok_x][c_off]);
            mma_fp16_1688(acc[mg], a0[atom], a1[atom], b0);
          }
        }
      }
      cur = nxt;
      __syncthreads();
    }
    if (valid_tn) {
      sc0 = __ldg(scales + tn * 16 + g);
      sc1 = __ldg(scales + tn * 16 + g + 8);
    }

    #pragma unroll
    for (int mg = 0; mg < MGroups; ++mg) {
      if (valid_tn) {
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

void w8_linear_medm_v2(
    torch::Tensor x, torch::Tensor packed, torch::Tensor scales,
    c10::optional<torch::Tensor> bias_opt, torch::Tensor y,
    int64_t N, int64_t K, int64_t split_k,
    c10::optional<torch::Tensor> ws_opt, c10::optional<torch::Tensor> td_opt) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  TORCH_CHECK(M >= 9 && M <= 32, "w8_linear_medm_v2 requires 9 <= M <= 32");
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
  const int n_ctas = static_cast<int>((N + 63) / 64);

#define DISP_V2(SK, MG) \
  draft_w8_linear_medm_v2_kernel<SK, MG><<<dim3(n_ctas, SK), 128, 0, stream>>>( \
      xp, M, pp, sp, bp, yp, static_cast<int>(N), static_cast<int>(K), wsp, tdp)

  auto disp_sk = [&](auto mg_tag) {
    constexpr int MG = decltype(mg_tag)::value;
    if (split_k == 8) { DISP_V2(8, MG); }
    else if (split_k == 4) { DISP_V2(4, MG); }
    else if (split_k == 2) { DISP_V2(2, MG); }
    else { DISP_V2(1, MG); }
  };
  if (M <= 16) disp_sk(std::integral_constant<int, 2>{});
  else if (M <= 24) disp_sk(std::integral_constant<int, 3>{});
  else disp_sk(std::integral_constant<int, 4>{});
#undef DISP_V2
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<torch::Tensor, torch::Tensor> w8_lmhead_topk16_v2(
    torch::Tensor x, torch::Tensor packed, torch::Tensor scales,
    c10::optional<torch::Tensor> local_d2t_opt,
    torch::Tensor ws_vals, torch::Tensor ws_pos,
    int64_t N, int64_t K, int64_t k_top) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int M = static_cast<int>(x.size(0));
  TORCH_CHECK(M >= 9 && M <= 32 && k_top >= 1 && k_top <= 16);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  auto out_vals = torch::empty({M, k_top}, x.options().dtype(torch::kFloat32));
  auto out_ids = torch::empty({M, k_top}, x.options().dtype(torch::kInt64));
  const int64_t* d2t_ptr = (local_d2t_opt.has_value() && local_d2t_opt->defined())
                               ? local_d2t_opt->data_ptr<int64_t>()
                               : nullptr;

  const int ws_cap = static_cast<int>(ws_vals.size(0));
  const int ws_m_cap = static_cast<int>(ws_vals.size(1));
  TORCH_CHECK(ws_m_cap >= M, "w8_lmhead_topk16_v2 workspace M dim too small");
  const int target_ctas = hvllm::scaled_sm_ctas(2, 4, hvllm::kMaxGridCtas);
  const int num_ctas = (std::min(ws_cap, target_ctas) / 4) * 4;
  TORCH_CHECK(num_ctas >= 4);

  const auto* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const auto* pp = reinterpret_cast<const uint4*>(packed.data_ptr<uint8_t>());
  const float* sp = scales.data_ptr<float>();
  float* wvp = ws_vals.data_ptr<float>();
  int32_t* wpp = ws_pos.data_ptr<int32_t>();

  if (M <= 16) {
    draft_w8_lmhead_topk16_stage1_v2_kernel<2><<<num_ctas, 128, 0, stream>>>(
        xp, M, pp, sp, wvp, wpp, static_cast<int>(N), static_cast<int>(K));
  } else if (M <= 24) {
    draft_w8_lmhead_topk16_stage1_v2_kernel<3><<<num_ctas, 128, 0, stream>>>(
        xp, M, pp, sp, wvp, wpp, static_cast<int>(N), static_cast<int>(K));
  } else {
    draft_w8_lmhead_topk16_stage1_v2_kernel<4><<<num_ctas, 128, 0, stream>>>(
        xp, M, pp, sp, wvp, wpp, static_cast<int>(N), static_cast<int>(K));
  }

  draft_lmhead_topk16_stage2_kernel<<<M, 128, 0, stream>>>(
      ws_vals.data_ptr<float>(), ws_pos.data_ptr<int32_t>(),
      d2t_ptr, out_vals.data_ptr<float>(), out_ids.data_ptr<int64_t>(),
      num_ctas, M, static_cast<int>(k_top));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_vals, out_ids};
}

}  // namespace sm75_draft_quant
