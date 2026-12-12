// SPDX-License-Identifier: Apache-2.0
// Phase 5 Track 3: Single-Kernel 68-CTA Persistent M=1 Fused HyperConnection + TP2 NVLink IPC
// Fuses all 3 sublayer HC stages into ONE 68-CTA x 256-thread (8-warp) kernel:
//   Phase 1: 4-CTA parallel Combine + GroupedGemmaRMSNorm (overlapped with w_down __ldcs prefetch on CTAs 4..67)
//   Phase 2: 68-CTA 16-row contiguous super-atom MMA HC_Down + SiLU + coalesced 16B NVLink push (NO __threadfence)
//   Phase 3: 64-CTA 8-warp (2 warps/stream) parallel-prefetch MMA HC_Up + Sigmoid Gate Mix + 16B NVLink AllGather
// Strictly NO --use_fast_math. 0-ULP bit-exact to Phase 4 3-kernel baseline.
// Uses dedicated M=1 5 KB IPC slots (zero interaction with M>1 HC IPC buffers).

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include "hvllm_arch.cuh"
#include "hvllm_doorbell.cuh"
#include <cstdint>

namespace sm75_hc_fused {

constexpr int kSuperAtomBytes = 1536;
constexpr int kPlaneBytes = 512;

struct Group {
  uint32_t meta;
  uint32_t lo0;
  uint32_t lo1;
};

__device__ __forceinline__ void decode_fp16_bulk(const Group& g, uint32_t base_x4, uint32_t (&r)[4]) {
  const uint32_t m = g.meta;
  const uint32_t a = ((m & 0x08080808u) << 1) | ((m & 0x07070707u) + base_x4);
  const uint32_t b = ((m & 0x80808080u) >> 3) | (((m >> 4) & 0x07070707u) + base_x4);
  const uint32_t p0 = __byte_perm(a, b, 0x5140);
  const uint32_t p1 = __byte_perm(a, b, 0x7362);
  r[0] = __byte_perm(g.lo0, p0, 0x5140) << 3;
  r[1] = __byte_perm(g.lo0, p0, 0x7362) << 3;
  r[2] = __byte_perm(g.lo1, p1, 0x5140) << 3;
  r[3] = __byte_perm(g.lo1, p1, 0x7362) << 3;
}

__device__ __forceinline__ void decode_fp16_fragments_4(
    const uint4 (&p)[3], uint32_t base_x4, const uint4* __restrict__ escapes, uint32_t (&a)[4][4]) {
  const Group groups[4] = {
      {p[0].x, p[1].x, p[1].y},
      {p[0].y, p[1].z, p[1].w},
      {p[0].z, p[2].x, p[2].y},
      {p[0].w, p[2].z, p[2].w},
  };
#pragma unroll
  for (int j = 0; j < 4; ++j) decode_fp16_bulk(groups[j], base_x4, a[j]);
  if (__builtin_expect((p[0].x == 0u) | (p[0].y == 0u) | (p[0].z == 0u) | (p[0].w == 0u), 0)) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (groups[j].meta == 0u) {
        const uint4 v = __ldg(escapes + groups[j].lo0);
        a[j][0] = v.x;
        a[j][1] = v.y;
        a[j][2] = v.z;
        a[j][3] = v.w;
      }
    }
  }
}

__device__ __forceinline__ void mma_fp16_1688(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ uint32_t clear_pos_zero_u16x2(uint32_t v) {
  uint32_t lo = v & 0xFFFFu;
  uint32_t hi = v & 0xFFFF0000u;
  lo = (lo == 0u) ? 0x8000u : lo;
  hi = (hi == 0u) ? 0x80000000u : hi;
  return lo | hi;
}

__device__ __forceinline__ uint4 clear_pos_zero_u4(uint4 v) {
  v.x = clear_pos_zero_u16x2(v.x);
  v.y = clear_pos_zero_u16x2(v.y);
  v.z = clear_pos_zero_u16x2(v.z);
  v.w = clear_pos_zero_u16x2(v.w);
  return v;
}

__device__ __forceinline__ bool has_pos_zero_u16x2(uint32_t v) {
  return ((v & 0xFFFFu) == 0u) || ((v & 0xFFFF0000u) == 0u);
}

__device__ __forceinline__ bool has_pos_zero_u4(uint4 v) {
  return has_pos_zero_u16x2(v.x) || has_pos_zero_u16x2(v.y) ||
         has_pos_zero_u16x2(v.z) || has_pos_zero_u16x2(v.w);
}

__device__ __forceinline__ uint4 ld_vol_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_vol_u4(uint4* ptr, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};"
               :: "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr));
}

__device__ __forceinline__ void st_cg_u4(uint4* ptr, uint4 v) {
  asm volatile("st.global.cg.v4.u32 [%4], {%0, %1, %2, %3};"
               :: "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr) : "memory");
}

__device__ __forceinline__ uint4 ld_cg_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t ld_acq_u32(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t atom_rel_add_u32(uint32_t* ptr, uint32_t v) {
  uint32_t old;
  asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(v) : "memory");
  return old;
}

__device__ __forceinline__ int32_t atom_acq_rel_add_s32(int32_t* ptr, int32_t v) {
  int32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(v) : "memory");
  return old;
}

// =============================================================================
// Single-Kernel 68-CTA x 256-thread (8-warp) Fused M=1 HC-TP2
//   HAS_COMBINE    : true -> combine prev_out (+ prepush NVLink AllReduce) into residual
//                    false -> mix-only (GroupedGemmaRMSNorm on residual directly)
//   HAS_INJ        : true -> scale block_output by 2*sigmoid(prev_inj*0.25)
//   USE_COMBINE_OUT: true -> compute 4 injection logits on CTAs 64..67
//                    false -> final hyper_connection_mixer (CTAs 64..67 advance seq & exit)
// =============================================================================
template <bool HAS_COMBINE, bool HAS_INJ, bool USE_COMBINE_OUT>
__global__ void __launch_bounds__(256) fused_hc_tp2_m1_1k_kernel(
    const __half* __restrict__ prev_out,     // [1, 2048] or nullptr
    const __half* __restrict__ residual,     // [1, 8192]
    const __half* __restrict__ prev_inj,     // [1, 4] or nullptr
    const __half* __restrict__ norm_w,       // [8192]
    __half* __restrict__ out_residual,       // [1, 8192] (unused if !HAS_COMBINE)
    __half* __restrict__ xn_scratch,         // [1, 8192] (L2-hot!)
    const uint8_t* __restrict__ wd_packed,
    const uint4* __restrict__ wd_escapes,
    uint32_t wd_base_x4,
    const uint8_t* __restrict__ wu_packed,
    const uint4* __restrict__ wu_escapes,
    uint32_t wu_base_x4,
    __half* __restrict__ out_block_in,       // [1, 2048]
    __half* __restrict__ out_inj,            // [1, 4] or nullptr
    __half* __restrict__ lr_local_buf,       // [128] L2-hot scratch
    float* __restrict__ ws_down,             // [9, 8, 16] = 1152 floats
    int32_t* __restrict__ td_down,           // [9]
    uint32_t* __restrict__ d_sync,           // [4]: [0]=xn_ready, [1]=lr_ready, [2]=td_pp
    uint4* __restrict__ local_prepush_u4,    // [4][256] or nullptr
    uint4* __restrict__ m1_peer_lr_u4,       // [4][16] dedicated M=1 IPC
    uint4* __restrict__ m1_local_lr_u4,      // [4][16] dedicated M=1 IPC
    uint4* __restrict__ m1_peer_out_u4,      // [2][128] dedicated M=1 IPC
    uint4* __restrict__ m1_local_out_u4,     // [2][128] dedicated M=1 IPC
    uint32_t* __restrict__ d_pp_seq,         // [1] shared with prepush writers & ipc_allreduce_hc
    uint32_t* __restrict__ d_m1_hc_seq,      // [68] dedicated per-CTA M=1 monotonic seq
    int tp_rank,
    float eps) {
  constexpr int kKB = 128;  // K=8192 / 64
  constexpr int Warps = 8;
  const int bx = blockIdx.x;  // 0..67
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const uint32_t seq = d_m1_hc_seq[bx];
  const bool is_inj = (bx >= 64);

  if constexpr (!USE_COMBINE_OUT) {
    if (is_inj) {
      if (tid == 0) d_m1_hc_seq[bx] = seq + 1U;
      return;
    }
  }

  // -------------------------------------------------------------------------
  // PHASE 1: CTAs 0..3 do Combine (+ prepush AllReduce) + GroupedGemmaRMSNorm
  //          CTAs 4..67 IMMEDIATELY prefetch first w_down super-atom via __ldcs!
  // -------------------------------------------------------------------------
  const int lt = is_inj ? 8 : (bx >> 3);
  const int sk = is_inj ? (bx - 64) : (bx & 7);
  const int split_k = is_inj ? 4 : 8;
  const int wt = is_inj ? 16 : (tp_rank * 8 + lt);
  const int chunk = is_inj ? 32 : 16;
  const int k_begin = sk * chunk;
  const uint8_t* wd_first =
      wd_packed + (static_cast<size_t>(wt) * kKB + k_begin + warp) * kSuperAtomBytes + lane * 16;

  uint4 wd_p0[3];
  if (bx >= 4) {
    wd_p0[0] = __ldcs(reinterpret_cast<const uint4*>(wd_first));
    wd_p0[1] = __ldcs(reinterpret_cast<const uint4*>(wd_first + kPlaneBytes));
    wd_p0[2] = __ldcs(reinterpret_cast<const uint4*>(wd_first + 2 * kPlaneBytes));
  }

  __shared__ float s_norm[8];
  __shared__ float s_rrms;
  __shared__ int s_last_pp;

  if (bx < 4) {
    const uint4 res_u4 = reinterpret_cast<const uint4*>(residual)[static_cast<size_t>(bx) * 256 + tid];
    const uint4 nw_u4 = __ldg(reinterpret_cast<const uint4*>(norm_w) + static_cast<size_t>(bx) * 256 + tid);
    uint4 out_u4;
    float sq = 0.0f;

    if constexpr (HAS_COMBINE) {
      const uint32_t pp_seq = d_pp_seq[0];
      const uint4* pp_slot = local_prepush_u4 + static_cast<size_t>(pp_seq & 3U) * 256;
      const uint4 xl_u4 = reinterpret_cast<const uint4*>(prev_out)[tid];
      const float isc = HAS_INJ
          ? (2.0f / (1.0f + expf(-__half2float(prev_inj[bx]) * 0.25f)))
          : 1.0f;

      uint4 xr_u4;
      uint64_t spin_pp = 0ULL;
      while (true) {
        xr_u4 = ld_vol_u4(pp_slot + tid);
        if (!has_pos_zero_u4(xr_u4) || ++spin_pp >= hvllm::kDefaultSpinLimit) break;
      }
      __syncthreads();
      // Last of the 4 Phase-1 CTAs clears local_prepush[pp_seq & 3] inline and advances d_pp_seq[0]
      // -> 100% race-free and 100% compatible with ipc_allreduce_hc_combine_prepushed at Layer 1 PLE!
      if (tid == 0) {
        const int prev_pp = atom_acq_rel_add_s32(reinterpret_cast<int32_t*>(&d_sync[2]), 1);
        s_last_pp = (prev_pp == 3) ? 1 : 0;
      }
      __syncthreads();
      if (s_last_pp) {
        const uint4 zero_u4 = {0u, 0u, 0u, 0u};
        st_vol_u4(local_prepush_u4 + static_cast<size_t>(pp_seq & 3U) * 256 + tid, zero_u4);
        __syncthreads();
        if (tid == 0) {
          atomicExch(reinterpret_cast<int32_t*>(&d_sync[2]), 0);
          atomicExch(&d_pp_seq[0], pp_seq + 1U);
        }
      }

      const half2* xl_h2 = reinterpret_cast<const half2*>(&xl_u4);
      const half2* xr_h2 = reinterpret_cast<const half2*>(&xr_u4);
      const half2* r_h2 = reinterpret_cast<const half2*>(&res_u4);
      half2* o_h2 = reinterpret_cast<half2*>(&out_u4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 bf = __half22float2(__hadd2(xl_h2[i], xr_h2[i]));
        const float2 rf = __half22float2(r_h2[i]);
        const __half h0 = __float2half(rf.x + bf.x * isc);
        const __half h1 = __float2half(rf.y + bf.y * isc);
        o_h2[i] = __halves2half2(h0, h1);
        const float f0 = __half2float(h0);
        const float f1 = __half2float(h1);
        sq = fmaf(f0, f0, sq);
        sq = fmaf(f1, f1, sq);
      }
      reinterpret_cast<uint4*>(out_residual)[static_cast<size_t>(bx) * 256 + tid] = out_u4;
    } else {
      out_u4 = res_u4;
      const half2* o_h2 = reinterpret_cast<const half2*>(&out_u4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 vf = __half22float2(o_h2[i]);
        sq = fmaf(vf.x, vf.x, sq);
        sq = fmaf(vf.y, vf.y, sq);
      }
    }

#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    if (lane == 0) s_norm[warp] = sq;
    __syncthreads();
    if (tid == 0) {
      float tot = s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] +
                  s_norm[4] + s_norm[5] + s_norm[6] + s_norm[7];
      s_rrms = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const half2* o_h2 = reinterpret_cast<const half2*>(&out_u4);
    const half2* nw_h2 = reinterpret_cast<const half2*>(&nw_u4);
    uint4 xn_u4;
    half2* x_h2 = reinterpret_cast<half2*>(&xn_u4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 vf = __half22float2(o_h2[i]);
      const float2 wf = __half22float2(nw_h2[i]);
      float y0 = vf.x * rrms;
      float y1 = vf.y * rrms;
      y0 = fmaf(y0, wf.x, y0);
      y1 = fmaf(y1, wf.y, y1);
      x_h2[i] = __halves2half2(__float2half(y0), __float2half(y1));
    }
    st_cg_u4(reinterpret_cast<uint4*>(xn_scratch) + static_cast<size_t>(bx) * 256 + tid, xn_u4);
    __syncthreads();
    if (tid == 0) {
      atom_rel_add_u32(&d_sync[0], 1u);
    }

    wd_p0[0] = __ldcs(reinterpret_cast<const uint4*>(wd_first));
    wd_p0[1] = __ldcs(reinterpret_cast<const uint4*>(wd_first + kPlaneBytes));
    wd_p0[2] = __ldcs(reinterpret_cast<const uint4*>(wd_first + 2 * kPlaneBytes));
  }

  const uint32_t xn_target = (seq + 1U) * 4U;
  if (tid == 0) {
    hvllm::db_wait_ge_u32(&d_sync[0], xn_target);
  }
  __syncthreads();

  // -------------------------------------------------------------------------
  // PHASE 2: HC_Down + SiLU + Coalesced 16B NVLink Push (MMA, NO __threadfence)
  // -------------------------------------------------------------------------
  float acc_d[4]{};
  {
    uint4 cur[3] = {wd_p0[0], wd_p0[1], wd_p0[2]};
    for (int step = 0; warp + step * Warps < chunk; ++step) {
      const int p_local = warp + step * Warps;
      uint32_t a[4][4];
      decode_fp16_fragments_4(cur, wd_base_x4, wd_escapes, a);
      if (p_local + Warps < chunk) {
        const uint8_t* ptr = wd_first + static_cast<size_t>((step + 1) * Warps) * kSuperAtomBytes;
        cur[0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
        cur[1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
        cur[2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
      }
      const int k_global = (k_begin + p_local) * 64;
#pragma unroll
      for (int atom = 0; atom < 4; ++atom) {
        uint32_t b0 = 0u, b1 = 0u;
        if (g == 0) {
          const int col = k_global + atom * 16 + 2 * t;
          asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(b0) : "l"(xn_scratch + col));
          asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(b1) : "l"(xn_scratch + col + 8));
        }
        mma_fp16_1688(acc_d, a[atom][0], a[atom][1], b0);
        mma_fp16_1688(acc_d, a[atom][2], a[atom][3], b1);
      }
    }
  }

  __shared__ __align__(16) float s_part[Warps][16];
  __shared__ __align__(16) __half s_lr_out[16];
  if (t == 0) {
    s_part[warp][g] = acc_d[0];
    s_part[warp][g + 8] = acc_d[2];
  }
  __syncthreads();

  if (tid < 16) {
    float sum = s_part[0][tid];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sum += s_part[w][tid];
    float* my_ws = ws_down + (static_cast<size_t>(lt) * 8 + sk) * 16;
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(my_ws + tid), "f"(sum) : "memory");
  }
  __syncthreads();

  __shared__ int s_is_last;
  if (tid == 0) {
    const int prev = atom_acq_rel_add_s32(&td_down[lt], 1);
    s_is_last = (prev == split_k - 1) ? 1 : 0;
  }
  __syncthreads();

  if (s_is_last) {
    if (tid < 16) {
      float sum = 0.0f;
      const float* base_ws = ws_down + static_cast<size_t>(lt) * 8 * 16 + tid;
      for (int s_i = 0; s_i < split_k; ++s_i) {
        float v;
        asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(base_ws + s_i * 16));
        sum += v;
      }
      const __half raw_h = __float2half_rn(sum);
      if (!is_inj) {
        const float xv = __half2float(raw_h) * 0.25f;
        s_lr_out[tid] = __float2half_rn(xv / (1.0f + expf(-xv)));
      } else if constexpr (USE_COMBINE_OUT) {
        if (tid < 4) out_inj[tid] = raw_h;
      }
    }
    __syncwarp();
    if (!is_inj && tid < 2) {
      const uint4 v = reinterpret_cast<const uint4*>(s_lr_out)[tid];
      st_cg_u4(reinterpret_cast<uint4*>(lr_local_buf) + lt * 2 + tid, v);
      uint4* peer_slot = m1_peer_lr_u4 + static_cast<size_t>(seq & 3U) * 16;
      st_vol_u4(peer_slot + lt * 2 + tid, clear_pos_zero_u4(v));
    }
    __syncthreads();
    if (tid == 0) {
      atomicExch(&td_down[lt], 0);
      if (!is_inj) {
        atom_rel_add_u32(&d_sync[1], 1u);
      }
    }
  }

  if (is_inj) {
    if (tid == 0) d_m1_hc_seq[bx] = seq + 1U;
    return;
  }

  // -------------------------------------------------------------------------
  // PHASE 3: HC_Up + Sigmoid Gate Mix + 16B NVLink AllGather (64 CTAs x 8 warps)
  // -------------------------------------------------------------------------
  if (bx == 0 && tid < 16) {
    const uint4 zero_u4 = {0u, 0u, 0u, 0u};
    st_vol_u4(m1_local_lr_u4 + static_cast<size_t>((seq + 2U) & 3U) * 16 + tid, zero_u4);
  }

  const int h_tile_off = tp_rank * 64;
  const int kb_local_0 = tp_rank * 2;
  const int kb_peer_0 = (1 - tp_rank) * 2;

  __shared__ __align__(16) __half sLR_local[128];
  __shared__ __align__(16) __half sLR_peer[128];

  const int s_stream = warp >> 1;
  const int kh_idx = warp & 1;
  const int kb_base = (kh_idx == 0) ? kb_local_0 : kb_peer_0;
  const int tile = s_stream * 128 + h_tile_off + bx;
  const uint8_t* wu_tile_base =
      wu_packed + (static_cast<size_t>(tile) * 4 + kb_base) * kSuperAtomBytes + lane * 16;

  uint4 wu_p0[3], wu_p1[3];
  wu_p0[0] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base));
  wu_p0[1] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base + kPlaneBytes));
  wu_p0[2] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base + 2 * kPlaneBytes));
  wu_p1[0] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base + kSuperAtomBytes));
  wu_p1[1] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base + kSuperAtomBytes + kPlaneBytes));
  wu_p1[2] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base + kSuperAtomBytes + 2 * kPlaneBytes));

  const uint32_t lr_target = (seq + 1U) * 8U;
  if (tid == 0) {
    hvllm::db_wait_ge_u32(&d_sync[1], lr_target);
  }
  if (tid >= 32 && tid < 48) {
    const int u = tid - 32;
    const uint4* lr_slot = m1_local_lr_u4 + static_cast<size_t>(seq & 3U) * 16;
    uint4 pv;
    uint64_t spin_lr = 0ULL;
    while (true) {
      pv = ld_vol_u4(lr_slot + u);
      if (!has_pos_zero_u4(pv) || ++spin_lr >= hvllm::kDefaultSpinLimit) break;
    }
    reinterpret_cast<uint4*>(sLR_peer)[u] = pv;
  }
  __syncthreads();
  if (tid < 16) {
    reinterpret_cast<uint4*>(sLR_local)[tid] = ld_cg_u4(reinterpret_cast<const uint4*>(lr_local_buf) + tid);
  }
  __syncthreads();

  float acc_u[4]{};
  const __half* sLR_my = (kh_idx == 0) ? sLR_local : sLR_peer;
  {
    uint32_t a0[4][4];
    decode_fp16_fragments_4(wu_p0, wu_base_x4, wu_escapes, a0);
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      uint32_t b0 = 0u, b1 = 0u;
      if (g == 0) {
        const int c0 = atom * 16 + 2 * t;
        b0 = *reinterpret_cast<const uint32_t*>(&sLR_my[c0]);
        b1 = *reinterpret_cast<const uint32_t*>(&sLR_my[c0 + 8]);
      }
      mma_fp16_1688(acc_u, a0[atom][0], a0[atom][1], b0);
      mma_fp16_1688(acc_u, a0[atom][2], a0[atom][3], b1);
    }
  }
  {
    uint32_t a1[4][4];
    decode_fp16_fragments_4(wu_p1, wu_base_x4, wu_escapes, a1);
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      uint32_t b0 = 0u, b1 = 0u;
      if (g == 0) {
        const int c0 = 64 + atom * 16 + 2 * t;
        b0 = *reinterpret_cast<const uint32_t*>(&sLR_my[c0]);
        b1 = *reinterpret_cast<const uint32_t*>(&sLR_my[c0 + 8]);
      }
      mma_fp16_1688(acc_u, a1[atom][0], a1[atom][1], b0);
      mma_fp16_1688(acc_u, a1[atom][2], a1[atom][3], b1);
    }
  }

  if (t == 0) {
    s_part[warp][g] = acc_u[0];
    s_part[warp][g + 8] = acc_u[2];
  }
  __syncthreads();

  __shared__ float sMix[4][16];
  if (tid < 64) {
    const int s = tid >> 4;
    const int col = tid & 15;
    const float gsum = s_part[s * 2 + 0][col] + s_part[s * 2 + 1][col];
    const float gf = __half2float(__float2half_rn(gsum));
    uint16_t raw_xn;
    const __half* xp = xn_scratch + s * 2048 + (h_tile_off + bx) * 16 + col;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(raw_xn) : "l"(xp));
    sMix[s][col] = (1.0f / (1.0f + expf(-gf))) * __half2float(__ushort_as_half(raw_xn));
  }
  __syncthreads();

  if (tid < 32) {
    if (tid < 16) {
      const float sum = sMix[0][tid] + sMix[1][tid] + sMix[2][tid] + sMix[3][tid];
      s_lr_out[tid] = __float2half_rn(sum * 0.25f);
    }
    __syncwarp();
    if (tid < 2) {
      const uint32_t epoch = seq & 1U;
      const size_t ipc_idx = static_cast<size_t>(epoch) * 128 + static_cast<size_t>(bx) * 2 + tid;
      const uint4 my_v = reinterpret_cast<const uint4*>(s_lr_out)[tid];
      uint4* out_u4 = reinterpret_cast<uint4*>(out_block_in);
      out_u4[static_cast<size_t>(tp_rank) * 128 + bx * 2 + tid] = my_v;
      st_vol_u4(m1_peer_out_u4 + ipc_idx, clear_pos_zero_u4(my_v));
      uint4 peer_v;
      uint64_t spin_out = 0ULL;
      while (true) {
        peer_v = ld_vol_u4(m1_local_out_u4 + ipc_idx);
        if (!has_pos_zero_u4(peer_v) || ++spin_out >= hvllm::kDefaultSpinLimit) break;
      }
      const uint4 zero_u4 = {0u, 0u, 0u, 0u};
      st_vol_u4(m1_local_out_u4 + ipc_idx, zero_u4);
      out_u4[static_cast<size_t>(1 - tp_rank) * 128 + bx * 2 + tid] = peer_v;
      if (tid == 0) {
        d_m1_hc_seq[bx] = seq + 1U;
      }
    }
  }
}

std::tuple<torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>> fused_hc_tp2_m1_1k_launch(
    c10::optional<torch::Tensor> prev_out_opt,
    torch::Tensor residual,
    c10::optional<torch::Tensor> prev_inj_opt,
    torch::Tensor norm_w,
    torch::Tensor wd_packed, torch::Tensor wd_escapes, int64_t wd_eb,
    torch::Tensor wu_packed, torch::Tensor wu_escapes, int64_t wu_eb,
    bool use_combine_out,
    torch::Tensor xn_scratch,
    torch::Tensor lr_local_buf,
    torch::Tensor ws_down,
    torch::Tensor td_down,
    uint64_t d_sync_ptr,
    uint64_t local_pp_ptr,
    uint64_t m1_peer_lr_ptr,
    uint64_t m1_local_lr_ptr,
    uint64_t m1_peer_out_ptr,
    uint64_t m1_local_out_ptr,
    uint64_t d_pp_seq_ptr,
    uint64_t d_m1_hc_seq_ptr,
    int64_t tp_rank,
    double eps) {
  const c10::cuda::CUDAGuard guard(residual.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const bool has_combine = prev_out_opt.has_value() && prev_out_opt->defined();
  const bool has_inj = has_combine && prev_inj_opt.has_value() && prev_inj_opt->defined();

  torch::Tensor out_res = has_combine ? torch::empty_like(residual) : residual;
  torch::Tensor out_blk = torch::empty({1, 2048}, residual.options());
  c10::optional<torch::Tensor> out_inj_opt = c10::nullopt;
  __half* out_inj_ptr = nullptr;
  if (use_combine_out) {
    auto inj = torch::empty({1, 4}, residual.options());
    out_inj_ptr = reinterpret_cast<__half*>(inj.data_ptr<at::Half>());
    out_inj_opt = inj;
  }

  const __half* p_prev = has_combine ? reinterpret_cast<const __half*>(prev_out_opt->data_ptr<at::Half>()) : nullptr;
  const __half* p_res = reinterpret_cast<const __half*>(residual.data_ptr<at::Half>());
  const __half* p_pinj = has_inj ? reinterpret_cast<const __half*>(prev_inj_opt->data_ptr<at::Half>()) : nullptr;
  const __half* p_nw = reinterpret_cast<const __half*>(norm_w.data_ptr<at::Half>());
  __half* p_ores = reinterpret_cast<__half*>(out_res.data_ptr<at::Half>());
  __half* p_xn = reinterpret_cast<__half*>(xn_scratch.data_ptr<at::Half>());
  const uint8_t* p_wd = wd_packed.data_ptr<uint8_t>();
  const uint4* p_wde = reinterpret_cast<const uint4*>(wd_escapes.data_ptr<int16_t>());
  const uint32_t wd_bx4 = static_cast<uint32_t>(wd_eb) * 0x01010101u;
  const uint8_t* p_wu = wu_packed.data_ptr<uint8_t>();
  const uint4* p_wue = reinterpret_cast<const uint4*>(wu_escapes.data_ptr<int16_t>());
  const uint32_t wu_bx4 = static_cast<uint32_t>(wu_eb) * 0x01010101u;
  __half* p_oblk = reinterpret_cast<__half*>(out_blk.data_ptr<at::Half>());
  __half* p_lrl = reinterpret_cast<__half*>(lr_local_buf.data_ptr<at::Half>());
  float* p_ws = ws_down.data_ptr<float>();
  int32_t* p_td = td_down.data_ptr<int32_t>();
  auto* p_sync = reinterpret_cast<uint32_t*>(d_sync_ptr);
  auto* p_lpp = reinterpret_cast<uint4*>(local_pp_ptr);
  auto* p_plr = reinterpret_cast<uint4*>(m1_peer_lr_ptr);
  auto* p_llr = reinterpret_cast<uint4*>(m1_local_lr_ptr);
  auto* p_pout = reinterpret_cast<uint4*>(m1_peer_out_ptr);
  auto* p_lout = reinterpret_cast<uint4*>(m1_local_out_ptr);
  auto* p_ppseq = reinterpret_cast<uint32_t*>(d_pp_seq_ptr);
  auto* p_hcseq = reinterpret_cast<uint32_t*>(d_m1_hc_seq_ptr);

#define LAUNCH_HC(HC, HI, UCO) \
  fused_hc_tp2_m1_1k_kernel<HC, HI, UCO><<<hvllm::kHcFusedGridCtas, 256, 0, stream>>>( \
      p_prev, p_res, p_pinj, p_nw, p_ores, p_xn, \
      p_wd, p_wde, wd_bx4, p_wu, p_wue, wu_bx4, \
      p_oblk, out_inj_ptr, p_lrl, p_ws, p_td, p_sync, \
      p_lpp, p_plr, p_llr, p_pout, p_lout, p_ppseq, p_hcseq, \
      static_cast<int>(tp_rank), static_cast<float>(eps))

  if (has_combine) {
    if (has_inj) {
      if (use_combine_out) { LAUNCH_HC(true, true, true); }
      else { LAUNCH_HC(true, true, false); }
    } else {
      if (use_combine_out) { LAUNCH_HC(true, false, true); }
      else { LAUNCH_HC(true, false, false); }
    }
  } else {
    if (use_combine_out) { LAUNCH_HC(false, false, true); }
    else { LAUNCH_HC(false, false, false); }
  }
#undef LAUNCH_HC

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_res, out_blk, out_inj_opt};
}

// =============================================================================
// Phase 7 P7-1a: Single-Kernel 68-CTA x 256-thread (8-warp) Fused M=2..8 HC-TP2
//   Fuses all 3 sublayer HC stages into ONE kernel (242 -> 81 launches/step):
//   Phase 1: 4*M parallel CTAs (<=32) do Combine (+ NVLink AllReduce or prepush)
//            + GroupedGemmaRMSNorm into L2-hot xn_scratch; remaining CTAs prefetch wd_p0.
//   Phase 2: 68-CTA MMA HC_Down + SiLU + coalesced 16B NVLink push for all M tokens.
//   Phase 3: 64-CTA 8-warp MMA HC_Up + Sigmoid Gate Mix + 16B NVLink AllGather for all M tokens.
//   4-slot ring sync supports arbitrary dynamic M in [1..8] across consecutive steps
//   (e.g. Adaptive Verification). Strictly NO --use_fast_math, 0-ULP bit-exact.
// =============================================================================
template <bool HAS_COMBINE, bool HAS_INJ, bool USE_COMBINE_OUT, bool PREPUSHED, int MGroups>
__global__ void __launch_bounds__(256) fused_hc_tp2_smallm_1k_kernel(
    const __half* __restrict__ prev_out,     // [M, 2048] or nullptr
    const __half* __restrict__ residual,     // [M, 8192]
    const __half* __restrict__ prev_inj,     // [M, 4] or nullptr
    const __half* __restrict__ norm_w,       // [8192]
    __half* __restrict__ out_residual,       // [M, 8192] (unused if !HAS_COMBINE)
    __half* __restrict__ xn_scratch,         // [kMaxSmHcTokens, 8192] (L2-hot!)
    const uint8_t* __restrict__ wd_packed,
    const uint4* __restrict__ wd_escapes,
    uint32_t wd_base_x4,
    const uint8_t* __restrict__ wu_packed,
    const uint4* __restrict__ wu_escapes,
    uint32_t wu_base_x4,
    __half* __restrict__ out_block_in,       // [M, 2048]
    __half* __restrict__ out_inj,            // [M, 4] or nullptr
    __half* __restrict__ lr_local_buf,       // [kMaxSmHcTokens, 128] L2-hot scratch
    float* __restrict__ ws_down,             // [9, 8, kMaxSmHcTokens * 16]
    int32_t* __restrict__ td_down,           // [9]
    uint32_t* __restrict__ d_sync,           // [0..3]=xn_ready, [4..7]=lr_ready, [8..39]=td_row, [40]=td_pp
    uint4* __restrict__ peer_sm_pp_u4,       // [4][kMaxSmHcTokens * 256]
    uint4* __restrict__ local_sm_pp_u4,      // [4][kMaxSmHcTokens * 256]
    uint4* __restrict__ sm_peer_lr_u4,       // [4][kMaxSmHcTokens * 16]
    uint4* __restrict__ sm_local_lr_u4,      // [4][kMaxSmHcTokens * 16]
    uint4* __restrict__ sm_peer_out_u4,      // [2][kMaxSmHcTokens * 128]
    uint4* __restrict__ sm_local_out_u4,     // [2][kMaxSmHcTokens * 128]
    uint32_t* __restrict__ d_sm_pp_seq,      // [1]
    uint32_t* __restrict__ d_sm_hc_seq,      // [68]
    int M,
    int tp_rank,
    float eps) {
  constexpr int kKB = 128;  // K=8192 / 64
  constexpr int Warps = 8;
  constexpr int kMaxM = hvllm::kMaxSmHcTokens;
  constexpr int kPhase1Stride = USE_COMBINE_OUT ? 68 : 64;
  constexpr int kTdPpIdx = 8 + kMaxM;
  const int bx = blockIdx.x;  // 0..67
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const uint32_t seq = d_sm_hc_seq[bx];
  const uint32_t s4 = seq & 3U;
  const uint32_t s2 = seq & 1U;
  const bool is_inj = (bx >= 64);

  if constexpr (!USE_COMBINE_OUT) {
    if (is_inj) {
      if (tid == 0) d_sm_hc_seq[bx] = seq + 1U;
      return;
    }
  }

  // -------------------------------------------------------------------------
  // PHASE 1: Strided Combine (+ NVLink AllReduce/Prepush) + RMSNorm across active CTAs
  // -------------------------------------------------------------------------
  const int lt = is_inj ? 8 : (bx >> 3);
  const int sk = is_inj ? (bx - 64) : (bx & 7);
  const int split_k = is_inj ? 4 : 8;
  const int wt = is_inj ? 16 : (tp_rank * 8 + lt);
  const int chunk = is_inj ? 32 : 16;
  const int k_begin = sk * chunk;
  const uint8_t* wd_first =
      wd_packed + (static_cast<size_t>(wt) * kKB + k_begin + warp) * kSuperAtomBytes + lane * 16;

  uint4 wd_p0[3];
  const int phase1_tasks = M * 4;
  if (bx >= phase1_tasks) {
    wd_p0[0] = __ldcs(reinterpret_cast<const uint4*>(wd_first));
    wd_p0[1] = __ldcs(reinterpret_cast<const uint4*>(wd_first + kPlaneBytes));
    wd_p0[2] = __ldcs(reinterpret_cast<const uint4*>(wd_first + 2 * kPlaneBytes));
  }

  __shared__ float s_norm[8];
  __shared__ float s_rrms;
  __shared__ int s_last_row;

  if (bx < phase1_tasks) {
    const uint32_t pp_seq = HAS_COMBINE ? d_sm_pp_seq[0] : 0U;
    for (int task = bx; task < phase1_tasks; task += kPhase1Stride) {
      const int tok = task >> 2;
      const int s_id = task & 3;
      const size_t res_u4_idx = (static_cast<size_t>(tok) * 4 + s_id) * 256 + tid;
      const uint4 res_u4 = reinterpret_cast<const uint4*>(residual)[res_u4_idx];
      const uint4 nw_u4 = __ldg(reinterpret_cast<const uint4*>(norm_w) + static_cast<size_t>(s_id) * 256 + tid);
      uint4 out_u4;
      float sq = 0.0f;

      if constexpr (HAS_COMBINE) {
        const size_t pp_idx = (static_cast<size_t>(pp_seq & 3U) * kMaxM + tok) * 256 + tid;
        const uint4 xl_u4 = reinterpret_cast<const uint4*>(prev_out)[static_cast<size_t>(tok) * 256 + tid];
        if constexpr (!PREPUSHED) {
          if (s_id == 0) {
            st_vol_u4(peer_sm_pp_u4 + pp_idx, clear_pos_zero_u4(xl_u4));
          }
        }
        const float isc = HAS_INJ
            ? (2.0f / (1.0f + expf(-__half2float(prev_inj[tok * 4 + s_id]) * 0.25f)))
            : 1.0f;

        uint4 xr_u4;
        uint64_t spin_pp = 0ULL;
        while (true) {
          xr_u4 = ld_vol_u4(local_sm_pp_u4 + pp_idx);
          if (!has_pos_zero_u4(xr_u4) || ++spin_pp >= hvllm::kDefaultSpinLimit) break;
        }
        __syncthreads();
        if (tid == 0) {
          const int prev_r = atom_acq_rel_add_s32(reinterpret_cast<int32_t*>(&d_sync[8 + tok]), 1);
          s_last_row = (prev_r == 3) ? 1 : 0;
        }
        __syncthreads();
        if (s_last_row) {
          const uint4 zero_u4 = {0u, 0u, 0u, 0u};
          st_vol_u4(local_sm_pp_u4 + pp_idx, zero_u4);
          __syncthreads();
          if (tid == 0) {
            atomicExch(reinterpret_cast<int32_t*>(&d_sync[8 + tok]), 0);
            if (atom_acq_rel_add_s32(reinterpret_cast<int32_t*>(&d_sync[kTdPpIdx]), 1) == M - 1) {
              atomicExch(reinterpret_cast<int32_t*>(&d_sync[kTdPpIdx]), 0);
              atomicExch(&d_sm_pp_seq[0], pp_seq + 1U);
            }
          }
        }

        const half2* xl_h2 = reinterpret_cast<const half2*>(&xl_u4);
        const half2* xr_h2 = reinterpret_cast<const half2*>(&xr_u4);
        const half2* r_h2 = reinterpret_cast<const half2*>(&res_u4);
        half2* o_h2 = reinterpret_cast<half2*>(&out_u4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 bf = __half22float2(__hadd2(xl_h2[i], xr_h2[i]));
          const float2 rf = __half22float2(r_h2[i]);
          const __half h0 = __float2half(rf.x + bf.x * isc);
          const __half h1 = __float2half(rf.y + bf.y * isc);
          o_h2[i] = __halves2half2(h0, h1);
          const float f0 = __half2float(h0);
          const float f1 = __half2float(h1);
          sq = fmaf(f0, f0, sq);
          sq = fmaf(f1, f1, sq);
        }
        reinterpret_cast<uint4*>(out_residual)[res_u4_idx] = out_u4;
      } else {
        out_u4 = res_u4;
        const half2* o_h2 = reinterpret_cast<const half2*>(&out_u4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 vf = __half22float2(o_h2[i]);
          sq = fmaf(vf.x, vf.x, sq);
          sq = fmaf(vf.y, vf.y, sq);
        }
      }

#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
      if (lane == 0) s_norm[warp] = sq;
      __syncthreads();
      if (tid == 0) {
        float tot = s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] +
                    s_norm[4] + s_norm[5] + s_norm[6] + s_norm[7];
        s_rrms = rsqrtf(tot * (1.0f / 2048.0f) + eps);
      }
      __syncthreads();

      const float rrms = s_rrms;
      const half2* o_h2 = reinterpret_cast<const half2*>(&out_u4);
      const half2* nw_h2 = reinterpret_cast<const half2*>(&nw_u4);
      uint4 xn_u4;
      half2* x_h2 = reinterpret_cast<half2*>(&xn_u4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 vf = __half22float2(o_h2[i]);
        const float2 wf = __half22float2(nw_h2[i]);
        float y0 = vf.x * rrms;
        float y1 = vf.y * rrms;
        y0 = fmaf(y0, wf.x, y0);
        y1 = fmaf(y1, wf.y, y1);
        x_h2[i] = __halves2half2(__float2half(y0), __float2half(y1));
      }
      st_cg_u4(reinterpret_cast<uint4*>(xn_scratch) + res_u4_idx, xn_u4);
      __syncthreads();
      if (tid == 0) {
        atom_rel_add_u32(&d_sync[s4], 1u);
      }
      if (task + kPhase1Stride < phase1_tasks) __syncthreads();
    }

    wd_p0[0] = __ldcs(reinterpret_cast<const uint4*>(wd_first));
    wd_p0[1] = __ldcs(reinterpret_cast<const uint4*>(wd_first + kPlaneBytes));
    wd_p0[2] = __ldcs(reinterpret_cast<const uint4*>(wd_first + 2 * kPlaneBytes));
  }

  if (tid == 0) {
    hvllm::db_wait_ge_u32(&d_sync[s4], static_cast<uint32_t>(phase1_tasks));
  }
  __syncthreads();

  // -------------------------------------------------------------------------
  // PHASE 2: HC_Down + SiLU + Coalesced 16B NVLink Push (1 weight read for all M<=32!)
  // -------------------------------------------------------------------------
  float acc_d[MGroups][4]{};
  const __half* xn_tok_row[MGroups];
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int tok_x = min(M - 1, mg * 8 + g);
    xn_tok_row[mg] = xn_scratch + static_cast<size_t>(tok_x) * 8192;
  }
  {
    uint4 cur[3] = {wd_p0[0], wd_p0[1], wd_p0[2]};
    for (int step = 0; warp + step * Warps < chunk; ++step) {
      const int p_local = warp + step * Warps;
      uint32_t a[4][4];
      decode_fp16_fragments_4(cur, wd_base_x4, wd_escapes, a);
      if (p_local + Warps < chunk) {
        const uint8_t* ptr = wd_first + static_cast<size_t>((step + 1) * Warps) * kSuperAtomBytes;
        cur[0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
        cur[1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
        cur[2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
      }
      const int k_global = (k_begin + p_local) * 64;
#pragma unroll
      for (int atom = 0; atom < 4; ++atom) {
        const int col = k_global + atom * 16 + 2 * t;
#pragma unroll
        for (int mg = 0; mg < MGroups; ++mg) {
          uint32_t b0, b1;
          asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(b0) : "l"(xn_tok_row[mg] + col));
          asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(b1) : "l"(xn_tok_row[mg] + col + 8));
          mma_fp16_1688(acc_d[mg], a[atom][0], a[atom][1], b0);
          mma_fp16_1688(acc_d[mg], a[atom][2], a[atom][3], b1);
        }
      }
    }
  }

  constexpr int kWsRowStride = kMaxM * 16;  // 512 floats
  __shared__ __align__(16) float s_part[Warps][8][16];
  __shared__ __align__(16) __half s_lr_out[MGroups * 8][16];

#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    s_part[warp][2 * t][g] = acc_d[mg][0];
    s_part[warp][2 * t + 1][g] = acc_d[mg][1];
    s_part[warp][2 * t][g + 8] = acc_d[mg][2];
    s_part[warp][2 * t + 1][g + 8] = acc_d[mg][3];
    __syncthreads();
    const int m_rem = min(8, M - mg * 8);
    if (m_rem > 0 && tid < m_rem * 16) {
      const int lt_m = tid >> 4;
      const int col = tid & 15;
      float sum = s_part[0][lt_m][col];
#pragma unroll
      for (int w = 1; w < Warps; ++w) sum += s_part[w][lt_m][col];
      float* my_ws = ws_down + (static_cast<size_t>(lt) * 8 + sk) * kWsRowStride + mg * 128;
      asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(my_ws + tid), "f"(sum) : "memory");
    }
    __syncthreads();
  }

  __shared__ int s_is_last;
  if (tid == 0) {
    const int prev = atom_acq_rel_add_s32(&td_down[lt], 1);
    s_is_last = (prev == split_k - 1) ? 1 : 0;
  }
  __syncthreads();

  const int m16 = M * 16;
  if (s_is_last) {
    for (int i = tid; i < m16; i += 256) {
      const int m_i = i >> 4;
      const int col = i & 15;
      float sum = 0.0f;
      const float* base_ws = ws_down + static_cast<size_t>(lt) * 8 * kWsRowStride + i;
      for (int s_i = 0; s_i < split_k; ++s_i) {
        float v;
        asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(base_ws + s_i * kWsRowStride));
        sum += v;
      }
      const __half raw_h = __float2half_rn(sum);
      if (!is_inj) {
        const float xv = __half2float(raw_h) * 0.25f;
        s_lr_out[m_i][col] = __float2half_rn(xv / (1.0f + expf(-xv)));
      } else if constexpr (USE_COMBINE_OUT) {
        if (col < 4) out_inj[m_i * 4 + col] = raw_h;
      }
    }
    __syncthreads();
    if (!is_inj && tid < M * 2) {
      const int m_i = tid >> 1;
      const int u2 = tid & 1;
      const uint4 v = reinterpret_cast<const uint4*>(&s_lr_out[m_i][0])[u2];
      st_cg_u4(reinterpret_cast<uint4*>(lr_local_buf) + m_i * 16 + lt * 2 + u2, v);
      uint4* peer_slot = sm_peer_lr_u4 + static_cast<size_t>(s4) * (kMaxM * 16);
      st_vol_u4(peer_slot + m_i * 16 + lt * 2 + u2, clear_pos_zero_u4(v));
    }
    __syncthreads();
    if (tid == 0) {
      atomicExch(&td_down[lt], 0);
      if (!is_inj) {
        atom_rel_add_u32(&d_sync[4 + s4], 1u);
      }
    }
  }

  if (is_inj) {
    if (tid == 0) d_sm_hc_seq[bx] = seq + 1U;
    return;
  }

  // -------------------------------------------------------------------------
  // PHASE 3: HC_Up + Sigmoid Gate Mix + 16B NVLink AllGather (64 CTAs x 8 warps)
  // -------------------------------------------------------------------------
  if (bx == 0) {
    const uint32_t clr_s4 = (seq + 2U) & 3U;
    const uint4 zero_u4 = {0u, 0u, 0u, 0u};
    for (int i = tid; i < kMaxM * 16; i += 256) {
      st_vol_u4(sm_local_lr_u4 + static_cast<size_t>(clr_s4) * (kMaxM * 16) + i, zero_u4);
    }
    if (tid == 0) {
      d_sync[clr_s4] = 0u;
      d_sync[4 + clr_s4] = 0u;
    }
  }

  const int h_tile_off = tp_rank * 64;
  const int kb_local_0 = tp_rank * 2;
  const int kb_peer_0 = (1 - tp_rank) * 2;

  __shared__ __align__(16) __half sLR_local[MGroups * 8][128];
  __shared__ __align__(16) __half sLR_peer[MGroups * 8][128];

  const int s_stream = warp >> 1;
  const int kh_idx = warp & 1;
  const int kb_base = (kh_idx == 0) ? kb_local_0 : kb_peer_0;
  const int tile = s_stream * 128 + h_tile_off + bx;
  const uint8_t* wu_tile_base =
      wu_packed + (static_cast<size_t>(tile) * 4 + kb_base) * kSuperAtomBytes + lane * 16;

  uint4 wu_p0[3], wu_p1[3];
  wu_p0[0] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base));
  wu_p0[1] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base + kPlaneBytes));
  wu_p0[2] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base + 2 * kPlaneBytes));
  wu_p1[0] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base + kSuperAtomBytes));
  wu_p1[1] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base + kSuperAtomBytes + kPlaneBytes));
  wu_p1[2] = __ldcs(reinterpret_cast<const uint4*>(wu_tile_base + kSuperAtomBytes + 2 * kPlaneBytes));

  if (tid == 0) {
    hvllm::db_wait_ge_u32(&d_sync[4 + s4], 8u);
  }
  if (tid >= 32) {
    const uint4* lr_slot = sm_local_lr_u4 + static_cast<size_t>(s4) * (kMaxM * 16);
    for (int u = tid - 32; u < m16; u += 224) {
      uint4 pv;
      uint64_t spin_lr = 0ULL;
      while (true) {
        pv = ld_vol_u4(lr_slot + u);
        if (!has_pos_zero_u4(pv) || ++spin_lr >= hvllm::kDefaultSpinLimit) break;
      }
      reinterpret_cast<uint4*>(sLR_peer)[u] = pv;
    }
  }
  __syncthreads();
  for (int u = tid; u < m16; u += 256) {
    reinterpret_cast<uint4*>(sLR_local)[u] = ld_cg_u4(reinterpret_cast<const uint4*>(lr_local_buf) + u);
  }
  __syncthreads();

  float acc_u[MGroups][4]{};
  const __half* sLR_my[MGroups];
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int tok_x = min(M - 1, mg * 8 + g);
    sLR_my[mg] = (kh_idx == 0) ? &sLR_local[tok_x][0] : &sLR_peer[tok_x][0];
  }
  {
    uint32_t a0[4][4];
    decode_fp16_fragments_4(wu_p0, wu_base_x4, wu_escapes, a0);
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int c0 = atom * 16 + 2 * t;
#pragma unroll
      for (int mg = 0; mg < MGroups; ++mg) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sLR_my[mg] + c0);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sLR_my[mg] + c0 + 8);
        mma_fp16_1688(acc_u[mg], a0[atom][0], a0[atom][1], b0);
        mma_fp16_1688(acc_u[mg], a0[atom][2], a0[atom][3], b1);
      }
    }
  }
  {
    uint32_t a1[4][4];
    decode_fp16_fragments_4(wu_p1, wu_base_x4, wu_escapes, a1);
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int c0 = 64 + atom * 16 + 2 * t;
#pragma unroll
      for (int mg = 0; mg < MGroups; ++mg) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sLR_my[mg] + c0);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sLR_my[mg] + c0 + 8);
        mma_fp16_1688(acc_u[mg], a1[atom][0], a1[atom][1], b0);
        mma_fp16_1688(acc_u[mg], a1[atom][2], a1[atom][3], b1);
      }
    }
  }

#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    s_part[warp][2 * t][g] = acc_u[mg][0];
    s_part[warp][2 * t + 1][g] = acc_u[mg][1];
    s_part[warp][2 * t][g + 8] = acc_u[mg][2];
    s_part[warp][2 * t + 1][g + 8] = acc_u[mg][3];
    __syncthreads();
    const int m_rem = min(8, M - mg * 8);
    if (m_rem > 0 && tid < m_rem * 16) {
      const int lt_m = tid >> 4;
      const int col = tid & 15;
      const int m_i = mg * 8 + lt_m;
      float mix_sum = 0.0f;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float gsum = s_part[s * 2 + 0][lt_m][col] + s_part[s * 2 + 1][lt_m][col];
        const float gf = __half2float(__float2half_rn(gsum));
        uint16_t raw_xn;
        const __half* xp = xn_scratch + (static_cast<size_t>(m_i) * 4 + s) * 2048 + (h_tile_off + bx) * 16 + col;
        asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(raw_xn) : "l"(xp));
        mix_sum += (1.0f / (1.0f + expf(-gf))) * __half2float(__ushort_as_half(raw_xn));
      }
      s_lr_out[m_i][col] = __float2half_rn(mix_sum * 0.25f);
    }
    __syncthreads();
  }

  if (tid < M * 2) {
    const int m_i = tid >> 1;
    const int u2 = tid & 1;
    const size_t ipc_idx = (static_cast<size_t>(s2) * kMaxM + m_i) * 128 + static_cast<size_t>(bx) * 2 + u2;
    const uint4 my_v = reinterpret_cast<const uint4*>(&s_lr_out[m_i][0])[u2];
    uint4* out_u4 = reinterpret_cast<uint4*>(out_block_in);
    out_u4[static_cast<size_t>(m_i) * 256 + static_cast<size_t>(tp_rank) * 128 + bx * 2 + u2] = my_v;
    st_vol_u4(sm_peer_out_u4 + ipc_idx, clear_pos_zero_u4(my_v));
    uint4 peer_v;
    uint64_t spin_out = 0ULL;
    while (true) {
      peer_v = ld_vol_u4(sm_local_out_u4 + ipc_idx);
      if (!has_pos_zero_u4(peer_v) || ++spin_out >= hvllm::kDefaultSpinLimit) break;
    }
    const uint4 zero_u4 = {0u, 0u, 0u, 0u};
    st_vol_u4(sm_local_out_u4 + ipc_idx, zero_u4);
    out_u4[static_cast<size_t>(m_i) * 256 + static_cast<size_t>(1 - tp_rank) * 128 + bx * 2 + u2] = peer_v;
    if (tid == 0) {
      d_sm_hc_seq[bx] = seq + 1U;
    }
  }
}

std::tuple<torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>> fused_hc_tp2_smallm_1k_launch(
    c10::optional<torch::Tensor> prev_out_opt,
    torch::Tensor residual,
    c10::optional<torch::Tensor> prev_inj_opt,
    torch::Tensor norm_w,
    torch::Tensor wd_packed, torch::Tensor wd_escapes, int64_t wd_eb,
    torch::Tensor wu_packed, torch::Tensor wu_escapes, int64_t wu_eb,
    bool use_combine_out,
    bool prepushed,
    torch::Tensor xn_scratch,
    torch::Tensor lr_local_buf,
    torch::Tensor ws_down,
    torch::Tensor td_down,
    uint64_t d_sync_ptr,
    uint64_t peer_sm_pp_ptr,
    uint64_t local_sm_pp_ptr,
    uint64_t sm_peer_lr_ptr,
    uint64_t sm_local_lr_ptr,
    uint64_t sm_peer_out_ptr,
    uint64_t sm_local_out_ptr,
    uint64_t d_sm_pp_seq_ptr,
    uint64_t d_sm_hc_seq_ptr,
    int64_t tp_rank,
    double eps) {
  const c10::cuda::CUDAGuard guard(residual.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const int M = static_cast<int>(residual.size(0));
  TORCH_CHECK(M >= 1 && M <= hvllm::kMaxSmHcTokens, "fused_hc_tp2_smallm_1k supports 1 <= M <= 32");
  const bool has_combine = prev_out_opt.has_value() && prev_out_opt->defined();
  const bool has_inj = has_combine && prev_inj_opt.has_value() && prev_inj_opt->defined();

  torch::Tensor out_res = has_combine ? torch::empty_like(residual) : residual;
  torch::Tensor out_blk = torch::empty({M, 2048}, residual.options());
  c10::optional<torch::Tensor> out_inj_opt = c10::nullopt;
  __half* out_inj_ptr = nullptr;
  if (use_combine_out) {
    auto inj = torch::empty({M, 4}, residual.options());
    out_inj_ptr = reinterpret_cast<__half*>(inj.data_ptr<at::Half>());
    out_inj_opt = inj;
  }

  const __half* p_prev = has_combine ? reinterpret_cast<const __half*>(prev_out_opt->data_ptr<at::Half>()) : nullptr;
  const __half* p_res = reinterpret_cast<const __half*>(residual.data_ptr<at::Half>());
  const __half* p_pinj = has_inj ? reinterpret_cast<const __half*>(prev_inj_opt->data_ptr<at::Half>()) : nullptr;
  const __half* p_nw = reinterpret_cast<const __half*>(norm_w.data_ptr<at::Half>());
  __half* p_ores = reinterpret_cast<__half*>(out_res.data_ptr<at::Half>());
  __half* p_xn = reinterpret_cast<__half*>(xn_scratch.data_ptr<at::Half>());
  const uint8_t* p_wd = wd_packed.data_ptr<uint8_t>();
  const uint4* p_wde = reinterpret_cast<const uint4*>(wd_escapes.data_ptr<int16_t>());
  const uint32_t wd_bx4 = static_cast<uint32_t>(wd_eb) * 0x01010101u;
  const uint8_t* p_wu = wu_packed.data_ptr<uint8_t>();
  const uint4* p_wue = reinterpret_cast<const uint4*>(wu_escapes.data_ptr<int16_t>());
  const uint32_t wu_bx4 = static_cast<uint32_t>(wu_eb) * 0x01010101u;
  __half* p_oblk = reinterpret_cast<__half*>(out_blk.data_ptr<at::Half>());
  __half* p_lrl = reinterpret_cast<__half*>(lr_local_buf.data_ptr<at::Half>());
  float* p_ws = ws_down.data_ptr<float>();
  int32_t* p_td = td_down.data_ptr<int32_t>();
  auto* p_sync = reinterpret_cast<uint32_t*>(d_sync_ptr);
  auto* p_ppp = reinterpret_cast<uint4*>(peer_sm_pp_ptr);
  auto* p_lpp = reinterpret_cast<uint4*>(local_sm_pp_ptr);
  auto* p_plr = reinterpret_cast<uint4*>(sm_peer_lr_ptr);
  auto* p_llr = reinterpret_cast<uint4*>(sm_local_lr_ptr);
  auto* p_pout = reinterpret_cast<uint4*>(sm_peer_out_ptr);
  auto* p_lout = reinterpret_cast<uint4*>(sm_local_out_ptr);
  auto* p_ppseq = reinterpret_cast<uint32_t*>(d_sm_pp_seq_ptr);
  auto* p_hcseq = reinterpret_cast<uint32_t*>(d_sm_hc_seq_ptr);

#define LAUNCH_SM_HC_MG(HC, HI, UCO, PP, MG) \
  fused_hc_tp2_smallm_1k_kernel<HC, HI, UCO, PP, MG><<<hvllm::kHcFusedGridCtas, 256, 0, stream>>>( \
      p_prev, p_res, p_pinj, p_nw, p_ores, p_xn, \
      p_wd, p_wde, wd_bx4, p_wu, p_wue, wu_bx4, \
      p_oblk, out_inj_ptr, p_lrl, p_ws, p_td, p_sync, \
      p_ppp, p_lpp, p_plr, p_llr, p_pout, p_lout, p_ppseq, p_hcseq, \
      M, static_cast<int>(tp_rank), static_cast<float>(eps))

#define LAUNCH_SM_HC(HC, HI, UCO, PP) \
  do { \
    if (M <= 8) { LAUNCH_SM_HC_MG(HC, HI, UCO, PP, 1); } \
    else if (M <= 16) { LAUNCH_SM_HC_MG(HC, HI, UCO, PP, 2); } \
    else { LAUNCH_SM_HC_MG(HC, HI, UCO, PP, 4); } \
  } while (0)

  if (has_combine) {
    if (has_inj) {
      if (use_combine_out) {
        if (prepushed) { LAUNCH_SM_HC(true, true, true, true); }
        else { LAUNCH_SM_HC(true, true, true, false); }
      } else {
        if (prepushed) { LAUNCH_SM_HC(true, true, false, true); }
        else { LAUNCH_SM_HC(true, true, false, false); }
      }
    } else {
      if (use_combine_out) {
        if (prepushed) { LAUNCH_SM_HC(true, false, true, true); }
        else { LAUNCH_SM_HC(true, false, true, false); }
      } else {
        if (prepushed) { LAUNCH_SM_HC(true, false, false, true); }
        else { LAUNCH_SM_HC(true, false, false, false); }
      }
    }
  } else {
    if (use_combine_out) { LAUNCH_SM_HC(false, false, true, false); }
    else { LAUNCH_SM_HC(false, false, false, false); }
  }
#undef LAUNCH_SM_HC
#undef LAUNCH_SM_HC_MG

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_res, out_blk, out_inj_opt};
}

}  // namespace sm75_hc_fused

#include "hc_tp2_medm_v2.cuh"

namespace sm75_hc_fused {

std::tuple<torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>> fused_hc_tp2_medm_v2_launch(
    c10::optional<torch::Tensor> prev_out_opt,
    torch::Tensor residual,
    c10::optional<torch::Tensor> prev_inj_opt,
    torch::Tensor norm_w,
    torch::Tensor wd_packed, torch::Tensor wd_escapes, int64_t wd_eb,
    torch::Tensor wu_packed, torch::Tensor wu_escapes, int64_t wu_eb,
    bool use_combine_out,
    bool prepushed,
    torch::Tensor xn_scratch,
    torch::Tensor lr_local_buf,
    torch::Tensor ws_down,
    torch::Tensor td_down,
    uint64_t d_sync_ptr,
    uint64_t peer_sm_pp_ptr,
    uint64_t local_sm_pp_ptr,
    uint64_t sm_peer_lr_ptr,
    uint64_t sm_local_lr_ptr,
    uint64_t sm_peer_out_ptr,
    uint64_t sm_local_out_ptr,
    uint64_t d_sm_pp_seq_ptr,
    uint64_t d_sm_hc_seq_ptr,
    int64_t tp_rank,
    double eps) {
  const c10::cuda::CUDAGuard guard(residual.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const int M = static_cast<int>(residual.size(0));
  TORCH_CHECK(M >= 1 && M <= hvllm::kMaxSmHcTokens, "fused_hc_tp2_medm_v2 supports 1 <= M <= 32");
  const bool has_combine = prev_out_opt.has_value() && prev_out_opt->defined();
  const bool has_inj = has_combine && prev_inj_opt.has_value() && prev_inj_opt->defined();

  torch::Tensor out_res = has_combine ? torch::empty_like(residual) : residual;
  torch::Tensor out_blk = torch::empty({M, 2048}, residual.options());
  c10::optional<torch::Tensor> out_inj_opt = c10::nullopt;
  __half* out_inj_ptr = nullptr;
  if (use_combine_out) {
    auto inj = torch::empty({M, 4}, residual.options());
    out_inj_ptr = reinterpret_cast<__half*>(inj.data_ptr<at::Half>());
    out_inj_opt = inj;
  }

  const __half* p_prev = has_combine ? reinterpret_cast<const __half*>(prev_out_opt->data_ptr<at::Half>()) : nullptr;
  const __half* p_res = reinterpret_cast<const __half*>(residual.data_ptr<at::Half>());
  const __half* p_pinj = has_inj ? reinterpret_cast<const __half*>(prev_inj_opt->data_ptr<at::Half>()) : nullptr;
  const __half* p_nw = reinterpret_cast<const __half*>(norm_w.data_ptr<at::Half>());
  __half* p_ores = reinterpret_cast<__half*>(out_res.data_ptr<at::Half>());
  __half* p_xn = reinterpret_cast<__half*>(xn_scratch.data_ptr<at::Half>());
  const uint8_t* p_wd = wd_packed.data_ptr<uint8_t>();
  const uint4* p_wde = reinterpret_cast<const uint4*>(wd_escapes.data_ptr<int16_t>());
  const uint32_t wd_bx4 = static_cast<uint32_t>(wd_eb) * 0x01010101u;
  const uint8_t* p_wu = wu_packed.data_ptr<uint8_t>();
  const uint4* p_wue = reinterpret_cast<const uint4*>(wu_escapes.data_ptr<int16_t>());
  const uint32_t wu_bx4 = static_cast<uint32_t>(wu_eb) * 0x01010101u;
  __half* p_oblk = reinterpret_cast<__half*>(out_blk.data_ptr<at::Half>());
  __half* p_lrl = reinterpret_cast<__half*>(lr_local_buf.data_ptr<at::Half>());
  float* p_ws = ws_down.data_ptr<float>();
  int32_t* p_td = td_down.data_ptr<int32_t>();
  auto* p_sync = reinterpret_cast<uint32_t*>(d_sync_ptr);
  auto* p_ppp = reinterpret_cast<uint4*>(peer_sm_pp_ptr);
  auto* p_lpp = reinterpret_cast<uint4*>(local_sm_pp_ptr);
  auto* p_plr = reinterpret_cast<uint4*>(sm_peer_lr_ptr);
  auto* p_llr = reinterpret_cast<uint4*>(sm_local_lr_ptr);
  auto* p_pout = reinterpret_cast<uint4*>(sm_peer_out_ptr);
  auto* p_lout = reinterpret_cast<uint4*>(sm_local_out_ptr);
  auto* p_ppseq = reinterpret_cast<uint32_t*>(d_sm_pp_seq_ptr);
  auto* p_hcseq = reinterpret_cast<uint32_t*>(d_sm_hc_seq_ptr);

#define LAUNCH_V2_MG(HC, HI, UCO, PP, MG) \
  fused_hc_tp2_medm_v2_kernel<HC, HI, UCO, PP, MG><<<hvllm::kHcFusedGridCtas, 256, 0, stream>>>( \
      p_prev, p_res, p_pinj, p_nw, p_ores, p_xn, \
      p_wd, p_wde, wd_bx4, p_wu, p_wue, wu_bx4, \
      p_oblk, out_inj_ptr, p_lrl, p_ws, p_td, p_sync, \
      p_ppp, p_lpp, p_plr, p_llr, p_pout, p_lout, p_ppseq, p_hcseq, \
      M, static_cast<int>(tp_rank), static_cast<float>(eps))

#define LAUNCH_V2(HC, HI, UCO, PP) \
  do { \
    if (M <= 16) { LAUNCH_V2_MG(HC, HI, UCO, PP, 2); } \
    else { LAUNCH_V2_MG(HC, HI, UCO, PP, 4); } \
  } while (0)

  if (has_combine) {
    if (has_inj) {
      if (use_combine_out) {
        if (prepushed) { LAUNCH_V2(true, true, true, true); }
        else { LAUNCH_V2(true, true, true, false); }
      } else {
        if (prepushed) { LAUNCH_V2(true, true, false, true); }
        else { LAUNCH_V2(true, true, false, false); }
      }
    } else {
      if (use_combine_out) {
        if (prepushed) { LAUNCH_V2(true, false, true, true); }
        else { LAUNCH_V2(true, false, true, false); }
      } else {
        if (prepushed) { LAUNCH_V2(true, false, false, true); }
        else { LAUNCH_V2(true, false, false, false); }
      }
    }
  } else {
    if (use_combine_out) { LAUNCH_V2(false, false, true, false); }
    else { LAUNCH_V2(false, false, false, false); }
  }
#undef LAUNCH_V2
#undef LAUNCH_V2_MG

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_res, out_blk, out_inj_opt};
}

bool is_supported_on_device() {
  return hvllm::can_launch_resident_grid(
             fused_hc_tp2_m1_1k_kernel<true, true, true>, 256, hvllm::kHcFusedGridCtas) &&
         hvllm::can_launch_resident_grid(
             fused_hc_tp2_smallm_1k_kernel<true, true, true, true, 1>, 256, hvllm::kHcFusedGridCtas) &&
         hvllm::can_launch_resident_grid(
             fused_hc_tp2_smallm_1k_kernel<true, true, true, true, 2>, 256, hvllm::kHcFusedGridCtas) &&
         hvllm::can_launch_resident_grid(
             fused_hc_tp2_smallm_1k_kernel<true, true, true, true, 4>, 256, hvllm::kHcFusedGridCtas) &&
         hvllm::can_launch_resident_grid(
             fused_hc_tp2_medm_v2_kernel<true, true, true, true, 2>, 256, hvllm::kHcFusedGridCtas) &&
         hvllm::can_launch_resident_grid(
             fused_hc_tp2_medm_v2_kernel<true, true, true, true, 4>, 256, hvllm::kHcFusedGridCtas);
}

}  // namespace sm75_hc_fused

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("is_supported_on_device", &sm75_hc_fused::is_supported_on_device,
        "Verify cooperative grid residency for 68-CTA fused HC kernels on active GPU");
  m.def("fused_hc_tp2_m1_1k", &sm75_hc_fused::fused_hc_tp2_m1_1k_launch,
        "Single-kernel 68-CTA fused M=1 Combine+Norm+HC_Down+HC_Up (TP2, 0-ULP)");
  m.def("fused_hc_tp2_smallm_1k", &sm75_hc_fused::fused_hc_tp2_smallm_1k_launch,
        "Single-kernel 68-CTA fused M=1..32 Combine+Norm+HC_Down+HC_Up (TP2, 0-ULP)");
  m.def("fused_hc_tp2_medm_v2", &sm75_hc_fused::fused_hc_tp2_medm_v2_launch,
        "Phase 9 SMEM-staged bank-conflict-free M=1..32 Fused HC-TP2 V2 (0-ULP)");
}
