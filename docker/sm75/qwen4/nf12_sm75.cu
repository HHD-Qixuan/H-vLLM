// SPDX-License-Identifier: Apache-2.0
// Native SM75 (Turing / RTX 2080 Ti) Bit-Exact Lossless FP16-NF12 Linear Kernels:
//   - 100% 0-ULP bit-exact encode/decode for any FP16 matrix (N % 16 == 0, K % 64 == 0).
//   - Optimized for BF16-origin FP16 weights where low 3 FP16 mantissa bits are 0.
//   - Fused register-level decode (ZERO VRAM write-back) for:
//       * M == 1      : SIMT FP32-accumulated GEMV (1-row & 4-row variants)
//       * 2 <= M <= 32: Native SM75 Tensor Core mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32
//       * M > 32      : Fast row-slice decode to FP16 + cuBLAS GEMM fallback

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <vector>

#include "hvllm_arch.cuh"
#include "hvllm_doorbell.cuh"

namespace nf12_sm75 {

constexpr int kSuperAtomBytes = 1536;  // 16 rows x 64 cols x 1.5 bytes
constexpr int kPlaneBytes = 512;       // 32 lanes x 16 bytes

struct Group {
  uint32_t meta;
  uint32_t lo0;
  uint32_t lo1;
};

__host__ __device__ __forceinline__ uint32_t exp_base_x4(uint32_t exp_base) {
  return exp_base * 0x01010101u;
}

// ---------------------------------------------------------------------------
// Core bit-exact FP16-NF12 decode (branch-free on the common path).
// Each decoded r[k] holds two exact IEEE-754 FP16 values (half2).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void decode_fp16_bulk(const Group& g, uint32_t base_x4, uint32_t (&r)[4]) {
  const uint32_t m = g.meta;
  // a: low nibble of each byte -> bit 3 = S, bits 2..0 = o1 -> hi = (S << 4) | (B + o1)
  // b: high nibble of each byte -> bit 7 = S, bits 6..4 = o1 -> hi = (S << 4) | (B + o1)
  const uint32_t a = ((m & 0x08080808u) << 1) | ((m & 0x07070707u) + base_x4);
  const uint32_t b = ((m & 0x80808080u) >> 3) | (((m >> 4) & 0x07070707u) + base_x4);
  const uint32_t p0 = __byte_perm(a, b, 0x5140);
  const uint32_t p1 = __byte_perm(a, b, 0x7362);
  r[0] = __byte_perm(g.lo0, p0, 0x5140) << 3;
  r[1] = __byte_perm(g.lo0, p0, 0x7362) << 3;
  r[2] = __byte_perm(g.lo1, p1, 0x5140) << 3;
  r[3] = __byte_perm(g.lo1, p1, 0x7362) << 3;
}

__device__ __forceinline__ void decode_fp16_group_any_lane(
    const Group& g, uint32_t base_x4, const uint4* __restrict__ escapes, uint32_t (&r)[4]) {
  decode_fp16_bulk(g, base_x4, r);
  if (__builtin_expect(g.meta == 0u, 0)) {
    const uint4 v = __ldg(escapes + g.lo0);
    r[0] = v.x;
    r[1] = v.y;
    r[2] = v.z;
    r[3] = v.w;
  }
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

__device__ __forceinline__ void decode_fp16_row_fragments_4(
    const uint4 (&p)[3], uint32_t base_x4, const uint4* __restrict__ escapes, bool upper, uint32_t (&values)[4][2]) {
  const Group groups[4] = {
      {p[0].x, p[1].x, p[1].y},
      {p[0].y, p[1].z, p[1].w},
      {p[0].z, p[2].x, p[2].y},
      {p[0].w, p[2].z, p[2].w},
  };
  const uint32_t sel = upper ? 0x7362 : 0x5140;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const Group& g = groups[j];
    const uint32_t m = g.meta;
    const uint32_t a = ((m & 0x08080808u) << 1) | ((m & 0x07070707u) + base_x4);
    const uint32_t b = ((m & 0x80808080u) >> 3) | (((m >> 4) & 0x07070707u) + base_x4);
    values[j][0] = __byte_perm(g.lo0, __byte_perm(a, b, 0x5140), sel) << 3;
    values[j][1] = __byte_perm(g.lo1, __byte_perm(a, b, 0x7362), sel) << 3;
    if (__builtin_expect(m == 0u, 0)) {
      const uint4 orig = __ldg(escapes + g.lo0);
      values[j][0] = upper ? orig.y : orig.x;
      values[j][1] = upper ? orig.w : orig.z;
    }
  }
}

__device__ __forceinline__ bool encode_fp16_group(const uint16_t (&slots)[8], uint32_t exp_base, Group& out) {
  uint32_t meta = 0, lo0 = 0, lo1 = 0;
  const uint32_t lo_e = 2u * exp_base;
  const uint32_t hi_e = lo_e + 15u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t h = slots[i];
    if ((h & 7u) != 0u) return false;
    const uint32_t e = (h >> 10) & 31u;
    if (e < lo_e || e > hi_e) return false;
    const uint32_t s = h >> 15;
    const uint32_t o1 = (e - lo_e) >> 1;
    const uint32_t nib = (s << 3) | o1;
    const int j = i >> 1;
    meta |= (i & 1) ? (nib << (8 * j + 4)) : (nib << (8 * j));
    const uint32_t lo = (h >> 3) & 0xffu;
    if (i < 4)
      lo0 |= lo << (8 * i);
    else
      lo1 |= lo << (8 * (i - 4));
  }
  if (meta == 0u) return false;
  out = Group{meta, lo0, lo1};
  return true;
}

// ---------------------------------------------------------------------------
// 1. GPU Encoder (Analyze + Pack) & Decoder
// ---------------------------------------------------------------------------
__global__ void analyze_escapes_kernel(
    const uint16_t* __restrict__ w, int N, int K, unsigned long long* __restrict__ counts) {
  const int nb_total = N / 16;
  const int kb_total = K / 64;
  const int sa_idx = blockIdx.x;
  const int total_sa = nb_total * kb_total;
  if (sa_idx >= total_sa) return;

  const int nb = sa_idx / kb_total;
  const int kb = sa_idx % kb_total;
  const int lane = threadIdx.x & 31;
  const int atom = threadIdx.x >> 5;  // 0..3 (128 threads = 1 super-atom)
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = nb * 16 + g;
  const int r1 = r0 + 8;
  const int c0 = kb * 64 + atom * 16 + 2 * t;
  const int c1 = c0 + 8;

  uint16_t slots[8];
  slots[0] = w[(size_t)r0 * K + c0];
  slots[1] = w[(size_t)r0 * K + c0 + 1];
  slots[2] = w[(size_t)r1 * K + c0];
  slots[3] = w[(size_t)r1 * K + c0 + 1];
  slots[4] = w[(size_t)r0 * K + c1];
  slots[5] = w[(size_t)r0 * K + c1 + 1];
  slots[6] = w[(size_t)r1 * K + c1];
  slots[7] = w[(size_t)r1 * K + c1 + 1];

  __shared__ unsigned int sh[9];
  if (threadIdx.x < 9) sh[threadIdx.x] = 0;
  __syncthreads();

#pragma unroll
  for (uint32_t B = 0; B <= 8; ++B) {
    Group grp;
    int esc = encode_fp16_group(slots, B, grp) ? 0 : 1;
    unsigned int ballot = __ballot_sync(0xffffffffu, esc);
    if (lane == 0) atomicAdd(&sh[B], __popc(ballot));
  }
  __syncthreads();
  if (threadIdx.x < 9 && sh[threadIdx.x] > 0) {
    atomicAdd(&counts[threadIdx.x], static_cast<unsigned long long>(sh[threadIdx.x]));
  }
}

__global__ void count_escapes_per_sa_kernel(
    const uint16_t* __restrict__ w, int N, int K, uint32_t exp_base, uint32_t* __restrict__ sa_esc_counts) {
  const int kb_total = K / 64;
  const int sa_idx = blockIdx.x;
  const int nb = sa_idx / kb_total;
  const int kb = sa_idx % kb_total;
  const int lane = threadIdx.x & 31;
  const int atom = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = nb * 16 + g;
  const int r1 = r0 + 8;
  const int c0 = kb * 64 + atom * 16 + 2 * t;
  const int c1 = c0 + 8;

  uint16_t slots[8] = {
      w[(size_t)r0 * K + c0],     w[(size_t)r0 * K + c0 + 1],
      w[(size_t)r1 * K + c0],     w[(size_t)r1 * K + c0 + 1],
      w[(size_t)r0 * K + c1],     w[(size_t)r0 * K + c1 + 1],
      w[(size_t)r1 * K + c1],     w[(size_t)r1 * K + c1 + 1],
  };
  Group grp;
  int esc = encode_fp16_group(slots, exp_base, grp) ? 0 : 1;
  unsigned int mask = __ballot_sync(0xffffffffu, esc);
  __shared__ uint32_t warp_cnt[4];
  if (lane == 0) warp_cnt[atom] = __popc(mask);
  __syncthreads();
  if (threadIdx.x == 0) {
    sa_esc_counts[sa_idx] = warp_cnt[0] + warp_cnt[1] + warp_cnt[2] + warp_cnt[3];
  }
}

__global__ void encode_pack_kernel(
    const uint16_t* __restrict__ w, int N, int K, uint32_t exp_base,
    const int64_t* __restrict__ sa_esc_offsets,
    uint8_t* __restrict__ packed, uint4* __restrict__ escapes) {
  const int kb_total = K / 64;
  const int sa_idx = blockIdx.x;
  const int nb = sa_idx / kb_total;
  const int kb = sa_idx % kb_total;
  const int lane = threadIdx.x & 31;
  const int atom = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = nb * 16 + g;
  const int r1 = r0 + 8;
  const int c0 = kb * 64 + atom * 16 + 2 * t;
  const int c1 = c0 + 8;

  uint16_t slots[8] = {
      w[(size_t)r0 * K + c0],     w[(size_t)r0 * K + c0 + 1],
      w[(size_t)r1 * K + c0],     w[(size_t)r1 * K + c0 + 1],
      w[(size_t)r0 * K + c1],     w[(size_t)r0 * K + c1 + 1],
      w[(size_t)r1 * K + c1],     w[(size_t)r1 * K + c1 + 1],
  };
  Group grp;
  const bool ok = encode_fp16_group(slots, exp_base, grp);
  const unsigned int esc_mask = __ballot_sync(0xffffffffu, !ok);
  __shared__ uint32_t warp_cnt[4];
  if (lane == 0) warp_cnt[atom] = __popc(esc_mask);
  __syncthreads();

  if (!ok) {
    uint32_t prior_warps = 0;
    for (int a = 0; a < atom; ++a) prior_warps += warp_cnt[a];
    const uint32_t prior_lanes = __popc(esc_mask & ((1u << lane) - 1u));
    const uint32_t esc_id = static_cast<uint32_t>(sa_esc_offsets[sa_idx]) + prior_warps + prior_lanes;
    grp.meta = 0u;
    grp.lo0 = esc_id;
    grp.lo1 = 0u;
    uint4 raw;
    raw.x = static_cast<uint32_t>(slots[0]) | (static_cast<uint32_t>(slots[1]) << 16);
    raw.y = static_cast<uint32_t>(slots[2]) | (static_cast<uint32_t>(slots[3]) << 16);
    raw.z = static_cast<uint32_t>(slots[4]) | (static_cast<uint32_t>(slots[5]) << 16);
    raw.w = static_cast<uint32_t>(slots[6]) | (static_cast<uint32_t>(slots[7]) << 16);
    escapes[esc_id] = raw;
  }

  uint8_t* sa_base = packed + static_cast<size_t>(sa_idx) * kSuperAtomBytes;
  *reinterpret_cast<uint32_t*>(sa_base + lane * 16 + atom * 4) = grp.meta;
  const int plane = (atom < 2) ? 1 : 2;
  const int pair = atom & 1;
  uint32_t* lo_dst = reinterpret_cast<uint32_t*>(sa_base + plane * kPlaneBytes + lane * 16 + pair * 8);
  lo_dst[0] = grp.lo0;
  lo_dst[1] = grp.lo1;
}

__global__ void __launch_bounds__(128) decode_fp16_kernel(
    const uint8_t* __restrict__ packed, const uint4* __restrict__ escapes, uint32_t base_x4,
    int row_block_offset, int K, int total_sa, uint16_t* __restrict__ out) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int local_sa = blockIdx.x * 4 + warp_id;
  if (local_sa >= total_sa) return;

  const int kb_total = K / 64;
  const int local_nb = local_sa / kb_total;
  const int kb = local_sa % kb_total;
  const int global_sa = (row_block_offset + local_nb) * kb_total + kb;
  const uint8_t* sa_base = packed + static_cast<size_t>(global_sa) * kSuperAtomBytes + lane * 16;

  uint4 p[3];
  p[0] = __ldg(reinterpret_cast<const uint4*>(sa_base));
  p[1] = __ldg(reinterpret_cast<const uint4*>(sa_base + kPlaneBytes));
  p[2] = __ldg(reinterpret_cast<const uint4*>(sa_base + 2 * kPlaneBytes));

  uint32_t a[4][4];
  decode_fp16_fragments_4(p, base_x4, escapes, a);

  // Stage through 16-byte-aligned conflict-free SMEM (row stride 36 uint32 = 144B)
  // so global stores are 100% 128B coalesced uint4 cache-line writes.
  __shared__ uint32_t smem[4][16][36];
  const int g = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int atom = 0; atom < 4; ++atom) {
    const int c0 = atom * 8 + t;
    smem[warp_id][g][c0] = a[atom][0];
    smem[warp_id][g + 8][c0] = a[atom][1];
    smem[warp_id][g][c0 + 4] = a[atom][2];
    smem[warp_id][g + 8][c0 + 4] = a[atom][3];
  }
  __syncwarp();

  const int r_sub = lane >> 3;   // 0..3
  const int u4_col = lane & 7;   // 0..7 -> 128B full row per 8 lanes
  const int k_u4 = K >> 3;
  uint4* out_base = reinterpret_cast<uint4*>(out) +
                    static_cast<size_t>(local_nb * 16 + r_sub) * k_u4 + kb * 8 + u4_col;
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int r = step * 4 + r_sub;
    const uint4 v = *reinterpret_cast<const uint4*>(&smem[warp_id][r][u4_col * 4]);
    out_base[static_cast<size_t>(step * 4) * k_u4] = v;
  }
}

// ---------------------------------------------------------------------------
// 2. M == 1 SIMT FP32-Accumulated GEMV (4-row and 1-row kernels)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float2 half2_to_float2(uint32_t packed_h2) {
  const __half2 h2 = *reinterpret_cast<const __half2*>(&packed_h2);
  return __half22float2(h2);
}

__device__ __forceinline__ uint32_t prepush_clear_pos_zero_u16x2(uint32_t v) {
  uint32_t lo = v & 0xFFFFu;
  uint32_t hi = v & 0xFFFF0000u;
  lo = (lo == 0u) ? 0x8000u : lo;
  hi = (hi == 0u) ? 0x80000000u : hi;
  return lo | hi;
}

__device__ __forceinline__ uint4 prepush_clear_pos_zero_u4(uint4 v) {
  v.x = prepush_clear_pos_zero_u16x2(v.x);
  v.y = prepush_clear_pos_zero_u16x2(v.y);
  v.z = prepush_clear_pos_zero_u16x2(v.z);
  v.w = prepush_clear_pos_zero_u16x2(v.w);
  return v;
}

__device__ __forceinline__ void prepush_st_volatile_u32(uint32_t* ptr, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"(ptr), "r"(v));
}

__device__ __forceinline__ void prepush_st_volatile_u4(uint4* ptr, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};"
               :: "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr));
}

template <int Warps, bool PREPUSH = false>
__global__ void __launch_bounds__(Warps * 32) gemv_four_rows_sm75(
    const __half* __restrict__ x, const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes, uint32_t base_x4, int kb,
    const __half* __restrict__ bias, __half* __restrict__ output,
    uint32_t* __restrict__ peer_prepush_u32 = nullptr,
    const uint32_t* __restrict__ d_prepush_seq = nullptr) {
  constexpr int Parts = Warps * 4;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int part = threadIdx.x >> 3;
  const int packed_lane = (blockIdx.x & 3) * 8 + (lane & 7);
  const uint8_t* first =
      weights + static_cast<size_t>(blockIdx.x / 4) * kb * kSuperAtomBytes + packed_lane * 16;

  float sums[2][2]{};
  uint4 loaded[3];
  if (part < kb) {
    const uint8_t* ptr = first + static_cast<size_t>(part) * kSuperAtomBytes;
    loaded[0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
    loaded[1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
    loaded[2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
  }

  for (int p = part; p < kb; p += Parts) {
    uint32_t values[4][4];
    decode_fp16_fragments_4(loaded, base_x4, escapes, values);
    if (p + Parts < kb) {
      const uint8_t* ptr = first + static_cast<size_t>(p + Parts) * kSuperAtomBytes;
      loaded[0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
      loaded[1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      loaded[2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = p * 64 + j * 16 + 2 * (lane & 3);
      const float2 xa = __half22float2(__ldg(reinterpret_cast<const __half2*>(x + col)));
      const float2 xb = __half22float2(__ldg(reinterpret_cast<const __half2*>(x + col + 8)));
#pragma unroll
      for (int row = 0; row < 2; ++row) {
        const float2 wa = half2_to_float2(values[j][row]);
        const float2 wb = half2_to_float2(values[j][row + 2]);
        sums[row][0] = __fmaf_rn(wa.x, xa.x, sums[row][0]);
        sums[row][1] = __fmaf_rn(wa.y, xa.y, sums[row][1]);
        sums[row][0] = __fmaf_rn(wb.x, xb.x, sums[row][0]);
        sums[row][1] = __fmaf_rn(wb.y, xb.y, sums[row][1]);
      }
    }
  }

  __shared__ float partial[Warps][4];
#pragma unroll
  for (int row = 0; row < 2; ++row) {
    float sum = sums[row][0] + sums[row][1];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 8);
    sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    if (lane < 8 && (lane & 3) == 0) partial[warp][(lane >> 2) + row * 2] = sum;
  }
  __syncthreads();
  if (threadIdx.x < 4) {
    const int col = threadIdx.x;
    float sum = partial[0][col];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sum += partial[w][col];
    const int n = (blockIdx.x / 4) * 16 + (blockIdx.x & 3) * 2 + (col & 1) + (col >> 1) * 8;
    if (bias != nullptr) sum += __half2float(bias[n]);
    const __half h = __float2half_rn(sum);
    output[n] = h;
    if constexpr (PREPUSH) {
      const uint32_t lo16 = static_cast<uint32_t>(__half_as_ushort(h));
      const uint32_t hi16 = __shfl_xor_sync(0xFu, lo16, 1);
      if ((col & 1) == 0) {
        const uint32_t seq = d_prepush_seq[0];
        const uint32_t packed = prepush_clear_pos_zero_u16x2(lo16 | (hi16 << 16));
        prepush_st_volatile_u32(
            peer_prepush_u32 + static_cast<size_t>(seq & 3U) * 1024 + (n >> 1),
            packed);
      }
    }
  }
}

template <int Warps>
__global__ void __launch_bounds__(Warps * 32) gemv_one_row_sm75(
    const __half* __restrict__ x, const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes, uint32_t base_x4, int kb,
    const __half* __restrict__ bias, __half* __restrict__ output) {
  constexpr int Parts = Warps * 8;
  const int lane = threadIdx.x & 31;
  const int part = threadIdx.x >> 2;
  const bool upper = (blockIdx.x & 8) != 0;
  const int packed_lane = (blockIdx.x & 7) * 4 + (lane & 3);
  const uint8_t* first =
      weights + static_cast<size_t>(blockIdx.x / 16) * kb * kSuperAtomBytes + packed_lane * 16;

  uint4 loaded[3];
  uint32_t values[4][2];
  float sum0 = 0.0f, sum1 = 0.0f;

  if (part < kb) {
    const uint8_t* ptr = first + static_cast<size_t>(part) * kSuperAtomBytes;
    loaded[0] = __ldg(reinterpret_cast<const uint4*>(ptr));
    loaded[1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
    loaded[2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    decode_fp16_row_fragments_4(loaded, base_x4, escapes, upper, values);
  }

  for (int p = part; p < kb; p += Parts) {
    if (p + Parts < kb) {
      const uint8_t* ptr = first + static_cast<size_t>(p + Parts) * kSuperAtomBytes;
      loaded[0] = __ldg(reinterpret_cast<const uint4*>(ptr));
      loaded[1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      loaded[2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = p * 64 + j * 16 + 2 * (lane & 3);
      const float2 xa = __half22float2(__ldg(reinterpret_cast<const __half2*>(x + col)));
      const float2 xb = __half22float2(__ldg(reinterpret_cast<const __half2*>(x + col + 8)));
      const float2 wa = half2_to_float2(values[j][0]);
      const float2 wb = half2_to_float2(values[j][1]);
      sum0 = __fmaf_rn(wa.x, xa.x, sum0);
      sum1 = __fmaf_rn(wa.y, xa.y, sum1);
      sum0 = __fmaf_rn(wb.x, xb.x, sum0);
      sum1 = __fmaf_rn(wb.y, xb.y, sum1);
    }
    if (p + Parts < kb) decode_fp16_row_fragments_4(loaded, base_x4, escapes, upper, values);
  }

  float sum = sum0 + sum1;
#pragma unroll
  for (int s = 1; s < 32; s <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, s);
  __shared__ float partial[Warps];
  if (lane == 0) partial[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    sum = partial[0];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sum += partial[w];
    if (bias != nullptr) sum += __half2float(bias[blockIdx.x]);
    output[blockIdx.x] = __float2half_rn(sum);
  }
}

// ---------------------------------------------------------------------------
// 3. Small-M (2 <= M <= 32) Native SM75 Tensor Core mma.sync.m16n8k8 Kernel
//    Zero shared memory weight staging; direct register decode -> MMA!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void mma_fp16_1688(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(b0));
}

template <int Warps, int MGroups, bool PREPUSH = false>
__global__ void __launch_bounds__(Warps * 32) small_m_mma_sm75(
    const __half* __restrict__ x, int64_t ldx, int m,
    const uint8_t* __restrict__ weights, const uint4* __restrict__ escapes,
    uint32_t base_x4, int kb, const __half* __restrict__ bias,
    __half* __restrict__ y, int64_t ldy,
    uint4* __restrict__ peer_sm_pp_u4 = nullptr,
    const uint32_t* __restrict__ d_sm_pp_seq = nullptr) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tile = blockIdx.x;  // 16 output rows per CTA
  const uint8_t* first =
      weights + (static_cast<size_t>(tile) * kb + warp) * kSuperAtomBytes + lane * 16;

  uint4 ring[2][3];
  float acc[MGroups][4]{};

#pragma unroll
  for (int d = 0; d < 2; ++d) {
    if (warp + d * Warps < kb) {
      const uint8_t* ptr = first + static_cast<size_t>(d * Warps) * kSuperAtomBytes;
      ring[d][0] = __ldg(reinterpret_cast<const uint4*>(ptr));
      ring[d][1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      ring[d][2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
  }

  // Precompute token base pointers per MGroup (8 tokens per group)
  const __half* x_ptrs[MGroups];
  const int g = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int tok = min(mg * 8 + g, m - 1);
    x_ptrs[mg] = x + static_cast<size_t>(tok) * ldx + 2 * t;
  }

  for (int step = 0; warp + step * Warps < kb; step += 2) {
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      const int p = warp + (step + d) * Warps;
      if (p < kb) {
        uint32_t a[4][4];
        decode_fp16_fragments_4(ring[d], base_x4, escapes, a);
        if (p + 2 * Warps < kb) {
          const uint8_t* ptr = first + static_cast<size_t>((step + d + 2) * Warps) * kSuperAtomBytes;
          ring[d][0] = __ldg(reinterpret_cast<const uint4*>(ptr));
          ring[d][1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
          ring[d][2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
        }
#pragma unroll
        for (int atom = 0; atom < 4; ++atom) {
          const int k_off = p * 64 + atom * 16;
#pragma unroll
          for (int mg = 0; mg < MGroups; ++mg) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_ptrs[mg] + k_off);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_ptrs[mg] + k_off + 8);
            mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], b0);
            mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], b1);
          }
        }
      }
    }
  }

  // Transpose & reduce across warps in shared memory (1 group of 8 tokens at a time to save SMEM)
  __shared__ float partial[Warps][8][20];
  __shared__ __align__(16) __half s_pp_out[8][16];
  const int row = g;
  const int tok_in_g = 2 * t;
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    partial[warp][tok_in_g][row] = acc[mg][0];
    partial[warp][tok_in_g + 1][row] = acc[mg][1];
    partial[warp][tok_in_g][row + 8] = acc[mg][2];
    partial[warp][tok_in_g + 1][row + 8] = acc[mg][3];
    __syncthreads();
    const int m_rem = min(8, m - mg * 8);
    if (m_rem > 0) {
      for (int i = threadIdx.x; i < m_rem * 16; i += Warps * 32) {
        const int lt = i >> 4;
        const int col = i & 15;
        float sum = partial[0][lt][col];
#pragma unroll
        for (int w = 1; w < Warps; ++w) sum += partial[w][lt][col];
        const int n = tile * 16 + col;
        if (bias != nullptr) sum += __half2float(bias[n]);
        const __half hv = __float2half_rn(sum);
        if constexpr (PREPUSH) {
          s_pp_out[lt][col] = hv;
        } else {
          y[static_cast<size_t>(mg * 8 + lt) * ldy + n] = hv;
        }
      }
      if constexpr (PREPUSH) {
        __syncthreads();
        if (threadIdx.x < m_rem * 2) {
          const int lt = threadIdx.x >> 1;
          const int u2 = threadIdx.x & 1;
          const uint4 v = reinterpret_cast<const uint4*>(&s_pp_out[lt][0])[u2];
          reinterpret_cast<uint4*>(y + static_cast<size_t>(mg * 8 + lt) * ldy)[tile * 2 + u2] = v;
          const uint32_t seq = d_sm_pp_seq[0];
          const size_t pp_idx = (static_cast<size_t>(seq & 3U) * hvllm::kMaxSmHcTokens + mg * 8 + lt) * 256 + tile * 2 + u2;
          uint4 pv = v;
          auto fix_pz = [](uint32_t w) -> uint32_t {
            uint32_t lo = w & 0xFFFFu;
            uint32_t hi = w & 0xFFFF0000u;
            lo = (lo == 0u) ? 0x8000u : lo;
            hi = (hi == 0u) ? 0x80000000u : hi;
            return lo | hi;
          };
          pv.x = fix_pz(pv.x);
          pv.y = fix_pz(pv.y);
          pv.z = fix_pz(pv.z);
          pv.w = fix_pz(pv.w);
          asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};"
                       :: "r"(pv.x), "r"(pv.y), "r"(pv.z), "r"(pv.w), "l"(peer_sm_pp_u4 + pp_idx));
        }
      }
    }
    if constexpr (MGroups > 1) __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// Phase 8 Concurrency + Long-Suffix MedM (9 <= M <= 32) Zero-Spill NF12 MMA:
//   - NWarps warps tile along N (N_tile = NWarps * 16 rows/CTA -> 2x-4x fewer x reads).
//   - Cooperative 128-bit coalesced staging of x[M, 64] into bank-conflict-free SMEM
//     (stride 72 halfs -> bank = (4*g + t) mod 32 = lane, 0-way conflicts).
//   - Single weight buffer + zero cross-warp K-reduction -> ~64 regs/thr, zero spills.
// ---------------------------------------------------------------------------
template <int NWarps, int MGroups>
__global__ void __launch_bounds__(NWarps * 32) small_m_mma_medm_sm75(
    const __half* __restrict__ x, int64_t ldx, int m,
    const uint8_t* __restrict__ weights, const uint4* __restrict__ escapes,
    uint32_t base_x4, int kb, int grid_n, const __half* __restrict__ bias,
    __half* __restrict__ y, int64_t ldy) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int tile = blockIdx.x * NWarps + warp;
  const bool valid_tile = (tile < grid_n);

  union SmemBuf {
    __align__(16) __half x[2][MGroups * 8][72];
    __align__(16) __half out[NWarps][8][16];
  };
  __shared__ SmemBuf smem;

  const uint8_t* w_base =
      weights + static_cast<size_t>(tile) * kb * kSuperAtomBytes + lane * 16;

  const int total_v4 = m * 8;
  // Preload k-block 0 into smem.x[0] and first weight super-atom into registers
  for (int idx = tid; idx < total_v4; idx += NWarps * 32) {
    const int r = idx >> 3;
    const int c8 = idx & 7;
    *reinterpret_cast<uint4*>(&smem.x[0][r][c8 * 8]) =
        __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * ldx + c8 * 8));
  }
  uint4 w_cur[3];
  if (valid_tile && kb > 0) {
    w_cur[0] = __ldcs(reinterpret_cast<const uint4*>(w_base));
    w_cur[1] = __ldcs(reinterpret_cast<const uint4*>(w_base + kPlaneBytes));
    w_cur[2] = __ldcs(reinterpret_cast<const uint4*>(w_base + 2 * kPlaneBytes));
  }
  __syncthreads();

  int tok_idx[MGroups];
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    tok_idx[mg] = min(mg * 8 + g, m - 1);
  }
  float acc[MGroups][4]{};

  for (int p = 0; p < kb; ++p) {
    const int cur_buf = p & 1;
    const int nxt_buf = cur_buf ^ 1;
    uint4 w_nxt[3];
    if (p + 1 < kb) {
      const int k_next = (p + 1) * 64;
      for (int idx = tid; idx < total_v4; idx += NWarps * 32) {
        const int r = idx >> 3;
        const int c8 = idx & 7;
        *reinterpret_cast<uint4*>(&smem.x[nxt_buf][r][c8 * 8]) =
            __ldg(reinterpret_cast<const uint4*>(
                x + static_cast<size_t>(r) * ldx + k_next + c8 * 8));
      }
      if (valid_tile) {
        const uint8_t* wptr = w_base + static_cast<size_t>(p + 1) * kSuperAtomBytes;
        w_nxt[0] = __ldcs(reinterpret_cast<const uint4*>(wptr));
        w_nxt[1] = __ldcs(reinterpret_cast<const uint4*>(wptr + kPlaneBytes));
        w_nxt[2] = __ldcs(reinterpret_cast<const uint4*>(wptr + 2 * kPlaneBytes));
      }
    }
    if (valid_tile) {
      uint32_t a[4][4];
      decode_fp16_fragments_4(w_cur, base_x4, escapes, a);
#pragma unroll
      for (int atom = 0; atom < 4; ++atom) {
        const int col_a = atom * 16 + 2 * t;
#pragma unroll
        for (int mg = 0; mg < MGroups; ++mg) {
          const uint32_t* sxp =
              reinterpret_cast<const uint32_t*>(&smem.x[cur_buf][tok_idx[mg]][col_a]);
          const uint32_t b0 = sxp[0];
          const uint32_t b1 = sxp[4];
          mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], b0);
          mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], b1);
        }
      }
    }
    if (p + 1 < kb) {
      w_cur[0] = w_nxt[0];
      w_cur[1] = w_nxt[1];
      w_cur[2] = w_nxt[2];
      __syncthreads();
    }
  }

  __syncthreads();
  if (!valid_tile) return;

  const int n0 = tile * 16 + g;
  const int n1 = n0 + 8;
  const float b0 = (bias != nullptr) ? __half2float(bias[n0]) : 0.0f;
  const float b1 = (bias != nullptr) ? __half2float(bias[n1]) : 0.0f;

#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int m_rem = min(8, m - mg * 8);
    if (m_rem <= 0) break;
    smem.out[warp][2 * t][g] = __float2half_rn(acc[mg][0] + b0);
    smem.out[warp][2 * t + 1][g] = __float2half_rn(acc[mg][1] + b0);
    smem.out[warp][2 * t][g + 8] = __float2half_rn(acc[mg][2] + b1);
    smem.out[warp][2 * t + 1][g + 8] = __float2half_rn(acc[mg][3] + b1);
    __syncwarp();
    if (lane < m_rem * 2) {
      const int lt = lane >> 1;
      const int u2 = lane & 1;
      const uint4 v = reinterpret_cast<const uint4*>(&smem.out[warp][lt][0])[u2];
      reinterpret_cast<uint4*>(y + static_cast<size_t>(mg * 8 + lt) * ldy)[tile * 2 + u2] = v;
    }
    __syncwarp();
  }
}

__device__ __forceinline__ uint64_t pack_fp16_argmax_key(float val_fp32, int global_id) {
  // Match 0-ULP FP16 logit rounding (identical to small_m_mma_medm_sm75 + torch.argmax).
  float v = __half2float(__float2half_rn(val_fp32));
  if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f to +0.0f for deterministic tie-breaking
  const uint32_t vb = __float_as_uint(v);
  const uint32_t key_v = (vb & 0x80000000u) ? ~vb : (vb | 0x80000000u);
  const uint32_t inv_id = 0xFFFFFFFFu - static_cast<uint32_t>(global_id);
  return (static_cast<uint64_t>(key_v) << 32) | static_cast<uint64_t>(inv_id);
}

// 1-Pass Fused NF12 MedM LMHead Argmax (2 <= M <= 32, 0-ULP bit-exact to FP16 logits).
// Eliminates 16 MiB logits writeback + NVLink all-gather + 4-chunk Q4-MIPS re-scans.
template <int NWarps, int MGroups>
__global__ void __launch_bounds__(NWarps * 32) small_m_mma_medm_argmax_sm75(
    const __half* __restrict__ x, int64_t ldx, int m,
    const uint8_t* __restrict__ weights, const uint4* __restrict__ escapes,
    uint32_t base_x4, int kb, int grid_n, int valid_n, int vocab_start,
    unsigned long long* __restrict__ out_packed) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int tile = blockIdx.x * NWarps + warp;
  const bool valid_tile = (tile < grid_n);

  union SmemBuf {
    __align__(16) __half x[2][MGroups * 8][72];
    __align__(16) uint64_t argmax[NWarps][8];
  };
  __shared__ SmemBuf smem;

  const uint8_t* w_base =
      weights + static_cast<size_t>(tile) * kb * kSuperAtomBytes + lane * 16;

  const int total_v4 = m * 8;
  for (int idx = tid; idx < total_v4; idx += NWarps * 32) {
    const int r = idx >> 3;
    const int c8 = idx & 7;
    *reinterpret_cast<uint4*>(&smem.x[0][r][c8 * 8]) =
        __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * ldx + c8 * 8));
  }
  uint4 w_cur[3];
  if (valid_tile && kb > 0) {
    w_cur[0] = __ldcs(reinterpret_cast<const uint4*>(w_base));
    w_cur[1] = __ldcs(reinterpret_cast<const uint4*>(w_base + kPlaneBytes));
    w_cur[2] = __ldcs(reinterpret_cast<const uint4*>(w_base + 2 * kPlaneBytes));
  }
  __syncthreads();

  int tok_idx[MGroups];
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    tok_idx[mg] = min(mg * 8 + g, m - 1);
  }
  float acc[MGroups][4]{};

  for (int p = 0; p < kb; ++p) {
    const int cur_buf = p & 1;
    const int nxt_buf = cur_buf ^ 1;
    uint4 w_nxt[3];
    if (p + 1 < kb) {
      const int k_next = (p + 1) * 64;
      for (int idx = tid; idx < total_v4; idx += NWarps * 32) {
        const int r = idx >> 3;
        const int c8 = idx & 7;
        *reinterpret_cast<uint4*>(&smem.x[nxt_buf][r][c8 * 8]) =
            __ldg(reinterpret_cast<const uint4*>(
                x + static_cast<size_t>(r) * ldx + k_next + c8 * 8));
      }
      if (valid_tile) {
        const uint8_t* wptr = w_base + static_cast<size_t>(p + 1) * kSuperAtomBytes;
        w_nxt[0] = __ldcs(reinterpret_cast<const uint4*>(wptr));
        w_nxt[1] = __ldcs(reinterpret_cast<const uint4*>(wptr + kPlaneBytes));
        w_nxt[2] = __ldcs(reinterpret_cast<const uint4*>(wptr + 2 * kPlaneBytes));
      }
    }
    if (valid_tile) {
      uint32_t a[4][4];
      decode_fp16_fragments_4(w_cur, base_x4, escapes, a);
#pragma unroll
      for (int atom = 0; atom < 4; ++atom) {
        const int col_a = atom * 16 + 2 * t;
#pragma unroll
        for (int mg = 0; mg < MGroups; ++mg) {
          const uint32_t* sxp =
              reinterpret_cast<const uint32_t*>(&smem.x[cur_buf][tok_idx[mg]][col_a]);
          const uint32_t b0 = sxp[0];
          const uint32_t b1 = sxp[4];
          mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], b0);
          mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], b1);
        }
      }
    }
    if (p + 1 < kb) {
      w_cur[0] = w_nxt[0];
      w_cur[1] = w_nxt[1];
      w_cur[2] = w_nxt[2];
      __syncthreads();
    }
  }

  __syncthreads();

  const int n0 = tile * 16 + g;
  const int n1 = n0 + 8;
  const bool v0 = valid_tile && (n0 < valid_n);
  const bool v1 = valid_tile && (n1 < valid_n);
  const int gid0 = vocab_start + n0;
  const int gid1 = vocab_start + n1;

#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int m_rem = min(8, m - mg * 8);
    if (m_rem <= 0) break;
    uint64_t k0 = 0ULL;
    uint64_t k1 = 0ULL;
    if (v0) {
      k0 = pack_fp16_argmax_key(acc[mg][0], gid0);
      k1 = pack_fp16_argmax_key(acc[mg][1], gid0);
    }
    if (v1) {
      const uint64_t k0b = pack_fp16_argmax_key(acc[mg][2], gid1);
      const uint64_t k1b = pack_fp16_argmax_key(acc[mg][3], gid1);
      if (k0b > k0) k0 = k0b;
      if (k1b > k1) k1 = k1b;
    }
    // Reduce across g = 0..7 (same t = lane & 3)
    #pragma unroll
    for (int off = 4; off <= 16; off <<= 1) {
      const uint64_t o0 = __shfl_xor_sync(0xFFFFFFFFu, k0, off);
      const uint64_t o1 = __shfl_xor_sync(0xFFFFFFFFu, k1, off);
      if (o0 > k0) k0 = o0;
      if (o1 > k1) k1 = o1;
    }
    if (g == 0) {
      smem.argmax[warp][2 * t] = k0;
      smem.argmax[warp][2 * t + 1] = k1;
    }
    __syncthreads();
    if (tid < m_rem) {
      uint64_t best = smem.argmax[0][tid];
      #pragma unroll
      for (int w = 1; w < NWarps; ++w) {
        const uint64_t cand = smem.argmax[w][tid];
        if (cand > best) best = cand;
      }
      const int row = mg * 8 + tid;
      if (best > static_cast<uint64_t>(__ldg(reinterpret_cast<const uint64_t*>(&out_packed[row])))) {
        atomicMax(&out_packed[row], static_cast<unsigned long long>(best));
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(32) nf12_medm_argmax_unpack_kernel(
    unsigned long long* __restrict__ packed_buf,
    float* __restrict__ out_val,
    int64_t* __restrict__ out_id,
    int m) {
  const int row = threadIdx.x;
  if (row >= m) return;
  const uint64_t pk = static_cast<uint64_t>(packed_buf[row]);
  packed_buf[row] = 0ULL;  // reset in-place for next call (zero memset launch)
  const uint32_t key_v = static_cast<uint32_t>(pk >> 32);
  const uint32_t vb = (key_v & 0x80000000u) ? (key_v & 0x7FFFFFFFu) : ~key_v;
  out_val[row] = __uint_as_float(vb);
  out_id[row] = static_cast<int64_t>(0xFFFFFFFFu - static_cast<uint32_t>(pk & 0xFFFFFFFFu));
}

__device__ __forceinline__ void st_global_cg(float* ptr, float val) {
  asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ float ld_global_cg(const float* ptr) {
  float val;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(val) : "l"(ptr) : "memory");
  return val;
}

// 1-Kernel L2-Coherent Split-K variant for narrow-N, large-K shapes at M=2..32
template <int Warps, int MGroups, int SplitK>
__global__ void __launch_bounds__(Warps * 32) small_m_mma_1k_splitk_sm75(
    const __half* __restrict__ x, int64_t ldx, int m,
    const uint8_t* __restrict__ weights, const uint4* __restrict__ escapes,
    uint32_t base_x4, int kb, const __half* __restrict__ bias,
    __half* __restrict__ y, int64_t ldy,
    float* __restrict__ workspace, int32_t* __restrict__ tile_done) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = blockIdx.x;
  const int sk = blockIdx.y;
  const int chunk = (kb + SplitK - 1) / SplitK;
  const int k_begin = sk * chunk;
  const int k_end = min(kb, k_begin + chunk);
  const int count = max(0, k_end - k_begin);

  const uint8_t* first =
      weights + (static_cast<size_t>(tile) * kb + k_begin + warp) * kSuperAtomBytes + lane * 16;

  uint4 ring[2][3];
  float acc[MGroups][4]{};

#pragma unroll
  for (int d = 0; d < 2; ++d) {
    if (warp + d * Warps < count) {
      const uint8_t* ptr = first + static_cast<size_t>(d * Warps) * kSuperAtomBytes;
      ring[d][0] = __ldg(reinterpret_cast<const uint4*>(ptr));
      ring[d][1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      ring[d][2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
  }

  const __half* x_ptrs[MGroups];
  const int g = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int tok = min(mg * 8 + g, m - 1);
    x_ptrs[mg] = x + static_cast<size_t>(tok) * ldx + k_begin * 64 + 2 * t;
  }

  for (int step = 0; warp + step * Warps < count; step += 2) {
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      const int p = warp + (step + d) * Warps;
      if (p < count) {
        uint32_t a[4][4];
        decode_fp16_fragments_4(ring[d], base_x4, escapes, a);
        if (p + 2 * Warps < count) {
          const uint8_t* ptr = first + static_cast<size_t>((step + d + 2) * Warps) * kSuperAtomBytes;
          ring[d][0] = __ldg(reinterpret_cast<const uint4*>(ptr));
          ring[d][1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
          ring[d][2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
        }
#pragma unroll
        for (int atom = 0; atom < 4; ++atom) {
          const int k_off = p * 64 + atom * 16;
#pragma unroll
          for (int mg = 0; mg < MGroups; ++mg) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_ptrs[mg] + k_off);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_ptrs[mg] + k_off + 8);
            mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], b0);
            mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], b1);
          }
        }
      }
    }
  }

  __shared__ float partial[Warps][8][20];
  const int row = g;
  const int tok_in_g = 2 * t;
  const int tile_stride = m * 16;
  float* tile_ws = workspace + static_cast<size_t>(tile) * SplitK * tile_stride;
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    partial[warp][tok_in_g][row] = acc[mg][0];
    partial[warp][tok_in_g + 1][row] = acc[mg][1];
    partial[warp][tok_in_g][row + 8] = acc[mg][2];
    partial[warp][tok_in_g + 1][row + 8] = acc[mg][3];
    __syncthreads();
    const int m_rem = min(8, m - mg * 8);
    if (m_rem > 0) {
      for (int i = tid; i < m_rem * 16; i += Warps * 32) {
        const int lt = i >> 4;
        const int col = i & 15;
        float sum = partial[0][lt][col];
#pragma unroll
        for (int w = 1; w < Warps; ++w) sum += partial[w][lt][col];
        const int tok = mg * 8 + lt;
        st_global_cg(&tile_ws[sk * tile_stride + tok * 16 + col], sum);
      }
    }
    if constexpr (MGroups > 1) __syncthreads();
  }

  __threadfence();
  __syncthreads();
  __shared__ bool is_last;
  if (tid == 0) {
    int prev = atomicAdd(&tile_done[tile], 1);
    is_last = (prev == SplitK - 1);
  }
  __syncthreads();
  if (is_last) {
    for (int i = tid; i < m * 16; i += Warps * 32) {
      const int tok = i >> 4;
      const int col = i & 15;
      float sum = ld_global_cg(&tile_ws[0 * tile_stride + i]);
#pragma unroll
      for (int s_i = 1; s_i < SplitK; ++s_i) {
        sum += ld_global_cg(&tile_ws[s_i * tile_stride + i]);
      }
      const int n = tile * 16 + col;
      if (bias != nullptr) sum += __half2float(bias[n]);
      y[static_cast<size_t>(tok) * ldy + n] = __float2half_rn(sum);
    }
    __syncthreads();
    if (tid == 0) {
      atomicExch(&tile_done[tile], 0);
    }
  }
}

// ---------------------------------------------------------------------------
// PyTorch bindings
// ---------------------------------------------------------------------------
std::tuple<torch::Tensor, torch::Tensor, int64_t> encode_fp16(torch::Tensor w) {
  const c10::cuda::CUDAGuard device_guard(w.device());
  TORCH_CHECK(w.is_cuda() && w.dtype() == torch::kFloat16 && w.is_contiguous() && w.dim() == 2);
  const int N = static_cast<int>(w.size(0));
  const int K = static_cast<int>(w.size(1));
  TORCH_CHECK(N % 16 == 0 && K % 64 == 0, "NF12 requires N % 16 == 0 and K % 64 == 0");

  const int total_sa = (N / 16) * (K / 64);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  // 1. Pick optimal exp_base in [0, 8]
  auto counts = torch::zeros({9}, torch::TensorOptions().dtype(torch::kInt64).device(w.device()));
  analyze_escapes_kernel<<<total_sa, 128, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(w.data_ptr<at::Half>()), N, K,
      reinterpret_cast<unsigned long long*>(counts.data_ptr<int64_t>()));
  auto counts_cpu = counts.cpu();
  int64_t best_B = 0;
  int64_t best_esc = counts_cpu[0].item<int64_t>();
  for (int64_t b = 1; b <= 8; ++b) {
    int64_t c = counts_cpu[b].item<int64_t>();
    if (c < best_esc) {
      best_esc = c;
      best_B = b;
    }
  }

  // 2. Per-super-atom escape prefix sum
  auto sa_counts = torch::empty({total_sa}, torch::TensorOptions().dtype(torch::kInt32).device(w.device()));
  count_escapes_per_sa_kernel<<<total_sa, 128, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(w.data_ptr<at::Half>()), N, K, static_cast<uint32_t>(best_B),
      reinterpret_cast<uint32_t*>(sa_counts.data_ptr<int32_t>()));
  auto sa_offsets = torch::cumsum(sa_counts.to(torch::kInt64), 0) - sa_counts.to(torch::kInt64);

  auto packed = torch::empty({N, K * 3 / 2}, torch::TensorOptions().dtype(torch::kUInt8).device(w.device()));
  auto escapes = torch::empty({std::max<int64_t>(best_esc, 1), 8},
                              torch::TensorOptions().dtype(torch::kInt16).device(w.device()));
  encode_pack_kernel<<<total_sa, 128, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(w.data_ptr<at::Half>()), N, K, static_cast<uint32_t>(best_B),
      sa_offsets.data_ptr<int64_t>(), packed.data_ptr<uint8_t>(),
      reinterpret_cast<uint4*>(escapes.data_ptr<int16_t>()));
  return {packed, escapes, best_B};
}

void decode_fp16_into(
    torch::Tensor packed, torch::Tensor escapes, int64_t exp_base,
    int64_t row_offset, int64_t num_rows, int64_t K, torch::Tensor out) {
  const c10::cuda::CUDAGuard device_guard(packed.device());
  TORCH_CHECK(row_offset % 16 == 0 && num_rows % 16 == 0 && K % 64 == 0);
  const int total_sa = static_cast<int>((num_rows / 16) * (K / 64));
  const int grid = (total_sa + 3) / 4;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  decode_fp16_kernel<<<grid, 128, 0, stream>>>(
      packed.data_ptr<uint8_t>(), reinterpret_cast<const uint4*>(escapes.data_ptr<int16_t>()),
      exp_base_x4(static_cast<uint32_t>(exp_base)), static_cast<int>(row_offset / 16),
      static_cast<int>(K), total_sa, reinterpret_cast<uint16_t*>(out.data_ptr<at::Half>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor decode_fp16(torch::Tensor packed, torch::Tensor escapes, int64_t exp_base, int64_t N, int64_t K) {
  const c10::cuda::CUDAGuard device_guard(packed.device());
  auto out = torch::empty({N, K}, torch::TensorOptions().dtype(torch::kFloat16).device(packed.device()));
  decode_fp16_into(packed, escapes, exp_base, 0, N, K, out);
  return out;
}

void gemv_sm75_launch(
    torch::Tensor x, torch::Tensor packed, torch::Tensor escapes, int64_t exp_base,
    int64_t N, int64_t K, c10::optional<torch::Tensor> bias, torch::Tensor y,
    int64_t rows_per_cta, int64_t warps,
    uint64_t peer_prepush_ptr = 0ULL, uint64_t d_prepush_seq_ptr = 0ULL) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const __half* bp = bias.has_value() ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>()) : nullptr;
  __half* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const uint4* ep = reinterpret_cast<const uint4*>(escapes.data_ptr<int16_t>());
  const uint32_t bx4 = exp_base_x4(static_cast<uint32_t>(exp_base));
  const int kb = static_cast<int>(K / 64);

  if (rows_per_cta == 1) {
    const int grid = static_cast<int>(N);
    switch (warps) {
      case 2: gemv_one_row_sm75<2><<<grid, 64, 0, stream>>>(xp, wp, ep, bx4, kb, bp, yp); break;
      case 4: gemv_one_row_sm75<4><<<grid, 128, 0, stream>>>(xp, wp, ep, bx4, kb, bp, yp); break;
      case 8: gemv_one_row_sm75<8><<<grid, 256, 0, stream>>>(xp, wp, ep, bx4, kb, bp, yp); break;
      case 16: gemv_one_row_sm75<16><<<grid, 512, 0, stream>>>(xp, wp, ep, bx4, kb, bp, yp); break;
      default: TORCH_CHECK(false, "Unsupported warps for 1-row GEMV");
    }
  } else if (peer_prepush_ptr != 0ULL && d_prepush_seq_ptr != 0ULL && N == 2048) {
    const int grid = static_cast<int>(N / 4);
    auto* pp_u32 = reinterpret_cast<uint32_t*>(peer_prepush_ptr);
    const auto* seq_ptr = reinterpret_cast<const uint32_t*>(d_prepush_seq_ptr);
    switch (warps) {
      case 2: gemv_four_rows_sm75<2, true><<<grid, 64, 0, stream>>>(xp, wp, ep, bx4, kb, bp, yp, pp_u32, seq_ptr); break;
      case 4: gemv_four_rows_sm75<4, true><<<grid, 128, 0, stream>>>(xp, wp, ep, bx4, kb, bp, yp, pp_u32, seq_ptr); break;
      default: gemv_four_rows_sm75<2, true><<<grid, 64, 0, stream>>>(xp, wp, ep, bx4, kb, bp, yp, pp_u32, seq_ptr); break;
    }
  } else {
    const int grid = static_cast<int>(N / 4);
    switch (warps) {
      case 1: gemv_four_rows_sm75<1, false><<<grid, 32, 0, stream>>>(xp, wp, ep, bx4, kb, bp, yp); break;
      case 2: gemv_four_rows_sm75<2, false><<<grid, 64, 0, stream>>>(xp, wp, ep, bx4, kb, bp, yp); break;
      case 4: gemv_four_rows_sm75<4, false><<<grid, 128, 0, stream>>>(xp, wp, ep, bx4, kb, bp, yp); break;
      case 8: gemv_four_rows_sm75<8, false><<<grid, 256, 0, stream>>>(xp, wp, ep, bx4, kb, bp, yp); break;
      default: TORCH_CHECK(false, "Unsupported warps for 4-row GEMV");
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void small_m_mma_sm75_launch(
    torch::Tensor x, torch::Tensor packed, torch::Tensor escapes, int64_t exp_base,
    int64_t N, int64_t K, c10::optional<torch::Tensor> bias, torch::Tensor y,
    int64_t warps, int64_t split_k, c10::optional<torch::Tensor> workspace,
    c10::optional<torch::Tensor> tile_done,
    uint64_t peer_sm_pp_ptr = 0ULL, uint64_t d_sm_pp_seq_ptr = 0ULL) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const int m = static_cast<int>(x.size(0));
  const int64_t ldx = x.stride(0);
  const int64_t ldy = y.stride(0);
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const __half* bp = bias.has_value() ? reinterpret_cast<const __half*>(bias->data_ptr<at::Half>()) : nullptr;
  __half* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const uint4* ep = reinterpret_cast<const uint4*>(escapes.data_ptr<int16_t>());
  const uint32_t bx4 = exp_base_x4(static_cast<uint32_t>(exp_base));
  const int kb = static_cast<int>(K / 64);
  const int grid_n = static_cast<int>(N / 16);
  float* ws = (split_k > 1 && workspace.has_value()) ? workspace->data_ptr<float>() : nullptr;
  int32_t* td = (split_k > 1 && tile_done.has_value()) ? tile_done->data_ptr<int32_t>() : nullptr;
  const bool do_pp = (m <= hvllm::kMaxSmHcTokens && split_k <= 1 && N == 2048 && (ldy % 8 == 0) &&
                      peer_sm_pp_ptr != 0ULL && d_sm_pp_seq_ptr != 0ULL);
  auto* pp_u4 = reinterpret_cast<uint4*>(peer_sm_pp_ptr);
  const auto* pp_seq = reinterpret_cast<const uint32_t*>(d_sm_pp_seq_ptr);

#define DISPATCH_MMA(W, MG)                                                                            \
  if (split_k <= 1) {                                                                                  \
    small_m_mma_sm75<W, MG, false><<<grid_n, W * 32, 0, stream>>>(xp, ldx, m, wp, ep, bx4, kb, bp, yp, ldy); \
  } else if (split_k == 2) {                                                                           \
    small_m_mma_1k_splitk_sm75<W, MG, 2><<<dim3(grid_n, 2), W * 32, 0, stream>>>(                      \
        xp, ldx, m, wp, ep, bx4, kb, bp, yp, ldy, ws, td);                                             \
  } else {                                                                                             \
    small_m_mma_1k_splitk_sm75<W, MG, 4><<<dim3(grid_n, 4), W * 32, 0, stream>>>(                      \
        xp, ldx, m, wp, ep, bx4, kb, bp, yp, ldy, ws, td);                                             \
  }

  if (m <= 8) {
    if (do_pp) {
      switch (warps) {
        case 2: small_m_mma_sm75<2, 1, true><<<grid_n, 64, 0, stream>>>(xp, ldx, m, wp, ep, bx4, kb, bp, yp, ldy, pp_u4, pp_seq); break;
        case 4: small_m_mma_sm75<4, 1, true><<<grid_n, 128, 0, stream>>>(xp, ldx, m, wp, ep, bx4, kb, bp, yp, ldy, pp_u4, pp_seq); break;
        case 8: small_m_mma_sm75<8, 1, true><<<grid_n, 256, 0, stream>>>(xp, ldx, m, wp, ep, bx4, kb, bp, yp, ldy, pp_u4, pp_seq); break;
        default: TORCH_CHECK(false, "Unsupported warps");
      }
    } else {
      switch (warps) {
        case 2: DISPATCH_MMA(2, 1); break;
        case 4: DISPATCH_MMA(4, 1); break;
        case 8: DISPATCH_MMA(8, 1); break;
        default: TORCH_CHECK(false, "Unsupported warps");
      }
    }
  } else if (m <= 16) {
    const bool aligned_medm = (split_k <= 1) && (N >= 2048) &&
                              ((reinterpret_cast<uintptr_t>(xp) & 15) == 0) &&
                              ((reinterpret_cast<uintptr_t>(yp) & 15) == 0) &&
                              ((ldx & 7) == 0) && ((ldy & 7) == 0);
    if (aligned_medm && warps == -2) {
      const int sm = hvllm::device_sm_count();
      if ((grid_n / 4) >= sm) {
        const int blocks = (grid_n + 3) / 4;
        small_m_mma_medm_sm75<4, 2><<<blocks, 128, 0, stream>>>(
            xp, ldx, m, wp, ep, bx4, kb, grid_n, bp, yp, ldy);
      } else {
        const int blocks = (grid_n + 1) / 2;
        small_m_mma_medm_sm75<2, 2><<<blocks, 64, 0, stream>>>(
            xp, ldx, m, wp, ep, bx4, kb, grid_n, bp, yp, ldy);
      }
    } else if (do_pp) {
      switch (warps) {
        case 2: small_m_mma_sm75<2, 2, true><<<grid_n, 64, 0, stream>>>(xp, ldx, m, wp, ep, bx4, kb, bp, yp, ldy, pp_u4, pp_seq); break;
        case 4: small_m_mma_sm75<4, 2, true><<<grid_n, 128, 0, stream>>>(xp, ldx, m, wp, ep, bx4, kb, bp, yp, ldy, pp_u4, pp_seq); break;
        case 8: small_m_mma_sm75<8, 2, true><<<grid_n, 256, 0, stream>>>(xp, ldx, m, wp, ep, bx4, kb, bp, yp, ldy, pp_u4, pp_seq); break;
        default: TORCH_CHECK(false, "Unsupported warps");
      }
    } else {
      switch (warps) {
        case 2: DISPATCH_MMA(2, 2); break;
        case 4: DISPATCH_MMA(4, 2); break;
        case 8: DISPATCH_MMA(8, 2); break;
        default: TORCH_CHECK(false, "Unsupported warps");
      }
    }
  } else if (m <= 32) {
    const bool aligned_medm = (split_k <= 1) && (N >= 2048) &&
                              ((reinterpret_cast<uintptr_t>(xp) & 15) == 0) &&
                              ((reinterpret_cast<uintptr_t>(yp) & 15) == 0) &&
                              ((ldx & 7) == 0) && ((ldy & 7) == 0);
    if (aligned_medm && warps == -2) {
      const int sm = hvllm::device_sm_count();
      if ((grid_n / 4) >= sm) {
        const int blocks = (grid_n + 3) / 4;
        small_m_mma_medm_sm75<4, 4><<<blocks, 128, 0, stream>>>(
            xp, ldx, m, wp, ep, bx4, kb, grid_n, bp, yp, ldy);
      } else {
        const int blocks = (grid_n + 1) / 2;
        small_m_mma_medm_sm75<2, 4><<<blocks, 64, 0, stream>>>(
            xp, ldx, m, wp, ep, bx4, kb, grid_n, bp, yp, ldy);
      }
    } else if (do_pp) {
      switch (warps) {
        case 2: small_m_mma_sm75<2, 4, true><<<grid_n, 64, 0, stream>>>(xp, ldx, m, wp, ep, bx4, kb, bp, yp, ldy, pp_u4, pp_seq); break;
        case 4: small_m_mma_sm75<4, 4, true><<<grid_n, 128, 0, stream>>>(xp, ldx, m, wp, ep, bx4, kb, bp, yp, ldy, pp_u4, pp_seq); break;
        case 8: small_m_mma_sm75<8, 4, true><<<grid_n, 256, 0, stream>>>(xp, ldx, m, wp, ep, bx4, kb, bp, yp, ldy, pp_u4, pp_seq); break;
        default: TORCH_CHECK(false, "Unsupported warps");
      }
    } else {
      switch (warps) {
        case 2: DISPATCH_MMA(2, 4); break;
        case 4: DISPATCH_MMA(4, 4); break;
        case 8: DISPATCH_MMA(8, 4); break;
        default: TORCH_CHECK(false, "Unsupported warps");
      }
    }
  } else {
    TORCH_CHECK(false, "small_m_mma_sm75 supports M <= 32");
  }
#undef DISPATCH_MMA
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nf12_medm_argmax_launch(
    torch::Tensor x,
    torch::Tensor packed,
    torch::Tensor escapes,
    int64_t exp_base,
    int64_t N,
    int64_t K,
    int64_t valid_n,
    int64_t vocab_start,
    torch::Tensor packed_buf,
    torch::Tensor out_val,
    torch::Tensor out_id) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat16 && x.dim() == 2);
  const int m = static_cast<int>(x.size(0));
  TORCH_CHECK(m >= 2 && m <= 32, "nf12_medm_argmax supports 2 <= M <= 32");
  TORCH_CHECK(x.size(1) == K && (K % 64) == 0 && (N % 16) == 0);
  TORCH_CHECK(packed_buf.is_cuda() && packed_buf.numel() >= m);
  TORCH_CHECK(out_val.is_cuda() && out_val.numel() >= m);
  TORCH_CHECK(out_id.is_cuda() && out_id.numel() >= m);
  const int64_t ldx = x.stride(0);
  const auto* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  TORCH_CHECK(((reinterpret_cast<uintptr_t>(xp) & 15) == 0) && ((ldx & 7) == 0));
  const auto* wp = packed.data_ptr<uint8_t>();
  const auto* ep = reinterpret_cast<const uint4*>(escapes.data_ptr<int16_t>());
  const uint32_t bx4 = (static_cast<uint32_t>(exp_base) & 0x1Fu) * 0x01010101u;
  const int kb = static_cast<int>(K / 64);
  const int grid_n = static_cast<int>(N / 16);
  const int blocks = (grid_n + 3) / 4;
  auto* pk_ptr = reinterpret_cast<unsigned long long*>(packed_buf.data_ptr<int64_t>());
  auto stream = at::cuda::getCurrentCUDAStream(x.device().index());
  if (m <= 8) {
    small_m_mma_medm_argmax_sm75<4, 1><<<blocks, 128, 0, stream>>>(
        xp, ldx, m, wp, ep, bx4, kb, grid_n, static_cast<int>(valid_n),
        static_cast<int>(vocab_start), pk_ptr);
  } else if (m <= 16) {
    small_m_mma_medm_argmax_sm75<4, 2><<<blocks, 128, 0, stream>>>(
        xp, ldx, m, wp, ep, bx4, kb, grid_n, static_cast<int>(valid_n),
        static_cast<int>(vocab_start), pk_ptr);
  } else {
    small_m_mma_medm_argmax_sm75<4, 4><<<blocks, 128, 0, stream>>>(
        xp, ldx, m, wp, ep, bx4, kb, grid_n, static_cast<int>(valid_n),
        static_cast<int>(vocab_start), pk_ptr);
  }
  nf12_medm_argmax_unpack_kernel<<<1, 32, 0, stream>>>(
      pk_ptr, out_val.data_ptr<float>(), out_id.data_ptr<int64_t>(), m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// 4. Bit-Exact FP16-NF12 Fused Hyper-Connection Kernels (Phase 2B):
//    - nf12_hc_down_silu  : 81x/step (272x8192 or 256x8192) -> saves ~0.22 ms
//    - nf12_hc_up_gate_mix: 81x/step (8192x256, 4 streams)  -> saves ~0.42 ms
// ---------------------------------------------------------------------------
template <int Warps>
__global__ void __launch_bounds__(Warps * 32) nf12_hc_down_silu_m1_1row(
    const __half* __restrict__ xn,
    const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    int kb,
    int rank,
    int hc_count,
    bool use_combine,
    __half* __restrict__ lowrank,
    __half* __restrict__ injection) {
  constexpr int Parts = Warps * 8;
  const int n = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int part = threadIdx.x >> 2;
  const bool upper = (n & 8) != 0;
  const int packed_lane = (n & 7) * 4 + (lane & 3);
  const uint8_t* first =
      weights + static_cast<size_t>(n / 16) * kb * kSuperAtomBytes + packed_lane * 16;

  uint4 loaded[3];
  uint32_t values[4][2];
  float sum0 = 0.0f, sum1 = 0.0f;

  if (part < kb) {
    const uint8_t* ptr = first + static_cast<size_t>(part) * kSuperAtomBytes;
    loaded[0] = __ldg(reinterpret_cast<const uint4*>(ptr));
    loaded[1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
    loaded[2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    decode_fp16_row_fragments_4(loaded, base_x4, escapes, upper, values);
  }

  for (int p = part; p < kb; p += Parts) {
    if (p + Parts < kb) {
      const uint8_t* ptr = first + static_cast<size_t>(p + Parts) * kSuperAtomBytes;
      loaded[0] = __ldg(reinterpret_cast<const uint4*>(ptr));
      loaded[1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      loaded[2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = p * 64 + j * 16 + 2 * (lane & 3);
      const float2 xa = __half22float2(__ldg(reinterpret_cast<const __half2*>(xn + col)));
      const float2 xb = __half22float2(__ldg(reinterpret_cast<const __half2*>(xn + col + 8)));
      const float2 wa = half2_to_float2(values[j][0]);
      const float2 wb = half2_to_float2(values[j][1]);
      sum0 = __fmaf_rn(wa.x, xa.x, sum0);
      sum1 = __fmaf_rn(wa.y, xa.y, sum1);
      sum0 = __fmaf_rn(wb.x, xb.x, sum0);
      sum1 = __fmaf_rn(wb.y, xb.y, sum1);
    }
    if (p + Parts < kb) decode_fp16_row_fragments_4(loaded, base_x4, escapes, upper, values);
  }

  float sum = sum0 + sum1;
#pragma unroll
  for (int s = 1; s < 32; s <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, s);
  __shared__ float partial[Warps];
  if (lane == 0) partial[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    sum = partial[0];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sum += partial[w];
    const __half raw_h = __float2half_rn(sum);
    if (n < rank) {
      const float xv = __half2float(raw_h) * (1.0f / static_cast<float>(hc_count));
      lowrank[n] = __float2half_rn(xv / (1.0f + expf(-xv)));
    } else if (use_combine && n < rank + hc_count) {
      injection[n - rank] = raw_h;
    }
  }
}

template <int Warps>
__global__ void __launch_bounds__(Warps * 32) nf12_hc_down_silu_m1_4row(
    const __half* __restrict__ xn,
    const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    int kb,
    int rank,
    int hc_count,
    bool use_combine,
    __half* __restrict__ lowrank,
    __half* __restrict__ injection) {
  constexpr int Parts = Warps * 4;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int part = threadIdx.x >> 3;
  const int packed_lane = (blockIdx.x & 3) * 8 + (lane & 7);
  const uint8_t* first =
      weights + static_cast<size_t>(blockIdx.x / 4) * kb * kSuperAtomBytes + packed_lane * 16;

  float sums[2][2]{};
  uint4 loaded[3];
  if (part < kb) {
    const uint8_t* ptr = first + static_cast<size_t>(part) * kSuperAtomBytes;
    loaded[0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
    loaded[1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
    loaded[2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
  }

  for (int p = part; p < kb; p += Parts) {
    uint32_t values[4][4];
    decode_fp16_fragments_4(loaded, base_x4, escapes, values);
    if (p + Parts < kb) {
      const uint8_t* ptr = first + static_cast<size_t>(p + Parts) * kSuperAtomBytes;
      loaded[0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
      loaded[1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      loaded[2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = p * 64 + j * 16 + 2 * (lane & 3);
      const float2 xa = __half22float2(__ldg(reinterpret_cast<const __half2*>(xn + col)));
      const float2 xb = __half22float2(__ldg(reinterpret_cast<const __half2*>(xn + col + 8)));
#pragma unroll
      for (int row = 0; row < 2; ++row) {
        const float2 wa = half2_to_float2(values[j][row]);
        const float2 wb = half2_to_float2(values[j][row + 2]);
        sums[row][0] = __fmaf_rn(wa.x, xa.x, sums[row][0]);
        sums[row][1] = __fmaf_rn(wa.y, xa.y, sums[row][1]);
        sums[row][0] = __fmaf_rn(wb.x, xb.x, sums[row][0]);
        sums[row][1] = __fmaf_rn(wb.y, xb.y, sums[row][1]);
      }
    }
  }

  __shared__ float partial[Warps][4];
#pragma unroll
  for (int row = 0; row < 2; ++row) {
    float sum = sums[row][0] + sums[row][1];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 8);
    sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    if (lane < 8 && (lane & 3) == 0) partial[warp][(lane >> 2) + row * 2] = sum;
  }
  __syncthreads();
  if (threadIdx.x < 4) {
    const int col = threadIdx.x;
    float sum = partial[0][col];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sum += partial[w][col];
    const int n = (blockIdx.x / 4) * 16 + (blockIdx.x & 3) * 2 + (col & 1) + (col >> 1) * 8;
    const __half raw_h = __float2half_rn(sum);
    if (n < rank) {
      const float xv = __half2float(raw_h) * (1.0f / static_cast<float>(hc_count));
      lowrank[n] = __float2half_rn(xv / (1.0f + expf(-xv)));
    } else if (use_combine && n < rank + hc_count) {
      injection[n - rank] = raw_h;
    }
  }
}

template <int Warps, int MGroups, int SplitK>
__global__ void __launch_bounds__(Warps * 32) nf12_hc_down_silu_mma_1k(
    const __half* __restrict__ xn,
    const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    int m,
    int kb,
    int rank,
    int hc_count,
    int N_eff,
    bool use_combine,
    __half* __restrict__ lowrank,
    __half* __restrict__ injection,
    float* __restrict__ workspace,
    int32_t* __restrict__ tile_done) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = blockIdx.x;
  const int sk = blockIdx.y;
  const int chunk = (kb + SplitK - 1) / SplitK;
  const int k_begin = sk * chunk;
  const int k_end = min(kb, k_begin + chunk);
  const int count = max(0, k_end - k_begin);
  const int64_t ldx = static_cast<int64_t>(kb) * 64;

  const uint8_t* first =
      weights + (static_cast<size_t>(tile) * kb + k_begin + warp) * kSuperAtomBytes + lane * 16;

  uint4 ring[2][3];
  float acc[MGroups][4]{};

#pragma unroll
  for (int d = 0; d < 2; ++d) {
    if (warp + d * Warps < count) {
      const uint8_t* ptr = first + static_cast<size_t>(d * Warps) * kSuperAtomBytes;
      ring[d][0] = __ldg(reinterpret_cast<const uint4*>(ptr));
      ring[d][1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      ring[d][2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
  }

  const __half* x_ptrs[MGroups];
  const int g = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int tok = min(mg * 8 + g, m - 1);
    x_ptrs[mg] = xn + static_cast<size_t>(tok) * ldx + k_begin * 64 + 2 * t;
  }

  for (int step = 0; warp + step * Warps < count; step += 2) {
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      const int p = warp + (step + d) * Warps;
      if (p < count) {
        uint32_t a[4][4];
        decode_fp16_fragments_4(ring[d], base_x4, escapes, a);
        if (p + 2 * Warps < count) {
          const uint8_t* ptr = first + static_cast<size_t>((step + d + 2) * Warps) * kSuperAtomBytes;
          ring[d][0] = __ldg(reinterpret_cast<const uint4*>(ptr));
          ring[d][1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
          ring[d][2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
        }
#pragma unroll
        for (int atom = 0; atom < 4; ++atom) {
          const int k_off = p * 64 + atom * 16;
#pragma unroll
          for (int mg = 0; mg < MGroups; ++mg) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_ptrs[mg] + k_off);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_ptrs[mg] + k_off + 8);
            mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], b0);
            mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], b1);
          }
        }
      }
    }
  }

  __shared__ float partial[Warps][8][20];
  const int row = g;
  const int tok_in_g = 2 * t;
  const int tile_stride = m * 16;
  float* tile_ws = workspace + static_cast<size_t>(tile) * SplitK * tile_stride;

#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    partial[warp][tok_in_g][row] = acc[mg][0];
    partial[warp][tok_in_g + 1][row] = acc[mg][1];
    partial[warp][tok_in_g][row + 8] = acc[mg][2];
    partial[warp][tok_in_g + 1][row + 8] = acc[mg][3];
    __syncthreads();
    const int m_rem = min(8, m - mg * 8);
    if (m_rem > 0) {
      for (int i = tid; i < m_rem * 16; i += Warps * 32) {
        const int lt = i >> 4;
        const int col = i & 15;
        const int gn = tile * 16 + col;
        if (gn < N_eff) {
          float sum = partial[0][lt][col];
#pragma unroll
          for (int w = 1; w < Warps; ++w) sum += partial[w][lt][col];
          const int tok = mg * 8 + lt;
          if constexpr (SplitK == 1) {
            const __half raw_h = __float2half_rn(sum);
            if (gn < rank) {
              const float xv = __half2float(raw_h) * (1.0f / static_cast<float>(hc_count));
              lowrank[static_cast<size_t>(tok) * rank + gn] = __float2half_rn(xv / (1.0f + expf(-xv)));
            } else if (use_combine) {
              injection[static_cast<size_t>(tok) * hc_count + (gn - rank)] = raw_h;
            }
          } else {
            st_global_cg(&tile_ws[sk * tile_stride + tok * 16 + col], sum);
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
      for (int i = tid; i < m * 16; i += Warps * 32) {
        const int tok = i >> 4;
        const int col = i & 15;
        const int gn = tile * 16 + col;
        if (gn < N_eff) {
          float sum = ld_global_cg(&tile_ws[0 * tile_stride + i]);
#pragma unroll
          for (int s_i = 1; s_i < SplitK; ++s_i) {
            sum += ld_global_cg(&tile_ws[s_i * tile_stride + i]);
          }
          const __half raw_h = __float2half_rn(sum);
          if (gn < rank) {
            const float xv = __half2float(raw_h) * (1.0f / static_cast<float>(hc_count));
            lowrank[static_cast<size_t>(tok) * rank + gn] = __float2half_rn(xv / (1.0f + expf(-xv)));
          } else if (use_combine) {
            injection[static_cast<size_t>(tok) * hc_count + (gn - rank)] = raw_h;
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        atomicExch(&tile_done[tile], 0);
      }
    }
  }
}

// NF12 HC Up + Gate Mix (K == 256, HC == 4, H % 16 == 0):
// 1 CTA per 16 output columns, 4 warps = 4 HC streams, ZERO SMEM weight staging!
__global__ void __launch_bounds__(128) nf12_hc_up_gate_mix_m1_k256(
    const __half* __restrict__ lowrank,
    const __half* __restrict__ xn,
    const uint8_t* __restrict__ w_up_packed,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    __half* __restrict__ out,
    int H) {
  const int bx = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int s = tid >> 5;  // 0..3 = HC stream!
  const int g = lane >> 2;
  const int t = lane & 3;

  __shared__ __half sLR[256];
  if (tid < 32) {
    *reinterpret_cast<float4*>(&sLR[tid * 8]) = __ldg(reinterpret_cast<const float4*>(lowrank) + tid);
  }
  __syncthreads();

  const int tiles_per_stream = H >> 4;
  const int tile = s * tiles_per_stream + bx;
  const uint8_t* base_ptr = w_up_packed + static_cast<size_t>(tile) * 4 * kSuperAtomBytes + lane * 16;

  float g0 = 0.0f, g1 = 0.0f;
  uint4 p[3];
  p[0] = __ldg(reinterpret_cast<const uint4*>(base_ptr));
  p[1] = __ldg(reinterpret_cast<const uint4*>(base_ptr + kPlaneBytes));
  p[2] = __ldg(reinterpret_cast<const uint4*>(base_ptr + 2 * kPlaneBytes));

#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    uint32_t a[4][4];
    decode_fp16_fragments_4(p, base_x4, escapes, a);
    if (kb + 1 < 4) {
      const uint8_t* nptr = base_ptr + static_cast<size_t>(kb + 1) * kSuperAtomBytes;
      p[0] = __ldg(reinterpret_cast<const uint4*>(nptr));
      p[1] = __ldg(reinterpret_cast<const uint4*>(nptr + kPlaneBytes));
      p[2] = __ldg(reinterpret_cast<const uint4*>(nptr + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int c0 = kb * 64 + atom * 16 + 2 * t;
      const float2 xa = __half22float2(*reinterpret_cast<const __half2*>(&sLR[c0]));
      const float2 xb = __half22float2(*reinterpret_cast<const __half2*>(&sLR[c0 + 8]));
      const float2 w0a = half2_to_float2(a[atom][0]);
      const float2 w1a = half2_to_float2(a[atom][1]);
      const float2 w0b = half2_to_float2(a[atom][2]);
      const float2 w1b = half2_to_float2(a[atom][3]);
      g0 = __fmaf_rn(w0a.x, xa.x, g0);
      g0 = __fmaf_rn(w0a.y, xa.y, g0);
      g0 = __fmaf_rn(w0b.x, xb.x, g0);
      g0 = __fmaf_rn(w0b.y, xb.y, g0);
      g1 = __fmaf_rn(w1a.x, xa.x, g1);
      g1 = __fmaf_rn(w1a.y, xa.y, g1);
      g1 = __fmaf_rn(w1b.x, xb.x, g1);
      g1 = __fmaf_rn(w1b.y, xb.y, g1);
    }
  }

  // 4-lane reduction across t = 0..3
  g0 += __shfl_xor_sync(0xffffffffu, g0, 1);
  g0 += __shfl_xor_sync(0xffffffffu, g0, 2);
  g1 += __shfl_xor_sync(0xffffffffu, g1, 1);
  g1 += __shfl_xor_sync(0xffffffffu, g1, 2);

  __shared__ float sMix[4][16];
  if (t == 0) {
    const int x_base = s * H + bx * 16;
    const float gf0 = __half2float(__float2half_rn(g0));
    const float gf1 = __half2float(__float2half_rn(g1));
    sMix[s][g] = (1.0f / (1.0f + expf(-gf0))) * __half2float(xn[x_base + g]);
    sMix[s][g + 8] = (1.0f / (1.0f + expf(-gf1))) * __half2float(xn[x_base + g + 8]);
  }
  __syncthreads();

  if (tid < 16) {
    const float sum = sMix[0][tid] + sMix[1][tid] + sMix[2][tid] + sMix[3][tid];
    out[bx * 16 + tid] = __float2half_rn(sum * 0.25f);
  }
}

template <int MGroups>
__global__ void __launch_bounds__(128) nf12_hc_up_gate_mix_mma_k256(
    const __half* __restrict__ lowrank,
    const __half* __restrict__ xn,
    const uint8_t* __restrict__ w_up_packed,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    __half* __restrict__ out,
    int M,
    int H) {
  const int bx = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int s = tid >> 5;  // 0..3 = HC stream!
  const int g = lane >> 2;
  const int t = lane & 3;

  __shared__ __half sLR[MGroups * 8][256];
  const float4* lr_src = reinterpret_cast<const float4*>(lowrank);
  const int total_vec = M * 32;
  for (int idx = tid; idx < total_vec; idx += 128) {
    const int lm = idx >> 5;
    const int lv = idx & 31;
    *reinterpret_cast<float4*>(&sLR[lm][lv * 8]) = __ldg(lr_src + idx);
  }
  __syncthreads();

  const int tiles_per_stream = H >> 4;
  const int tile = s * tiles_per_stream + bx;
  const uint8_t* base_ptr = w_up_packed + static_cast<size_t>(tile) * 4 * kSuperAtomBytes + lane * 16;

  float acc[MGroups][4]{};
  uint4 p[3];
  p[0] = __ldg(reinterpret_cast<const uint4*>(base_ptr));
  p[1] = __ldg(reinterpret_cast<const uint4*>(base_ptr + kPlaneBytes));
  p[2] = __ldg(reinterpret_cast<const uint4*>(base_ptr + 2 * kPlaneBytes));

#pragma unroll
  for (int kb = 0; kb < 4; ++kb) {
    uint32_t a[4][4];
    decode_fp16_fragments_4(p, base_x4, escapes, a);
    if (kb + 1 < 4) {
      const uint8_t* nptr = base_ptr + static_cast<size_t>(kb + 1) * kSuperAtomBytes;
      p[0] = __ldg(reinterpret_cast<const uint4*>(nptr));
      p[1] = __ldg(reinterpret_cast<const uint4*>(nptr + kPlaneBytes));
      p[2] = __ldg(reinterpret_cast<const uint4*>(nptr + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int k_off = kb * 64 + atom * 16;
#pragma unroll
      for (int mg = 0; mg < MGroups; ++mg) {
        const int tok = min(mg * 8 + g, M - 1);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sLR[tok][k_off + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sLR[tok][k_off + 8 + 2 * t]);
        mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], b0);
        mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], b1);
      }
    }
  }

  __shared__ float sMix[4][MGroups * 8][16];
  const int stride_x = 4 * H;
  const int x_col0 = s * H + bx * 16 + g;
  const int x_col1 = x_col0 + 8;
  const int tok_lo = 2 * t;
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int t0 = mg * 8 + tok_lo;
    const int t1 = t0 + 1;
    if (t0 < M) {
      const float g0 = __half2float(__float2half_rn(acc[mg][0]));
      const float g2 = __half2float(__float2half_rn(acc[mg][2]));
      sMix[s][t0][g] = (1.0f / (1.0f + expf(-g0))) * __half2float(xn[static_cast<size_t>(t0) * stride_x + x_col0]);
      sMix[s][t0][g + 8] = (1.0f / (1.0f + expf(-g2))) * __half2float(xn[static_cast<size_t>(t0) * stride_x + x_col1]);
    }
    if (t1 < M) {
      const float g1 = __half2float(__float2half_rn(acc[mg][1]));
      const float g3 = __half2float(__float2half_rn(acc[mg][3]));
      sMix[s][t1][g] = (1.0f / (1.0f + expf(-g1))) * __half2float(xn[static_cast<size_t>(t1) * stride_x + x_col0]);
      sMix[s][t1][g + 8] = (1.0f / (1.0f + expf(-g3))) * __half2float(xn[static_cast<size_t>(t1) * stride_x + x_col1]);
    }
  }
  __syncthreads();

  for (int i = tid; i < M * 16; i += 128) {
    const int tok = i >> 4;
    const int col = i & 15;
    const float sum = sMix[0][tok][col] + sMix[1][tok][col] + sMix[2][tok][col] + sMix[3][tok][col];
    out[static_cast<size_t>(tok) * H + bx * 16 + col] = __float2half_rn(sum * 0.25f);
  }
}

std::pair<torch::Tensor, c10::optional<torch::Tensor>> nf12_hc_down_silu_launch(
    torch::Tensor xn, torch::Tensor packed, torch::Tensor escapes, int64_t exp_base,
    int64_t N_pad, int64_t K, int64_t rank, int64_t hc_count, bool use_combine,
    int64_t rpc_or_warps, int64_t warps_or_sk,
    c10::optional<torch::Tensor> workspace, c10::optional<torch::Tensor> tile_done) {
  const c10::cuda::CUDAGuard device_guard(xn.device());
  const int M = static_cast<int>(xn.size(0));
  const int kb = static_cast<int>(K / 64);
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
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const uint4* ep = reinterpret_cast<const uint4*>(escapes.data_ptr<int16_t>());
  const uint32_t bx4 = exp_base_x4(static_cast<uint32_t>(exp_base));
  __half* lp = reinterpret_cast<__half*>(lowrank.data_ptr<at::Half>());

  if (M == 1) {
    const int rpc = static_cast<int>(rpc_or_warps);
    const int w = static_cast<int>(warps_or_sk);
    if (rpc == 1) {
      const int grid = N_eff;
      if (w == 4) nf12_hc_down_silu_m1_1row<4><<<grid, 128, 0, stream>>>(xp, wp, ep, bx4, kb, rank, hc_count, use_combine, lp, inj_ptr);
      else if (w == 16) nf12_hc_down_silu_m1_1row<16><<<grid, 512, 0, stream>>>(xp, wp, ep, bx4, kb, rank, hc_count, use_combine, lp, inj_ptr);
      else nf12_hc_down_silu_m1_1row<8><<<grid, 256, 0, stream>>>(xp, wp, ep, bx4, kb, rank, hc_count, use_combine, lp, inj_ptr);
    } else {
      const int grid = static_cast<int>(N_pad / 4);
      if (w == 2) nf12_hc_down_silu_m1_4row<2><<<grid, 64, 0, stream>>>(xp, wp, ep, bx4, kb, rank, hc_count, use_combine, lp, inj_ptr);
      else if (w == 8) nf12_hc_down_silu_m1_4row<8><<<grid, 256, 0, stream>>>(xp, wp, ep, bx4, kb, rank, hc_count, use_combine, lp, inj_ptr);
      else nf12_hc_down_silu_m1_4row<4><<<grid, 128, 0, stream>>>(xp, wp, ep, bx4, kb, rank, hc_count, use_combine, lp, inj_ptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {lowrank, injection};
  }

  const int grid_n = static_cast<int>(N_pad / 16);
  const int warps = static_cast<int>(rpc_or_warps);
  const int sk = static_cast<int>(warps_or_sk);
  float* ws = (sk > 1 && workspace.has_value()) ? workspace->data_ptr<float>() : nullptr;
  int32_t* td = (sk > 1 && tile_done.has_value()) ? tile_done->data_ptr<int32_t>() : nullptr;

#define RUN_NHC(W, MG, SK) \
  nf12_hc_down_silu_mma_1k<W, MG, SK><<<dim3(grid_n, SK), W * 32, 0, stream>>>( \
      xp, wp, ep, bx4, M, kb, rank, hc_count, N_eff, use_combine, lp, inj_ptr, ws, td)
#define DISP_NHC(W, MG) \
  if (sk <= 1) RUN_NHC(W, MG, 1); \
  else if (sk == 2) RUN_NHC(W, MG, 2); \
  else if (sk == 4) RUN_NHC(W, MG, 4); \
  else RUN_NHC(W, MG, 8);

  if (M <= 8) {
    if (warps == 4) { DISP_NHC(4, 1); } else { DISP_NHC(8, 1); }
  } else if (M <= 16) {
    if (warps == 4) { DISP_NHC(4, 2); } else { DISP_NHC(8, 2); }
  } else if (M <= 32) {
    if (warps == 4) { DISP_NHC(4, 4); } else { DISP_NHC(8, 4); }
  } else {
    TORCH_CHECK(false, "nf12_hc_down_silu supports M <= 32");
  }
#undef DISP_NHC
#undef RUN_NHC
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {lowrank, injection};
}

torch::Tensor nf12_hc_up_gate_mix_launch(
    torch::Tensor lowrank, torch::Tensor xn, torch::Tensor packed, torch::Tensor escapes,
    int64_t exp_base, int64_t hc_count) {
  const c10::cuda::CUDAGuard device_guard(xn.device());
  TORCH_CHECK(lowrank.size(1) == 256 && hc_count == 4);
  const int M = static_cast<int>(xn.size(0));
  const int H = static_cast<int>(xn.size(1) / 4);
  auto out = torch::empty({M, H}, xn.options());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const __half* lp = reinterpret_cast<const __half*>(lowrank.data_ptr<at::Half>());
  const __half* xp = reinterpret_cast<const __half*>(xn.data_ptr<at::Half>());
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const uint4* ep = reinterpret_cast<const uint4*>(escapes.data_ptr<int16_t>());
  const uint32_t bx4 = exp_base_x4(static_cast<uint32_t>(exp_base));
  __half* op = reinterpret_cast<__half*>(out.data_ptr<at::Half>());

  const int grid = H / 16;
  if (M == 1) {
    nf12_hc_up_gate_mix_m1_k256<<<grid, 128, 0, stream>>>(lp, xp, wp, ep, bx4, op, H);
  } else if (M <= 8) {
    nf12_hc_up_gate_mix_mma_k256<1><<<grid, 128, 0, stream>>>(lp, xp, wp, ep, bx4, op, M, H);
  } else if (M <= 16) {
    nf12_hc_up_gate_mix_mma_k256<2><<<grid, 128, 0, stream>>>(lp, xp, wp, ep, bx4, op, M, H);
  } else if (M <= 32) {
    nf12_hc_up_gate_mix_mma_k256<4><<<grid, 128, 0, stream>>>(lp, xp, wp, ep, bx4, op, M, H);
  } else {
    TORCH_CHECK(false, "nf12_hc_up_gate_mix supports M <= 32");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// ===========================================================================
// 4B. Phase 3 Track 1: TP2 Pipelined-Overlap NF12 HyperConnection (0-ULP)
//     Splits W_down by lowrank (256 -> 128/GPU) & W_up by H (2048 -> 1024/GPU),
//     overlaps 256B..8KB peer lowrank transit behind local W_up compute,
//     exchanges only 2KB..64KB block_input via in-band -0.0 NVLink IPC.
// ===========================================================================

__device__ __forceinline__ uint16_t hc_clear_pos_zero_u16(uint16_t v) {
  return (v == 0U) ? static_cast<uint16_t>(0x8000U) : v;
}

__device__ __forceinline__ uint32_t hc_clear_pos_zero_u16x2(uint32_t v) {
  uint32_t lo = v & 0xFFFFU;
  uint32_t hi = v & 0xFFFF0000U;
  lo = (lo == 0U) ? 0x8000U : lo;
  hi = (hi == 0U) ? 0x80000000U : hi;
  return lo | hi;
}

__device__ __forceinline__ uint4 hc_clear_pos_zero_u4(uint4 v) {
  v.x = hc_clear_pos_zero_u16x2(v.x);
  v.y = hc_clear_pos_zero_u16x2(v.y);
  v.z = hc_clear_pos_zero_u16x2(v.z);
  v.w = hc_clear_pos_zero_u16x2(v.w);
  return v;
}

__device__ __forceinline__ bool hc_has_pos_zero_u16x2(uint32_t v) {
  return ((v & 0xFFFFU) == 0U) || ((v & 0xFFFF0000U) == 0U);
}

__device__ __forceinline__ bool hc_has_pos_zero_u4(uint4 v) {
  return hc_has_pos_zero_u16x2(v.x) || hc_has_pos_zero_u16x2(v.y) ||
         hc_has_pos_zero_u16x2(v.z) || hc_has_pos_zero_u16x2(v.w);
}

__device__ __forceinline__ void hc_st_volatile_u16(uint16_t* ptr, uint16_t v) {
  asm volatile("st.volatile.global.u16 [%0], %1;" :: "l"(ptr), "h"(v) : "memory");
}

__device__ __forceinline__ void hc_st_volatile_u4(uint4* ptr, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint4 hc_ld_volatile_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr) : "memory");
  return v;
}

template <int Warps, int SplitK>
__global__ void __launch_bounds__(Warps * 32) nf12_hc_down_silu_tp2_m1_4row(
    const __half* __restrict__ xn,
    const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    int kb,
    int hc_count,
    bool use_combine,
    int tp_rank,
    __half* __restrict__ lowrank_local,
    __half* __restrict__ injection,
    uint16_t* __restrict__ peer_lr_u16,
    uint4* __restrict__ local_lr_u4,
    const uint32_t* __restrict__ d_hc_down_seq,
    float* __restrict__ workspace,
    int32_t* __restrict__ tile_done) {
  constexpr int Parts = Warps * 4;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int part = tid >> 3;
  const int bx = blockIdx.x;
  const int sk = blockIdx.y;

  const uint32_t seq = d_hc_down_seq[0];
  if (bx == 0 && sk == 0) {
    const uint32_t clr_slot = (seq + 2U) & 3U;
    uint4* clr_ptr = local_lr_u4 + static_cast<size_t>(clr_slot) * (32 * 16);
    const uint4 zero_u4 = {0U, 0U, 0U, 0U};
    for (int i = tid; i < 32 * 16; i += Warps * 32) {
      hc_st_volatile_u4(clr_ptr + i, zero_u4);
    }
  }

  const int chunk = (kb + SplitK - 1) / SplitK;
  const int k_begin = sk * chunk;
  const int k_end = min(kb, k_begin + chunk);
  const int count = max(0, k_end - k_begin);

  const bool is_inj = (bx >= 32);
  const int wt = is_inj ? 16 : (tp_rank * 8 + (bx >> 2));
  const int sub = is_inj ? (bx - 32) : (bx & 3);
  const int packed_lane = sub * 8 + (lane & 7);
  const uint8_t* first =
      weights + (static_cast<size_t>(wt) * kb + k_begin) * kSuperAtomBytes + packed_lane * 16;

  float sums[2][2]{};
  uint4 loaded[3];
  if (part < count) {
    const uint8_t* ptr = first + static_cast<size_t>(part) * kSuperAtomBytes;
    loaded[0] = __ldg(reinterpret_cast<const uint4*>(ptr));
    loaded[1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
    loaded[2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
  }

  for (int p = part; p < count; p += Parts) {
    uint32_t values[4][4];
    decode_fp16_fragments_4(loaded, base_x4, escapes, values);
    if (p + Parts < count) {
      const uint8_t* ptr = first + static_cast<size_t>(p + Parts) * kSuperAtomBytes;
      loaded[0] = __ldg(reinterpret_cast<const uint4*>(ptr));
      loaded[1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      loaded[2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = (k_begin + p) * 64 + j * 16 + 2 * (lane & 3);
      const float2 xa = __half22float2(__ldg(reinterpret_cast<const __half2*>(xn + col)));
      const float2 xb = __half22float2(__ldg(reinterpret_cast<const __half2*>(xn + col + 8)));
#pragma unroll
      for (int row = 0; row < 2; ++row) {
        const float2 wa = half2_to_float2(values[j][row]);
        const float2 wb = half2_to_float2(values[j][row + 2]);
        sums[row][0] = __fmaf_rn(wa.x, xa.x, sums[row][0]);
        sums[row][1] = __fmaf_rn(wa.y, xa.y, sums[row][1]);
        sums[row][0] = __fmaf_rn(wb.x, xb.x, sums[row][0]);
        sums[row][1] = __fmaf_rn(wb.y, xb.y, sums[row][1]);
      }
    }
  }

  __shared__ float partial[Warps][4];
#pragma unroll
  for (int row = 0; row < 2; ++row) {
    float sum = sums[row][0] + sums[row][1];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 8);
    sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    if (lane < 8 && (lane & 3) == 0) partial[warp][(lane >> 2) + row * 2] = sum;
  }
  __syncthreads();

  auto emit_val = [&](int col, float sum) {
    const __half raw_h = __float2half_rn(sum);
    if (!is_inj) {
      const int local_n = (bx >> 2) * 16 + sub * 2 + (col & 1) + (col >> 1) * 8;
      const float xv = __half2float(raw_h) * (1.0f / static_cast<float>(hc_count));
      const __half out_h = __float2half_rn(xv / (1.0f + expf(-xv)));
      lowrank_local[local_n] = out_h;
      uint16_t* peer_slot = peer_lr_u16 + static_cast<size_t>(seq & 3U) * (32 * 128);
      hc_st_volatile_u16(peer_slot + local_n, hc_clear_pos_zero_u16(__half_as_ushort(out_h)));
    } else if (use_combine && col < 2) {
      const int inj_idx = sub * 2 + col;
      if (inj_idx < hc_count) injection[inj_idx] = raw_h;
    }
  };

  if constexpr (SplitK == 1) {
    if (tid < 4) {
      float sum = partial[0][tid];
#pragma unroll
      for (int w = 1; w < Warps; ++w) sum += partial[w][tid];
      emit_val(tid, sum);
    }
  } else {
    float* tile_ws = workspace + static_cast<size_t>(bx) * SplitK * 4;
    if (tid < 4) {
      float sum = partial[0][tid];
#pragma unroll
      for (int w = 1; w < Warps; ++w) sum += partial[w][tid];
      st_global_cg(&tile_ws[sk * 4 + tid], sum);
    }
    __threadfence();
    __syncthreads();
    __shared__ bool is_last;
    if (tid == 0) {
      int prev = atomicAdd(&tile_done[bx], 1);
      is_last = (prev == SplitK - 1);
    }
    __syncthreads();
    if (is_last) {
      if (tid < 4) {
        float sum = ld_global_cg(&tile_ws[0 * 4 + tid]);
#pragma unroll
        for (int s_i = 1; s_i < SplitK; ++s_i) {
          sum += ld_global_cg(&tile_ws[s_i * 4 + tid]);
        }
        emit_val(tid, sum);
      }
      __syncthreads();
      if (tid == 0) {
        atomicExch(&tile_done[bx], 0);
      }
    }
  }
}

template <int Warps, int MGroups, int SplitK>
__global__ void __launch_bounds__(Warps * 32) nf12_hc_down_silu_tp2_mma_1k(
    const __half* __restrict__ xn,
    const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    int m,
    int kb,
    int hc_count,
    bool use_combine,
    int tp_rank,
    __half* __restrict__ lowrank_local,
    __half* __restrict__ injection,
    uint16_t* __restrict__ peer_lr_u16,
    uint4* __restrict__ local_lr_u4,
    const uint32_t* __restrict__ d_hc_down_seq,
    float* __restrict__ workspace,
    int32_t* __restrict__ tile_done) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int lt = blockIdx.x;  // 0..7 = lowrank, 8 = injection
  const int sk = blockIdx.y;

  const uint32_t seq = d_hc_down_seq[0];
  if (lt == 0 && sk == 0) {
    const uint32_t clr_slot = (seq + 2U) & 3U;
    uint4* clr_ptr = local_lr_u4 + static_cast<size_t>(clr_slot) * (32 * 16);
    const uint4 zero_u4 = {0U, 0U, 0U, 0U};
    for (int i = tid; i < 32 * 16; i += Warps * 32) {
      hc_st_volatile_u4(clr_ptr + i, zero_u4);
    }
  }

  const bool is_inj = (lt >= 8);
  const int wt = is_inj ? 16 : (tp_rank * 8 + lt);
  const int chunk = (kb + SplitK - 1) / SplitK;
  const int k_begin = sk * chunk;
  const int k_end = min(kb, k_begin + chunk);
  const int count = max(0, k_end - k_begin);
  const int64_t ldx = static_cast<int64_t>(kb) * 64;

  const uint8_t* first =
      weights + (static_cast<size_t>(wt) * kb + k_begin + warp) * kSuperAtomBytes + lane * 16;

  uint4 ring[2][3];
  float acc[MGroups][4]{};

#pragma unroll
  for (int d = 0; d < 2; ++d) {
    if (warp + d * Warps < count) {
      const uint8_t* ptr = first + static_cast<size_t>(d * Warps) * kSuperAtomBytes;
      ring[d][0] = __ldg(reinterpret_cast<const uint4*>(ptr));
      ring[d][1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      ring[d][2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
  }

  const __half* x_ptrs[MGroups];
  const int g = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int tok = min(mg * 8 + g, m - 1);
    x_ptrs[mg] = xn + static_cast<size_t>(tok) * ldx + k_begin * 64 + 2 * t;
  }

  for (int step = 0; warp + step * Warps < count; step += 2) {
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      const int p = warp + (step + d) * Warps;
      if (p < count) {
        uint32_t a[4][4];
        decode_fp16_fragments_4(ring[d], base_x4, escapes, a);
        if (p + 2 * Warps < count) {
          const uint8_t* ptr = first + static_cast<size_t>((step + d + 2) * Warps) * kSuperAtomBytes;
          ring[d][0] = __ldg(reinterpret_cast<const uint4*>(ptr));
          ring[d][1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
          ring[d][2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
        }
#pragma unroll
        for (int atom = 0; atom < 4; ++atom) {
          const int k_off = p * 64 + atom * 16;
#pragma unroll
          for (int mg = 0; mg < MGroups; ++mg) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_ptrs[mg] + k_off);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_ptrs[mg] + k_off + 8);
            mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], b0);
            mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], b1);
          }
        }
      }
    }
  }

  __shared__ float partial[Warps][8][20];
  const int row = g;
  const int tok_in_g = 2 * t;
  const int tile_stride = m * 16;
  float* tile_ws = workspace + static_cast<size_t>(lt) * SplitK * tile_stride;
  uint16_t* peer_slot = peer_lr_u16 + static_cast<size_t>(seq & 3U) * (32 * 128);

  auto emit_elem = [&](int tok, int col, float sum) {
    const __half raw_h = __float2half_rn(sum);
    if (!is_inj) {
      const int local_n = lt * 16 + col;
      const float xv = __half2float(raw_h) * (1.0f / static_cast<float>(hc_count));
      const __half out_h = __float2half_rn(xv / (1.0f + expf(-xv)));
      const size_t idx = static_cast<size_t>(tok) * 128 + local_n;
      lowrank_local[idx] = out_h;
      hc_st_volatile_u16(peer_slot + idx, hc_clear_pos_zero_u16(__half_as_ushort(out_h)));
    } else if (use_combine && col < hc_count) {
      injection[static_cast<size_t>(tok) * hc_count + col] = raw_h;
    }
  };

#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    partial[warp][tok_in_g][row] = acc[mg][0];
    partial[warp][tok_in_g + 1][row] = acc[mg][1];
    partial[warp][tok_in_g][row + 8] = acc[mg][2];
    partial[warp][tok_in_g + 1][row + 8] = acc[mg][3];
    __syncthreads();
    const int m_rem = min(8, m - mg * 8);
    if (m_rem > 0) {
      for (int i = tid; i < m_rem * 16; i += Warps * 32) {
        const int lt_tok = i >> 4;
        const int col = i & 15;
        if (!is_inj || col < hc_count) {
          float sum = partial[0][lt_tok][col];
#pragma unroll
          for (int w = 1; w < Warps; ++w) sum += partial[w][lt_tok][col];
          const int tok = mg * 8 + lt_tok;
          if constexpr (SplitK == 1) {
            emit_elem(tok, col, sum);
          } else {
            st_global_cg(&tile_ws[sk * tile_stride + tok * 16 + col], sum);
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
      int prev = atomicAdd(&tile_done[lt], 1);
      is_last = (prev == SplitK - 1);
    }
    __syncthreads();
    if (is_last) {
      for (int i = tid; i < m * 16; i += Warps * 32) {
        const int tok = i >> 4;
        const int col = i & 15;
        if (!is_inj || col < hc_count) {
          float sum = ld_global_cg(&tile_ws[0 * tile_stride + i]);
#pragma unroll
          for (int s_i = 1; s_i < SplitK; ++s_i) {
            sum += ld_global_cg(&tile_ws[s_i * tile_stride + i]);
          }
          emit_elem(tok, col, sum);
        }
      }
      __syncthreads();
      if (tid == 0) {
        atomicExch(&tile_done[lt], 0);
      }
    }
  }
}

__global__ void __launch_bounds__(128) nf12_hc_up_gate_mix_tp2_m1_k256(
    const __half* __restrict__ lowrank_local,
    const __half* __restrict__ xn,
    const uint8_t* __restrict__ w_up_packed,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    __half* __restrict__ out,
    int H,
    int tp_rank,
    const uint4* __restrict__ local_lr_u4,
    uint4* __restrict__ peer_out_u4,
    uint4* __restrict__ local_out_u4,
    uint32_t* __restrict__ d_hc_down_seq,
    uint32_t* __restrict__ d_hc_up_seq) {
  const int bx = blockIdx.x;  // 0..63
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int s = tid >> 5;  // 0..3 = HC stream
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint32_t seq = d_hc_up_seq[bx];

  __shared__ __half sLR_local[128];
  __shared__ __half sLR_peer[128];
  if (tid < 16) {
    *reinterpret_cast<float4*>(&sLR_local[tid * 8]) =
        __ldg(reinterpret_cast<const float4*>(lowrank_local) + tid);
  }
  __syncthreads();

  const int tiles_per_stream = H >> 4;
  const int half_tiles = tiles_per_stream >> 1;
  const int h_tile_off = tp_rank * half_tiles;
  const int tile = s * tiles_per_stream + h_tile_off + bx;
  const uint8_t* tile_base =
      w_up_packed + static_cast<size_t>(tile) * 4 * kSuperAtomBytes + lane * 16;

  const int kb_local_0 = tp_rank * 2;
  const int kb_peer_0 = (1 - tp_rank) * 2;
  float g0 = 0.0f, g1 = 0.0f;

  // Phase A: Local lowrank half (overlaps peer_lr NVLink transit!)
  uint4 p[3];
  {
    const uint8_t* ptr0 = tile_base + static_cast<size_t>(kb_local_0) * kSuperAtomBytes;
    p[0] = __ldg(reinterpret_cast<const uint4*>(ptr0));
    p[1] = __ldg(reinterpret_cast<const uint4*>(ptr0 + kPlaneBytes));
    p[2] = __ldg(reinterpret_cast<const uint4*>(ptr0 + 2 * kPlaneBytes));
  }
#pragma unroll
  for (int step = 0; step < 2; ++step) {
    uint32_t a[4][4];
    decode_fp16_fragments_4(p, base_x4, escapes, a);
    if (step == 0) {
      const uint8_t* nptr = tile_base + static_cast<size_t>(kb_local_0 + 1) * kSuperAtomBytes;
      p[0] = __ldg(reinterpret_cast<const uint4*>(nptr));
      p[1] = __ldg(reinterpret_cast<const uint4*>(nptr + kPlaneBytes));
      p[2] = __ldg(reinterpret_cast<const uint4*>(nptr + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int c0 = step * 64 + atom * 16 + 2 * t;
      const float2 xa = __half22float2(*reinterpret_cast<const __half2*>(&sLR_local[c0]));
      const float2 xb = __half22float2(*reinterpret_cast<const __half2*>(&sLR_local[c0 + 8]));
      const float2 w0a = half2_to_float2(a[atom][0]);
      const float2 w1a = half2_to_float2(a[atom][1]);
      const float2 w0b = half2_to_float2(a[atom][2]);
      const float2 w1b = half2_to_float2(a[atom][3]);
      g0 = __fmaf_rn(w0a.x, xa.x, g0);
      g0 = __fmaf_rn(w0a.y, xa.y, g0);
      g0 = __fmaf_rn(w0b.x, xb.x, g0);
      g0 = __fmaf_rn(w0b.y, xb.y, g0);
      g1 = __fmaf_rn(w1a.x, xa.x, g1);
      g1 = __fmaf_rn(w1a.y, xa.y, g1);
      g1 = __fmaf_rn(w1b.x, xb.x, g1);
      g1 = __fmaf_rn(w1b.y, xb.y, g1);
    }
  }

  // Phase B: Prefetch first peer weight tile, then poll peer lowrank into sLR_peer
  {
    const uint8_t* ptr0 = tile_base + static_cast<size_t>(kb_peer_0) * kSuperAtomBytes;
    p[0] = __ldg(reinterpret_cast<const uint4*>(ptr0));
    p[1] = __ldg(reinterpret_cast<const uint4*>(ptr0 + kPlaneBytes));
    p[2] = __ldg(reinterpret_cast<const uint4*>(ptr0 + 2 * kPlaneBytes));
  }
  if (tid < 16) {
    const uint4* lr_slot = local_lr_u4 + static_cast<size_t>(seq & 3U) * (32 * 16);
    uint4 pv;
    while (true) {
      pv = hc_ld_volatile_u4(lr_slot + tid);
      if (!hc_has_pos_zero_u4(pv)) break;
    }
    *reinterpret_cast<uint4*>(&sLR_peer[tid * 8]) = pv;
  }
  __syncthreads();

#pragma unroll
  for (int step = 0; step < 2; ++step) {
    uint32_t a[4][4];
    decode_fp16_fragments_4(p, base_x4, escapes, a);
    if (step == 0) {
      const uint8_t* nptr = tile_base + static_cast<size_t>(kb_peer_0 + 1) * kSuperAtomBytes;
      p[0] = __ldg(reinterpret_cast<const uint4*>(nptr));
      p[1] = __ldg(reinterpret_cast<const uint4*>(nptr + kPlaneBytes));
      p[2] = __ldg(reinterpret_cast<const uint4*>(nptr + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int c0 = step * 64 + atom * 16 + 2 * t;
      const float2 xa = __half22float2(*reinterpret_cast<const __half2*>(&sLR_peer[c0]));
      const float2 xb = __half22float2(*reinterpret_cast<const __half2*>(&sLR_peer[c0 + 8]));
      const float2 w0a = half2_to_float2(a[atom][0]);
      const float2 w1a = half2_to_float2(a[atom][1]);
      const float2 w0b = half2_to_float2(a[atom][2]);
      const float2 w1b = half2_to_float2(a[atom][3]);
      g0 = __fmaf_rn(w0a.x, xa.x, g0);
      g0 = __fmaf_rn(w0a.y, xa.y, g0);
      g0 = __fmaf_rn(w0b.x, xb.x, g0);
      g0 = __fmaf_rn(w0b.y, xb.y, g0);
      g1 = __fmaf_rn(w1a.x, xa.x, g1);
      g1 = __fmaf_rn(w1a.y, xa.y, g1);
      g1 = __fmaf_rn(w1b.x, xb.x, g1);
      g1 = __fmaf_rn(w1b.y, xb.y, g1);
    }
  }

  g0 += __shfl_xor_sync(0xffffffffu, g0, 1);
  g0 += __shfl_xor_sync(0xffffffffu, g0, 2);
  g1 += __shfl_xor_sync(0xffffffffu, g1, 1);
  g1 += __shfl_xor_sync(0xffffffffu, g1, 2);

  __shared__ float sMix[4][16];
  if (t == 0) {
    const int x_base = s * H + (h_tile_off + bx) * 16;
    const float gf0 = __half2float(__float2half_rn(g0));
    const float gf1 = __half2float(__float2half_rn(g1));
    sMix[s][g] = (1.0f / (1.0f + expf(-gf0))) * __half2float(xn[x_base + g]);
    sMix[s][g + 8] = (1.0f / (1.0f + expf(-gf1))) * __half2float(xn[x_base + g + 8]);
  }
  __syncthreads();

  __shared__ __half sOut[16];
  if (tid < 32) {
    if (tid < 16) {
      const float sum = sMix[0][tid] + sMix[1][tid] + sMix[2][tid] + sMix[3][tid];
      sOut[tid] = __float2half_rn(sum * 0.25f);
    }
    __syncwarp();
    if (tid < 2) {
      const uint32_t epoch = seq & 1U;
      const int half_u4 = H >> 4;  // 128
      const size_t ipc_idx = static_cast<size_t>(epoch) * (32 * half_u4) +
                             static_cast<size_t>(bx) * 2 + tid;
      const uint4 my_v = reinterpret_cast<const uint4*>(sOut)[tid];
      uint4* out_u4 = reinterpret_cast<uint4*>(out);
      out_u4[static_cast<size_t>(tp_rank) * half_u4 + bx * 2 + tid] = my_v;
      hc_st_volatile_u4(peer_out_u4 + ipc_idx, hc_clear_pos_zero_u4(my_v));
      uint4 peer_v;
      while (true) {
        peer_v = hc_ld_volatile_u4(local_out_u4 + ipc_idx);
        if (!hc_has_pos_zero_u4(peer_v)) break;
      }
      const uint4 zero_u4 = {0U, 0U, 0U, 0U};
      hc_st_volatile_u4(local_out_u4 + ipc_idx, zero_u4);
      out_u4[static_cast<size_t>(1 - tp_rank) * half_u4 + bx * 2 + tid] = peer_v;
      if (tid == 0) {
        d_hc_up_seq[bx] = seq + 1U;
        if (bx == 0) d_hc_down_seq[0] = seq + 1U;
      }
    }
  }
}

template <int MGroups>
__global__ void __launch_bounds__(128) nf12_hc_up_gate_mix_tp2_mma_k256(
    const __half* __restrict__ lowrank_local,
    const __half* __restrict__ xn,
    const uint8_t* __restrict__ w_up_packed,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    __half* __restrict__ out,
    int M,
    int H,
    int tp_rank,
    const uint4* __restrict__ local_lr_u4,
    uint4* __restrict__ peer_out_u4,
    uint4* __restrict__ local_out_u4,
    uint32_t* __restrict__ d_hc_down_seq,
    uint32_t* __restrict__ d_hc_up_seq) {
  const int bx = blockIdx.x;  // 0..63
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int s = tid >> 5;  // 0..3 = HC stream
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint32_t seq = d_hc_up_seq[bx];

  __shared__ __half sLR_local[MGroups * 8][128];
  __shared__ __half sLR_peer[MGroups * 8][128];
  const float4* lr_src = reinterpret_cast<const float4*>(lowrank_local);
  const int total_vec = M * 16;
  for (int idx = tid; idx < total_vec; idx += 128) {
    const int lm = idx >> 4;
    const int lv = idx & 15;
    *reinterpret_cast<float4*>(&sLR_local[lm][lv * 8]) = __ldg(lr_src + idx);
  }
  __syncthreads();

  const int tiles_per_stream = H >> 4;
  const int half_tiles = tiles_per_stream >> 1;
  const int h_tile_off = tp_rank * half_tiles;
  const int tile = s * tiles_per_stream + h_tile_off + bx;
  const uint8_t* tile_base =
      w_up_packed + static_cast<size_t>(tile) * 4 * kSuperAtomBytes + lane * 16;

  const int kb_local_0 = tp_rank * 2;
  const int kb_peer_0 = (1 - tp_rank) * 2;
  float acc[MGroups][4]{};

  // Phase A: Local lowrank half (overlaps peer_lr NVLink transit!)
  uint4 p[3];
  {
    const uint8_t* ptr0 = tile_base + static_cast<size_t>(kb_local_0) * kSuperAtomBytes;
    p[0] = __ldg(reinterpret_cast<const uint4*>(ptr0));
    p[1] = __ldg(reinterpret_cast<const uint4*>(ptr0 + kPlaneBytes));
    p[2] = __ldg(reinterpret_cast<const uint4*>(ptr0 + 2 * kPlaneBytes));
  }
#pragma unroll
  for (int step = 0; step < 2; ++step) {
    uint32_t a[4][4];
    decode_fp16_fragments_4(p, base_x4, escapes, a);
    if (step == 0) {
      const uint8_t* nptr = tile_base + static_cast<size_t>(kb_local_0 + 1) * kSuperAtomBytes;
      p[0] = __ldg(reinterpret_cast<const uint4*>(nptr));
      p[1] = __ldg(reinterpret_cast<const uint4*>(nptr + kPlaneBytes));
      p[2] = __ldg(reinterpret_cast<const uint4*>(nptr + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int k_off = step * 64 + atom * 16;
#pragma unroll
      for (int mg = 0; mg < MGroups; ++mg) {
        const int tok = min(mg * 8 + g, M - 1);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sLR_local[tok][k_off + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sLR_local[tok][k_off + 8 + 2 * t]);
        mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], b0);
        mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], b1);
      }
    }
  }

  // Phase B: Prefetch peer weight tile, then poll peer lowrank into sLR_peer
  {
    const uint8_t* ptr0 = tile_base + static_cast<size_t>(kb_peer_0) * kSuperAtomBytes;
    p[0] = __ldg(reinterpret_cast<const uint4*>(ptr0));
    p[1] = __ldg(reinterpret_cast<const uint4*>(ptr0 + kPlaneBytes));
    p[2] = __ldg(reinterpret_cast<const uint4*>(ptr0 + 2 * kPlaneBytes));
  }
  {
    const uint4* lr_slot = local_lr_u4 + static_cast<size_t>(seq & 3U) * (32 * 16);
    for (int idx = tid; idx < total_vec; idx += 128) {
      const int lm = idx >> 4;
      const int lv = idx & 15;
      uint4 pv;
      while (true) {
        pv = hc_ld_volatile_u4(lr_slot + idx);
        if (!hc_has_pos_zero_u4(pv)) break;
      }
      *reinterpret_cast<uint4*>(&sLR_peer[lm][lv * 8]) = pv;
    }
  }
  __syncthreads();

#pragma unroll
  for (int step = 0; step < 2; ++step) {
    uint32_t a[4][4];
    decode_fp16_fragments_4(p, base_x4, escapes, a);
    if (step == 0) {
      const uint8_t* nptr = tile_base + static_cast<size_t>(kb_peer_0 + 1) * kSuperAtomBytes;
      p[0] = __ldg(reinterpret_cast<const uint4*>(nptr));
      p[1] = __ldg(reinterpret_cast<const uint4*>(nptr + kPlaneBytes));
      p[2] = __ldg(reinterpret_cast<const uint4*>(nptr + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int k_off = step * 64 + atom * 16;
#pragma unroll
      for (int mg = 0; mg < MGroups; ++mg) {
        const int tok = min(mg * 8 + g, M - 1);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sLR_peer[tok][k_off + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sLR_peer[tok][k_off + 8 + 2 * t]);
        mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], b0);
        mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], b1);
      }
    }
  }

  __shared__ float sMix[4][MGroups * 8][16];
  const int stride_x = 4 * H;
  const int x_col0 = s * H + (h_tile_off + bx) * 16 + g;
  const int x_col1 = x_col0 + 8;
  const int tok_lo = 2 * t;
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int t0 = mg * 8 + tok_lo;
    const int t1 = t0 + 1;
    if (t0 < M) {
      const float g0 = __half2float(__float2half_rn(acc[mg][0]));
      const float g2 = __half2float(__float2half_rn(acc[mg][2]));
      sMix[s][t0][g] = (1.0f / (1.0f + expf(-g0))) * __half2float(xn[static_cast<size_t>(t0) * stride_x + x_col0]);
      sMix[s][t0][g + 8] = (1.0f / (1.0f + expf(-g2))) * __half2float(xn[static_cast<size_t>(t0) * stride_x + x_col1]);
    }
    if (t1 < M) {
      const float g1 = __half2float(__float2half_rn(acc[mg][1]));
      const float g3 = __half2float(__float2half_rn(acc[mg][3]));
      sMix[s][t1][g] = (1.0f / (1.0f + expf(-g1))) * __half2float(xn[static_cast<size_t>(t1) * stride_x + x_col0]);
      sMix[s][t1][g + 8] = (1.0f / (1.0f + expf(-g3))) * __half2float(xn[static_cast<size_t>(t1) * stride_x + x_col1]);
    }
  }
  __syncthreads();

  __shared__ __half sOut[MGroups * 8][16];
  for (int i = tid; i < M * 16; i += 128) {
    const int tok = i >> 4;
    const int col = i & 15;
    const float sum = sMix[0][tok][col] + sMix[1][tok][col] + sMix[2][tok][col] + sMix[3][tok][col];
    sOut[tok][col] = __float2half_rn(sum * 0.25f);
  }
  __syncthreads();

  const uint32_t epoch = seq & 1U;
  const int half_u4 = H >> 4;  // 128
  const int full_u4 = H >> 3;  // 256
  const size_t epoch_off = static_cast<size_t>(epoch) * (32 * half_u4);
  uint4* out_u4 = reinterpret_cast<uint4*>(out);
  const uint4 zero_u4 = {0U, 0U, 0U, 0U};

  for (int idx = tid; idx < M * 2; idx += 128) {
    const int tok = idx >> 1;
    const int u = idx & 1;
    const uint4 my_v = reinterpret_cast<const uint4*>(&sOut[tok][0])[u];
    const size_t ipc_idx = epoch_off + static_cast<size_t>(tok) * half_u4 + bx * 2 + u;
    out_u4[static_cast<size_t>(tok) * full_u4 + static_cast<size_t>(tp_rank) * half_u4 + bx * 2 + u] = my_v;
    hc_st_volatile_u4(peer_out_u4 + ipc_idx, hc_clear_pos_zero_u4(my_v));
    uint4 peer_v;
    while (true) {
      peer_v = hc_ld_volatile_u4(local_out_u4 + ipc_idx);
      if (!hc_has_pos_zero_u4(peer_v)) break;
    }
    hc_st_volatile_u4(local_out_u4 + ipc_idx, zero_u4);
    out_u4[static_cast<size_t>(tok) * full_u4 + static_cast<size_t>(1 - tp_rank) * half_u4 + bx * 2 + u] = peer_v;
  }
  if (tid == 0) {
    d_hc_up_seq[bx] = seq + 1U;
    if (bx == 0) d_hc_down_seq[0] = seq + 1U;
  }
}

std::pair<torch::Tensor, c10::optional<torch::Tensor>> nf12_hc_down_silu_tp2_launch(
    torch::Tensor xn, torch::Tensor packed, torch::Tensor escapes, int64_t exp_base,
    int64_t K, int64_t hc_count, bool use_combine,
    int64_t tp_rank, uint64_t peer_lr_ptr, uint64_t local_lr_ptr, uint64_t d_hc_down_seq_ptr,
    int64_t warps, int64_t sk,
    c10::optional<torch::Tensor> workspace, c10::optional<torch::Tensor> tile_done) {
  const c10::cuda::CUDAGuard device_guard(xn.device());
  const int M = static_cast<int>(xn.size(0));
  TORCH_CHECK(M >= 1 && M <= 32 && hc_count == 4 && (tp_rank == 0 || tp_rank == 1));
  const int kb = static_cast<int>(K / 64);
  auto lowrank_local = torch::empty({M, 128}, xn.options());
  c10::optional<torch::Tensor> injection = c10::nullopt;
  __half* inj_ptr = nullptr;
  if (use_combine) {
    auto inj = torch::empty({M, hc_count}, xn.options());
    inj_ptr = reinterpret_cast<__half*>(inj.data_ptr<at::Half>());
    injection = inj;
  }
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const __half* xp = reinterpret_cast<const __half*>(xn.data_ptr<at::Half>());
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const uint4* ep = reinterpret_cast<const uint4*>(escapes.data_ptr<int16_t>());
  const uint32_t bx4 = exp_base_x4(static_cast<uint32_t>(exp_base));
  __half* lp = reinterpret_cast<__half*>(lowrank_local.data_ptr<at::Half>());
  auto* peer_lr = reinterpret_cast<uint16_t*>(peer_lr_ptr);
  auto* local_lr = reinterpret_cast<uint4*>(local_lr_ptr);
  auto* d_down_seq = reinterpret_cast<const uint32_t*>(d_hc_down_seq_ptr);
  float* ws = (sk > 1 && workspace.has_value()) ? workspace->data_ptr<float>() : nullptr;
  int32_t* td = (sk > 1 && tile_done.has_value()) ? tile_done->data_ptr<int32_t>() : nullptr;

  if (M == 1) {
    const int grid_n = use_combine ? 34 : 32;
#define RUN_TP2_M1(W, SK) \
  nf12_hc_down_silu_tp2_m1_4row<W, SK><<<dim3(grid_n, SK), W * 32, 0, stream>>>( \
      xp, wp, ep, bx4, kb, static_cast<int>(hc_count), use_combine, static_cast<int>(tp_rank), \
      lp, inj_ptr, peer_lr, local_lr, d_down_seq, ws, td)
    if (sk <= 1) {
      if (warps == 4) { RUN_TP2_M1(4, 1); } else { RUN_TP2_M1(8, 1); }
    } else if (sk == 2) {
      if (warps == 4) { RUN_TP2_M1(4, 2); } else { RUN_TP2_M1(8, 2); }
    } else {
      if (warps == 4) { RUN_TP2_M1(4, 4); } else { RUN_TP2_M1(8, 4); }
    }
#undef RUN_TP2_M1
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {lowrank_local, injection};
  }

  const int grid_n = use_combine ? 9 : 8;
#define RUN_TP2_MMA(W, MG, SK) \
  nf12_hc_down_silu_tp2_mma_1k<W, MG, SK><<<dim3(grid_n, SK), W * 32, 0, stream>>>( \
      xp, wp, ep, bx4, M, kb, static_cast<int>(hc_count), use_combine, static_cast<int>(tp_rank), \
      lp, inj_ptr, peer_lr, local_lr, d_down_seq, ws, td)
#define DISP_TP2_MMA(W, MG) \
  if (sk <= 1) RUN_TP2_MMA(W, MG, 1); \
  else if (sk == 2) RUN_TP2_MMA(W, MG, 2); \
  else if (sk == 4) RUN_TP2_MMA(W, MG, 4); \
  else RUN_TP2_MMA(W, MG, 8);

  if (M <= 8) {
    if (warps == 4) { DISP_TP2_MMA(4, 1); } else { DISP_TP2_MMA(8, 1); }
  } else if (M <= 16) {
    if (warps == 4) { DISP_TP2_MMA(4, 2); } else { DISP_TP2_MMA(8, 2); }
  } else {
    if (warps == 4) { DISP_TP2_MMA(4, 4); } else { DISP_TP2_MMA(8, 4); }
  }
#undef DISP_TP2_MMA
#undef RUN_TP2_MMA
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {lowrank_local, injection};
}

__global__ void __launch_bounds__(256) nf12_hc_up_gate_mix_tp2_m1_k256_w8(
    const __half* __restrict__ lowrank_local,
    const __half* __restrict__ xn,
    const uint8_t* __restrict__ w_up_packed,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    __half* __restrict__ out,
    int H,
    int tp_rank,
    const uint4* __restrict__ local_lr_u4,
    uint4* __restrict__ peer_out_u4,
    uint4* __restrict__ local_out_u4,
    uint32_t* __restrict__ d_hc_down_seq,
    uint32_t* __restrict__ d_hc_up_seq) {
  const int bx = blockIdx.x;  // 0..63
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;  // 0..7
  const int s = warp >> 1;    // 0..3 = HC stream
  const int sub = warp & 1;   // 0..1 = kb sub-warp
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint32_t seq = d_hc_up_seq[bx];

  __shared__ __half sLR_local[128];
  __shared__ __half sLR_peer[128];
  if (tid < 16) {
    *reinterpret_cast<float4*>(&sLR_local[tid * 8]) =
        __ldg(reinterpret_cast<const float4*>(lowrank_local) + tid);
  }
  __syncthreads();

  const int tiles_per_stream = H >> 4;
  const int half_tiles = tiles_per_stream >> 1;
  const int h_tile_off = tp_rank * half_tiles;
  const int tile = s * tiles_per_stream + h_tile_off + bx;
  const uint8_t* tile_base =
      w_up_packed + static_cast<size_t>(tile) * 4 * kSuperAtomBytes + lane * 16;

  const int kb_local = tp_rank * 2 + sub;
  const int kb_peer = (1 - tp_rank) * 2 + sub;
  float g0 = 0.0f, g1 = 0.0f;

  // Phase A: Local lowrank half (1 super-atom/warp, 8 warps/CTA = 2x MLP!)
  uint4 p[3];
  {
    const uint8_t* ptr0 = tile_base + static_cast<size_t>(kb_local) * kSuperAtomBytes;
    p[0] = __ldg(reinterpret_cast<const uint4*>(ptr0));
    p[1] = __ldg(reinterpret_cast<const uint4*>(ptr0 + kPlaneBytes));
    p[2] = __ldg(reinterpret_cast<const uint4*>(ptr0 + 2 * kPlaneBytes));
  }
  // Issue peer weight prefetch early while decoding Phase A!
  uint4 p_next[3];
  {
    const uint8_t* ptr1 = tile_base + static_cast<size_t>(kb_peer) * kSuperAtomBytes;
    p_next[0] = __ldg(reinterpret_cast<const uint4*>(ptr1));
    p_next[1] = __ldg(reinterpret_cast<const uint4*>(ptr1 + kPlaneBytes));
    p_next[2] = __ldg(reinterpret_cast<const uint4*>(ptr1 + 2 * kPlaneBytes));
  }
  {
    uint32_t a[4][4];
    decode_fp16_fragments_4(p, base_x4, escapes, a);
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int c0 = sub * 64 + atom * 16 + 2 * t;
      const float2 xa = __half22float2(*reinterpret_cast<const __half2*>(&sLR_local[c0]));
      const float2 xb = __half22float2(*reinterpret_cast<const __half2*>(&sLR_local[c0 + 8]));
      const float2 w0a = half2_to_float2(a[atom][0]);
      const float2 w1a = half2_to_float2(a[atom][1]);
      const float2 w0b = half2_to_float2(a[atom][2]);
      const float2 w1b = half2_to_float2(a[atom][3]);
      g0 = __fmaf_rn(w0a.x, xa.x, g0);
      g0 = __fmaf_rn(w0a.y, xa.y, g0);
      g0 = __fmaf_rn(w0b.x, xb.x, g0);
      g0 = __fmaf_rn(w0b.y, xb.y, g0);
      g1 = __fmaf_rn(w1a.x, xa.x, g1);
      g1 = __fmaf_rn(w1a.y, xa.y, g1);
      g1 = __fmaf_rn(w1b.x, xb.x, g1);
      g1 = __fmaf_rn(w1b.y, xb.y, g1);
    }
  }

  // Phase B: Poll peer lowrank into sLR_peer
  if (tid < 16) {
    const uint4* lr_slot = local_lr_u4 + static_cast<size_t>(seq & 3U) * (32 * 16);
    uint4 pv;
    while (true) {
      pv = hc_ld_volatile_u4(lr_slot + tid);
      if (!hc_has_pos_zero_u4(pv)) break;
    }
    *reinterpret_cast<uint4*>(&sLR_peer[tid * 8]) = pv;
  }
  __syncthreads();

  {
    uint32_t a[4][4];
    decode_fp16_fragments_4(p_next, base_x4, escapes, a);
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int c0 = sub * 64 + atom * 16 + 2 * t;
      const float2 xa = __half22float2(*reinterpret_cast<const __half2*>(&sLR_peer[c0]));
      const float2 xb = __half22float2(*reinterpret_cast<const __half2*>(&sLR_peer[c0 + 8]));
      const float2 w0a = half2_to_float2(a[atom][0]);
      const float2 w1a = half2_to_float2(a[atom][1]);
      const float2 w0b = half2_to_float2(a[atom][2]);
      const float2 w1b = half2_to_float2(a[atom][3]);
      g0 = __fmaf_rn(w0a.x, xa.x, g0);
      g0 = __fmaf_rn(w0a.y, xa.y, g0);
      g0 = __fmaf_rn(w0b.x, xb.x, g0);
      g0 = __fmaf_rn(w0b.y, xb.y, g0);
      g1 = __fmaf_rn(w1a.x, xa.x, g1);
      g1 = __fmaf_rn(w1a.y, xa.y, g1);
      g1 = __fmaf_rn(w1b.x, xb.x, g1);
      g1 = __fmaf_rn(w1b.y, xb.y, g1);
    }
  }

  g0 += __shfl_xor_sync(0xffffffffu, g0, 1);
  g0 += __shfl_xor_sync(0xffffffffu, g0, 2);
  g1 += __shfl_xor_sync(0xffffffffu, g1, 1);
  g1 += __shfl_xor_sync(0xffffffffu, g1, 2);

  __shared__ float sMix[4][16];
  if (sub == 1 && t == 0) {
    sMix[s][g] = g0;
    sMix[s][g + 8] = g1;
  }
  __syncthreads();
  if (sub == 0 && t == 0) {
    const int x_base = s * H + (h_tile_off + bx) * 16;
    const float gf0 = __half2float(__float2half_rn(g0 + sMix[s][g]));
    const float gf1 = __half2float(__float2half_rn(g1 + sMix[s][g + 8]));
    sMix[s][g] = (1.0f / (1.0f + expf(-gf0))) * __half2float(xn[x_base + g]);
    sMix[s][g + 8] = (1.0f / (1.0f + expf(-gf1))) * __half2float(xn[x_base + g + 8]);
  }
  __syncthreads();

  __shared__ __half sOut[16];
  if (tid < 32) {
    if (tid < 16) {
      const float sum = sMix[0][tid] + sMix[1][tid] + sMix[2][tid] + sMix[3][tid];
      sOut[tid] = __float2half_rn(sum * 0.25f);
    }
    __syncwarp();
    if (tid < 2) {
      const uint32_t epoch = seq & 1U;
      const int half_u4 = H >> 4;  // 128
      const size_t ipc_idx = static_cast<size_t>(epoch) * (32 * half_u4) +
                             static_cast<size_t>(bx) * 2 + tid;
      const uint4 my_v = reinterpret_cast<const uint4*>(sOut)[tid];
      uint4* out_u4 = reinterpret_cast<uint4*>(out);
      out_u4[static_cast<size_t>(tp_rank) * half_u4 + bx * 2 + tid] = my_v;
      hc_st_volatile_u4(peer_out_u4 + ipc_idx, hc_clear_pos_zero_u4(my_v));
      uint4 peer_v;
      while (true) {
        peer_v = hc_ld_volatile_u4(local_out_u4 + ipc_idx);
        if (!hc_has_pos_zero_u4(peer_v)) break;
      }
      const uint4 zero_u4 = {0U, 0U, 0U, 0U};
      hc_st_volatile_u4(local_out_u4 + ipc_idx, zero_u4);
      out_u4[static_cast<size_t>(1 - tp_rank) * half_u4 + bx * 2 + tid] = peer_v;
      if (tid == 0) {
        d_hc_up_seq[bx] = seq + 1U;
        if (bx == 0) d_hc_down_seq[0] = seq + 1U;
      }
    }
  }
}

template <int MGroups>
__global__ void __launch_bounds__(256) nf12_hc_up_gate_mix_tp2_mma_k256_w8(
    const __half* __restrict__ lowrank_local,
    const __half* __restrict__ xn,
    const uint8_t* __restrict__ w_up_packed,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    __half* __restrict__ out,
    int M,
    int H,
    int tp_rank,
    const uint4* __restrict__ local_lr_u4,
    uint4* __restrict__ peer_out_u4,
    uint4* __restrict__ local_out_u4,
    uint32_t* __restrict__ d_hc_down_seq,
    uint32_t* __restrict__ d_hc_up_seq) {
  const int bx = blockIdx.x;  // 0..63
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int s = warp >> 1;    // 0..3
  const int sub = warp & 1;   // 0..1
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint32_t seq = d_hc_up_seq[bx];

  __shared__ __half sLR_local[MGroups * 8][128];
  __shared__ __half sLR_peer[MGroups * 8][128];
  const float4* lr_src = reinterpret_cast<const float4*>(lowrank_local);
  const int total_vec = M * 16;
  for (int idx = tid; idx < total_vec; idx += 256) {
    const int lm = idx >> 4;
    const int lv = idx & 15;
    *reinterpret_cast<float4*>(&sLR_local[lm][lv * 8]) = __ldg(lr_src + idx);
  }
  __syncthreads();

  const int tiles_per_stream = H >> 4;
  const int half_tiles = tiles_per_stream >> 1;
  const int h_tile_off = tp_rank * half_tiles;
  const int tile = s * tiles_per_stream + h_tile_off + bx;
  const uint8_t* tile_base =
      w_up_packed + static_cast<size_t>(tile) * 4 * kSuperAtomBytes + lane * 16;

  const int kb_local = tp_rank * 2 + sub;
  const int kb_peer = (1 - tp_rank) * 2 + sub;
  float acc[MGroups][4]{};

  uint4 p[3];
  {
    const uint8_t* ptr0 = tile_base + static_cast<size_t>(kb_local) * kSuperAtomBytes;
    p[0] = __ldg(reinterpret_cast<const uint4*>(ptr0));
    p[1] = __ldg(reinterpret_cast<const uint4*>(ptr0 + kPlaneBytes));
    p[2] = __ldg(reinterpret_cast<const uint4*>(ptr0 + 2 * kPlaneBytes));
  }
  uint4 p_next[3];
  {
    const uint8_t* ptr1 = tile_base + static_cast<size_t>(kb_peer) * kSuperAtomBytes;
    p_next[0] = __ldg(reinterpret_cast<const uint4*>(ptr1));
    p_next[1] = __ldg(reinterpret_cast<const uint4*>(ptr1 + kPlaneBytes));
    p_next[2] = __ldg(reinterpret_cast<const uint4*>(ptr1 + 2 * kPlaneBytes));
  }
  {
    uint32_t a[4][4];
    decode_fp16_fragments_4(p, base_x4, escapes, a);
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int k_off = sub * 64 + atom * 16;
#pragma unroll
      for (int mg = 0; mg < MGroups; ++mg) {
        const int tok = min(mg * 8 + g, M - 1);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sLR_local[tok][k_off + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sLR_local[tok][k_off + 8 + 2 * t]);
        mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], b0);
        mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], b1);
      }
    }
  }

  {
    const uint4* lr_slot = local_lr_u4 + static_cast<size_t>(seq & 3U) * (32 * 16);
    for (int idx = tid; idx < total_vec; idx += 256) {
      const int lm = idx >> 4;
      const int lv = idx & 15;
      uint4 pv;
      while (true) {
        pv = hc_ld_volatile_u4(lr_slot + idx);
        if (!hc_has_pos_zero_u4(pv)) break;
      }
      *reinterpret_cast<uint4*>(&sLR_peer[lm][lv * 8]) = pv;
    }
  }
  __syncthreads();

  {
    uint32_t a[4][4];
    decode_fp16_fragments_4(p_next, base_x4, escapes, a);
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int k_off = sub * 64 + atom * 16;
#pragma unroll
      for (int mg = 0; mg < MGroups; ++mg) {
        const int tok = min(mg * 8 + g, M - 1);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sLR_peer[tok][k_off + 2 * t]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sLR_peer[tok][k_off + 8 + 2 * t]);
        mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], b0);
        mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], b1);
      }
    }
  }

  __shared__ float sMix[4][MGroups * 8][16];
  const int tok_lo = 2 * t;
  if (sub == 1) {
#pragma unroll
    for (int mg = 0; mg < MGroups; ++mg) {
      const int t0 = mg * 8 + tok_lo;
      const int t1 = t0 + 1;
      if (t0 < M) {
        sMix[s][t0][g] = acc[mg][0];
        sMix[s][t0][g + 8] = acc[mg][2];
      }
      if (t1 < M) {
        sMix[s][t1][g] = acc[mg][1];
        sMix[s][t1][g + 8] = acc[mg][3];
      }
    }
  }
  __syncthreads();

  const int stride_x = 4 * H;
  const int x_col0 = s * H + (h_tile_off + bx) * 16 + g;
  const int x_col1 = x_col0 + 8;
  if (sub == 0) {
#pragma unroll
    for (int mg = 0; mg < MGroups; ++mg) {
      const int t0 = mg * 8 + tok_lo;
      const int t1 = t0 + 1;
      if (t0 < M) {
        const float g0 = __half2float(__float2half_rn(acc[mg][0] + sMix[s][t0][g]));
        const float g2 = __half2float(__float2half_rn(acc[mg][2] + sMix[s][t0][g + 8]));
        sMix[s][t0][g] = (1.0f / (1.0f + expf(-g0))) * __half2float(xn[static_cast<size_t>(t0) * stride_x + x_col0]);
        sMix[s][t0][g + 8] = (1.0f / (1.0f + expf(-g2))) * __half2float(xn[static_cast<size_t>(t0) * stride_x + x_col1]);
      }
      if (t1 < M) {
        const float g1 = __half2float(__float2half_rn(acc[mg][1] + sMix[s][t1][g]));
        const float g3 = __half2float(__float2half_rn(acc[mg][3] + sMix[s][t1][g + 8]));
        sMix[s][t1][g] = (1.0f / (1.0f + expf(-g1))) * __half2float(xn[static_cast<size_t>(t1) * stride_x + x_col0]);
        sMix[s][t1][g + 8] = (1.0f / (1.0f + expf(-g3))) * __half2float(xn[static_cast<size_t>(t1) * stride_x + x_col1]);
      }
    }
  }
  __syncthreads();

  __shared__ __half sOut[MGroups * 8][16];
  for (int i = tid; i < M * 16; i += 256) {
    const int tok = i >> 4;
    const int col = i & 15;
    const float sum = sMix[0][tok][col] + sMix[1][tok][col] + sMix[2][tok][col] + sMix[3][tok][col];
    sOut[tok][col] = __float2half_rn(sum * 0.25f);
  }
  __syncthreads();

  const uint32_t epoch = seq & 1U;
  const int half_u4 = H >> 4;  // 128
  const int full_u4 = H >> 3;  // 256
  const size_t epoch_off = static_cast<size_t>(epoch) * (32 * half_u4);
  uint4* out_u4 = reinterpret_cast<uint4*>(out);
  const uint4 zero_u4 = {0U, 0U, 0U, 0U};

  for (int idx = tid; idx < M * 2; idx += 256) {
    const int tok = idx >> 1;
    const int u = idx & 1;
    const uint4 my_v = reinterpret_cast<const uint4*>(&sOut[tok][0])[u];
    const size_t ipc_idx = epoch_off + static_cast<size_t>(tok) * half_u4 + bx * 2 + u;
    out_u4[static_cast<size_t>(tok) * full_u4 + static_cast<size_t>(tp_rank) * half_u4 + bx * 2 + u] = my_v;
    hc_st_volatile_u4(peer_out_u4 + ipc_idx, hc_clear_pos_zero_u4(my_v));
    uint4 peer_v;
    while (true) {
      peer_v = hc_ld_volatile_u4(local_out_u4 + ipc_idx);
      if (!hc_has_pos_zero_u4(peer_v)) break;
    }
    hc_st_volatile_u4(local_out_u4 + ipc_idx, zero_u4);
    out_u4[static_cast<size_t>(tok) * full_u4 + static_cast<size_t>(1 - tp_rank) * half_u4 + bx * 2 + u] = peer_v;
  }
  if (tid == 0) {
    d_hc_up_seq[bx] = seq + 1U;
    if (bx == 0) d_hc_down_seq[0] = seq + 1U;
  }
}

torch::Tensor nf12_hc_up_gate_mix_tp2_launch(
    torch::Tensor lowrank_local, torch::Tensor xn, torch::Tensor packed, torch::Tensor escapes,
    int64_t exp_base, int64_t hc_count,
    int64_t tp_rank, uint64_t local_lr_ptr, uint64_t peer_out_ptr, uint64_t local_out_ptr,
    uint64_t d_hc_down_seq_ptr, uint64_t d_hc_up_seq_ptr, int64_t up_warps = 8) {
  const c10::cuda::CUDAGuard device_guard(xn.device());
  const int M = static_cast<int>(xn.size(0));
  const int H = static_cast<int>(xn.size(1) / 4);
  TORCH_CHECK(M >= 1 && M <= 32 && lowrank_local.size(1) == 128 && hc_count == 4 && H == 2048);
  TORCH_CHECK(tp_rank == 0 || tp_rank == 1);
  auto out = torch::empty({M, H}, xn.options());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const __half* lp = reinterpret_cast<const __half*>(lowrank_local.data_ptr<at::Half>());
  const __half* xp = reinterpret_cast<const __half*>(xn.data_ptr<at::Half>());
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const uint4* ep = reinterpret_cast<const uint4*>(escapes.data_ptr<int16_t>());
  const uint32_t bx4 = exp_base_x4(static_cast<uint32_t>(exp_base));
  __half* op = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  const auto* local_lr = reinterpret_cast<const uint4*>(local_lr_ptr);
  auto* peer_out = reinterpret_cast<uint4*>(peer_out_ptr);
  auto* local_out = reinterpret_cast<uint4*>(local_out_ptr);
  auto* d_down_seq = reinterpret_cast<uint32_t*>(d_hc_down_seq_ptr);
  auto* d_up_seq = reinterpret_cast<uint32_t*>(d_hc_up_seq_ptr);

  const int grid = (H / 2) / 16;  // 64
  if (up_warps == 8) {
    if (M == 1) {
      nf12_hc_up_gate_mix_tp2_m1_k256_w8<<<grid, 256, 0, stream>>>(
          lp, xp, wp, ep, bx4, op, H, static_cast<int>(tp_rank),
          local_lr, peer_out, local_out, d_down_seq, d_up_seq);
    } else if (M <= 8) {
      nf12_hc_up_gate_mix_tp2_mma_k256_w8<1><<<grid, 256, 0, stream>>>(
          lp, xp, wp, ep, bx4, op, M, H, static_cast<int>(tp_rank),
          local_lr, peer_out, local_out, d_down_seq, d_up_seq);
    } else if (M <= 16) {
      nf12_hc_up_gate_mix_tp2_mma_k256_w8<2><<<grid, 256, 0, stream>>>(
          lp, xp, wp, ep, bx4, op, M, H, static_cast<int>(tp_rank),
          local_lr, peer_out, local_out, d_down_seq, d_up_seq);
    } else {
      nf12_hc_up_gate_mix_tp2_mma_k256_w8<4><<<grid, 256, 0, stream>>>(
          lp, xp, wp, ep, bx4, op, M, H, static_cast<int>(tp_rank),
          local_lr, peer_out, local_out, d_down_seq, d_up_seq);
    }
  } else {
    if (M == 1) {
      nf12_hc_up_gate_mix_tp2_m1_k256<<<grid, 128, 0, stream>>>(
          lp, xp, wp, ep, bx4, op, H, static_cast<int>(tp_rank),
          local_lr, peer_out, local_out, d_down_seq, d_up_seq);
    } else if (M <= 8) {
      nf12_hc_up_gate_mix_tp2_mma_k256<1><<<grid, 128, 0, stream>>>(
          lp, xp, wp, ep, bx4, op, M, H, static_cast<int>(tp_rank),
          local_lr, peer_out, local_out, d_down_seq, d_up_seq);
    } else if (M <= 16) {
      nf12_hc_up_gate_mix_tp2_mma_k256<2><<<grid, 128, 0, stream>>>(
          lp, xp, wp, ep, bx4, op, M, H, static_cast<int>(tp_rank),
          local_lr, peer_out, local_out, d_down_seq, d_up_seq);
    } else {
      nf12_hc_up_gate_mix_tp2_mma_k256<4><<<grid, 128, 0, stream>>>(
          lp, xp, wp, ep, bx4, op, M, H, static_cast<int>(tp_rank),
          local_lr, peer_out, local_out, d_down_seq, d_up_seq);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// ===========================================================================
// 5. P2-3C: Bit-Exact Fused NF12 Router+TopK(256,k=8) & Shared Expert (5->2)
// ===========================================================================

__device__ __forceinline__ void st_global_cg_u16(uint16_t* ptr, uint16_t val) {
  asm volatile("st.global.cg.u16 [%0], %1;\n" :: "l"(ptr), "h"(val) : "memory");
}

__device__ __forceinline__ uint4 ld_global_cg_u128(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ void warp_argmax_p2(float& val, int& idx) {
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, val, offset);
    int oi = __shfl_xor_sync(0xffffffffu, idx, offset);
    if (ov > val || (ov == val && oi < idx)) {
      val = ov;
      idx = oi;
    }
  }
}

// Exact bit-for-bit match to sm75_moe::topk_softmax_256_k8_kernel reading L2-coherent or SMEM logits.
template <bool FROM_SMEM = false>
__device__ __forceinline__ void warp_topk_softmax_256_k8_cg(
    const __half* __restrict__ logits,
    const bool* __restrict__ is_padding,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int tok,
    int lane,
    bool renormalize) {
  if (is_padding != nullptr && is_padding[tok]) {
    if (lane < 8) {
      topk_weights[tok * 8 + lane] = 0.0f;
      topk_ids[tok * 8 + lane] = -1;
    }
    return;
  }
  const uint4 raw = FROM_SMEM
      ? reinterpret_cast<const uint4*>(logits + static_cast<size_t>(tok) * 256)[lane]
      : ld_global_cg_u128(reinterpret_cast<const uint4*>(logits + static_cast<size_t>(tok) * 256) + lane);
  const __half2* h2 = reinterpret_cast<const __half2*>(&raw);

  float v[8];
  float local_max = -1e38f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __half22float2(h2[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
    local_max = fmaxf(local_max, fmaxf(f.x, f.y));
  }
  float row_max = local_max;
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1) row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, s));

  float local_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = expf(v[i] - row_max);
    local_sum += v[i];
  }
  float row_sum = local_sum;
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1) row_sum += __shfl_xor_sync(0xffffffffu, row_sum, s);
  const float inv_sum = 1.0f / row_sum;
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] *= inv_sum;

  float my_w = 0.0f;
  int my_id = 0;
  const int base_idx = lane * 8;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float best_v = v[0];
    int best_i = base_idx;
#pragma unroll
    for (int i = 1; i < 8; ++i) {
      if (v[i] > best_v) {
        best_v = v[i];
        best_i = base_idx + i;
      }
    }
    warp_argmax_p2(best_v, best_i);
    if (lane == k) {
      my_w = best_v;
      my_id = best_i;
    }
    if ((best_i >> 3) == lane) {
      v[best_i & 7] = -1.0f;
    }
  }

  if (renormalize) {
    float w_sum = (lane < 8) ? my_w : 0.0f;
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 1);
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 2);
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 4);
    my_w /= w_sum;
  }
  if (lane < 8) {
    topk_weights[tok * 8 + lane] = my_w;
    topk_ids[tok * 8 + lane] = my_id;
  }
}

// Fused NF12 Router GEMV + TopK(256, k=8) for M == 1 (64 CTAs = 256/4, Warps=8 -> 0-loop at K=2048!)
template <int Warps>
__global__ void __launch_bounds__(Warps * 32) nf12_router_topk_m1_256_k8_kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    int kb,
    const bool* __restrict__ is_padding,
    bool renormalize,
    __half* __restrict__ logits_buf,     // [1, 256] L2-cached scratch
    int32_t* __restrict__ layer_done,    // [1] initialized 0, auto-reset 0
    float* __restrict__ topk_weights,    // [1, 8]
    int32_t* __restrict__ topk_ids) {    // [1, 8]
  constexpr int Parts = Warps * 4;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int part = tid >> 3;
  const int packed_lane = (blockIdx.x & 3) * 8 + (lane & 7);
  const uint8_t* first =
      weights + static_cast<size_t>(blockIdx.x >> 2) * kb * kSuperAtomBytes + packed_lane * 16;

  float sums[2][2]{};
  uint4 loaded[3];
  if (part < kb) {
    const uint8_t* ptr = first + static_cast<size_t>(part) * kSuperAtomBytes;
    loaded[0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
    loaded[1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
    loaded[2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
  }

  for (int p = part; p < kb; p += Parts) {
    uint32_t values[4][4];
    decode_fp16_fragments_4(loaded, base_x4, escapes, values);
    if (p + Parts < kb) {
      const uint8_t* ptr = first + static_cast<size_t>(p + Parts) * kSuperAtomBytes;
      loaded[0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
      loaded[1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      loaded[2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = p * 64 + j * 16 + 2 * (lane & 3);
      const float2 xa = __half22float2(__ldg(reinterpret_cast<const __half2*>(x + col)));
      const float2 xb = __half22float2(__ldg(reinterpret_cast<const __half2*>(x + col + 8)));
#pragma unroll
      for (int row = 0; row < 2; ++row) {
        const float2 wa = half2_to_float2(values[j][row]);
        const float2 wb = half2_to_float2(values[j][row + 2]);
        sums[row][0] = __fmaf_rn(wa.x, xa.x, sums[row][0]);
        sums[row][1] = __fmaf_rn(wa.y, xa.y, sums[row][1]);
        sums[row][0] = __fmaf_rn(wb.x, xb.x, sums[row][0]);
        sums[row][1] = __fmaf_rn(wb.y, xb.y, sums[row][1]);
      }
    }
  }

  __shared__ float partial[Warps][4];
#pragma unroll
  for (int row = 0; row < 2; ++row) {
    float sum = sums[row][0] + sums[row][1];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 8);
    sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    if (lane < 8 && (lane & 3) == 0) partial[warp][(lane >> 2) + row * 2] = sum;
  }
  __syncthreads();

  if (tid < 4) {
    float sum = partial[0][tid];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sum += partial[w][tid];
    const int n = (blockIdx.x >> 2) * 16 + (blockIdx.x & 3) * 2 + (tid & 1) + (tid >> 1) * 8;
    const __half h = __float2half_rn(sum);
    st_global_cg_u16(reinterpret_cast<uint16_t*>(logits_buf + n), *reinterpret_cast<const uint16_t*>(&h));
  }
  __threadfence();
  __syncthreads();

  __shared__ int s_last;
  if (tid == 0) {
    const int prev = atomicAdd(layer_done, 1);
    s_last = (prev == 63) ? 1 : 0;
  }
  __syncthreads();
  if (s_last) {
    if (warp == 0) {
      warp_topk_softmax_256_k8_cg(logits_buf, is_padding, topk_weights, topk_ids, 0, lane, renormalize);
    }
    __syncthreads();
    if (tid == 0) atomicExch(layer_done, 0);
  }
}

// Inline 64-thread parallel expert grouping inside router's s_layer_last CTA (reuses partial SMEM!)
// Layout in meta[260]: unique[0..63], group_start[64..127], group_len[128..191], packed_pairs[192..255], num_unique[256]
__device__ __forceinline__ void group_experts_smallm_inline(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ meta,
    int total_pairs,
    int32_t* s_buf) {
  int32_t* s_exps = s_buf;            // [64]
  int32_t* s_exp_start = s_buf + 64;  // [256]
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  int e = -1;
  if (tid < 64) {
    if (tid < total_pairs) {
      const int raw = topk_ids[tid];
      if (raw >= 0 && raw < 256) e = raw;
    }
    s_exps[tid] = e;
  }
  __syncthreads();

  int is_first = 0;
  int rank_in_grp = 0;
  int grp_cnt = 0;
  int u_inc = 0;
  int o_inc = 0;
  if (tid < 64) {
    if (e >= 0) {
      is_first = 1;
      for (int j = 0; j < total_pairs; ++j) {
        if (s_exps[j] == e) {
          if (j < tid) {
            is_first = 0;
            ++rank_in_grp;
          }
          ++grp_cnt;
        }
      }
    }
    u_inc = is_first;
    o_inc = is_first ? grp_cnt : 0;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int u_up = __shfl_up_sync(0xFFFFFFFFu, u_inc, offset);
      const int o_up = __shfl_up_sync(0xFFFFFFFFu, o_inc, offset);
      if (lane >= offset) {
        u_inc += u_up;
        o_inc += o_up;
      }
    }
    if (warp_id == 0 && lane == 31) {
      s_buf[320] = u_inc;
      s_buf[321] = o_inc;
    }
  }
  __syncthreads();

  if (tid < 64) {
    const int u_tot_inc = u_inc + (warp_id ? s_buf[320] : 0);
    const int o_tot_inc = o_inc + (warp_id ? s_buf[321] : 0);
    const int u_idx = u_tot_inc - is_first;
    const int g_start = o_tot_inc - (is_first ? grp_cnt : 0);
    if (is_first) {
      meta[u_idx] = e;
      meta[64 + u_idx] = g_start;
      meta[128 + u_idx] = grp_cnt;
      s_exp_start[e] = g_start;
    }
    if (tid == 63) {
      meta[256] = u_tot_inc;
    }
  }
  __syncthreads();

  if (tid < 64 && e >= 0) {
    meta[192 + s_exp_start[e] + rank_in_grp] = tid;
  }
}

// Fused NF12 Router Tensor-Core MMA + TopK(256, k=8) (+ optional inline expert grouping) for 2 <= M <= 8
template <int Warps, int SplitK>
__global__ void __launch_bounds__(Warps * 32) nf12_router_topk_mma_256_k8_kernel(
    const __half* __restrict__ x,
    int m,
    const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    int kb,
    const bool* __restrict__ is_padding,
    bool renormalize,
    float* __restrict__ workspace,
    int32_t* __restrict__ tile_done,
    __half* __restrict__ logits_buf,     // [M, 256] L2-cached scratch
    int32_t* __restrict__ layer_done,    // [1] initialized 0, auto-reset 0
    float* __restrict__ topk_weights,    // [M, 8]
    int32_t* __restrict__ topk_ids,      // [M, 8]
    int32_t* __restrict__ meta_i32,      // optional [260] grouped expert metadata
    const int32_t* __restrict__ active_m_ptr = nullptr) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = blockIdx.x;  // 0..15
  const int sk = blockIdx.y;    // 0..SplitK-1
  const int chunk = (kb + SplitK - 1) / SplitK;
  const int k_begin = sk * chunk;
  const int k_end = min(kb, k_begin + chunk);
  const int count = max(0, k_end - k_begin);
  const int64_t ldx = static_cast<int64_t>(kb) * 64;

  const uint8_t* first =
      weights + (static_cast<size_t>(tile) * kb + k_begin + warp) * kSuperAtomBytes + lane * 16;

  uint4 ring[2][3];
  float acc[4]{};
#pragma unroll
  for (int d = 0; d < 2; ++d) {
    if (warp + d * Warps < count) {
      const uint8_t* ptr = first + static_cast<size_t>(d * Warps) * kSuperAtomBytes;
      ring[d][0] = __ldg(reinterpret_cast<const uint4*>(ptr));
      ring[d][1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      ring[d][2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
  }

  const int g = lane >> 2;
  const int t = lane & 3;
  const int tok_x = min(g, m - 1);
  const __half* x_ptr = x + static_cast<size_t>(tok_x) * ldx + k_begin * 64 + 2 * t;

  for (int step = 0; warp + step * Warps < count; step += 2) {
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      const int p = warp + (step + d) * Warps;
      if (p < count) {
        uint32_t a[4][4];
        decode_fp16_fragments_4(ring[d], base_x4, escapes, a);
        if (p + 2 * Warps < count) {
          const uint8_t* ptr = first + static_cast<size_t>((step + d + 2) * Warps) * kSuperAtomBytes;
          ring[d][0] = __ldg(reinterpret_cast<const uint4*>(ptr));
          ring[d][1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
          ring[d][2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
        }
#pragma unroll
        for (int atom = 0; atom < 4; ++atom) {
          const int k_off = p * 64 + atom * 16;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_ptr + k_off);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_ptr + k_off + 8);
          mma_fp16_1688(acc, a[atom][0], a[atom][1], b0);
          mma_fp16_1688(acc, a[atom][2], a[atom][3], b1);
        }
      }
    }
  }

  __shared__ float partial[Warps][8][20];
  partial[warp][2 * t][g] = acc[0];
  partial[warp][2 * t + 1][g] = acc[1];
  partial[warp][2 * t][g + 8] = acc[2];
  partial[warp][2 * t + 1][g + 8] = acc[3];
  __syncthreads();

  const int tile_stride = m * 16;
  if constexpr (SplitK == 1) {
    for (int i = tid; i < tile_stride; i += Warps * 32) {
      const int lt = i >> 4;
      const int col = i & 15;
      float sum = partial[0][lt][col];
#pragma unroll
      for (int w = 1; w < Warps; ++w) sum += partial[w][lt][col];
      const __half h = __float2half_rn(sum);
      st_global_cg_u16(
          reinterpret_cast<uint16_t*>(logits_buf + static_cast<size_t>(lt) * 256 + tile * 16 + col),
          *reinterpret_cast<const uint16_t*>(&h));
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_layer_last;
    if (tid == 0) {
      const int prev_l = atomicAdd(layer_done, 1);
      s_layer_last = (prev_l == 15) ? 1 : 0;
    }
    __syncthreads();
    if (s_layer_last) {
      const int m_eff = (active_m_ptr != nullptr) ? max(1, min(m, *active_m_ptr)) : m;
      if (warp < m_eff) {
        warp_topk_softmax_256_k8_cg(logits_buf, is_padding, topk_weights, topk_ids, warp, lane, renormalize);
      }
      __syncthreads();
      if (meta_i32 != nullptr) {
        group_experts_smallm_inline(topk_ids, meta_i32, m_eff * 8, reinterpret_cast<int32_t*>(partial));
        __syncthreads();
      }
      if (tid == 0) atomicExch(layer_done, 0);
    }
    return;
  }

  float* tile_ws = workspace + static_cast<size_t>(tile) * SplitK * tile_stride;
  for (int i = tid; i < tile_stride; i += Warps * 32) {
    const int lt = i >> 4;
    const int col = i & 15;
    float sum = partial[0][lt][col];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sum += partial[w][lt][col];
    st_global_cg(&tile_ws[sk * tile_stride + i], sum);
  }
  __threadfence();
  __syncthreads();

  __shared__ int s_tile_last;
  if (tid == 0) {
    const int prev = atomicAdd(&tile_done[tile], 1);
    s_tile_last = (prev == SplitK - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!s_tile_last) return;

  for (int i = tid; i < tile_stride; i += Warps * 32) {
    const int lt = i >> 4;
    const int col = i & 15;
    float sum = ld_global_cg(&tile_ws[i]);
#pragma unroll
    for (int s_i = 1; s_i < SplitK; ++s_i) {
      sum += ld_global_cg(&tile_ws[s_i * tile_stride + i]);
    }
    const __half h = __float2half_rn(sum);
    st_global_cg_u16(
        reinterpret_cast<uint16_t*>(logits_buf + static_cast<size_t>(lt) * 256 + tile * 16 + col),
        *reinterpret_cast<const uint16_t*>(&h));
  }
  __threadfence();
  __syncthreads();

  __shared__ int s_layer_last;
  if (tid == 0) {
    atomicExch(&tile_done[tile], 0);
    const int prev_l = atomicAdd(layer_done, 1);
    s_layer_last = (prev_l == 15) ? 1 : 0;
  }
  __syncthreads();
  if (s_layer_last) {
    const int m_eff = (active_m_ptr != nullptr) ? max(1, min(m, *active_m_ptr)) : m;
    if (warp < m_eff) {
      warp_topk_softmax_256_k8_cg(logits_buf, is_padding, topk_weights, topk_ids, warp, lane, renormalize);
    }
    __syncthreads();
    if (meta_i32 != nullptr) {
      group_experts_smallm_inline(topk_ids, meta_i32, m_eff * 8, reinterpret_cast<int32_t*>(partial));
      __syncthreads();
    }
    if (tid == 0) atomicExch(layer_done, 0);
  }
}

// Helper: 1 extra CTA inside nf12_gate_up_silu computing sigmoid(x @ gate_w.T) for ALL m=0..M-1!
template <int Warps>
__device__ __forceinline__ void run_shared_gate_cta(
    const __half* __restrict__ x,
    const __half* __restrict__ gate_w,
    float* __restrict__ gate_scale_out,
    int M,
    int K) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  __shared__ float s_w[Warps];
  for (int m = 0; m < M; ++m) {
    const __half* xm = x + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (int col = tid * 8; col < K; col += Warps * 32 * 8) {
      const float4 vx = __ldg(reinterpret_cast<const float4*>(xm + col));
      const float4 vw = __ldg(reinterpret_cast<const float4*>(gate_w + col));
      const __half2* hx = reinterpret_cast<const __half2*>(&vx);
      const __half2* hw = reinterpret_cast<const __half2*>(&vw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 fx = __half22float2(hx[i]);
        const float2 fw = __half22float2(hw[i]);
        acc = __fmaf_rn(fx.x, fw.x, acc);
        acc = __fmaf_rn(fx.y, fw.y, acc);
      }
    }
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, s);
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) {
      float tot = s_w[0];
#pragma unroll
      for (int w = 1; w < Warps; ++w) tot += s_w[w];
      const float gv = __half2float(__float2half_rn(tot));
      gate_scale_out[m] = 1.0f / (1.0f + expf(-gv));
    }
    if (m + 1 < M) __syncthreads();
  }
}

// Fused NF12 Gate+Up+SiLU_and_Mul (+ optional parallel shared_expert_gate CTA) for M == 1!
// Warp-specialized: warps 0..HalfWarps-1 -> gate, warps HalfWarps..2*HalfWarps-1 -> up.
template <int HalfWarps>
__global__ void __launch_bounds__(HalfWarps * 64) nf12_gate_up_silu_m1_4row(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    int kb,
    int n_half,
    const __half* __restrict__ gate_w,
    float* __restrict__ gate_scale_out,
    __half* __restrict__ out) {
  constexpr int Warps = HalfWarps * 2;
  constexpr int Parts = HalfWarps * 4;
  const int grid_n = n_half >> 2;
  if (blockIdx.x == grid_n) {
    if (gate_w != nullptr) run_shared_gate_cta<Warps>(x, gate_w, gate_scale_out, 1, kb * 64);
    return;
  }

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int is_up = (warp >= HalfWarps) ? 1 : 0;
  const int sub_warp = warp - is_up * HalfWarps;
  const int part = (sub_warp << 2) + (lane >> 3);
  const int packed_lane = (blockIdx.x & 3) * 8 + (lane & 7);
  const int tile_half = n_half >> 4;
  const int sa_row_block = (blockIdx.x >> 2) + is_up * tile_half;
  const uint8_t* first =
      weights + static_cast<size_t>(sa_row_block) * kb * kSuperAtomBytes + packed_lane * 16;

  float sums[2][2]{};
  uint4 loaded[3];
  if (part < kb) {
    const uint8_t* ptr = first + static_cast<size_t>(part) * kSuperAtomBytes;
    loaded[0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
    loaded[1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
    loaded[2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
  }

  for (int p = part; p < kb; p += Parts) {
    uint32_t values[4][4];
    decode_fp16_fragments_4(loaded, base_x4, escapes, values);
    if (p + Parts < kb) {
      const uint8_t* ptr = first + static_cast<size_t>(p + Parts) * kSuperAtomBytes;
      loaded[0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
      loaded[1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      loaded[2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = p * 64 + j * 16 + 2 * (lane & 3);
      const float2 xa = __half22float2(__ldg(reinterpret_cast<const __half2*>(x + col)));
      const float2 xb = __half22float2(__ldg(reinterpret_cast<const __half2*>(x + col + 8)));
#pragma unroll
      for (int row = 0; row < 2; ++row) {
        const float2 wa = half2_to_float2(values[j][row]);
        const float2 wb = half2_to_float2(values[j][row + 2]);
        sums[row][0] = __fmaf_rn(wa.x, xa.x, sums[row][0]);
        sums[row][1] = __fmaf_rn(wa.y, xa.y, sums[row][1]);
        sums[row][0] = __fmaf_rn(wb.x, xb.x, sums[row][0]);
        sums[row][1] = __fmaf_rn(wb.y, xb.y, sums[row][1]);
      }
    }
  }

  __shared__ float partial[2][HalfWarps][4];
#pragma unroll
  for (int row = 0; row < 2; ++row) {
    float sum = sums[row][0] + sums[row][1];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 8);
    sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    if (lane < 8 && (lane & 3) == 0) partial[is_up][sub_warp][(lane >> 2) + row * 2] = sum;
  }
  __syncthreads();

  if (tid < 4) {
    float g_sum = partial[0][0][tid];
    float u_sum = partial[1][0][tid];
#pragma unroll
    for (int w = 1; w < HalfWarps; ++w) {
      g_sum += partial[0][w][tid];
      u_sum += partial[1][w][tid];
    }
    const int n = (blockIdx.x >> 2) * 16 + (blockIdx.x & 3) * 2 + (tid & 1) + (tid >> 1) * 8;
    const float gv = __half2float(__float2half_rn(g_sum));
    const float uv = __half2float(__float2half_rn(u_sum));
    out[n] = __float2half_rn((gv / (1.0f + expf(-gv))) * uv);
  }
}

// Fused NF12 Gate+Up+SiLU_and_Mul (+ optional parallel shared_expert_gate CTA) for 2 <= M <= 32!
template <int HalfWarps, int MGroups, int SplitK>
__global__ void __launch_bounds__(HalfWarps * 64) nf12_gate_up_silu_mma(
    const __half* __restrict__ x,
    int m,
    const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    int kb,
    int n_half,
    const __half* __restrict__ gate_w,
    float* __restrict__ gate_scale_out,
    __half* __restrict__ out,
    float* __restrict__ workspace,
    int32_t* __restrict__ tile_done) {
  constexpr int Warps = HalfWarps * 2;
  const int tile_half = n_half >> 4;
  const int tile = blockIdx.x;
  const int sk = blockIdx.y;
  if (tile == tile_half) {
    if (sk == 0 && gate_w != nullptr) {
      run_shared_gate_cta<Warps>(x, gate_w, gate_scale_out, m, kb * 64);
    }
    return;
  }

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int is_up = (warp >= HalfWarps) ? 1 : 0;
  const int sub_warp = warp - is_up * HalfWarps;

  const int chunk = (kb + SplitK - 1) / SplitK;
  const int k_begin = sk * chunk;
  const int k_end = min(kb, k_begin + chunk);
  const int count = max(0, k_end - k_begin);
  const int64_t ldx = static_cast<int64_t>(kb) * 64;

  const int my_tile = tile + is_up * tile_half;
  const uint8_t* first =
      weights + (static_cast<size_t>(my_tile) * kb + k_begin + sub_warp) * kSuperAtomBytes + lane * 16;

  uint4 ring[2][3];
  float acc[MGroups][4]{};
#pragma unroll
  for (int d = 0; d < 2; ++d) {
    if (sub_warp + d * HalfWarps < count) {
      const uint8_t* ptr = first + static_cast<size_t>(d * HalfWarps) * kSuperAtomBytes;
      ring[d][0] = __ldg(reinterpret_cast<const uint4*>(ptr));
      ring[d][1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      ring[d][2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
  }

  const __half* x_ptrs[MGroups];
  const int g = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int tok = min(mg * 8 + g, m - 1);
    x_ptrs[mg] = x + static_cast<size_t>(tok) * ldx + k_begin * 64 + 2 * t;
  }

  for (int step = 0; sub_warp + step * HalfWarps < count; step += 2) {
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      const int p = sub_warp + (step + d) * HalfWarps;
      if (p < count) {
        uint32_t a[4][4];
        decode_fp16_fragments_4(ring[d], base_x4, escapes, a);
        if (p + 2 * HalfWarps < count) {
          const uint8_t* ptr = first + static_cast<size_t>((step + d + 2) * HalfWarps) * kSuperAtomBytes;
          ring[d][0] = __ldg(reinterpret_cast<const uint4*>(ptr));
          ring[d][1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
          ring[d][2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
        }
#pragma unroll
        for (int atom = 0; atom < 4; ++atom) {
          const int k_off = p * 64 + atom * 16;
#pragma unroll
          for (int mg = 0; mg < MGroups; ++mg) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_ptrs[mg] + k_off);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_ptrs[mg] + k_off + 8);
            mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], b0);
            mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], b1);
          }
        }
      }
    }
  }

  __shared__ float partial[2][HalfWarps][8][20];
  const int tile_stride = m * 32;  // 16 gate + 16 up per token
  float* tile_ws = workspace + static_cast<size_t>(tile) * SplitK * tile_stride;
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    partial[is_up][sub_warp][2 * t][g] = acc[mg][0];
    partial[is_up][sub_warp][2 * t + 1][g] = acc[mg][1];
    partial[is_up][sub_warp][2 * t][g + 8] = acc[mg][2];
    partial[is_up][sub_warp][2 * t + 1][g + 8] = acc[mg][3];
    __syncthreads();
    const int m_rem = min(8, m - mg * 8);
    if (m_rem > 0) {
      if constexpr (SplitK == 1) {
        for (int i = tid; i < m_rem * 16; i += Warps * 32) {
          const int lt = i >> 4;
          const int col = i & 15;
          float g_sum = partial[0][0][lt][col];
          float u_sum = partial[1][0][lt][col];
#pragma unroll
          for (int w = 1; w < HalfWarps; ++w) {
            g_sum += partial[0][w][lt][col];
            u_sum += partial[1][w][lt][col];
          }
          const float gv = __half2float(__float2half_rn(g_sum));
          const float uv = __half2float(__float2half_rn(u_sum));
          out[static_cast<size_t>(mg * 8 + lt) * n_half + tile * 16 + col] =
              __float2half_rn((gv / (1.0f + expf(-gv))) * uv);
        }
      } else {
        for (int i = tid; i < m_rem * 32; i += Warps * 32) {
          const int lt = i >> 5;
          const int iu = (i >> 4) & 1;
          const int col = i & 15;
          float sum = partial[iu][0][lt][col];
#pragma unroll
          for (int w = 1; w < HalfWarps; ++w) sum += partial[iu][w][lt][col];
          const int tok = mg * 8 + lt;
          st_global_cg(&tile_ws[sk * tile_stride + tok * 32 + iu * 16 + col], sum);
        }
      }
    }
    if constexpr (MGroups > 1) __syncthreads();
  }

  if constexpr (SplitK > 1) {
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (tid == 0) {
      const int prev = atomicAdd(&tile_done[tile], 1);
      s_last = (prev == SplitK - 1) ? 1 : 0;
    }
    __syncthreads();
    if (s_last) {
      for (int i = tid; i < m * 16; i += Warps * 32) {
        const int tok = i >> 4;
        const int col = i & 15;
        float g_sum = ld_global_cg(&tile_ws[tok * 32 + col]);
        float u_sum = ld_global_cg(&tile_ws[tok * 32 + 16 + col]);
#pragma unroll
        for (int s_i = 1; s_i < SplitK; ++s_i) {
          g_sum += ld_global_cg(&tile_ws[s_i * tile_stride + tok * 32 + col]);
          u_sum += ld_global_cg(&tile_ws[s_i * tile_stride + tok * 32 + 16 + col]);
        }
        const float gv = __half2float(__float2half_rn(g_sum));
        const float uv = __half2float(__float2half_rn(u_sum));
        out[static_cast<size_t>(tok) * n_half + tile * 16 + col] =
            __float2half_rn((gv / (1.0f + expf(-gv))) * uv);
      }
      __syncthreads();
      if (tid == 0) atomicExch(&tile_done[tile], 0);
    }
  }
}

// Fused NF12 Down Proj * gate_scale[m] (+ optional in-place add to inout) for M == 1!
// When Warps==1 and kb==4 (Qwen4 shared expert K=256): ZERO smem, ZERO barriers, 512 CTAs!
template <int Warps>
__global__ void __launch_bounds__(Warps * 32) nf12_down_scaled_add_m1_4row(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    int kb,
    const float* __restrict__ gate_scale,
    bool accumulate,
    __half* __restrict__ inout) {
  constexpr int Parts = Warps * 4;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int part = tid >> 3;
  const int packed_lane = (blockIdx.x & 3) * 8 + (lane & 7);
  const uint8_t* first =
      weights + static_cast<size_t>(blockIdx.x >> 2) * kb * kSuperAtomBytes + packed_lane * 16;

  float sums[2][2]{};
  uint4 loaded[3];
  if (part < kb) {
    const uint8_t* ptr = first + static_cast<size_t>(part) * kSuperAtomBytes;
    loaded[0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
    loaded[1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
    loaded[2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
  }

  for (int p = part; p < kb; p += Parts) {
    uint32_t values[4][4];
    decode_fp16_fragments_4(loaded, base_x4, escapes, values);
    if (p + Parts < kb) {
      const uint8_t* ptr = first + static_cast<size_t>(p + Parts) * kSuperAtomBytes;
      loaded[0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
      loaded[1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      loaded[2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = p * 64 + j * 16 + 2 * (lane & 3);
      const float2 xa = __half22float2(__ldg(reinterpret_cast<const __half2*>(x + col)));
      const float2 xb = __half22float2(__ldg(reinterpret_cast<const __half2*>(x + col + 8)));
#pragma unroll
      for (int row = 0; row < 2; ++row) {
        const float2 wa = half2_to_float2(values[j][row]);
        const float2 wb = half2_to_float2(values[j][row + 2]);
        sums[row][0] = __fmaf_rn(wa.x, xa.x, sums[row][0]);
        sums[row][1] = __fmaf_rn(wa.y, xa.y, sums[row][1]);
        sums[row][0] = __fmaf_rn(wb.x, xb.x, sums[row][0]);
        sums[row][1] = __fmaf_rn(wb.y, xb.y, sums[row][1]);
      }
    }
  }

  if constexpr (Warps == 1) {
    const float sc = (gate_scale != nullptr) ? gate_scale[0] : 1.0f;
#pragma unroll
    for (int row = 0; row < 2; ++row) {
      float sum = sums[row][0] + sums[row][1];
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      sum += __shfl_xor_sync(0xffffffffu, sum, 8);
      sum += __shfl_xor_sync(0xffffffffu, sum, 16);
      if (lane < 8 && (lane & 3) == 0) {
        const int col = (lane >> 2) + row * 2;
        const int n = (blockIdx.x >> 2) * 16 + (blockIdx.x & 3) * 2 + (col & 1) + (col >> 1) * 8;
        __half h = __float2half_rn(sum);
        if (gate_scale != nullptr) h = __float2half_rn(__half2float(h) * sc);
        if (accumulate) h = __float2half_rn(__half2float(h) + __half2float(inout[n]));
        inout[n] = h;
      }
    }
  } else {
    __shared__ float partial[Warps][4];
#pragma unroll
    for (int row = 0; row < 2; ++row) {
      float sum = sums[row][0] + sums[row][1];
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      sum += __shfl_xor_sync(0xffffffffu, sum, 8);
      sum += __shfl_xor_sync(0xffffffffu, sum, 16);
      if (lane < 8 && (lane & 3) == 0) partial[warp][(lane >> 2) + row * 2] = sum;
    }
    __syncthreads();
    if (tid < 4) {
      float sum = partial[0][tid];
#pragma unroll
      for (int w = 1; w < Warps; ++w) sum += partial[w][tid];
      const int n = (blockIdx.x >> 2) * 16 + (blockIdx.x & 3) * 2 + (tid & 1) + (tid >> 1) * 8;
      __half h = __float2half_rn(sum);
      if (gate_scale != nullptr) h = __float2half_rn(__half2float(h) * gate_scale[0]);
      if (accumulate) h = __float2half_rn(__half2float(h) + __half2float(inout[n]));
      inout[n] = h;
    }
  }
}

// Phase 4 Track C3: Lean M=1 Tensor Core Down Proj * gate_scale[0] (+ optional in-place add).
// 1-token SMEM partial[Warps][16] (256B vs 2560B), g==0 x-load, non-volatile __ldcs streaming weights.
template <int Warps, bool PREPUSH = false>
__global__ void __launch_bounds__(Warps * 32) nf12_down_scaled_add_m1_mma(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    int kb,
    const float* __restrict__ gate_scale,
    bool accumulate,
    __half* __restrict__ inout,
    uint4* __restrict__ peer_prepush_u4 = nullptr,
    const uint32_t* __restrict__ d_prepush_seq = nullptr) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = blockIdx.x;
  const int g = lane >> 2;
  const int t = lane & 3;

  const uint8_t* first =
      weights + (static_cast<size_t>(tile) * kb + warp) * kSuperAtomBytes + lane * 16;

  uint4 ring[2][3];
  float acc[4]{};
#pragma unroll
  for (int d = 0; d < 2; ++d) {
    if (warp + d * Warps < kb) {
      const uint8_t* ptr = first + static_cast<size_t>(d * Warps) * kSuperAtomBytes;
      ring[d][0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
      ring[d][1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      ring[d][2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
  }

  const __half* x_base = x + 2 * t;
  for (int step = 0; warp + step * Warps < kb; step += 2) {
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      const int p = warp + (step + d) * Warps;
      if (p < kb) {
        uint32_t a[4][4];
        decode_fp16_fragments_4(ring[d], base_x4, escapes, a);
        if (p + 2 * Warps < kb) {
          const uint8_t* ptr = first + static_cast<size_t>((step + d + 2) * Warps) * kSuperAtomBytes;
          ring[d][0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
          ring[d][1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
          ring[d][2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
        }
#pragma unroll
        for (int atom = 0; atom < 4; ++atom) {
          const int k_off = p * 64 + atom * 16;
          uint32_t b0 = 0u, b1 = 0u;
          if (g == 0) {
            b0 = __ldg(reinterpret_cast<const uint32_t*>(x_base + k_off));
            b1 = __ldg(reinterpret_cast<const uint32_t*>(x_base + k_off + 8));
          }
          mma_fp16_1688(acc, a[atom][0], a[atom][1], b0);
          mma_fp16_1688(acc, a[atom][2], a[atom][3], b1);
        }
      }
    }
  }

  __shared__ float partial[Warps][16];
  __shared__ __half sOut[16];
  if (t == 0) {
    partial[warp][g] = acc[0];
    partial[warp][g + 8] = acc[2];
  }
  __syncthreads();
  if (tid < 16) {
    float sum = partial[0][tid];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sum += partial[w][tid];
    const int n = tile * 16 + tid;
    __half h = __float2half_rn(sum);
    if (gate_scale != nullptr) h = __float2half_rn(__half2float(h) * gate_scale[0]);
    if (accumulate) h = __float2half_rn(__half2float(h) + __half2float(inout[n]));
    inout[n] = h;
    if constexpr (PREPUSH) {
      sOut[tid] = h;
    }
  }
  if constexpr (PREPUSH) {
    if (tid < 32) {
      __syncwarp();
      if (tid < 2) {
        const uint32_t seq = d_prepush_seq[0];
        const uint4 v = reinterpret_cast<const uint4*>(sOut)[tid];
        prepush_st_volatile_u4(
            peer_prepush_u4 + static_cast<size_t>(seq & 3U) * 256 + tile * 2 + tid,
            prepush_clear_pos_zero_u4(v));
      }
    }
  }
}

// Fused NF12 Down Proj * gate_scale[m] (+ optional in-place add to inout) for 2 <= M <= 32!
template <int Warps, int MGroups>
__global__ void __launch_bounds__(Warps * 32) nf12_down_scaled_add_mma(
    const __half* __restrict__ x,
    int m,
    const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    int kb,
    int N,
    const float* __restrict__ gate_scale,
    bool accumulate,
    __half* __restrict__ inout) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = blockIdx.x;
  const int64_t ldx = static_cast<int64_t>(kb) * 64;

  const uint8_t* first =
      weights + (static_cast<size_t>(tile) * kb + warp) * kSuperAtomBytes + lane * 16;

  uint4 ring[2][3];
  float acc[MGroups][4]{};
#pragma unroll
  for (int d = 0; d < 2; ++d) {
    if (warp + d * Warps < kb) {
      const uint8_t* ptr = first + static_cast<size_t>(d * Warps) * kSuperAtomBytes;
      ring[d][0] = __ldg(reinterpret_cast<const uint4*>(ptr));
      ring[d][1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      ring[d][2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
  }

  const __half* x_ptrs[MGroups];
  const int g = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    const int tok = min(mg * 8 + g, m - 1);
    x_ptrs[mg] = x + static_cast<size_t>(tok) * ldx + 2 * t;
  }

  for (int step = 0; warp + step * Warps < kb; step += 2) {
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      const int p = warp + (step + d) * Warps;
      if (p < kb) {
        uint32_t a[4][4];
        decode_fp16_fragments_4(ring[d], base_x4, escapes, a);
        if (p + 2 * Warps < kb) {
          const uint8_t* ptr = first + static_cast<size_t>((step + d + 2) * Warps) * kSuperAtomBytes;
          ring[d][0] = __ldg(reinterpret_cast<const uint4*>(ptr));
          ring[d][1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
          ring[d][2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
        }
#pragma unroll
        for (int atom = 0; atom < 4; ++atom) {
          const int k_off = p * 64 + atom * 16;
#pragma unroll
          for (int mg = 0; mg < MGroups; ++mg) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_ptrs[mg] + k_off);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_ptrs[mg] + k_off + 8);
            mma_fp16_1688(acc[mg], a[atom][0], a[atom][1], b0);
            mma_fp16_1688(acc[mg], a[atom][2], a[atom][3], b1);
          }
        }
      }
    }
  }

  __shared__ float partial[Warps][8][20];
#pragma unroll
  for (int mg = 0; mg < MGroups; ++mg) {
    partial[warp][2 * t][g] = acc[mg][0];
    partial[warp][2 * t + 1][g] = acc[mg][1];
    partial[warp][2 * t][g + 8] = acc[mg][2];
    partial[warp][2 * t + 1][g + 8] = acc[mg][3];
    __syncthreads();
    const int m_rem = min(8, m - mg * 8);
    if (m_rem > 0) {
      for (int i = tid; i < m_rem * 16; i += Warps * 32) {
        const int lt = i >> 4;
        const int col = i & 15;
        float sum = partial[0][lt][col];
#pragma unroll
        for (int w = 1; w < Warps; ++w) sum += partial[w][lt][col];
        const int tok = mg * 8 + lt;
        const size_t idx = static_cast<size_t>(tok) * N + tile * 16 + col;
        __half h = __float2half_rn(sum);
        if (gate_scale != nullptr) h = __float2half_rn(__half2float(h) * gate_scale[tok]);
        if (accumulate) h = __float2half_rn(__half2float(h) + __half2float(inout[idx]));
        inout[idx] = h;
      }
    }
    if constexpr (MGroups > 1) __syncthreads();
  }
}

void nf12_router_topk_softmax_256_k8_launch(
    torch::Tensor x,
    torch::Tensor packed,
    torch::Tensor escapes,
    int64_t exp_base,
    int64_t K,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    bool renormalize,
    c10::optional<torch::Tensor> is_padding,
    torch::Tensor workspace,
    torch::Tensor tile_done,
    torch::Tensor logits_buf,
    torch::Tensor layer_done,
    int64_t split_k,
    c10::optional<torch::Tensor> meta_i32 = c10::nullopt,
    c10::optional<torch::Tensor> active_m_opt = c10::nullopt) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int kb = static_cast<int>(K / 64);
  TORCH_CHECK(M >= 1 && M <= 8, "nf12_router_topk_softmax_256_k8 supports 1 <= M <= 8");
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const uint4* ep = reinterpret_cast<const uint4*>(escapes.data_ptr<int16_t>());
  const uint32_t bx4 = exp_base_x4(static_cast<uint32_t>(exp_base));
  const bool* pad_ptr = is_padding.has_value() ? is_padding->data_ptr<bool>() : nullptr;
  __half* lb = reinterpret_cast<__half*>(logits_buf.data_ptr<at::Half>());
  int32_t* meta_ptr = (meta_i32.has_value() && meta_i32->defined()) ? meta_i32->data_ptr<int32_t>() : nullptr;
  const int32_t* am_ptr = (active_m_opt.has_value() && active_m_opt->defined()) ? active_m_opt->data_ptr<int32_t>() : nullptr;

  if (M == 1 && split_k == 0) {
    nf12_router_topk_m1_256_k8_kernel<8><<<64, 256, 0, stream>>>(
        xp, wp, ep, bx4, kb, pad_ptr, renormalize, lb, layer_done.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>());
  } else if (split_k == 1) {
    nf12_router_topk_mma_256_k8_kernel<8, 1><<<dim3(16, 1), 256, 0, stream>>>(
        xp, M, wp, ep, bx4, kb, pad_ptr, renormalize,
        workspace.data_ptr<float>(), tile_done.data_ptr<int32_t>(),
        lb, layer_done.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>(), meta_ptr, am_ptr);
  } else if (split_k == 2) {
    nf12_router_topk_mma_256_k8_kernel<8, 2><<<dim3(16, 2), 256, 0, stream>>>(
        xp, M, wp, ep, bx4, kb, pad_ptr, renormalize,
        workspace.data_ptr<float>(), tile_done.data_ptr<int32_t>(),
        lb, layer_done.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>(), meta_ptr, am_ptr);
  } else {
    nf12_router_topk_mma_256_k8_kernel<8, 4><<<dim3(16, 4), 256, 0, stream>>>(
        xp, M, wp, ep, bx4, kb, pad_ptr, renormalize,
        workspace.data_ptr<float>(), tile_done.data_ptr<int32_t>(),
        lb, layer_done.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>(), meta_ptr, am_ptr);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nf12_gate_up_silu_launch(
    torch::Tensor x,
    torch::Tensor packed,
    torch::Tensor escapes,
    int64_t exp_base,
    int64_t N_half,
    int64_t K,
    c10::optional<torch::Tensor> gate_w,
    c10::optional<torch::Tensor> gate_scale_out,
    torch::Tensor out,
    int64_t split_k,
    c10::optional<torch::Tensor> workspace,
    c10::optional<torch::Tensor> tile_done) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int kb = static_cast<int>(K / 64);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const uint4* ep = reinterpret_cast<const uint4*>(escapes.data_ptr<int16_t>());
  const uint32_t bx4 = exp_base_x4(static_cast<uint32_t>(exp_base));
  const __half* gwp = gate_w.has_value() ? reinterpret_cast<const __half*>(gate_w->data_ptr<at::Half>()) : nullptr;
  float* gsp = gate_scale_out.has_value() ? gate_scale_out->data_ptr<float>() : nullptr;
  __half* op = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  const int extra_cta = (gwp != nullptr) ? 1 : 0;

  if (M == 1 && split_k == 0) {
    const int grid = static_cast<int>(N_half / 4) + extra_cta;
    nf12_gate_up_silu_m1_4row<4><<<grid, 256, 0, stream>>>(
        xp, wp, ep, bx4, kb, static_cast<int>(N_half), gwp, gsp, op);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  const int grid_n = static_cast<int>(N_half / 16) + extra_cta;
  const int sk = static_cast<int>(split_k);
  float* ws = (sk > 1 && workspace.has_value()) ? workspace->data_ptr<float>() : nullptr;
  int32_t* td = (sk > 1 && tile_done.has_value()) ? tile_done->data_ptr<int32_t>() : nullptr;

#define RUN_GUS(MG, SK) \
  nf12_gate_up_silu_mma<4, MG, SK><<<dim3(grid_n, SK), 256, 0, stream>>>( \
      xp, M, wp, ep, bx4, kb, static_cast<int>(N_half), gwp, gsp, op, ws, td)
#define DISP_GUS(MG) \
  if (sk <= 1) RUN_GUS(MG, 1); \
  else if (sk == 2) RUN_GUS(MG, 2); \
  else RUN_GUS(MG, 4);

  if (M <= 8) { DISP_GUS(1); }
  else if (M <= 16) { DISP_GUS(2); }
  else if (M <= 32) { DISP_GUS(4); }
  else { TORCH_CHECK(false, "nf12_gate_up_silu supports M <= 32"); }
#undef DISP_GUS
#undef RUN_GUS
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nf12_down_scaled_add_launch(
    torch::Tensor x,
    torch::Tensor packed,
    torch::Tensor escapes,
    int64_t exp_base,
    int64_t N,
    int64_t K,
    c10::optional<torch::Tensor> gate_scale,
    bool accumulate,
    torch::Tensor inout,
    bool force_mma,
    uint64_t peer_prepush_ptr = 0ULL,
    uint64_t d_prepush_seq_ptr = 0ULL) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int kb = static_cast<int>(K / 64);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const uint4* ep = reinterpret_cast<const uint4*>(escapes.data_ptr<int16_t>());
  const uint32_t bx4 = exp_base_x4(static_cast<uint32_t>(exp_base));
  const float* gsp = gate_scale.has_value() ? gate_scale->data_ptr<float>() : nullptr;
  __half* iop = reinterpret_cast<__half*>(inout.data_ptr<at::Half>());

  if (M == 1 && !force_mma) {
    const int grid = static_cast<int>(N / 4);
    if (kb <= 4) {
      nf12_down_scaled_add_m1_4row<1><<<grid, 32, 0, stream>>>(
          xp, wp, ep, bx4, kb, gsp, accumulate, iop);
    } else {
      nf12_down_scaled_add_m1_4row<4><<<grid, 128, 0, stream>>>(
          xp, wp, ep, bx4, kb, gsp, accumulate, iop);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }

  const int grid = static_cast<int>(N / 16);
  if (M == 1) {
    if (peer_prepush_ptr != 0ULL && d_prepush_seq_ptr != 0ULL && N == 2048) {
      nf12_down_scaled_add_m1_mma<4, true><<<grid, 128, 0, stream>>>(
          xp, wp, ep, bx4, kb, gsp, accumulate, iop,
          reinterpret_cast<uint4*>(peer_prepush_ptr),
          reinterpret_cast<const uint32_t*>(d_prepush_seq_ptr));
    } else {
      nf12_down_scaled_add_m1_mma<4, false><<<grid, 128, 0, stream>>>(
          xp, wp, ep, bx4, kb, gsp, accumulate, iop);
    }
  } else if (M <= 8) {
    nf12_down_scaled_add_mma<4, 1><<<grid, 128, 0, stream>>>(
        xp, M, wp, ep, bx4, kb, static_cast<int>(N), gsp, accumulate, iop);
  } else if (M <= 16) {
    nf12_down_scaled_add_mma<4, 2><<<grid, 128, 0, stream>>>(
        xp, M, wp, ep, bx4, kb, static_cast<int>(N), gsp, accumulate, iop);
  } else if (M <= 32) {
    nf12_down_scaled_add_mma<4, 4><<<grid, 128, 0, stream>>>(
        xp, M, wp, ep, bx4, kb, static_cast<int>(N), gsp, accumulate, iop);
  } else {
    TORCH_CHECK(false, "nf12_down_scaled_add supports M <= 32");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ===========================================================================
// 6. Phase 3 Track 5A:
//    (A) Single-stream fused Router+TopK + Shared GateUp+SiLU (+ Shared Gate) for M == 1
//        Hides 100% of Router's __threadfence + TopK tail behind Shared GateUp Wave 2!
//    (B) Single-barrier SMEM Router+TopK+InlineGroup for 2 <= M <= 8
//        Eliminates tile_done barrier + 2nd __threadfence + logits_buf HBM round-trip!
// ===========================================================================
template <int HalfWarps>
__global__ void __launch_bounds__(HalfWarps * 64) nf12_router_shared_gate_up_m1_kernel(
    const __half* __restrict__ x,
    // Router NF12 [256, K]
    const uint8_t* __restrict__ r_weights,
    const uint4* __restrict__ r_escapes,
    uint32_t r_base_x4,
    const bool* __restrict__ is_padding,
    bool renormalize,
    __half* __restrict__ logits_buf,
    int32_t* __restrict__ layer_done,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    // Shared GateUp NF12 [2*N_half, K] + optional Shared Gate [1, K]
    const uint8_t* __restrict__ s_weights,
    const uint4* __restrict__ s_escapes,
    uint32_t s_base_x4,
    int kb,
    int n_half,
    const __half* __restrict__ gate_w,
    float* __restrict__ gate_scale_out,
    __half* __restrict__ sh_inter_out) {
  constexpr int Warps = HalfWarps * 2;  // 8 warps = 256 threads
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  // Wave 1 (CTAs 0..63): Router GEMV + TopK(256, k=8) — exact match to nf12_router_topk_m1_256_k8_kernel<8>
  if (blockIdx.x < 64) {
    constexpr int Parts = Warps * 4;
    const int part = tid >> 3;
    const int packed_lane = (blockIdx.x & 3) * 8 + (lane & 7);
    const uint8_t* first =
        r_weights + static_cast<size_t>(blockIdx.x >> 2) * kb * kSuperAtomBytes + packed_lane * 16;

    float sums[2][2]{};
    uint4 loaded[3];
    if (part < kb) {
      const uint8_t* ptr = first + static_cast<size_t>(part) * kSuperAtomBytes;
      loaded[0] = __ldg(reinterpret_cast<const uint4*>(ptr));
      loaded[1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      loaded[2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }

    for (int p = part; p < kb; p += Parts) {
      uint32_t values[4][4];
      decode_fp16_fragments_4(loaded, r_base_x4, r_escapes, values);
      if (p + Parts < kb) {
        const uint8_t* ptr = first + static_cast<size_t>(p + Parts) * kSuperAtomBytes;
        loaded[0] = __ldg(reinterpret_cast<const uint4*>(ptr));
        loaded[1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
        loaded[2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = p * 64 + j * 16 + 2 * (lane & 3);
        const float2 xa = __half22float2(__ldg(reinterpret_cast<const __half2*>(x + col)));
        const float2 xb = __half22float2(__ldg(reinterpret_cast<const __half2*>(x + col + 8)));
#pragma unroll
        for (int row = 0; row < 2; ++row) {
          const float2 wa = half2_to_float2(values[j][row]);
          const float2 wb = half2_to_float2(values[j][row + 2]);
          sums[row][0] = __fmaf_rn(wa.x, xa.x, sums[row][0]);
          sums[row][1] = __fmaf_rn(wa.y, xa.y, sums[row][1]);
          sums[row][0] = __fmaf_rn(wb.x, xb.x, sums[row][0]);
          sums[row][1] = __fmaf_rn(wb.y, xb.y, sums[row][1]);
        }
      }
    }

    __shared__ float partial[Warps][4];
#pragma unroll
    for (int row = 0; row < 2; ++row) {
      float sum = sums[row][0] + sums[row][1];
      sum += __shfl_xor_sync(0xffffffffu, sum, 1);
      sum += __shfl_xor_sync(0xffffffffu, sum, 2);
      sum += __shfl_xor_sync(0xffffffffu, sum, 8);
      sum += __shfl_xor_sync(0xffffffffu, sum, 16);
      if (lane < 8 && (lane & 3) == 0) partial[warp][(lane >> 2) + row * 2] = sum;
    }
    __syncthreads();

    if (tid < 4) {
      float sum = partial[0][tid];
#pragma unroll
      for (int w = 1; w < Warps; ++w) sum += partial[w][tid];
      const int n = (blockIdx.x >> 2) * 16 + (blockIdx.x & 3) * 2 + (tid & 1) + (tid >> 1) * 8;
      const __half h = __float2half_rn(sum);
      st_global_cg_u16(reinterpret_cast<uint16_t*>(logits_buf + n), *reinterpret_cast<const uint16_t*>(&h));
    }
    __threadfence();
    __syncthreads();

    __shared__ int s_last;
    if (tid == 0) {
      const int prev = atomicAdd(layer_done, 1);
      s_last = (prev == 63) ? 1 : 0;
    }
    __syncthreads();
    if (s_last) {
      if (warp == 0) {
        warp_topk_softmax_256_k8_cg<false>(logits_buf, is_padding, topk_weights, topk_ids, 0, lane, renormalize);
      }
      __syncthreads();
      if (tid == 0) atomicExch(layer_done, 0);
    }
    return;
  }

  // Wave 1 (CTA 64): Shared Expert Gate scalar sigmoid(x @ gate_w.T)
  if (blockIdx.x == 64) {
    if (gate_w != nullptr) run_shared_gate_cta<Warps>(x, gate_w, gate_scale_out, 1, kb * 64);
    return;
  }

  // Wave 1 tail + Wave 2 (CTAs 65..65+N_half/4-1): Shared GateUp + SiLU (hides Router TopK tail!)
  const int sh_bid = blockIdx.x - 65;
  constexpr int Parts = HalfWarps * 4;
  const int is_up = (warp >= HalfWarps) ? 1 : 0;
  const int sub_warp = warp - is_up * HalfWarps;
  const int part = (sub_warp << 2) + (lane >> 3);
  const int packed_lane = (sh_bid & 3) * 8 + (lane & 7);
  const int tile_half = n_half >> 4;
  const int sa_row_block = (sh_bid >> 2) + is_up * tile_half;
  const uint8_t* first =
      s_weights + static_cast<size_t>(sa_row_block) * kb * kSuperAtomBytes + packed_lane * 16;

  float sums[2][2]{};
  uint4 loaded[3];
  if (part < kb) {
    const uint8_t* ptr = first + static_cast<size_t>(part) * kSuperAtomBytes;
    loaded[0] = __ldg(reinterpret_cast<const uint4*>(ptr));
    loaded[1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
    loaded[2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
  }

  for (int p = part; p < kb; p += Parts) {
    uint32_t values[4][4];
    decode_fp16_fragments_4(loaded, s_base_x4, s_escapes, values);
    if (p + Parts < kb) {
      const uint8_t* ptr = first + static_cast<size_t>(p + Parts) * kSuperAtomBytes;
      loaded[0] = __ldg(reinterpret_cast<const uint4*>(ptr));
      loaded[1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      loaded[2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = p * 64 + j * 16 + 2 * (lane & 3);
      const float2 xa = __half22float2(__ldg(reinterpret_cast<const __half2*>(x + col)));
      const float2 xb = __half22float2(__ldg(reinterpret_cast<const __half2*>(x + col + 8)));
#pragma unroll
      for (int row = 0; row < 2; ++row) {
        const float2 wa = half2_to_float2(values[j][row]);
        const float2 wb = half2_to_float2(values[j][row + 2]);
        sums[row][0] = __fmaf_rn(wa.x, xa.x, sums[row][0]);
        sums[row][1] = __fmaf_rn(wa.y, xa.y, sums[row][1]);
        sums[row][0] = __fmaf_rn(wb.x, xb.x, sums[row][0]);
        sums[row][1] = __fmaf_rn(wb.y, xb.y, sums[row][1]);
      }
    }
  }

  __shared__ float partial_sh[2][HalfWarps][4];
#pragma unroll
  for (int row = 0; row < 2; ++row) {
    float sum = sums[row][0] + sums[row][1];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 8);
    sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    if (lane < 8 && (lane & 3) == 0) partial_sh[is_up][sub_warp][(lane >> 2) + row * 2] = sum;
  }
  __syncthreads();

  if (tid < 4) {
    float g_sum = partial_sh[0][0][tid];
    float u_sum = partial_sh[1][0][tid];
#pragma unroll
    for (int w = 1; w < HalfWarps; ++w) {
      g_sum += partial_sh[0][w][tid];
      u_sum += partial_sh[1][w][tid];
    }
    const int n = (sh_bid >> 2) * 16 + (sh_bid & 3) * 2 + (tid & 1) + (tid >> 1) * 8;
    const float gv = __half2float(__float2half_rn(g_sum));
    const float uv = __half2float(__float2half_rn(u_sum));
    sh_inter_out[n] = __float2half_rn((gv / (1.0f + expf(-gv))) * uv);
  }
}

// Single-Barrier SMEM NF12 Router MMA + TopK(256, k=8) + Optional Inline Grouping for 2 <= M <= 8
template <int Warps, int SplitK>
__global__ void __launch_bounds__(Warps * 32) nf12_router_topk_mma_1bar_256_k8_kernel(
    const __half* __restrict__ x,
    int m,
    const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes,
    uint32_t base_x4,
    int kb,
    const bool* __restrict__ is_padding,
    bool renormalize,
    float* __restrict__ workspace,
    int32_t* __restrict__ layer_done,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ meta_i32,
    const int32_t* __restrict__ active_m_ptr = nullptr) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int tile = blockIdx.x;  // 0..15
  const int sk = blockIdx.y;    // 0..SplitK-1
  const int chunk = (kb + SplitK - 1) / SplitK;
  const int k_begin = sk * chunk;
  const int k_end = min(kb, k_begin + chunk);
  const int count = max(0, k_end - k_begin);
  const int64_t ldx = static_cast<int64_t>(kb) * 64;

  const uint8_t* first =
      weights + (static_cast<size_t>(tile) * kb + k_begin + warp) * kSuperAtomBytes + lane * 16;

  uint4 ring[2][3];
  float acc[4]{};
#pragma unroll
  for (int d = 0; d < 2; ++d) {
    if (warp + d * Warps < count) {
      const uint8_t* ptr = first + static_cast<size_t>(d * Warps) * kSuperAtomBytes;
      ring[d][0] = __ldg(reinterpret_cast<const uint4*>(ptr));
      ring[d][1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      ring[d][2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
  }

  const int g = lane >> 2;
  const int t = lane & 3;
  const int tok_x = min(g, m - 1);
  const __half* x_ptr = x + static_cast<size_t>(tok_x) * ldx + k_begin * 64 + 2 * t;

  for (int step = 0; warp + step * Warps < count; step += 2) {
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      const int p = warp + (step + d) * Warps;
      if (p < count) {
        uint32_t a[4][4];
        decode_fp16_fragments_4(ring[d], base_x4, escapes, a);
        if (p + 2 * Warps < count) {
          const uint8_t* ptr = first + static_cast<size_t>((step + d + 2) * Warps) * kSuperAtomBytes;
          ring[d][0] = __ldg(reinterpret_cast<const uint4*>(ptr));
          ring[d][1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
          ring[d][2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
        }
#pragma unroll
        for (int atom = 0; atom < 4; ++atom) {
          const int k_off = p * 64 + atom * 16;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_ptr + k_off);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_ptr + k_off + 8);
          mma_fp16_1688(acc, a[atom][0], a[atom][1], b0);
          mma_fp16_1688(acc, a[atom][2], a[atom][3], b1);
        }
      }
    }
  }

  __shared__ union {
    float partial[Warps][8][20];   // 5120 bytes
    __half s_logits[8][256];       // 4096 bytes
    int32_t s_grp[324];            // 1296 bytes
  } smem;

  smem.partial[warp][2 * t][g] = acc[0];
  smem.partial[warp][2 * t + 1][g] = acc[1];
  smem.partial[warp][2 * t][g + 8] = acc[2];
  smem.partial[warp][2 * t + 1][g + 8] = acc[3];
  __syncthreads();

  const int tile_stride = m * 16;
  // Store layout: workspace[(sk * 16 + tile) * tile_stride + lt * 16 + col]
  float* my_ws = workspace + static_cast<size_t>(sk * 16 + tile) * tile_stride;
  for (int i = tid; i < tile_stride; i += Warps * 32) {
    const int lt = i >> 4;
    const int col = i & 15;
    float sum = smem.partial[0][lt][col];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sum += smem.partial[w][lt][col];
    st_global_cg(&my_ws[i], sum);
  }
  __threadfence();
  __syncthreads();

  __shared__ int s_last;
  if (tid == 0) {
    const int prev = atomicAdd(layer_done, 1);
    s_last = (prev == 16 * SplitK - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!s_last) return;

  // Single last CTA: reduce SplitK directly into SMEM s_logits[m][256] (ZERO logits_buf HBM traffic!)
  const int total_logits = m * 256;
  for (int idx = tid; idx < total_logits; idx += Warps * 32) {
    const int lt = idx >> 8;
    const int col_full = idx & 255;
    const int t_id = col_full >> 4;
    const int col = col_full & 15;
    const size_t base_off = static_cast<size_t>(t_id) * tile_stride + static_cast<size_t>(lt) * 16 + col;
    float sum = ld_global_cg(&workspace[base_off]);
#pragma unroll
    for (int s_i = 1; s_i < SplitK; ++s_i) {
      sum += ld_global_cg(&workspace[static_cast<size_t>(s_i) * 16 * tile_stride + base_off]);
    }
    smem.s_logits[lt][col_full] = __float2half_rn(sum);
  }
  __syncthreads();

  const int m_eff = (active_m_ptr != nullptr) ? max(1, min(m, *active_m_ptr)) : m;
  if (warp < m_eff) {
    warp_topk_softmax_256_k8_cg<true>(&smem.s_logits[0][0], is_padding, topk_weights, topk_ids, warp, lane, renormalize);
  }
  __syncthreads();
  if (meta_i32 != nullptr) {
    group_experts_smallm_inline(topk_ids, meta_i32, m_eff * 8, smem.s_grp);
    __syncthreads();
  }
  if (tid == 0) atomicExch(layer_done, 0);
}

// Phase 7 P7-1b: Single-Stream 65-CTA Fused M=2..8 Router+TopK+Group + Shared GateUp+SiLU (+ Shared Gate).
// Eliminates aux_stream event syncs, 2nd launch, and 2-barrier __threadfence() (uses atom.acq_rel.gpu + __ldcs).
__global__ void __launch_bounds__(256) nf12_router_shared_gate_up_smallm_kernel(
    const __half* __restrict__ x,          // [M, K=2048]
    int m,
    const uint8_t* __restrict__ r_packed,
    const uint4* __restrict__ r_escapes,
    uint32_t r_base_x4,
    const bool* __restrict__ is_padding,
    bool renormalize,
    float* __restrict__ workspace,         // [>= 8192 + 2 * 16 * 8 * 32]
    int32_t* __restrict__ td_sh,           // [16] initialized 0, auto-reset 0
    int32_t* __restrict__ layer_done,      // [1] initialized 0, auto-reset 0
    float* __restrict__ topk_weights,      // [M, 8]
    int32_t* __restrict__ topk_ids,        // [M, 8]
    int32_t* __restrict__ meta_i32,        // optional [260]
    const uint8_t* __restrict__ s_packed,
    const uint4* __restrict__ s_escapes,
    uint32_t s_base_x4,
    int kb,
    int n_half,
    const __half* __restrict__ gate_w,     // [K] or nullptr
    float* __restrict__ gate_scale_out,    // [M] or nullptr
    __half* __restrict__ sh_inter_out,     // [M, n_half]
    const int32_t* __restrict__ active_m_ptr = nullptr) {
  constexpr int Warps = 8;
  constexpr int HalfWarps = 4;
  constexpr int SplitK = 2;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int tok_x = (g < m) ? g : (m - 1);
  const int64_t ldx = static_cast<int64_t>(kb) * 64;
  const int bx = blockIdx.x;
  const int n_tiles = n_half >> 4;  // 16 for n_half=256

  // Role 3: Shared Expert Gate CTA
  if (bx == 32 + SplitK * n_tiles) {
    if (gate_w != nullptr) {
      run_shared_gate_cta<Warps>(x, gate_w, gate_scale_out, m, kb * 64);
    }
    return;
  }

  __shared__ union {
    float partial[Warps][8][20];   // 5120 bytes
    __half s_logits[8][256];       // 4096 bytes
    int32_t s_grp[324];            // 1296 bytes
  } smem;

  // Role 1: CTAs 0..31 -> Router 256 x K (16 tiles x SplitK=2) + 1-barrier TopK + Inline Group
  if (bx < 32) {
    const int tile = bx & 15;
    const int sk = bx >> 4;
    const int chunk = kb >> 1;  // 16
    const int k_begin = sk * chunk;
    const uint8_t* first =
        r_packed + (static_cast<size_t>(tile) * kb + k_begin + warp) * kSuperAtomBytes + lane * 16;

    uint4 cur[3];
    cur[0] = __ldcs(reinterpret_cast<const uint4*>(first));
    cur[1] = __ldcs(reinterpret_cast<const uint4*>(first + kPlaneBytes));
    cur[2] = __ldcs(reinterpret_cast<const uint4*>(first + 2 * kPlaneBytes));

    const __half* x_ptr = x + static_cast<size_t>(tok_x) * ldx + k_begin * 64 + 2 * t;
    float acc[4]{};
    for (int step = 0; warp + step * Warps < chunk; ++step) {
      const int p = warp + step * Warps;
      uint32_t a[4][4];
      decode_fp16_fragments_4(cur, r_base_x4, r_escapes, a);
      if (p + Warps < chunk) {
        const uint8_t* ptr = first + static_cast<size_t>((step + 1) * Warps) * kSuperAtomBytes;
        cur[0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
        cur[1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
        cur[2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
      }
#pragma unroll
      for (int atom = 0; atom < 4; ++atom) {
        const int k_off = p * 64 + atom * 16;
        const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(x_ptr + k_off));
        const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(x_ptr + k_off + 8));
        mma_fp16_1688(acc, a[atom][0], a[atom][1], b0);
        mma_fp16_1688(acc, a[atom][2], a[atom][3], b1);
      }
    }

    smem.partial[warp][2 * t][g] = acc[0];
    smem.partial[warp][2 * t + 1][g] = acc[1];
    smem.partial[warp][2 * t][g + 8] = acc[2];
    smem.partial[warp][2 * t + 1][g + 8] = acc[3];
    __syncthreads();

    const int tile_stride = m * 16;
    float* my_ws = workspace + static_cast<size_t>(sk * 16 + tile) * tile_stride;
    if (tid < tile_stride) {
      const int lt = tid >> 4;
      const int col = tid & 15;
      float sum = smem.partial[0][lt][col];
#pragma unroll
      for (int w = 1; w < Warps; ++w) sum += smem.partial[w][lt][col];
      st_global_cg(&my_ws[tid], sum);
    }
    __syncthreads();

    __shared__ int s_last;
    if (tid == 0) {
      int32_t prev;
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(prev) : "l"(layer_done) : "memory");
      s_last = (prev == 31) ? 1 : 0;
    }
    __syncthreads();
    if (!s_last) return;

    const int total_logits = m * 256;
    for (int idx = tid; idx < total_logits; idx += 256) {
      const int lt = idx >> 8;
      const int col_full = idx & 255;
      const int t_id = col_full >> 4;
      const int col = col_full & 15;
      const size_t base_off = static_cast<size_t>(t_id) * tile_stride + static_cast<size_t>(lt) * 16 + col;
      const float sum = ld_global_cg(&workspace[base_off]) +
                        ld_global_cg(&workspace[static_cast<size_t>(16) * tile_stride + base_off]);
      smem.s_logits[lt][col_full] = __float2half_rn(sum);
    }
    __syncthreads();

    const int m_eff = (active_m_ptr != nullptr) ? max(1, min(m, *active_m_ptr)) : m;
    if (warp < m_eff) {
      warp_topk_softmax_256_k8_cg<true>(&smem.s_logits[0][0], is_padding, topk_weights, topk_ids, warp, lane, renormalize);
    }
    __syncthreads();
    if (meta_i32 != nullptr) {
      group_experts_smallm_inline(topk_ids, meta_i32, m_eff * 8, smem.s_grp);
      __syncthreads();
    }
    if (tid == 0) atomicExch(layer_done, 0);
    return;
  }

  // Role 2: CTAs 32..(32 + 2*n_tiles - 1) -> Shared Gate+Up+SiLU (n_tiles x SplitK=2)
  const int sub = bx - 32;
  const int n_tile = sub % n_tiles;
  const int sk = sub / n_tiles;  // 0..1
  const int is_up = warp >> 2;   // 0=gate (warps 0..3), 1=up (warps 4..7)
  const int sub_warp = warp & 3;
  const int chunk = kb >> 1;     // 16
  const int k_begin = sk * chunk;
  const int sa_tile = n_tile + is_up * n_tiles;

  const uint8_t* first =
      s_packed + (static_cast<size_t>(sa_tile) * kb + k_begin + sub_warp) * kSuperAtomBytes + lane * 16;
  uint4 cur[3];
  cur[0] = __ldcs(reinterpret_cast<const uint4*>(first));
  cur[1] = __ldcs(reinterpret_cast<const uint4*>(first + kPlaneBytes));
  cur[2] = __ldcs(reinterpret_cast<const uint4*>(first + 2 * kPlaneBytes));

  const __half* x_ptr = x + static_cast<size_t>(tok_x) * ldx + k_begin * 64 + 2 * t;
  float acc[4]{};
  for (int step = 0; sub_warp + step * HalfWarps < chunk; ++step) {
    const int p = sub_warp + step * HalfWarps;
    uint32_t a[4][4];
    decode_fp16_fragments_4(cur, s_base_x4, s_escapes, a);
    if (p + HalfWarps < chunk) {
      const uint8_t* ptr = first + static_cast<size_t>((step + 1) * HalfWarps) * kSuperAtomBytes;
      cur[0] = __ldcs(reinterpret_cast<const uint4*>(ptr));
      cur[1] = __ldcs(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
      cur[2] = __ldcs(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
    }
#pragma unroll
    for (int atom = 0; atom < 4; ++atom) {
      const int k_off = p * 64 + atom * 16;
      const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(x_ptr + k_off));
      const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(x_ptr + k_off + 8));
      mma_fp16_1688(acc, a[atom][0], a[atom][1], b0);
      mma_fp16_1688(acc, a[atom][2], a[atom][3], b1);
    }
  }

  smem.partial[warp][2 * t][g] = acc[0];
  smem.partial[warp][2 * t + 1][g] = acc[1];
  smem.partial[warp][2 * t][g + 8] = acc[2];
  smem.partial[warp][2 * t + 1][g + 8] = acc[3];
  __syncthreads();

  const int sh_tile_stride = m * 32;  // [m, 16] gate + [m, 16] up
  float* sh_ws_base = workspace + 8192 + static_cast<size_t>(n_tile * SplitK) * sh_tile_stride;
  float* my_sh_ws = sh_ws_base + static_cast<size_t>(sk) * sh_tile_stride;
  if (tid < sh_tile_stride) {
    const int iu = (tid >= m * 16) ? 1 : 0;
    const int rem = tid - iu * (m * 16);
    const int lt = rem >> 4;
    const int col = rem & 15;
    const int w0 = iu * HalfWarps;
    const float sum = smem.partial[w0][lt][col] + smem.partial[w0 + 1][lt][col] +
                      smem.partial[w0 + 2][lt][col] + smem.partial[w0 + 3][lt][col];
    st_global_cg(&my_sh_ws[tid], sum);
  }
  __syncthreads();

  __shared__ int s_sh_last;
  if (tid == 0) {
    int32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(prev) : "l"(&td_sh[n_tile]) : "memory");
    s_sh_last = (prev == SplitK - 1) ? 1 : 0;
  }
  __syncthreads();
  if (!s_sh_last) return;

  const int m16 = m * 16;
  if (tid < m16) {
    const int lt = tid >> 4;
    const int col = tid & 15;
    const float g_sum = ld_global_cg(&sh_ws_base[tid]) + ld_global_cg(&sh_ws_base[sh_tile_stride + tid]);
    const float u_sum = ld_global_cg(&sh_ws_base[m16 + tid]) + ld_global_cg(&sh_ws_base[sh_tile_stride + m16 + tid]);
    const float gv = __half2float(__float2half_rn(g_sum));
    const float uv = __half2float(__float2half_rn(u_sum));
    sh_inter_out[static_cast<size_t>(lt) * n_half + n_tile * 16 + col] =
        __float2half_rn((gv / (1.0f + expf(-gv))) * uv);
  }
  __syncthreads();
  if (tid == 0) atomicExch(&td_sh[n_tile], 0);
}

void nf12_router_shared_gate_up_smallm_launch(
    torch::Tensor x,
    torch::Tensor r_packed,
    torch::Tensor r_escapes,
    int64_t r_exp_base,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    bool renormalize,
    c10::optional<torch::Tensor> is_padding,
    torch::Tensor workspace,
    torch::Tensor tile_done,
    torch::Tensor layer_done,
    c10::optional<torch::Tensor> meta_i32,
    torch::Tensor s_packed,
    torch::Tensor s_escapes,
    int64_t s_exp_base,
    int64_t N_half,
    int64_t K,
    c10::optional<torch::Tensor> gate_w,
    c10::optional<torch::Tensor> gate_scale_out,
    torch::Tensor sh_inter_out,
    c10::optional<torch::Tensor> active_m_opt = c10::nullopt) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int kb = static_cast<int>(K / 64);
  TORCH_CHECK(M >= 2 && M <= 8 && (kb % 2 == 0) && (N_half % 16 == 0) && N_half <= 512,
              "nf12_router_shared_gate_up_smallm requires 2<=M<=8, K%128==0, N_half<=512");
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const int grid = 32 + 2 * static_cast<int>(N_half / 16) + 1;
  const int32_t* am_ptr = (active_m_opt.has_value() && active_m_opt->defined()) ? active_m_opt->data_ptr<int32_t>() : nullptr;
  nf12_router_shared_gate_up_smallm_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      M,
      r_packed.data_ptr<uint8_t>(),
      reinterpret_cast<const uint4*>(r_escapes.data_ptr<int16_t>()),
      exp_base_x4(static_cast<uint32_t>(r_exp_base)),
      is_padding.has_value() ? is_padding->data_ptr<bool>() : nullptr,
      renormalize,
      workspace.data_ptr<float>(),
      tile_done.data_ptr<int32_t>(),
      layer_done.data_ptr<int32_t>(),
      topk_weights.data_ptr<float>(),
      topk_ids.data_ptr<int32_t>(),
      (meta_i32.has_value() && meta_i32->defined()) ? meta_i32->data_ptr<int32_t>() : nullptr,
      s_packed.data_ptr<uint8_t>(),
      reinterpret_cast<const uint4*>(s_escapes.data_ptr<int16_t>()),
      exp_base_x4(static_cast<uint32_t>(s_exp_base)),
      kb,
      static_cast<int>(N_half),
      gate_w.has_value() ? reinterpret_cast<const __half*>(gate_w->data_ptr<at::Half>()) : nullptr,
      gate_scale_out.has_value() ? gate_scale_out->data_ptr<float>() : nullptr,
      reinterpret_cast<__half*>(sh_inter_out.data_ptr<at::Half>()),
      am_ptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nf12_router_shared_gate_up_m1_launch(
    torch::Tensor x,
    torch::Tensor r_packed,
    torch::Tensor r_escapes,
    int64_t r_exp_base,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    bool renormalize,
    c10::optional<torch::Tensor> is_padding,
    torch::Tensor logits_buf,
    torch::Tensor layer_done,
    torch::Tensor s_packed,
    torch::Tensor s_escapes,
    int64_t s_exp_base,
    int64_t N_half,
    int64_t K,
    c10::optional<torch::Tensor> gate_w,
    c10::optional<torch::Tensor> gate_scale_out,
    torch::Tensor sh_inter_out) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  TORCH_CHECK(x.size(0) == 1, "nf12_router_shared_gate_up_m1 supports M == 1 only");
  const int kb = static_cast<int>(K / 64);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const int grid = 64 + 1 + static_cast<int>(N_half / 4);
  nf12_router_shared_gate_up_m1_kernel<4><<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      r_packed.data_ptr<uint8_t>(),
      reinterpret_cast<const uint4*>(r_escapes.data_ptr<int16_t>()),
      exp_base_x4(static_cast<uint32_t>(r_exp_base)),
      is_padding.has_value() ? is_padding->data_ptr<bool>() : nullptr,
      renormalize,
      reinterpret_cast<__half*>(logits_buf.data_ptr<at::Half>()),
      layer_done.data_ptr<int32_t>(),
      topk_weights.data_ptr<float>(),
      topk_ids.data_ptr<int32_t>(),
      s_packed.data_ptr<uint8_t>(),
      reinterpret_cast<const uint4*>(s_escapes.data_ptr<int16_t>()),
      exp_base_x4(static_cast<uint32_t>(s_exp_base)),
      kb,
      static_cast<int>(N_half),
      gate_w.has_value() ? reinterpret_cast<const __half*>(gate_w->data_ptr<at::Half>()) : nullptr,
      gate_scale_out.has_value() ? gate_scale_out->data_ptr<float>() : nullptr,
      reinterpret_cast<__half*>(sh_inter_out.data_ptr<at::Half>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nf12_router_topk_softmax_1bar_256_k8_launch(
    torch::Tensor x,
    torch::Tensor packed,
    torch::Tensor escapes,
    int64_t exp_base,
    int64_t K,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    bool renormalize,
    c10::optional<torch::Tensor> is_padding,
    torch::Tensor workspace,
    torch::Tensor layer_done,
    int64_t split_k,
    c10::optional<torch::Tensor> meta_i32 = c10::nullopt,
    c10::optional<torch::Tensor> active_m_opt = c10::nullopt) {
  const c10::cuda::CUDAGuard device_guard(x.device());
  const int M = static_cast<int>(x.size(0));
  const int kb = static_cast<int>(K / 64);
  TORCH_CHECK(M >= 2 && M <= 8, "nf12_router_topk_softmax_1bar_256_k8 supports 2 <= M <= 8");
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const uint8_t* wp = packed.data_ptr<uint8_t>();
  const uint4* ep = reinterpret_cast<const uint4*>(escapes.data_ptr<int16_t>());
  const uint32_t bx4 = exp_base_x4(static_cast<uint32_t>(exp_base));
  const bool* pad_ptr = is_padding.has_value() ? is_padding->data_ptr<bool>() : nullptr;
  int32_t* meta_ptr = (meta_i32.has_value() && meta_i32->defined()) ? meta_i32->data_ptr<int32_t>() : nullptr;
  const int32_t* am_ptr = (active_m_opt.has_value() && active_m_opt->defined()) ? active_m_opt->data_ptr<int32_t>() : nullptr;

  if (split_k == 1) {
    nf12_router_topk_mma_1bar_256_k8_kernel<8, 1><<<dim3(16, 1), 256, 0, stream>>>(
        xp, M, wp, ep, bx4, kb, pad_ptr, renormalize,
        workspace.data_ptr<float>(), layer_done.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>(), meta_ptr, am_ptr);
  } else if (split_k == 2) {
    nf12_router_topk_mma_1bar_256_k8_kernel<8, 2><<<dim3(16, 2), 256, 0, stream>>>(
        xp, M, wp, ep, bx4, kb, pad_ptr, renormalize,
        workspace.data_ptr<float>(), layer_done.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>(), meta_ptr, am_ptr);
  } else {
    nf12_router_topk_mma_1bar_256_k8_kernel<8, 4><<<dim3(16, 4), 256, 0, stream>>>(
        xp, M, wp, ep, bx4, kb, pad_ptr, renormalize,
        workspace.data_ptr<float>(), layer_done.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>(), meta_ptr, am_ptr);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace nf12_sm75

#include "nf12_medm_v2.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("encode_fp16", &nf12_sm75::encode_fp16, "Bit-exact FP16-NF12 GPU encoder");
  m.def("decode_fp16", &nf12_sm75::decode_fp16, "Bit-exact FP16-NF12 GPU decoder");
  m.def("decode_fp16_into", &nf12_sm75::decode_fp16_into, "Bit-exact FP16-NF12 slice decoder into scratch");
  m.def("gemv_sm75", &nf12_sm75::gemv_sm75_launch, "SM75 FP16-NF12 M=1 GEMV",
        py::arg("x"), py::arg("packed"), py::arg("escapes"), py::arg("exp_base"),
        py::arg("N"), py::arg("K"), py::arg("bias"), py::arg("y"),
        py::arg("rows_per_cta"), py::arg("warps"),
        py::arg("peer_prepush_ptr") = 0ULL, py::arg("d_prepush_seq_ptr") = 0ULL);
  m.def("small_m_mma_sm75", &nf12_sm75::small_m_mma_sm75_launch, "SM75 FP16-NF12 M=2..32 Tensor Core 1-kernel MMA",
        py::arg("x"), py::arg("packed"), py::arg("escapes"), py::arg("exp_base"),
        py::arg("N"), py::arg("K"), py::arg("bias"), py::arg("y"),
        py::arg("warps"), py::arg("split_k"), py::arg("workspace"), py::arg("tile_done"),
        py::arg("peer_sm_pp_ptr") = 0ULL, py::arg("d_sm_pp_seq_ptr") = 0ULL);
  m.def("nf12_medm_argmax", &nf12_sm75::nf12_medm_argmax_launch,
        "Phase 8: 1-Pass Fused NF12 MedM LMHead Exact Argmax (2 <= M <= 32, 0-ULP)");
  m.def("small_m_mma_medm_v2", &nf12_sm75::small_m_mma_medm_v2_launch,
        "Phase 9: High-Occupancy NF12 MedM V2 MMA (NWarps=2/4, SplitK=1/2/4, optional PREPUSH)",
        py::arg("x"), py::arg("packed"), py::arg("escapes"), py::arg("exp_base"),
        py::arg("N"), py::arg("K"), py::arg("bias"), py::arg("y"),
        py::arg("nwarps"), py::arg("split_k"), py::arg("workspace"), py::arg("tile_done"),
        py::arg("peer_sm_pp_ptr") = 0ULL, py::arg("d_sm_pp_seq_ptr") = 0ULL);
  m.def("small_m_mma_medm_v3", &nf12_sm75::small_m_mma_medm_v3_launch,
        "Phase 9: Zero-Workspace K-Split-in-CTA NF12 MedM V3 MMA (N<=2048, 16B PREPUSH)",
        py::arg("x"), py::arg("packed"), py::arg("escapes"), py::arg("exp_base"),
        py::arg("N"), py::arg("K"), py::arg("bias"), py::arg("y"),
        py::arg("peer_sm_pp_ptr") = 0ULL, py::arg("d_sm_pp_seq_ptr") = 0ULL);
  m.def("nf12_gate_up_silu_medm_v2", &nf12_sm75::nf12_gate_up_silu_medm_v2_launch,
        "Phase 9: High-Occupancy SMEM-Staged NF12 Gate+Up+SiLU MedM V2 (2 <= M <= 32)");
  m.def("nf12_medm_topk", &nf12_sm75::nf12_medm_topk_launch,
        "Phase 9: 1-Pass Fused NF12 MedM Exact Top-K LMHead (1 <= M <= 32, 1 <= top_k <= 64, 0-ULP)");
  m.def("nf12_tp2_topk_merge_filter", &nf12_sm75::nf12_tp2_topk_merge_filter_launch,
        "Phase 9: 1-CTA TP2 Exact Top-K Merge + /T + Top-P + Seed Sync (1 <= M <= 32, 1 <= K <= 64)");
  m.def("nf12_hc_down_silu", &nf12_sm75::nf12_hc_down_silu_launch, "SM75 FP16-NF12 Fused HC Down + SiLU + Inject");
  m.def("nf12_hc_up_gate_mix", &nf12_sm75::nf12_hc_up_gate_mix_launch, "SM75 FP16-NF12 Fused HC Up + Gate Mix");
  m.def("nf12_hc_down_silu_tp2", &nf12_sm75::nf12_hc_down_silu_tp2_launch, "SM75 TP2 Pipelined NF12 HC Down + SiLU + Inject");
  m.def("nf12_hc_up_gate_mix_tp2", &nf12_sm75::nf12_hc_up_gate_mix_tp2_launch,
        "SM75 TP2 Pipelined NF12 HC Up + Gate Mix + IPC",
        py::arg("lowrank_local"), py::arg("xn"), py::arg("packed"), py::arg("escapes"),
        py::arg("exp_base"), py::arg("hc_count"), py::arg("tp_rank"),
        py::arg("local_lr_ptr"), py::arg("peer_out_ptr"), py::arg("local_out_ptr"),
        py::arg("d_hc_down_seq_ptr"), py::arg("d_hc_up_seq_ptr"), py::arg("up_warps") = 8);
  m.def("nf12_router_topk_softmax_256_k8", &nf12_sm75::nf12_router_topk_softmax_256_k8_launch,
        "SM75 FP16-NF12 Fused Router GEMM + Softmax + TopK(256, k=8) (+ optional inline grouping)",
        py::arg("x"), py::arg("packed"), py::arg("escapes"), py::arg("exp_base"),
        py::arg("K"), py::arg("topk_weights"), py::arg("topk_ids"),
        py::arg("renormalize"), py::arg("is_padding"), py::arg("workspace"),
        py::arg("tile_done"), py::arg("logits_buf"), py::arg("layer_done"),
        py::arg("split_k"), py::arg("meta_i32") = c10::nullopt,
        py::arg("active_m") = c10::nullopt);
  m.def("nf12_gate_up_silu", &nf12_sm75::nf12_gate_up_silu_launch,
        "SM75 FP16-NF12 Fused Gate+Up+SiLU (+ optional parallel shared gate)");
  m.def("nf12_down_scaled_add", &nf12_sm75::nf12_down_scaled_add_launch,
        "SM75 FP16-NF12 Fused Down * gate_scale + optional in-place add",
        py::arg("x"), py::arg("packed"), py::arg("escapes"), py::arg("exp_base"),
        py::arg("N"), py::arg("K"), py::arg("gate_scale"), py::arg("accumulate"),
        py::arg("inout"), py::arg("force_mma"),
        py::arg("peer_prepush_ptr") = 0ULL, py::arg("d_prepush_seq_ptr") = 0ULL);
  m.def("nf12_router_shared_gate_up_m1", &nf12_sm75::nf12_router_shared_gate_up_m1_launch,
        "Phase 3 Track 5A: Single-stream fused M=1 Router+TopK + Shared GateUp+SiLU (+ Shared Gate)");
  m.def("nf12_router_shared_gate_up_smallm", &nf12_sm75::nf12_router_shared_gate_up_smallm_launch,
        "Phase 7 P7-1b: Single-stream 65-CTA fused M=2..8 Router+TopK+Group + Shared GateUp+SiLU (+ Shared Gate)",
        py::arg("x"), py::arg("r_packed"), py::arg("r_escapes"), py::arg("r_exp_base"),
        py::arg("topk_weights"), py::arg("topk_ids"), py::arg("renormalize"),
        py::arg("is_padding"), py::arg("workspace"), py::arg("tile_done"),
        py::arg("layer_done"), py::arg("meta_i32"),
        py::arg("s_packed"), py::arg("s_escapes"), py::arg("s_exp_base"),
        py::arg("N_half"), py::arg("K"), py::arg("gate_w"),
        py::arg("gate_scale_out"), py::arg("sh_inter_out"),
        py::arg("active_m") = c10::nullopt);
  m.def("nf12_router_topk_softmax_1bar_256_k8", &nf12_sm75::nf12_router_topk_softmax_1bar_256_k8_launch,
        "Phase 3 Track 5A: Single-barrier SMEM M=2..8 Router+TopK (+ optional inline grouping)",
        py::arg("x"), py::arg("packed"), py::arg("escapes"), py::arg("exp_base"),
        py::arg("K"), py::arg("topk_weights"), py::arg("topk_ids"),
        py::arg("renormalize"), py::arg("is_padding"), py::arg("workspace"),
        py::arg("layer_done"), py::arg("split_k"), py::arg("meta_i32") = c10::nullopt,
        py::arg("active_m") = c10::nullopt);
}
