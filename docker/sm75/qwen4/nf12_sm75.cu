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

__global__ void decode_fp16_kernel(
    const uint8_t* __restrict__ packed, const uint4* __restrict__ escapes, uint32_t base_x4,
    int row_block_offset, int K, uint16_t* __restrict__ out) {
  const int kb_total = K / 64;
  const int local_sa = blockIdx.x;
  const int local_nb = local_sa / kb_total;
  const int kb = local_sa % kb_total;
  const int global_sa = (row_block_offset + local_nb) * kb_total + kb;
  const int lane = threadIdx.x & 31;
  const uint8_t* sa_base = packed + static_cast<size_t>(global_sa) * kSuperAtomBytes + lane * 16;

  uint4 p[3];
  p[0] = __ldg(reinterpret_cast<const uint4*>(sa_base));
  p[1] = __ldg(reinterpret_cast<const uint4*>(sa_base + kPlaneBytes));
  p[2] = __ldg(reinterpret_cast<const uint4*>(sa_base + 2 * kPlaneBytes));

  uint32_t a[4][4];
  decode_fp16_fragments_4(p, base_x4, escapes, a);

  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = local_nb * 16 + g;
  const int r1 = r0 + 8;
#pragma unroll
  for (int atom = 0; atom < 4; ++atom) {
    const int c0 = kb * 64 + atom * 16 + 2 * t;
    const int c1 = c0 + 8;
    *reinterpret_cast<uint32_t*>(out + (size_t)r0 * K + c0) = a[atom][0];
    *reinterpret_cast<uint32_t*>(out + (size_t)r1 * K + c0) = a[atom][1];
    *reinterpret_cast<uint32_t*>(out + (size_t)r0 * K + c1) = a[atom][2];
    *reinterpret_cast<uint32_t*>(out + (size_t)r1 * K + c1) = a[atom][3];
  }
}

// ---------------------------------------------------------------------------
// 2. M == 1 SIMT FP32-Accumulated GEMV (4-row and 1-row kernels)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float2 half2_to_float2(uint32_t packed_h2) {
  const __half2 h2 = *reinterpret_cast<const __half2*>(&packed_h2);
  return __half22float2(h2);
}

template <int Warps>
__global__ void __launch_bounds__(Warps * 32) gemv_four_rows_sm75(
    const __half* __restrict__ x, const uint8_t* __restrict__ weights,
    const uint4* __restrict__ escapes, uint32_t base_x4, int kb,
    const __half* __restrict__ bias, __half* __restrict__ output) {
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
    loaded[0] = __ldg(reinterpret_cast<const uint4*>(ptr));
    loaded[1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
    loaded[2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
  }

  for (int p = part; p < kb; p += Parts) {
    uint32_t values[4][4];
    decode_fp16_fragments_4(loaded, base_x4, escapes, values);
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
  if (threadIdx.x < 4) {
    const int col = threadIdx.x;
    float sum = partial[0][col];
#pragma unroll
    for (int w = 1; w < Warps; ++w) sum += partial[w][col];
    const int n = (blockIdx.x / 4) * 16 + (blockIdx.x & 3) * 2 + (col & 1) + (col >> 1) * 8;
    if (bias != nullptr) sum += __half2float(bias[n]);
    output[n] = __float2half_rn(sum);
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

template <int Warps, int MGroups>
__global__ void __launch_bounds__(Warps * 32) small_m_mma_sm75(
    const __half* __restrict__ x, int64_t ldx, int m,
    const uint8_t* __restrict__ weights, const uint4* __restrict__ escapes,
    uint32_t base_x4, int kb, const __half* __restrict__ bias,
    __half* __restrict__ y, int64_t ldy) {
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
        y[static_cast<size_t>(mg * 8 + lt) * ldy + n] = __float2half_rn(sum);
      }
    }
    if constexpr (MGroups > 1) __syncthreads();
  }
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
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  decode_fp16_kernel<<<total_sa, 32, 0, stream>>>(
      packed.data_ptr<uint8_t>(), reinterpret_cast<const uint4*>(escapes.data_ptr<int16_t>()),
      exp_base_x4(static_cast<uint32_t>(exp_base)), static_cast<int>(row_offset / 16),
      static_cast<int>(K), reinterpret_cast<uint16_t*>(out.data_ptr<at::Half>()));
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
    int64_t rows_per_cta, int64_t warps) {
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
  } else {
    const int grid = static_cast<int>(N / 4);
    switch (warps) {
      case 1: gemv_four_rows_sm75<1><<<grid, 32, 0, stream>>>(xp, wp, ep, bx4, kb, bp, yp); break;
      case 2: gemv_four_rows_sm75<2><<<grid, 64, 0, stream>>>(xp, wp, ep, bx4, kb, bp, yp); break;
      case 4: gemv_four_rows_sm75<4><<<grid, 128, 0, stream>>>(xp, wp, ep, bx4, kb, bp, yp); break;
      case 8: gemv_four_rows_sm75<8><<<grid, 256, 0, stream>>>(xp, wp, ep, bx4, kb, bp, yp); break;
      default: TORCH_CHECK(false, "Unsupported warps for 4-row GEMV");
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void small_m_mma_sm75_launch(
    torch::Tensor x, torch::Tensor packed, torch::Tensor escapes, int64_t exp_base,
    int64_t N, int64_t K, c10::optional<torch::Tensor> bias, torch::Tensor y,
    int64_t warps, int64_t split_k, c10::optional<torch::Tensor> workspace,
    c10::optional<torch::Tensor> tile_done) {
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

#define DISPATCH_MMA(W, MG)                                                                            \
  if (split_k <= 1) {                                                                                  \
    small_m_mma_sm75<W, MG><<<grid_n, W * 32, 0, stream>>>(xp, ldx, m, wp, ep, bx4, kb, bp, yp, ldy); \
  } else if (split_k == 2) {                                                                           \
    small_m_mma_1k_splitk_sm75<W, MG, 2><<<dim3(grid_n, 2), W * 32, 0, stream>>>(                      \
        xp, ldx, m, wp, ep, bx4, kb, bp, yp, ldy, ws, td);                                             \
  } else {                                                                                             \
    small_m_mma_1k_splitk_sm75<W, MG, 4><<<dim3(grid_n, 4), W * 32, 0, stream>>>(                      \
        xp, ldx, m, wp, ep, bx4, kb, bp, yp, ldy, ws, td);                                             \
  }

  if (m <= 8) {
    switch (warps) {
      case 2: DISPATCH_MMA(2, 1); break;
      case 4: DISPATCH_MMA(4, 1); break;
      case 8: DISPATCH_MMA(8, 1); break;
      default: TORCH_CHECK(false, "Unsupported warps");
    }
  } else if (m <= 16) {
    switch (warps) {
      case 2: DISPATCH_MMA(2, 2); break;
      case 4: DISPATCH_MMA(4, 2); break;
      case 8: DISPATCH_MMA(8, 2); break;
      default: TORCH_CHECK(false, "Unsupported warps");
    }
  } else if (m <= 32) {
    switch (warps) {
      case 2: DISPATCH_MMA(2, 4); break;
      case 4: DISPATCH_MMA(4, 4); break;
      case 8: DISPATCH_MMA(8, 4); break;
      default: TORCH_CHECK(false, "Unsupported warps");
    }
  } else {
    TORCH_CHECK(false, "small_m_mma_sm75 supports M <= 32");
  }
#undef DISPATCH_MMA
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
    loaded[0] = __ldg(reinterpret_cast<const uint4*>(ptr));
    loaded[1] = __ldg(reinterpret_cast<const uint4*>(ptr + kPlaneBytes));
    loaded[2] = __ldg(reinterpret_cast<const uint4*>(ptr + 2 * kPlaneBytes));
  }

  for (int p = part; p < kb; p += Parts) {
    uint32_t values[4][4];
    decode_fp16_fragments_4(loaded, base_x4, escapes, values);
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

}  // namespace nf12_sm75

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("encode_fp16", &nf12_sm75::encode_fp16, "Bit-exact FP16-NF12 GPU encoder");
  m.def("decode_fp16", &nf12_sm75::decode_fp16, "Bit-exact FP16-NF12 GPU decoder");
  m.def("decode_fp16_into", &nf12_sm75::decode_fp16_into, "Bit-exact FP16-NF12 slice decoder into scratch");
  m.def("gemv_sm75", &nf12_sm75::gemv_sm75_launch, "SM75 FP16-NF12 M=1 GEMV");
  m.def("small_m_mma_sm75", &nf12_sm75::small_m_mma_sm75_launch, "SM75 FP16-NF12 M=2..32 Tensor Core 1-kernel MMA");
  m.def("nf12_hc_down_silu", &nf12_sm75::nf12_hc_down_silu_launch, "SM75 FP16-NF12 Fused HC Down + SiLU + Inject");
  m.def("nf12_hc_up_gate_mix", &nf12_sm75::nf12_hc_up_gate_mix_launch, "SM75 FP16-NF12 Fused HC Up + Gate Mix");
}
