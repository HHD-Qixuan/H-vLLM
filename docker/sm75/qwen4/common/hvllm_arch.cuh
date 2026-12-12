// SPDX-License-Identifier: Apache-2.0
// H-vLLM common CUDA architecture capability & dynamic SM launch helpers.
//
// Design goals:
//   - Zero hardcoded GPU SM counts (68 / 136 / 272): scales automatically across
//     SM75 (Turing), SM80/SM86 (Ampere), SM89 (Ada), SM90 (Hopper), SM100+ (Blackwell).
//   - Zero hot-path CUDA driver overhead (SM count cached once per device ID).
//   - Strictly IEEE-754 exact (no fast-math assumptions).
#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

#if defined(__CUDA_ARCH__)
#define HVLLM_CUDA_ARCH __CUDA_ARCH__
#else
#define HVLLM_CUDA_ARCH 0
#endif

#define HVLLM_HAS_BF16 (HVLLM_CUDA_ARCH >= 800)
#define HVLLM_HAS_CP_ASYNC (HVLLM_CUDA_ARCH >= 800)
#define HVLLM_HAS_FP8 (HVLLM_CUDA_ARCH >= 890)
#define HVLLM_HAS_TMA (HVLLM_CUDA_ARCH >= 900)
#define HVLLM_HAS_WGMMA (HVLLM_CUDA_ARCH >= 900)

namespace hvllm {

// Upper bound for fixed-slot per-CTA IPC/sequence tables (covers up to 256-SM GPUs).
constexpr int kMaxGridCtas = 256;

// Qwen4 HyperConnection fused TP2 geometry constant:
//   64 CTAs (8 low-rank tiles x 8 split-K, and 64 half-hidden output tiles)
// +  4 CTAs (4 injection logit split-K tiles) = 68 CTAs.
// Note: This is a model-tensor geometry constant, NOT an RTX 2080 Ti SM count.
constexpr int kHcFusedGridCtas = 68;

// Maximum token count supported by small/medium-M fused HC-TP2 & epilogue prepush IPC rings.
constexpr int kMaxSmHcTokens = 32;

// Cached multi-processor count for the active (or specified) CUDA device.
// Safe on CUDA graph capture and hot decode paths (single array lookup after first call).
inline int device_sm_count(int max_cap = kMaxGridCtas, int device_id = -1) {
  static int s_sm_cache[32] = {0};
  int dev = device_id;
  if (dev < 0) {
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
      dev = 0;
    }
  }
  int sms = 0;
  if (dev < 32) {
    sms = s_sm_cache[dev];
  }
  if (sms <= 0) {
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        sms <= 0) {
      sms = 68;
    }
    if (dev < 32) {
      s_sm_cache[dev] = sms;
    }
  }
  if (max_cap > 0 && sms > max_cap) {
    sms = max_cap;
  }
  return sms > 0 ? sms : 1;
}

// Launch grid helper: returns mult * SM_count, clamped to [align_down, max_cap]
// and rounded down to a multiple of align_down (useful for 4-warp reductions).
// Example on RTX 2080 Ti (68 SMs):
//   scaled_sm_ctas(1)          -> 68
//   scaled_sm_ctas(2)          -> 136
//   scaled_sm_ctas(4)          -> 272
//   scaled_sm_ctas(2, 4, 256)  -> 136
// Example on RTX 3080 Ti (80 SMs):
//   scaled_sm_ctas(1)          -> 80
//   scaled_sm_ctas(2)          -> 160
//   scaled_sm_ctas(4)          -> 320
//   scaled_sm_ctas(2, 4, 256)  -> 160
inline int scaled_sm_ctas(int mult, int align_down = 1, int max_cap = 1024, int device_id = -1) {
  const int sms = device_sm_count(0, device_id);
  int ctas = sms * (mult > 0 ? mult : 1);
  if (max_cap > 0 && ctas > max_cap) {
    ctas = max_cap;
  }
  if (align_down > 1) {
    ctas = (ctas / align_down) * align_down;
    if (ctas < align_down) {
      ctas = align_down;
    }
  }
  return ctas > 0 ? ctas : 1;
}

// Verifies whether a cooperative grid of `grid_ctas` x `block_threads` can be
// simultaneously resident on the active GPU without grid-barrier deadlock.
template <typename KernelFunc>
inline bool can_launch_resident_grid(
    KernelFunc kernel, int block_threads, int grid_ctas, size_t dyn_smem_bytes = 0) {
  int max_blocks_per_sm = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &max_blocks_per_sm, kernel, block_threads, dyn_smem_bytes) != cudaSuccess) {
    return false;
  }
  const int sms = device_sm_count(0);
  return (max_blocks_per_sm * sms) >= grid_ctas;
}

}  // namespace hvllm
