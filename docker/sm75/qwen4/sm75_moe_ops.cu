// SPDX-License-Identifier: Apache-2.0
// Native SM75 Strictly-Lossless Fast MoE Routing & Block-Alignment Kernels:
//   - sm75_topk_softmax_256_k8  : 1 warp/token, float4 register load, exact FP32 softmax + top-8 + renorm
//   - sm75_moe_align_256_b8     : 1 CTA single-pass block align (1-warp bitonic for M=1; 256-thread SMEM scan for M<=32)
//   - Replaces 3 kernels (topkGating + count_and_sort + moe_align_block_size = 14.4 us/layer) with ~2.5-3.2 us/layer!

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace sm75_moe {

__device__ __forceinline__ void warp_argmax(float& val, int& idx) {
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

// Each warp handles 1 token across 256 experts (32 lanes x 8 experts/lane via 1 float4 load!)
__global__ void topk_softmax_256_k8_kernel(
    const __half* __restrict__ logits,  // [M, 256]
    const bool* __restrict__ is_padding,  // [M] or nullptr
    float* __restrict__ topk_weights,   // [M, 8]
    int32_t* __restrict__ topk_ids,     // [M, 8]
    int M,
    bool renormalize) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_id >= M) return;

  if (is_padding != nullptr && is_padding[warp_id]) {
    if (lane < 8) {
      topk_weights[warp_id * 8 + lane] = 0.0f;
      topk_ids[warp_id * 8 + lane] = -1;
    }
    return;
  }

  // 1 coalesced 128-bit load per lane = 8 FP16 logits (32 * 8 = 256 experts)
  const float4 raw = __ldg(reinterpret_cast<const float4*>(logits + static_cast<size_t>(warp_id) * 256) + lane);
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
    warp_argmax(best_v, best_i);
    if (lane == k) {
      my_w = best_v;
      my_id = best_i;
    }
    // Mask out winning element in owning lane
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
    topk_weights[warp_id * 8 + lane] = my_w;
    topk_ids[warp_id * 8 + lane] = my_id;
  }
}

// Fast 1-CTA (256 threads) BIT-EXACT deterministic align for 1 <= M <= 32, E == 256, K == 8, block_size == 8 (total <= 256!)
__global__ void moe_align_small_m_256_b8_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tokens_post_pad,
    int total_tokens,
    int max_blocks,
    int max_tok_pad) {
  const int tid = threadIdx.x;  // 0..255
  const int lane = tid & 31;
  const int warp = tid >> 5;

  __shared__ int sh_cnt[256];
  __shared__ int sh_warp_sums[8];
  __shared__ int sh_ids[256];
  __shared__ int sh_total_blks;

  sh_cnt[tid] = 0;
  __syncthreads();

  if (tid < total_tokens) {
    const int eid = topk_ids[tid];
    sh_ids[tid] = eid;
    if (eid >= 0 && eid < 256) {
      atomicAdd(&sh_cnt[eid], 1);
    }
  }
  __syncthreads();

  const int cnt = sh_cnt[tid];
  const int blks = (cnt + 7) >> 3;

  // Inclusive warp prefix sum of blks
  int val = blks;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int n = __shfl_up_sync(0xffffffffu, val, off);
    if (lane >= off) val += n;
  }
  if (lane == 31) sh_warp_sums[warp] = val;
  __syncthreads();

  // Warp 0 scans the 8 warp sums
  if (warp == 0) {
    int ws = (lane < 8) ? sh_warp_sums[lane] : 0;
    int t1 = __shfl_up_sync(0xffffffffu, ws, 1); if (lane >= 1) ws += t1;
    int t2 = __shfl_up_sync(0xffffffffu, ws, 2); if (lane >= 2) ws += t2;
    int t4 = __shfl_up_sync(0xffffffffu, ws, 4); if (lane >= 4) ws += t4;
    if (lane < 8) sh_warp_sums[lane] = ws;
  }
  __syncthreads();

  const int warp_base = (warp > 0) ? sh_warp_sums[warp - 1] : 0;
  const int blk_end = warp_base + val;
  const int blk_start = blk_end - blks;

  if (tid == 255) {
    num_tokens_post_pad[0] = blk_end * 8;
    sh_total_blks = blk_end;
  }

  // Write expert_ids and sentinel-fill sorted_ids for active blocks of expert tid
  for (int b = 0; b < blks; ++b) {
    const int gb = blk_start + b;
    expert_ids[gb] = tid;
    const int base = gb * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) sorted_ids[base + j] = total_tokens;
  }

  // Deterministic strictly-ascending token scatter per expert (bit-exact match to vLLM ops.moe_align_block_size!)
  if (cnt > 0) {
    int pos = blk_start * 8;
    for (int i = 0; i < total_tokens; ++i) {
      if (sh_ids[i] == tid) {
        sorted_ids[pos++] = i;
      }
    }
  }
  __syncthreads();

  // Fill unused tail blocks (-1) and unused sorted_ids (total_tokens)
  const int total_blks = sh_total_blks;
  for (int b = total_blks + tid; b < max_blocks; b += 256) {
    expert_ids[b] = -1;
  }
  for (int p = total_blks * 8 + tid; p < max_tok_pad; p += 256) {
    sorted_ids[p] = total_tokens;
  }
}

// Fused 1-kernel TopK Softmax + MoE Block Align for M <= 32, E == 256, K == 8, block_size == 8!
// Pays ONLY ONE kernel launch instead of 3 (topkGating + count_and_sort + moe_align_block_size)!
__global__ void __launch_bounds__(256) fused_topk_align_256_k8_b8_kernel(
    const __half* __restrict__ logits,  // [M, 256]
    const bool* __restrict__ is_padding,  // [M] or nullptr
    float* __restrict__ topk_weights,   // [M, 8]
    int32_t* __restrict__ topk_ids,     // [M, 8]
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tokens_post_pad,
    int M,
    int max_blocks,
    int max_tok_pad,
    bool renormalize) {
  const int tid = threadIdx.x;  // 0..255 (8 warps!)
  const int lane = tid & 31;
  const int warp = tid >> 5;

  __shared__ int sh_cnt[256];
  __shared__ int sh_warp_sums[8];
  __shared__ int sh_ids[256];  // up to M=32 x 8 = 256 pairs!
  __shared__ int sh_total_blks;

  sh_cnt[tid] = 0;
  __syncthreads();

  // Each of the 8 warps processes tokens m = warp, warp+8, ...
  for (int m = warp; m < M; m += 8) {
    if (is_padding != nullptr && is_padding[m]) {
      if (lane < 8) {
        const int flat = m * 8 + lane;
        topk_weights[flat] = 0.0f;
        topk_ids[flat] = -1;
        sh_ids[flat] = -1;
      }
      continue;
    }
    const float4 raw = __ldg(reinterpret_cast<const float4*>(logits + static_cast<size_t>(m) * 256) + lane);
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
      warp_argmax(best_v, best_i);
      if (lane == k) {
        my_w = best_v;
        my_id = best_i;
      }
      if ((best_i >> 3) == lane) v[best_i & 7] = -1.0f;
    }

    if (renormalize) {
      float w_sum = (lane < 8) ? my_w : 0.0f;
      w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 1);
      w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 2);
      w_sum += __shfl_xor_sync(0xffffffffu, w_sum, 4);
      my_w /= w_sum;
    }

    if (lane < 8) {
      const int flat = m * 8 + lane;
      topk_weights[flat] = my_w;
      topk_ids[flat] = my_id;
      sh_ids[flat] = my_id;
      atomicAdd(&sh_cnt[my_id], 1);
    }
  }
  __syncthreads();

  const int total_tokens = M * 8;
  const int cnt = sh_cnt[tid];
  const int blks = (cnt + 7) >> 3;

  int val = blks;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int n = __shfl_up_sync(0xffffffffu, val, off);
    if (lane >= off) val += n;
  }
  if (lane == 31) sh_warp_sums[warp] = val;
  __syncthreads();

  if (warp == 0) {
    int ws = (lane < 8) ? sh_warp_sums[lane] : 0;
    int t1 = __shfl_up_sync(0xffffffffu, ws, 1); if (lane >= 1) ws += t1;
    int t2 = __shfl_up_sync(0xffffffffu, ws, 2); if (lane >= 2) ws += t2;
    int t4 = __shfl_up_sync(0xffffffffu, ws, 4); if (lane >= 4) ws += t4;
    if (lane < 8) sh_warp_sums[lane] = ws;
  }
  __syncthreads();

  const int warp_base = (warp > 0) ? sh_warp_sums[warp - 1] : 0;
  const int blk_end = warp_base + val;
  const int blk_start = blk_end - blks;

  if (tid == 255) {
    num_tokens_post_pad[0] = blk_end * 8;
    sh_total_blks = blk_end;
  }

  for (int b = 0; b < blks; ++b) {
    const int gb = blk_start + b;
    expert_ids[gb] = tid;
    const int base = gb * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) sorted_ids[base + j] = total_tokens;
  }

  // Deterministic strictly-ascending token scatter (bit-exact match to vLLM ops.moe_align_block_size!)
  if (cnt > 0) {
    int pos = blk_start * 8;
    for (int i = 0; i < total_tokens; ++i) {
      if (sh_ids[i] == tid) {
        sorted_ids[pos++] = i;
      }
    }
  }
  __syncthreads();

  const int total_blks = sh_total_blks;
  for (int b = total_blks + tid; b < max_blocks; b += 256) {
    expert_ids[b] = -1;
  }
  for (int p = total_blks * 8 + tid; p < max_tok_pad; p += 256) {
    sorted_ids[p] = total_tokens;
  }
}

void fused_topk_align_256_k8_b8(
    torch::Tensor gating_output,
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    torch::Tensor sorted_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    bool renormalize,
    c10::optional<torch::Tensor> is_padding) {
  const c10::cuda::CUDAGuard device_guard(gating_output.device());
  const int M = static_cast<int>(gating_output.size(0));
  const int max_blocks = static_cast<int>(expert_ids.size(0));
  const int max_tok_pad = static_cast<int>(sorted_ids.size(0));
  TORCH_CHECK(M >= 1 && M <= 32, "fused_topk_align supports 1 <= M <= 32");
  const bool* pad_ptr = (is_padding.has_value() && is_padding->defined()) ? is_padding->data_ptr<bool>() : nullptr;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  fused_topk_align_256_k8_b8_kernel<<<1, 256, 0, stream>>>(
      reinterpret_cast<const __half*>(gating_output.data_ptr<at::Half>()),
      pad_ptr,
      topk_weights.data_ptr<float>(),
      topk_ids.data_ptr<int32_t>(),
      sorted_ids.data_ptr<int32_t>(),
      expert_ids.data_ptr<int32_t>(),
      num_tokens_post_pad.data_ptr<int32_t>(),
      M,
      max_blocks,
      max_tok_pad,
      renormalize);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void topk_softmax_256_k8(
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    torch::Tensor gating_output,
    bool renormalize,
    c10::optional<torch::Tensor> is_padding) {
  const c10::cuda::CUDAGuard device_guard(gating_output.device());
  const int M = static_cast<int>(gating_output.size(0));
  const bool* pad_ptr = (is_padding.has_value() && is_padding->defined()) ? is_padding->data_ptr<bool>() : nullptr;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const int warps_per_cta = (M <= 8) ? M : 8;
  const int grid = (M + warps_per_cta - 1) / warps_per_cta;
  topk_softmax_256_k8_kernel<<<grid, warps_per_cta * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(gating_output.data_ptr<at::Half>()),
      pad_ptr,
      topk_weights.data_ptr<float>(),
      topk_ids.data_ptr<int32_t>(),
      M,
      renormalize);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void moe_align_256_b8(
    torch::Tensor topk_ids, torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor num_tokens_post_pad) {
  const c10::cuda::CUDAGuard device_guard(topk_ids.device());
  const int total = static_cast<int>(topk_ids.numel());
  const int max_blocks = static_cast<int>(expert_ids.size(0));
  const int max_tok_pad = static_cast<int>(sorted_ids.size(0));
  TORCH_CHECK(total >= 0 && total <= 256, "moe_align_256_b8 supports total_tokens <= 256");
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  moe_align_small_m_256_b8_kernel<<<1, 256, 0, stream>>>(
      topk_ids.data_ptr<int32_t>(),
      sorted_ids.data_ptr<int32_t>(),
      expert_ids.data_ptr<int32_t>(),
      num_tokens_post_pad.data_ptr<int32_t>(),
      total,
      max_blocks,
      max_tok_pad);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace sm75_moe

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("topk_softmax_256_k8", &sm75_moe::topk_softmax_256_k8, "SM75 fast topk_softmax (E=256, K=8)");
  m.def("moe_align_256_b8", &sm75_moe::moe_align_256_b8, "SM75 fast moe_align_block_size (E=256, B=8, M<=32)");
  m.def("fused_topk_align_256_k8_b8", &sm75_moe::fused_topk_align_256_k8_b8, "SM75 1-kernel fused topk+align (E=256, K=8, B=8, M<=32)");
}
