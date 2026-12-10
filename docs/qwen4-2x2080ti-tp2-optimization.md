# Qwen4-35B-A3B-NVFP4 Dual RTX 2080 Ti 22GB Deep Lossless Optimization Notes

English | [简体中文](qwen4-2x2080ti-tp2-optimization.zh-CN.md)

Built on upstream [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive) (synced to `v0.3.5-post4`) and [vLLM](https://github.com/vllm-project/vllm) (`v0.34.0`), integrating `@cghgoe`'s [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292) (`933d945a`). All 8 custom SM75 CUDA extensions compile via `docker/sm75/qwen4/build-sm75.py` with `-O3` and strictly NO `--use_fast_math`, preserving exact IEEE-754 arithmetic and FP32 accumulation. Upstream licenses and attribution are preserved.

## 1. Hardware & Comparison Baseline

- Hardware: `2x RTX 2080 Ti 22GB` (SM75, NVLink NV2, TP2, `250 W` power limit locked), `AMD EPYC 7302 16-Core`, `31.17 GiB` RAM.
- Checkpoints: `RadixArk/Qwen4-35B-A3B-NVFP4` (including 19.1 GiB PLE table) + `RadixArk/Qwen4-35B-A3B-Dflash2`, FP8 KV, DFlash2 `K=7`.
- Upstream baseline: Unmodified `weicj/vLLM-2080Ti-Definitive v0.3.5-post4` using upstream's `2x2080Ti 4x262K` defaults (`VLLM_SM75_PREFER_HUMMING=1`, `BLNHC`, `MAX_BATCHED_TOKENS=4096`, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32`) with identical PLE PageCache warming.
- Latest build (`v0.3.5-post4-opt3`): Immutable overlay built directly on `v0.3.5-post4` via `docker/sm75/Dockerfile.qwen4-tp2-overlay`, using `MOE_BACKEND=marlin` (enabling `sm75_nvfp4_moe_ext`), `NF12 all_dense + HC=1`, `147k` pruned draft head, and all Phase 1/2/3 lossless kernels.

## 2. Upstream `v0.3.5-post4` vs Latest `v0.3.5-post4-opt3` Benchmarks

### 2.1 DFlash2 Speculative Decoding (`T=8`, `K=7`)

| Workload | Upstream `v0.3.5-post4` (PP / TG / Step / AL) | Latest `v0.3.5-post4-opt3` (PP / TG / Step / AL) | Decode Gain |
| --- | ---: | ---: | ---: |
| Synthetic 4K / 128 | `6247.3` / `414.19` / `19.16 ms` / `8.00` | `6537.5` / `635.17` / `12.49 ms` / `8.00` | `+53.4%` |
| Synthetic 32K / 512 | `5450.5` / `414.08` / `19.28 ms` / `8.00` | `5905.1` / `646.28` / `12.35 ms` / `8.00` | `+56.1%` |
| Real Coding 4K / 512 | `5550.0` / `226.93` / `19.41 ms` / `4.47` | `5593.1` / `378.77` / `12.85 ms` / `4.91` | `+66.9%` |
| Real Coding 32K / 512 | `5326.8` / `228.68` / `19.77 ms` / `4.52` | `5755.3` / `351.78` / `12.74 ms` / `4.49` | `+53.8%` |
| Chinese Tech 4K / 512 | `5759.3` / `144.66` / `19.20 ms` / `2.79` | `5673.3` / `200.93` / `12.59 ms` / `2.55` * | `+38.9%` |
| Concurrent B=4 Coding (4K / 256) | `5360.3` / `264.27` / `67.10 ms` / `4.44` | `5764.7` / `455.59` / `38.75 ms` / `4.42` | `+72.4%` |
| Available KV Pool | `6.40 GiB / 841,791 tokens` (`3.21x` @ 262K) | `5.31 GiB / 685,730 tokens` (`2.62x` @ 262K) | `-1.09 GiB` |

`*` Per-step latency fell from `19.20 ms` to `12.59 ms` (`-34.4%`); natural greedy near-tie branching yielded `AL=2.55` in this run (an identical-kernel run at `AL=2.81` measured `223.98 tok/s` at `12.54 ms/step`).

### 2.2 Pure Target Decode without Draft (`T=1`, `SPEC_METHOD=none`)

| Workload | Upstream `v0.3.5-post4` (PP / TG / Latency) | Latest `v0.3.5-post4-opt3` (PP / TG / Latency) | Decode Gain |
| --- | ---: | ---: | ---: |
| Short (256 / 512) | `-` / `88.97` / `11.24 ms` | `-` / `151.21` / `6.61 ms` | `+70.0%` |
| Synthetic 4K / 512 | `6123.6` / `86.59` / `11.55 ms` | `6474.9` / `148.49` / `6.73 ms` | `+71.5%` |
| Real Coding 4K / 512 | `3064.6` ** / `86.09` / `11.62 ms` | `5445.2` / `147.04` / `6.80 ms` | `+70.8%` |
| Real Coding 32K / 512 | `5239.9` / `85.22` / `11.73 ms` | `5698.3` / `145.82` / `6.86 ms` | `+71.1%` |
| Chinese Tech 4K / 512 | `5744.1` / `86.06` / `11.62 ms` | `5479.1` / `146.70` / `6.82 ms` | `+70.5%` |
| Concurrent B=4 (4K / 256) | `5565.3` / `216.48` (`54.1`/req) | `5970.0` / `323.77` (`80.9`/req) | `+49.6%` |
| Available KV Pool | `7.48 GiB / 1,251,832 tokens` (`4.78x` @ 262K) | `6.46 GiB / 1,080,869 tokens` (`4.12x` @ 262K) | `-1.02 GiB` |

`**` Upstream's default `MAX_BATCHED_TOKENS=4096` split the 4,119-token coding prompt into 2 chunks plus cold chat-4K Triton JIT.

### 2.3 KL Audit & Functional Acceptance (Directly vs Upstream `v0.3.5-post4`)

| Comparison Pair | `kl_en` (match / `step0_kl` / prefix `mean_kl`) | `kl_code` (match / `step0_kl` / `mean_kl`) | `kl_zh` (match / `step0_kl` / `mean_kl`) |
| --- | --- | --- | --- |
| Latest `T=8` vs Upstream `v0.3.5-post4 T=8` | `6/16` / `1.66e-2` / `6.44e-3` | `16/16` / `1.13e-6` / `1.45e-4` | `16/16` / `4.58e-3` / `3.34e-3` |
| Latest `T=1` vs Upstream `v0.3.5-post4 T=1` | `6/16` / `6.35e-3` / `6.84e-3` | `16/16` / `7.07e-7` / `4.75e-5` | `16/16` / `1.49e-2` / `4.53e-3` |
| Latest `T=8` vs Latest `T=1` (speculative equiv) | `7/16` / `0.00e+0` / `8.11e-4` | `16/16` / `1.59e-6` / `3.36e-4` | `16/16` / `0.00e+0` / `1.10e-4` |
| Upstream `T=8` vs Upstream `T=1` (reference) | `7/16` / `2.23e-3` / `4.74e-3` | `16/16` / `3.23e-7` / `2.71e-4` | `16/16` / `5.12e-3` / `1.97e-3` |

Functional acceptance on immutable `v0.3.5-post4-opt3`:
- Thinking mode (`enable_thinking=True`, `reasoning-parser qwen4`): PASS (`reasoning_chars=106`, exact answer `86.25`).
- Tool calling (`tool-call-parser qwen4`): PASS (`query_gpu_telemetry({"host": "gpu-node-02", "device_index": 2})`).
- True >64K needle-in-a-haystack (`66,752` prompt tokens): PASS (`TITAN-9472-COBALT` in `12.29 s`, ~`5431.8 tok/s` end-to-end).

### 2.4 Steady-State CUPTI Profile (`v0.3.5-post4-opt3`)

- `T=1` no-draft: `6.61 ms/tok` end-to-end vs `6.559 ms` GPU active time — host/Python overhead is only **`0.05 ms` (0.8%)**.
- `T=8` DFlash2: `12.35–12.49 ms/step` end-to-end vs `12.35–12.45 ms` GPU span — host overhead is **`~0.14 ms` (1.1%)**; 30-layer GDN takes `0.544 ms` (98% HBM ceiling) and `lm_head` hits 93% of physical ceiling.

## 3. Core Lossless Optimizations (Phases 1 + 2 + 3)

1. **TP2 Pipelined-Overlap NF12 HyperConnection (`nf12_sm75.cu`, `sm75_ipc_ops.cu`, `hyperconnection.py`, `model.py`)**: Splits 80-layer HC projections (`up_warps=4`) and overlaps TP2 P2P exchange via in-band `-0.0` NVLink IPC (0-ULP, toggleable via `VLLM_SM75_HC_TP2=0`).
2. **Zero-Spill Native SM75 CUDA GDN Decode + Fused Gated RMSNorm (`sm75_gdn_decode.cu`, `qwen_gdn_linear_attn.py`)**: Lean Turing recurrent linear-attention kernel (`cfg=2` = `2x4=8 CS`, zero register spills, `lane==0` scalar gating, hoisted SMEM atomics, strided hybrid KV `ssm_state.stride(1)==16384` support, FP16/FP32 `norm_w`), fusing Gated RMSNorm at `T=1` and using parallel RMSNorm at `T>1` (toggleable via `VLLM_SM75_GDN_CUDA=0`).
3. **Native SM75 NVFP4 MoE + Multi-Stream Shared/MoE Overlap + Single-Stream Router Fusion (`sm75_nvfp4_moe.cu`, `nf12_sm75.cu`, `marlin_moe.py`, `moe_runner.py`, `qwen2_moe.py`)**:
   - In-place `mma.sync.aligned.m16n8k8` over Marlin-repacked NVFP4 weights and `S0E5M3` scales (`2.24x` over Marlin at `M=1`, `1.28x` at `M=8`, zero extra weight VRAM);
   - Single-stream `M=1` fused `nf12_router_shared_gate_up_m1` (0-ULP, `-0.174 ms/40L`);
   - `M=2..4` 1-barrier SMEM Router `nf12_router_topk_softmax_1bar_256_k8`;
   - `2 <= M <= 8` multi-stream Shared+MoE overlap, inline router grouping, and fused residual add in the MoE epilogue (`M=1` stays single-stream to avoid event sync latency).
4. **0-ULP `FP16-NF12` Weight Compression + Coalesced Prefill Decoder (`nf12_sm75.cu`, `nf12_linear.py`)**: Bit-exact fixed 12-bit super-atoms + compact escape table (`0.43%–1.82%` escapes, `75.4%–76.8%` size, 100% bit-exact reversible), branchless register decode straight into `M=1` GEMV and `mma.sync.m16n8k8` (`711 GB/s` effective FP16 bandwidth on `lm_head`, exceeding 2080 Ti's `616 GB/s` physical peak), per-stream `_NF12_SCRATCH` isolation, and 4-warp coalesced 128B `uint4` SMEM prefill decoder (`446.3 GB/s`).
5. **Fused `qsa_prepare`, SM75 `num_splits=16` Tuning & Padding-Only Zeroing (`qsa_prepare.py`, `qsa.py`, `ops/qsa.py`, `qsa_indexer.py`)**: Exact IEEE-754 RNE software FP32->FP8 E4M3FN (`0 / 65,536` mismatches) collapsing 150+ launches into 10 Triton kernels; `num_splits=16` for `3 <= base_programs <= 24` (4x lower FP32 partial HBM traffic, `-0.093 ms/10L` at `T=8`) and conditional `output[num_tokens:].zero_()`.
6. **TP2 NVLink IPC Fused Comm Suite + Zero-Sync Async PLE (`sm75_ipc_ops.cu`, `sm75_async_ple.cu`, `ple_mmap_gather.cpp`)**: Single-kernel NVLink IPC fused `AllReduce + HC Combine + GroupedGemmaRMSNorm`, direct P2P 2D AllGather, 1-kernel TP2 `topk1`, 1-kernel DFlash2 scale-sync (`2.58 us/call`); GPU-enqueued pinned-memory PLE ring buffer with 262,144-slot lock-free cache and multi-miss prefetch for 32 GiB hosts.
7. **SM75 Fused FP16 HC v3, GDN Strided Zero-Copy & 2-Kernel Greedy Rejection (`sm75_hc.cu`, `sm75_moe_ops.cu`, `fused_sigmoid_gating.py`, `rejection_sampler.py`)**: FP32-accumulated HC v3, zero-copy GDN eliminating 60 copy launches, `is_padding`-aware deterministic MoE `topk+align`, 2-kernel greedy rejection, and PR #292 WMMA QSA decode in CUDA graphs.

## 4. Reverted or Disabled Ablations

- **Track 3 Aggressive Double-Buffered `sm75_nvfp4_moe` Variant**: Exceeded Turing register sweet spot and regressed decode latency; reverted cleanly.
- **`nf12_hc_up_gate_mix_mma_k256_fast`**: Slower than the original 4-warp HC MMA kernel; reverted.
- **Prefill `N/2` 2-Stream Overlap (`nf12_linear.py`)**: Added 160 CUDA events and 80 cuBLAS splits, hurting `dflash2` prefill by `50–200 tok/s`; reverted in favor of the single-shot coalesced 128B `uint4` SMEM decode kernel.
- **GPU Suffix Skip Mode (`skip`)**: Requires `.item()` host sync and breaks CUDA Graph capture on SM75 (`+1.30 ms/step`); reverted. Zero-sync `blend` mode remains opt-in (`VLLM_SM75_HYBRID_SUFFIX_MODE=blend`, default `off`).
- **`SPEC_TOKENS=5 / 9 / 11`**: `K=5` hurts single-stream workloads; `K=9 / 11` exceeds `DFlash2 block_size=8`. Kept default `K=7`.
- **ZipServ Variable-Length Bitstream vs NF12**: Saves only ~`0.75 bit/weight` theoretically while adding shared-memory prefix sums and branching unsuitable for SM75 register-to-MMA feeding.
- **Earlier Reverts**: `engram cpu_offload=true`, `GDN_WARPS=4/2`, `VLLM_MARLIN_USE_ATOMIC_ADD=1`, `KV_CACHE_LAYOUT=BLNHC`, `DRAFT_ATTN_BACKEND=FLASHINFER`, `MAX_BATCHED_TOKENS=16384`.
