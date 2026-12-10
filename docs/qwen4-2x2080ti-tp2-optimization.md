# Qwen4-35B-A3B-NVFP4 Dual RTX 2080 Ti 22GB Deep Lossless Optimization Notes

English | [简体中文](qwen4-2x2080ti-tp2-optimization.zh-CN.md)

Built on upstream [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive) (synced to `v0.3.5-post4`) and [vLLM](https://github.com/vllm-project/vllm) (`v0.34.0`), integrating `@cghgoe`'s [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292) (`933d945a`). All 7 custom SM75 CUDA extensions compile via `docker/sm75/qwen4/build-sm75.py` with `-O3` and strictly NO `--use_fast_math`, preserving exact IEEE-754 arithmetic and FP32 accumulation. Upstream licenses and attribution are preserved.

## 1. Hardware & Comparison Baseline

- Hardware: `2x RTX 2080 Ti 22GB` (SM75, NVLink NV2, TP2, `250 W` power limit locked), `AMD EPYC 7302 16-Core`, `31.17 GiB` RAM.
- Checkpoints: `RadixArk/Qwen4-35B-A3B-NVFP4` (including 19.1 GiB PLE table) + `RadixArk/Qwen4-35B-A3B-Dflash2`, FP8 KV, DFlash2 `K=7`.
- Upstream baseline: Unmodified `weicj/vLLM-2080Ti-Definitive v0.3.5-post4` using upstream's `2x2080Ti 4x262K` defaults (`VLLM_SM75_PREFER_HUMMING=1`, `BLNHC`, `MAX_BATCHED_TOKENS=4096`, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32`) with identical PLE PageCache warming.
- Current optimized build: Immutable overlay built directly on `v0.3.5-post4` via `docker/sm75/Dockerfile.qwen4-tp2-overlay`, using `MOE_BACKEND=marlin` (enabling `sm75_nvfp4_moe_ext`), `NF12 all_dense + HC=1`, `147k` pruned draft head, and all Phase 1/2 lossless kernels.

## 2. Upstream `v0.3.5-post4` vs Current Optimized Benchmarks

### 2.1 DFlash2 Speculative Decoding (`T=8`, `K=7`)

| Workload | Upstream `v0.3.5-post4` (PP / TG / Step / AL) | Current Optimized (PP / TG / Step / AL) | Decode Gain |
| --- | ---: | ---: | ---: |
| Synthetic 4K / 128 | `6247.3` / `414.19` / `19.16 ms` / `8.00` | `6409.6` / `607.89` / `13.06 ms` / `8.00` | `+46.8%` |
| Synthetic 32K / 512 | `5450.5` / `414.08` / `19.28 ms` / `8.00` | `5893.2` / `617.07` / `12.94 ms` / `8.00` | `+49.0%` |
| Real Coding 4K / 512 | `5550.0` / `226.93` / `19.41 ms` / `4.47` | `5420.8` / `346.38` / `13.41 ms` / `4.67` | `+52.6%` |
| Real Coding 32K / 512 | `5326.8` / `228.68` / `19.77 ms` / `4.52` | `5785.3` / `322.36` / `13.32 ms` / `4.32` * | `+41.0%` |
| Chinese Tech 4K / 512 | `5759.3` / `144.66` / `19.20 ms` / `2.79` | `5579.5` / `212.70` / `13.20 ms` / `2.81` | `+47.0%` |
| Concurrent B=4 Coding (4K / 256) | `5360.3` / `264.27` / `67.10 ms` / `4.44` | `5800.6` / `462.99` / `39.67 ms` / `4.60` | `+75.2%` |
| Available KV Pool | `6.40 GiB / 841,791 tokens` (`3.21x` @ 262K) | `5.34 GiB / 685,730 tokens` (`2.62x` @ 262K) | `-1.06 GiB` |

`*` Measured during a concurrent 42 GB disk download that reduced PLE PageCache residency to 66.2%; dedicated-RAM full-warm residency reached `349.23 tok/s` (`13.30 ms/step`).

### 2.2 Pure Target Decode without Draft (`T=1`, `SPEC_METHOD=none`)

| Workload | Upstream `v0.3.5-post4` (PP / TG / Latency) | Current Optimized (PP / TG / Latency) | Decode Gain |
| --- | ---: | ---: | ---: |
| Short (256 / 512) | `-` / `88.97` / `11.24 ms` | `-` / `139.54` / `7.17 ms` | `+56.8%` |
| Synthetic 4K / 512 | `6123.6` / `86.59` / `11.55 ms` | `6251.1` / `137.21` / `7.29 ms` | `+58.5%` |
| Real Coding 4K / 512 | `3064.6` ** / `86.09` / `11.62 ms` | `5476.3` / `135.73` / `7.37 ms` | `+57.7%` |
| Real Coding 32K / 512 | `5239.9` / `85.22` / `11.73 ms` | `5668.0` / `135.03` / `7.41 ms` | `+58.4%` |
| Chinese Tech 4K / 512 | `5744.1` / `86.06` / `11.62 ms` | `5562.5` / `136.01` / `7.35 ms` | `+58.0%` |
| Concurrent B=4 (4K / 256) | `5565.3` / `216.48` (`54.1`/req) | `5929.0` / `316.30` (`79.1`/req) | `+46.1%` |
| Available KV Pool | `7.48 GiB / 1,251,832 tokens` (`4.78x` @ 262K) | `6.48 GiB / 1,084,668 tokens` (`4.14x` @ 262K) | `-1.00 GiB` |

`**` Upstream's default `MAX_BATCHED_TOKENS=4096` split the 4,119-token coding prompt into 2 chunks plus cold chat-4K Triton JIT.

### 2.3 KL Audit & Functional Acceptance (Directly vs Upstream `v0.3.5-post4`)

| Comparison Pair | `kl_en` (match / `step0_kl` / `agree_mean_kl`) | `kl_code` (match / `step0_kl` / `agree_mean_kl`) | `kl_zh` (match / `step0_kl` / `agree_mean_kl`) |
| --- | --- | --- | --- |
| Current `T=8` vs Upstream `v0.3.5-post4 T=8` | `16/16` / `1.38e-2` / `7.90e-3` | `16/16` / `4.90e-6` / `1.90e-4` | `16/16` / `9.55e-4` / `2.92e-3` |
| Current `T=1` vs Upstream `v0.3.5-post4 T=1` | `7/16` / `4.58e-3` / `7.98e-3` | `16/16` / `4.05e-7` / `8.80e-5` | `16/16` / `5.67e-3` / `3.07e-3` |
| Current `T=8` vs Current `T=1` (speculative equiv) | `16/16` / `0.00e+0` / `3.94e-3` | `16/16` / `2.50e-6` / `2.45e-4` | `16/16` / `0.00e+0` / `1.54e-3` |
| Upstream `T=8` vs Upstream `T=1` (reference) | `7/16` / `2.45e-3` / `4.30e-3` | `16/16` / `3.24e-7` / `2.57e-4` | `16/16` / `5.63e-3` / `1.88e-3` |

Functional acceptance on immutable `v0.3.5-post4-phase2`:
- Thinking mode (`enable_thinking=True`, `reasoning-parser qwen4`): PASS (`reasoning_chars=106`, exact answer `86.25`).
- Tool calling (`tool-call-parser qwen4`): PASS (`query_gpu_telemetry({"host": "gpu-node-02", "device_index": 2})`).
- True >64K needle-in-a-haystack (`66,752` prompt tokens): PASS (`TITAN-9472-COBALT` in `11.93 s`, ~`5595.1 tok/s` end-to-end).

## 3. Core Lossless Optimizations

1. **Native SM75 Warp-Specialized Tensor-Core NVFP4 MoE (`sm75_nvfp4_moe.cu`, `marlin_moe.py`, `moe_runner.py`)**: Reads Marlin-repacked NVFP4 weights and `S0E5M3` scales in-place via `mma.sync.aligned.m16n8k8` (`2.24x` over Marlin at `M=1`, `1.28x` at `M=8`, zero extra weight VRAM).
2. **0-ULP `FP16-NF12` Weight Compression + Fused Router/Shared Expert + Coalesced Prefill Decoder (`nf12_sm75.cu`, `nf12_linear.py`, `gate_linear.py`, `qwen2_moe.py`)**:
   - Fixed 12-bit super-atoms + compact escape table (`0.43%–1.82%` escapes, `75.4%–76.8%` size, 100% bit-exact reversible), branchless register decode straight into `M=1` GEMV and `mma.sync.m16n8k8` (`711 GB/s` effective FP16 bandwidth on `lm_head`, exceeding 2080 Ti's `616 GB/s` physical peak);
   - NF12 1-kernel `Router+TopK(256, k=8)` and 2-kernel in-place `Shared Expert` (`nf12_gate_up_silu` + `nf12_down_scaled_add`);
   - Multi-stream race fix: keyed `_NF12_SCRATCH` by `(dev_idx, stream_id)` (keeping `_NF12_WS` per `dev_idx` for CUDA Graph compatibility) to eliminate concurrent writes between `GateLinear` (`default_stream`) and `shared_experts` (`aux_stream`) at `M > 32`;
   - 4-warp SMEM-staged (`smem[4][16][36]`) coalesced 128B `uint4` prefill decoder (`446.3 GB/s`, 0-ULP).
3. **SM75 FP16 Fused `qsa_prepare` with Exact Software FP8 E4M3FN (`qsa_prepare.py`, `qsa.py`, `qsa_indexer.py`)**: Exact IEEE-754 RNE saturating software FP32->FP8 E4M3FN (`0 / 65,536` mismatches) reducing 10-layer QSA prepare from `0.361 -> 0.026 ms` (`14.16x` @ `T=1`) and `0.445 -> 0.061 ms` (`7.30x` @ `T=8`).
4. **TP2 NVLink IPC Fused Comm Suite (`sm75_ipc_ops.cu`, `sm75_ipc_bridge.py`, `hyperconnection.py`, `dflash2_sm75.py`, `dflash2_pruned_vocab.py`)**: Single-kernel NVLink IPC fused `AllReduce + HC Combine + GroupedGemmaRMSNorm` (in-band `+0.0 -> -0.0` sentinel), direct P2P 2D AllGather, 1-kernel TP2 `topk1`, 1-kernel DFlash2 scale-sync (`2.58 us/call`), and folded `1/32` MLP scale in `_dflash2_grouped_conv_kernel`.
5. **Zero-Sync GPU-Triggered Async PLE Worker (`sm75_async_ple.cu`, `ple_mmap_gather.cpp`, `model_state.py`)**: GPU-enqueued pinned-memory ring buffer with 262,144-slot (`35.6 MB/worker`) lock-free cache, `num_miss >= 2` concurrent prefetch, and 1-kernel `_prepare_ngram_context`.
6. **SM75 Fused FP16 HC v3, GDN Strided Zero-Copy & 2-Kernel Greedy Rejection (`sm75_hc.cu`, `sm75_moe_ops.cu`, `fused_sigmoid_gating.py`, `qwen_gdn_linear_attn.py`, `rejection_sampler.py`)**: 81-layer FP32-accumulated HC v3 (4–16x closer to FP64 than FP16-accumulated cuBLAS), zero-VRAM GDN projection merge + strided gated RMSNorm + strided zero-copy eliminating 60 copy launches (0-ULP across `T=1..32`), `is_padding`-aware deterministic MoE `topk+align`, 2-kernel greedy rejection, and PR #292 WMMA QSA decode in CUDA graphs.
7. **Sync with Upstream `v0.3.5-post4`**: Synced Humming NVFP4 GEMM2 overflow fix and optional NVFP4 KV QSA compatibility layer; `tools/qwen4_2x2080ti_opt.env.example` keeps `MOE_BACKEND=marlin` by default because our native `sm75_nvfp4_moe_ext` outperforms upstream's Humming path on both decode and prefill on 2x RTX 2080 Ti.

## 4. Reverted or Disabled Ablations

- **`nf12_hc_up_gate_mix_mma_k256_fast`**: Slower than the original 4-warp HC MMA kernel; reverted.
- **Prefill `N/2` 2-Stream Overlap (`nf12_linear.py`)**: Added 160 CUDA events and 80 cuBLAS splits, hurting `dflash2` prefill by `50–200 tok/s`; reverted in favor of the single-shot coalesced 128B `uint4` SMEM decode kernel.
- **GPU Suffix Skip Mode (`skip`)**: Requires `.item()` host sync and breaks CUDA Graph capture on SM75 (`+1.30 ms/step`); reverted. Zero-sync `blend` mode remains opt-in (`VLLM_SM75_HYBRID_SUFFIX_MODE=blend`, default `off`).
- **`SPEC_TOKENS=5 / 9 / 11`**: `K=5` hurts single-stream workloads; `K=9 / 11` exceeds `DFlash2 block_size=8`. Kept default `K=7`.
- **ZipServ Variable-Length Bitstream vs NF12**: Saves only ~`0.75 bit/weight` theoretically while adding shared-memory prefix sums and branching unsuitable for SM75 register-to-MMA feeding.
- **Earlier Reverts**: `engram cpu_offload=true`, `GDN_WARPS=4/2`, `VLLM_MARLIN_USE_ATOMIC_ADD=1`, `KV_CACHE_LAYOUT=BLNHC`, `DRAFT_ATTN_BACKEND=FLASHINFER`, `MAX_BATCHED_TOKENS=16384`.
