# Qwen4-35B-A3B-NVFP4 + DFlash2 Optimization on Dual RTX 2080 Ti 22GB (SM75, TP2)

Language: English | [简体中文](qwen4-2x2080ti-tp2-optimization.zh-CN.md)

This derivative work is built on top of [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive) (`v0.3.5-post2`) and upstream [vLLM](https://github.com/vllm-project/vllm) (`v0.34.0`), and integrates upstream PR #292 (revision `933d945a`) by `@cghgoe` ([`weicj/vLLM-2080Ti-Definitive#292`](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292)). All original upstream licenses and attributions are preserved.

## 1. Validation Hardware And Constraints

- GPUs: `2x RTX 2080 Ti 22GB` (NVIDIA Turing `SM75`, `NVLink NV2` P2P, `TP=2`, default `165 W` power limit unchanged).
- Host system: `AMD EPYC 7302 16-Core`, `31.17 GiB` physical RAM.
- Checkpoints: `RadixArk/Qwen4-35B-A3B-NVFP4` (`43.64 GiB`, including `19.11 GiB` PLE Engram table) + `RadixArk/Qwen4-35B-A3B-Dflash2` (`754 MiB`), FP8 KV cache, DFlash2 `K=7`.
- Lossless boundary: zero additional quantization or approximation on the target model. Every optimization kept below is mathematically lossless to target verification.

## 2. Quick Start (~1-Minute Incremental Overlay Build)

If you already use upstream `v0.3.5-post2` (or `v0.3.5-post1`), you can build the optimization overlay in about 1 minute without rebuilding the full 25 GiB base stack:

```bash
docker build --platform linux/amd64 \
  -f docker/sm75/Dockerfile.qwen4-tp2-overlay \
  -t vllm-2080ti-qwen4-tp2-opt:v0.3.5-post2 .
```

If you want to build on top of `v0.3.5-post1` instead, pass `--build-arg BASE_IMAGE=ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post1`. The overlay detects and applies the `v0.3.5-post2` upstream deltas automatically. You can also run `./build.sh` for a full build from `vllm/vllm-openai:v0.34.0`.

Configure and start the server:

```bash
cp tools/qwen4_2x2080ti_opt.env.example qwen4_2x2080ti.env
# Edit MODEL_DIR, DRAFT_DIR, CACHE_DIR, and GPU_DEVICES in qwen4_2x2080ti.env
./tools/serve_qwen4_2x2080ti.sh start qwen4_2x2080ti.env
./tools/serve_qwen4_2x2080ti.sh health qwen4_2x2080ti.env
```

To re-warm the PLE Linux Page Cache online without restarting the server (for example after heavy unrelated disk I/O on the host):

```bash
./tools/serve_qwen4_2x2080ti.sh warm-ple qwen4_2x2080ti.env
```

Run the zero-dependency benchmark and acceptance suite (pure Python 3 standard library, no extra packages needed):

```bash
# Quick ~1-2 min check: S4K, real coding C4K, Chinese zh_4k, B=4, vision/tool/thinking
python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite quick

# Full suite: adds S32K, C32K, 64K/128K needle, B=2, 6K prefix cache
python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite full --output bench_result.json
```

If you prefer the upstream interactive `./launcher.sh`, point `VLLM_DOCKER_IMAGE=vllm-2080ti-qwen4-tp2-opt:v0.3.5-post2` and optionally export tuning overrides (for example `VLLM_QWEN4_SM75_GDN_WARPS=8 VLLM_QWEN4_SM75_GDN_DECODE_BV=8 VLLM_QWEN4_SM75_GDN_DECODE_WARPS=2 VLLM_DFLASH2_PRUNED_VOCAB_MODE=147k VLLM_SM75_QSA_INDEXER_MIN_SEQ=8192`). `tools/docker_runtime.sh` forwards all `VLLM_*` overrides and defaults `VLLM_QWEN4_SM75_FUSED_FRAGMENTS=1` when `QWEN4_SM75_TUNING=1`.

## 3. Summary Of Optimizations Added In This Fork

### 3.1 Integrated Upstream PR #292 (`@cghgoe`, rev `933d945a`)

- Files: `docker/sm75/qwen4/qsa-sm75-decode-wmma.patch`, `qsa_sm75_indexer.cu`, `qsa_sm75_indexer.py`, `qsa_sm75_paged.py`.
- Mechanism: dispatches paged QSA compressed-key decode indexing to a native SM75 WMMA persistent-grid CUDA kernel (`VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1`) and pre-warms capture-safe FP8 LUT tensors so WMMA paged QSA attention (`VLLM_SM75_QSA_ATTN_CUDA=1`) executes inside decode CUDA graphs.
- Measured gain: `B=4` aggregate coding TG `+40.7%` (`245.3 -> 345.2 tok/s`), single-stream 32K decode step latency `-1.2 ms`.

### 3.2 Zero-Syscall Shared Read-Only `mmap` + OpenMP PLE Gather + PageCache Warming

- Files: `docker/sm75/qwen4/ple_mmap_gather.cpp`, `ple_mmap_helper.py`, `ple-mmap-gather.patch`, `tools/warm_ple_pagecache.py`.
- Problem on 32 GiB RAM hosts: `engram cpu_offload=true` causes two TP worker processes to allocate and fault ~19.1 GiB anonymous RAM on a 31.17 GiB host, stalling in kernel memory compaction for over 34 minutes. Upstream `disk_offload=true` avoids OOM, but calls `preadv` per unique row from Python on every step.
- Mechanism:
  1. `tools/warm_ple_pagecache.py` calls `posix_fadvise(..., POSIX_FADV_DONTNEED)` on weight shards already loaded onto GPU VRAM, then `POSIX_FADV_WILLNEED` + sequential `pread` on the exact PLE safetensors byte ranges and verifies residency via `mincore(2)` (~91–94% of the 19.07 GiB PLE table resident in shared OS Page Cache in ~10 s, zero OOM).
  2. `ple_mmap_gather.so` (compiled with portable `g++ -O3 -fopenmp -shared -fPIC`) maps each PLE shard read-only (`MAP_SHARED`, `MADV_RANDOM` to avoid 128 KB readahead cache eviction) so both TP workers share one physical Page Cache copy with zero extra anonymous RAM, replacing `preadv` syscalls with direct inline 128 B/64 B copies (single-thread for decode `<=512` rows, OpenMP `dynamic,32` for prefill).
- Measured gain: staging micro-latency drops `76x-194x` (`0.57-531 ms -> 0.007-7.0 ms`), byte-for-byte identical to upstream `preadv`, `-0.40 ms/step` end-to-end decode. Disable via `VLLM_QWEN4_PLE_MMAP_GATHER=0`.

### 3.3 Unlocking SM75 GDN Decode Kernel Tuning For TP2 (`H=8, HV=16`)

- File: `docker/sm75/qwen4/tp2-gdn-decode-sm75.patch`.
- Problem: upstream `fused_sigmoid_gating.py` hardcoded the SM75 decode fast path strictly to `(B, T, N, H, HV, K, V) == (1, 8, 1, 4, 8, 128, 128)` (TP4, `B=1` only), so TP2 (`H=8, HV=16`) and concurrent decode (`N>1`) never triggered SM75 tuning.
- Mechanism: unlocks the SM75 condition for `(H, HV) in ((4, 8), (8, 16))` and `B >= 1` (`cu_seqlens` packed batch), exposing `VLLM_QWEN4_SM75_GDN_DECODE_BV`, `_STAGES`, and `_WARPS`.
- Tuning on 2x 2080 Ti (68 SMs/GPU): `BV=8, STAGES=1, WARPS=2` halves per-CTA register pressure (zero register spill) and increases active CTAs across 68 SMs, giving the lowest step time across both `B=1` (`18.39 ms`) and `B=4` (`45.33 ms`). Disable via `VLLM_QWEN4_SM75_GDN_DECODE_TUNE=0`.

### 3.4 Opt-In Balanced-TP2 Pruned Draft Vocabulary For DFlash2 (`147k` Preset)

- Files: `docker/sm75/qwen4/dflash2_pruned_vocab.py`, `dflash2-pruned-vocab.patch`.
- Mechanism: prunes ONLY the DFlash2 draft model's `lm_head` projection while keeping the target model's full `248,320`-token `lm_head` untouched. Target verification remains mathematically exact over the full vocabulary. Rows are re-sharded evenly across TP ranks (`73,728` rows/rank for `147k`, aligned to multiples of 128 for Tensor Cores), with a GPU `local_d2t` mapping table back to global token IDs.
- Default is `off` (`VLLM_DFLASH2_PRUNED_VOCAB_MODE=off`).
- Why `147k` instead of `90k`/`114k`: real Chinese acceptance testing (`zh_4k`) exposed that `114k` dropped common single CJK characters in `[81920..98304)` and degraded Chinese acceptance length (`AL=2.12`, `105.1 tok/s`). Expanding to `147k` (`[0..147180) + [248044..248320)`) restores `100.0%` Chinese and `99.6%` code coverage plus all 276 control tokens, improving both English/code and Chinese throughput (`zh_4k`: `141.6 tok/s, AL=2.71, 19.00 ms/step` vs full 248K `121.5 tok/s, AL=2.44, 19.83 ms/step`). Users whose primary workload generates Japanese, Korean, Cyrillic, or Arabic scripts should keep `VLLM_DFLASH2_PRUNED_VOCAB_MODE=off`.

### 3.5 Configurable QSA Prefill Indexer Threshold (`VLLM_SM75_QSA_INDEXER_MIN_SEQ`)

- File: `docker/sm75/qwen4/qsa-prefill-tune.patch`.
- Mechanism: exposes `VLLM_SM75_QSA_INDEXER_MIN_SEQ` (default `16384`, preserving upstream behavior) and `VLLM_SM75_QSA_SHORT_PREFILL` (default `1`). Setting `VLLM_SM75_QSA_INDEXER_MIN_SEQ=8192` enables TP2 row-sharding and cuBLAS on 8K prefill chunks while avoiding extra host sync on 4K prompts.

### 3.6 Runtime Configuration Wins Validated On 2x 2080 Ti

- `VLLM_QWEN4_SM75_TUNING=1`, `--enable-hc-sp`, `VLLM_SM75_QSA_INDEXER_CUBLAS=1`, `VLLM_SM75_QSA_ATTN_CUDA=1`, `VLLM_QWEN4_SM75_FUSED_FRAGMENTS=1`.
- `MAX_BATCHED_TOKENS=8192` + `LONG_PREFILL_TOKEN_THRESHOLD=8192` + `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`: triggers `_prefill_hc_reduce_scatter` (`>=3072`) for `5000+ tok/s` prefill while retaining a `712,903`-token FP8 KV pool (`2.72x` 262K) and `91.1%` PLE PageCache residency.
- `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`: activates FlashInfer autotuned PCIe IPC AllReduce over NVLink NV2 (`max_tokens<=32`), cutting decode step latency by `0.23-0.33 ms/step`.

## 4. End-To-End Benchmarks And Acceptance Evidence

All numbers were measured on `2x RTX 2080 Ti 22GB` (`TP=2`, `165 W`, `RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2`, FP8 KV, `max_model_len=262144`, `max_num_seqs=4`).

| Benchmark / Gate | Cold Baseline (`v0.3.5-post1`, `batch=2048`) | Final Stack (`fullvocab`, `248k`) | Final Stack (`147k` draft vocab) | Delta vs Baseline (`147k`) |
| --- | ---: | ---: | ---: | ---: |
| Synthetic `4K/128` (`AL=8`) PP / TG | `2623 / 393.1` (`20.19 ms`) | `5660 / 425.5` (`18.66 ms`) | `5458 / 437.1` (`18.16 ms`) | `+108.1% PP` / `+11.2% TG` |
| Synthetic `32K/512` (`AL=8`) PP / TG | `1928 / 353.8` (`22.57 ms`) | `5074 / 434.0` (`18.40 ms`) | `5137 / 444.0` (`17.98 ms`) | `+166.4% PP` / `+25.5% TG` |
| Real Coding `4K/512` PP / TG | `2492 / 214.6` (`21.1 ms`) | `5059 / 245.3` (`19.21 ms`, `AL=4.73`) | `5018 / 252.3` (`19.02 ms`, `AL=4.85`) | `+101.4% PP` / `+17.6% TG` |
| Real Coding `32K/512` PP / TG | `2089 / 193.7` (`23.3 ms`) | `4975 / 228.8` (`19.26 ms`, `AL=4.41`) | `4971 / 220.6` (`18.99 ms`, `AL=4.21`) | `+138.0% PP` / `-18.5% ms/step` |
| Real Coding `64K/512` (`65,443` tok) | - | `4832 / 209.1` (`19.40 ms`), needle PASS | `4832 / 218.7` (`18.99 ms`, TTFT `13.54 s`), needle PASS | PASS |
| Real Coding `128K/512` (`130,979` tok) | - | `4564 / 211.0` (`20.35 ms`), needle PASS | `4580 / 194.0` (`19.52 ms`, TTFT `28.60 s`), needle PASS | PASS |
| Real Chinese Tech `4K/512` (`zh_4k`) | - | `4963 / 121.5` (`19.83 ms`, `AL=2.44`) | `4979 / 141.6` (`19.00 ms`, `AL=2.71`) | `+16.5% TG` vs `248k` |
| Concurrent `B=2` Coding `4K/256` | - | `4835 / 278.1` (`139.0/req`, `3.139 s`) | `4904 / 288.7` (`144.4/req`, `3.106 s`) | PASS |
| Concurrent `B=4` Coding `4K/256` | `1858 / 176.5` (`44.1/req`, `11.91 s`) | `4998 / 371.1` (`92.8/req`, `5.247 s`) | `5022 / 382.6` (`95.7/req`, `5.079 s`) | `+170.3% PP` / `+116.8% TG` |
| Vision PNG / Tool Calling / Thinking / 6K Prefix Cache | - | All PASS | All PASS (`0.273 s` / `0.384 s` / `0.572 s` / `4608` cached tok) | All PASS |
| KV Cache Pool / Post-Stress PLE PageCache | - | `749,667 tok` / `85.2%` | `712,903 tok` (`2.72x` 262K) / `91.1%` | Stable |

## 5. Reverted Ablations (Documented Negative Results)

The following options were tested via controlled single-variable ablations and reverted:

- `engram cpu_offload=true, disk_offload=false`: stalled 34.5 min on `31.17 GiB` host RAM due to dual-worker memory pressure.
- `VLLM_QWEN4_SM75_GDN_WARPS=4` / `2`: slower single-stream prefill than default `8` on 2x 2080 Ti TP2 (68 SMs, 16 `v_heads`).
- `VLLM_MARLIN_USE_ATOMIC_ADD=1`: slower `4K` prefill and bypasses the PR #286 NVFP4 FP16 overflow guard in `docker/sm75/marlin/runtime.patch`.
- `VLLM_KV_CACHE_LAYOUT=BLNHC`: `-301 tok/s` on `4K` prefill vs `BLHNC`.
- `DRAFT_ATTN_BACKEND=FLASHINFER`: crashed on `4K` prompts and shrank the KV pool from `749K` to `273K`.
- `SPEC_TOKENS=6/5/4`: lower acceptance length and lower net throughput than native DFlash2 `block_size=8` (`K=7`).
- `MAX_BATCHED_TOKENS=16384`: raised `B=4` burst throughput (`5280 / 458`) but shrank the KV pool (`712K -> 547K`) and cut PLE PageCache residency (`91% -> 77-87%`), increasing coding decode latency jitter; `8192` was kept for steady-state serving.
- `VLLM_SM75_QSA_SHORT_PREFILL=0`, `disable_padded_drafter_batch=true`, and `torch.compile mode=3`: slower or unsupported on this stack.
