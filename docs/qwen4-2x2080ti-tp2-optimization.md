# Qwen4-35B-A3B-NVFP4 + DFlash2 Dual RTX 2080 Ti Speedup Notes

English | [简体中文](qwen4-2x2080ti-tp2-optimization.zh-CN.md)

Built on [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive) (`v0.3.5-post2`) and upstream [vLLM](https://github.com/vllm-project/vllm) (`v0.34.0`), integrating `@cghgoe`'s [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292) (`933d945a`). All kept optimizations are lossless to target verification. Upstream licenses and credits are preserved.

## 1. Test Hardware

- GPUs: `2x RTX 2080 Ti 22GB` (SM75, NVLink NV2, TP2, 250W).
- Host: `AMD EPYC 7302 16-Core`, `31.17 GiB` RAM.
- Checkpoints: `RadixArk/Qwen4-35B-A3B-NVFP4` (including 19.1 GiB PLE table) + `RadixArk/Qwen4-35B-A3B-Dflash2`, FP8 KV, DFlash2 `K=7`.

## 2. Quick Start

```bash
# 1. Build ~1-minute overlay (for v0.3.5-post1 base pass --build-arg BASE_IMAGE=ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post1)
docker build --platform linux/amd64 \
  -f docker/sm75/Dockerfile.qwen4-tp2-overlay \
  -t vllm-2080ti-qwen4-tp2-opt:v0.3.5-post2 .

# 2. Edit paths & GPU_DEVICES and start
cp tools/qwen4_2x2080ti_opt.env.example qwen4_2x2080ti.env
./tools/serve_qwen4_2x2080ti.sh start qwen4_2x2080ti.env

# 3. Run zero-dependency Python 3 stdlib benchmark (smoke | quick | full)
python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite quick
```

For upstream `./launcher.sh`, set `VLLM_DOCKER_IMAGE=vllm-2080ti-qwen4-tp2-opt:v0.3.5-post2`. `tools/docker_runtime.sh` forwards all `VLLM_*` overrides, respects user `VLLM_QWEN4_SM75_GDN_WARPS`, and enables `VLLM_QWEN4_SM75_FUSED_FRAGMENTS=1` by default when `QWEN4_SM75_TUNING=1`.

## 3. What Changed

1. **PR #292 (`@cghgoe`, `933d945a`)**: Native SM75 WMMA QSA decode & indexer inside CUDA graphs (`B=4` decode `+40.7%`, `245.3 -> 345.2 tok/s`).
2. **PLE Shared Read-Only `mmap` + PageCache Warmer**: Portable `-O3 -fopenmp` C++ gather replaces per-row `preadv` (zero extra anon RAM across TP workers, byte-identical, `-0.40 ms/step`), paired with `tools/warm_ple_pagecache.py` so 32 GiB RAM hosts stay ~91% resident without OOM.
3. **TP2 GDN Decode Unlock (`tp2-gdn-decode-sm75.patch`)**: Unlocks `fused_sigmoid_gating.py` for `(H, HV) in ((4, 8), (8, 16))` and `B >= 1`; `BV=8, STAGES=1, WARPS=2` is fastest on dual 2080 Ti.
4. **Opt-In Pruned Draft Vocab (`dflash2_pruned_vocab.py`, default `off`)**: `147k` prunes only DFlash2's draft `lm_head` while target verification stays exact over all 248,320 tokens; 100% CJK and 99.6% code coverage, aligned for `TP=1/2/4/8`. Keep `off` for JP/KR/RU/AR.
5. **QSA Prefill Threshold & Tuning**: `VLLM_SM75_QSA_INDEXER_MIN_SEQ=8192`, `MAX_BATCHED_TOKENS=8192`, `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1` (`-0.23 to -0.33 ms/step`).

## 4. Benchmarks (2x RTX 2080 Ti 22GB, 250W, FP8 KV)

| Workload | Prefill | Decode | Step Latency / Mean AL | Notes |
| --- | ---: | ---: | ---: | --- |
| Synth `4K` in / `128` out | `6287 tok/s` | `466.8 tok/s` | `17.01 ms` / `AL=8.00` | Median of 3 runs |
| Synth `32K` in / `512` out | `6033 tok/s` | `469.5 tok/s` | `17.01 ms` / `AL=8.00` | Full accept |
| Real Coding `4K` in / `512` out | `5611 tok/s` | `223.2 tok/s` | `21.00 ms` / `AL=4.73` | Shared host RAM, 58% PLE cache* |
| Real Coding `32K` in / `512` out | `5861 tok/s` | `239.6 tok/s` | `19.75 ms` / `AL=4.74` | Code refactor task |
| `64K` Coding Needle | `5715 tok/s` | `218.6 tok/s` | `19.32 ms` / `AL=4.25` | TTFT `11.45 s`, needle PASS |
| `128K` Coding Needle | `5401 tok/s` | `241.4 tok/s` | `19.78 ms` / `AL=4.79` | TTFT `24.25 s`, needle PASS |
| Chinese Tech `4K` in / `512` out | `5693 tok/s` | `132.7 tok/s` | `20.70 ms` / `AL=2.75` | Shared host RAM, 58% PLE cache* |
| Concurrent `B=2` (`4K` / `256`) | `5591 tok/s` | `330.3 tok/s` | `27.43 ms` / `AL=4.51` | `165.2 tok/s` per req, wall `2.69 s` |
| Concurrent `B=4` (`4K` / `256`) | `5997 tok/s` | `430.6 tok/s` | `41.54 ms` / `AL=4.51` | `107.7 tok/s` per req, wall `4.47 s` |
| Vision / Tool / Thinking / 6K Prefix | - | - | - | All PASS (`0.22s / 0.46s / 0.19s / 4608 tok`) |

Peak power 254-264W (`p90 247-251W`), 1890-1905 MHz SM clock, max temp 66-67 C. `*` Because other GPUs on the same host occupied RAM during this run, PLE PageCache stayed at `58.0%`, adding ~2-3 ms/step of cold-token disk faults on 4K coding/Chinese; dedicated host RAM keeps PLE residency above `91%`.

## 5. Reverted Ablations

- `engram cpu_offload=true`: stalled 34.5 min on 31 GiB RAM.
- `VLLM_QWEN4_SM75_GDN_WARPS=4 / 2`: slower single-stream prefill than default `8` on dual 2080 Ti.
- `VLLM_MARLIN_USE_ATOMIC_ADD=1`: slower 4K prefill and bypasses PR #286 FP16 overflow guard.
- `VLLM_KV_CACHE_LAYOUT=BLNHC`: `-301 tok/s` on 4K prefill vs `BLHNC`.
- `DRAFT_ATTN_BACKEND=FLASHINFER`: crashed on 4K and shrank KV pool from 749K to 273K.
- `SPEC_TOKENS=6 / 5 / 4`: slower than native `K=7`.
- `MAX_BATCHED_TOKENS=16384`: higher B4 burst (`5280/458`) but shrank KV pool to 547K and cut PLE residency to 77-87%.
- `VLLM_SM75_QSA_SHORT_PREFILL=0`, `disable_padded_drafter_batch=true`, `torch.compile mode=3`: slower or unsupported.
