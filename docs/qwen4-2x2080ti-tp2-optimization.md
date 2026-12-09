# Qwen4-35B-A3B-NVFP4 + DFlash2 Dual RTX 2080 Ti Speedup Notes

English | [简体中文](qwen4-2x2080ti-tp2-optimization.zh-CN.md)

Built on [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive) (`v0.3.5-post2`) and upstream [vLLM](https://github.com/vllm-project/vllm) (`v0.34.0`), integrating `@cghgoe`'s [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292) (`933d945a`). All kept optimizations are lossless to target verification. Upstream licenses and credits are preserved.

## 1. Test Hardware

- GPUs: `2x RTX 2080 Ti 22GB` (SM75, NVLink NV2, TP2), tested at both `165 W` and temporary `250 W` power limits.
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

## 4. Benchmarks (165W vs 250W)

| Lane | Cold Baseline (165W) | Fork Full Vocab (165W) | Fork `147k` (165W dedicated) | Fork `147k` (250W shared host*) |
| --- | ---: | ---: | ---: | ---: |
| Synth `4K/128` (`AL=8`) | `2623 / 393.1` (`20.19 ms`) | `5660 / 425.5` (`18.66 ms`) | `5458 / 437.1` (`18.16 ms`) | **`6287 / 466.8`** (`17.01 ms`) |
| Synth `32K/512` (`AL=8`) | `1928 / 353.8` (`22.57 ms`) | `5074 / 434.0` (`18.40 ms`) | `5137 / 444.0` (`17.98 ms`) | **`6033 / 469.5`** (`17.01 ms`) |
| Coding `4K/512` | `2492 / 214.6` (`21.1 ms`) | `5059 / 245.3` (`19.21 ms`) | **`5018 / 252.3`** (`19.02 ms`) | `5611 / 223.2*` (`21.00 ms`) |
| Coding `32K/512` | `2089 / 193.7` (`23.3 ms`) | `4975 / 228.8` (`19.26 ms`) | `4971 / 220.6` (`18.99 ms`) | **`5861 / 239.6`** (`19.75 ms`) |
| `64K/512` Needle | - | `4832 / 209.1` PASS | `4832 / 218.7` (TTFT `13.54 s`) PASS | **`5715 / 218.6`** (TTFT `11.45 s`) PASS |
| `128K/512` Needle | - | `4564 / 211.0` PASS | `4580 / 194.0` (TTFT `28.60 s`) PASS | **`5401 / 241.4`** (TTFT `24.25 s`) PASS |
| Chinese `zh_4k` (`4K/512`) | - | `4963 / 121.5` (`AL=2.44`) | **`4979 / 141.6`** (`AL=2.71`) | `5693 / 132.7*` (`AL=2.75`) |
| Concurrent `B=2` (`4K/256`) | - | `4835 / 278.1` (`139/req`) | `4904 / 288.7` (`144/req`) | **`5591 / 330.3`** (`165/req`, `2.685 s`) |
| Concurrent `B=4` (`4K/256`) | `1858 / 176.5` (`44/req`) | `4998 / 371.1` (`93/req`) | `5022 / 382.6` (`96/req`) | **`5997 / 430.6`** (`108/req`, `4.468 s`) |
| Vision / Tool / Thinking / 6K Prefix | - | All PASS | All PASS | All PASS (`0.22s / 0.46s / 0.19s / 4608 tok`) |

`*` At 250W: peak 254-264W (`p90 247-251W`), 1890-1905 MHz SM clock, max 66-67 C. Because other GPUs on the host were running a separate workload sharing host RAM, PLE PageCache stayed at `58.0%` (vs `91.1%` during the dedicated 165W run), adding ~2-3 ms/step of cold-token disk faults on 4K coding/Chinese, while prefill (`+15% to +18%`), synthetic decode (`470 tok/s`), and `B=4` (`431 tok/s`) scaled directly with 250W headroom.

## 5. Reverted Ablations

- `engram cpu_offload=true`: stalled 34.5 min on 31 GiB RAM.
- `VLLM_QWEN4_SM75_GDN_WARPS=4 / 2`: slower single-stream prefill than default `8` on dual 2080 Ti.
- `VLLM_MARLIN_USE_ATOMIC_ADD=1`: slower 4K prefill and bypasses PR #286 FP16 overflow guard.
- `VLLM_KV_CACHE_LAYOUT=BLNHC`: `-301 tok/s` on 4K prefill vs `BLHNC`.
- `DRAFT_ATTN_BACKEND=FLASHINFER`: crashed on 4K and shrank KV pool from 749K to 273K.
- `SPEC_TOKENS=6 / 5 / 4`: slower than native `K=7`.
- `MAX_BATCHED_TOKENS=16384`: higher B4 burst (`5280/458`) but shrank KV pool to 547K and cut PLE residency to 77-87%.
- `VLLM_SM75_QSA_SHORT_PREFILL=0`, `disable_padded_drafter_batch=true`, `torch.compile mode=3`: slower or unsupported.
