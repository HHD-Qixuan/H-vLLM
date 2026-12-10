<!-- markdownlint-disable MD001 MD041 -->
# vLLM 2080 Ti Definitive (Qwen4 Dual 2080 Ti Deep Lossless Speedup Fork)

[简体中文（默认首页）](README.md) | [Detailed Technical Notes, Ablations & Reverts](docs/qwen4-2x2080ti-tp2-optimization.md)

Based on [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive) (`v0.3.5-post2`) and upstream [vLLM](https://github.com/vllm-project/vllm) (`v0.34.0`), integrating `@cghgoe`'s [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292) (`933d945a`) plus multi-route strictly lossless SM75 optimizations (4 custom SM75 CUDA extensions and 0-ULP bit-exact `FP16-NF12` weight compression) for `Qwen4-35B-A3B-NVFP4` on dual RTX 2080 Ti 22GB (TP2). All upstream licenses, credits, and original docs are preserved below.

## Benchmarks (2x RTX 2080 Ti 22GB, 250W, NVLink, FP8 KV)

Results below compare the previous fork baseline (`v0.3.5-post2` + PR #292 + initial 5 opts) against the zero-PP-loss checkpoint (`NF12=off`) and the full 0-ULP `FP16-NF12` profile (`all_dense + HC=1`, enabled in `tools/qwen4_2x2080ti_opt.env.example`). All runs passed 0-ULP / FP64 kernel verification, dual-mode 16/16 greedy exact-match checks, 64K needle retrieval, thinking parser, and tool-calling tests.

### 1. DFlash2 Speculative Decoding (`K=7`, `147k` pruned draft head)

| Workload | Prefill | Decode | Step Latency / Mean AL | Gain vs Previous Baseline (Decode) |
| --- | ---: | ---: | ---: | ---: |
| Synthetic 4K in / 128 out | `6230 tok/s` | `540.7 tok/s` | `14.68 ms` / `AL=8.00` | `465.5 -> 540.7` (`+16.2%`) |
| Synthetic 32K in / 512 out | `5912 tok/s` | `548.7 tok/s` | `14.55 ms` / `AL=8.00` | `471.8 -> 548.7` (`+16.3%`) |
| Real Coding 4K in / 512 out | `5646 tok/s` | `308.1 tok/s` | `15.36 ms` / `AL=4.73` | `278.3 -> 308.1` (`+10.7%`) |
| Real Coding 32K in / 512 out | `5806 tok/s` | `310.8 tok/s` | `15.22 ms` / `AL=4.75` | `258.1 -> 310.8` (`+20.4%`) |
| Chinese Tech 4K in / 512 out | `5694 tok/s` | `168.9 tok/s` | `15.05 ms` / `AL=2.54` | Step `17.66 -> 15.05 ms` (`-14.8%`) |
| Concurrent B=4 Coding (4K / 256) | `5832 tok/s` | `448.8 tok/s` | `40.03 ms` / `AL=4.51` | `431.0 -> 448.8` (`112.2 tok/s` per req) |

### 2. Pure Target Decode without Draft (`T=1`, `SPEC_METHOD=none`)

| Workload | Previous Baseline | Zero-PP-Loss (`NF12=off`) | Full NF12 (`all_dense+HC=1`) | Gain vs Baseline |
| --- | ---: | ---: | ---: | ---: |
| Short (256 in / 512 out) | `89.15 tok/s` (`11.22 ms`) | `101.99 tok/s` (`9.80 ms`) | `115.50 tok/s` (`8.66 ms`) | `+29.6%` |
| Synthetic 4K / 512 | `88.36 tok/s` | `100.65 tok/s` | `113.91 tok/s` (`8.78 ms`) | `+28.9%` |
| Real Coding 4K / 32K | `88.16 / 87.16 tok/s` | `99.65 / 99.34 tok/s` | `112.27 / 112.11 tok/s` | `+27.3% / +28.6%` |
| Chinese Tech 4K / 512 | `87.82 tok/s` | `99.72 tok/s` | `112.42 tok/s` (`8.90 ms`) | `+28.0%` |
| Concurrent B=4 (4K / 256) | `241.31 tok/s` | `262.33 tok/s` | `282.73 tok/s` (`70.7` per req) | `+17.2%` |

### 3. Four Runtime NF12 Lossless Presets (Env Toggle, No Rebuild Needed)

| Env Preset | `T=1` Pure Decode | `T=8` 32K Full Accept | `T=8` 4K Prefill | `T=8` B=4 Step | Best Fit |
| --- | ---: | ---: | ---: | ---: | --- |
| `VLLM_SM75_NF12_MODE=all_dense VLLM_SM75_NF12_HC=1` (example default) | `115.5 tok/s` | `548.7 tok/s` | `6230 tok/s` (`-5.4%`) | `40.03 ms` | Max single-stream decode & interactive coding |
| `VLLM_SM75_NF12_MODE=all_dense VLLM_SM75_NF12_HC=0` | `112.2 tok/s` | `537.4 tok/s` | `6557 tok/s` (`-0.5%`) | `40.39 ms` | Balanced decode and 4K prefill |
| `VLLM_SM75_NF12_MODE=lm_head_only` | `104.6 tok/s` | `515.7 tok/s` | `6568 tok/s` (`0.0%`) | `38.89 ms` | Strictly 0% prefill impact & high concurrency |
| `VLLM_SM75_NF12_MODE=off` (code default; other models untouched) | `102.0 tok/s` | `503.2 tok/s` | `6589 tok/s` (ref) | `38.37 ms` | Kernel/comm speedups only, no weight compression |

Notes: Full `NF12` keeps 32K prefill essentially unchanged (`5810 -> 5806 tok/s`, `-0.1%`) and frees ~550 MiB/GPU of weights so `T=8` KV cache recovers to `5.53 GiB / 706.5K tokens` (`T=1`: `6.68 GiB / 1.115M tokens`). The concrete tradeoff is a `5.4%–7.1%` 4K prefill drop vs `NF12=off` (`+36 to +45 ms` TTFT) and `+1.66 ms` step latency at `B=4 T=8` (`M=32`).

## Technical Methods (All Strictly Lossless)

1. **0-ULP Bit-Exact `FP16-NF12` Weight Compression (`nf12_sm75.cu`, `nf12_linear.py`)**: Compresses BF16-origin FP16 weights (`lm_head`, GDN, QSA, shared expert, DFlash2 dense, and 81 HC layers) to fixed 12-bit super-atoms plus a compact escape table (`0.43%–1.82%` escape rate, `75.5%–76.8%` size, bit-exact reversible). Decode decompresses in registers with zero VRAM write-back directly into `M=1` GEMV or native SM75 `mma.sync.m16n8k8` Tensor Core MMA (`2<=M<=32`), reaching `711 GB/s` effective FP16 bandwidth on `lm_head` (above 2080 Ti's `616 GB/s` physical GDDR6 ceiling). Prefill (`M>32`) decodes into a shared 32 MiB scratch buffer and runs cuBLAS.
2. **SM75 Fused FP16 HyperConnection v3 (`sm75_hc.cu`)**: Fuses all 81 layers of HC projections and weighted mixing into single-kernel FP32-accumulated SIMT (`M=1`) and L2-coherent Split-K MMA (`M<=32`), with integrated `NF12-HC` support (`+10.2%` on pure `T=1` decode alone).
3. **Deterministic MoE Routing & Router GEMM (`sm75_moe_ops.cu`, `sm75_router_gemm.cu`, `qwen2_moe.py`)**: Single-kernel SM75 Router GEMM (`M<=16`); `is_padding`-aware deterministic 1-kernel/2-kernel fused `topk + moe_align` (fixing upstream CUDA Graph fallback and large-M non-determinism); wired single-kernel fused `shared_expert_gate` (`M<=32`).
4. **GDN Zero-VRAM Projection Merge & Strided Norm (`qwen_gdn_linear_attn.py`, `tp2-gdn-decode-sm75.patch`)**: Merges `in_proj_qkvz` + `in_proj_ba` into one GEMM with zero extra VRAM (including prefill); replaces contiguous copies with a strided gated RMSNorm kernel; unlocks TP2 GDN decode tuning (`BV=8, WARPS=2, STAGES=1`).
5. **DFlash2 IPC Scale Sync & Opt-In Pruned Draft Vocab (`dflash2_sm75.py`, `dflash2_pruned_vocab.py`)**: Replaces 8 per-step `ncclDevKernel_AllGather_RING` calls inside DFlash2 with exact integer-exponent packing over FlashInfer PCIe IPC (`KL=0.0`); opt-in `147k` pruned draft `lm_head` (100% CJK + 99.6% code; target 248k verification unchanged).
6. **PLE Shared `mmap` + 18MB Hot-Row Cache & Fused N-gram Context (`ple_mmap_gather.cpp`, `model_state.py`)**: Zero-syscall read-only `mmap` with lock-free 18MB hot-row cache and adaptive `madvise` replacing `preadv`, fused 1-kernel `_prepare_ngram_context`, plus `tools/warm_ple_pagecache.py` for 32 GiB RAM hosts.
7. **PR #292 & Prefill Tuning**: Native SM75 WMMA QSA decode & indexer inside CUDA graphs and `VLLM_SM75_QSA_INDEXER_MIN_SEQ=8192`.

## 3-Step Quick Start

```bash
docker build --platform linux/amd64 -f docker/sm75/Dockerfile.qwen4-tp2-overlay -t vllm-2080ti-qwen4-tp2-opt:v0.3.5-post2 .
cp tools/qwen4_2x2080ti_opt.env.example qwen4_2x2080ti.env
./tools/serve_qwen4_2x2080ti.sh start qwen4_2x2080ti.env
python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite quick
```

---

## Upstream Documentation (`weicj/vLLM-2080Ti-Definitive`)

![vLLM 2080 Ti Definitive Edition cover](docs/assets/vllm-2080ti-definitive-title.jpeg)


The definitive vLLM inference runtime for dual RTX 2080 Ti and other SM75 GPUs,
including Tesla T10/T40/T4, TITAN RTX, and Quadro RTX 6000/8000.

This hardware-focused fork maintains the SM75 patches, launcher profiles, and
validation evidence needed to reproduce these Turing inference stacks. It is
based on upstream vLLM. Retain both the upstream license and attribution to
`github.com/weicj` when redistributing a derivative.

For usage feedback, feature requests, and community discussion, join the
[Discord community](https://discord.gg/VFqVVySdMS).

![Single-request throughput demo from 0.2.x](docs/assets/vllmspeed_dflash.gif)

Current version is `v0.3.5-post2` on branch `0.3.x`, based on the official
vLLM Docker image `vllm/vllm-openai:v0.34.0`. [Upstream release](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)

This repository maintains the SM75 patches, FlashQLA extension, launcher,
and hardware profiles.

Starting with 0.3.x, deployments use Docker. Native builds are available in the [0.2.x release](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/tag/v0.2.2-post3).

Release history: [CHANGELOG.md](CHANGELOG.md)

## 💡 Primary GPU Architecture

The runtime targets the full NVIDIA Turing GPU family (SM75, CUDA compute
capability 7.5). Choose a tested Profile as a starting point based on VRAM
per GPU and the number of cards.

- **16 GiB per GPU** includes Tesla T10, Tesla T4, and Quadro RTX 5000. Use the
  T10 Profile guide for your card count. [2 x T10](profiles/2xT10/README.md) · [4 x T10](profiles/4xT10/README.md) · [8 x T10](profiles/8xT10/README.md)
- **24 GiB per GPU** includes TITAN RTX, Quadro RTX 6000, and the 24 GiB Tesla T40.
  For a dual-GPU setup, start with the [2 x 2080 Ti Profile guide](profiles/2x2080Ti/README.md).

| Metric | 2 x 2080Ti 22G | 2 x T10 16G | 4 x T10 16G |
| --- | ---: | ---: | ---: |
| Tensor parallelism | TP2 | TP2 | TP4 |
| Total CUDA cores | 8,704 | 7,168 | 14,336 |
| Total Tensor Cores | 1,088 | 896 | 1,792 |
| Theoretical dense FP16 Tensor throughput | 227.7 TFLOPS | 182.4 TFLOPS | 364.7 TFLOPS |
| Total VRAM | 44 GiB | 32 GiB | 64 GiB |
| Theoretical total VRAM bandwidth | 1,232 GB/s | 806.5 GB/s | 1,613.1 GB/s |
| Theoretical aggregate Ring All-Reduce bandwidth | 100 GB/s (NVLink NV2) | 31.5 GB/s (PCIe 3.0 x16 P2P) | 63.0 GB/s (PCIe 3.0 x16 P2P) |
| Qwen3.8-27B total All-Reduce traffic per decoded token | 2.50 MiB | 2.50 MiB | 7.50 MiB |
| Link transfer time lower bound per token | 26.2 µs | 83.2 µs | 124.8 µs |
| FP16 reduction arithmetic lower bound per token | 23 ns | 29 ns | 43 ns |
| Recommended configurations | [Profile guide](profiles/2x2080Ti/README.md) | [Profile guide](profiles/2xT10/README.md) | [Profile guide](profiles/4xT10/README.md) |

## ⚡ Highlights

### Qwen4-35B-A3B

**December 7 update** · v0.3.5 · Test with FP8 checkpoint on 4 × T10

- **Larger context** · Single-stream startup KV 424,307 → 872,261 tokens (+105.6%).
- **Faster prefill** · Single-stream 4K/128 prefill 3,058 → 6,739 tok/s (+120.4%).
- **Faster decode** · Single-stream 4K/128 decode 273 → 360 tok/s (+31.5%).
- **Steadier long-context throughput** · At 100K/512 vs. 4K/128, the single-stream throughput drop narrowed from 26.8% to 17.3% for prefill and from 16.3% to 15.3% for decode.
- **Higher concurrent throughput** · Three-stream 4K/128 aggregate prefill 4,032 → 5,922 tok/s (+46.9%).

<details>
<summary>View benchmark results</summary>

| Hardware | Weights | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | NVFP4 | **1 x 1M** | 1 | Pending | Pending |
| 2 x T10 16G | INT4 | **1 x 420K** | 1 | 4985 / 360 | 4019 / 324 |
| 4 x T10 16G | NVFP4 | **1 x 1M** | 1 | 6352 / 365 | 5447 / 326 |
| 4 x T10 16G | NVFP4 | **2 x 524K** | 2 | 5417 / 645 | 4657 / 569 |
| 4 x T10 16G | NVFP4 | **4 x 262K** | 4 | 4548 / 784 | 3977 / 645 |
| 4 x T10 16G | FP8 | **1 x 850K** | 1 | 6739 / 359 | 5727 / 320 |
| 4 x T10 16G | FP8 | **2 x 360K** | 2 | 6079 / 578 | 5810 / 538 |
| 4 x T10 16G | FP8 | **3 x 200K** | 3 | 5921 / 723 | 5817 / 691 |

T10 results use the v0.3.5 candidate runtime. See the four-card profile guide for startup KV capacity, chunk sizes and configuration details. [4 x T10 profiles](profiles/4xT10/qwen4-35b-a3b/README.md)

</details>

### Qwen3.8-27B

<details>
<summary>View benchmark results</summary>

| Hardware | Weights | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | NVFP4 | **1 x 262K** | 1 | 1370 / 220 | 1264 / 209 |
| 4 x T10 16G | NVFP4 | **4 x 220K** | 1 | 1517 / 304 | 1424 / 275 |
| 4 x T10 16G | NVFP4 | **4 x 220K** | 4 | 1585 / 797 | 1540 / 711 |
| 4 x T10 16G | FP8 | **1 x 262K** | 1 | 1583 / 211 | 1466 / 210 |
| 4 x T10 16G | FP8 | **1 x 240K** | 1 | 1584 / 209 | 1443 / 218 |
| 4 x T10 16G | FP8 | **2 x 220K** | 1 | 1340 / 210 | 1427 / 208 |
| 4 x T10 16G | FP8 | **2 x 220K** | 2 | 1670 / 385 | 1487 / 355 |

</details>

### Qwen3.8-Flash-Next

<details>
<summary>View benchmark results</summary>

| Hardware | Weights | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 x T10 16G | NVFP4 | **3 x 240K** | 1 | 3080 / 257 | 2292 / 233 |
| 8 x T10 16G | NVFP4 | **3 x 240K** | 3 | 2848 / 498 | 2245 / 445 |

[Profile and benchmark settings](profiles/8xT10/qwen38-flash-next/README.md)

</details>

### Inkling 2 Mini

<details>
<summary>View benchmark results</summary>

| Hardware | Weights | Context | Benchmark concurrency | 4K/128 Throughput | 32K/512 Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | NVFP4 + MXFP8 | **1 x 870K** | 1 | 2793 / 275 | 2580 / 207 |
| 2 x 2080Ti 22G | NVFP4 + MXFP8 | **4 x 140K** | 4 | 2736 / 594 | 2427 / 369 |
| 2 x T10 16G | NVFP4 + MXFP8 | **1 x 262K** | 1 | 2465 / 237 | 2418 / 174 |
| 2 x T10 16G | NVFP4 + MXFP8 | **2 x 176K** | 2 | 2370 / 384 | 2108 / 238 |
| 4 x T10 16G | NVFP4 + MXFP8 | **1 x 1M** | 1 | 3729 / 290 | 3480 / 232 |
| 4 x T10 16G | NVFP4 + MXFP8 | **2 x 512K** | 2 | 3398 / 444 | 3353 / 338 |
| 4 x T10 16G | NVFP4 + MXFP8 | **4 x 250K** | 4 | 2966 / 653 | 2992 / 427 |

</details>

### Benchmark notes

Throughput is reported as prefill / decode in tok/s. Concurrent decode counts total throughput over the shared decode window.
For the Qwen4 T10 tests, each request uses 4K/128 or 32K/512. Prefill divides the total input tokens by the time from the first request dispatch until all requests have received their first token. The dual-2080 Ti Qwen4 profiles are pending a v0.3.5 retest. [Dual-2080 Ti profiles](profiles/2x2080Ti/qwen4-35b-a3b/README.md)
Qwen and Inkling use DFlash2 (`n=7`). The project's DFlash2 and DSpark benchmarks use high-acceptance synthetic continuation inputs.
Actual decode throughput depends on draft acceptance for the task.

## Experimental Features

### GGUF

These profiles test how much context and throughput fit on SM75 GPUs when serving Qwen3.8 Flash Next and DeepSeek V4.1 Flash 1017 Coder with low-bit GGUF weights in vLLM. [Qwen3.8 Flash Next guide](profiles/experimental/qwen38-flash-next-gguf/README.md) · [DeepSeek V4.1 Flash 1017 Coder guide](profiles/experimental/deepseek-v41-flash-1017/README.md)

### Looped Qwen4-35B-A3B

Loop mode runs the same Qwen4 weights for three passes. The experiment measures whether this improves output quality and what it costs in throughput and KV memory. [Loop profiles and results](profiles/experimental/qwen4-35b-a3b-loop/README.md)

### Qwen4-35B-A3B DCP1

These four-T10 profiles disable decode context sharding to measure how much removing DCP communication affects decode speed and how much context capacity it costs compared with DCP2. [DCP1 profiles and results](profiles/experimental/qwen4-35b-a3b-dcp1/README.md)

## 🚀 Build And Launch

Clone the repository.

```bash
git clone https://github.com/weicj/vLLM-2080Ti-Definitive.git
cd vLLM-2080Ti-Definitive
```

### Pull the prebuilt GHCR image

Run these commands from the repository directory in the same terminal you
use for the Launcher. The image tag comes from the checkout's `VERSION` file.

```bash
export VLLM_DOCKER_IMAGE="ghcr.io/weicj/vllm-2080ti-definitive:v$(cat VERSION)"
docker pull "$VLLM_DOCKER_IMAGE"
```

### Build the image locally

```bash
./build.sh
```

To fetch the same digest-pinned base through a Docker Hub mirror, set
`VLLM_DOCKER_MIRROR`. GitHub and Python package downloads use their own sources.

```bash
VLLM_DOCKER_MIRROR=docker.m.daocloud.io ./build.sh
```

Building locally requires Docker with BuildKit and the Buildx plugin.
The build uses the Torch and CUDA stack from the pinned [upstream image](PROJECT_RELEASE.env),
applies the SM75 patches, compiles FlashQLA, and includes support for
Qwen4 35B-A3B, Inkling 2 Mini, Qwen Flash Next, and DeepSeek V4.1 Coder.

### Update and launch

Running either image requires NVIDIA Container Toolkit and a host driver
compatible with CUDA 13.0. The image supplies Python, PyTorch, and the CUDA
user-space dependencies.

Run `./update.sh` to update. Git checkouts fast-forward their tracking branch.
Archive installs look for a stable 0.3.x release. The updater preserves local
caches, virtual environments, logs, and `profiles/local`, and offers to run
`build.sh`. If you use GHCR, skip the local build and run the pull commands
above again after updating.

Start and manage the service.

```bash
./launcher.sh
```

The interactive launcher selects target and DFlash draft checkpoints, applies a
profile, configures GPU and TP/PP topology, chooses the launch mode and network
settings, starts the service with health and smoke checks, and stops a running
service.

Choose **Profile → Edit current runtime parameters → PLE placement** to set
`auto`, `ram`, or `ssd`. Qwen4 35B-A3B defaults to `auto` and uses pinned
RAM when the Engram table leaves at least 32 GiB of available system memory.
It reads the table from SSD on demand when less memory is available. Qwen
Flash Next defaults to SSD. Use `--ple-placement` for automated launches.

![launcher.sh interactive main menu from 0.2.x](docs/assets/launcher-main-menu.png)

For automated deployment, pass the configuration non-interactively:

```bash
MODEL_DIR=/path/to/Qwen3.8-27B-INT4 \
PROFILE=2xT10/qwen38-27b/w4a16/mtp3-fp8kv-1x262K-text-only.env \
MODE=fast GPU_DEVICES=0,1 TP_SIZE=2 \
NON_INTERACTIVE=1 ./launcher.sh
```

Use `./launcher.sh --print-config` to preview a route. See the
[non-interactive launch guide](docs/non-interactive-launch.md) for automation.

## 🧭 Profiles

The [Profile Guide](profiles/README.md) explains the layout and route fields.

Models with multiple weight variants use `profiles/<hardware>/<model>/<weight>/`.
The launcher selects the startup mode and defaults to `MODE=fast`. The launcher or profile can also set the mode explicitly.

Available modes:

- `normal`: stable daily deployment mode.
- `fast`: higher-performance mode for validated routes; this is the default mode.
- `aggressive`: highest-performance mode with increased quality risk.
- `safe`: conservative fallback for troubleshooting and compatibility.

The profile selects only route parameters. The launcher owns GPU selection,
port, target and draft model paths, chat template, and reasoning defaults.

## 🛠️ Hardware Target

- Two RTX 2080 Ti 22 GB GPUs connected by NVLink
- Two 16 GiB Tesla T10 GPUs over PCIe (TP=2 profiles)
- Four 16 GiB Tesla T10 GPUs over PCIe (TP=4 profiles)
- Eight 16 GiB Tesla T10 GPUs over PCIe (TP=8 profiles)
- NVIDIA Turing / SM75, with validated tensor parallel sizes 2, 4 and 8

Other Turing cards need independent validation for VRAM capacity, PCIe/NVLink
topology, model head dimensions, KV-cache dtype, and CUDA Graph behavior.

## ❓ Hardware Q&A

**What GPU interconnect is required?**

NVLink is recommended. PCIe P2P is the baseline requirement, but narrow PCIe
links without NVLink are not a proven substitute for the validated topology.
Confirm P2P and benchmark the actual host topology before treating it as a
deployment route.

**Does the host need a strong CPU or a lot of RAM?**

A high-end CPU is not required, but modern single-core performance and low
platform latency matter. More RAM mainly helps builds, downloads, and compile
cache. Very old CPU platforms can lower decode throughput even when the GPUs
are unchanged.

**Can 11 GB and 22 GB Turing cards be mixed?**

Not for the documented 27B/35B TP=2 routes. Tensor parallelism is effectively
limited by the smaller rank. Better alternatives are paired high-VRAM TU102
cards, such as TITAN RTX, Quadro RTX 6000, or Quadro RTX 8000, with NVLink or
confirmed PCIe P2P and a separate profile validation.

**Which CUDA and PyTorch versions apply?**

The 0.3.x image supplies CUDA 13.0 and PyTorch. The host needs a compatible
NVIDIA driver, Docker, the NVIDIA Container Toolkit, and Python 3. The
profile guides record the exact versions used for their benchmarks.

**What other hardware risks matter?**

Cooling, stable power delivery, and enough SSD capacity for weights and compile
caches. Thermal throttling can look like a software performance regression,
particularly during long prefill and repeated CUDA Graph/AOT compilation.

## 🔗 Related Project

- [2080Ti-LLM-Toolbox](https://github.com/weicj/2080Ti-LLM-Toolbox): companion
  toolbox for dual-2080-Ti model routes, benchmark summaries, model notes, and
  operational guidance. This repository focuses on the patched vLLM runtime.

## 🙏 Credits And Upstream Projects

This repository is a hardware-focused fork of
vLLM, licensed under Apache-2.0. It provides SM75 runtime patches, launch
profiles, and validation notes. [Upstream vLLM](https://github.com/vllm-project/vllm)

Acceleration components used or integrated by this runtime include:

- [vLLM](https://github.com/vllm-project/vllm): base inference engine and
  serving stack.
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer): attention,
  sampling, and quantized kernel paths used by vLLM.
- [QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA): upstream Gated
  DeltaNet / Qwen hybrid linear-attention implementation.
- [weicj/FlashQLA-SM70-SM75](https://github.com/weicj/FlashQLA-SM70-SM75):
  SM70/SM75 adaptation used by the validated Qwen prefill route.
- TurboQuant, Marlin, CUTLASS, Triton, and related vLLM kernels.

Inkling 2 Mini support backports the upstream model implementation to vLLM v0.34.0
and uses the SM75 port by lvb-s. [Upstream implementation](https://github.com/vllm-project/vllm/pull/69028) ·
[Community SM75 port](https://github.com/lvb-s/vllm-inkling-sm75)

Upstream updates are re-evaluated within the SM75-specific scope of this fork.
