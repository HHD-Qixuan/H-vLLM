<!-- markdownlint-disable MD001 MD041 -->
# ⚡ vLLM 2080 Ti Definitive Edition（Qwen4 SM75 TP2 深度优化分支）

文档语言：简体中文（首页置顶） | [完整中文文档](README.zh-CN.md) | [English Guide](docs/qwen4-2x2080ti-tp2-optimization.md)

> **派生分支说明（`HHD-Qixuan/vLLM-2080Ti-Definitive`）**：本仓库基于 [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)（`v0.3.5-post2`）与上游 [vLLM](https://github.com/vllm-project/vllm)（`v0.34.0`），集成了 `@cghgoe` 的上游 PR #292（rev `933d945a`），并补充了在 `2x RTX 2080 Ti 22GB（TP2，NVLink，165 W，32 GiB 内存）` 上验证通过的多项目标无损优化。下文完整保留全部上游署名、许可证与原版文档。

## 本分支核心优化一览（`Qwen4-35B-A3B-NVFP4 + DFlash2`）

| 实测项（`2x 2080 Ti 22GB`，`FP8 KV`，`165 W`） | 冷基线（`v0.3.5-post1`, `batch=2048`） | 本分支全词表（`248k`） | 本分支推荐档（`147k` 草稿词表） | `147k` 相对冷基线提升 |
| --- | ---: | ---: | ---: | ---: |
| 合成 `4K/128`（`AL=8`）PP / TG | `2623 / 393.1`（`20.19 ms`） | `5660 / 425.5`（`18.66 ms`） | `5458 / 437.1`（`18.16 ms`） | `+108.1% PP` / `+11.2% TG` |
| 合成 `32K/512`（`AL=8`）PP / TG | `1928 / 353.8`（`22.57 ms`） | `5074 / 434.0`（`18.40 ms`） | `5137 / 444.0`（`17.98 ms`） | `+166.4% PP` / `+25.5% TG` |
| 真实代码 `4K/512` PP / TG | `2492 / 214.6`（`21.1 ms`） | `5059 / 245.3`（`19.21 ms`） | `5018 / 252.3`（`19.02 ms`, `AL=4.85`） | `+101.4% PP` / `+17.6% TG` |
| 真实代码 `32K/512` PP / TG | `2089 / 193.7`（`23.3 ms`） | `4975 / 228.8`（`19.26 ms`） | `4971 / 220.6`（`18.99 ms`） | `+138.0% PP` / `-18.5% ms/step` |
| 真实代码 `64K / 128K` 大海捞针 | - | `4832/209` · `4564/211` PASS | `4832/219` · `4580/194` PASS | 精准命中 PASS |
| 真实中文技术 `zh_4k`（`4K/512`） | - | `4963 / 121.5`（`AL=2.44`） | `4979 / 141.6`（`AL=2.71`） | 相对 `248k` TG `+16.5%` |
| 并发 `B=4` 真实代码 `4K/256` | `1858 / 176.5`（`44.1/路`） | `4998 / 371.1`（`92.8/路`） | `5022 / 382.6`（`95.7/路`） | `+170.3% PP` / `+116.8% TG` |

### 在 `v0.3.5-post2` 基础上新增的 5 项改动

1. **集成上游 PR #292（`@cghgoe`，rev `933d945a`）**：SM75 原生 WMMA QSA 解码索引核 + 捕获安全 FP8 LUT 预热，使 WMMA paged QSA 注意力进入解码 CUDA Graph（`B=4 TG +40.7%`）。
2. **零系统调用只读共享 `mmap` + OpenMP PLE 聚集与 PageCache 预热**：使用可移植参数（`-O3 -fopenmp`，不绑定特定 CPU 指令集）编译，双 TP 进程共享同一份 OS PageCache、零额外匿名内存（微延迟降 `76x-194x`，端到端降 `0.40 ms/step`，与原版 `preadv` 逐字节一致）；配合 `tools/warm_ple_pagecache.py` 让 `32 GiB 内存` 主机 10 秒内将 `19.1 GiB` PLE 表的 `91%-94%` 驻留内存且零 OOM。
3. **解锁 SM75 GDN 解码核对 TP2（`H=8, HV=16`）与多并发支持**：突破原版硬编码 `TP=4/B=1` 限制，开放 `BV/STAGES/WARPS` 调优（68-72 SM 双卡推荐 `BV=8, WARPS=2`）。
4. **可选 DFlash2 均衡 TP 草稿词表裁剪（`VLLM_DFLASH2_PRUNED_VOCAB_MODE`）**：默认关闭（`off`）；开启 `147k` 仅裁剪草稿提议投影（保留 `100%` 中文、`99.6%` 代码及全部 276 个控制 token，适配 `TP=1/2/4/8`），目标主模型 `248,320` 全词表验证数学完全无损。
5. **可配置 QSA 预填充索引分片阈值（`VLLM_SM75_QSA_INDEXER_MIN_SEQ=8192`）**，并打通 `tools/docker_runtime.sh`（使用原版 `./launcher.sh` 时不再强行覆盖用户设定的 `VLLM_QWEN4_SM75_GDN_WARPS`，并默认开启 PR #293 `VLLM_QWEN4_SM75_FUSED_FRAGMENTS=1`）。

### 硬件与环境通用性说明

| 模块 | 适用范围 | 其他硬件配置建议 |
| --- | --- | --- |
| 增量 Overlay（`Dockerfile.qwen4-tp2-overlay`） | 任意 Linux x86-64 SM75 主机（支持 `v0.3.5-post2` 与 `v0.3.5-post1`） | 使用通用 x86-64 编译选项（`-O3 -fopenmp`）；若底座为 `v0.3.5-post1` 自动补齐 `v0.3.5-post2` 补丁 |
| PLE `mmap` + `warm_ple_pagecache.py` | 任意内存容量（`32 GiB` 或 `>=64 GiB`）与 CPU 核数 | 启动脚本 `PLE_PLACEMENT=auto` 自动按内存切换（`<56 GiB` 用 `ssd` + PageCache 预热，`>=56 GiB` 用 `ram`）；OpenMP 线程自动取 `min(8, 核心数/2)` |
| GDN 解码解锁 + PR #292 + PR #293 | `2x 2080 Ti`、`2x TITAN RTX`、`2x RTX 6000 / T40`、`2x T10`、`4x T10` | 同时兼容 `./launcher.sh` 与 `tools/serve_qwen4_2x2080ti.sh`；16 GiB 显卡（`2x T10`）将 `MAX_BATCHED_TOKENS` 降至 `4096`、`SPARSE_INDEXER_MAX_LOGITS_MB` 设为 `32`；`TP=4` 可尝试 `GDN_DECODE_BV=16 WARPS=4` |
| 草稿词表裁剪（`147k`） | Qwen4（`vocab=248,320`），`TP=1/2/4/8` | 默认 `off`；非 248,320 词表模型自动跳过；日/韩/俄/阿语为主时保持 `off` |
| FlashInfer PCIe IPC AllReduce | NVLink 与支持 P2P 的 PCIe 主板 | 无 P2P 主机将 `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0` 并追加 `--disable-custom-all-reduce`（或用 `./launcher.sh` 自动回退） |

### 3 步快速构建、启动与一键实测

```bash
# 1. 基于官方 v0.3.5-post2 约 1 分钟构建增量优化镜像（底座为 v0.3.5-post1 可加 --build-arg BASE_IMAGE=...:v0.3.5-post1）
docker build --platform linux/amd64 \
  -f docker/sm75/Dockerfile.qwen4-tp2-overlay \
  -t vllm-2080ti-qwen4-tp2-opt:v0.3.5-post2 .

# 2. 复制并修改本地路径（MODEL_DIR、DRAFT_DIR、GPU_DEVICES）后一键启动
cp tools/qwen4_2x2080ti_opt.env.example qwen4_2x2080ti.env
./tools/serve_qwen4_2x2080ti.sh start qwen4_2x2080ti.env

# 3. 零依赖一键测速与验收（仅需 Python 3 标准库，支持 --suite smoke | quick | full）
python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite quick
```

完整 14 轮消融记录（含负向回退项）与调优指南：[docs/qwen4-2x2080ti-tp2-optimization.zh-CN.md](docs/qwen4-2x2080ti-tp2-optimization.zh-CN.md) · [English Guide](docs/qwen4-2x2080ti-tp2-optimization.md)。

---

## 上游 `vLLM 2080 Ti Definitive Edition` 原版说明（Upstream README）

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
