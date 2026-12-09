<!-- markdownlint-disable MD001 MD041 -->
# ⚡ vLLM 2080 Ti Definitive Edition（Qwen4 SM75 TP2 深度优化分支）

语言：[English](README.md) | 简体中文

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

## 上游 `vLLM 2080 Ti Definitive Edition` 原版说明

![vLLM 2080 Ti Definitive Edition 题图](docs/assets/vllm-2080ti-definitive-title.jpeg)

面向双 RTX 2080 Ti 及其他 SM75 GPU 的 vLLM 专用推理运行时，包括 Tesla
T10/T40/T4、TITAN RTX 和 Quadro RTX 6000/8000。

这个硬件定向 fork 维护复现上述 Turing 推理栈所需的 SM75 补丁、launcher
profile 和验证资料。它基于上游 vLLM。再发布派生版本时必须保留上游许可证、上游署名以及
`github.com/weicj` 的项目署名。

欢迎在 [Discord 交流群](https://discord.gg/VFqVVySdMS) 分享使用体验、提出功能请求，
以及交流部署和运行问题。

![0.2.x 单请求推理速度演示](docs/assets/vllmspeed_dflash.gif)

当前版本为 `v0.3.5-post2`，分支为 `0.3.x`，基于官方 vLLM Docker 镜像
`vllm/vllm-openai:v0.34.0`。 [上游发行版](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)

仓库维护 SM75 补丁、FlashQLA 扩展、启动脚本和硬件 profile。

0.3.x 分支起，使用 Docker 部署。需要宿主机原生构建的用户可使用 [0.2.x 发行版](https://github.com/weicj/vLLM-2080Ti-Definitive/releases/tag/v0.2.2-post3)。

版本记录：[CHANGELOG.md](CHANGELOG.md)

## 💡 主要支持架构

本项目的运行时覆盖 NVIDIA Turing（SM75，CUDA 计算能力 7.5）全系列显卡。
可按单卡显存和卡数选用已有实测的 Profile 作为起点。

- **单卡 16 GiB** 包括 Tesla T10、Tesla T4 和 Quadro RTX 5000。按卡数参考 T10 的配置指南。[2 x T10](profiles/2xT10/README.zh-CN.md) · [4 x T10](profiles/4xT10/README.zh-CN.md) · [8 x T10](profiles/8xT10/README.zh-CN.md)
- **单卡 24 GiB** 包括 TITAN RTX、Quadro RTX 6000 和 24 GiB 版 Tesla T40。双卡可参考 [2 x 2080 Ti Profile 指南](profiles/2x2080Ti/README.zh-CN.md)。

| 指标 | 2 x 2080Ti 22G | 2 x T10 16G | 4 x T10 16G |
| --- | ---: | ---: | ---: |
| 张量并行 | TP2 | TP2 | TP4 |
| CUDA 核心总数 | 8,704 | 7,168 | 14,336 |
| Tensor Core 总数 | 1,088 | 896 | 1,792 |
| 理论稠密 FP16 Tensor 算力 | 227.7 TFLOPS | 182.4 TFLOPS | 364.7 TFLOPS |
| 总显存 | 44 GiB | 32 GiB | 64 GiB |
| 总显存带宽（理论） | 1,232 GB/s | 806.5 GB/s | 1,613.1 GB/s |
| Ring All-Reduce 理论累计带宽 | 100 GB/s（NVLink NV2） | 31.5 GB/s（PCIe 3.0 x16 P2P） | 63.0 GB/s（PCIe 3.0 x16 P2P） |
| Qwen3.8-27B 每解码 token 的总归约流量 | 2.50 MiB | 2.50 MiB | 7.50 MiB |
| 每 token 的链路传输时间下限 | 26.2 µs | 83.2 µs | 124.8 µs |
| 每 token 的 FP16 归约加法时间下限 | 23 ns | 29 ns | 43 ns |
| 推荐配置 | [Profile 指南](profiles/2x2080Ti/README.zh-CN.md) | [Profile 指南](profiles/2xT10/README.zh-CN.md) | [Profile 指南](profiles/4xT10/README.zh-CN.md) |

## ⚡ 性能亮点

### Qwen4-35B-A3B

**12 月 7 日更新** · v0.3.5 · 4 × T10 FP8权重下测试

- **上下文扩大** · 单路启动 KV 总量 424,307 → 872,261 token（增长 105.6%）。
- **预填充加快** · 单路 4K/128 prefill 3,058 → 6,739 tok/s（提升 120.4%）。
- **解码加快** · 单路 4K/128 decode 273 → 360 tok/s（提升 31.5%）。
- **长文吞吐更稳定** · 单路 100K/512 相对 4K/128，prefill 降幅 26.8% → 17.3%，decode 降幅 16.3% → 15.3%。
- **三路并发吞吐提升** · 4K/128 总 prefill 4,032 → 5,922 tok/s（+46.9%）。

<details>
<summary>展开测速数据</summary>

| 硬件 | 权重 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | NVFP4 | **1 x 1M** | 1 | 待复测 | 待复测 |
| 2 x T10 16G | INT4 | **1 x 420K** | 1 | 4985 / 360 | 4019 / 324 |
| 4 x T10 16G | NVFP4 | **1 x 1M** | 1 | 6352 / 365 | 5447 / 326 |
| 4 x T10 16G | NVFP4 | **2 x 524K** | 2 | 5417 / 645 | 4657 / 569 |
| 4 x T10 16G | NVFP4 | **4 x 262K** | 4 | 4548 / 784 | 3977 / 645 |
| 4 x T10 16G | FP8 | **1 x 850K** | 1 | 6739 / 359 | 5727 / 320 |
| 4 x T10 16G | FP8 | **2 x 360K** | 2 | 6079 / 578 | 5810 / 538 |
| 4 x T10 16G | FP8 | **3 x 200K** | 3 | 5921 / 723 | 5817 / 691 |

T10 成绩来自 v0.3.5 候选运行时。四卡指南列出启动 KV 容量、分块及完整配置。 [4 x T10 Profile](profiles/4xT10/qwen4-35b-a3b/README.zh-CN.md)

</details>

### Qwen3.8-27B

<details>
<summary>展开测速数据</summary>

| 硬件 | 权重 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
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
<summary>展开测速数据</summary>

| 硬件 | 权重 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 x T10 16G | NVFP4 | **3 x 240K** | 1 | 3080 / 257 | 2292 / 233 |
| 8 x T10 16G | NVFP4 | **3 x 240K** | 3 | 2848 / 498 | 2245 / 445 |

[Profile 与测速配置](profiles/8xT10/qwen38-flash-next/README.zh-CN.md)

</details>

### Inkling 2 Mini

<details>
<summary>展开测速数据</summary>

| 硬件 | 权重 | 上下文 | 测速并发 | 4K/128 吞吐 | 32K/512 吞吐 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 x 2080Ti 22G | NVFP4 + MXFP8 | **1 x 870K** | 1 | 2793 / 275 | 2580 / 207 |
| 2 x 2080Ti 22G | NVFP4 + MXFP8 | **4 x 140K** | 4 | 2736 / 594 | 2427 / 369 |
| 2 x T10 16G | NVFP4 + MXFP8 | **1 x 262K** | 1 | 2465 / 237 | 2418 / 174 |
| 2 x T10 16G | NVFP4 + MXFP8 | **2 x 176K** | 2 | 2370 / 384 | 2108 / 238 |
| 4 x T10 16G | NVFP4 + MXFP8 | **1 x 1M** | 1 | 3729 / 290 | 3480 / 232 |
| 4 x T10 16G | NVFP4 + MXFP8 | **2 x 512K** | 2 | 3398 / 444 | 3353 / 338 |
| 4 x T10 16G | NVFP4 + MXFP8 | **4 x 250K** | 4 | 2966 / 653 | 2992 / 427 |

</details>

### 测速说明

吞吐按 prefill / decode 显示，单位为 tok/s。并发解码统计共同解码窗口内的总吞吐。
Qwen4 的 T10 测试中，每路请求均为 4K/128 或 32K/512。Prefill 吞吐用全部输入 token 数除以从首个请求发出到所有请求收到首 token 的耗时。双 2080 Ti 的 Qwen4 配置待用 v0.3.5 复测。 [双 2080 Ti Profile](profiles/2x2080Ti/qwen4-35b-a3b/README.zh-CN.md)
Qwen 和 Inkling 使用 DFlash2（`n=7`）。项目实测的 DFlash2 和 DSpark 数据采用草稿高接受率的合成续写输入。
真实任务的解码速度取决于实际接受率。

## 实验性功能

### GGUF

在 SM75 显卡上用 vLLM 运行 Qwen3.8 Flash Next 和 DeepSeek V4.1 Flash 1017 Coder 的低比特 GGUF 权重，评估有限显存下的可用上下文和吞吐。 [Qwen3.8 Flash Next 指南](profiles/experimental/qwen38-flash-next-gguf/README.zh-CN.md) · [DeepSeek V4.1 Flash 1017 Coder 指南](profiles/experimental/deepseek-v41-flash-1017/README.zh-CN.md)

### Qwen4-35B-A3B 循环模式

让 Qwen4 用同一套权重执行三轮前向，评估输出质量是否改善，以及对吞吐和 KV 显存占用的影响。 [循环配置与实测](profiles/experimental/qwen4-35b-a3b-loop/README.zh-CN.md)

### Qwen4-35B-A3B DCP1

在四卡 T10 上停用解码上下文分片，对照 DCP2，评估省去 DCP 通信能带来多少解码收益，以及会损失多少上下文容量。 [DCP1 配置与实测](profiles/experimental/qwen4-35b-a3b-dcp1/README.zh-CN.md)

## 🚀 构建与启动

克隆仓库。

```bash
git clone https://github.com/weicj/vLLM-2080Ti-Definitive.git
cd vLLM-2080Ti-Definitive
```

### 拉取 GHCR 预构建镜像

在运行 Launcher 的同一终端进入仓库目录，执行以下命令。镜像标签会从当前仓库的 `VERSION` 文件读取。

```bash
export VLLM_DOCKER_IMAGE="ghcr.io/weicj/vllm-2080ti-definitive:v$(cat VERSION)"
docker pull "$VLLM_DOCKER_IMAGE"
```

### 本地构建镜像

```bash
./build.sh
```

可设置 `VLLM_DOCKER_MIRROR`，通过国内 Docker 镜像拉取相同 digest 的官方底座。
构建中的 GitHub 和 Python 包下载仍使用各自的来源。

```bash
VLLM_DOCKER_MIRROR=docker.m.daocloud.io ./build.sh
```

本地构建需要启用 BuildKit 的 Docker 和 Buildx 插件。构建使用
[锁定的官方镜像](PROJECT_RELEASE.env)提供的 Torch 和 CUDA，应用 SM75 补丁、编译 FlashQLA，
并加入 Qwen4 35B-A3B、Inkling 2 Mini、Qwen Flash Next 和 DeepSeek V4.1 Coder 支持。

### 更新与启动

运行这两种镜像均需要 NVIDIA Container Toolkit 和兼容 CUDA 13.0 的 NVIDIA 驱动。
Python、PyTorch 和 CUDA 用户态依赖由镜像提供。

运行 `./update.sh` 更新。Git 工作树对跟踪分支执行快进更新，归档安装查找稳定的
0.3.x Release。脚本保留本地缓存、虚拟环境、日志和 `profiles/local`，
并询问是否运行 `build.sh`。使用 GHCR 时，可跳过本地构建，更新后重新执行上面的拉取命令。

启动和管理服务。

```bash
./launcher.sh
```

交互式 launcher 可选择 target 与 DFlash draft 权重、应用 Profile、设置 GPU 和
TP/PP 拓扑、选择启动模式与网络配置，并在启动时自动完成健康检查和 smoke 测试；
也可以在菜单中停止已启动的服务。

在 **Profile → Edit current runtime parameters → PLE placement** 中可选
`auto`、`ram` 或 `ssd`。Qwen4 35B-A3B 默认自动判断，扣除 Engram 表的
大小后还剩至少 32 GiB 可用内存时使用锁页主存，否则从 SSD 按需读取。
Qwen Flash Next 默认从 SSD 读取。自动化启动可用 `--ple-placement`。

![0.2.x launcher.sh 交互式主菜单](docs/assets/launcher-main-menu.png)

自动化部署可使用非交互参数：

```bash
MODEL_DIR=/path/to/Qwen3.8-27B-INT4 \
PROFILE=2xT10/qwen38-27b/w4a16/mtp3-fp8kv-1x262K-text-only.env \
MODE=fast GPU_DEVICES=0,1 TP_SIZE=2 \
NON_INTERACTIVE=1 ./launcher.sh
```

使用 `./launcher.sh --print-config` 预览路线。自动化部署见
[非交互启动说明](docs/non-interactive-launch.zh-CN.md)。

## 🧭 Profile 与推荐路线

目录结构和路线字段见 [Profile 指南](profiles/README.zh-CN.md)。

有多个权重版本的模型使用 `profiles/<硬件>/<模型>/<权重>/`。
启动模式默认为 `MODE=fast`，可以由 launcher 或 profile 显式设置。

可用模式：

- `normal`：稳定的日常部署模式。
- `fast`：用于已验证路线的更高性能模式，也是默认模式。
- `aggressive`：性能最高，但质量风险也最高。
- `safe`：用于排障和兼容性的保守回退模式。

Profile 只选择路线参数。GPU、端口、target 与 draft 模型路径、chat template 和
reasoning 默认值由 launcher 统一管理。

## 🛠️ 目标硬件

- 两张经 NVLink 连接的 RTX 2080 Ti 22 GB
- 两张通过 PCIe 连接的 16 GiB Tesla T10（TP=2 Profile）
- 四张通过 PCIe 连接的 16 GiB Tesla T10（TP=4 Profile）
- 八张通过 PCIe 连接的 16 GiB Tesla T10（TP=8 Profile）
- NVIDIA Turing / SM75，已验证的 tensor parallel size 为 2、4 和 8

其它 Turing 显卡仍需针对显存容量、PCIe/NVLink 拓扑、模型 head dimension、
KV cache dtype 和 CUDA Graph 行为独立验证。

## ❓ 硬件 Q&A

**需要什么样的卡间互联？**

推荐 NVLink。PCIe P2P 是底线，但没有 NVLink 时不能把窄 PCIe 链路直接视为已验证
替代方案；应先确认 P2P，再按实际主机拓扑测试。

**需要很强的 CPU 或很多内存吗？**

不需要高端 CPU，但现代单核性能和较低的平台延迟很重要。更多内存主要帮助构建、
下载和 compile cache；即使 GPU 相同，老旧 CPU 平台也可能降低 decode 吞吐。

**可以混用 11 GB 和 22 GB Turing 卡吗？**

不建议用于文档中的 27B/35B TP=2 路线。TP 会受到较小 rank 显存的限制。更好的
候选是成对的高显存 TU102 卡，例如 TITAN RTX、Quadro RTX 6000 或 Quadro RTX
8000，并且要有 NVLink 或确认可用的 PCIe P2P，之后仍需独立验证 profile。

**应该使用哪些 CUDA 和 PyTorch 版本？**

0.3.x 使用官方镜像内的 CUDA 13.0 和 PyTorch。宿主机需要兼容的 NVIDIA 驱动、Docker、NVIDIA Container Toolkit 和 Python 3。性能表记录了具体的测试版本。

**还有哪些硬件风险？**

注意散热、供电稳定性，以及模型和编译缓存所需的 SSD 空间。长 prefill 或反复
CUDA Graph/AOT 编译时降频很容易被误判为软件性能回退。

## 🔗 相关项目

- [2080Ti-LLM-Toolbox](https://github.com/weicj/2080Ti-LLM-Toolbox)：双 2080 Ti
  模型路线、benchmark 汇总、模型记录和运行建议的配套工具箱。本仓库聚焦于补丁后
  的 vLLM runtime。

## 🙏 致谢 / 上游项目

本仓库是基于上游 vLLM 的硬件定向 fork，遵循 Apache-2.0 许可证，提供 SM75 运行时
补丁、启动 profile 和验证资料。[上游 vLLM](https://github.com/vllm-project/vllm)

当前使用或集成的加速组件包括：

- [vLLM](https://github.com/vllm-project/vllm)：基础推理引擎和 serving 框架。
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer)：attention、sampling
  和量化 kernel 路线。
- [QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA)：上游 Gated DeltaNet /
  Qwen hybrid linear-attention 实现。
- [weicj/FlashQLA-SM70-SM75](https://github.com/weicj/FlashQLA-SM70-SM75)：
  SM70/SM75 适配版本，用于已验证的 Qwen prefill 路线。
- TurboQuant、Marlin、CUTLASS、Triton 以及 vLLM 相关 kernel。

本项目将 Inkling 2 Mini 的上游实现移植到 vLLM v0.34.0，并采用 lvb-s 的 SM75 适配。
[上游实现](https://github.com/vllm-project/vllm/pull/69028) ·
[社区 SM75 移植](https://github.com/lvb-s/vllm-inkling-sm75)

上游更新合入后，仍会在本 fork 的 SM75 范围内重新验证。
