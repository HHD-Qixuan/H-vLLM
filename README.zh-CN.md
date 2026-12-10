<!-- markdownlint-disable MD001 MD041 -->
# vLLM 2080 Ti Definitive（Qwen4 双卡 2080 Ti 深度无损提速版）

[English](README.en.md) | [详细技术方案、全量消融与回退记录](docs/qwen4-2x2080ti-tp2-optimization.zh-CN.md)

基于 [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)（`v0.3.5-post2`）和上游 [vLLM](https://github.com/vllm-project/vllm)（`v0.34.0`），合入 `@cghgoe` 的 [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292)（`933d945a`），面向双 RTX 2080 Ti 22G（TP2）上的 `Qwen4-35B-A3B-NVFP4` 完成两阶段多路线严格无损优化（含 7 组原生 SM75 CUDA 扩展与 0-ULP `FP16-NF12` 无损权重压缩，全部新增 CUDA 核均禁用 `--use_fast_math`）。原项目所有许可证、署名和文档完整保留在下方。

## 实测速度（双 RTX 2080 Ti 22G，250W，NVLink，FP8 KV）

默认配置开启 0-ULP `FP16-NF12`（`all_dense + HC=1`）与 Phase 2 全套无损算子；对比基线 `ckpt00_base` 为已合入 PR #292 与初版 5 项优化的 `v0.3.5-post2` 镜像。全部改动均通过算子级 0-ULP / FP64 校验、多参考 KL 与贪心 token 一致性校验、66.7K（>64K）大海捞针、思考解析与工具调用验收。

### 1. 开启 DFlash2 投机解码（`K=7`，`147k` 裁剪草稿头）

| 测试场景 | 预填充速度（Prefill） | 生成速度（Decode） | 单步耗时 / 平均接收 | 相对 `ckpt00_base`（Decode） |
| --- | ---: | ---: | ---: | ---: |
| 合成 4K 输入 / 128 输出 | `6409.3 tok/s` | `607.7 tok/s` | `13.06 ms` / `AL=8.00` | `465.5 -> 607.7`（`+30.6%`） |
| 合成 32K 输入 / 512 输出 | `5897.8 tok/s` | `615.9 tok/s` | `12.96 ms` / `AL=7.98` | `471.8 -> 615.9`（`+30.5%`） |
| 真实代码 4K 输入 / 512 输出 | `5665.8 tok/s` | `345.4 tok/s` | `13.33 ms` / `AL=4.60` | `278.3 -> 345.4`（`+24.1%`，单步 `-25.9%`） |
| 真实代码 32K 输入 / 512 输出 | `5782.4 tok/s` | `349.2 tok/s` | `13.30 ms` / `AL=4.67` | `258.1 -> 349.2`（`+35.3%`，单步 `-24.8%`） |
| 中文技术 4K 输入 / 512 输出 | `5702.3 tok/s` | `202.5 tok/s` | `13.07 ms` / `AL=2.65` | 单步 `17.66 -> 13.07 ms`（`-26.0%`） |
| 4 并发代码（4K / 256） | `5798.8 tok/s` | `460.5 tok/s` | `39.36 ms` / `AL=4.56` | `431.0 -> 460.5`（单路 `115.1 tok/s`） |

### 2. 关闭草稿，纯主模型解码（`T=1` 无草稿）

| 测试场景 | `ckpt00_base` 基线 | Phase 1 零 PP 损（`NF12=off`） | Phase 1 全量 NF12 | Phase 2 极限无损（当前默认） | 相对 `ckpt00_base` 提升 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 短上下文（256 / 512） | `89.15 tok/s`（`11.22 ms`） | `101.99 tok/s`（`9.80 ms`） | `115.50 tok/s`（`8.66 ms`） | `139.43 tok/s`（`7.17 ms`） | `+56.4%` |
| 合成 4K / 512 | `88.36 tok/s` | `100.65 tok/s` | `113.91 tok/s`（`8.78 ms`） | `137.17 tok/s`（`7.29 ms`） | `+55.2%` |
| 真实代码 4K / 32K | `88.16 / 87.16 tok/s` | `99.65 / 99.34 tok/s` | `112.27 / 112.11 tok/s` | `135.95 / 135.02 tok/s` | `+54.2% / +54.9%` |
| 中文技术 4K / 512 | `87.82 tok/s` | `99.72 tok/s` | `112.42 tok/s`（`8.90 ms`） | `136.02 tok/s`（`7.35 ms`） | `+54.9%` |
| 4 并发无草稿（4K / 256） | `241.31 tok/s` | `262.33 tok/s` | `282.73 tok/s`（单路 `70.7`） | `314.73 tok/s`（单路 `78.7`） | `+30.4%` |

### 3. 显存、Prefill 回升与严格质量校验说明

- **Prefill 回升与 KV 池**：Phase 2 合并 128B `uint4` 共享内存暂存 NF12 解码与融合 `qsa_prepare` 后，`4K` Prefill 较 Phase 1 全量 NF12 回升并超过基线（`T=1 S4K PP`：`6029.9 -> 6276.0 tok/s`，基线 `6168.2`；`T=8 S4K PP`：`6230.1 -> 6409.3 tok/s`，基线 `6282.6`），同时 `32K` Prefill 保持稳态（`5782–5898 tok/s`）。代价是新增异步 PLE 与每流 NF12 暂存缓冲约占用 `~170–190 MiB/卡` 显存，当前可用 KV 池为 `T=1: 6.51 GiB / 1,088,467 tokens`（262K 并发 `4.15x`），`T=8: 5.34 GiB / 685,730 tokens`（262K 并发 `2.62x`）。
- **NF12 4 档无损切换**：运行时仍可在 `.env` 的 `EXTRA_ENVS` 中切换 `VLLM_SM75_NF12_MODE=all_dense / lm_head_only / off` 与 `VLLM_SM75_NF12_HC=1 / 0`（代码层默认 `off`，不影响其他模型与 `./launcher.sh`），无需重编镜像。
- **如实质量与 KL 校验**：
  - 相对 Phase 1 无压缩基线（`ckpt-pre-compress`）和 Phase 1 NF12（`ckpt-nf12-decode-boost`），当前镜像在 `T=1` 与 `T=8` 模式下 `kl_en / kl_code / kl_zh` 均实现 `48/48`（3 组各 `16/16`）贪心 token 完全一致，`kl_code` 首步 KL 为 `1.4e-6 – 2.2e-6`；同一镜像内 `T=8 DFlash2` 与 `T=1` 纯解码同样 `48/48` 完全一致（`kl_en / kl_zh` 首步 KL 为 `0.0`）。
  - 相对初始基线 `ckpt00_base`（SM75 FP32 累加 HC v3 合入前），`kl_code`（`16/16`，`step0_kl=1.96e-6`，`mean_kl=6.74e-5`）与 `kl_zh`（`16/16`，`step0_kl=2.02e-3`）完全一致，`kl_en` 在第 7 个 token 处出现近概率平局分叉（`7/16`，`step0_kl=6.90e-3`），源于 HC v3 从 cuBLAS FP16 累加改为更接近 FP64 真值的 FP32 累加（误差降 4–16 倍）。
  - 功能验收：`66,752 tokens`（>64K）大海捞针 PASS（`11.93 s`，端到端约 `5596 tok/s`）、思考模式（`reasoning-parser qwen4`）PASS、工具调用（`tool-call-parser qwen4`）PASS。

## 用到的核心技术方法（全部严格无损）

1. **原生 SM75 Warp 特化 Tensor Core NVFP4 MoE（`sm75_nvfp4_moe.cu`）**：直接原地读取 Marlin 重排后的 NVFP4 权重与 `S0E5M3` scale，基于 `mma.sync.aligned.m16n8k8` 实现专用小批路由专家核（不增显存、不重排权重），`M=1` 算子级较 Marlin 快 `2.24x`、`M=8` 快 `1.28x`，端到端纯解码提升 `+7.9 tok/s`（`-0.52 ms`），DFlash2 单步降 `0.49 ms`。
2. **SM75 FP16 融合 `qsa_prepare` 与精确软件 FP8 E4M3FN 写入（`qsa_prepare.py`、`qsa.py`、`qsa_indexer.py`）**：用 exact IEEE-754 RNE 饱和软件转换（覆盖全部 65,536 种 FP16 位型，0/65,536 误差）替代不支持 SM75 的硬件 FP8 指令，将 10 层 QSA 准备阶段 150+ 次零散启动压缩为 10 次单核 Triton 启动（算子提速 `14.16x` @ `T=1`、`7.30x` @ `T=8`）。
3. **TP2 NVLink IPC 融合通信与 DFlash2 单核 scale 同步（`sm75_ipc_ops.cu`、`sm75_ipc_bridge.py`）**：将 `AllReduce + HC Combine + GroupedGemmaRMSNorm` 融合为单核 NVLink IPC 原地算子（带内 `+0.0 -> -0.0` 哨兵消除额外栅栏）；实现直连 P2P 2D AllGather、单核 TP2 `topk1` 归约与单核 DFlash2 精确整数指数同步（`2.58 us/次`），并在 `_dflash2_grouped_conv_kernel` 内折叠 `1/32` 缩放。
4. **0-ULP 逐比特无损权重压缩 `FP16-NF12` + 融合路由/共享专家 + 合并解压缩（`nf12_sm75.cu`、`nf12_linear.py`）**：定长 12-bit 超原子加逃逸表（逃逸率 `0.43%–1.82%`，逐比特可逆），在寄存器内零分支直连 `M=1` GEMV 与 `mma.sync.m16n8k8`；Phase 2 新增 NF12 单核 `Router+TopK`（256 专家取 Top-8）、双核原地累加 `Shared Expert`（`nf12_gate_up_silu` + `nf12_down_scaled_add`）、每 CUDA Stream 独立 Prefill 暂存缓冲（消除 `default_stream` 与 `aux_stream` 并发写覆盖竞态）及 4-warp 共享内存合并 128B `uint4` Prefill 解码核（实测 `446.3 GB/s` 读写带宽，0-ULP 一致）。
5. **零同步 GPU 触发异步 PLE 工作线程与多缺失并发预取（`sm75_async_ple.cu`、`ple_mmap_gather.cpp`）**：以 pinned-memory 环形队列由 GPU 核直接触发后台 PLE 查表并写回显存，消除 CPU 同步气泡；将无锁热行缓存翻倍至 262,144 槽位（`35.6 MB/进程`）并支持多缺失并发预取，适配 32G 内存主机无需 `cpu_offload`。
6. **GDN 跨步零拷贝与 2 核贪心拒绝采样快路径（`fused_sigmoid_gating.py`、`qwen_gdn_linear_attn.py`、`rejection_sampler.py`）**：通过 `out=` 原地写回与跨步读取消除 GDN 解码中 60 次 `sm75_packed_qkv_split` / `sm75_pack_ba` 拷贝启动（`T=1..32` 逐比特 0-ULP）；DFlash2 贪心验证合并为 2 核快路径，消除多轮零散张量启动。
7. **Phase 1 保留项与 PR #292**：SM75 原生融合 FP16 HyperConnection v3（`sm75_hc.cu`）、`is_padding` 感知确定性 MoE TopK+Align（`sm75_moe_ops.cu`）、PR #292 WMMA QSA 解码核进 CUDA Graph、TP2 GDN 解码调优（`BV=8, WARPS=2, STAGES=1`）、`147k` 裁剪草稿头与 QSA 预填充 `8192` 阈值。

## 3 步直接跑和测

```bash
# 1. 基于官方 v0.3.5-post2 约 2 分钟打上增量层并编译 SM75 CUDA 核
#    若本地底座是 v0.3.5-post1，加 --build-arg BASE_IMAGE=ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post1
docker build --platform linux/amd64 -f docker/sm75/Dockerfile.qwen4-tp2-overlay -t vllm-2080ti-qwen4-tp2-opt:v0.3.5-post2 .

# 2. 填好模型路径和显卡号后启动（默认开启 NF12 全量档，可在 env 文件中切 4 档）
cp tools/qwen4_2x2080ti_opt.env.example qwen4_2x2080ti.env
./tools/serve_qwen4_2x2080ti.sh start qwen4_2x2080ti.env

# 3. 零依赖一键测速（只要 Python 3，可选 smoke / quick / full）
python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite quick
```

## 其他机器怎么改

- **内存**：默认 `PLE_PLACEMENT=auto`，小于 56G 自动走 `ssd` + 页缓存预热，大于等于 56G 直接进内存。
- **其他 SM75 卡**：TITAN RTX / RTX 6000 / T40 24G 可直接套用；16G 卡（2x T10）把 `MAX_BATCHED_TOKENS` 改 `4096`、`SPARSE_INDEXER_MAX_LOGITS_MB` 改 `32`；4 卡（4x T10）把 `TP_SIZE` 改 `4`，尝试 `GDN_DECODE_BV=16 WARPS=4`。
- **无 P2P 主板**：设 `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0` 并加 `--disable-custom-all-reduce`，或直接用 `./launcher.sh`（会自动回退）。

---

## 原版上游说明（weicj/vLLM-2080Ti-Definitive）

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
