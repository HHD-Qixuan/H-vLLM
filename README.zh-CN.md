# hhd_vllm（严格无损极致推理发行版）

[English](README.en.md) | [详细技术方案、KL 审计与 SuperGPQA 评测](docs/qwen4-2x2080ti-tp2-optimization.zh-CN.md) | [更新日志](CHANGELOG.md)

**hhd_vllm** 致力于在保证输出精度与质量严格可靠的前提下，沉淀可复用的**严格无损底层推理加速方法**（0-ULP 无损权重压缩、精确剪枝采样器、单核融合算子与零同步通信），把本地 GPU 推理速度推到硬件极限。

- **当前已验证范围（请务必注意）**：目前**仅针对双 RTX 2080 Ti 22GB（SM75 / NVLink / TP2）这一套硬件和 `Qwen4-35B-A3B-NVFP4`（含可选 `DFlash2` 草稿）这一模型完成了端到端适配与实测验收**，其他显卡（如 30/40/50 系）与其他模型**尚未适配与实测**。全部定制算子均受 `SM75` 能力门控保护，在非 2080 Ti 显卡上会自动安全回退上游默认路径而不会崩溃；后续计划基于同一套无损加速思路逐步向 RTX 30 系（Ampere）及更多模型扩展，欢迎社区共建。
- **底座与合规**：基于上游 [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)（已同步至 `v0.3.5-post4`）和官方 [vLLM](https://github.com/vllm-project/vllm)（`v0.34.0`）深度魔改，直接读取官方原版权重文件（不改写权重格式），全部 11 个原生扩展均禁用 `--use_fast_math`（严格 IEEE-754 + FP32 累加），完整保留上游许可证与论文/项目署名。

当前版本：**`v0.3.5-post4-opt4`**（基于上游 `v0.3.5-post4` 单层干净构建）。

## 实测对比：上游原版 `v0.3.5-post4` vs 当前最新版 `v0.3.5-post4-opt4`

同机实测环境：`2x RTX 2080 Ti 22GB`（SM75，NVLink NV2，TP2，功耗墙 `250 W`）、`AMD EPYC 7302`、`31.17 GiB` 内存、FP8 KV；上游基线为未改动的 `weicj/vLLM-2080Ti-Definitive v0.3.5-post4`（按上游默认 `2x2080Ti 4x262K` 配置并同样预热 PLE 页缓存）。

### 1. 关闭草稿，纯主模型解码（`T=1` 无草稿）

| 测试场景 | 上游原版 `v0.3.5-post4`（PP / TG / 延迟） | 当前最新版 `v0.3.5-post4-opt4`（PP / TG / 延迟） | Decode 提速 |
| --- | ---: | ---: | ---: |
| 短上下文（256 / 512） | `-` / `88.97 tok/s`（`11.24 ms`） | `-` / `179.96 tok/s`（`5.56 ms`） | `+102.3%` |
| 合成 4K / 512 | `6123.6` / `86.59 tok/s`（`11.55 ms`） | `6169.9` / `177.28 tok/s`（`5.64 ms`） | `+104.7%` |
| 真实代码 4K / 512 | `3064.6` * / `86.09 tok/s`（`11.62 ms`） | `5736.7` / `175.81 tok/s`（`5.69 ms`） | `+104.2%` |
| 真实代码 32K / 512 | `5239.9` / `85.22 tok/s`（`11.73 ms`） | `5777.2` / `173.72 tok/s`（`5.76 ms`） | `+103.8%` |
| 中文技术 4K / 512 | `5744.1` / `86.06 tok/s`（`11.62 ms`） | `5821.2` / `175.30 tok/s`（`5.70 ms`） | `+103.7%` |

`*` 上游默认 `MAX_BATCHED_TOKENS=4096`，4K 代码样本实际 4,119 tokens 触发两段分块预填充与首次 JIT。

- **全采样器一致高速（`T=1` 无草稿，256 tok）**：8 组日常采样配置实测 **`162.85 – 177.89 tok/s`**（`T=0` 贪婪 `177.60`、`T=0.7` 纯采样 `177.89`、`min_p=0.05` `176.71`、全惩罚组合 `171.33`、`top_p=0.95 + top_k=20` `163.39`、无种子随机 `163.41`、`presence=1.5 + top_k=20` `163.07`、`top_p=0.95` `162.85 tok/s`）。

### 2. 开启 DFlash2 投机解码（`K=7`）

| 测试场景 | 上游原版 `v0.3.5-post4`（PP / TG / 单步） | 当前最新版 `v0.3.5-post4-opt4`（PP / TG / 单步） | Decode 提速 |
| --- | ---: | ---: | ---: |
| 合成 4K 输入 / 128 输出 | `6247.3` / `414.19 tok/s`（`19.16 ms`） | `6229.6` / `662.55 tok/s`（`11.98 ms`，`AL=8.00`） | `+60.0%` |
| 合成 32K 输入 / 512 输出 | `5450.5` / `414.08 tok/s`（`19.28 ms`） | `5944.7` / `671.08 tok/s`（`11.90 ms`，`AL=8.00`） | `+62.1%` |
| 真实代码 4K 输入 / 512 输出 | `5550.0` / `226.93 tok/s`（`19.41 ms`） | `5553.2` / `383.27 tok/s`（`12.35 ms`，`AL=4.80`） | `+68.9%` |
| 真实代码 32K 输入 / 512 输出 | `5326.8` / `228.68 tok/s`（`19.77 ms`） | `5835.5` / `365.18 tok/s`（`12.27 ms`，`AL=4.52`） | `+59.7%` |
| 中文技术 4K 输入 / 512 输出 | `5759.3` / `144.66 tok/s`（`19.20 ms`） | `5617.5` / `219.72 tok/s`（`12.11 ms`，`AL=2.67`） | `+51.9%` |

### 3. 质量与无损验收（KL 审计 + SuperGPQA 公开题库 + 全功能）

- **20 提示词无前缀缓存 KL 审计（对比未改动上游 `v0.3.5-post4`）**：
  - 当前版 `C=1` 对比未改动上游 `C=1`：Decode 中位 KL `6.83e-4`、全步中位 KL `7.96e-4`、单步 top-1 一致率 **`98.21%`（`274/279`）**、16 token 全一致 **`15/20`**（`kl_code` 首步 `1.96e-6` 与 `kl_zh` 均 16/16 全一致）。
  - 对照参考：未改动上游自身重复跑两遍（`C=1`）为 `14/20` 全一致 / `97.76%` top-1；未改动上游自身并发 `B=2` vs `C=1` 为 `13/20` 全一致 / `97.32%` top-1 / 中位 KL `1.00e-3`。当前版相对上游的偏差低于上游自身批间浮点抖动。
- **公开题库 SuperGPQA 配对实测（全 13 学科门类分层抽样 130 题 × 贪婪与日常采样 = 260 题次，单流无草稿 `C=1`）**：
  - **贪婪解码（`T=0.0`）**：未改动上游 `70/130`（`53.85%`，`408.1 s`） vs 当前版 **`77/130`（`59.23%`，`238.0 s`）**（McNemar `p=0.1671`，快 `1.71x`）。
  - **日常全过滤采样（`T=0.6, top_p=0.95, top_k=20, min_p=0.05, presence_penalty=0.5, seed=42`）**：未改动上游 `72/130`（`55.38%`，`439.3 s`） vs 当前版 **`71/130`（`54.62%`，`199.1 s`）**（McNemar `p=1.0000`，快 `2.21x`）。
  - **合计（260 题次）**：当前版 **`148/260`（`56.92%`，`437.1 s`）** vs 未改动上游 `142/260`（`54.62%`，`847.4 s`），无统计学显著精度下降（`p=0.4296`），端到端快 `1.94x`。如实说明：当前版在两组中各有 1 题触及 2048 token 输出上限截断（1 题仍答对、1 题答错），上游 0 题截断。
- **全功能验收**：多模态 PNG 识图 PASS（`0.24 s`）、思考模式（`reasoning-parser qwen4`）PASS、工具调用（`tool-call-parser qwen4`）PASS、真 >64K 大海捞针（`66,752` prompt tokens）PASS（无草稿 `12.34 s` / DFlash2 `12.10 s`）。
- **显存与 KV 池代价如实披露**：因开启 `MAX_BATCHED_TOKENS=8192`、Exact LMHead 4-bit 索引缓冲、按流隔离 NF12 暂存缓冲与异步 PLE 缓存，当前实测可用 KV 池为 `T=1: 6.47 GiB / 1,082,768 tokens`（262K 并发 `4.13x`）、`T=8: 5.32 GiB / 687,328 tokens`（262K 并发 `2.62x`），低于上游 `4096` 分块默认配置（`7.48 GiB / 1,251,832` 与 `6.40 GiB / 841,791`）。

## 当前优化范围与待后续优化清单

- **当前已完成重点**：面向 `Qwen4-35B-A3B` 的**单并发 Decode（解码）严格无损优化**（纯主模型 `T=1` 与 DFlash2 `T=8`，全采样器覆盖）。
- **待后续优化清单**：
  1. **草稿 / 一次多 token 专项优化**：当前 DFlash2 仅复用底层提速，后续针对中文与代码接受率做专项优化。
  2. **Prefill（预填充）专项优化**：目前尚未开展 Prefill 专项极限优化（维持与上游持平或略优），列为后续重点。
  3. **多并发性能专项优化**：目前尚未针对多并发调度与批处理算子做专项优化（因此上方主表暂不展示多并发成绩），列为后续重点。
  4. **更多显卡架构与高保真/无损模型扩展**：将已验证的无损方法（`NF12`、`Exact MIPS`、单核融合通信与算子）逐步推广到 30 系（Ampere）等更多显卡、更多 Qwen4 系列及其他主流模型。

## 版本更新记录

- **`v0.3.5-post4-opt4`（当前最新版）**：单层源码架构彻底清洗（7 层叠层收拢为 1 个干净补丁 + 11 个零 `--use_fast_math` 原生扩展，删除 2 个死扩展并修复 `qsa.py` 丢失上游 NVFP4 KV 支持的问题）；新增零同步通用精确采样器 `sm75_exact_lmhead.cu`（4-bit INT8 Tensor Core MIPS 剪枝 + 68-CTA 256-bin 边界桶采样，全面支持贪婪/`T>0`/`min_p`/`top_k`/`top_p`/惩罚项）；新增 68-CTA 8-warp 单核融合 `M=1` HC-TP2（`sm75_hc_fused.cu`）、单核融合 `M=1` NVFP4 MoE + SharedDown + 16B NVLink Prepush、GDN `conv1d+decode+GatedRMSNorm` 单核融合、SM75 精确 QSA Top-512 融合核（`sm75_qsa_topk.cu`）与五合一非图 PLE 准备核。纯主模型 `T=1` 提至 **`179.96 tok/s`（`5.56 ms`）**，DFlash2 合成 32K 提至 **`671.08 tok/s`**、4K 代码 **`383.27 tok/s`**、中文 4K **`219.72 tok/s`**，完成 20 题 KL 审计与 SuperGPQA 全 13 门类配对评测。
- **`v0.3.5-post4-opt3`**：TP2 流水线重叠 NF12 HyperConnection、零溢出原生 SM75 CUDA GDN 解码核、`M=1` Router+SharedGateUp 融合、`M=2..8` Shared+MoE 多流重叠与 QSA `16-split` 调优（`T=1` `151.21 tok/s`、`T=8 S32K` `646.28 tok/s`）。
- **`v0.3.5-post4-opt2`**：同步上游 `v0.3.5-post4`；引入 0-ULP `FP16-NF12` 无损权重压缩、原生 SM75 NVFP4 MoE、SM75 融合 `qsa_prepare`、TP2 NVLink IPC 融合通信与零同步异步 PLE 工作线程（`T=1` `139.54 tok/s`、`T=8 S32K` `617.07 tok/s`）。
- **`v0.3.5-post1-opt1`**：集成 PR #292 WMMA QSA、PLE mmap 查表与热行缓存、TP2 GDN 调优、DFlash2 `147k` 裁剪草稿头。

---

## 双 2080 Ti 22G 一键部署与测速

### 前提条件

1. **显卡**：两张 **22GB 显存版 RTX 2080 Ti**（11GB 原版 2080 Ti 装不下 35B 权重），推荐带 NVLink 桥（无 NVLink 见下方开关）。
2. **内存与硬盘**：宿主机内存 `>= 32 GiB`（32 GiB 自动走 SSD 异步 mmap + 页缓存预热，64 GiB 及以上自动进内存）；NVMe SSD 剩余空间至少 `55 GB`。
3. **软件环境**：Linux + 兼容 CUDA 13.0 的 NVIDIA 驱动 + Docker（含 Buildx）+ NVIDIA Container Toolkit + Python 3。

### 第一步：下载官方原版权重

- 主模型（约 44 GB）：`RadixArk/Qwen4-35B-A3B-NVFP4`（https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4）
- 草稿模型（约 790 MB，关闭草稿时可不下）：`RadixArk/Qwen4-35B-A3B-Dflash2`（https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2）

### 第二步：拉取仓库并构建单层增量镜像（约 2 分钟）

直接基于上游已发布的 `v0.3.5-post4` 预构建镜像编译全部 11 个 SM75 原生扩展（无需从头编 vLLM）：

```bash
git clone -b 0.3.x https://github.com/HHD-Qixuan/hhd_vllm.git
cd hhd_vllm

docker build --platform linux/amd64 \
  -f docker/sm75/Dockerfile.qwen4-tp2-overlay \
  -t hhd_vllm:v0.3.5-post4-opt4 .
```

说明：如果本地已有旧版 `v0.3.5-post1/2/3` 镜像，可追加 `--build-arg BASE_IMAGE=ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post1`，脚本会自动补齐上游增量。

### 第三步：修改路径后一键启动与测速

```bash
cp tools/qwen4_2x2080ti_opt.env.example qwen4_2x2080ti.env
# 编辑 qwen4_2x2080ti.env，只改这 4 行：
#   MODEL_DIR=/你的路径/Qwen4-35B-A3B-NVFP4
#   DRAFT_DIR=/你的路径/Qwen4-35B-A3B-Dflash2
#   CACHE_DIR=/你的路径/qwen4-cache
#   GPU_DEVICES=0,1   # 按 nvidia-smi 实际的两张 2080 Ti 编号填

# 启动服务（自动预热 PLE 页缓存并等待 OpenAI API 8080 端口就绪）
./tools/serve_qwen4_2x2080ti.sh start qwen4_2x2080ti.env

# 检查健康状态
./tools/serve_qwen4_2x2080ti.sh health qwen4_2x2080ti.env

# 零依赖一键测速（可选 smoke / quick / full）
python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite quick

# 停止服务
./tools/serve_qwen4_2x2080ti.sh stop qwen4_2x2080ti.env
```

### 常用开关

- **主板无 NVLink / 无 P2P**：把 `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1` 改为 `0`，并在 `EXTRA_VLLM_ARGS` 中添加 `--disable-custom-all-reduce`。
- **关闭草稿跑纯主模型（180 tok/s）**：把 `SPEC_METHOD=dflash` 改为 `SPEC_METHOD=none`。
- **日/韩/俄/阿语等非中英代码场景**：把 `VLLM_DFLASH2_PRUNED_VOCAB_MODE=147k` 改为 `off`（147k 裁剪仅作用于草稿头，不影响主模型全词表验证）。
- **关闭权重压缩或切档**：修改 `VLLM_SM75_NF12_MODE`（`all_dense` / `lm_head_only` / `off`）与 `VLLM_SM75_NF12_HC`（`1` / `0`）即可，无需重编镜像。

---

## 核心无损优化技术摘要

1. **0-ULP 逐比特无损权重压缩 `FP16-NF12`（`nf12_sm75.cu`、`nf12_linear.py`）**：启动加载期在线将原版 FP16 稠密权重压为定长 12-bit 超原子加紧凑逃逸表（逃逸率 `0.43%–1.82%`，逐比特可逆），寄存器内直连 GEMV 与 `mma.sync.m16n8k8`，配合 128B `uint4` 合并 Prefill 解码核。
2. **零同步通用精确采样器 `Exact MIPS LMHead`（`sm75_exact_lmhead.cu`、`sm75_exact_lmhead.py`、`model_runner.py`）**：利用 4-bit INT8 Tensor Core 柯西-施瓦茨严格上界剪枝（覆盖贪婪、`T>0` Gumbel-Max 与 `min_p>0`）叠加 68-CTA 256-bin 边界桶并行精确采样（覆盖 `top_k`、`top_p` 与惩罚项），全采样器严格数学等价且消除 `T>0` 掉速落差。
3. **单核 68-CTA 8-warp 融合 HC-TP2 与 MoE+SharedDown（`sm75_hc_fused.cu`、`sm75_nvfp4_moe.cu`、`sm75_ipc_ops.cu`）**：将 `Combine+RMSNorm+HC_Down+HC_Up` 3 核合一并配专用 5 KB IPC 槽与 16B `uint4` NVLink 写；单核融合 `M=1` NVFP4 MoE、SharedDown 与 NVLink Prepush，单步 GPU 核启动数从 584 压降至 378。
4. **SM75 原生融合 GDN + Conv1d、QSA 精确 Top-512 与五合一 PLE 准备核（`sm75_gdn_decode.cu`、`sm75_qsa_topk.cu`、`sm75_async_ple.cu`、`ple_mmap_gather.cpp`）**：单核融合 `conv1d + GDN decode + GatedRMSNorm`；精确无损 QSA Top-512 融合索引核；单核五合一 `prepare_and_trigger` 消除非图区间 GPU 空泡并驱动零同步后台 PLE 查表（262,144 槽位无锁热行缓存）。

---

## 致谢、上游项目、论文引用与许可证

本项目遵循 Apache-2.0 与 MIT 许可证（详见 [LICENSE](LICENSE) 与 `licenses/`），完整保留全部上游版权声明。本项目建立在以下开源项目、贡献者与学术论文之上：

### 1. 直接上游与社区贡献者

- **[`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)**（作者 `weicj`）：直接派生上游，提供 Turing SM75 Docker 运行时、`v0.3.5-post4` 基线补丁、Qwen4 适配层与启动工具链。
- **[`vLLM`](https://github.com/vllm-project/vllm)**（`v0.34.0`）：底层推理引擎、调度器、PagedAttention KV 管理与模型执行框架。
- **`@cghgoe`**：贡献上游 [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292)（SM75 WMMA QSA 解码索引器与 Paged WMMA 解码核）、[PR #293](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/293)（SM75 GDN 融合片段核）及 [PR #290](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/290)（ModelOpt FP8 权重加载修复）。
- **`@jemitoburt`**：贡献上游 [PR #286](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/286)（SM75 NVFP4 Marlin MoE FP16 溢出修复与 RTX 2080 Ti 实测验证）。
- **`@Arondight`**：贡献上游 [PR #280](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/280)（上游 GHCR 预构建 SM75 镜像发布工作流）。

### 2. 模型、权重与底层算子库

- **Alibaba Qwen 团队**：Qwen4-35B-A3B 模型架构及 [`QwenLM/FlashQLA`](https://github.com/QwenLM/FlashQLA) 线性注意力算子。
- **RadixArk**：提供量化主模型 [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) 与块级投机解码草稿模型 [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)。
- **[`FlashInfer`](https://github.com/flashinfer-ai/flashinfer)**：注意力与通信基础设施；本仓库 TP2 NVLink IPC 融合核的带内 `+0.0 -> -0.0` 无原子哨兵同步设计参考了 FlashInfer 的 PCIe IPC 机制。
- **[`weicj/FlashQLA-SM70-SM75`](https://github.com/weicj/FlashQLA-SM70-SM75)**：面向 SM70/SM75 架构的 Qwen GDN Prefill 算子适配。
- **[`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention)**（MIT 许可，见 `licenses/flash-linear-attention-LICENSE`）：Gated DeltaNet 线性注意力基础实现。
- **Marlin / Humming / CUTLASS / Triton**：本仓库原生 SM75 NVFP4 MoE 核直接原地消费 Marlin 重排后的 NVFP4 权重与 `S0E5M3` 缩放因子布局；保留上游 Humming NVFP4 兼容支持。

### 3. 学术论文与方法引用

- **推理系统与注意力底座**：
  - Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM). 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180).
  - Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, Luis Ceze. *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*. 2025. [arXiv:2501.01005](https://arxiv.org/abs/2501.01005).
- **低比特矩阵算子（Marlin）**：
  - Elias Frantar, Roberto L. Castro, Jiale Chen, Torsten Hoefler, Dan Alistarh. *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*. 2024. [arXiv:2408.11743](https://arxiv.org/abs/2408.11743).
- **无损浮点权重压缩（启发 `FP16-NF12` 0-ULP 定长压缩与变长方案对比）**：
  - Tianyi Zhang, Mohsen Hariri, Shaochen Zhong, Vipin Chaudhary, Yang Sui, Xia Hu, Anshumali Shrivastava. *70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float* (DFloat11). 2025. [arXiv:2504.11651](https://arxiv.org/abs/2504.11651).
  - Yongchang Hao, Yanshuai Cao, Lili Mou. *NeuZip: Memory-Efficient Training and Inference with Dynamic Compression of Neural Networks*. 2024. [arXiv:2410.20650](https://arxiv.org/abs/2410.20650).
  - Ruibo Fan, Xiangrui Yu, Xinglin Pan, Zeyu Li, Weile Luo, Qiang Wang, Wei Wang, Xiaowen Chu. *ZipServ: Fast and Memory-Efficient LLM Inference with Hardware-Aware Lossless Compression*. 2026. [arXiv:2603.17435](https://arxiv.org/abs/2603.17435).
- **投机解码与块级草稿（DFlash / DFlash2）**：
  - Yaniv Leviathan, Matan Kalman, Yossi Matias. *Fast Inference from Transformers via Speculative Decoding*. 2022. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192).
  - Jian Chen, Yesheng Liang, Zhijian Liu. *DFlash: Block Diffusion for Flash Speculative Decoding*. 2026. [arXiv:2602.06036](https://arxiv.org/abs/2602.06036).
- **Qwen4 核心网络结构（Gated DeltaNet 与 Hyper-Connections）**：
  - Songlin Yang, Ali Hatamizadeh, Jan Kautz. *Gated Delta Networks: Improving Mamba2 with Delta Rule*. 2024. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464).
  - Defa Zhu, Hongzhi Huang, Zi-Hao Huang, Yutao Zeng, Yun-Yao Mao, Banggu Wu, Qi-Yang Min, Xun Zhou. *Hyper-Connections*. 2024. [arXiv:2409.19606](https://arxiv.org/abs/2409.19606).
- **精确随机采样与截断采样（`sm75_exact_lmhead` 数学依据）**：
  - Chris J. Maddison, Daniel Tarlow, Tom Minka. *A\* Sampling* (Gumbel-Max 精确采样理论基础). 2014. [arXiv:1411.0030](https://arxiv.org/abs/1411.0030).
  - Minh Nhat Nguyen, Andrew Baker, Clement Neo, Allen Roush, Andreas Kirsch, Ravid Shwartz-Ziv. *Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs*. 2024. [arXiv:2407.01082](https://arxiv.org/abs/2407.01082).
- **公开评测基准（质量无损验收）**：
  - M-A-P Team (Xinrun Du, Yifan Yao, Kaijing Ma, Bingli Wang, Tianyu Zheng, King Zhu, Minghao Liu, et al.). *SuperGPQA: Scaling LLM Evaluation across 285 Graduate Disciplines*. 2025. [arXiv:2502.14739](https://arxiv.org/abs/2502.14739).
