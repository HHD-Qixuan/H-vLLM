<!-- markdownlint-disable MD001 MD041 -->
# vLLM-Qwen4-2080Ti-Extreme（双卡 2080 Ti 22G · Qwen4 严格无损极限版）

[English](README.en.md) | [详细技术原理、KL 校验与回退记录](docs/qwen4-2x2080ti-tp2-optimization.zh-CN.md) | [更新日志](CHANGELOG.md)

本仓库专门面向 **双 RTX 2080 Ti 22GB（NVLink，TP2）上的 Qwen4-35B-A3B-NVFP4（+ DFlash2）** 进行底层严格无损加速，基于上游 [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)（已同步至 `v0.3.5-post4`）和官方 [vLLM](https://github.com/vllm-project/vllm)（`v0.34.0`），并集成 `@cghgoe` 的 [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292)。本仓库已精简移除 T10 与非 Qwen4 的冗余配置，全部新增 8 组 SM75 CUDA 扩展均禁用 `--use_fast_math`（严格 IEEE-754 + FP32 累加），完整保留上游许可证与署名。

当前版本：**`v0.3.5-post4-opt3`**（基于上游 `v0.3.5-post4`）。

## 实测对比：上游原版 `v0.3.5-post4` vs 当前最新版 `v0.3.5-post4-opt3`

同机实测环境：`2x RTX 2080 Ti 22GB`（SM75，NVLink NV2，TP2，功耗墙 `250 W`）、`AMD EPYC 7302`、`31.17 GiB` 内存、FP8 KV；上游基线为未改动的 `weicj/vLLM-2080Ti-Definitive v0.3.5-post4`（按上游 `2x2080Ti 4x262K` 默认开启 Humming MoE、BLNHC 布局与 4096 分块，并同样做 PLE 页缓存预热以确保公平对比）。

### 1. 开启 DFlash2 投机解码（`K=7`）

| 测试场景 | 上游原版 `v0.3.5-post4`（PP / TG / 单步） | 当前最新版 `v0.3.5-post4-opt3`（PP / TG / 单步） | Decode 提速 |
| --- | ---: | ---: | ---: |
| 合成 4K 输入 / 128 输出 | `6247.3` / `414.19 tok/s`（`19.16 ms`） | `6537.5` / `635.17 tok/s`（`12.49 ms`，`AL=8.00`） | `+53.4%` |
| 合成 32K 输入 / 512 输出 | `5450.5` / `414.08 tok/s`（`19.28 ms`） | `5905.1` / `646.28 tok/s`（`12.35 ms`，`AL=8.00`） | `+56.1%` |
| 真实代码 4K 输入 / 512 输出 | `5550.0` / `226.93 tok/s`（`19.41 ms`） | `5593.1` / `378.77 tok/s`（`12.85 ms`，`AL=4.91`） | `+66.9%` |
| 真实代码 32K 输入 / 512 输出 | `5326.8` / `228.68 tok/s`（`19.77 ms`） | `5755.3` / `351.78 tok/s`（`12.74 ms`，`AL=4.49`） | `+53.8%` |
| 中文技术 4K 输入 / 512 输出 | `5759.3` / `144.66 tok/s`（`19.20 ms`） | `5673.3` / `200.93 tok/s`（`12.59 ms`，`AL=2.55`）* | `+38.9%` |

`*` 中文技术 4K 单步耗时从 `19.20 ms` 降至 `12.59 ms`（纯算子提速 `52.5%` / 单步缩减 `34.4%`）；受该轮贪心平局分叉导致平均接受长度 `AL` 从 `2.79` 波动至 `2.55`，同算子另一轮 `AL=2.81` 时实测 `223.98 tok/s`（`12.54 ms/step`）。

### 2. 关闭草稿，纯主模型解码（`T=1` 无草稿）

| 测试场景 | 上游原版 `v0.3.5-post4`（PP / TG / 延迟） | 当前最新版 `v0.3.5-post4-opt3`（PP / TG / 延迟） | Decode 提速 |
| --- | ---: | ---: | ---: |
| 短上下文（256 / 512） | `-` / `88.97 tok/s`（`11.24 ms`） | `-` / `151.21 tok/s`（`6.61 ms`） | `+70.0%` |
| 合成 4K / 512 | `6123.6` / `86.59 tok/s`（`11.55 ms`） | `6474.9` / `148.49 tok/s`（`6.73 ms`） | `+71.5%` |
| 真实代码 4K / 512 | `3064.6`** / `86.09 tok/s`（`11.62 ms`） | `5445.2` / `147.04 tok/s`（`6.80 ms`） | `+70.8%` |
| 真实代码 32K / 512 | `5239.9` / `85.22 tok/s`（`11.73 ms`） | `5698.3` / `145.82 tok/s`（`6.86 ms`） | `+71.1%` |
| 中文技术 4K / 512 | `5744.1` / `86.06 tok/s`（`11.62 ms`） | `5479.1` / `146.70 tok/s`（`6.82 ms`） | `+70.5%` |

`**` 上游默认 `MAX_BATCHED_TOKENS=4096`，4K 代码样本实际 4,119 tokens 触发两段分块预填充与首次 JIT。

### 3. 精度（KL）、功能验收与如实代价

- **直接对比上游 `v0.3.5-post4` 的 KL 校验**（前缀对齐区间）：
  - `T=8 DFlash2` 对比上游 `T=8`：`kl_code` `16/16`（首步 KL `1.13e-6`，均值 `1.45e-4`）、`kl_zh` `16/16`（首步 KL `4.58e-3`，均值 `3.34e-3`）、`kl_en` 在第 7 token 出现近概率平局分叉（`6/16`，前缀均值 KL `6.44e-3`）。
  - `T=1` 无草稿对比上游 `T=1`：`kl_code` `16/16`（首步 KL `7.07e-7`，均值 `4.75e-5`）、`kl_zh` `16/16`（均值 `4.53e-3`）、`kl_en` `6/16`（前缀均值 KL `6.84e-3`）。
  - 当前版内部 `T=8` 对比 `T=1`（投机解码等价性）：`kl_code` `16/16`（首步 `1.59e-6`，均值 `3.36e-4`）、`kl_zh` `16/16`（首步 `0.00`，均值 `1.10e-4`）、`kl_en` `7/16`（首步 `0.00`，均值 `8.11e-4`），一致性优于上游自身 `T=8` 对比 `T=1`（上游 `kl_en` `7/16` 均值 `4.74e-3`、`kl_zh` 首步 `5.12e-3`）。
- **功能验收**：思考模式（`reasoning-parser qwen4`）PASS（精确解出 `86.25`）、工具调用（`tool-call-parser qwen4`）PASS、真 >64K 大海捞针（`66,752` prompt tokens）PASS（精确召回，总耗时 `12.29 s`，端到端约 `5431.8 tok/s`）。
- **代价披露**：受 `MAX_BATCHED_TOKENS=8192`、每流 NF12 暂存缓冲与异步 PLE 缓存影响，当前可用 KV 池为 `T=8: 5.31 GiB / 685,730 tokens`（262K 并发 `2.62x`）、`T=1: 6.46 GiB / 1,080,869 tokens`（262K 并发 `4.12x`），低于上游 `4096` 分块默认配置（`6.40 GiB / 841,791` 与 `7.48 GiB / 1,251,832`）。

## 当前优化范围与待后续优化清单

本项目以**质量严格无损为第一原则**，目标是把双 2080 Ti 上的 Qwen4 推理速度拉到极致：

- **当前已完成重点**：集中攻坚**单并发 Decode（解码）速度**（纯主模型 `T=1` 与 DFlash2 投机解码 `T=8`）。
- **待后续优化清单**：
  1. **Prefill（预填充）专项优化**：目前 Prefill 尚未开展专项极致优化（当前仅维持与上游基本持平或小幅提升），列为后续重点。
  2. **多并发性能专项优化**：目前尚未针对多并发场景做专门调度与批处理算子优化（因此上方实测表暂不展示多并发成绩），列为后续重点。
  3. **其他量化格式与 Qwen4 系列扩展**：后续评估引入其他高保真/无损量化配置及 Qwen4 变体支持。

## 版本更新记录

- **`v0.3.5-post4-opt3`（当前最新版）**：新增 TP2 流水线重叠 NF12 HyperConnection（`up_warps=4`，0-ULP，带内 `-0.0` NVLink IPC）、零寄存器溢出 SM75 原生 CUDA GDN 解码与门控 RMSNorm 融合核（`sm75_gdn_decode.cu`，`2x4=8 CS`）、`M=1` 单核融合 `Router+TopK+SharedGateUp`、`M=2..4` 单屏障 SMEM Router、`M=2..8` 多流 Shared+MoE 重叠与内联分组，以及 `QSA SM75 16-split` 与条件补零调优。纯主模型 `T=1` 提至 `151.21 tok/s`（`6.61 ms`），DFlash2 `T=8` 合成 32K 提至 `646.28 tok/s`（`12.35 ms`）、4K 真实代码提至 `378.77 tok/s`、32K 真实代码提至 `351.78 tok/s`。
- **`v0.3.5-post4-opt2`**：同步上游 `v0.3.5-post4` 并移除非 2080 Ti / Qwen4 冗余配置；合入 0-ULP `FP16-NF12` 权重压缩与合并 Prefill 解码核、原生 SM75 NVFP4 MoE、SM75 FP16 融合 `qsa_prepare`、TP2 NVLink IPC 融合通信与零同步 GPU 触发异步 PLE 工作线程。`T=1` 达 `139.54 tok/s`，`T=8` 合成 32K 达 `617.07 tok/s`、4K 代码达 `346.38 tok/s`。
- **`v0.3.5-post1-opt1`**：早期基础优化（集成 PR #292 WMMA QSA、PLE mmap、TP2 GDN 调优、DFlash2 147k 裁剪草稿头与 FP16 HC v3）。

---

## 双 2080 Ti 22G 抄作业一键上手

### 前提条件（务必核对）

1. **显卡**：必须是 **两张 22GB 显存版 RTX 2080 Ti**（原版 11GB 2080 Ti 或 8GB 2080 显存装不下 35B 权重），推荐带 NVLink 桥（无 NVLink 见下方避坑）。
2. **内存与硬盘**：宿主机内存 `>= 32 GiB`（32 GiB 自动走 SSD 异步 mmap + 页缓存预热，64 GiB 及以上自动进内存）；NVMe SSD 剩余空间至少 `55 GB` 存放模型。
3. **软件环境**：Linux + 兼容 CUDA 13.0 的 NVIDIA 驱动 + Docker（含 Buildx）+ NVIDIA Container Toolkit + Python 3。

### 第一步：下载两个模型权重

- 主模型（约 44 GB）：`RadixArk/Qwen4-35B-A3B-NVFP4`（https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4）
- 草稿模型（约 790 MB，提速必下）：`RadixArk/Qwen4-35B-A3B-Dflash2`（https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2）

### 第二步：拉取仓库并构建增量镜像（约 1.5 分钟）

直接基于上游已发布的 `v0.3.5-post4` 预构建镜像打补丁并编译 SM75 CUDA 核（无需从头编 vLLM）：

```bash
git clone -b 0.3.x https://github.com/HHD-Qixuan/vLLM-Qwen4-2080Ti-Extreme.git
cd vLLM-Qwen4-2080Ti-Extreme

docker build --platform linux/amd64 \
  -f docker/sm75/Dockerfile.qwen4-tp2-overlay \
  -t vllm-2080ti-qwen4-tp2-opt:v0.3.5-post4 .
```

说明：如果本地已有旧版 `v0.3.5-post1` / `post2` / `post3` 镜像，可追加 `--build-arg BASE_IMAGE=ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post1`，构建脚本会自动补齐上游增量。已用过旧版的用户只需 `git pull` 后重新执行上面的 `docker build` 即可无缝升级，无需修改 `.env`。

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

# 零依赖一键测速（只需 Python 3，可选 smoke / quick / full）
python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite quick

# 停止服务
./tools/serve_qwen4_2x2080ti.sh stop qwen4_2x2080ti.env
```

### 常见避坑与按需开关

- **主板无 NVLink / 无 P2P**：在 `qwen4_2x2080ti.env` 中把 `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1` 改为 `0`，并在 `EXTRA_VLLM_ARGS` 中添加 `--disable-custom-all-reduce`。
- **日/韩/俄/阿语等非中英代码场景**：把 `VLLM_DFLASH2_PRUNED_VOCAB_MODE=147k` 改为 `off`（147k 裁剪仅作用于草稿头，100% 覆盖常用中英与 99.6% 代码，不影响主模型全词表验证）。
- **关闭权重压缩或切档**：修改 `VLLM_SM75_NF12_MODE`（`all_dense` / `lm_head_only` / `off`）与 `VLLM_SM75_NF12_HC`（`1` / `0`）即可，无需重编镜像。
- **关闭草稿跑纯主模型**：把 `SPEC_METHOD=dflash` 改为 `SPEC_METHOD=none`。

---

## 核心无损优化技术摘要

1. **TP2 流水线重叠 NF12 HyperConnection（`nf12_sm75.cu`、`sm75_ipc_ops.cu`、`hyperconnection.py`）**：将 80 层 HC 稠密投影与 TP2 通信按 `up_warps=4` 切分，通过带内 `-0.0` NVLink IPC 重叠收发与计算（0-ULP），将全模型 HC 耗时压低至物理下界。
2. **零溢出原生 SM75 CUDA GDN 解码与门控 RMSNorm 融合核（`sm75_gdn_decode.cu`、`qwen_gdn_linear_attn.py`）**：面向 Turing 架构重写线性注意力递归核（`2x4=8 CS`、零寄存器溢出、`lane==0` 标量门控、提升共享内存原子累加），直接支持混合 KV 跨步状态并融合 `T=1` 门控 RMSNorm，实测达到 98% HBM 物理带宽上限。
3. **原生 SM75 NVFP4 MoE 与多流 Shared+MoE 重叠（`sm75_nvfp4_moe.cu`、`nf12_sm75.cu`、`moe_runner.py`）**：原地读取 Marlin 重排后的 NVFP4 权重与 `S0E5M3` scale（`mma.sync.aligned.m16n8k8`，不增权重显存）；`M=1` 走单流单核融合 `Router+TopK+SharedGateUp`（0-ULP），`M=2..4` 走单屏障 SMEM 路由，`M=2..8` 启用 Shared Expert 与路由专家多流重叠、内联路由分组与原地累加。
4. **0-ULP 逐比特无损权重压缩 `FP16-NF12`（`nf12_sm75.cu`、`nf12_linear.py`）**：定长 12-bit 超原子加紧凑逃逸表（逃逸率 `0.43%–1.82%`，逐比特可逆），在寄存器内零分支直连 GEMV 与 `mma.sync.m16n8k8`（`lm_head` 等效带宽 `711 GB/s`，突破 2080 Ti 物理 `616 GB/s` 上限），配合 4-warp 128B `uint4` 合并解码核（`446.3 GB/s`）与按流隔离暂存缓冲兼顾 Prefill。
5. **QSA 融合准备、SM75 Split-K 调优与 PR #292 WMMA 解码（`qsa_prepare.py`、`qsa.py`、`ops/qsa.py`）**：以 exact IEEE-754 RNE 饱和软件 FP8 转换解锁 SM75 融合 `qsa_prepare`（将 150+ 次零散启动收拢为 10 次 Triton 启动），并将 `3 <= base_programs <= 24` 的 `num_splits` 从 64 调至 16（FP32 中间显存流量降为 1/4）且仅对 padding 行补零。
6. **TP2 NVLink IPC 融合通信族 + 零同步异步 PLE 工作线程（`sm75_ipc_ops.cu`、`sm75_async_ple.cu`、`ple_mmap_gather.cpp`）**：单核融合 `AllReduce + HC Combine + GroupedGemmaRMSNorm`、直连 P2P 2D AllGather、单核 TP2 `topk1`、单核 DFlash2 scale 同步；GPU 核直接向 pinned-memory 环形队列投递 PLE 查表任务（262,144 槽位无锁热行缓存 + 并发预取），32 GiB 内存主机无需 `cpu_offload`。

---

## 致谢、参考项目与许可证

本项目遵循 Apache-2.0 与 MIT 许可证（详见 [LICENSE](LICENSE) 与 `licenses/`），完整保留全部上游版权声明。本仓库的实现与优化建立在以下开源项目、贡献者与公开技术思路之上：

### 1. 直接上游与社区贡献者
- **[`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)**（作者 `weicj`）：本仓库的直接派生上游，提供 Turing SM75 Docker 运行时、`v0.3.5-post4` 基线补丁、Qwen4 适配层与启动工具链。
- **[`vLLM`](https://github.com/vllm-project/vllm)**（`v0.34.0`）：底层推理引擎、调度器与模型执行框架。
- **`@cghgoe`**：贡献上游 [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292)（SM75 WMMA QSA 解码索引器与 Paged WMMA 解码核）、[PR #293](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/293)（SM75 GDN 融合片段核）及 [PR #290](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/290)（ModelOpt FP8 权重加载修复）。
- **`@jemitoburt`**：贡献上游 [PR #286](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/286)（SM75 NVFP4 Marlin MoE FP16 溢出修复与 RTX 2080 Ti 实测验证）。
- **`@Arondight`**：贡献上游 [PR #280](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/280)（上游 GHCR 预构建 SM75 镜像发布工作流）。

### 2. 模型与算子库依赖
- **Qwen 团队（Alibaba Qwen）**：Qwen4-35B-A3B 架构及 [`QwenLM/FlashQLA`](https://github.com/QwenLM/FlashQLA) 线性注意力算子。
- **RadixArk**：提供量化主模型 [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) 与块级投机解码草稿模型 [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)。
- **[`FlashInfer`](https://github.com/flashinfer-ai/flashinfer)**：注意力与通信基础设施；本仓库 TP2 NVLink IPC 融合核的带内 `+0.0 -> -0.0` 无原子哨兵同步方式参考了 FlashInfer 的 PCIe IPC 设计。
- **[`weicj/FlashQLA-SM70-SM75`](https://github.com/weicj/FlashQLA-SM70-SM75)**：面向 SM70/SM75 架构的 Qwen GDN Prefill 算子适配。
- **[`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention)**（MIT 许可，见 `licenses/flash-linear-attention-LICENSE`）：Gated DeltaNet 线性注意力基础实现。
- **Marlin / Humming / CUTLASS / Triton**：本仓库原生 SM75 NVFP4 MoE 核直接原地消费 Marlin 重排后的 NVFP4 权重与 `S0E5M3` 缩放因子布局；上游同步包含 Humming NVFP4 兼容支持。

### 3. 技术思路参考
- **无损浮点权重压缩研究（DFloat11 / NeuZip / ZipServ）**：本仓库 0-ULP 定长 12-bit 权重压缩格式 `FP16-NF12`（固定 12-bit 超原子加紧凑逃逸表）受浮点权重指数无损压缩研究启发，并结合 Turing SM75 寄存器直连 MMA 特征对比变长位流方案（ZipServ 风格）后定型为定长零分支实现。
- **块级与后缀投机解码**：主加速路径基于 DFlash2 块级投机解码，可选零同步 GPU 后缀混合开关参考后缀匹配投机解码思路。
