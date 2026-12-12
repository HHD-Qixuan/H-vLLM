# H-vLLM

[English](README.en.md) | [更新日志](CHANGELOG.md) | [详细技术说明](docs/qwen4-2x2080ti-tp2-optimization.zh-CN.md)

H-vLLM 是面向本地多卡环境的严格无损推理发行版，当前版本 **`v0.3.5-post4-opt5`**（基于 [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive) `v0.3.5-post4` 与 [vLLM](https://github.com/vllm-project/vllm) `v0.34.0`）。

**核心原则：输出质量排在第一位，不引入有损加速手段。**
- 直接加载原版权重，不额外做有损二次量化，不开启 `--use_fast_math`，全部 12 个 CUDA 扩展均采用严格 IEEE-754 + FP32 累加。
- 采样器与投机拒绝逻辑严格等价于原版目标分布，每次迭代均通过 20 提示词 KL 审计、多模态/长上下文功能验收与公开题库对照验证。
- **当前已验证范围**：已完成双 RTX 2080 Ti 22GB（SM75 / NVLink / TP2）与 `Qwen4-35B-A3B-NVFP4`（含可选 `DFlash2`）的端到端实测；镜像已启用 `7.5;8.6;8.9` 多架构编译、动态 SM 网格与非 NVLink/非适配卡自动回退，方便后续扩展到 30/40/50 系显卡及更多模型。

---

## 与上游 `vLLM v0.3.5-post4` 实测对比

同机环境：`2x RTX 2080 Ti 22GB`（NVLink，TP2，功耗墙 `250 W`）、`AMD EPYC 7302`、`31.17 GiB` 内存、FP8 KV、均预热 PLE 页缓存。

### 1. 关闭草稿，纯主模型解码（含 `C=1` 与 `B=4` 四并发）

| 测试场景 | 上游 `v0.3.5-post4`（PP / TG / 延迟） | H-vLLM `opt5`（PP / TG / 延迟） | 提速 |
| --- | ---: | ---: | ---: |
| 短上下文 256 / 512 | `-` / `88.97 tok/s`（`11.24 ms`） | `-` / **`180.29 tok/s`**（`5.55 ms`） | **2.03x** |
| 合成 4K / 512 | `6123.6` / `86.59 tok/s`（`11.55 ms`） | `6335.9` / **`177.61 tok/s`**（`5.63 ms`） | **2.05x** |
| 代码 4K / 512 | `3064.6` / `86.09 tok/s`（`11.62 ms`） | `5569.0` / **`176.18 tok/s`**（`5.68 ms`） | **2.05x** |
| 代码 32K / 512 | `5239.9` / `85.22 tok/s`（`11.73 ms`） | `5733.9` / **`173.63 tok/s`**（`5.76 ms`） | **2.04x** |
| 中文 4K / 512 | `5744.1` / `86.06 tok/s`（`11.62 ms`） | `5633.9` / **`175.80 tok/s`**（`5.69 ms`） | **2.04x** |
| 四并发 `B=4` 4K / 256 | `216.48 tok/s` | **`360.83 tok/s`**（纯解码 **`490.70`**） | **1.67x** |

### 2. 开启 DFlash2 投机解码（`K=7`，`C=1` 单并发 + 4K 四并发）

| 测试场景 | 上游 `v0.3.5-post4`（PP / TG / 单步） | H-vLLM `opt5`（PP / TG / 单步） | 提速 |
| --- | ---: | ---: | ---: |
| 合成 4K / 128 | `6247.3` / `414.19 tok/s`（`19.16 ms`） | `6398.2` / **`757.78 tok/s`**（`10.47 ms`） | **1.83x** |
| 合成 32K / 512 | `5450.5` / `414.08 tok/s`（`19.28 ms`） | `5911.5` / **`768.15 tok/s`**（`10.39 ms`） | **1.86x** |
| 代码 4K / 512 | `5550.0` / `226.93 tok/s`（`19.41 ms`） | `5726.2` / **`464.42 tok/s`**（`10.48 ms`） | **2.05x** |
| 代码 32K / 512 | `5326.8` / `228.68 tok/s`（`19.77 ms`） | `5824.0` / **`447.18 tok/s`**（`10.48 ms`） | **1.96x** |
| 中文 4K / 512 | `5759.3` / `144.66 tok/s`（`19.20 ms`） | `5806.6` / **`248.24–287.07 tok/s`**（`9.85 ms`） | **1.72x–1.98x** |
| 代码编辑 / JSON 512 | `-` | **`735.37`** / **`741.45 tok/s`**（`10.14–10.69 ms`） | - |
| 四并发 `B=4` 4K / 256 | `5360.3` / `264.27 tok/s`（`67.1 ms`） | `5801.0` / **`576.33 tok/s`**（纯解码 **`1031.46`**，`p50 19.08 ms`） | **2.18x** |

### 3. 开启 DFlash2 四并发全温度实测（`C=4`，每路 512 tokens，250 W）

以下同时列出静态 4 条同时启动的整批吞吐 `agg_tg`（含首尾错峰与 prefill 重叠）及满并发稳态吞吐 `4*req_tg`：

| 采样配置与场景（`C=4`） | 单步延迟 | 静态整批 `agg_tg` | 满并发稳态 `4*req_tg` | 相对 `C=1` 倍率 |
| --- | ---: | ---: | ---: | ---: |
| `T=0` JSON | `18.64 ms` | **`1504.2 tok/s`** | **`1662.4 tok/s`** | `1.96x` |
| `T=0` 代码编辑 | `20.68 ms` | **`1099.3 tok/s`** | **`1398.4 tok/s`** | `1.79x` |
| `T=0` 代码 | `19.48 ms` | **`805.9 tok/s`** | **`986.8 tok/s`** | `1.64x` |
| `T=0` 中文 | `18.33 ms` | **`578.2 tok/s`** | **`677.6 tok/s`** | `2.19x` |
| `T=0.7, top_k=20, top_p=0.95` JSON | `19.42 ms` | **`1430.4 tok/s`** | **`1589.2 tok/s`** | `2.01x` |
| `T=0.7, top_k=20, top_p=0.95` 代码编辑 | `20.88 ms` | **`1015.9 tok/s`** | **`1288.0 tok/s`** | `1.70x` |
| `T=0.7, top_k=20, top_p=0.95` 代码 | `20.09 ms` | **`728.5 tok/s`** | **`887.2 tok/s`** | `2.14x` |
| `T=0.7, top_k=20, top_p=0.95` 中文 | `18.42 ms` | **`526.3 tok/s`** | **`607.6 tok/s`** | `1.99x` |
| `T=1.0, top_k=20, top_p=0.95` JSON | `19.39 ms` | **`1418.7 tok/s`** | **`1585.6 tok/s`** | `1.94x` |
| `T=1.0, top_k=20, top_p=0.95` 代码编辑 | `21.16 ms` | **`1044.6 tok/s`** | **`1320.0 tok/s`** | `2.07x` |
| `T=1.0, top_k=20, top_p=0.95` 代码 | `19.63 ms` | **`672.2 tok/s`** | **`818.8 tok/s`** | `1.92x` |
| `T=1.0, top_k=20, top_p=0.95` 中文 | `18.72 ms` | **`547.8 tok/s`** | **`638.8 tok/s`** | `1.97x` |

### 4. 质量与功能验收

- **20 提示词 KL 审计**：本版同服自复现短程 `step0` 均值 KL `0.000e+00`，decode 中位 KL `5.41e-5`，Top-1 一致率 `98.93%`（`277/280`）；对比未改动上游 `v0.3.5-post4` decode 中位 KL `5.27e-4`，Top-1 一致率 `97.31%`（`253/260`，与上游自身 `B=2 vs B=1` 的 `97.32%` 持平）。
- **SuperGPQA 13 学科配对评测**：同套底层无损算子在 260 题次无草稿实测 `148/260 (56.92%)` vs 上游 `142/260 (54.62%)`（McNemar `p=0.4296`）；DFlash2 + 确定性 W2 实测贪婪 `74/130`、采样投机 `78/130`。
- **功能验收**：多模态 PNG 识图、思考模式（`reasoning-parser qwen4`）、工具调用（`tool-call-parser qwen4`）、66,752 tokens 大海捞针（`12.47 s`）、以及常规与惩罚项单/四并发采样全部通过。
- **显存占用说明**：开启 `MAX_BATCHED_TOKENS=8192` 与多并发加速缓冲后，双 2080 Ti 22G 可用 KV 池为无草稿 `6.49 GiB`（`1,082,768 tokens`，262K 并发 `4.13x`）、DFlash2 `5.53 GiB`（`714,502 tokens`，262K 并发 `2.73x`）。

---

## 无损优化关系图

![H-vLLM 严格无损推理五轴优化关系图](docs/assets/optimization-map.svg)

---

## 最佳性能一键部署（双 2080 Ti 22GB）

### 环境要求

- 两张 22GB 版 RTX 2080 Ti（推荐带 NVLink 桥，无 NVLink 自动回退或按下方说明关闭 IPC），Linux + CUDA 13.0 兼容驱动 + Docker（Buildx）+ NVIDIA Container Toolkit + Python 3。
- 宿主机内存 `>= 32 GiB`（32 GiB 自动走 SSD 异步 mmap + 页缓存预热；`>= 64 GiB` 自动走内存放置）；NVMe 剩余空间 `>= 55 GB`。

### 1. 下载官方原版权重

- 主模型（约 44 GB）：[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
- 草稿模型（约 790 MB，关闭草稿时可不下）：[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

### 2. 构建单层增量镜像

基于上游已发布预构建镜像编译全部 12 个原生扩展（默认编译 `7.5;8.6;8.9`，若仅用于 2080 Ti 可追加 `--build-arg TORCH_CUDA_ARCH_LIST=7.5` 缩短构建时间）：

```bash
git clone -b 0.3.x https://github.com/HHD-Qixuan/H-vLLM.git
cd H-vLLM

docker build --platform linux/amd64 \
  -f docker/sm75/Dockerfile.qwen4-tp2-overlay \
  -t h-vllm:v0.3.5-post4-opt5 .
```

### 3. 修改 4 行路径后启动并测速

`tools/qwen4_2x2080ti_opt.env.example` 已预置当前实测最佳性能参数（含 `NF12`、`C=4` 全栈并发算子、延迟 GDN 提交、`HybridSpec` 校准曲线与 `DFlash2`）：

```bash
cp tools/qwen4_2x2080ti_opt.env.example qwen4_2x2080ti.env
# 编辑 qwen4_2x2080ti.env，修改这 4 行：
#   MODEL_DIR=/你的路径/Qwen4-35B-A3B-NVFP4
#   DRAFT_DIR=/你的路径/Qwen4-35B-A3B-Dflash2
#   CACHE_DIR=/你的路径/qwen4-cache
#   GPU_DEVICES=0,1   # 填入 nvidia-smi 对应的两张 2080 Ti 编号

# 启动服务（自动预热 PLE 页缓存并等待 8080 端口就绪）
./tools/serve_qwen4_2x2080ti.sh start qwen4_2x2080ti.env

# 检查服务与 PLE 页缓存状态
./tools/serve_qwen4_2x2080ti.sh health qwen4_2x2080ti.env

# 一键测速（可选 smoke / quick / full）
python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite quick

# 停止服务
./tools/serve_qwen4_2x2080ti.sh stop qwen4_2x2080ti.env
```

### 常用环境开关（改 `.env` 重启即可，无需重编镜像）

- **纯主模型关闭草稿（180 tok/s）**：设 `SPEC_METHOD=none`，并将 `VLLM_DFLASH2_PRUNED_VOCAB_MODE=off`。
- **无 NVLink / 无 P2P 主板**：P2P 预检会自动回退；也可显式设 `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0` 并在 `EXTRA_VLLM_ARGS` 加入 `--disable-custom-all-reduce`。
- **非中英代码语种（日/韩/俄/阿等）**：将 `VLLM_DFLASH2_PRUNED_VOCAB_MODE=147k` 改为 `off`（仅影响草稿头，主模型始终全词表验证）。
- **逐模块开关**：所有并发与压缩核均带独立开关（`VLLM_SM75_NF12_MODE`、`VLLM_HVLLM_NF12_MEDM_V2/V3`、`VLLM_HVLLM_GDN_DEFERRED`、`VLLM_HVLLM_HC_MEDM_V2`、`VLLM_HVLLM_MOE_MEDM_V2`、`VLLM_HVLLM_DRAFT_W8_V2`、`VLLM_HVLLM_HYBRID_SPEC_MULTI_REQ`），可按需单独关闭排查。

---

## 待优化清单

1. **RTX 2080 Ti Prefill 专项优化**：当前 Prefill 仅维持与上游持平或小幅领先（4K 约 5.7–6.4K tok/s），尚未开展长上下文分块与 QSA 索引极限优化。
2. **FP8 量化与高精度 FP16 KV Cache 场景**：后续扩展对 FP8 权重与更高精度 FP16 KV Cache 的支持，并在高 KV 读量场景下评估无损 KV 压缩（如 LoomKV）与无损权重编码（如 ZipServ / DFloat11）。
3. **RTX 30 系（Ampere SM86）及 40/50 系显卡适配**：当前已完成 `7.5;8.6;8.9` 多架构编译与能力探测底座，下一步在 30 系等显卡上做实机调优（如 SM86 `cp.async` 与带宽配比校准）。
4. **后续 Qwen4 系列新模型与更多主流架构**：复用当前无损算子与可插拔接口，逐步拓展到后续发布的 Qwen4 模型及其他 MoE / 混合线性注意力模型。
5. **草稿同策略续训与更高并发（`C >= 8`）**：面向中文与开放域提升草稿接受长度；在 4 卡及以上场景探索专家并行（EP）以进一步降低大批量下的 MoE 显存搬运。

---

## 致谢、参考项目与论文

本项目遵循 Apache-2.0 与 MIT 许可证（见 [LICENSE](LICENSE) 与 `licenses/`），完整保留上游版权声明。

### 参考开源项目与上游贡献者

- **[`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)**（`weicj` 及社区贡献者 `@cghgoe`、`@jemitoburt`、`@Arondight`）：直接派生上游，提供 SM75 运行时、`v0.3.5-post4` 基线补丁、PR #280/#286/#290/#292/#293 与 Qwen4 适配层。
- **[`vLLM`](https://github.com/vllm-project/vllm)**：核心推理引擎、PagedAttention 与调度框架。
- **Alibaba Qwen / RadixArk**：Qwen4-35B-A3B 模型架构、[`QwenLM/FlashQLA`](https://github.com/QwenLM/FlashQLA)、[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) 与 [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)。
- **[`FlashInfer`](https://github.com/flashinfer-ai/flashinfer)**、[`weicj/FlashQLA-SM70-SM75`](https://github.com/weicj/FlashQLA-SM70-SM75)、[`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention)、**Marlin / Humming / CUTLASS / Triton**：注意力、线性注意力、低比特 MoE 布局与带内无原子 PCIe/NVLink IPC 设计参考。
- **社区推理与调度参考项目**：[`fastllm`](https://github.com/ztxz16/fastllm)、[`Strata`](https://github.com/alesha-pro/Strata)、[`ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp)。

### 参考学术论文

- Woosuk Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM). 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180).
- Zihao Ye et al. *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*. 2025. [arXiv:2501.01005](https://arxiv.org/abs/2501.01005).
- Elias Frantar et al. *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*. 2024. [arXiv:2408.11743](https://arxiv.org/abs/2408.11743).
- Tianyi Zhang et al. *70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float* (DFloat11). 2025. [arXiv:2504.11651](https://arxiv.org/abs/2504.11651).
- Yongchang Hao et al. *NeuZip: Memory-Efficient Training and Inference with Dynamic Compression of Neural Networks*. 2024. [arXiv:2410.20650](https://arxiv.org/abs/2410.20650).
- Ruibo Fan et al. *ZipServ: Fast and Memory-Efficient LLM Inference with Hardware-Aware Lossless Compression*. 2026. [arXiv:2603.17435](https://arxiv.org/abs/2603.17435).
- Yaniv Leviathan et al. *Fast Inference from Transformers via Speculative Decoding*. 2022. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192).
- Jian Chen et al. *DFlash: Block Diffusion for Flash Speculative Decoding*. 2026. [arXiv:2602.06036](https://arxiv.org/abs/2602.06036).
- Songlin Yang et al. *Gated Delta Networks: Improving Mamba2 with Delta Rule*. 2024. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464).
- Defa Zhu et al. *Hyper-Connections*. 2024. [arXiv:2409.19606](https://arxiv.org/abs/2409.19606).
- Chris J. Maddison et al. *A\* Sampling* (Gumbel-Max). 2014. [arXiv:1411.0030](https://arxiv.org/abs/1411.0030).
- Minh Nhat Nguyen et al. *Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs*. 2024. [arXiv:2407.01082](https://arxiv.org/abs/2407.01082).
- M-A-P Team. *SuperGPQA: Scaling LLM Evaluation across 285 Graduate Disciplines*. 2025. [arXiv:2502.14739](https://arxiv.org/abs/2502.14739).
