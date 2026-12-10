<!-- markdownlint-disable MD001 MD041 -->
# vLLM 2080 Ti Definitive（双卡 2080 Ti 22G · Qwen4 专用深度无损版）

[English](README.en.md) | [详细技术原理、KL 校验与回退记录](docs/qwen4-2x2080ti-tp2-optimization.zh-CN.md)

本仓库专门面向 **双 RTX 2080 Ti 22GB（NVLink，TP2）上的 Qwen4-35B-A3B-NVFP4（+ DFlash2）** 进行底层严格无损加速，基于上游 [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)（已同步至 `v0.3.5-post4`）和官方 [vLLM](https://github.com/vllm-project/vllm)（`v0.34.0`），并集成 `@cghgoe` 的 [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292)。本仓库已精简移除 T10 与非 Qwen4 的冗余配置，全部新增 7 组 SM75 CUDA 扩展均禁用 `--use_fast_math`（严格 IEEE-754 + FP32 累加），完整保留上游许可证与署名。

## 实测对比：上游原版 `v0.3.5-post4` vs 当前优化版

同机实测环境：`2x RTX 2080 Ti 22GB`（SM75，NVLink NV2，TP2，功耗墙 `250 W`）、`AMD EPYC 7302`、`31.17 GiB` 内存、FP8 KV；上游基线为未改动的 `weicj/vLLM-2080Ti-Definitive v0.3.5-post4`（按上游 `2x2080Ti 4x262K` 默认开启 Humming MoE、BLNHC 布局与 4096 分块，并同样做 PLE 页缓存预热以确保公平对比）。

### 1. 开启 DFlash2 投机解码（`K=7`）

| 测试场景 | 上游原版 `v0.3.5-post4`（PP / TG / 单步） | 当前优化版（PP / TG / 单步） | Decode 提速 |
| --- | ---: | ---: | ---: |
| 合成 4K 输入 / 128 输出 | `6247.3` / `414.19 tok/s`（`19.16 ms`） | `6409.6` / `607.89 tok/s`（`13.06 ms`，`AL=8.00`） | `+46.8%` |
| 合成 32K 输入 / 512 输出 | `5450.5` / `414.08 tok/s`（`19.28 ms`） | `5893.2` / `617.07 tok/s`（`12.94 ms`，`AL=8.00`） | `+49.0%` |
| 真实代码 4K 输入 / 512 输出 | `5550.0` / `226.93 tok/s`（`19.41 ms`） | `5420.8` / `346.38 tok/s`（`13.41 ms`，`AL=4.67`） | `+52.6%` |
| 真实代码 32K 输入 / 512 输出 | `5326.8` / `228.68 tok/s`（`19.77 ms`） | `5785.3` / `322.36 tok/s`（`13.32 ms`，`AL=4.32`）* | `+41.0%` |
| 中文技术 4K 输入 / 512 输出 | `5759.3` / `144.66 tok/s`（`19.20 ms`） | `5579.5` / `212.70 tok/s`（`13.20 ms`，`AL=2.81`） | `+47.0%` |
| 4 并发代码（4K / 256） | `5360.3` / `264.27 tok/s`（`67.10 ms`，单路 `66.1`） | `5800.6` / `462.99 tok/s`（`39.67 ms`，单路 `115.7`） | `+75.2%` |

`*` 32K 代码此轮在后台同步下载 42GB 模型占盘时测得（PLE 页缓存驻留 66.2%）；同算子宿主机独享内存满预热时为 `349.23 tok/s`（`13.30 ms/step`）。

### 2. 关闭草稿，纯主模型解码（`T=1` 无草稿）

| 测试场景 | 上游原版 `v0.3.5-post4`（PP / TG / 延迟） | 当前优化版（PP / TG / 延迟） | Decode 提速 |
| --- | ---: | ---: | ---: |
| 短上下文（256 / 512） | `-` / `88.97 tok/s`（`11.24 ms`） | `-` / `139.54 tok/s`（`7.17 ms`） | `+56.8%` |
| 合成 4K / 512 | `6123.6` / `86.59 tok/s`（`11.55 ms`） | `6251.1` / `137.21 tok/s`（`7.29 ms`） | `+58.5%` |
| 真实代码 4K / 512 | `3064.6`** / `86.09 tok/s`（`11.62 ms`） | `5476.3` / `135.73 tok/s`（`7.37 ms`） | `+57.7%` |
| 真实代码 32K / 512 | `5239.9` / `85.22 tok/s`（`11.73 ms`） | `5668.0` / `135.03 tok/s`（`7.41 ms`） | `+58.4%` |
| 中文技术 4K / 512 | `5744.1` / `86.06 tok/s`（`11.62 ms`） | `5562.5` / `136.01 tok/s`（`7.35 ms`） | `+58.0%` |
| 4 并发无草稿（4K / 256） | `5565.3` / `216.48 tok/s`（单路 `54.1`） | `5929.0` / `316.30 tok/s`（单路 `79.1`） | `+46.1%` |

`**` 上游默认 `MAX_BATCHED_TOKENS=4096`，4K 代码样本实际 4119 tokens 触发两段分块预填充与首次 JIT。

### 3. 精度（KL）、功能验收与如实代价

- **直接对比上游 `v0.3.5-post4` 的 KL 校验**：
  - `T=8 DFlash2` 对比上游 `T=8`：`kl_en / kl_code / kl_zh` 全部 `16/16`（共 **`48/48`** 贪心 token 完全一致），`kl_code` 首步 KL 为 `4.90e-6`（均值 `1.90e-4`），`kl_zh` 首步 KL 为 `9.55e-4`，`kl_en` 首步 KL 为 `1.38e-2`。
  - `T=1` 无草稿对比上游 `T=1`：`kl_code` `16/16`（首步 KL `4.05e-7`，均值 `8.80e-5`）、`kl_zh` `16/16`（首步 KL `5.67e-3`）；`kl_en` 在第 7 token 出现近概率平局分叉（`7/16`，首步 KL `4.58e-3`），该位置上游自身的 `T=8` 与 `T=1` 之间也同样在第 7 token 分叉，而当前优化版内部的 `T=8` 与 `T=1` 保持 `48/48` 完全一致（`kl_en / kl_zh` 首步 KL 为 `0.0`）。
- **功能验收**：思考模式（`reasoning-parser qwen4`）PASS、工具调用（`tool-call-parser qwen4`）PASS、真 >64K 大海捞针（`66,752` prompt tokens）PASS（精确召回，总耗时 `11.93 s`，端到端约 `5595 tok/s`）。
- **代价披露**：受 `MAX_BATCHED_TOKENS=8192`、每流 NF12 暂存缓冲与异步 PLE 缓存影响，当前可用 KV 池为 `T=8: 5.34 GiB / 685,730 tokens`（262K 并发 `2.62x`）、`T=1: 6.48 GiB / 1,084,668 tokens`（262K 并发 `4.14x`），低于上游 `4096` 分块默认配置（`6.40 GiB / 841,791` 与 `7.48 GiB / 1,251,832`）。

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
git clone -b 0.3.x https://github.com/HHD-Qixuan/vLLM-2080Ti-Definitive.git
cd vLLM-2080Ti-Definitive

docker build --platform linux/amd64 \
  -f docker/sm75/Dockerfile.qwen4-tp2-overlay \
  -t vllm-2080ti-qwen4-tp2-opt:v0.3.5-post4 .
```

说明：如果本地已有旧版 `v0.3.5-post1` / `post2` / `post3` 镜像，可追加 `--build-arg BASE_IMAGE=ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post1`，构建脚本会自动补齐上游增量。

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

1. **原生 SM75 Warp 特化 Tensor Core NVFP4 MoE（`sm75_nvfp4_moe.cu`）**：直接原地读取 Marlin 重排后的 NVFP4 权重与 `S0E5M3` scale，用 `mma.sync.aligned.m16n8k8` 实现小批路由专家核（不增权重显存），`M=1` 较 Marlin 快 `2.24x`、`M=8` 快 `1.28x`。
2. **0-ULP 逐比特无损权重压缩 `FP16-NF12` + 融合路由/共享专家 + 合并解码（`nf12_sm75.cu`、`nf12_linear.py`）**：定长 12-bit 超原子加紧凑逃逸表（逃逸率 `0.43%–1.82%`，逐比特可逆），在寄存器内零分支直连 GEMV 与 `mma.sync.m16n8k8`（`lm_head` 等效带宽 `711 GB/s`，突破 2080 Ti 物理 `616 GB/s` 上限）；融合单核 `Router+TopK(256, k=8)`、双核原地累加 `Shared Expert`、按 CUDA Stream 隔离的 Prefill 缓冲与 4-warp 128B `uint4` 合并解码核（`446.3 GB/s`）。
3. **SM75 FP16 融合 `qsa_prepare` 与精确软件 FP8 E4M3FN 写入（`qsa_prepare.py`、`qsa.py`、`qsa_indexer.py`）**：用 exact IEEE-754 RNE 饱和软件转换（覆盖全部 65,536 种 FP16 位型，0 误差）解锁 SM75 融合 QSA 准备核，将 10 层 150+ 次零散启动合并为 10 次 Triton 启动（`14.16x` @ `T=1`、`7.30x` @ `T=8`）。
4. **TP2 NVLink IPC 融合通信族（`sm75_ipc_ops.cu`、`sm75_ipc_bridge.py`）**：单核 NVLink IPC 融合 `AllReduce + HC Combine + GroupedGemmaRMSNorm`（带内 `+0.0 -> -0.0` 哨兵）、直连 P2P 2D AllGather、单核 TP2 `topk1` 与单核 DFlash2 scale 同步（`2.58 us/次`），在 `_dflash2_grouped_conv_kernel` 内折叠 `1/32` 缩放。
5. **零同步 GPU 触发异步 PLE 工作线程（`sm75_async_ple.cu`、`ple_mmap_gather.cpp`）**：pinned-memory 环形队列由 GPU 核直接触发后台 PLE 查表并写回显存，35.6 MB/进程无锁热行缓存（262,144 槽位）+ 多缺失并发预取，32 GiB 内存主机无需 `cpu_offload`。
6. **SM75 融合 FP16 HC v3、GDN 跨步零拷贝与 2 核贪心拒绝采样（`sm75_hc.cu`、`fused_sigmoid_gating.py`、`rejection_sampler.py`、`sm75_moe_ops.cu`）**：81 层 HC 全 FP32 累加单核融合；消除 GDN 60 次拷贝启动（0-ULP）；DFlash2 贪心验证收敛为 2 核快路径；合入 PR #292 WMMA QSA 解码核进 CUDA Graph。

---

## 致谢与许可证

本仓库是基于 [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)（`github.com/weicj`）与上游 [vLLM](https://github.com/vllm-project/vllm) 的硬件定向派生版本，遵循 Apache-2.0 与 MIT 许可证（详见 [LICENSE](LICENSE) 与 `licenses/`）。感谢 `weicj`、`@cghgoe`（PR #292 / #293）、[FlashInfer](https://github.com/flashinfer-ai/flashinfer)、[QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA) 与 [weicj/FlashQLA-SM70-SM75](https://github.com/weicj/FlashQLA-SM70-SM75) 等上游贡献者。
