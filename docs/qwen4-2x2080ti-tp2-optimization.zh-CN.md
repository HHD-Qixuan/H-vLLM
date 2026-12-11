# hhd_vllm：Qwen4-35B-A3B-NVFP4 双 2080 Ti 22G 严格无损优化技术方案与实测台账

[English](qwen4-2x2080ti-tp2-optimization.md) | 简体中文

**hhd_vllm** 首期面向 **双 RTX 2080 Ti 22GB（SM75 / NVLink / TP2）上的 `Qwen4-35B-A3B-NVFP4`（含可选 `DFlash2` 草稿）与后续 Qwen4 系列**，在保持输出质量与精度严格可靠的前提下，通过可复用的数学无损方法把速度推至硬件极限（后续逐步扩展至 30 系等更多显卡与模型）。本仓库基于上游 [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)（同步至 `v0.3.5-post4`）和官方 [vLLM](https://github.com/vllm-project/vllm)（`v0.34.0`），集成 `@cghgoe` 的 [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292)。全部 11 个原生扩展（10 个 CUDA + 1 个 C++/OpenMP）在 `docker/sm75/qwen4/build-sm75.py` 中统一禁用 `--use_fast_math`，确保严格 IEEE-754 算术与 FP32 累加。

## 1. 测试环境与对照基线

- 硬件：`2x RTX 2080 Ti 22GB`（SM75，NVLink NV2，TP2，功耗墙锁定 `250 W`，实测单卡 HBM 峰值 `598.4 GB/s`），`AMD EPYC 7302 16-Core`，`31.17 GiB` 内存。
- 权重：直接加载官方原版 `RadixArk/Qwen4-35B-A3B-NVFP4`（含 19.1 GiB PLE 表，不改写磁盘权重格式）+ `RadixArk/Qwen4-35B-A3B-Dflash2`，FP8 KV，DFlash2 `K=7`。
- 上游基线：未改动的 `weicj/vLLM-2080Ti-Definitive v0.3.5-post4`（按上游 `2x2080Ti 4x262K` 默认配置并同样预热 PLE 页缓存）。
- 当前最新版（`v0.3.5-post4-opt4`）：基于 `v0.3.5-post4` 通过 `docker/sm75/Dockerfile.qwen4-tp2-overlay` 单层构建的不可变镜像，使用 `MOE_BACKEND=marlin`、`NF12 all_dense + HC=1`、`Exact MIPS LMHead` 与全套无损 SM75 扩展。当前阶段专注单并发 Decode 极致优化，草稿专项优化、Prefill 专项优化与多并发性能优化列为后续待办项。

## 2. 上游 `v0.3.5-post4` vs 当前最新版 `v0.3.5-post4-opt4` 同机实测

### 2.1 关闭草稿，纯主模型解码（`T=1` 无草稿）

| 场景 | 上游原版 `v0.3.5-post4` (PP / TG / 延迟) | 当前最新版 `v0.3.5-post4-opt4` (PP / TG / 延迟) | Decode 增益 |
| --- | ---: | ---: | ---: |
| 短上下文（256 / 512） | `-` / `88.97` / `11.24 ms` | `-` / `179.96` / `5.56 ms` | `+102.3%` |
| 合成 4K / 512 | `6123.6` / `86.59` / `11.55 ms` | `6169.9` / `177.28` / `5.64 ms` | `+104.7%` |
| 真实代码 4K / 512 | `3064.6` * / `86.09` / `11.62 ms` | `5736.7` / `175.81` / `5.69 ms` | `+104.2%` |
| 真实代码 32K / 512 | `5239.9` / `85.22` / `11.73 ms` | `5777.2` / `173.72` / `5.76 ms` | `+103.8%` |
| 中文技术 4K / 512 | `5744.1` / `86.06` / `11.62 ms` | `5821.2` / `175.30` / `5.70 ms` | `+103.7%` |
| 可用 KV 池 | `7.48 GiB / 1,251,832 tokens`（`4.78x` @ 262K） | `6.47 GiB / 1,082,768 tokens`（`4.13x` @ 262K） | `-1.01 GiB` |

`*` 上游默认 `MAX_BATCHED_TOKENS=4096`，4K 代码样本 4,119 tokens 触发 2 段分块与首次 JIT。

8 组常用采样器实测（`T=1` 无草稿，256 tok）：`T=0` 贪婪 `177.60`、`T=0.7` 纯采样 `177.89`、`T=0.7 + min_p=0.05` `176.71`、`T=0.7 + 全惩罚` `171.33`、`T=0.7 + top_p=0.95 + top_k=20` `163.39`、`T=0.7` 无种子 `163.41`、`T=0.7 + presence=1.5 + top_k=20` `163.07`、`T=0.7 + top_p=0.95` `162.85 tok/s`。

### 2.2 开启 DFlash2 投机解码（`T=8`，`K=7`）

| 场景 | 上游原版 `v0.3.5-post4` (PP / TG / 单步 / AL) | 当前最新版 `v0.3.5-post4-opt4` (PP / TG / 单步 / AL) | Decode 增益 |
| --- | ---: | ---: | ---: |
| 合成 4K / 128 | `6247.3` / `414.19` / `19.16 ms` / `8.00` | `6229.6` / `662.55` / `11.98 ms` / `8.00` | `+60.0%` |
| 合成 32K / 512 | `5450.5` / `414.08` / `19.28 ms` / `8.00` | `5944.7` / `671.08` / `11.90 ms` / `8.00` | `+62.1%` |
| 真实代码 4K / 512 | `5550.0` / `226.93` / `19.41 ms` / `4.47` | `5553.2` / `383.27` / `12.35 ms` / `4.80` | `+68.9%` |
| 真实代码 32K / 512 | `5326.8` / `228.68` / `19.77 ms` / `4.52` | `5835.5` / `365.18` / `12.27 ms` / `4.52` | `+59.7%` |
| 中文技术 4K / 512 | `5759.3` / `144.66` / `19.20 ms` / `2.79` | `5617.5` / `219.72` / `12.11 ms` / `2.67` | `+51.9%` |
| 可用 KV 池 | `6.40 GiB / 841,791 tokens`（`3.21x` @ 262K） | `5.32 GiB / 687,328 tokens`（`2.62x` @ 262K） | `-1.08 GiB` |

### 2.3 KL 一致性深度审计（20 提示词无前缀缓存）

关闭前缀缓存（`ENABLE_PREFIX_CACHING=0`），对 20 条提示词（11 条短题 `M<=32` + 9 条长题 `M>64`，覆盖中/英/代码/数学）逐 token 统计 top-20 logprobs 的 KL 散度：

| 对照组合 | Decode 中位 KL | 全步中位 KL | 全步均值 KL | Top-1 一致率 | 16 token 全一致 |
| --- | :---: | :---: | :---: | :---: | :---: |
| 未改动上游 `C=1` 自身重复（第 2 次 vs 第 1 次） | `2.46e-4` | `2.70e-4` | `6.62e-3` | `97.76%` (`262/268`) | `14/20` |
| 未改动上游自身批间（`B=2` vs `C=1`） | `1.00e-3` | `1.07e-3` | `8.74e-3` | `97.32%` (`254/261`) | `13/20` |
| 当前版 `C=1` 自身重复 | `4.36e-5` | `4.13e-5` | `4.76e-3` | `98.55%` (`271/275`) | `16/20` |
| 当前版 `C=1` vs 未改动上游 `C=1` | `6.83e-4` | `7.96e-4` | `9.76e-3` | `98.21%` (`274/279`) | `15/20` |

归因：未改动上游 Marlin NVFP4 MoE 的 split-K FP16 原子加具有固有 1 ULP 累加非确定性，在 40 层 256 专家 top-8 路由边界上自身即可触发单步 `1e-2 ~ 5e-1` 波动。当前版相对上游的中位偏差低于上游自身批间噪声，`kl_code`（`step0_kl=1.96e-6`）与 `kl_zh` 均 16/16 全一致。

### 2.4 公开前沿题库 SuperGPQA 配对评测（全 13 学科门类）

从 `m-a-p/SuperGPQA`（研究生级 10 选 1 综合评测集，285 个子学科归属 13 大门类）按门类分层抽样 130 题（每门类 10 题，固定种子 2026），在未改动上游 `v0.3.5-post4` 与当前版 `v0.3.5-post4-opt4` 上同条件单流无草稿（`C=1`，`max_tokens=2048`）各跑两组采样：

| 评测组 | 采样配置 | 题量 | 未改动上游得分 / 耗时 | 当前版得分 / 耗时 | 差值 | 逐题一致率 | UpOnly / ClOnly | McNemar p |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `supergpqa` | `T=0.0` 贪婪 (`C=1`) | 130 | `70/130` (`53.85%`) / `408.1 s` | `77/130` (`59.23%`) / `238.0 s` | `+5.38%` | `85.4%` | `6 / 13` | `0.1671` |
| `supergpqa_samp` | `T=0.6, top_p=0.95, top_k=20, min_p=0.05, pres=0.5, seed=42` | 130 | `72/130` (`55.38%`) / `439.3 s` | `71/130` (`54.62%`) / `199.1 s` | `-0.77%` | `83.8%` | `11 / 10` | `1.0000` |
| 合计 | 贪婪 + 全过滤采样 | 260 | `142/260` (`54.62%`) / `847.4 s` | `148/260` (`56.92%`) / `437.1 s` | `+2.31%` | `84.6%` | `17 / 23` | `0.4296` |

如实披露：当前版在两组中各有 1 题触及 2048 token 输出上限（Science 题 `supergpqa_ad740802c82c` 仍答对，Economics 题 `supergpqa_dc93ec82511d` 答错），上游 0 题截断。

功能验收：多模态 PNG 识图 PASS（`0.24 s`，输出 `red and blue`）、思考模式（`reasoning-parser qwen4`）PASS、工具调用（`tool-call-parser qwen4`）PASS、真 >64K 大海捞针（`66,752` prompt tokens）PASS（无草稿 `12.34 s` / DFlash2 `12.10 s`）。

### 2.5 稳态 CUPTI 瓶颈拆解（`v0.3.5-post4-opt4`，纯 `T=1` 无草稿）

单步 GPU 核启动数已从 Phase 4 的 `584` 压降至 **`378`**（-35.3%），单步 GPU 核总耗时 **`5.513 ms`**（无 profile 端到端墙钟 **`5.56 ms`**，宿主机 Python 异步调度暴露开销不足 `0.10 ms`）：

| 模块 | 调用数 / 步 | 耗时 (ms) | 说明 |
| --- | ---: | ---: | --- |
| NF12 稠密主干 GEMV (81L) | 81 | `2.198` | 0-ULP 12.18 b/w，有效带宽 ~455 GB/s |
| 单核融合 HC-TP2 + NVLink IPC | 82 | `1.110` | 68-CTA 8-warp 三核合一 + 专用 5 KB IPC 槽 |
| 单核融合 NVFP4 MoE + SharedDown | 40 | `0.948` | 288-CTA x 8-warp + 16B `uint4` NVLink prepush |
| Router + SharedGateUp | 40 | `0.397` | 单核融合 0-ULP 路由与共享门控 |
| Exact MIPS LMHead | 8 | `0.283` | 4-bit INT8 Tensor Core 精确剪枝 + 边界桶采样 |
| GDN 30L (融合 `conv1d` + `GatedRMSNorm`) | 30 | `0.270` | 零溢出原生 SM75 CUDA 递归核 |
| QSA 10L (含精确 Top-512 融合) | 52 | `0.213` | WMMA 解码 + 融合精确 Top-512 索引 |
| 其他 (Norm/RoPE/五合一 PLE 准备) | 45 | `0.094` | 五合一 PLE 核 `112.3 us -> 5.5 us` |

## 3. 核心无损优化清单（累计 11 个零 `--use_fast_math` 原生扩展）

1. **零同步通用精确采样器 `Exact MIPS LMHead`（`sm75_exact_lmhead.cu`、`sm75_exact_lmhead.py`、`model_runner.py`）**：
   - 基于 4-bit 权重量化行元数据与 SM75 INT8 Tensor Core（`mma.sync.aligned.m8n8k16`）计算精确柯西-施瓦茨上界，对贪婪、`T>0` Gumbel-Max 与 `min_p>0` 无损剪枝词表；
   - 对 `min_p == 0` 场景直通 4-row NF12 + 68-CTA 256-bin 并行边界桶精确采样，支持 `top_k`、`top_p` 与非递增惩罚项；2-GPU 离线测试 `0/212` 失配。
2. **单核 68-CTA 8-warp 融合 `M=1` HC-TP2（`sm75_hc_fused.cu`、`sm75_ipc_ops.cu`、`hyperconnection.py`）**：将 `Combine+RMSNorm + HC_Down + HC_Up` 合并为单核，配专用 5 KB IPC 槽、无 `__threadfence` 与 16B `uint4` NVLink 写，0-ULP 比特精确，`REG:62 STACK:0`，单步省 `0.31 ms`。
3. **单核融合 `M=1` NVFP4 MoE + SharedDown + 16B Prepush（`sm75_nvfp4_moe.cu`、`moe_runner.py`）**：288-CTA x 8-warp 单核原地消费 Marlin NVFP4 权重并融合 `SharedDown` 与 NVLink 预推，消除 40 次独立核启动（`M=2..8` 保持多流 Shared+MoE 重叠）。
4. **0-ULP 逐比特无损权重压缩 `FP16-NF12`（`nf12_sm75.cu`、`nf12_linear.py`）**：启动期在线将官方 FP16 稠密层压缩为定长 12-bit 超原子加紧凑逃逸表（逃逸率 `0.43%–1.82%`，100% 逐比特可逆），寄存器内零分支解码直连 GEMV 与 `mma.sync.m16n8k8`，辅以 128B `uint4` 合并 Prefill 解码核。
5. **GDN 单核 `conv1d+decode+GatedRMSNorm`、精确 QSA Top-512 与五合一 PLE 准备核（`sm75_gdn_decode.cu`、`sm75_qsa_topk.cu`、`sm75_async_ple.cu`、`ple_mmap_gather.cpp`）**：
   - 将每层 `causal_conv1d_update` 并入 GDN decode 前导，减少 30 次/步核启动；
   - 新增 `sm75_qsa_topk_ext` 精确 Top-512 融合索引核；
   - 新增 `prepare_and_trigger` 单核将非图区间 5 次 PLE 准备发射合为 1 次（200 组随机边界 `200/200` 比特一致，延迟 `112.3 us -> 5.5 us`）；
   - 移除 2 个死扩展（`sm75_hc_v3_ext`、`sm75_router_gemm_ext`），清除 `qwen4_sm75_qsa_indexer` 历史 `--use_fast_math`，并修复 `qsa.py` 恢复上游 NVFP4 KV 支持。

## 4. 试过但证伪或回退的项（如实记录）

- **亚 12-bit 权重压缩（`NF11-ideal` / `NF11-exact`）**：打破字节/4 字节对齐与 `uint4` 固定步长，真实 Qwen4 权重下有效带宽从 `502.8 GB/s` 暴跌至 `390.7–436.6 GB/s`，反而慢 `+46.6 ~ +236.5 us`，严格证伪回退。
- **主干 NF12 GEMV 16 行连续超原子（`simt16_w2` / `mma16_w4`）**：合成 0% 逃逸微基准虽快，但真实 ~2% 逃逸率下加剧 warp 发散与波尾未对齐，端到端慢 `+0.03 ms`，已回滚。
- **GDN 30 层 1 波 64 CTA（`RPW=8, NW=4`）与 QSA `M=1` 下调 `splits=16`**：GDN 寄存器升至 86 导致掉波无收益，QSA 长上下文下调 `splits` 反退化 `+0.102 ms`，均已回滚。
- **GPU Suffix 跳过草稿与混合分支（`speculator.py`）**：`skip` 脱离 CUDA Graph 退化 `+1.30 ms`，`blend` 默认未启用，已于清洗阶段完全还原 `speculator.py` 为上游零差异。
- **Prefill `N/2` 双流重叠解码、`ZipServ` 变长位流对比与早期回退项**：`engram cpu_offload=true`（31 GiB 内存卡死）、`VLLM_MARLIN_USE_ATOMIC_ADD=1`、`DRAFT_ATTN_BACKEND=FLASHINFER`、`MAX_BATCHED_TOKENS=16384` 等均已实测回退。

## 5. 论文与开源项目引用

详见仓库根目录 [README.md](../README.md) 中的完整上游致谢、开源组件与 arXiv 论文列表（含 vLLM `2309.06180`、FlashInfer `2501.01005`、MARLIN `2408.11743`、DFloat11 `2504.11651`、NeuZip `2410.20650`、ZipServ `2603.17435`、Speculative Decoding `2211.17192`、DFlash `2602.06036`、Gated Delta Networks `2412.06464`、Hyper-Connections `2409.19606`、A\* Sampling `1411.0030`、Min-p Sampling `2407.01082` 及 SuperGPQA `2502.14739`）。
