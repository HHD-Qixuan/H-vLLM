# Qwen4-35B-A3B-NVFP4 双 2080 Ti 22G 深度无损优化技术方案与实测台账

[English](qwen4-2x2080ti-tp2-optimization.md) | 简体中文

基于上游 [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)（已同步至 `v0.3.5-post4`）和官方 [vLLM](https://github.com/vllm-project/vllm)（`v0.34.0`），合入 `@cghgoe` 的 [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292)（`933d945a`）。全部 8 组新增 SM75 CUDA 扩展在 `docker/sm75/qwen4/build-sm75.py` 中以 `-O3` 编译且严禁 `--use_fast_math`，保证精确 IEEE-754 算术与 FP32 累加，上游许可证与署名完整保留。

## 1. 测试环境与对照基线

- 硬件：`2x RTX 2080 Ti 22GB`（SM75，NVLink NV2，TP2，功耗墙锁定 `250 W`），`AMD EPYC 7302 16-Core`，`31.17 GiB` 内存。
- 权重：`RadixArk/Qwen4-35B-A3B-NVFP4`（含 19.1 GiB PLE 表）+ `RadixArk/Qwen4-35B-A3B-Dflash2`，FP8 KV，DFlash2 `K=7`。
- 上游基线：未改动的 `weicj/vLLM-2080Ti-Definitive v0.3.5-post4`（按上游 `2x2080Ti 4x262K` 配置默认开启 `VLLM_SM75_PREFER_HUMMING=1`、`KV_CACHE_LAYOUT=BLNHC`、`MAX_BATCHED_TOKENS=4096`、`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32`，同样预热 PLE 页缓存）。
- 当前最新版（`v0.3.5-post4-opt3`）：基于 `v0.3.5-post4` 通过 `docker/sm75/Dockerfile.qwen4-tp2-overlay` 构建的不可变镜像，使用 `MOE_BACKEND=marlin`（激活原生 `sm75_nvfp4_moe_ext`）、`NF12 all_dense + HC=1`、`147k` 裁剪草稿头与全套 Phase 1/2/3 无损内核。

## 2. 上游 `v0.3.5-post4` vs 当前最新版 `v0.3.5-post4-opt3` 同机实测

### 2.1 开启 DFlash2 投机解码（`T=8`，`K=7`）

| 场景 | 上游原版 `v0.3.5-post4` (PP / TG / 单步 / AL) | 当前最新版 `v0.3.5-post4-opt3` (PP / TG / 单步 / AL) | Decode 增益 |
| --- | ---: | ---: | ---: |
| 合成 4K / 128 | `6247.3` / `414.19` / `19.16 ms` / `8.00` | `6537.5` / `635.17` / `12.49 ms` / `8.00` | `+53.4%` |
| 合成 32K / 512 | `5450.5` / `414.08` / `19.28 ms` / `8.00` | `5905.1` / `646.28` / `12.35 ms` / `8.00` | `+56.1%` |
| 真实代码 4K / 512 | `5550.0` / `226.93` / `19.41 ms` / `4.47` | `5593.1` / `378.77` / `12.85 ms` / `4.91` | `+66.9%` |
| 真实代码 32K / 512 | `5326.8` / `228.68` / `19.77 ms` / `4.52` | `5755.3` / `351.78` / `12.74 ms` / `4.49` | `+53.8%` |
| 中文技术 4K / 512 | `5759.3` / `144.66` / `19.20 ms` / `2.79` | `5673.3` / `200.93` / `12.59 ms` / `2.55` * | `+38.9%` |
| 4 并发代码（4K / 256） | `5360.3` / `264.27` / `67.10 ms` / `4.44` | `5764.7` / `455.59` / `38.75 ms` / `4.42` | `+72.4%` |
| 可用 KV 池 | `6.40 GiB / 841,791 tokens`（`3.21x` @ 262K） | `5.31 GiB / 685,730 tokens`（`2.62x` @ 262K） | `-1.09 GiB` |

`*` 单步耗时从 `19.20 ms` 降至 `12.59 ms`（`-34.4%`）；受该轮平局分叉影响 `AL` 为 `2.55`，同代码另一轮 `AL=2.81` 时为 `223.98 tok/s`（`12.54 ms/step`）。

### 2.2 关闭草稿，纯主模型解码（`T=1` 无草稿）

| 场景 | 上游原版 `v0.3.5-post4` (PP / TG / 延迟) | 当前最新版 `v0.3.5-post4-opt3` (PP / TG / 延迟) | Decode 增益 |
| --- | ---: | ---: | ---: |
| 短上下文（256 / 512） | `-` / `88.97` / `11.24 ms` | `-` / `151.21` / `6.61 ms` | `+70.0%` |
| 合成 4K / 512 | `6123.6` / `86.59` / `11.55 ms` | `6474.9` / `148.49` / `6.73 ms` | `+71.5%` |
| 真实代码 4K / 512 | `3064.6` ** / `86.09` / `11.62 ms` | `5445.2` / `147.04` / `6.80 ms` | `+70.8%` |
| 真实代码 32K / 512 | `5239.9` / `85.22` / `11.73 ms` | `5698.3` / `145.82` / `6.86 ms` | `+71.1%` |
| 中文技术 4K / 512 | `5744.1` / `86.06` / `11.62 ms` | `5479.1` / `146.70` / `6.82 ms` | `+70.5%` |
| 4 并发无草稿（4K / 256） | `5565.3` / `216.48`（单路 `54.1`） | `5970.0` / `323.77`（单路 `80.9`） | `+49.6%` |
| 可用 KV 池 | `7.48 GiB / 1,251,832 tokens`（`4.78x` @ 262K） | `6.46 GiB / 1,080,869 tokens`（`4.12x` @ 262K） | `-1.02 GiB` |

`**` 上游默认 `MAX_BATCHED_TOKENS=4096`，4K 代码样本 4,119 tokens 触发 2 段分块与首次 JIT。

### 2.3 KL 一致性与功能验收（直接对比上游 `v0.3.5-post4`）

| 对比组合 | `kl_en` (一致 / `step0_kl` / 前缀 `mean_kl`) | `kl_code` (一致 / `step0_kl` / `mean_kl`) | `kl_zh` (一致 / `step0_kl` / `mean_kl`) |
| --- | --- | --- | --- |
| 当前 `T=8` vs 上游 `v0.3.5-post4 T=8` | `6/16` / `1.66e-2` / `6.44e-3` | `16/16` / `1.13e-6` / `1.45e-4` | `16/16` / `4.58e-3` / `3.34e-3` |
| 当前 `T=1` vs 上游 `v0.3.5-post4 T=1` | `6/16` / `6.35e-3` / `6.84e-3` | `16/16` / `7.07e-7` / `4.75e-5` | `16/16` / `1.49e-2` / `4.53e-3` |
| 当前 `T=8` vs 当前 `T=1`（投机等价） | `7/16` / `0.00e+0` / `8.11e-4` | `16/16` / `1.59e-6` / `3.36e-4` | `16/16` / `0.00e+0` / `1.10e-4` |
| 上游 `T=8` vs 上游 `T=1`（参考） | `7/16` / `2.23e-3` / `4.74e-3` | `16/16` / `3.23e-7` / `2.71e-4` | `16/16` / `5.12e-3` / `1.97e-3` |

功能验收（`v0.3.5-post4-opt3` 无外挂镜像）：
- 思考模式（`enable_thinking=True`，`reasoning-parser qwen4`）：PASS（`reasoning_chars=106`，准确解出 `86.25`）。
- 工具调用（`tool-call-parser qwen4`）：PASS（准确生成 `query_gpu_telemetry({"host": "gpu-node-02", "device_index": 2})`）。
- 真 >64K 大海捞针（`66,752` prompt tokens）：PASS（精确召回 `TITAN-9472-COBALT`，耗时 `12.29 s`，端到端约 `5431.8 tok/s`）。

### 2.4 稳态 CUPTI 瓶颈拆解（`v0.3.5-post4-opt3`）

- `T=1` 无草稿：端到端 `6.61 ms/tok`，GPU 实际忙碌 `6.559 ms`，宿主机 Python/调度额外开销仅 **`0.05 ms`（0.8%）**。
- `T=8` DFlash2：单步端到端 `12.35–12.49 ms`，GPU 实际跨度 `12.35–12.45 ms`，宿主机开销仅 **`~0.14 ms`（1.1%）**；GDN 30 层合计 `0.544 ms`（达 HBM 物理带宽上限 98%），`lm_head` 达物理上限 93%。

## 3. 核心无损优化清单（累计 3 阶段）

1. **TP2 流水线重叠 NF12 HyperConnection（`nf12_sm75.cu`、`sm75_ipc_ops.cu`、`hyperconnection.py`、`model.py`）**：将 80 层 HC 稠密矩阵与 TP2 通信按 `up_warps=4` 切分，借带内 `-0.0` NVLink IPC 实现跨卡收发与计算流水线重叠（0-ULP，可由 `VLLM_SM75_HC_TP2=0` 关闭）。
2. **零寄存器溢出原生 SM75 CUDA GDN 解码与门控 RMSNorm 融合核（`sm75_gdn_decode.cu`、`qwen_gdn_linear_attn.py`）**：用 `cfg=2`（`2x4=8 CS`）、`lane==0` 标量门控与提升的 SMEM 原子累加实现零溢出 Turing CUDA 递归核，原生兼容混合 KV 跨步状态（`ssm_state.stride(1)==16384`）与 FP16/FP32 `norm_w`，`T=1` 单核融合 Gated RMSNorm，`T>1` 走并行 RMSNorm（可由 `VLLM_SM75_GDN_CUDA=0` 关闭）。
3. **原生 SM75 NVFP4 MoE、多流 Shared+MoE 重叠与单流 Router 融合（`sm75_nvfp4_moe.cu`、`nf12_sm75.cu`、`marlin_moe.py`、`moe_runner.py`、`qwen2_moe.py`）**：
   - 原地读取 Marlin 重排 NVFP4 权重与 `S0E5M3` scale（`mma.sync.aligned.m16n8k8`，不增权重显存，`M=1` 较 Marlin 快 `2.24x`、`M=8` 快 `1.28x`）；
   - `M=1` 单流融合单核 `nf12_router_shared_gate_up_m1`（0-ULP，40 层省 `0.174 ms`）；
   - `M=2..4` 单屏障 SMEM 路由核 `nf12_router_topk_softmax_1bar_256_k8`；
   - `2 <= M <= 8` 启用多流 Shared+MoE 重叠、内联路由分组与 MoE 尾部原地融合累加（`M=1` 保持单流避免事件同步开销）。
4. **0-ULP 逐比特无损权重压缩 `FP16-NF12` 及合并 Prefill 解码核（`nf12_sm75.cu`、`nf12_linear.py`）**：定长 12-bit 超原子加紧凑逃逸表（逃逸率 `0.43%–1.82%`，压缩比 `75.4%–76.8%`，100% 逐比特可逆），寄存器内零分支直连 `M=1` GEMV 与 `mma.sync.m16n8k8`（`lm_head` 等效带宽 `711 GB/s`，突破 2080 Ti 物理 `616 GB/s`）；按 `(dev_idx, stream_id)` 隔离 `_NF12_SCRATCH` 并以 4-warp 128B `uint4` 合并解码核（`446.3 GB/s`）兼顾 Prefill。
5. **QSA 融合准备、SM75 `num_splits=16` 调优与条件补零（`qsa_prepare.py`、`qsa.py`、`ops/qsa.py`、`qsa_indexer.py`）**：exact IEEE-754 RNE 饱和软件 FP8 转换（65,536 种 FP16 位型 0 误差）将 10 层 150+ 次启动合为 10 次 Triton 启动；`3 <= base_programs <= 24` 将 SM75 QSA `num_splits` 从 64 降至 16（FP32 中间显存流量减为 1/4，10 层 `T=8` 省 `0.093 ms`），且仅当存在 padding 行时执行 `output[num_tokens:].zero_()`。
6. **TP2 NVLink IPC 融合通信族 + 零同步 GPU 触发异步 PLE（`sm75_ipc_ops.cu`、`sm75_async_ple.cu`、`ple_mmap_gather.cpp`）**：单核融合 `AllReduce + HC Combine + GroupedGemmaRMSNorm`、直连 P2P 2D AllGather、单核 TP2 `topk1`、单核 DFlash2 scale 同步（`2.58 us/次`）；GPU 触发 pinned-memory 环形队列后台 PLE 查表 + 262,144 槽位无锁热行缓存 + 并发预取，32 GiB 主机无需 `cpu_offload`。
7. **SM75 融合 FP16 HC v3、GDN 跨步零拷贝与 2 核贪心拒绝采样（`sm75_hc.cu`、`sm75_moe_ops.cu`、`fused_sigmoid_gating.py`、`rejection_sampler.py`）**：全 FP32 累加单核融合 HC v3；GDN 跨步零拷贝消除 60 次拷贝；`is_padding` 感知确定性 MoE `topk+align`；2 核贪心拒绝采样快路径；合入 PR #292 WMMA QSA 解码核进 CUDA Graph。

## 4. 试过但退化/回退/默认关闭的项

- **Track 3 `sm75_nvfp4_moe` 激进双缓冲/高寄存器变体**：实测在 Turing 寄存器预算下反而降速，已完整回滚。
- **`nf12_hc_up_gate_mix_mma_k256_fast`**：实测慢于原有 4-warp HC MMA 版本，已回滚。
- **Prefill `N/2` 双流重叠解码（`nf12_linear.py`）**：引入 160 次事件同步与 80 次小矩阵拆分，使 `dflash2` Prefill 慢 `50–200 tok/s`，已回滚，仅保留单次 128B `uint4` 合并解码核。
- **GPU Suffix 跳过草稿前向（`skip` 模式）**：触发 `.item()` 同步并脱离 CUDA Graph，单步退化 `+1.30 ms`，已回滚；零同步混合模式保留为可选环境变量 `VLLM_SM75_HYBRID_SUFFIX_MODE=blend`（默认 `off`）。
- **`SPEC_TOKENS=5 / 9 / 11`**：`K=5` 单并发落后于 `K=7`；`K=9 / 11` 受限于 `DFlash2 block_size=8` 不可用，保持默认 `K=7`。
- **`ZipServ` 变长位流对比**：相比 `NF12` 理论仅省约 `0.75 bit/权重`，但共享内存前缀和与分支开销不适合 SM75 寄存器直连 MMA。
- **早期回退项**：`engram cpu_offload=true`（31 GiB 内存卡死）、`VLLM_QWEN4_SM75_GDN_WARPS=4/2`、`VLLM_MARLIN_USE_ATOMIC_ADD=1`、`VLLM_KV_CACHE_LAYOUT=BLNHC`、`DRAFT_ATTN_BACKEND=FLASHINFER`、`MAX_BATCHED_TOKENS=16384`。
