# Qwen4-35B-A3B-NVFP4 双 2080 Ti 22G 深度无损优化技术方案与实测台账

[English](qwen4-2x2080ti-tp2-optimization.md) | 简体中文

基于上游 [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)（已同步至 `v0.3.5-post4`）和官方 [vLLM](https://github.com/vllm-project/vllm)（`v0.34.0`），合入 `@cghgoe` 的 [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292)（`933d945a`）。全部 7 组新增 SM75 CUDA 扩展在 `docker/sm75/qwen4/build-sm75.py` 中以 `-O3` 编译且严禁 `--use_fast_math`，保证精确 IEEE-754 算术与 FP32 累加，上游许可证与署名完整保留。

## 1. 测试环境与对照基线

- 硬件：`2x RTX 2080 Ti 22GB`（SM75，NVLink NV2，TP2，功耗墙锁定 `250 W`），`AMD EPYC 7302 16-Core`，`31.17 GiB` 内存。
- 权重：`RadixArk/Qwen4-35B-A3B-NVFP4`（含 19.1 GiB PLE 表）+ `RadixArk/Qwen4-35B-A3B-Dflash2`，FP8 KV，DFlash2 `K=7`。
- 上游基线：未改动的 `weicj/vLLM-2080Ti-Definitive v0.3.5-post4`（按上游 `2x2080Ti 4x262K` 配置默认开启 `VLLM_SM75_PREFER_HUMMING=1`、`KV_CACHE_LAYOUT=BLNHC`、`MAX_BATCHED_TOKENS=4096`、`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32`，同样预热 PLE 页缓存）。
- 当前优化版：基于 `v0.3.5-post4` 通过 `docker/sm75/Dockerfile.qwen4-tp2-overlay` 构建的不可变镜像，使用 `MOE_BACKEND=marlin`（激活原生 `sm75_nvfp4_moe_ext`）、`NF12 all_dense + HC=1`、`147k` 裁剪草稿头与全套 Phase 1/2 无损内核。

## 2. 上游 `v0.3.5-post4` vs 当前优化版同机实测

### 2.1 开启 DFlash2 投机解码（`T=8`，`K=7`）

| 场景 | 上游原版 `v0.3.5-post4` (PP / TG / 单步 / AL) | 当前优化版 (PP / TG / 单步 / AL) | Decode 增益 |
| --- | ---: | ---: | ---: |
| 合成 4K / 128 | `6247.3` / `414.19` / `19.16 ms` / `8.00` | `6409.6` / `607.89` / `13.06 ms` / `8.00` | `+46.8%` |
| 合成 32K / 512 | `5450.5` / `414.08` / `19.28 ms` / `8.00` | `5893.2` / `617.07` / `12.94 ms` / `8.00` | `+49.0%` |
| 真实代码 4K / 512 | `5550.0` / `226.93` / `19.41 ms` / `4.47` | `5420.8` / `346.38` / `13.41 ms` / `4.67` | `+52.6%` |
| 真实代码 32K / 512 | `5326.8` / `228.68` / `19.77 ms` / `4.52` | `5785.3` / `322.36` / `13.32 ms` / `4.32` * | `+41.0%` |
| 中文技术 4K / 512 | `5759.3` / `144.66` / `19.20 ms` / `2.79` | `5579.5` / `212.70` / `13.20 ms` / `2.81` | `+47.0%` |
| 4 并发代码（4K / 256） | `5360.3` / `264.27` / `67.10 ms` / `4.44` | `5800.6` / `462.99` / `39.67 ms` / `4.60` | `+75.2%` |
| 可用 KV 池 | `6.40 GiB / 841,791 tokens`（`3.21x` @ 262K） | `5.34 GiB / 685,730 tokens`（`2.62x` @ 262K） | `-1.06 GiB` |

`*` 本轮测试后台同步下载 42GB 权重占用 SSD/页缓存使 PLE 驻留降至 66.2%；同算子独享内存满预热实测为 `349.23 tok/s`（`13.30 ms/step`）。

### 2.2 关闭草稿，纯主模型解码（`T=1` 无草稿）

| 场景 | 上游原版 `v0.3.5-post4` (PP / TG / 延迟) | 当前优化版 (PP / TG / 延迟) | Decode 增益 |
| --- | ---: | ---: | ---: |
| 短上下文（256 / 512） | `-` / `88.97` / `11.24 ms` | `-` / `139.54` / `7.17 ms` | `+56.8%` |
| 合成 4K / 512 | `6123.6` / `86.59` / `11.55 ms` | `6251.1` / `137.21` / `7.29 ms` | `+58.5%` |
| 真实代码 4K / 512 | `3064.6` ** / `86.09` / `11.62 ms` | `5476.3` / `135.73` / `7.37 ms` | `+57.7%` |
| 真实代码 32K / 512 | `5239.9` / `85.22` / `11.73 ms` | `5668.0` / `135.03` / `7.41 ms` | `+58.4%` |
| 中文技术 4K / 512 | `5744.1` / `86.06` / `11.62 ms` | `5562.5` / `136.01` / `7.35 ms` | `+58.0%` |
| 4 并发无草稿（4K / 256） | `5565.3` / `216.48`（单路 `54.1`） | `5929.0` / `316.30`（单路 `79.1`） | `+46.1%` |
| 可用 KV 池 | `7.48 GiB / 1,251,832 tokens`（`4.78x` @ 262K） | `6.48 GiB / 1,084,668 tokens`（`4.14x` @ 262K） | `-1.00 GiB` |

`**` 上游默认 `MAX_BATCHED_TOKENS=4096`，4K 代码样本 4,119 tokens 触发 2 段分块与首次 JIT。

### 2.3 KL 一致性与功能验收（直接对比上游 `v0.3.5-post4`）

| 对比组合 | `kl_en` (一致 / `step0_kl` / `agree_mean_kl`) | `kl_code` (一致 / `step0_kl` / `agree_mean_kl`) | `kl_zh` (一致 / `step0_kl` / `agree_mean_kl`) |
| --- | --- | --- | --- |
| 当前 `T=8` vs 上游 `v0.3.5-post4 T=8` | `16/16` / `1.38e-2` / `7.90e-3` | `16/16` / `4.90e-6` / `1.90e-4` | `16/16` / `9.55e-4` / `2.92e-3` |
| 当前 `T=1` vs 上游 `v0.3.5-post4 T=1` | `7/16` / `4.58e-3` / `7.98e-3` | `16/16` / `4.05e-7` / `8.80e-5` | `16/16` / `5.67e-3` / `3.07e-3` |
| 当前 `T=8` vs 当前 `T=1`（投机等价） | `16/16` / `0.00e+0` / `3.94e-3` | `16/16` / `2.50e-6` / `2.45e-4` | `16/16` / `0.00e+0` / `1.54e-3` |
| 上游 `T=8` vs 上游 `T=1`（参考） | `7/16` / `2.45e-3` / `4.30e-3` | `16/16` / `3.24e-7` / `2.57e-4` | `16/16` / `5.63e-3` / `1.88e-3` |

功能验收（`v0.3.5-post4-phase2` 无外挂镜像）：
- 思考模式（`enable_thinking=True`，`reasoning-parser qwen4`）：PASS（`reasoning_chars=106`，准确解出 `86.25`）。
- 工具调用（`tool-call-parser qwen4`）：PASS（准确生成 `query_gpu_telemetry({"host": "gpu-node-02", "device_index": 2})`）。
- 真 >64K 大海捞针（`66,752` prompt tokens）：PASS（精确召回 `TITAN-9472-COBALT`，耗时 `11.93 s`，端到端约 `5595.1 tok/s`）。

## 3. 核心无损优化清单

1. **原生 SM75 Warp 特化 Tensor Core NVFP4 MoE**（`sm75_nvfp4_moe.cu`、`marlin_moe.py`、`moe_runner.py`）：直接原地读取 Marlin 重排权重与 `S0E5M3` scale，不增权重显存，基于 `mma.sync.aligned.m16n8k8` 实现小批核（`M=1` 较 Marlin 快 `2.24x`、`M=8` 快 `1.28x`）。
2. **0-ULP 逐比特无损权重压缩 `FP16-NF12` 及融合路由/共享专家/合并解码**（`nf12_sm75.cu`、`nf12_linear.py`、`gate_linear.py`、`qwen2_moe.py`）：
   - 定长 12-bit 超原子加逃逸表（逃逸率 `0.43%–1.82%`，压缩比 `75.4%–76.8%`，100% 逐比特可逆），寄存器内零分支直连 `M=1` GEMV 与 `mma.sync.m16n8k8`（`lm_head` 等效带宽 `711 GB/s`，超过 2080 Ti 物理 `616 GB/s` 峰值）；
   - 融合 NF12 单核 `Router+TopK(256, k=8)` 与双核原地累加 `Shared Expert`（`nf12_gate_up_silu` + `nf12_down_scaled_add`）；
   - 修复多流写覆盖竞态：按 `(dev_idx, stream_id)` 隔离 `_NF12_SCRATCH`（保留 `_NF12_WS` 按 `dev_idx` 兼容 CUDA Graph），消除 `GateLinear`（`default_stream`）与 `shared_experts`（`aux_stream`）在 `M>32` 的并发覆盖；
   - 4-warp 共享内存暂存（`smem[4][16][36]`）合并 128B `uint4` Prefill 解码核（`446.3 GB/s`，0-ULP）。
3. **SM75 FP16 融合 `qsa_prepare` 与精确软件 FP8 E4M3FN 写入**（`qsa_prepare.py`、`qsa.py`、`qsa_indexer.py`）：以 exact IEEE-754 RNE 饱和软件转换（全部 65,536 种 FP16 位型 0 误差）替代不支持 SM75 的硬件 FP8 指令，10 层 QSA 准备从 `0.361 -> 0.026 ms`（`14.16x` @ `T=1`）与 `0.445 -> 0.061 ms`（`7.30x` @ `T=8`）。
4. **TP2 NVLink IPC 融合通信族**（`sm75_ipc_ops.cu`、`sm75_ipc_bridge.py`、`hyperconnection.py`、`dflash2_sm75.py`、`dflash2_pruned_vocab.py`）：单核融合 `AllReduce + HC Combine + GroupedGemmaRMSNorm`（带内 `+0.0 -> -0.0` 哨兵）、直连 P2P 2D AllGather、单核 TP2 `topk1`、单核 DFlash2 scale 同步（`2.58 us/次`）及 `_dflash2_grouped_conv_kernel` 内折叠 `1/32` 缩放。
5. **零同步 GPU 触发异步 PLE 工作线程**（`sm75_async_ple.cu`、`ple_mmap_gather.cpp`、`model_state.py`）：pinned-memory 环形队列由 GPU 核直接触发后台 PLE 查表并写回显存，262,144 槽位（`35.6 MB/进程`）无锁热行缓存 + `num_miss >= 2` 并发预取 + 单核 `_prepare_ngram_context`。
6. **SM75 融合 FP16 HC v3、GDN 跨步零拷贝与 2 核贪心拒绝采样**（`sm75_hc.cu`、`sm75_moe_ops.cu`、`fused_sigmoid_gating.py`、`qwen_gdn_linear_attn.py`、`rejection_sampler.py`）：81 层 HC 全 FP32 累加单核融合（相对 FP64 误差优于 cuBLAS FP16 累加 4–16 倍）；GDN `in_proj_qkvz+ba` 零显存合并 + 跨步门控 RMSNorm + 跨步零拷贝消除 60 次拷贝启动（`T=1..32` 0-ULP）；`is_padding` 感知确定性 MoE `topk+align`；2 核贪心拒绝采样快路径；合入 PR #292 WMMA QSA 解码核进 CUDA Graph。
7. **与上游 `v0.3.5-post4` 同步说明**：同步了 Humming NVFP4 溢出修复与可选 NVFP4 KV QSA 兼容层；因双 2080 Ti 上本仓库的 `MOE_BACKEND=marlin` + `sm75_nvfp4_moe_ext` 解码与预填充均明显快于上游默认 Humming 路径，示例配置默认保持 `MOE_BACKEND=marlin`。

## 4. 试过但退化/回退/默认关闭的项

- **`nf12_hc_up_gate_mix_mma_k256_fast`**：实测慢于原有 4-warp HC MMA 版本，已回滚。
- **Prefill `N/2` 双流重叠解码（`nf12_linear.py`）**：引入 160 次事件同步与 80 次小矩阵拆分，使 `dflash2` Prefill 慢 `50–200 tok/s`，已回滚，仅保留单次 128B `uint4` 合并解码核。
- **GPU Suffix 跳过草稿前向（`skip` 模式）**：触发 `.item()` 同步并脱离 CUDA Graph，单步退化 `+1.30 ms`，已回滚；零同步混合模式保留为可选环境变量 `VLLM_SM75_HYBRID_SUFFIX_MODE=blend`（默认 `off`）。
- **`SPEC_TOKENS=5 / 9 / 11`**：`K=5` 单并发落后于 `K=7`；`K=9 / 11` 受限于 `DFlash2 block_size=8` 不可用，保持默认 `K=7`。
- **`ZipServ` 变长位流对比**：相比 `NF12` 理论仅省约 `0.75 bit/权重`，但共享内存前缀和与分支开销不适合 SM75 寄存器直连 MMA。
- **早期回退项**：`engram cpu_offload=true`（31 GiB 内存卡死）、`VLLM_QWEN4_SM75_GDN_WARPS=4/2`、`VLLM_MARLIN_USE_ATOMIC_ADD=1`、`VLLM_KV_CACHE_LAYOUT=BLNHC`、`DRAFT_ATTN_BACKEND=FLASHINFER`、`MAX_BATCHED_TOKENS=16384`。
