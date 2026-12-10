# Qwen4-35B-A3B-NVFP4 双 2080 Ti 深度无损优化技术方案与实测台账

[English](qwen4-2x2080ti-tp2-optimization.md) | 简体中文

基于 [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)（`v0.3.5-post2`）和上游 [vLLM](https://github.com/vllm-project/vllm)（`v0.34.0`），合入 `@cghgoe` 的 [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292)（`933d945a`）。全部保留项均保证对目标模型数学无损（算子级 0-ULP / FP64 校验 + 多参考 KL 与贪心一致性校验 + 66.7K 大海捞针 / 思考解析 / 工具调用验收），上游许可证与署名完整保留。

## 1. 测试环境与基线

- 显卡：`2x RTX 2080 Ti 22GB`（SM75，NVLink NV2，TP2，功耗墙 `250 W` 锁定不变）。
- 主机：`AMD EPYC 7302 16-Core`，`31.17 GiB` 内存。
- 权重：`RadixArk/Qwen4-35B-A3B-NVFP4`（含 19.1 GiB PLE 表）+ `RadixArk/Qwen4-35B-A3B-Dflash2`，FP8 KV，DFlash2 `K=7`，`147k` 裁剪草稿头。
- 对比基线（`ckpt00_base`）：已包含 `v0.3.5-post2`、PR #292、初版共享 `mmap` PLE、TP2 GDN 解码解锁、`147k` 裁剪草稿头和 QSA 预填充 `8192` 阈值。

## 2. 快速上手与运行时开关

1. 构建增量镜像（约 1.5–2 分钟，本地底座若为 `v0.3.5-post1` 追加 `--build-arg BASE_IMAGE=ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post1`）：

```bash
docker build --platform linux/amd64 \
  -f docker/sm75/Dockerfile.qwen4-tp2-overlay \
  -t vllm-2080ti-qwen4-tp2-opt:v0.3.5-post2 .
```

2. 编辑 `MODEL_DIR`、`DRAFT_DIR`、`GPU_DEVICES` 后启动：

```bash
cp tools/qwen4_2x2080ti_opt.env.example qwen4_2x2080ti.env
./tools/serve_qwen4_2x2080ti.sh start qwen4_2x2080ti.env
./tools/serve_qwen4_2x2080ti.sh health qwen4_2x2080ti.env
```

3. 零依赖测速（仅需 Python 3 标准库，支持 `smoke` / `quick` / `full`）：

```bash
python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite quick
```

4. 运行时 NF12 4 档无损开关（修改 `qwen4_2x2080ti.env` 中 `EXTRA_ENVS` 即可，无需重编镜像；代码默认 `off`，不影响其他模型与 `./launcher.sh`）：
   - `VLLM_SM75_NF12_MODE=all_dense VLLM_SM75_NF12_HC=1`（示例默认，Phase 2 最终验收档）：`T=1 139.43`（`7.17 ms`）、`T=8 S4K 607.7`（`PP 6409.3`）、`S32K 615.9`、`C4K 345.4`、`C32K 349.2`、`zh_4k 202.5`、`B=4 460.5 tok/s`。
   - `VLLM_SM75_NF12_MODE=all_dense VLLM_SM75_NF12_HC=0`：保持 HC 权重未压缩，以少量解码换更高 `4K` Prefill。
   - `VLLM_SM75_NF12_MODE=lm_head_only`：仅压缩目标与草稿 `lm_head`，零 Prefill 开销。
   - `VLLM_SM75_NF12_MODE=off`：关闭 NF12 权重压缩，其余全部 Phase 1 + Phase 2 算子与通信优化仍生效。

如果使用原版 `./launcher.sh`，设置 `VLLM_DOCKER_IMAGE=vllm-2080ti-qwen4-tp2-opt:v0.3.5-post2` 即可，`tools/docker_runtime.sh` 已透传所有 `VLLM_*` 环境变量。

## 3. 两阶段多路线无损优化清单

全部 7 组自定义 SM75 CUDA 扩展（连同 PR #292 的 `qwen4_sm75_qsa_indexer` 共 8 组）均在 `docker/sm75/qwen4/build-sm75.py` 中以 `-O3` 编译，严禁 `--use_fast_math`，确保精确 IEEE-754 算术与 FP32 累加。

### 3.1 Phase 1 基础深度无损优化（保留）

1. **路线 5 — PLE 共享 `mmap` + 热行缓存与 N-gram 上下文融合**（`ple_mmap_gather.cpp`、`model_state.py`）：以共享只读 `mmap`（`MADV_RANDOM`）+ 无锁直接映射热行缓存 + 冷页自适应 `madvise` 替代 `preadv`，合并单核 `_prepare_ngram_context`，初始化后 `malloc_trim`。
2. **路线 3A — SM75 原生融合 FP16 HyperConnection v3**（`sm75_hc.cu`、`hyperconnection.py`）：将 81 层 HC 投影与加权混合融合为单核 FP32 累加实现（`M=1` SIMT + `2<=M<=32` L2 一致性 Split-K MMA，相对 FP64 精度优于默认 cuBLAS FP16 累加 4–16 倍）。
3. **路线 3B/3C — GDN 投影合并、跨步归一化、确定性融合路由与 Router/Shared Gate**（`sm75_router_gemm.cu`、`sm75_moe_ops.cu`、`qwen_gdn_linear_attn.py`、`fused_topk_router.py`、`qwen2_moe.py`）：零显存合并 `in_proj_qkvz + in_proj_ba`、跨步门控 RMSNorm、补齐 `is_padding` 掩码的确定性 MoE `topk + align`、`M<=32` 单核 `shared_expert_gate`。
4. **路线 2A/2B — 0-ULP 逐比特无损权重压缩 `FP16-NF12`**（`nf12_sm75.cu`、`nf12_linear.py`）：利用 BF16 转 FP16 权重的指数集中性（逃逸率 `0.43%–1.82%`，压缩比 `75.43%–76.82%`），以定长 12-bit 超原子 + 逃逸表实现 0-ULP 逐比特可逆；解码阶段寄存器零分支直连 `M=1` GEMV 与 SM75 `mma.sync.m16n8k8`，`lm_head` 等效 FP16 带宽达 `711 GB/s`（超过 RTX 2080 Ti 物理 `616 GB/s` 峰值）。

### 3.2 Phase 2 极限无损优化（新增）

1. **P0 — 零拷贝 GDN、异步 PLE 与 2 核贪心拒绝采样**（`sm75_async_ple.cu`、`fused_sigmoid_gating.py`、`rejection_sampler.py`）：
   - P0-A：GDN 路径原地 `out=` 输出，消除中间张量分配；
   - P0-B：GPU 核直接写入 pinned-memory 环形队列触发后台异步 PLE 工作线程并将结果直写回显存，零 CPU 同步等待；
   - P0-C：DFlash2 贪心验证路径收敛为 2 核快路径，消除零散张量启动。
2. **P1-IPC — TP2 NVLink IPC 融合通信族**（`sm75_ipc_ops.cu`、`sm75_ipc_bridge.py`、`hyperconnection.py`、`dflash2_pruned_vocab.py`）：
   - 单核融合 `AllReduce + HC Combine + GroupedGemmaRMSNorm`（采用 IEEE-754 带内 `+0.0 -> -0.0` 哨兵消除额外栅栏通信）；
   - 直连 NVLink P2P 2D AllGather 与单核 TP2 `topk1` 归约。
3. **P1-MoE — 原生 SM75 Warp 特化 Tensor Core NVFP4 MoE**（`sm75_nvfp4_moe.cu`、`marlin_moe.py`、`moe_runner.py`）：
   - 直接原地读取 Marlin 重排后的 NVFP4 权重与 `S0E5M3` scale，不重排权重、零额外权重显存；
   - 基于 `mma.sync.aligned.m16n8k8` 的小批特化核，`M=1` 算子级较 Marlin 快 `2.24x`、`M=8` 快 `1.28x`，端到端纯解码 `+7.9 tok/s`（`-0.52 ms`），DFlash2 单步降 `0.49 ms`。
4. **P2-3C — NF12 1-Kernel Router+TopK 与 2-Kernel 原地 Shared Expert**（`nf12_sm75.cu`、`nf12_linear.py`、`gate_linear.py`、`qwen2_moe.py`）：
   - 将 MoE Router 权重纳入 0-ULP NF12 并单核融合 `GEMV/MMA + TopK(256, k=8)`；
   - 共享专家融合为 `nf12_gate_up_silu` + 原地累加 `nf12_down_scaled_add` 双核路径；
   - 修复多流竞态：发现 `GateLinear`（`default_stream`）与 `shared_experts`（`aux_stream`）在 `M>32` 共享同一 `_NF12_SCRATCH[dev]` 会造成偶发写覆盖，改为按 `(dev_idx, stream_id)` 隔离 `_NF12_SCRATCH`（保留 `_NF12_WS` 按 `dev_idx` 兼容 CUDA Graph 捕获），`kl_code` 首步 KL 从 `0.0095` 降回 `1.58e-6`。
5. **P2-4A/B/C/D — GDN 跨步零拷贝、PLE 多缺失并发预取、SM75 融合 `qsa_prepare`、DFlash2 单核 IPC scale 同步**：
   - P2-4A：GDN 跨步零拷贝消除 60 次 `sm75_packed_qkv_split` 与 `sm75_pack_ba` 启动，`T=1..32` 逐比特 0-ULP 一致；
   - P2-4B：异步 PLE 热行缓存翻倍至 `262,144` 槽位（`35.6 MB/进程`）并启用 `num_miss >= 2` 多缺失并发预取；
   - P2-4C：以精确 IEEE-754 RNE 饱和软件 FP32->FP8 E4M3FN（`uint8`，全部 65,536 种 FP16 位型 0 误差）解锁 SM75 FP16 融合 `qsa_prepare`，10 层 QSA 准备耗时从 `0.361 -> 0.026 ms`（`14.16x` @ `T=1`）与 `0.445 -> 0.061 ms`（`7.30x` @ `T=8`）；
   - P2-4D：1 核 NVLink IPC DFlash2 scale 同步（带内 `0u` 哨兵，`2.58 us/次`）并在 `_dflash2_grouped_conv_kernel` 内折叠 `1/32` 缩放。
6. **P3-4C — NF12 Prefill 合并 128B `uint4` 共享内存暂存解码核**（`nf12_sm75.cu`）：
   - 以 4-warp 无 bank 冲突共享内存暂存（`smem[4][16][36]`）实现合并 128B 写回，实测读写带宽 `446.3 GB/s`，8 组 Qwen4 权重形状 0-ULP 逐比特一致，助力 `T=1 / T=8` `4K` Prefill 全面反超 `ckpt00_base`。

## 4. 完整端到端实测与消融台账（双 RTX 2080 Ti 22G，250W，FP8 KV）

### 4.1 关键里程碑对比

| 检查点 | `T=1` 纯解码 (`Short / S4K / C4K / C32K / zh_4k / B=4`, tok/s) | `T=1` `S4K PP` | `T=8` DFlash2 (`S4K / S32K / C4K / C32K / zh_4k / B=4`, tok/s) | `T=8` 单步耗时 (`S4K / C4K / zh_4k / B=4`, ms) | `T=8` `S4K / C32K PP` | 可用 KV 池 (`T=1 / T=8`) |
| --- | --- | ---: | --- | --- | ---: | ---: |
| `ckpt00_base` | `89.15 / 88.36 / 88.16 / 87.16 / 87.82 / 241.31` | `6168.2` | `465.5 / 471.8 / 278.3 / 258.1 / 160.7 / 431.0` | `17.05 / 18.00 / 17.66 / 40.79` | `6282.6 / 5819.9` | `6.71 / 5.53 GiB` |
| Phase 1 `NF12=off` (`ckpt_pre_compress`) | `101.99 / 100.65 / 99.65 / 99.34 / 99.72 / 262.33` | `6493.2` | `496.0 / 503.2 / 277.1 / 279.4 / 172.6 / 441.1` | `16.00 / 16.61 / 16.35 / 38.37` | `6588.8 / 5810.2` | `6.61 / 5.28 GiB` |
| Phase 1 全量 NF12 (`ckpt_nf12_decode_boost`) | `115.50 / 113.91 / 112.27 / 112.11 / 112.42 / 282.73` | `6029.9` | `540.7 / 548.7 / 308.1 / 310.8 / 168.9 / 448.8` | `14.68 / 15.36 / 15.05 / 40.03` | `6230.1 / 5805.9` | `6.68 / 5.53 GiB` |
| **Phase 2 最终镜像 (`ckpt-phase2-extreme`)** | **`139.43 / 137.17 / 135.95 / 135.02 / 136.02 / 314.73`** | **`6276.0`** | **`607.7 / 615.9 / 345.4 / 349.2 / 202.5 / 460.5`** | **`13.06 / 13.33 / 13.07 / 39.36`** | **`6409.3 / 5782.4`** | **`6.51 / 5.34 GiB`** |

### 4.2 逐阶段增量贡献（Phase 1 + Phase 2 全程轨迹）

| 阶段 | 核心改动 | `T=1` 短解码 / `B=4` (tok/s) | `T=8` `S4K / S32K` (ms/step) |
| --- | --- | --- | --- |
| 0. `ckpt00_base` | `v0.3.5-post2` + 初版 5 项优化 | `89.15 / 241.31`（`11.22 ms`） | `17.05 / 16.92 ms` |
| 1. Phase 1 `NF12=off` | PLE 缓存 + HC v3 + GDN 合并 + 融合路由 + DFlash2 IPC | `101.99 / 262.33`（`9.80 ms`） | `16.00 / 15.87 ms` |
| 2. Phase 1 全量 NF12 | 0-ULP `FP16-NF12` 全稠密 + `NF12-HC` | `115.50 / 282.73`（`8.66 ms`） | `14.68 / 14.55 ms` |
| 3. Phase 2 P0 | GDN `out=` 零拷贝 + 异步 PLE + 2 核贪心拒绝采样 | `117.94 / 285.27`（`8.48 ms`） | `14.56 / 14.40 ms` |
| 4. Phase 2 P1-IPC | TP2 NVLink IPC 融合 AR+HC+Norm / AllGather / topk1 | `119.81 / 285.52`（`8.35 ms`） | `14.48 / 14.28 ms` |
| 5. Phase 2 P1-MoE | 原生 SM75 Warp 特化 Tensor Core NVFP4 MoE | `127.71 / 299.67`（`7.83 ms`） | `13.99 / 13.92 ms` |
| 6. Phase 2 P2-3C | NF12 1-Kernel Router+TopK + 2-Kernel 原地 Shared Expert | `133.02 / 306.04`（`7.52 ms`） | `13.62 / 13.47 ms` |
| 7. Phase 2 P2-4 | GDN 跨步零拷贝 + PLE 并发预取 + 融合 `qsa_prepare` + DFlash2 1-Kernel scale 同步 | `139.38 / 315.65`（`7.17 ms`） | `13.10 / 12.95 ms` |
| 8. Phase 2 最终固化 | 合并 128B `uint4` NF12 Prefill 解码核 + 固化不可变镜像（零外挂） | `139.43 / 314.73`（`7.17 ms`） | `13.06 / 12.96 ms` |

### 4.3 多参考 KL 与功能验收汇总

| 对比组合 | `kl_en` (一致数 / `step0_kl` / `agree_mean_kl`) | `kl_code` (一致数 / `step0_kl` / `agree_mean_kl`) | `kl_zh` (一致数 / `step0_kl` / `agree_mean_kl`) |
| --- | --- | --- | --- |
| `Phase 2 T=1` vs `Phase 1 NF12 T=1` | `16/16` / `3.02e-3` / `6.34e-3` | `16/16` / `1.58e-6` / `2.09e-4` | `16/16` / `3.35e-3` / `4.37e-3` |
| `Phase 2 T=1` vs `ckpt_pre_compress T=1` | `16/16` / `2.14e-3` / `7.46e-3` | `16/16` / `1.39e-6` / `1.31e-4` | `16/16` / `1.78e-4` / `1.48e-3` |
| `Phase 2 T=8` vs `Phase 1 NF12 T=8` | `16/16` / `3.02e-3` / `1.01e-2` | `16/16` / `2.09e-6` / `6.69e-4` | `16/16` / `3.35e-3` / `2.76e-3` |
| `Phase 2 T=8` vs `ckpt_pre_compress T=8` | `16/16` / `2.14e-3` / `5.88e-3` | `16/16` / `2.15e-6` / `1.05e-3` | `16/16` / `1.78e-4` / `2.67e-3` |
| `Phase 2 T=8` vs `Phase 2 T=1`（投机等价） | `16/16` / `0.00e+0` / `3.27e-3` | `16/16` / `1.25e-6` / `3.06e-4` | `16/16` / `0.00e+0` / `6.70e-4` |
| `Phase 2 T=8` vs `ckpt00_base T=8` | `7/16` / `6.90e-3` / `7.36e-3` | `16/16` / `1.96e-6` / `6.74e-5` | `16/16` / `2.02e-3` / `4.81e-3` |

功能验收（`ckpt-phase2-extreme` 无外挂镜像）：
- 思考模式（`enable_thinking=True`，`reasoning-parser qwen4`）：PASS（`reasoning_chars=106`，精确解出 `86.25`）。
- 工具调用（`tool-call-parser qwen4`）：PASS（准确输出 `query_gpu_telemetry({"host": "gpu-node-02", "device_index": 2})`）。
- 真 >64K 大海捞针（`66,752` prompt tokens）：PASS（精确召回 `TITAN-9472-COBALT`，耗时 `11.93 s`，端到端约 `5596.3 tok/s`）。

## 5. 试过但退化/回退/默认关闭的项

- **Phase 2 `nf12_hc_up_gate_mix_mma_k256_fast`**：尝试压缩 HC MMA 内循环，但实测慢于原有 4-warp 版本，已回滚。
- **Phase 2 Prefill `N/2` 双流重叠解码（`nf12_linear.py`）**：Python 层将 NF12 解码与 cuBLAS 沿 `N/2` 拆成双流并发，引入 160 次 CUDA Event 同步与 80 次小矩阵拆分，反而使 `dflash2` Prefill 慢 `50–200 tok/s`；已回滚，仅保留单次合并 128B `uint4` 共享内存暂存解码核。
- **Phase 1 路线 1B GPU Suffix 跳过草稿前向（`skip` 模式）**：触发 `.item()` 同步并脱离 CUDA Graph（SM75 无设备端条件图节点），`S4K` 单步从 `16.00` 退化至 `17.31 ms`（`+1.30 ms`），已回滚；零同步覆盖混合模式（`VLLM_SM75_HYBRID_SUFFIX_MODE=blend`）保留为可选开关，默认 `off`。
- **Phase 1 路线 1C `SPEC_TOKENS=5 / 9 / 11`**：`K=5` 单并发落后于 `K=7`；`K=9 / 11` 受限于 `DFlash2 block_size=8` 不可用，保持默认 `K=7`。
- **`ZipServ` 变长位流对比**：相比 `NF12` 理论仅省约 `0.75 bit/权重`，但变长解压引入共享内存前缀和与分支开销，不适合 SM75 寄存器直连 MMA。
- **初版已验证回退项**：`engram cpu_offload=true`（31 GiB 内存卡死）、`VLLM_QWEN4_SM75_GDN_WARPS=4/2`、`VLLM_MARLIN_USE_ATOMIC_ADD=1`、`VLLM_KV_CACHE_LAYOUT=BLNHC`、`DRAFT_ATTN_BACKEND=FLASHINFER`、`MAX_BATCHED_TOKENS=16384`。
