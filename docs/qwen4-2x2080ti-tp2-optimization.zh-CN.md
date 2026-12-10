# Qwen4-35B-A3B-NVFP4 双 2080 Ti 深度无损优化技术方案与实测台账

[English](qwen4-2x2080ti-tp2-optimization.md) | 简体中文

基于 [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)（`v0.3.5-post2`）和上游 [vLLM](https://github.com/vllm-project/vllm)（`v0.34.0`），合入 `@cghgoe` 的 [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292)（`933d945a`）。全部保留项均保证对目标模型数学无损（算子级 0-ULP / FP64 精度校对 + 双模式 16 组贪心一致性校验 + 64K 大海捞针 / 思考解析 / 工具调用验收），上游许可证与署名完整保留。

## 1. 测试环境与基线

- 显卡：`2x RTX 2080 Ti 22GB`（SM75，NVLink NV2，TP2，功耗墙 `250 W`）。
- 主机：`AMD EPYC 7302 16-Core`，`31.17 GiB` 内存。
- 权重：`RadixArk/Qwen4-35B-A3B-NVFP4`（含 19.1 GiB PLE 表）+ `RadixArk/Qwen4-35B-A3B-Dflash2`，FP8 KV，DFlash2 `K=7`，`147k` 裁剪草稿头。
- 对比基线（`ckpt00_base`）：已包含 `v0.3.5-post2`、PR #292、初版共享 `mmap` PLE、TP2 GDN 解码解锁、`147k` 裁剪草稿头和 QSA 预填充 `8192` 阈值。

## 2. 快速上手与 4 档切换

1. 构建增量镜像（约 2 分钟，本地底座若为 `v0.3.5-post1` 追加 `--build-arg BASE_IMAGE=ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post1`）：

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

4. 运行时 4 档 NF12 无损开关（修改 `qwen4_2x2080ti.env` 中 `EXTRA_ENVS` 即可，无需重编镜像；代码默认 `off`，不影响其他模型与 `./launcher.sh`）：
   - `VLLM_SM75_NF12_MODE=all_dense VLLM_SM75_NF12_HC=1`（示例默认）：极致解码速度（`T=1 115.5`，`T=8 S32K 548.7`，`C32K 310.8`），`32K PP` 无损（`-0.1%`），`4K PP` 相对 `off` 低 `5.4%–7.1%`。
   - `VLLM_SM75_NF12_MODE=all_dense VLLM_SM75_NF12_HC=0`（平衡档）：`T=1 112.2`，`T=8 S32K 537.4`，`T=8 4K PP 6556.6`（仅 `-0.5%`）。
   - `VLLM_SM75_NF12_MODE=lm_head_only`（零 PP 影响档）：仅压缩目标与草稿 `lm_head`，`0.00%` Prefill 损失（`S4K PP 6533 / 6568`），`KL` 低至 `10^-16`，`T=1 104.6`，`T=8 S32K 515.7`。
   - `VLLM_SM75_NF12_MODE=off`（关闭权重压缩）：仅保留全部纯算子、PLE 与通信优化（`T=1 102.0`，`T=8 S32K 503.2`，`4K PP 6588.8`）。

如果使用原版 `./launcher.sh`，设置 `VLLM_DOCKER_IMAGE=vllm-2080ti-qwen4-tp2-opt:v0.3.5-post2` 即可，`tools/docker_runtime.sh` 已透传所有 `VLLM_*` 环境变量。

## 3. 多路线无损优化清单

所有新增 CUDA 扩展均在 `docker/sm75/qwen4/build-sm75.py` 中以 `-O3`（严禁 `--use_fast_math`）针对 `sm_75` 编译，保持精确 IEEE-754 算术与 FP32 累加。

1. **路线 5 — PLE 热行缓存与 N-gram 上下文融合**（`ple_mmap_gather.cpp`、`model_state.py`）：
   - 在共享只读 `mmap`（`MADV_RANDOM`）基础上增加每进程 18MB 无锁直接映射热行缓存（131,072 槽位 x 128 字节）和冷页连续失误自适应并行 `madvise(MADV_WILLNEED)`，并把 `_prepare_ngram_context` 合并为单核操作，同时在 PLE 初始化阶段调用 `malloc_trim` 回收碎片内存。
2. **路线 3A — SM75 原生融合 FP16 HyperConnection v3**（`sm75_hc.cu`、`hyperconnection.py`）：
   - Qwen4-35B-A3B 包含 81 层 HyperConnection，原生实现每层多次启动小矩阵 GEMM 与逐元素混合核。
   - 重写为原生 SM75 单核融合：`M=1` 走 SIMT 向量化，`2<=M<=32` 走 L2 一致性 Split-K Tensor Core MMA，全 FP32 累加（相对 FP64 精度优于默认 cuBLAS FP16 累加 4–16 倍）。单此项使纯解码从 `89.3 -> 98.4 tok/s`（`+10.2%`）。
3. **路线 3B — GDN 投影合并、跨步归一化与 MoE Router / Shared Gate 融合**（`sm75_router_gemm.cu`、`qwen_gdn_linear_attn.py`、`gate_linear.py`、`qwen2_moe.py`）：
   - 零额外显存合并 GDN `in_proj_qkvz` 与 `in_proj_ba`（覆盖 Decode 与 Prefill `fused_all_gather_matmul`）；
   - 新增单核跨步门控 RMSNorm，消除 `z/v` 连续拷贝（误差不超过 `1 FP16 ULP`）；
   - 新增 `M<=16` 单核 SM75 Router GEMM（严格 L2-cold 裁剪）；
   - 接线启用 `M<=32` 单核融合 `shared_expert_gate`（算子与原生逐比特 `0.00000` 一致，端到端 `KL=0.0`）。
4. **路线 3C — `is_padding` 感知的确定性融合 MoE TopK + Align**（`sm75_moe_ops.cu`、`fused_topk_router.py`、`moe_align_block_size.py`）：
   - 通过稳态 Profiler 发现 CUDA Graph 期间 `get_moe_padding_mask(M)` 非空导致路由全部回退原生 `topkGating`。
   - 补齐原生 `is_padding` 掩码支持，并按实测划分 `M<=8` 走单核融合、`9<=M<=32` 走双核确定性路径，修正原生大 `M` 非确定性与 `-1` 越界问题。
5. **路线 4A — DFlash2 精确整数指数 IPC 同步**（`dflash2_sm75.py`）：
   - 消除每步 DFlash2 内部 8 次 `ncclDevKernel_AllGather_RING`：通过将最大指数打包为精确整数经由 FlashInfer PCIe IPC 完成跨卡同步，端到端逐比特 `KL=0.0`，单步再降 `0.13 ms`。
6. **路线 2A/2B — 0-ULP 逐比特无损权重压缩 `FP16-NF12`**（`nf12_sm75.cu`、`nf12_linear.py`、`linear.py`、`vocab_parallel_embedding.py`、`dflash2_pruned_vocab.py`、`hyperconnection.py`）：
   - 实测 Qwen4 真实 BF16 转 FP16 权重在 12-bit 指数窗口下的逃逸率仅 `0.43%–1.82%`，压缩后体积为原始 FP16 的 `75.43%–76.82%`（`12.07–12.29 bit/权重`），通过逃逸表实现 100% 0-ULP 逐比特可逆。
   - 与 `ZipServ`（TripleBitmap 变长位流 `11.34–11.50 bit/权重`）对比实测：`NF12` 定长 12-bit 超原子无需共享内存前缀和与分支解压，可在寄存器内零分支直连 `M=1` GEMV 与 SM75 `mma.sync.m16n8k8`（`2<=M<=32`），零显存写回；RTX 2080 Ti（物理峰值 `616 GB/s`）上 `lm_head` 实测等效 FP16 带宽达 `711.0 GB/s`（`M=1`）与 `674.9 GB/s`（`M=8`），`gdn.qkvz_ba` 达 `669.1 GB/s`。
   - 进一步将 81 层 HC 权重（680 MB）直融 `NF12-HC`（含 `M<=32` MMA 路径，避免 `B=4 T=8` 寄存器溢出）。
7. **初版 5 项基础优化（保留）**：PR #292 WMMA QSA 解码核进 CUDA Graph、TP2 GDN 解码解锁（`BV=8, WARPS=2, STAGES=1`）、`147k` 裁剪草稿投影头、QSA 预填充索引阈值 `8192`、FlashInfer PCIe IPC AllReduce。

## 4. 完整端到端实测对比（双 RTX 2080 Ti 22G，250W，FP8 KV）

### 4.1 主检查点与 4 档 NF12 汇总

| 配置 / 档位 | `T=1` 纯解码 (`Short / S4K / C4K / C32K / zh_4k / B=4`, tok/s) | `T=1` `S4K PP` | `T=8` DFlash2 (`S4K / S32K / C4K / C32K / zh_4k / B=4`, tok/s) | `T=8` 单步耗时 (`S4K / C4K / zh_4k / B=4`, ms) | `T=8` `S4K / C32K PP` | 可用 KV 池 (`T=1 / T=8`) |
| --- | --- | ---: | --- | --- | ---: | ---: |
| 前版基线 (`ckpt00_base`) | `89.15 / 88.36 / 88.16 / 87.16 / 87.82 / 241.31` | `6168.2` | `465.5 / 471.8 / 278.3 / 258.1 / 160.7 / 431.0` | `17.05 / 18.00 / 17.66 / 40.79` | `6282.6 / 5819.9` | `6.71 / 5.53 GiB` |
| 零 PP 损失档 (`NF12=off`) | `101.99 / 100.65 / 99.65 / 99.34 / 99.72 / 262.33` | `6493.2` | `496.0 / 503.2 / 277.1 / 279.4 / 172.6 / 441.1` | `16.00 / 16.61 / 16.35 / 38.37` | `6588.8 / 5810.2` | `6.61 / 5.28 GiB` |
| `NF12=lm_head_only` | `104.63 / 103.39 / - / - / - / 261.82` | `6532.6` | `505.2 / 515.7 / 295.8 / 258.9 / 178.0 / 448.2` | `15.71 / 16.30 / 16.03 / 38.89` | `6568.0 / 5810+` | 省 `182 MiB/卡` |
| `NF12=all_dense, HC=0` | `112.20 / 110.74 / 109.55 / 108.98 / 109.32 / 277.50` | `6311.4` | `526.9 / 537.4 / 274.5 / 276.7 / 176.5 / 444.8` | `15.06 / 15.65 / 15.32 / 40.39` | `6556.6 / 5813.7` | 省 `379 MiB/卡` |
| `NF12=all_dense, HC=1`（全量） | `115.50 / 113.91 / 112.27 / 112.11 / 112.42 / 282.73` | `6029.9` | `540.7 / 548.7 / 308.1 / 310.8 / 168.9 / 448.8` | `14.68 / 15.36 / 15.05 / 40.03` | `6230.1 / 5805.9` | `6.68 / 5.53 GiB` |

### 4.2 逐阶段增量贡献（消融轨迹）

| 阶段 | 核心改动 | `T=1` 短解码 / `B=4` (tok/s) | `T=8` `S4K / S32K` (ms/step) |
| --- | --- | --- | --- |
| 0. `ckpt00_base` | `v0.3.5-post2` + 初版 5 项优化 | `89.15 / 241.31`（`11.22 ms`） | `17.05 / 16.92 ms` |
| 1. 路线 5 | PLE 18MB 热行缓存 + 单核 ngram 上下文 | `89.34 / 244.47`（`11.19 ms`） | `17.02 / - ms`（`B=4 -1.12 ms`） |
| 2. 路线 3A/3C | SM75 融合 FP16 HC v3 + 确定性 `moe_align` | `98.44 / 254.88`（`10.16 ms`） | `16.51 / 16.42 ms` |
| 3. 路线 3B | GDN `qkvz+ba` 合并 + 跨步 Norm + Router GEMM + `shared_gate` | `100.69 / 258.69`（`9.93 ms`） | `16.28 / 16.10 ms` |
| 4. 路线 4A + 3C 补完 | DFlash2 IPC 指数同步 + `is_padding` 感知融合路由 | `101.99 / 262.33`（`9.80 ms`） | `16.00 / 15.87 ms` |
| 5. 路线 2A/2B | 0-ULP `FP16-NF12` 全稠密 + `NF12-HC` | `115.50 / 282.73`（`8.66 ms`） | `14.68 / 14.55 ms` |

无损与功能验收：全量 `NF12` 在 `T=1` 与 `T=8` 下 `kl_en`、`kl_code`、`kl_zh` 全部 `16/16` 文本完全一致，64K 大海捞针（`64081 tok`）、思考模式与工具调用全部 PASS。

## 5. 试过但退化/回退/默认关闭的项

- **路线 1B GPU Suffix 跳过草稿前向（`skip` 模式）**：触发 `.item()` 同步并脱离 CUDA Graph（SM75 无设备端条件图节点），`S4K` 单步从 `16.00` 退化至 `17.31 ms`（`+1.30 ms`），已回滚不启用；零同步覆盖混合模式（`VLLM_SM75_HYBRID_SUFFIX_MODE=blend`）保留为可选环境变量，默认 `off`。
- **路线 1C `SPEC_TOKENS=5 / 9 / 11`**：`K=5` 虽将 `B=4` 提至 `451.4 tok/s`，但单并发全面落后于 `K=7`；`K=9 / 11` 受限于 `DFlash2 block_size=8` 不可用，保持默认 `K=7`。
- **`ZipServ` 变长位流对比**：相比 `NF12` 理论仅省约 `0.75 bit/权重`，但变长解压引入共享内存前缀和与分支开销，不适合 SM75 寄存器直连 MMA。
- **初版已验证回退项**：`engram cpu_offload=true`（31 GiB 内存卡死）、`VLLM_QWEN4_SM75_GDN_WARPS=4/2`（慢于默认 `8`）、`VLLM_MARLIN_USE_ATOMIC_ADD=1`（绕过 PR #286 溢出保护且 4K PP 变慢）、`VLLM_KV_CACHE_LAYOUT=BLNHC`（4K PP 慢 `301 tok/s`）、`DRAFT_ATTN_BACKEND=FLASHINFER`（4K 崩溃且 KV 池缩水）、`MAX_BATCHED_TOKENS=16384`（KV 池缩水且 PLE 命中率下降）。
