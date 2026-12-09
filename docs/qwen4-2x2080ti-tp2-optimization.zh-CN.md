# Qwen4-35B-A3B-NVFP4 + DFlash2 双 RTX 2080 Ti 22GB (SM75, TP2) 无损优化与实测说明

语言：[English](qwen4-2x2080ti-tp2-optimization.md) | 简体中文

本分支派生自 [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)（`v0.3.5-post2`）与上游 [vLLM](https://github.com/vllm-project/vllm)（`v0.34.0`），并集成了 `@cghgoe` 提交的上游 PR #292（revision `933d945a`，[`weicj/vLLM-2080Ti-Definitive#292`](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292)）。本仓库完整保留全部上游许可证与署名。

## 1. 验证硬件与约束边界

- 显卡：`2x RTX 2080 Ti 22GB`（Turing `SM75`，`NVLink NV2` P2P，`TP=2`，保持默认 `165 W` 功耗墙未修改）。
- 宿主机：`AMD EPYC 7302 16-Core`，`31.17 GiB` 物理内存。
- 权重：`RadixArk/Qwen4-35B-A3B-NVFP4`（`43.64 GiB`，其中 PLE Engram 词表 `19.11 GiB`）+ `RadixArk/Qwen4-35B-A3B-Dflash2`（`754 MiB`），FP8 KV Cache，DFlash2 `K=7`。
- 无损边界：不对目标模型做任何额外量化或近似，保留的所有优化对目标模型验证结果数学无损。

## 2. 快速上手（约 1 分钟增量 Overlay 构建）

如果本地已有上游 `v0.3.5-post2`（或 `v0.3.5-post1`）镜像，可直接基于官方 GHCR 镜像约 1 分钟构建增量优化层，无需重编 25 GiB 基础镜像：

```bash
docker build --platform linux/amd64 \
  -f docker/sm75/Dockerfile.qwen4-tp2-overlay \
  -t vllm-2080ti-qwen4-tp2-opt:v0.3.5-post2 .
```

如需基于 `v0.3.5-post1` 构建，追加 `--build-arg BASE_IMAGE=ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post1` 即可，Overlay 会自动检测并补齐 `v0.3.5-post2` 增量补丁。如需从官方 `vllm/vllm-openai:v0.34.0` 全量构建，直接运行 `./build.sh`。

配置并启动服务：

```bash
cp tools/qwen4_2x2080ti_opt.env.example qwen4_2x2080ti.env
# 按实际路径修改 qwen4_2x2080ti.env 中的 MODEL_DIR、DRAFT_DIR、CACHE_DIR、GPU_DEVICES
./tools/serve_qwen4_2x2080ti.sh start qwen4_2x2080ti.env
./tools/serve_qwen4_2x2080ti.sh health qwen4_2x2080ti.env
```

若宿主机运行其他重度磁盘读写任务后需要在线补热 PLE 内存缓存（无需重启服务）：

```bash
./tools/serve_qwen4_2x2080ti.sh warm-ple qwen4_2x2080ti.env
```

运行零依赖测速与验收脚本（仅使用 Python 3 标准库，无需 `pip install` 任何依赖）：

```bash
# 约 1-2 分钟快速实测：S4K、真实代码 C4K、中文 zh_4k、B=4 并发与视觉/工具/思考检查
python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite quick

# 完整实测：追加 S32K、C32K、64K/128K 捞针、B=2 并发与 6K 前缀缓存
python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite full --output bench_result.json
```

若习惯使用上游交互式 `./launcher.sh`，只需设置 `VLLM_DOCKER_IMAGE=vllm-2080ti-qwen4-tp2-opt:v0.3.5-post2`，并按需透传调优变量（例如 `VLLM_QWEN4_SM75_GDN_WARPS=8 VLLM_QWEN4_SM75_GDN_DECODE_BV=8 VLLM_QWEN4_SM75_GDN_DECODE_WARPS=2 VLLM_DFLASH2_PRUNED_VOCAB_MODE=147k VLLM_SM75_QSA_INDEXER_MIN_SEQ=8192`）。`tools/docker_runtime.sh` 已支持透传全部 `VLLM_*` 覆盖项，并在 `QWEN4_SM75_TUNING=1` 时默认开启 `VLLM_QWEN4_SM75_FUSED_FRAGMENTS=1`。

## 3. 本分支新增与集成的优化点

### 3.1 集成上游 PR #292（`@cghgoe`，rev `933d945a`）

- 文件：`docker/sm75/qwen4/qsa-sm75-decode-wmma.patch`、`qsa_sm75_indexer.cu`、`qsa_sm75_indexer.py`、`qsa_sm75_paged.py`。
- 机理：将 QSA 压缩键解码索引调度到原生 SM75 WMMA 持久化网格 CUDA 核（`VLLM_SM75_QSA_INDEXER_DECODE_WMMA=1`），并在图捕获前预热 FP8 查找表，使 WMMA paged QSA 注意力（`VLLM_SM75_QSA_ATTN_CUDA=1`）能够安全进入解码 CUDA Graph。
- 实测收益：`B=4` 真实代码聚合 TG 提升 `+40.7%`（`245.3 -> 345.2 tok/s`），单路 32K 解码步耗时下降 `1.2 ms`。

### 3.2 零系统调用只读共享 `mmap` + OpenMP PLE 聚集与 PageCache 预热

- 文件：`docker/sm75/qwen4/ple_mmap_gather.cpp`、`ple_mmap_helper.py`、`ple-mmap-gather.patch`、`tools/warm_ple_pagecache.py`。
- 32 GiB 宿主机痛点：`engram cpu_offload=true` 会在双 TP Worker 进程下申请锁页/匿名内存加载 `19.11 GiB` PLE 词表，在 `31.17 GiB` 内存机器上触发内核内存压缩卡死 34.5 分钟；原生 `disk_offload=true` 虽避免 OOM，但每步都在 Python 中逐行调用 `preadv` 系统调用。
- 机理：
  1. `tools/warm_ple_pagecache.py` 在服务就绪后，通过 `POSIX_FADV_DONTNEED` 驱逐已加载进显存的非 PLE 权重分片缓存，再对 PLE 张量的精确字节区间执行 `POSIX_FADV_WILLNEED` + 顺序读并调用 `mincore(2)` 校验证实驻留率（约 10 秒即可将 `19.07 GiB` PLE 表的 `91%-94%` 常驻于共享 Linux Page Cache，零 OOM）。
  2. `ple_mmap_gather.so`（使用可移植参数 `g++ -O3 -fopenmp -shared -fPIC` 编译，不绑定特定 CPU 指令集）将 PLE 分片以 `MAP_SHARED` 只读映射并设置 `MADV_RANDOM`（避免 128 KB 内核预读冲掉已预热页），双 TP 进程共享同一份物理页缓存、零额外匿名内存开销；解码（`<=512` 行）使用单线程内联 128 B/64 B 拷贝，预填充使用 OpenMP `dynamic,32` 并行聚集。
- 实测收益：PLE 聚集微基准延迟降低 `76x-194x`（`0.57-531 ms -> 0.007-7.0 ms`），输出逐字节与原版 `preadv` 完全一致，端到端解码再降 `0.40 ms/step`。可通过 `VLLM_QWEN4_PLE_MMAP_GATHER=0` 关闭回退。

### 3.3 解锁 SM75 GDN 解码核对 TP2（`H=8, HV=16`）与多并发支持

- 文件：`docker/sm75/qwen4/tp2-gdn-decode-sm75.patch`。
- 问题：上游 `fused_sigmoid_gating.py` 将 SM75 解码快路径硬编码为 `(B, T, N, H, HV, K, V) == (1, 8, 1, 4, 8, 128, 128)`（仅限 TP4 且 `B=1`），导致双卡 TP2（`H=8, HV=16`）与多并发（`N>1`）完全无法命中调优路径。
- 机理：放开条件至 `(H, HV) in ((4, 8), (8, 16))` 与 `B >= 1`，暴露 `VLLM_QWEN4_SM75_GDN_DECODE_BV`、`_STAGES`、`_WARPS` 环境变量。
- 双 2080 Ti（每卡 68 SM）实测最优：`BV=8, STAGES=1, WARPS=2` 将单 CTA 寄存器占用减半（消除寄存器溢出）并拉满 68 SM 并发占用率，在 `B=1`（`18.39 ms`）与 `B=4`（`45.33 ms`）同时取得最低步耗时。可通过 `VLLM_QWEN4_SM75_GDN_DECODE_TUNE=0` 关闭。

### 3.4 可选 DFlash2 均衡 TP2 草稿词表裁剪（默认关闭，推荐 `147k`）

- 文件：`docker/sm75/qwen4/dflash2_pruned_vocab.py`、`dflash2-pruned-vocab.patch`。
- 机理：仅裁剪 DFlash2 草稿模型生成候选 token 时的 `lm_head` 投影权重，目标模型完整的 `248,320` 词表与验证逻辑丝毫不动，对目标分布数学完全无损。裁剪后的行在 TP 各卡之间重新均匀切分（`147k` 档每卡 `73,728` 行，严格对齐 128 的倍数以适配 Tensor Core），并在 GPU 上通过 `local_d2t` 映射回全局词表 ID。
- 默认值：`VLLM_DFLASH2_PRUNED_VOCAB_MODE=off`（默认不改变上游行为）。
- 为什么选用 `147k` 而放弃 `90k`/`114k`：在真实中文技术验收（`zh_4k`）中，`114k` 暴露出遗漏 `[81920..98304)` 区间内 2,302 个高频常用单汉字的问题，导致中文平均接收长度跌至 `AL=2.12`（`105.1 tok/s`）。改为 `147k`（`[0..147180) + [248044..248320)`）后，中文覆盖率达 `100.0%`、代码覆盖率 `99.6%` 且保留全部 276 个控制 token，实测在英文代码与中文任务上均反超全词表 `248k`（`zh_4k`：`141.6 tok/s, AL=2.71, 19.00 ms/step` 对比全词表 `121.5 tok/s, AL=2.44, 19.83 ms/step`）。若核心业务高频生成日/韩/俄/阿语等非中英小语种，保持 `VLLM_DFLASH2_PRUNED_VOCAB_MODE=off` 即可。

### 3.5 可配置 QSA 预填充索引分片阈值（`VLLM_SM75_QSA_INDEXER_MIN_SEQ`）

- 文件：`docker/sm75/qwen4/qsa-prefill-tune.patch`。
- 机理：暴露 `VLLM_SM75_QSA_INDEXER_MIN_SEQ`（默认 `16384`，与上游一致）和 `VLLM_SM75_QSA_SHORT_PREFILL`（默认 `1`）。设为 `8192` 可在 8K 预填充分块即启用 TP2 行切分与 cuBLAS 索引，同时避免在 4K 短提示下引入额外的 host 同步开销。

### 3.6 双 2080 Ti 实测生效的运行参数组合

- 开启 SM75 快路径：`VLLM_QWEN4_SM75_TUNING=1`、`--enable-hc-sp`、`VLLM_SM75_QSA_INDEXER_CUBLAS=1`、`VLLM_SM75_QSA_ATTN_CUDA=1`、`VLLM_QWEN4_SM75_FUSED_FRAGMENTS=1`。
- `MAX_BATCHED_TOKENS=8192` + `LONG_PREFILL_TOKEN_THRESHOLD=8192` + `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`：在预填充阶段命中 `_prefill_hc_reduce_scatter`（`>=3072`）将 PP 推上 `5000+ tok/s`，同时保留 `712,903` token FP8 KV 池（`2.72x` 262K）和 `91.1%` PLE PageCache 驻留率。
- `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`：在 NVLink NV2 上启用 FlashInfer 自动调优 PCIe IPC AllReduce（`max_tokens<=32`），全线解码再降 `0.23-0.33 ms/step`。

## 4. 端到端实测与完整验收数据

测试环境：`2x RTX 2080 Ti 22GB`（`TP=2`，`165 W`，`RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2`，FP8 KV，`max_model_len=262144`，`max_num_seqs=4`）。

| 验收项目 | 冷基线（`v0.3.5-post1`, `batch=2048`） | 最终栈全词表（`248k`） | 最终栈推荐档（`147k` 草稿词表） | `147k` 相对冷基线提升 |
| --- | ---: | ---: | ---: | ---: |
| 合成 `4K/128`（`AL=8`）PP / TG | `2623 / 393.1`（`20.19 ms`） | `5660 / 425.5`（`18.66 ms`） | `5458 / 437.1`（`18.16 ms`） | `+108.1% PP` / `+11.2% TG` |
| 合成 `32K/512`（`AL=8`）PP / TG | `1928 / 353.8`（`22.57 ms`） | `5074 / 434.0`（`18.40 ms`） | `5137 / 444.0`（`17.98 ms`） | `+166.4% PP` / `+25.5% TG` |
| 真实代码 `4K/512` PP / TG | `2492 / 214.6`（`21.1 ms`） | `5059 / 245.3`（`19.21 ms`, `AL=4.73`） | `5018 / 252.3`（`19.02 ms`, `AL=4.85`） | `+101.4% PP` / `+17.6% TG` |
| 真实代码 `32K/512` PP / TG | `2089 / 193.7`（`23.3 ms`） | `4975 / 228.8`（`19.26 ms`, `AL=4.41`） | `4971 / 220.6`（`18.99 ms`, `AL=4.21`） | `+138.0% PP` / 步耗时 `-18.5%` |
| 真实代码 `64K/512`（`65,443` tok） | - | `4832 / 209.1`（`19.40 ms`），捞针 PASS | `4832 / 218.7`（`18.99 ms`, TTFT `13.54 s`），捞针 PASS | PASS |
| 真实代码 `128K/512`（`130,979` tok） | - | `4564 / 211.0`（`20.35 ms`），捞针 PASS | `4580 / 194.0`（`19.52 ms`, TTFT `28.60 s`），捞针 PASS | PASS |
| 真实中文技术 `4K/512`（`zh_4k`） | - | `4963 / 121.5`（`19.83 ms`, `AL=2.44`） | `4979 / 141.6`（`19.00 ms`, `AL=2.71`） | 相对 `248k` TG `+16.5%` |
| 并发 `B=2` 真实代码 `4K/256` | - | `4835 / 278.1`（单路 `139.0`, `3.139 s`） | `4904 / 288.7`（单路 `144.4`, `3.106 s`） | PASS |
| 并发 `B=4` 真实代码 `4K/256` | `1858 / 176.5`（单路 `44.1`, `11.91 s`） | `4998 / 371.1`（单路 `92.8`, `5.247 s`） | `5022 / 382.6`（单路 `95.7`, `5.079 s`） | `+170.3% PP` / `+116.8% TG` |
| 视觉 PNG / 工具调用 / 思考模式 / 6K 前缀缓存 | - | 全部 PASS | 全部 PASS（`0.273 s` / `0.384 s` / `0.572 s` / 命中 `4608` tok） | 全部 PASS |
| KV 缓存池 / 压测后 PLE PageCache 驻留 | - | `749,667 tok` / `85.2%` | `712,903 tok`（`2.72x` 262K）/ `91.1%` | 稳定 |

## 5. 实测回退项（负向消融记录）

以下方案经过严格单变量消融后确认退化或存在隐患，均已回退：

- `engram cpu_offload=true, disk_offload=false`：在 `31.17 GiB` 内存机器上触发双进程内存压缩卡死 34.5 分钟。
- `VLLM_QWEN4_SM75_GDN_WARPS=4` / `2`：在双 2080 Ti TP2（68 SM、16 `v_heads`）下单路预填充全线慢于默认 `8`。
- `VLLM_MARLIN_USE_ATOMIC_ADD=1`：`4K` 预填充变慢，且会绕过 `docker/sm75/marlin/runtime.patch` 中的 PR #286 NVFP4 FP16 溢出保护。
- `VLLM_KV_CACHE_LAYOUT=BLNHC`：`4K` 预填充相比 `BLHNC` 下降 `301 tok/s`。
- `DRAFT_ATTN_BACKEND=FLASHINFER`：`4K` 场景崩溃且 KV 池从 `749K` 暴跌至 `273K`。
- `SPEC_TOKENS=6/5/4`：平均接收长度和净吞吐均低于 DFlash2 原生 `block_size=8`（`K=7`）。
- `MAX_BATCHED_TOKENS=16384`：虽可抬高 `B=4` 突发峰值（`5280 / 458`），但会将 KV 池从 `712K` 压低至 `547K`、将 PLE PageCache 驻留率从 `91%` 压低至 `77%-87%` 并引入编码步长抖动，稳态服务保留 `8192`。
- `VLLM_SM75_QSA_SHORT_PREFILL=0`、`disable_padded_drafter_batch=true`、`torch.compile mode=3`：实测更慢或当前栈不支持。
