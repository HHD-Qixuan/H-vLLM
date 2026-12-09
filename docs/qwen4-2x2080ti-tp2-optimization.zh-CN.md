# Qwen4-35B-A3B-NVFP4 + DFlash2 双 2080 Ti 提速说明与实测

[English](qwen4-2x2080ti-tp2-optimization.md) | 简体中文

基于 [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)（`v0.3.5-post2`）和上游 [vLLM](https://github.com/vllm-project/vllm)（`v0.34.0`），合入 `@cghgoe` 的 [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292)（`933d945a`）。所有改法都不碰主模型精度，全部保留上游协议与署名。

## 1. 测试环境

- 显卡：`2x RTX 2080 Ti 22GB`（SM75，NVLink NV2，TP2），分别测了 `165 W` 限功与临时 `250 W` 两种功耗档。
- 主机：`AMD EPYC 7302 16-Core`，`31.17 GiB` 内存。
- 权重：`RadixArk/Qwen4-35B-A3B-NVFP4`（含 19.1 GiB PLE 表）+ `RadixArk/Qwen4-35B-A3B-Dflash2`，FP8 KV，DFlash2 `K=7`。

## 2. 快速上手

1. 打增量层（约 1 分钟，底座是 `v0.3.5-post1` 则追加 `--build-arg BASE_IMAGE=ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post1`）：

```bash
docker build --platform linux/amd64 \
  -f docker/sm75/Dockerfile.qwen4-tp2-overlay \
  -t vllm-2080ti-qwen4-tp2-opt:v0.3.5-post2 .
```

2. 填好 `MODEL_DIR`、`DRAFT_DIR`、`GPU_DEVICES` 后启动：

```bash
cp tools/qwen4_2x2080ti_opt.env.example qwen4_2x2080ti.env
./tools/serve_qwen4_2x2080ti.sh start qwen4_2x2080ti.env
./tools/serve_qwen4_2x2080ti.sh health qwen4_2x2080ti.env
```

3. 零依赖测速（只要 Python 3 标准库，支持 `smoke` / `quick` / `full`）：

```bash
python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite quick
```

如果习惯用原版 `./launcher.sh`，设 `VLLM_DOCKER_IMAGE=vllm-2080ti-qwen4-tp2-opt:v0.3.5-post2` 即可。`tools/docker_runtime.sh` 已支持透传所有 `VLLM_*` 参数，不再把 `VLLM_QWEN4_SM75_GDN_WARPS` 强行锁死在 `2`，并默认开启 PR #293（`VLLM_QWEN4_SM75_FUSED_FRAGMENTS=1`）。

## 3. 具体改了哪些地方

1. **合入 PR #292（`@cghgoe`，`933d945a`）**：
   - 文件：`docker/sm75/qwen4/qsa-sm75-decode-wmma.patch`、`qsa_sm75_indexer.cu`、`qsa_sm75_indexer.py`、`qsa_sm75_paged.py`。
   - 效果：QSA 解码索引与注意力走 SM75 WMMA 核并进 CUDA Graph，4 并发解码提速 40.7%（`245.3 -> 345.2 tok/s`）。
2. **PLE 零系统调用共享 `mmap` + 页缓存预热**：
   - 文件：`docker/sm75/qwen4/ple_mmap_gather.cpp`、`ple_mmap_helper.py`、`ple-mmap-gather.patch`、`tools/warm_ple_pagecache.py`。
   - 原因：32G 内存主机开 `cpu_offload=true` 会卡死 34 分钟；开 `disk_offload=true` 则每步都在 Python 里逐行调 `preadv`。
   - 改法：先驱逐已上显存的分片缓存，把 19.1G PLE 表预热进共享 PageCache；C++ 扩展用通用 `-O3 -fopenmp` 编译，只读 `MAP_SHARED` + `MADV_RANDOM` 替代 `preadv`，双卡共享同一份物理页、零额外内存，逐字节一致，解码每步少 0.40 ms（可用 `VLLM_QWEN4_PLE_MMAP_GATHER=0` 关闭）。
3. **解锁双卡 TP2 GDN 解码核**：
   - 文件：`docker/sm75/qwen4/tp2-gdn-decode-sm75.patch`。
   - 原因：原版 `fused_sigmoid_gating.py` 把 SM75 快路径写死在 `TP=4, B=1`，双卡完全不命中。
   - 改法：放开 `(H, HV) in ((4, 8), (8, 16))` 和 `B >= 1`，暴露 `BV/STAGES/WARPS`；双 2080 Ti 实测 `BV=8, STAGES=1, WARPS=2` 单卡和 4 并发都最快。
4. **可选 DFlash2 草稿词表裁剪（默认 `off`）**：
   - 文件：`docker/sm75/qwen4/dflash2_pruned_vocab.py`、`dflash2-pruned-vocab.patch`。
   - 改法：只裁剪草稿提议用的 `lm_head`，主模型完整 `248,320` 词表验证完全不变，对输出无损。实测 `114k` 会漏掉 2302 个常用单汉字拖垮中文速度（`zh_4k AL=2.12`），改为 `147k` 后中文覆盖 100%、代码覆盖 99.6%，中英文都反超全词表。主要写日/韩/俄/阿语时保持 `off`。
5. **QSA 预填充索引阈值与运行参数**：
   - 文件：`docker/sm75/qwen4/qsa-prefill-tune.patch`。
   - 改法：把 `16384` 暴露为 `VLLM_SM75_QSA_INDEXER_MIN_SEQ=8192`；配合 `MAX_BATCHED_TOKENS=8192`、`VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`（再降 0.23-0.33 ms/step）、`VLLM_QWEN4_SM75_TUNING=1`、`--enable-hc-sp`。

## 4. 完整实测数据（165W vs 250W）

| 项目 | 冷基线（165W） | 本分支全词表（165W） | 本分支 `147k`（165W 独享） | 本分支 `147k`（250W 混跑*） |
| --- | ---: | ---: | ---: | ---: |
| 合成 `4K/128`（`AL=8`） | `2623 / 393.1`（`20.19 ms`） | `5660 / 425.5`（`18.66 ms`） | `5458 / 437.1`（`18.16 ms`） | **`6287 / 466.8`**（`17.01 ms`） |
| 合成 `32K/512`（`AL=8`） | `1928 / 353.8`（`22.57 ms`） | `5074 / 434.0`（`18.40 ms`） | `5137 / 444.0`（`17.98 ms`） | **`6033 / 469.5`**（`17.01 ms`） |
| 真实代码 `4K/512` | `2492 / 214.6`（`21.1 ms`） | `5059 / 245.3`（`19.21 ms`） | **`5018 / 252.3`**（`19.02 ms`） | `5611 / 223.2*`（`21.00 ms`） |
| 真实代码 `32K/512` | `2089 / 193.7`（`23.3 ms`） | `4975 / 228.8`（`19.26 ms`） | `4971 / 220.6`（`18.99 ms`） | **`5861 / 239.6`**（`19.75 ms`） |
| `64K/512` 捞针 | - | `4832 / 209.1` PASS | `4832 / 218.7`（TTFT `13.54 s`）PASS | **`5715 / 218.6`**（TTFT `11.45 s`）PASS |
| `128K/512` 捞针 | - | `4564 / 211.0` PASS | `4580 / 194.0`（TTFT `28.60 s`）PASS | **`5401 / 241.4`**（TTFT `24.25 s`）PASS |
| 中文 `zh_4k`（`4K/512`） | - | `4963 / 121.5`（`AL=2.44`） | **`4979 / 141.6`**（`AL=2.71`） | `5693 / 132.7*`（`AL=2.75`） |
| 并发 `B=2`（`4K/256`） | - | `4835 / 278.1`（`139/路`） | `4904 / 288.7`（`144/路`） | **`5591 / 330.3`**（`165/路`, `2.685 s`） |
| 并发 `B=4`（`4K/256`） | `1858 / 176.5`（`44/路`） | `4998 / 371.1`（`93/路`） | `5022 / 382.6`（`96/路`） | **`5997 / 430.6`**（`108/路`, `4.468 s`） |
| 视觉 / 工具 / 思考 / 6K 前缀缓存 | - | 全 PASS | 全 PASS | 全 PASS（`0.22s / 0.46s / 0.19s / 4608 tok`） |

`*` 250W 实测时峰值功耗 254-264W（p90 247-251W）、SM 频率 1890-1905 MHz、最高温 66-67 C；因同机其他显卡同时在跑任务占用宿主机内存，PLE PageCache 仅驻留 `58.0%`（165W 独享测试为 `91.1%`），导致 `4K` 代码与中文冷词触发读盘（约多 2-3 ms/step），而预填充、长文和满接收解码直接吃满 250W 算力红利（PP 普遍 `+15%` 到 `+18%`，合成 TG 达 `470 tok/s`，4 并发达 `431 tok/s`）。

## 5. 试过但退化/回退的项

- `engram cpu_offload=true`：31 GiB 内存上双进程内存压缩卡死 34.5 分钟。
- `VLLM_QWEN4_SM75_GDN_WARPS=4 / 2`：双 2080 Ti 单路预填充慢于默认 `8`。
- `VLLM_MARLIN_USE_ATOMIC_ADD=1`：`4K` 预填充更慢，且绕过 PR #286 的 FP16 溢出保护。
- `VLLM_KV_CACHE_LAYOUT=BLNHC`：`4K` 预填充比 `BLHNC` 慢 `301 tok/s`。
- `DRAFT_ATTN_BACKEND=FLASHINFER`：`4K` 崩溃且 KV 池从 `749K` 缩水到 `273K`。
- `SPEC_TOKENS=6 / 5 / 4`：净速度不如原生 `K=7`。
- `MAX_BATCHED_TOKENS=16384`：4 并发峰值更高（`5280/458`），但 KV 池缩到 `547K`、PLE 缓存掉到 `77%-87%` 且编码抖动变大，稳态保留 `8192`。
- `VLLM_SM75_QSA_SHORT_PREFILL=0`、`disable_padded_drafter_batch=true`、`torch.compile mode=3`：更慢或不支持。
