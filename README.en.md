<!-- markdownlint-disable MD001 MD041 -->
# vLLM 2080 Ti Definitive (Dual RTX 2080 Ti 22GB · Qwen4 Dedicated Lossless Fork)

[简体中文（默认首页）](README.md) | [Detailed Technical Notes, KL Audit & Reverts](docs/qwen4-2x2080ti-tp2-optimization.md)

This fork focuses exclusively on strictly lossless SM75 acceleration for **`Qwen4-35B-A3B-NVFP4` (+ `DFlash2`) on `2x RTX 2080 Ti 22GB` (NVLink, TP2)**. It is built on upstream [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive) (synced to `v0.3.5-post4`) and [vLLM](https://github.com/vllm-project/vllm) (`v0.34.0`), integrating `@cghgoe`'s [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292). Unrelated T10 and non-Qwen4 profiles have been pruned for clarity. All 7 added SM75 CUDA extensions compile without `--use_fast_math` (exact IEEE-754 + FP32 accumulation). All upstream licenses and attribution are preserved.

## Benchmarks: Upstream `v0.3.5-post4` vs Current Optimized Build

Identical host and hardware: `2x RTX 2080 Ti 22GB` (SM75, NVLink NV2, TP2, `250 W` power limit), `AMD EPYC 7302`, `31.17 GiB` RAM, FP8 KV. Upstream baseline is unmodified `weicj/vLLM-2080Ti-Definitive v0.3.5-post4` using upstream's `2x2080Ti 4x262K` defaults (Humming MoE enabled, `BLNHC`, `MAX_BATCHED_TOKENS=4096`) with identical PLE PageCache warming for a fair comparison.

### 1. DFlash2 Speculative Decoding (`K=7`)

| Workload | Upstream `v0.3.5-post4` (PP / TG / Step) | Current Optimized (PP / TG / Step) | Decode Gain |
| --- | ---: | ---: | ---: |
| Synthetic 4K in / 128 out | `6247.3` / `414.19 tok/s` (`19.16 ms`) | `6409.6` / `607.89 tok/s` (`13.06 ms`, `AL=8.00`) | `+46.8%` |
| Synthetic 32K in / 512 out | `5450.5` / `414.08 tok/s` (`19.28 ms`) | `5893.2` / `617.07 tok/s` (`12.94 ms`, `AL=8.00`) | `+49.0%` |
| Real Coding 4K in / 512 out | `5550.0` / `226.93 tok/s` (`19.41 ms`) | `5420.8` / `346.38 tok/s` (`13.41 ms`, `AL=4.67`) | `+52.6%` |
| Real Coding 32K in / 512 out | `5326.8` / `228.68 tok/s` (`19.77 ms`) | `5785.3` / `322.36 tok/s` (`13.32 ms`, `AL=4.32`)* | `+41.0%` |
| Chinese Tech 4K in / 512 out | `5759.3` / `144.66 tok/s` (`19.20 ms`) | `5579.5` / `212.70 tok/s` (`13.20 ms`, `AL=2.81`) | `+47.0%` |
| Concurrent B=4 Coding (4K / 256) | `5360.3` / `264.27 tok/s` (`67.10 ms`, `66.1`/req) | `5800.6` / `462.99 tok/s` (`39.67 ms`, `115.7`/req) | `+75.2%` |

`*` Measured with concurrent background 42 GB disk download reducing PLE PageCache residency to 66.2%; dedicated-RAM full-warm residency reached `349.23 tok/s` (`13.30 ms/step`).

### 2. Pure Target Decode without Draft (`T=1`, `SPEC_METHOD=none`)

| Workload | Upstream `v0.3.5-post4` (PP / TG / Latency) | Current Optimized (PP / TG / Latency) | Decode Gain |
| --- | ---: | ---: | ---: |
| Short (256 in / 512 out) | `-` / `88.97 tok/s` (`11.24 ms`) | `-` / `139.54 tok/s` (`7.17 ms`) | `+56.8%` |
| Synthetic 4K / 512 | `6123.6` / `86.59 tok/s` (`11.55 ms`) | `6251.1` / `137.21 tok/s` (`7.29 ms`) | `+58.5%` |
| Real Coding 4K / 512 | `3064.6`** / `86.09 tok/s` (`11.62 ms`) | `5476.3` / `135.73 tok/s` (`7.37 ms`) | `+57.7%` |
| Real Coding 32K / 512 | `5239.9` / `85.22 tok/s` (`11.73 ms`) | `5668.0` / `135.03 tok/s` (`7.41 ms`) | `+58.4%` |
| Chinese Tech 4K / 512 | `5744.1` / `86.06 tok/s` (`11.62 ms`) | `5562.5` / `136.01 tok/s` (`7.35 ms`) | `+58.0%` |
| Concurrent B=4 (4K / 256) | `5565.3` / `216.48 tok/s` (`54.1`/req) | `5929.0` / `316.30 tok/s` (`79.1`/req) | `+46.1%` |

`**` Upstream's default `MAX_BATCHED_TOKENS=4096` split the 4,119-token coding prompt into 2 chunks plus cold chat-4K Triton JIT.

### 3. KL Verification vs Upstream `v0.3.5-post4`, Acceptance & Tradeoffs

- **KL vs unmodified upstream `v0.3.5-post4`**:
  - `T=8 DFlash2` vs upstream `T=8`: **`48/48`** (`16/16` exact greedy token match on `kl_en`, `kl_code`, and `kl_zh`; `kl_code step0_kl = 4.90e-6`, `mean_kl = 1.90e-4`; `kl_zh step0_kl = 9.55e-4`; `kl_en step0_kl = 1.38e-2`).
  - `T=1` no-draft vs upstream `T=1`: `kl_code` `16/16` (`step0_kl = 4.05e-7`, `mean_kl = 8.80e-5`), `kl_zh` `16/16` (`step0_kl = 5.67e-3`); `kl_en` branches at token 7 (`7/16`, `step0_kl = 4.58e-3`), the exact same near-tie position where upstream `v0.3.5-post4`'s own `T=8` vs `T=1` diverges (`7/16`), while our `T=8` vs `T=1` agrees `48/48` (`step0_kl = 0.0` on `kl_en` and `kl_zh`).
- **Functional acceptance**: Thinking mode (`reasoning-parser qwen4`) PASS, tool calling (`tool-call-parser qwen4`) PASS, true >64K needle retrieval (`66,752` prompt tokens) PASS (`11.93 s`, ~`5595 tok/s` end-to-end).
- **Explicit VRAM tradeoff**: Because of `MAX_BATCHED_TOKENS=8192`, per-stream NF12 prefill scratch, and async PLE buffers, available KV cache is `T=8: 5.34 GiB / 685,730 tokens` (`2.62x` at 262K) and `T=1: 6.48 GiB / 1,084,668 tokens` (`4.14x` at 262K), compared with upstream `4096`-chunk defaults (`6.40 GiB / 841,791` and `7.48 GiB / 1,251,832`).

---

## Quick Start (2x RTX 2080 Ti 22GB)

Requirements: **2x RTX 2080 Ti 22GB** (11GB 2080 Ti / 8GB 2080 cannot fit 35B weights), `>= 32 GiB` host RAM, `>= 55 GB` NVMe SSD, Linux with CUDA 13.0-compatible NVIDIA driver, Docker + Buildx + NVIDIA Container Toolkit, Python 3.

Download weights:
- Target (`~44 GB`): `RadixArk/Qwen4-35B-A3B-NVFP4`
- Draft (`~790 MB`): `RadixArk/Qwen4-35B-A3B-Dflash2`

```bash
git clone -b 0.3.x https://github.com/HHD-Qixuan/vLLM-2080Ti-Definitive.git
cd vLLM-2080Ti-Definitive

# 1. Build ~1.5-min overlay directly on upstream v0.3.5-post4
docker build --platform linux/amd64 \
  -f docker/sm75/Dockerfile.qwen4-tp2-overlay \
  -t vllm-2080ti-qwen4-tp2-opt:v0.3.5-post4 .

# 2. Edit MODEL_DIR, DRAFT_DIR, CACHE_DIR, GPU_DEVICES and start
cp tools/qwen4_2x2080ti_opt.env.example qwen4_2x2080ti.env
./tools/serve_qwen4_2x2080ti.sh start qwen4_2x2080ti.env

# 3. Zero-dependency Python 3 benchmark (smoke | quick | full)
python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite quick
```

---

## Technical Highlights (All Strictly Lossless)

1. **Native SM75 Warp-Specialized Tensor-Core NVFP4 MoE (`sm75_nvfp4_moe.cu`)**: In-place `mma.sync.aligned.m16n8k8` kernel reading Marlin-repacked NVFP4 weights and `S0E5M3` scales (`2.24x` over Marlin at `M=1`, `1.28x` at `M=8`, zero extra weight VRAM).
2. **0-ULP `FP16-NF12` Weight Compression + Fused Router/Shared Expert + Coalesced Prefill Decoder (`nf12_sm75.cu`, `nf12_linear.py`)**: Bit-exact fixed 12-bit super-atoms + compact escape table (`0.43%–1.82%` escapes) feeding `M=1` GEMV and `mma.sync.m16n8k8` straight from registers (`711 GB/s` effective FP16 bandwidth on `lm_head`), NF12 1-kernel `Router+TopK(256, k=8)`, 2-kernel in-place `Shared Expert`, per-stream prefill scratch, and 4-warp coalesced 128B `uint4` SMEM prefill decoder (`446.3 GB/s`).
3. **SM75 FP16 Fused `qsa_prepare` with Exact Software FP8 E4M3FN (`qsa_prepare.py`, `qsa.py`, `qsa_indexer.py`)**: Exact IEEE-754 RNE software FP32->FP8 E4M3FN (`0 / 65,536` mismatches) collapsing 150+ unfused launches into 10 Triton kernels (`14.16x` @ `T=1`, `7.30x` @ `T=8`).
4. **TP2 NVLink IPC Fused Communication Suite (`sm75_ipc_ops.cu`, `sm75_ipc_bridge.py`)**: Single-kernel NVLink IPC fused `AllReduce + HC Combine + GroupedGemmaRMSNorm` (in-band `+0.0 -> -0.0` sentinel), direct P2P 2D AllGather, 1-kernel TP2 `topk1`, 1-kernel DFlash2 scale-sync (`2.58 us/call`), and folded `1/32` scale in `_dflash2_grouped_conv_kernel`.
5. **Zero-Sync GPU-Triggered Async PLE Worker (`sm75_async_ple.cu`, `ple_mmap_gather.cpp`)**: GPU-enqueued pinned-memory ring buffer with 262,144-slot (`35.6 MB/worker`) lock-free cache and multi-miss prefetch for 32 GiB RAM hosts.
6. **SM75 Fused FP16 HC v3, GDN Strided Zero-Copy & 2-Kernel Greedy Rejection (`sm75_hc.cu`, `fused_sigmoid_gating.py`, `rejection_sampler.py`, `sm75_moe_ops.cu`)**: FP32-accumulated 81-layer HC v3, zero-copy GDN eliminating 60 copy launches (0-ULP), 2-kernel DFlash2 greedy rejection, and PR #292 WMMA QSA decode in CUDA graphs.

---

## Attribution & License

Derived from [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive) (`github.com/weicj`) and upstream [vLLM](https://github.com/vllm-project/vllm) under Apache-2.0 and MIT licenses (see [LICENSE](LICENSE) and `licenses/`). Credits to `weicj`, `@cghgoe` (PR #292 / #293), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [QwenLM/FlashQLA](https://github.com/QwenLM/FlashQLA), and [weicj/FlashQLA-SM70-SM75](https://github.com/weicj/FlashQLA-SM70-SM75).
