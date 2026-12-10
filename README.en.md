<!-- markdownlint-disable MD001 MD041 -->
# vLLM-Qwen4-2080Ti-Extreme (Dual RTX 2080 Ti 22GB · Qwen4 Lossless Extreme Fork)

[简体中文（默认首页）](README.md) | [Detailed Technical Notes, KL Audit & Reverts](docs/qwen4-2x2080ti-tp2-optimization.md) | [Changelog](CHANGELOG.md)

This fork focuses exclusively on strictly lossless SM75 acceleration for **`Qwen4-35B-A3B-NVFP4` (+ `DFlash2`) on `2x RTX 2080 Ti 22GB` (NVLink, TP2)**. It is built on upstream [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive) (synced to `v0.3.5-post4`) and [vLLM](https://github.com/vllm-project/vllm) (`v0.34.0`), integrating `@cghgoe`'s [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292). Unrelated T10 and non-Qwen4 profiles have been pruned for clarity. All 8 added SM75 CUDA extensions compile without `--use_fast_math` (exact IEEE-754 + FP32 accumulation). All upstream licenses and attribution are preserved.

Current release: **`v0.3.5-post4-opt3`** (built on upstream `v0.3.5-post4`).

## Benchmarks: Upstream `v0.3.5-post4` vs Latest `v0.3.5-post4-opt3`

Identical host and hardware: `2x RTX 2080 Ti 22GB` (SM75, NVLink NV2, TP2, `250 W` power limit), `AMD EPYC 7302`, `31.17 GiB` RAM, FP8 KV. Upstream baseline is unmodified `weicj/vLLM-2080Ti-Definitive v0.3.5-post4` using upstream's `2x2080Ti 4x262K` defaults (Humming MoE enabled, `BLNHC`, `MAX_BATCHED_TOKENS=4096`) with identical PLE PageCache warming for a fair comparison.

### 1. DFlash2 Speculative Decoding (`K=7`)

| Workload | Upstream `v0.3.5-post4` (PP / TG / Step) | Latest `v0.3.5-post4-opt3` (PP / TG / Step) | Decode Gain |
| --- | ---: | ---: | ---: |
| Synthetic 4K in / 128 out | `6247.3` / `414.19 tok/s` (`19.16 ms`) | `6537.5` / `635.17 tok/s` (`12.49 ms`, `AL=8.00`) | `+53.4%` |
| Synthetic 32K in / 512 out | `5450.5` / `414.08 tok/s` (`19.28 ms`) | `5905.1` / `646.28 tok/s` (`12.35 ms`, `AL=8.00`) | `+56.1%` |
| Real Coding 4K in / 512 out | `5550.0` / `226.93 tok/s` (`19.41 ms`) | `5593.1` / `378.77 tok/s` (`12.85 ms`, `AL=4.91`) | `+66.9%` |
| Real Coding 32K in / 512 out | `5326.8` / `228.68 tok/s` (`19.77 ms`) | `5755.3` / `351.78 tok/s` (`12.74 ms`, `AL=4.49`) | `+53.8%` |
| Chinese Tech 4K in / 512 out | `5759.3` / `144.66 tok/s` (`19.20 ms`) | `5673.3` / `200.93 tok/s` (`12.59 ms`, `AL=2.55`)* | `+38.9%` |

`*` Per-step latency dropped from `19.20 ms` to `12.59 ms` (`-34.4%` step time, `+52.5%` raw step throughput); mean acceptance length `AL` varied from `2.79` to `2.55` on this run due to greedy near-tie branching (an identical-kernel run at `AL=2.81` measured `223.98 tok/s` at `12.54 ms/step`).

### 2. Pure Target Decode without Draft (`T=1`, `SPEC_METHOD=none`)

| Workload | Upstream `v0.3.5-post4` (PP / TG / Latency) | Latest `v0.3.5-post4-opt3` (PP / TG / Latency) | Decode Gain |
| --- | ---: | ---: | ---: |
| Short (256 in / 512 out) | `-` / `88.97 tok/s` (`11.24 ms`) | `-` / `151.21 tok/s` (`6.61 ms`) | `+70.0%` |
| Synthetic 4K / 512 | `6123.6` / `86.59 tok/s` (`11.55 ms`) | `6474.9` / `148.49 tok/s` (`6.73 ms`) | `+71.5%` |
| Real Coding 4K / 512 | `3064.6`** / `86.09 tok/s` (`11.62 ms`) | `5445.2` / `147.04 tok/s` (`6.80 ms`) | `+70.8%` |
| Real Coding 32K / 512 | `5239.9` / `85.22 tok/s` (`11.73 ms`) | `5698.3` / `145.82 tok/s` (`6.86 ms`) | `+71.1%` |
| Chinese Tech 4K / 512 | `5744.1` / `86.06 tok/s` (`11.62 ms`) | `5479.1` / `146.70 tok/s` (`6.82 ms`) | `+70.5%` |

`**` Upstream's default `MAX_BATCHED_TOKENS=4096` split the 4,119-token coding prompt into 2 chunks plus cold chat-4K Triton JIT.

### 3. KL Verification vs Upstream `v0.3.5-post4`, Acceptance & Tradeoffs

- **KL vs unmodified upstream `v0.3.5-post4`** (matching-prefix window):
  - `T=8 DFlash2` vs upstream `T=8`: `kl_code` `16/16` (`step0_kl = 1.13e-6`, `mean_kl = 1.45e-4`), `kl_zh` `16/16` (`step0_kl = 4.58e-3`, `mean_kl = 3.34e-3`), `kl_en` `6/16` (near-tie branch at token 7, matching-prefix `mean_kl = 6.44e-3`).
  - `T=1` no-draft vs upstream `T=1`: `kl_code` `16/16` (`step0_kl = 7.07e-7`, `mean_kl = 4.75e-5`), `kl_zh` `16/16` (`mean_kl = 4.53e-3`), `kl_en` `6/16` (matching-prefix `mean_kl = 6.84e-3`).
  - Speculative equivalence (`T=8` vs `T=1` within `v0.3.5-post4-opt3`): `kl_code` `16/16` (`step0_kl = 1.59e-6`, `mean_kl = 3.36e-4`), `kl_zh` `16/16` (`step0_kl = 0.00`, `mean_kl = 1.10e-4`), `kl_en` `7/16` (`step0_kl = 0.00`, `mean_kl = 8.11e-4`), tighter than upstream's own `T=8` vs `T=1` (`kl_en` `7/16` `mean_kl = 4.74e-3`, `kl_zh` `step0_kl = 5.12e-3`).
- **Functional acceptance**: Thinking mode (`reasoning-parser qwen4`) PASS (`86.25`), tool calling (`tool-call-parser qwen4`) PASS, true >64K needle retrieval (`66,752` prompt tokens) PASS (`12.29 s`, ~`5431.8 tok/s` end-to-end).
- **Explicit VRAM tradeoff**: Because of `MAX_BATCHED_TOKENS=8192`, per-stream NF12 prefill scratch, and async PLE buffers, available KV cache is `T=8: 5.31 GiB / 685,730 tokens` (`2.62x` at 262K) and `T=1: 6.46 GiB / 1,080,869 tokens` (`4.12x` at 262K), compared with upstream `4096`-chunk defaults (`6.40 GiB / 841,791` and `7.48 GiB / 1,251,832`).

## Current Scope & Pending Optimizations

This project prioritizes **strictly lossless output quality** while pushing Qwen4 inference speed on `2x RTX 2080 Ti 22GB` to the physical limit:

- **Current focus**: Single-stream **decode** latency and throughput (`T=1` pure target decode and `T=8` DFlash2 speculative decode).
- **Planned / not yet optimized**:
  1. **Prefill optimization**: Dedicated prefill kernel and pipeline optimization has not been performed yet (current prefill matches or modestly improves on upstream) and is on the roadmap.
  2. **Multi-concurrency optimization**: High-concurrency batching and scheduling have not been specifically optimized yet (concurrent rows are omitted from the benchmark tables above for this reason) and are on the roadmap.
  3. **Additional quantization & Qwen4 variants**: Evaluating additional high-fidelity quantization options and Qwen4 variants.

## Release History

- **`v0.3.5-post4-opt3` (Latest)**: Added TP2 pipelined-overlap NF12 HyperConnection (`up_warps=4`, 0-ULP, in-band `-0.0` NVLink IPC), zero-spill SM75 native CUDA GDN decode + fused Gated RMSNorm (`sm75_gdn_decode.cu`, `2x4=8 CS`), single-stream `M=1` fused `Router+TopK+SharedGateUp`, `M=2..4` 1-barrier SMEM Router, `M=2..8` multi-stream Shared+MoE overlap with inline router grouping, and `QSA SM75 16-split` + conditional padding-only zeroing. Raised `T=1` to `151.21 tok/s` (`6.61 ms`) and `T=8` to `646.28 tok/s` (`S32K`, `12.35 ms`), `378.77 tok/s` (`C4K`), and `351.78 tok/s` (`C32K`).
- **`v0.3.5-post4-opt2`**: Synced upstream `v0.3.5-post4`, pruned non-2080Ti/Qwen4 profiles, and integrated 0-ULP `FP16-NF12` weight compression + coalesced prefill decoder, native SM75 NVFP4 MoE, fused `qsa_prepare`, TP2 NVLink IPC fused comm, and zero-sync GPU-triggered async PLE worker (`T=1` `139.54 tok/s`, `T=8 S32K` `617.07 tok/s`).
- **`v0.3.5-post1-opt1`**: Initial baseline pass (PR #292 WMMA QSA, PLE mmap gather, TP2 GDN decode tuning, DFlash2 147k pruned draft head, FP16 HC v3).

---

## Quick Start (2x RTX 2080 Ti 22GB)

Requirements: **2x RTX 2080 Ti 22GB** (11GB 2080 Ti / 8GB 2080 cannot fit 35B weights), `>= 32 GiB` host RAM, `>= 55 GB` NVMe SSD, Linux with CUDA 13.0-compatible NVIDIA driver, Docker + Buildx + NVIDIA Container Toolkit, Python 3.

Download weights:
- Target (`~44 GB`): `RadixArk/Qwen4-35B-A3B-NVFP4`
- Draft (`~790 MB`): `RadixArk/Qwen4-35B-A3B-Dflash2`

```bash
git clone -b 0.3.x https://github.com/HHD-Qixuan/vLLM-Qwen4-2080Ti-Extreme.git
cd vLLM-Qwen4-2080Ti-Extreme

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

1. **TP2 Pipelined-Overlap NF12 HyperConnection (`nf12_sm75.cu`, `sm75_ipc_ops.cu`, `hyperconnection.py`)**: Splits 80-layer HC dense projections (`up_warps=4`) and overlaps TP2 P2P exchange via in-band `-0.0` NVLink IPC (0-ULP).
2. **Zero-Spill Native SM75 CUDA GDN Decode + Fused Gated RMSNorm (`sm75_gdn_decode.cu`, `qwen_gdn_linear_attn.py`)**: Turing-tuned recurrent linear-attention kernel (`2x4=8 CS`, zero register spills, `lane==0` scalar gating, hoisted SMEM atomics, strided hybrid KV layout) fusing `T=1` Gated RMSNorm and reaching 98% of physical HBM bandwidth.
3. **Native SM75 NVFP4 MoE + Multi-Stream Shared/MoE Overlap (`sm75_nvfp4_moe.cu`, `nf12_sm75.cu`, `moe_runner.py`)**: In-place `mma.sync.aligned.m16n8k8` over Marlin-repacked NVFP4 weights; `M=1` fused single-kernel `Router+TopK+SharedGateUp` (0-ULP), `M=2..4` 1-barrier SMEM Router, and `M=2..8` multi-stream Shared+MoE overlap with inline router grouping and fused add.
4. **0-ULP `FP16-NF12` Weight Compression + Coalesced Prefill Decoder (`nf12_sm75.cu`, `nf12_linear.py`)**: Bit-exact fixed 12-bit super-atoms + compact escape table (`0.43%–1.82%` escapes) feeding `M=1` GEMV and `mma.sync.m16n8k8` straight from registers (`711 GB/s` effective FP16 bandwidth on `lm_head`), paired with 4-warp coalesced 128B `uint4` SMEM prefill decoder (`446.3 GB/s`) and per-stream scratch isolation.
5. **Fused `qsa_prepare`, SM75 Split-K Tuning & PR #292 WMMA Decode (`qsa_prepare.py`, `qsa.py`, `ops/qsa.py`)**: Exact IEEE-754 RNE software FP32->FP8 E4M3FN (`0 / 65,536` mismatches) collapsing 150+ launches into 10 Triton kernels, plus `num_splits=16` for `3 <= base_programs <= 24` (4x lower FP32 partial HBM traffic) and padding-only `output.zero_()`.
6. **TP2 NVLink IPC Fused Comm Suite + Zero-Sync Async PLE (`sm75_ipc_ops.cu`, `sm75_async_ple.cu`, `ple_mmap_gather.cpp`)**: Single-kernel NVLink IPC fused `AllReduce + HC Combine + GroupedGemmaRMSNorm`, direct P2P 2D AllGather, 1-kernel TP2 `topk1`, 1-kernel DFlash2 scale-sync; GPU-enqueued pinned-memory PLE ring buffer with 262,144-slot lock-free cache and multi-miss prefetch for 32 GiB hosts.

---

## Acknowledgments, References & Licenses

This repository is licensed under Apache-2.0 and MIT (see [LICENSE](LICENSE) and `licenses/`), preserving all upstream copyright notices. Its implementation builds directly on or draws technical inspiration from the following projects, contributors, and methods:

### 1. Direct Upstream & Community Contributors
- **[`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)** (`weicj`): Direct upstream fork providing the Turing SM75 Docker runtime, `v0.3.5-post4` baseline patches, Qwen4 integration, and launch tooling.
- **[`vLLM`](https://github.com/vllm-project/vllm)** (`v0.34.0`): Base inference engine, scheduler, and model execution framework.
- **`@cghgoe`**: Upstream [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292) (SM75 WMMA QSA decode indexer and paged WMMA decode), [PR #293](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/293) (SM75 fused GDN fragment kernels), and [PR #290](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/290) (ModelOpt FP8 loading fix).
- **`@jemitoburt`**: Upstream [PR #286](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/286) (SM75 NVFP4 Marlin MoE FP16 overflow fix and RTX 2080 Ti validation).
- **`@Arondight`**: Upstream [PR #280](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/280) (upstream GHCR prebuilt SM75 image publishing workflow).

### 2. Models & Kernel Libraries
- **Alibaba Qwen Team**: Qwen4-35B-A3B architecture and [`QwenLM/FlashQLA`](https://github.com/QwenLM/FlashQLA).
- **RadixArk**: Quantized target checkpoint [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and block speculative draft model [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
- **[`FlashInfer`](https://github.com/flashinfer-ai/flashinfer)**: Attention and communication stack; the lock-free in-band `+0.0 -> -0.0` sentinel used in our TP2 NVLink IPC fused kernels follows FlashInfer's PCIe IPC synchronization pattern.
- **[`weicj/FlashQLA-SM70-SM75`](https://github.com/weicj/FlashQLA-SM70-SM75)**: SM70/SM75 adaptation for Qwen GDN prefill kernels.
- **[`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention)** (MIT license, see `licenses/flash-linear-attention-LICENSE`): Base Triton Gated DeltaNet implementation.
- **Marlin / Humming / CUTLASS / Triton**: Our native SM75 NVFP4 MoE kernels consume Marlin-repacked NVFP4 weights and `S0E5M3` scales in-place; upstream sync retains Humming NVFP4 compatibility.

### 3. Method References
- **Lossless Floating-Point Weight Compression (DFloat11 / NeuZip / ZipServ)**: Our 0-ULP fixed-width 12-bit format `FP16-NF12` (fixed 12-bit super-atoms plus compact escape table) was inspired by exponent-entropy lossless weight compression work and tailored for branchless register-to-MMA feeding on Turing SM75 after ablating variable-length bitstream designs (ZipServ-style).
- **Block & Suffix Speculative Decoding**: Built on DFlash2 block drafting, with an opt-in zero-sync GPU suffix-blend toggle inspired by suffix-matching speculative decoding.
