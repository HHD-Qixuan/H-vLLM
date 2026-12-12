# H-vLLM

[中文](README.md) | [Changelog](CHANGELOG.md) | [Technical Deep Dive](docs/qwen4-2x2080ti-tp2-optimization.md)

H-vLLM is a strictly lossless local multi-GPU LLM inference distribution. Current release: **`v0.3.5-post4-opt5`** (built atop [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive) `v0.3.5-post4` and [vLLM](https://github.com/vllm-project/vllm) `v0.34.0`).

**Core principle: output quality comes first; no lossy acceleration shortcuts.**
- Loads original upstream checkpoints directly with zero extra lossy quantization, zero `--use_fast_math`, and strict IEEE-754 + FP32 accumulation across all 12 CUDA extensions.
- Exact target-distribution preservation across greedy, temperature, `top_k`, `top_p`, and penalty samplers, verified with 20-prompt KL audits, multimodal/66K functional tests, and paired public benchmarks.
- **Validated scope**: currently tested end-to-end on `2x RTX 2080 Ti 22GB` (SM75 / NVLink / TP2) with `Qwen4-35B-A3B-NVFP4` (plus optional `DFlash2`). Built with multi-arch fatbins (`7.5;8.6;8.9`), dynamic SM grids, and automatic P2P/capability fallback to support expansion to RTX 30/40/50 GPUs and additional models.

---

## Benchmarks vs Upstream `vLLM v0.3.5-post4`

Same host: `2x RTX 2080 Ti 22GB` (NVLink, TP2, `250 W` power limit), `AMD EPYC 7302`, `31.17 GiB` RAM, FP8 KV, PLE PageCache warmed.

### 1. Pure No-Draft Decode (`C=1` and `B=4` Concurrency)

| Workload | Upstream `v0.3.5-post4` (PP / TG / Lat) | H-vLLM `opt5` (PP / TG / Lat) | Speedup |
| --- | ---: | ---: | ---: |
| Short 256 / 512 | `-` / `88.97 tok/s` (`11.24 ms`) | `-` / **`180.29 tok/s`** (`5.55 ms`) | **2.03x** |
| Synth 4K / 512 | `6123.6` / `86.59 tok/s` (`11.55 ms`) | `6335.9` / **`177.61 tok/s`** (`5.63 ms`) | **2.05x** |
| Code 4K / 512 | `3064.6` / `86.09 tok/s` (`11.62 ms`) | `5569.0` / **`176.18 tok/s`** (`5.68 ms`) | **2.05x** |
| Code 32K / 512 | `5239.9` / `85.22 tok/s` (`11.73 ms`) | `5733.9` / **`173.63 tok/s`** (`5.76 ms`) | **2.04x** |
| Chinese 4K / 512 | `5744.1` / `86.06 tok/s` (`11.62 ms`) | `5633.9` / **`175.80 tok/s`** (`5.69 ms`) | **2.04x** |
| Concurrent `B=4` 4K / 256 | `216.48 tok/s` | **`360.83 tok/s`** (pure decode **`490.70`**) | **1.67x** |

### 2. DFlash2 Speculative Decode (`K=7`, `C=1` + 4K `B=4` Concurrency)

| Workload | Upstream `v0.3.5-post4` (PP / TG / Step) | H-vLLM `opt5` (PP / TG / Step) | Speedup |
| --- | ---: | ---: | ---: |
| Synth 4K / 128 | `6247.3` / `414.19 tok/s` (`19.16 ms`) | `6398.2` / **`757.78 tok/s`** (`10.47 ms`) | **1.83x** |
| Synth 32K / 512 | `5450.5` / `414.08 tok/s` (`19.28 ms`) | `5911.5` / **`768.15 tok/s`** (`10.39 ms`) | **1.86x** |
| Code 4K / 512 | `5550.0` / `226.93 tok/s` (`19.41 ms`) | `5726.2` / **`464.42 tok/s`** (`10.48 ms`) | **2.05x** |
| Code 32K / 512 | `5326.8` / `228.68 tok/s` (`19.77 ms`) | `5824.0` / **`447.18 tok/s`** (`10.48 ms`) | **1.96x** |
| Chinese 4K / 512 | `5759.3` / `144.66 tok/s` (`19.20 ms`) | `5806.6` / **`248.24–287.07 tok/s`** (`9.85 ms`) | **1.72x–1.98x** |
| Code Edit / JSON 512 | `-` | **`735.37`** / **`741.45 tok/s`** (`10.14–10.69 ms`) | - |
| Concurrent `B=4` 4K / 256 | `5360.3` / `264.27 tok/s` (`67.1 ms`) | `5801.0` / **`576.33 tok/s`** (pure **`1031.46`**, `p50 19.08 ms`) | **2.18x** |

### 3. DFlash2 `C=4` Multi-Temperature Concurrency (512 tok/req, 250 W)

Both static 4-request batch aggregate (`agg_tg`) and full-concurrency steady-state (`4*req_tg`) are reported:

| Config & Task (`C=4`) | Step Latency | Batch `agg_tg` | Steady `4*req_tg` | `C=4/C=1` |
| --- | ---: | ---: | ---: | ---: |
| `T=0` JSON | `18.64 ms` | **`1504.2 tok/s`** | **`1662.4 tok/s`** | `1.96x` |
| `T=0` Code Edit | `20.68 ms` | **`1099.3 tok/s`** | **`1398.4 tok/s`** | `1.79x` |
| `T=0` Code | `19.48 ms` | **`805.9 tok/s`** | **`986.8 tok/s`** | `1.64x` |
| `T=0` Chinese | `18.33 ms` | **`578.2 tok/s`** | **`677.6 tok/s`** | `2.19x` |
| `T=0.7, top_k=20, top_p=0.95` JSON | `19.42 ms` | **`1430.4 tok/s`** | **`1589.2 tok/s`** | `2.01x` |
| `T=0.7, top_k=20, top_p=0.95` Code Edit | `20.88 ms` | **`1015.9 tok/s`** | **`1288.0 tok/s`** | `1.70x` |
| `T=0.7, top_k=20, top_p=0.95` Code | `20.09 ms` | **`728.5 tok/s`** | **`887.2 tok/s`** | `2.14x` |
| `T=0.7, top_k=20, top_p=0.95` Chinese | `18.42 ms` | **`526.3 tok/s`** | **`607.6 tok/s`** | `1.99x` |
| `T=1.0, top_k=20, top_p=0.95` JSON | `19.39 ms` | **`1418.7 tok/s`** | **`1585.6 tok/s`** | `1.94x` |
| `T=1.0, top_k=20, top_p=0.95` Code Edit | `21.16 ms` | **`1044.6 tok/s`** | **`1320.0 tok/s`** | `2.07x` |
| `T=1.0, top_k=20, top_p=0.95` Code | `19.63 ms` | **`672.2 tok/s`** | **`818.8 tok/s`** | `1.92x` |
| `T=1.0, top_k=20, top_p=0.95` Chinese | `18.72 ms` | **`547.8 tok/s`** | **`638.8 tok/s`** | `1.97x` |

### 4. Quality & Functional Verification

- **20-prompt KL audit**: self-repeat short `step0` mean KL `0.000e+00`, decode median KL `5.41e-5`, top-1 agreement `98.93%` (`277/280`); vs unmodified upstream `v0.3.5-post4` decode median KL `5.27e-4`, top-1 agreement `97.31%` (`253/260`, matching upstream's own `B=2 vs B=1` variance `97.32%`).
- **SuperGPQA (13 disciplines)**: paired no-draft `148/260 (56.92%)` vs upstream `142/260 (54.62%)` (McNemar `p=0.4296`); deterministic W2 + DFlash2 `74/130` greedy and `78/130` sampling spec.
- **Functional**: multimodal PNG vision, Thinking mode, Tool-Calling, 66,752-token Needle-in-a-Haystack (`12.47 s`), and `C=1/C=4` penalty/temperature samplers all PASS.

---

## Lossless Optimization Map

![H-vLLM Five-Axis Lossless Optimization Map](docs/assets/optimization-map.svg)

---

## One-Click Deployment (Best Performance Preset, 2x RTX 2080 Ti 22GB)

### Prerequisites

- Two 22GB RTX 2080 Ti GPUs (NVLink recommended; automatic fallback on non-P2P rigs), Linux, CUDA 13.0-compatible driver, Docker (Buildx), NVIDIA Container Toolkit, Python 3.
- Host RAM `>= 32 GiB` (`auto` selects SSD async mmap + PageCache warming below 56 GiB, RAM placement at 64 GiB+); `>= 55 GB` free NVMe space.

### 1. Download Original Weights

- Target model (~44 GB): [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
- Draft model (~790 MB, optional): [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

### 2. Build Single-Layer Overlay Image

Builds all 12 native extensions atop the upstream GHCR image (defaults to `7.5;8.6;8.9`; pass `--build-arg TORCH_CUDA_ARCH_LIST=7.5` for a faster 2080 Ti-only build):

```bash
git clone -b 0.3.x https://github.com/HHD-Qixuan/H-vLLM.git
cd H-vLLM

docker build --platform linux/amd64 \
  -f docker/sm75/Dockerfile.qwen4-tp2-overlay \
  -t h-vllm:v0.3.5-post4-opt5 .
```

### 3. Configure Paths, Launch, and Benchmark

`tools/qwen4_2x2080ti_opt.env.example` ships with the verified best-performance preset:

```bash
cp tools/qwen4_2x2080ti_opt.env.example qwen4_2x2080ti.env
# Edit MODEL_DIR, DRAFT_DIR, CACHE_DIR, and GPU_DEVICES in qwen4_2x2080ti.env

./tools/serve_qwen4_2x2080ti.sh start qwen4_2x2080ti.env
./tools/serve_qwen4_2x2080ti.sh health qwen4_2x2080ti.env
python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite quick
./tools/serve_qwen4_2x2080ti.sh stop qwen4_2x2080ti.env
```

Key runtime toggles (no rebuild needed): `SPEC_METHOD=none` (pure 180 tok/s no-draft), `VLLM_DFLASH2_PRUNED_VOCAB_MODE=off` (non-CJK languages), `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0` (non-NVLink/P2P), and per-kernel switches `VLLM_HVLLM_*`.

---

## Roadmap

1. **RTX 2080 Ti Prefill optimization**: long-context chunked prefill and QSA indexer tuning.
2. **FP8 quantization & FP16 KV Cache**: extend support to FP8 checkpoints and higher-precision FP16 KV workloads, including lossless KV compression (e.g., LoomKV) and weight entropy coding (ZipServ / DFloat11) where beneficial.
3. **RTX 30-series (Ampere SM86) & 40/50-series GPUs**: hardware tuning (such as SM86 `cp.async`) atop the existing `7.5;8.6;8.9` multi-arch base.
4. **Upcoming Qwen4 & additional model families**: reuse the pluggable lossless kernels and capability layer across new Qwen4 releases and other MoE / hybrid linear-attention models.
5. **On-policy draft fine-tuning & higher concurrency (`C >= 8` / EP)**: improve Chinese and open-domain acceptance length and scale multi-GPU MoE concurrency.

---

## Acknowledgments, Reference Projects & Papers

Licensed under Apache-2.0 and MIT (see [LICENSE](LICENSE) and `licenses/`), preserving all upstream notices.

- **Upstream & Community**: [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive) (`weicj`, `@cghgoe`, `@jemitoburt`, `@Arondight`), [`vLLM`](https://github.com/vllm-project/vllm), Alibaba Qwen ([`QwenLM/FlashQLA`](https://github.com/QwenLM/FlashQLA)), RadixArk (`Qwen4-35B-A3B-NVFP4` / `Dflash2`), [`FlashInfer`](https://github.com/flashinfer-ai/flashinfer), [`weicj/FlashQLA-SM70-SM75`](https://github.com/weicj/FlashQLA-SM70-SM75), [`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention), Marlin / Humming / CUTLASS / Triton, [`fastllm`](https://github.com/ztxz16/fastllm), [`Strata`](https://github.com/alesha-pro/Strata), [`ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp).
- **Papers**: PagedAttention ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180)), FlashInfer ([arXiv:2501.01005](https://arxiv.org/abs/2501.01005)), MARLIN ([arXiv:2408.11743](https://arxiv.org/abs/2408.11743)), DFloat11 ([arXiv:2504.11651](https://arxiv.org/abs/2504.11651)), NeuZip ([arXiv:2410.20650](https://arxiv.org/abs/2410.20650)), ZipServ ([arXiv:2603.17435](https://arxiv.org/abs/2603.17435)), Speculative Decoding ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192)), DFlash ([arXiv:2602.06036](https://arxiv.org/abs/2602.06036)), Gated Delta Networks ([arXiv:2412.06464](https://arxiv.org/abs/2412.06464)), Hyper-Connections ([arXiv:2409.19606](https://arxiv.org/abs/2409.19606)), A\* Sampling ([arXiv:1411.0030](https://arxiv.org/abs/1411.0030)), Min-p ([arXiv:2407.01082](https://arxiv.org/abs/2407.01082)), SuperGPQA ([arXiv:2502.14739](https://arxiv.org/abs/2502.14739)).
