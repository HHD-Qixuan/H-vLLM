# hhd_vllm (Strictly Lossless Extreme Inference Edition)

[简体中文（默认首页）](README.md) | [Detailed Technical Notes, KL Audit & SuperGPQA Eval](docs/qwen4-2x2080ti-tp2-optimization.md) | [Changelog](CHANGELOG.md)

**hhd_vllm** focuses on pushing local GPU inference to the hardware limit through reusable, **strictly lossless low-level acceleration methods** (0-ULP weight compression, exact branch-and-bound sampling, single-kernel fused operators, and zero-sync IPC) without degrading output quality or accuracy.

- **Current Validated Scope (Important)**: Currently, end-to-end adaptation and benchmarking have **only been completed on `2x RTX 2080 Ti 22GB` (SM75 / NVLink / TP2) with `Qwen4-35B-A3B-NVFP4` (plus optional `DFlash2` drafting)**; other GPUs (such as RTX 30/40/50 series) and other models are **not yet adapted or benchmarked**. All custom kernels are gated by SM75 capability checks and safely fall back to upstream paths on non-Turing GPUs. Expanding these lossless methods to RTX 30-series (Ampere) and additional models is planned, and community contributions are welcome.
- **Foundation & Compliance**: Deeply customized on top of [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive) (synced to `v0.3.5-post4`) and [vLLM](https://github.com/vllm-project/vllm) (`v0.34.0`). Consumes official unmodified checkpoints directly (online 0-ULP compression at load time, no custom weight format). All 11 native extensions compile with strictly ZERO `--use_fast_math` (exact IEEE-754 + FP32 accumulation), preserving all upstream licenses and academic citations.

Current release: **`v0.3.5-post4-opt4`** (single-layer clean build on upstream `v0.3.5-post4`).

## Benchmarks: Upstream `v0.3.5-post4` vs Latest `v0.3.5-post4-opt4`

Identical host and hardware: `2x RTX 2080 Ti 22GB` (SM75, NVLink NV2, TP2, `250 W` power limit), `AMD EPYC 7302`, `31.17 GiB` RAM, FP8 KV. Upstream baseline is unmodified `weicj/vLLM-2080Ti-Definitive v0.3.5-post4` using upstream `2x2080Ti 4x262K` defaults with identical PLE PageCache warming.

### 1. Pure Target Decode without Draft (`T=1`, `SPEC_METHOD=none`)

| Workload | Upstream `v0.3.5-post4` (PP / TG / Latency) | Latest `v0.3.5-post4-opt4` (PP / TG / Latency) | Decode Gain |
| --- | ---: | ---: | ---: |
| Short (256 / 512) | `-` / `88.97 tok/s` (`11.24 ms`) | `-` / `179.96 tok/s` (`5.56 ms`) | `+102.3%` |
| Synthetic 4K / 512 | `6123.6` / `86.59 tok/s` (`11.55 ms`) | `6169.9` / `177.28 tok/s` (`5.64 ms`) | `+104.7%` |
| Real Coding 4K / 512 | `3064.6` * / `86.09 tok/s` (`11.62 ms`) | `5736.7` / `175.81 tok/s` (`5.69 ms`) | `+104.2%` |
| Real Coding 32K / 512 | `5239.9` / `85.22 tok/s` (`11.73 ms`) | `5777.2` / `173.72 tok/s` (`5.76 ms`) | `+103.8%` |
| Chinese Tech 4K / 512 | `5744.1` / `86.06 tok/s` (`11.62 ms`) | `5821.2` / `175.30 tok/s` (`5.70 ms`) | `+103.7%` |

`*` Upstream default `MAX_BATCHED_TOKENS=4096` split the 4,119-token coding prompt into 2 chunks plus cold chat-4K Triton JIT.

- **Consistent 8-Sampler Matrix (`T=1` no-draft, 256 tok)**: **`162.85 – 177.89 tok/s`** across all common samplers (`T=0` greedy `177.60`, `T=0.7` pure `177.89`, `min_p=0.05` `176.71`, all penalties `171.33`, `top_p=0.95 + top_k=20` `163.39`, unseeded `163.41`, `presence=1.5 + top_k=20` `163.07`, `top_p=0.95` `162.85 tok/s`).

### 2. DFlash2 Speculative Decoding (`K=7`)

| Workload | Upstream `v0.3.5-post4` (PP / TG / Step) | Latest `v0.3.5-post4-opt4` (PP / TG / Step) | Decode Gain |
| --- | ---: | ---: | ---: |
| Synthetic 4K in / 128 out | `6247.3` / `414.19 tok/s` (`19.16 ms`) | `6229.6` / `662.55 tok/s` (`11.98 ms`, `AL=8.00`) | `+60.0%` |
| Synthetic 32K in / 512 out | `5450.5` / `414.08 tok/s` (`19.28 ms`) | `5944.7` / `671.08 tok/s` (`11.90 ms`, `AL=8.00`) | `+62.1%` |
| Real Coding 4K in / 512 out | `5550.0` / `226.93 tok/s` (`19.41 ms`) | `5553.2` / `383.27 tok/s` (`12.35 ms`, `AL=4.80`) | `+68.9%` |
| Real Coding 32K in / 512 out | `5326.8` / `228.68 tok/s` (`19.77 ms`) | `5835.5` / `365.18 tok/s` (`12.27 ms`, `AL=4.52`) | `+59.7%` |
| Chinese Tech 4K in / 512 out | `5759.3` / `144.66 tok/s` (`19.20 ms`) | `5617.5` / `219.72 tok/s` (`12.11 ms`, `AL=2.67`) | `+51.9%` |

### 3. Quality & Lossless Verification (KL Audit + SuperGPQA + Full Functional)

- **20-Prompt No-Prefix-Cache KL Audit (vs unmodified upstream `v0.3.5-post4`)**:
  - Current `C=1` vs upstream `C=1`: decode median KL `6.83e-4`, all-step median KL `7.96e-4`, top-1 token agreement **`98.21%` (`274/279`)**, exact 16-token prompt match **`15/20`** (`kl_code` step-0 `1.96e-6` and `kl_zh` both 16/16 exact).
  - Reference jitter of unmodified upstream itself: `C=1` self-repeat yields `14/20` exact / `97.76%` top-1; upstream `B=2` vs `C=1` yields `13/20` exact / `97.32%` top-1 / `1.00e-3` median KL. Divergence vs upstream is lower than upstream's own batch-to-batch FP16 jitter.
- **Public Frontier Benchmark — SuperGPQA Paired Eval (130 stratified questions across all 13 graduate disciplines x greedy & filtered sampling = 260 runs, single-stream no-draft `C=1`)**:
  - **Greedy (`T=0.0`)**: Upstream `70/130` (`53.85%`, `408.1 s`) vs Current **`77/130` (`59.23%`, `238.0 s`)** (McNemar `p=0.1671`, `1.71x` faster).
  - **Filtered sampling (`T=0.6, top_p=0.95, top_k=20, min_p=0.05, presence_penalty=0.5, seed=42`)**: Upstream `72/130` (`55.38%`, `439.3 s`) vs Current **`71/130` (`54.62%`, `199.1 s`)** (McNemar `p=1.0000`, `2.21x` faster).
  - **Combined (260 runs)**: Current **`148/260` (`56.92%`, `437.1 s`)** vs Upstream `142/260` (`54.62%`, `847.4 s`), no statistically significant degradation (`p=0.4296`), `1.94x` end-to-end speedup. Disclosure: Current hit the 2048-token cap on 1 question per group (1 still correct, 1 wrong); upstream had 0 truncations.
- **Functional Acceptance**: Multimodal PNG (`0.24 s`), Thinking (`reasoning-parser qwen4`), Tool Calling (`tool-call-parser qwen4`), and true >64K needle retrieval (`66,752` prompt tokens, `12.34 s` no-draft / `12.10 s` DFlash2) all PASS.
- **VRAM / KV Tradeoff**: Due to `MAX_BATCHED_TOKENS=8192`, 4-bit Exact LMHead index buffers, per-stream NF12 prefill scratch, and async PLE buffers, measured available KV cache is `T=1: 6.47 GiB / 1,082,768 tokens` (`4.13x` at 262K) and `T=8: 5.32 GiB / 687,328 tokens` (`2.62x` at 262K), compared with upstream `4096`-chunk defaults (`7.48 GiB / 1,251,832` and `6.40 GiB / 841,791`).

## Current Scope & Pending Optimizations

- **Current Focus**: Single-stream **decode** strictly lossless acceleration for `Qwen4-35B-A3B` (`T=1` pure target decode and `T=8` DFlash2, across all standard samplers).
- **Planned / Not Yet Optimized**:
  1. **Draft & Multi-Token Optimization**: Dedicated draft acceptance and multi-token decoding optimization for Chinese and coding workloads.
  2. **Prefill Optimization**: Dedicated prefill kernel optimization (currently matching or modestly improving on upstream).
  3. **Multi-Concurrency Optimization**: High-concurrency batching and scheduling (concurrent rows are omitted from main tables until specifically optimized).
  4. **More GPU Architectures & Models**: Extending the validated lossless methods (`NF12`, `Exact MIPS`, fused IPC/kernels) to RTX 30-series (Ampere), additional GPUs, newer Qwen4 releases, and other models while keeping strict quality guarantees.

## Release History

- **`v0.3.5-post4-opt4` (Latest)**: Clean single-layer source consolidation (7 layers collapsed into 1 unified patch + 11 zero-`--use_fast_math` extensions; removed 2 dead `.so` extensions and restored upstream NVFP4 KV support in `qsa.py`); added zero-sync exact sampler `sm75_exact_lmhead.cu` (INT8 Tensor Core 4-bit MIPS pruning + 68-CTA 256-bin exact boundary sampling), 68-CTA 8-warp single-kernel `M=1` HC-TP2 (`sm75_hc_fused.cu`), single-kernel `M=1` NVFP4 MoE + SharedDown + 16B NVLink prepush, GDN `conv1d+decode+GatedRMSNorm` fusion, exact QSA Top-512 fusion (`sm75_qsa_topk.cu`), and 5-in-1 non-graph PLE prep kernel. Reached **`179.96 tok/s`** (`5.56 ms`) pure `T=1` and **`671.08 tok/s`** (`S32K`) / `383.27` (`C4K`) / `219.72` (`zh_4k`) on DFlash2, verified with 20-prompt KL audit and 13-discipline SuperGPQA.
- **`v0.3.5-post4-opt3`**: TP2 pipelined-overlap NF12 HyperConnection, zero-spill SM75 CUDA GDN decode, `M=1` Router+SharedGateUp fusion, `M=2..8` Shared+MoE overlap, QSA `16-split` tuning (`T=1` `151.21 tok/s`, `T=8 S32K` `646.28 tok/s`).
- **`v0.3.5-post4-opt2`**: Synced upstream `v0.3.5-post4`; integrated 0-ULP `FP16-NF12` compression, native SM75 NVFP4 MoE, fused `qsa_prepare`, TP2 NVLink IPC fused ops, and zero-sync async PLE (`T=1` `139.54 tok/s`, `T=8 S32K` `617.07 tok/s`).
- **`v0.3.5-post1-opt1`**: Initial baseline (PR #292 WMMA QSA, PLE mmap gather + hot-row cache, TP2 GDN tuning, DFlash2 `147k` pruned draft head).

---

## Quick Start (2x RTX 2080 Ti 22GB)

Requirements: **2x RTX 2080 Ti 22GB** (11GB 2080 Ti cannot fit 35B weights), `>= 32 GiB` host RAM, `>= 55 GB` NVMe SSD, Linux with CUDA 13.0-compatible NVIDIA driver, Docker + Buildx + NVIDIA Container Toolkit, Python 3.

Download official weights:
- Target (`~44 GB`): `RadixArk/Qwen4-35B-A3B-NVFP4`
- Draft (`~790 MB`, optional for pure target mode): `RadixArk/Qwen4-35B-A3B-Dflash2`

```bash
git clone -b 0.3.x https://github.com/HHD-Qixuan/hhd_vllm.git
cd hhd_vllm

# 1. Build ~2-min single-layer overlay directly on upstream v0.3.5-post4
docker build --platform linux/amd64 \
  -f docker/sm75/Dockerfile.qwen4-tp2-overlay \
  -t hhd_vllm:v0.3.5-post4-opt4 .

# 2. Edit MODEL_DIR, DRAFT_DIR, CACHE_DIR, GPU_DEVICES and start
cp tools/qwen4_2x2080ti_opt.env.example qwen4_2x2080ti.env
./tools/serve_qwen4_2x2080ti.sh start qwen4_2x2080ti.env

# 3. Zero-dependency Python 3 benchmark (smoke | quick | full)
python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite quick
```

---

## Technical Highlights (All Strictly Lossless)

1. **0-ULP Bit-Exact `FP16-NF12` Weight Compression (`nf12_sm75.cu`, `nf12_linear.py`)**: Online load-time compression of official FP16 dense weights into fixed 12-bit super-atoms + compact escape table (`0.43%–1.82%` escapes, bit-exact reversible), feeding `M=1` GEMV and `mma.sync.m16n8k8` directly from registers alongside a 128B `uint4` coalesced prefill decoder.
2. **Zero-Sync General Exact `lm_head` Sampler (`sm75_exact_lmhead.cu`, `sm75_exact_lmhead.py`, `model_runner.py`)**: 4-bit INT8 Tensor Core Cauchy-Schwarz upper-bound MIPS pruning (greedy, `T>0` Gumbel-Max, `min_p>0`) paired with a 68-CTA 256-bin parallel boundary-bucket exact sampler (`top_k`, `top_p`, penalties), eliminating `T>0` sampling regressions with zero accuracy loss.
3. **Single-Kernel 68-CTA 8-Warp Fused HC-TP2 & MoE+SharedDown (`sm75_hc_fused.cu`, `sm75_nvfp4_moe.cu`, `sm75_ipc_ops.cu`)**: Collapses `Combine+RMSNorm+HC_Down+HC_Up` into 1 kernel with dedicated 5 KB IPC slots and 16B `uint4` NVLink writes; fuses `M=1` NVFP4 MoE + SharedDown + NVLink prepush, reducing per-step GPU launches from 584 to 378.
4. **SM75 Fused GDN+Conv1d, Exact QSA Top-512 & 5-in-1 PLE Prep (`sm75_gdn_decode.cu`, `sm75_qsa_topk.cu`, `sm75_async_ple.cu`, `ple_mmap_gather.cpp`)**: Single-kernel `conv1d + GDN decode + GatedRMSNorm`, exact fused QSA Top-512 indexer, and 5-in-1 `prepare_and_trigger` eliminating non-graph GPU bubbles while feeding a zero-sync pinned-memory async PLE worker (262,144-slot lock-free cache).

---

## Acknowledgments, Upstream Projects, Papers & Licenses

This repository is licensed under Apache-2.0 and MIT (see [LICENSE](LICENSE) and `licenses/`), preserving all upstream copyright notices. It builds directly upon the following open-source projects, contributors, and academic publications:

### 1. Direct Upstream & Community Contributors

- **[`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive)** (`weicj`): Direct upstream fork providing the Turing SM75 Docker runtime, `v0.3.5-post4` baseline patches, Qwen4 integration, and launch tooling.
- **[`vLLM`](https://github.com/vllm-project/vllm)** (`v0.34.0`): Base inference engine, scheduler, PagedAttention KV manager, and model execution framework.
- **`@cghgoe`**: Upstream [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292) (SM75 WMMA QSA decode indexer and paged WMMA decode), [PR #293](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/293) (SM75 fused GDN fragment kernels), and [PR #290](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/290) (ModelOpt FP8 loading fix).
- **`@jemitoburt`**: Upstream [PR #286](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/286) (SM75 NVFP4 Marlin MoE FP16 overflow fix and RTX 2080 Ti validation).
- **`@Arondight`**: Upstream [PR #280](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/280) (upstream GHCR prebuilt SM75 image publishing workflow).

### 2. Models, Checkpoints & Kernel Libraries

- **Alibaba Qwen Team**: Qwen4-35B-A3B architecture and [`QwenLM/FlashQLA`](https://github.com/QwenLM/FlashQLA).
- **RadixArk**: Quantized target checkpoint [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) and block speculative draft model [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
- **[`FlashInfer`](https://github.com/flashinfer-ai/flashinfer)**: Attention and communication stack; the lock-free in-band `+0.0 -> -0.0` sentinel used in TP2 NVLink IPC fused kernels follows FlashInfer's PCIe IPC design.
- **[`weicj/FlashQLA-SM70-SM75`](https://github.com/weicj/FlashQLA-SM70-SM75)**: SM70/SM75 adaptation for Qwen GDN prefill kernels.
- **[`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention)** (MIT license, see `licenses/flash-linear-attention-LICENSE`): Base Triton Gated DeltaNet implementation.
- **Marlin / Humming / CUTLASS / Triton**: Native SM75 NVFP4 MoE kernels consume Marlin-repacked NVFP4 weights and `S0E5M3` scales in-place; upstream Humming NVFP4 compatibility is preserved.

### 3. Academic Papers & Citations

- **Inference Systems & Attention Engine**:
  - Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM). 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180).
  - Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, Luis Ceze. *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*. 2025. [arXiv:2501.01005](https://arxiv.org/abs/2501.01005).
- **Low-Bit Mixed-Precision GEMM (Marlin)**:
  - Elias Frantar, Roberto L. Castro, Jiale Chen, Torsten Hoefler, Dan Alistarh. *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*. 2024. [arXiv:2408.11743](https://arxiv.org/abs/2408.11743).
- **Lossless Floating-Point Weight Compression (inspiring `FP16-NF12` and variable-length comparisons)**:
  - Tianyi Zhang, Mohsen Hariri, Shaochen Zhong, Vipin Chaudhary, Yang Sui, Xia Hu, Anshumali Shrivastava. *70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float* (DFloat11). 2025. [arXiv:2504.11651](https://arxiv.org/abs/2504.11651).
  - Yongchang Hao, Yanshuai Cao, Lili Mou. *NeuZip: Memory-Efficient Training and Inference with Dynamic Compression of Neural Networks*. 2024. [arXiv:2410.20650](https://arxiv.org/abs/2410.20650).
  - Ruibo Fan, Xiangrui Yu, Xinglin Pan, Zeyu Li, Weile Luo, Qiang Wang, Wei Wang, Xiaowen Chu. *ZipServ: Fast and Memory-Efficient LLM Inference with Hardware-Aware Lossless Compression*. 2026. [arXiv:2603.17435](https://arxiv.org/abs/2603.17435).
- **Speculative Decoding & Block Diffusion Drafting (DFlash / DFlash2)**:
  - Yaniv Leviathan, Matan Kalman, Yossi Matias. *Fast Inference from Transformers via Speculative Decoding*. 2022. [arXiv:2211.17192](https://arxiv.org/abs/2211.17192).
  - Jian Chen, Yesheng Liang, Zhijian Liu. *DFlash: Block Diffusion for Flash Speculative Decoding*. 2026. [arXiv:2602.06036](https://arxiv.org/abs/2602.06036).
- **Qwen4 Core Architecture (Gated DeltaNet & Hyper-Connections)**:
  - Songlin Yang, Ali Hatamizadeh, Jan Kautz. *Gated Delta Networks: Improving Mamba2 with Delta Rule*. 2024. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464).
  - Defa Zhu, Hongzhi Huang, Zi-Hao Huang, Yutao Zeng, Yun-Yao Mao, Banggu Wu, Qi-Yang Min, Xun Zhou. *Hyper-Connections*. 2024. [arXiv:2409.19606](https://arxiv.org/abs/2409.19606).
- **Exact Stochastic & Truncation Sampling (foundation of `sm75_exact_lmhead`)**:
  - Chris J. Maddison, Daniel Tarlow, Tom Minka. *A\* Sampling* (Gumbel-Max exact sampling). 2014. [arXiv:1411.0030](https://arxiv.org/abs/1411.0030).
  - Minh Nhat Nguyen, Andrew Baker, Clement Neo, Allen Roush, Andreas Kirsch, Ravid Shwartz-Ziv. *Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs*. 2024. [arXiv:2407.01082](https://arxiv.org/abs/2407.01082).
- **Public Evaluation Benchmark (Lossless Quality Verification)**:
  - M-A-P Team (Xinrun Du, Yifan Yao, Kaijing Ma, Bingli Wang, Tianyu Zheng, King Zhu, Minghao Liu, et al.). *SuperGPQA: Scaling LLM Evaluation across 285 Graduate Disciplines*. 2025. [arXiv:2502.14739](https://arxiv.org/abs/2502.14739).
