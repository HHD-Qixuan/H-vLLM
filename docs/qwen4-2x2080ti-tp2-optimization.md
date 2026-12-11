# hhd_vllm: Dual RTX 2080 Ti 22GB Strictly Lossless Qwen4 Technical Notes

English | [简体中文](qwen4-2x2080ti-tp2-optimization.zh-CN.md)

**hhd_vllm** currently validates **`Qwen4-35B-A3B-NVFP4` (with optional `DFlash2` drafting) and the Qwen4 family on `2x RTX 2080 Ti 22GB` (SM75 / NVLink / TP2)**, pushing speed to the physical limit using generalizable, strictly lossless methods without compromising precision or output quality (with planned expansion to RTX 30-series and additional models). Built on upstream [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive) (`v0.3.5-post4`) and [vLLM](https://github.com/vllm-project/vllm) (`v0.34.0`), integrating `@cghgoe`'s [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292). All 11 native extensions (10 CUDA + 1 C++/OpenMP) compile via `docker/sm75/qwen4/build-sm75.py` with strictly ZERO `--use_fast_math`, preserving exact IEEE-754 arithmetic and FP32 accumulation.

## 1. Hardware & Comparison Baseline

- Hardware: `2x RTX 2080 Ti 22GB` (SM75, NVLink NV2, TP2, `250 W` power limit locked, measured HBM peak `598.4 GB/s` per GPU), `AMD EPYC 7302 16-Core`, `31.17 GiB` RAM.
- Checkpoints: Official unmodified `RadixArk/Qwen4-35B-A3B-NVFP4` (including 19.1 GiB PLE table, no custom on-disk weight format) + `RadixArk/Qwen4-35B-A3B-Dflash2`, FP8 KV, DFlash2 `K=7`.
- Upstream baseline: Unmodified `weicj/vLLM-2080Ti-Definitive v0.3.5-post4` using upstream `2x2080Ti 4x262K` defaults with identical PLE PageCache warming.
- Latest build (`v0.3.5-post4-opt4`): Single-layer immutable overlay built via `docker/sm75/Dockerfile.qwen4-tp2-overlay`, using `MOE_BACKEND=marlin`, `NF12 all_dense + HC=1`, `Exact MIPS LMHead`, and all 11 lossless SM75 extensions. Current focus is single-stream decode; dedicated draft, prefill, and multi-concurrency optimizations remain planned.

## 2. Upstream `v0.3.5-post4` vs Latest `v0.3.5-post4-opt4` Benchmarks

### 2.1 Pure Target Decode without Draft (`T=1`, `SPEC_METHOD=none`)

| Workload | Upstream `v0.3.5-post4` (PP / TG / Latency) | Latest `v0.3.5-post4-opt4` (PP / TG / Latency) | Decode Gain |
| --- | ---: | ---: | ---: |
| Short (256 / 512) | `-` / `88.97` / `11.24 ms` | `-` / `179.96` / `5.56 ms` | `+102.3%` |
| Synthetic 4K / 512 | `6123.6` / `86.59` / `11.55 ms` | `6169.9` / `177.28` / `5.64 ms` | `+104.7%` |
| Real Coding 4K / 512 | `3064.6` * / `86.09` / `11.62 ms` | `5736.7` / `175.81` / `5.69 ms` | `+104.2%` |
| Real Coding 32K / 512 | `5239.9` / `85.22` / `11.73 ms` | `5777.2` / `173.72` / `5.76 ms` | `+103.8%` |
| Chinese Tech 4K / 512 | `5744.1` / `86.06` / `11.62 ms` | `5821.2` / `175.30` / `5.70 ms` | `+103.7%` |
| Available KV Pool | `7.48 GiB / 1,251,832 tokens` (`4.78x` @ 262K) | `6.47 GiB / 1,082,768 tokens` (`4.13x` @ 262K) | `-1.01 GiB` |

`*` Upstream default `MAX_BATCHED_TOKENS=4096` split the 4,119-token coding prompt into 2 chunks plus cold chat-4K Triton JIT.

8-sampler matrix (`T=1` no-draft, 256 tok): `T=0` greedy `177.60`, `T=0.7` pure `177.89`, `T=0.7 + min_p=0.05` `176.71`, `T=0.7 + all penalties` `171.33`, `T=0.7 + top_p=0.95 + top_k=20` `163.39`, `T=0.7` unseeded `163.41`, `T=0.7 + presence=1.5 + top_k=20` `163.07`, `T=0.7 + top_p=0.95` `162.85 tok/s`.

### 2.2 DFlash2 Speculative Decoding (`T=8`, `K=7`)

| Workload | Upstream `v0.3.5-post4` (PP / TG / Step / AL) | Latest `v0.3.5-post4-opt4` (PP / TG / Step / AL) | Decode Gain |
| --- | ---: | ---: | ---: |
| Synthetic 4K / 128 | `6247.3` / `414.19` / `19.16 ms` / `8.00` | `6229.6` / `662.55` / `11.98 ms` / `8.00` | `+60.0%` |
| Synthetic 32K / 512 | `5450.5` / `414.08` / `19.28 ms` / `8.00` | `5944.7` / `671.08` / `11.90 ms` / `8.00` | `+62.1%` |
| Real Coding 4K / 512 | `5550.0` / `226.93` / `19.41 ms` / `4.47` | `5553.2` / `383.27` / `12.35 ms` / `4.80` | `+68.9%` |
| Real Coding 32K / 512 | `5326.8` / `228.68` / `19.77 ms` / `4.52` | `5835.5` / `365.18` / `12.27 ms` / `4.52` | `+59.7%` |
| Chinese Tech 4K / 512 | `5759.3` / `144.66` / `19.20 ms` / `2.79` | `5617.5` / `219.72` / `12.11 ms` / `2.67` | `+51.9%` |
| Available KV Pool | `6.40 GiB / 841,791 tokens` (`3.21x` @ 262K) | `5.32 GiB / 687,328 tokens` (`2.62x` @ 262K) | `-1.08 GiB` |

### 2.3 20-Prompt No-Prefix-Cache KL Audit

With `ENABLE_PREFIX_CACHING=0` across 20 prompts (11 short `M<=32` + 9 long `M>64`, spanning English/Chinese/coding/math), top-20 logprob KL divergence:

| Comparison Pair | Decode Median KL | All-Step Median KL | All-Step Mean KL | Top-1 Agreement | Exact 16-Tok Prompts |
| --- | :---: | :---: | :---: | :---: | :---: |
| Upstream `C=1` self-repeat (run 2 vs run 1) | `2.46e-4` | `2.70e-4` | `6.62e-3` | `97.76%` (`262/268`) | `14/20` |
| Upstream `B=2` vs `C=1` | `1.00e-3` | `1.07e-3` | `8.74e-3` | `97.32%` (`254/261`) | `13/20` |
| Latest `C=1` self-repeat | `4.36e-5` | `4.13e-5` | `4.76e-3` | `98.55%` (`271/275`) | `16/20` |
| Latest `C=1` vs Upstream `C=1` | `6.83e-4` | `7.96e-4` | `9.76e-3` | `98.21%` (`274/279`) | `15/20` |

Root cause: unmodified upstream Marlin NVFP4 MoE split-K FP16 atomics exhibit inherent 1-ULP accumulation nondeterminism, which by itself triggers `1e-2` to `5e-1` routing-boundary flips across 40 layers x 256 experts (top-8). Latest vs upstream median KL stays below upstream's own `B=2` jitter, with `kl_code` (`step0_kl=1.96e-6`) and `kl_zh` both matching 16/16 exact.

### 2.4 Public Frontier Benchmark — SuperGPQA Paired Eval (All 13 Disciplines)

Stratified sample of 130 questions from `m-a-p/SuperGPQA` (10 per each of all 13 graduate disciplines, deterministic `seed=2026`, 10-way MCQ), run identically at `C=1` no-draft (`max_tokens=2048`) on unmodified upstream `v0.3.5-post4` vs latest `v0.3.5-post4-opt4`:

| Eval Group | Sampler | N | Upstream Score / Wall | Latest Score / Wall | Diff | Per-Item Agree | UpOnly / ClOnly | McNemar p |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `supergpqa` | `T=0.0` greedy (`C=1`) | 130 | `70/130` (`53.85%`) / `408.1 s` | `77/130` (`59.23%`) / `238.0 s` | `+5.38%` | `85.4%` | `6 / 13` | `0.1671` |
| `supergpqa_samp` | `T=0.6, top_p=0.95, top_k=20, min_p=0.05, pres=0.5, seed=42` | 130 | `72/130` (`55.38%`) / `439.3 s` | `71/130` (`54.62%`) / `199.1 s` | `-0.77%` | `83.8%` | `11 / 10` | `1.0000` |
| Combined | Greedy + Filtered | 260 | `142/260` (`54.62%`) / `847.4 s` | `148/260` (`56.92%`) / `437.1 s` | `+2.31%` | `84.6%` | `17 / 23` | `0.4296` |

Disclosure: Latest hit the 2048-token cap on 1 question per group (`supergpqa_ad740802c82c` Science still correct; `supergpqa_dc93ec82511d` Economics wrong), while upstream had 0 truncations.

Functional acceptance: Multimodal PNG PASS (`0.24 s`, `red and blue`), Thinking (`reasoning-parser qwen4`) PASS, Tool Calling (`tool-call-parser qwen4`) PASS, true >64K needle (`66,752` prompt tokens) PASS (`12.34 s` no-draft / `12.10 s` DFlash2).

### 2.5 Steady-State CUPTI Profile (`v0.3.5-post4-opt4`, Pure `T=1` No-Draft)

Per-step GPU kernel launches dropped from `584` to **`378`** (`-35.3%`); total GPU kernel time is **`5.513 ms`** vs **`5.56 ms`** unprofiled wall clock (exposed Python/host gap `< 0.10 ms`):

| Module | Calls / Step | Time (ms) | Notes |
| --- | ---: | ---: | --- |
| NF12 Dense Trunk GEMV (81L) | 81 | `2.198` | 0-ULP 12.18 b/w, ~455 GB/s effective |
| Single-Kernel Fused HC-TP2 + NVLink IPC | 82 | `1.110` | 68-CTA 8-warp 3-in-1 + dedicated 5 KB IPC slot |
| Single-Kernel Fused NVFP4 MoE + SharedDown | 40 | `0.948` | 288-CTA x 8-warp + 16B `uint4` NVLink prepush |
| Router + SharedGateUp | 40 | `0.397` | Single-kernel 0-ULP fused router + shared gate/up |
| Exact MIPS LMHead | 8 | `0.283` | 4-bit INT8 Tensor Core pruning + boundary-bucket sampler |
| GDN 30L (fused `conv1d` + `GatedRMSNorm`) | 30 | `0.270` | Zero-spill native SM75 CUDA recurrent kernel |
| QSA 10L (incl. exact Top-512 fusion) | 52 | `0.213` | WMMA decode + fused exact Top-512 indexer |
| Other (Norm/RoPE/5-in-1 PLE prep) | 45 | `0.094` | 5-in-1 PLE prep `112.3 us -> 5.5 us` |

## 3. Core Lossless Optimizations (11 Zero-`--use_fast_math` Native Extensions)

1. **Zero-Sync General Exact `lm_head` Sampler (`sm75_exact_lmhead.cu`, `sm75_exact_lmhead.py`, `model_runner.py`)**: Uses 4-bit row metadata and SM75 INT8 Tensor Core (`mma.sync.aligned.m8n8k16`) Cauchy-Schwarz upper bounds for lossless vocabulary pruning (greedy, `T>0` Gumbel-Max, `min_p>0`), paired with 4-row NF12 + 68-CTA 256-bin parallel boundary-bucket exact sampling (`top_k`, `top_p`, non-increasing penalties); `0/212` offline 2-GPU mismatches.
2. **Single-Kernel 68-CTA 8-Warp Fused `M=1` HC-TP2 (`sm75_hc_fused.cu`, `sm75_ipc_ops.cu`, `hyperconnection.py`)**: Merges `Combine+RMSNorm + HC_Down + HC_Up` into 1 kernel with dedicated 5 KB IPC slots, no `__threadfence`, and 16B `uint4` NVLink writes (`0-ULP`, `REG:62 STACK:0`, `-0.31 ms/tok`).
3. **Single-Kernel Fused `M=1` NVFP4 MoE + SharedDown + 16B Prepush (`sm75_nvfp4_moe.cu`, `moe_runner.py`)**: 288-CTA x 8-warp single kernel consuming Marlin NVFP4 weights in-place while fusing `SharedDown` and NVLink prepush, eliminating 40 launches/step (`M=2..8` retains multi-stream Shared+MoE overlap).
4. **0-ULP Bit-Exact `FP16-NF12` Weight Compression (`nf12_sm75.cu`, `nf12_linear.py`)**: Online load-time compression of official FP16 dense layers into fixed 12-bit super-atoms + compact escape table (`0.43%–1.82%` escapes, 100% bit-exact reversible), branchless register decode straight into GEMV and `mma.sync.m16n8k8`, plus a 128B `uint4` coalesced prefill decoder.
5. **Fused GDN+Conv1d, Exact QSA Top-512 & 5-in-1 PLE Prep (`sm75_gdn_decode.cu`, `sm75_qsa_topk.cu`, `sm75_async_ple.cu`, `ple_mmap_gather.cpp`)**: Fuses `causal_conv1d_update` into GDN decode (-30 launches/step); adds exact QSA Top-512 fusion (`sm75_qsa_topk_ext`); fuses 5 non-graph PLE prep steps into 1 `prepare_and_trigger` kernel (`200/200` bit-exact, `112.3 -> 5.5 us`); removes 2 dead extensions (`sm75_hc_v3_ext`, `sm75_router_gemm_ext`), removes legacy `--use_fast_math` on `qwen4_sm75_qsa_indexer`, and restores upstream NVFP4 KV support in `qsa.py`.

## 4. Reverted or Falsified Ablations

- **Sub-12-bit Weight Compression (`NF11-ideal` / `NF11-exact`)**: Breaks byte/4-byte alignment and `uint4` stride; real Qwen4 effective bandwidth dropped from `502.8` to `390.7–436.6 GB/s` (`+46.6` to `+236.5 us` slower); reverted.
- **NF12 16-Row Super-Atom GEMV (`simt16_w2` / `mma16_w4`)**: Faster on synthetic 0%-escape weights but regressed `+0.03 ms` end-to-end under real ~2% escape rates due to warp divergence; reverted.
- **GDN 1-Wave 64-CTA (`RPW=8, NW=4`) & QSA `M=1` `splits=16`**: GDN climbed to 86 regs with no net gain; lowering QSA `splits` regressed long-context decode by `+0.102 ms`; both reverted.
- **GPU Suffix Drafting (`speculator.py`)**: `skip` broke CUDA Graph (`+1.30 ms/step`) and `blend` remained unused; `speculator.py` restored to 0-byte diff vs upstream.
- **Prefill `N/2` 2-Stream Overlap, ZipServ Variable-Length Bitstream, and Earlier Reverts**: `engram cpu_offload=true` (31 GiB RAM lockup), `VLLM_MARLIN_USE_ATOMIC_ADD=1`, `DRAFT_ATTN_BACKEND=FLASHINFER`, `MAX_BATCHED_TOKENS=16384`.

## 5. Academic Papers & Upstream Citations

See the complete upstream acknowledgments, open-source components, and arXiv paper references in [README.en.md](../README.en.md) (including vLLM `2309.06180`, FlashInfer `2501.01005`, MARLIN `2408.11743`, DFloat11 `2504.11651`, NeuZip `2410.20650`, ZipServ `2603.17435`, Speculative Decoding `2211.17192`, DFlash `2602.06036`, Gated Delta Networks `2412.06464`, Hyper-Connections `2409.19606`, A\* Sampling `1411.0030`, Min-p Sampling `2407.01082`, and SuperGPQA `2502.14739`).
