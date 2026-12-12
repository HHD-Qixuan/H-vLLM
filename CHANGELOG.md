# Changelog

This changelog tracks releases of H-vLLM separately from upstream vLLM and `weicj/vLLM-2080Ti-Definitive` releases.

## v0.3.5-post4-opt5 (H-vLLM · Multi-Arch Base + Full C=4 Concurrency Stack)

- Upgrades the build to multi-arch fatbins (`TORCH_CUDA_ARCH_LIST="7.5;8.6;8.9"`, strictly zero `--use_fast_math`, recorded in `vllm/hvllm/_build_meta.json`), dynamic SM grids, multi-GPU P2P/NVLink/IOMMU preflight (`vllm/hvllm/p2p_preflight.py`), and bounded GPU doorbell spin watchdogs (`hvllm_doorbell.cuh`).
- Adds full `C=4` (`M=9..32`) concurrency kernel stack with independent env toggles: high-occupancy `NF12 MedM V2` & zero-workspace K-Split-in-CTA `MedM V3` with 16B `uint4` PREPUSH (`nf12_medm_v2.cuh`), 1-pass exact `NF12 TopK` + 1-CTA TP2 merge/filter, 30-layer batched Deferred GDN state commit (`gdn_deferred_commit.cuh` + `vllm/hvllm/gdn_deferred.py`), SMEM-staged `HC-TP2 MedM V2` (`hc_tp2_medm_v2.cuh`), deterministic `NVFP4 MoE MedM V2` with PRMT dequant (`moe_medm_v2.cuh`), and SMEM-staged `DFlash2 W8 MedM V2` (`draft_w8_medm_v2.cuh`).
- Eliminates the `5.85 ms` `T>0 C=4` GPU idle bubble by replacing per-step pageable `torch.tensor(..., device=dev)` host syncs in `sm75_exact_lmhead.py` with a 4-slot pinned-CPU/GPU async ring buffer (`non_blocking=True`).
- Adds zero-sync GPU-predicated multi-request `HybridSpec` (`vllm/hvllm/hybrid_spec.py`) with calibrated `C=4` step-cost curve (`12.3..18.6 ms`, overridable via `VLLM_HVLLM_HYBRID_COST_MS_C4`) and gated cross-request `SAM` (`vllm/hvllm/sam_suffix.py`), plus multi-query `hvllm_qsa_attn_ext` and `Q8-MIPS` exact Top-K (`q8_topk_exact.cuh`).
- 250 W verified results on `2x RTX 2080 Ti 22GB` (`Qwen4-35B-A3B-NVFP4`):
  - Pure no-draft `C=1`: **`180.29 tok/s`** (`5.55 ms`, `2.03x` vs upstream), `B=4 4K/256`: `360.83 tok/s` (pure decode `490.70`).
  - DFlash2 `C=1`: `S32K 768.15`, `S4K 757.78`, `C4K 464.42`, `C32K 447.18`, `JSON 741.45`, `code_edit 735.37 tok/s`.
  - DFlash2 `B=4 4K/256`: **`576.33 tok/s`** (pure decode **`1031.46 tok/s`**, `p50 19.08 ms`, `2.18x` vs upstream `264.27`).
  - DFlash2 `C=4` (512 tok/req): `T=0 JSON 1504.2` (steady `1662.4`), `T=0.7_k20 JSON 1430.4` (steady `1589.2`), `T=1.0_k20 JSON 1418.7` (steady `1585.6`), `code_edit 1016–1099`, `code 672–806`, `zh 526–578 tok/s` (`step 18.1–21.2 ms`).
  - 20-prompt KL audit: self-repeat short `step0` `0.000e+00`, decode median `5.41e-5`, top-1 `98.93%`; vs upstream decode median `5.27e-4`, top-1 `97.31%`; Vision/Thinking/Tool/66K Needle all PASS.

## v0.3.5-post4-opt4 (H-vLLM · Dual RTX 2080 Ti Qwen4)

- Rebrands the repository to `H-vLLM` (first-phase validation targets `Qwen4-35B-A3B` and the Qwen4 family on dual RTX 2080 Ti 22GB NVLink, with generalizable lossless acceleration methods planned for RTX 30-series and additional models).
- Consolidates 7 historical overlay layers into a single unified patch (`sm75-extreme-opt4.patch`) and 11 live source-built native extensions (strictly ZERO `--use_fast_math`, removing legacy `--use_fast_math` on `qwen4_sm75_qsa_indexer` and dropping dead `sm75_hc_v3_ext` / `sm75_router_gemm_ext`); restores upstream NVFP4 KV cache support in `qsa.py` and restores `speculator.py` / `sm75_fused_fragments.py` to 0-byte upstream diff.
- Adds zero-sync general exact `lm_head` sampler (`sm75_exact_lmhead.cu`): 4-bit INT8 Tensor Core Cauchy-Schwarz MIPS pruning (greedy, `T>0` Gumbel-Max, `min_p>0`) + 68-CTA 256-bin parallel boundary-bucket exact sampler (`top_k`, `top_p`, repetition/frequency/presence penalties), lifting all 8 common samplers to `162.85–177.89 tok/s`.
- Adds single-kernel 68-CTA 8-warp `M=1` fused HC-TP2 (`sm75_hc_fused.cu`), single-kernel `M=1` NVFP4 MoE + SharedDown + 16B `uint4` NVLink prepush, GDN `conv1d + decode + GatedRMSNorm` single-kernel fusion, exact SM75 QSA Top-512 fusion (`sm75_qsa_topk.cu`), and 5-in-1 non-graph PLE `prepare_and_trigger` kernel (200/200 bit-exact, `112.3 -> 5.5 us`), reducing per-step GPU kernel launches from 584 to 378.
- On `2x RTX 2080 Ti 22GB` (250 W, TP2, FP8 KV, single-stream decode): pure `T=1` no-draft reaches **`179.96 tok/s`** (`5.56 ms`, `+102.3%` vs upstream `v0.3.5-post4`), `C4K 175.81`, `C32K 173.72`, `zh_4k 175.30`; `T=8` DFlash2 reaches **`671.08 tok/s`** (`S32K`, `11.90 ms`), `662.55` (`S4K`), `383.27` (`C4K`), `365.18` (`C32K`), `219.72` (`zh_4k`).
- Quality verification: 20-prompt no-prefix-cache KL audit (`6.83e-4` decode median, `98.21%` top-1 agreement, `15/20` exact vs upstream) and paired **SuperGPQA** 13-discipline evaluation (260 runs: `148/260 = 56.92%` vs unmodified upstream `142/260 = 54.62%`, McNemar `p=0.4296`, `1.94x` faster); multimodal PNG, Thinking, Tool-Calling, and 66K Needle all PASS.

## v0.3.5-post4-opt3 (Qwen4 2x RTX 2080 Ti Fork)

- Adds TP2 pipelined-overlap NF12 HyperConnection (`up_warps=4`, 0-ULP, in-band `-0.0` NVLink IPC).
- Adds lean zero-spill SM75 native CUDA GDN decode + fused Gated RMSNorm (`sm75_gdn_decode.cu`, `2x4=8 CS`, strided hybrid KV support, hitting 98% HBM ceiling).
- Adds single-stream `M=1` fused `Router+TopK+SharedGateUp` (0-ULP), `M=2..4` 1-barrier SMEM Router, and `M=2..8` multi-stream Shared+MoE overlap with inline router grouping and fused epilogue add.
- Tunes SM75 QSA decode `num_splits=16` for `3 <= base_programs <= 24` (4x less FP32 partial HBM traffic) and conditional padding-only `output.zero_()`.
- On `2x RTX 2080 Ti 22GB` (250 W, TP2, FP8 KV, single-stream decode): `T=1` no-draft reaches `151.21 tok/s` (`6.61 ms`, `+70.0%` vs upstream `v0.3.5-post4`); `T=8` DFlash2 reaches `646.28 tok/s` (`S32K`, `12.35 ms`, `+56.1%`), `378.77 tok/s` (`C4K`, `+66.9%`), `351.78 tok/s` (`C32K`, `+53.8%`). Prefill and multi-concurrency optimizations remain planned for future releases.

## v0.3.5-post4-opt2 (Qwen4 2x RTX 2080 Ti Fork)

- Syncs upstream `v0.3.5-post4` (Humming NVFP4 GEMM2 fix and optional NVFP4 KV QSA layer) and prunes non-2080Ti/Qwen4 profiles.
- Integrates 0-ULP bit-exact `FP16-NF12` weight compression + coalesced 128B `uint4` prefill decoder, native SM75 Tensor-Core NVFP4 MoE (`sm75_nvfp4_moe.cu`), SM75 fused `qsa_prepare` with exact software FP8 E4M3FN, TP2 NVLink IPC fused comm suite, and zero-sync GPU-triggered async PLE worker (`T=1` `139.54 tok/s`, `T=8 S32K` `617.07 tok/s`).

## v0.3.5-post1-opt1 (Qwen4 2x RTX 2080 Ti Fork)

- Integrates PR #292 WMMA QSA decode kernels, portable zero-syscall PLE mmap gather + hot-row cache, TP2 GDN decode tuning, DFlash2 147k pruned draft head, and FP16 HC v3.

## v0.3.5-post2

- Speeds up Qwen4-35B-A3B DFlash2 decode beyond its sliding window. At
  32K/512, single-stream decode rises from 316 to 350 tok/s with FP8 and
  from 322 to 360 tok/s with NVFP4 on 4 × T10. On 2 × T10, AutoRound INT4
  rises from 323 to 356 tok/s. Four-card dual-stream decode rises by
  8–9% across both weight formats at 32K/512. [#291](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/291)
- Enables the tuned Qwen4 prefill path for eligible NVFP4 TP2 setups.
  On 2 × T10, prefill rises from 2,621 to 5,206 tok/s at 4K/128 and
  from 2,440 to 4,158 tok/s at 32K/512. [#294](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/294)
- Repairs SM75 ModelOpt FP8 weight loading and adds opt-in GDN packing
  kernels. Thanks to @cghgoe for the fixes and optimizations. [#290](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/290) · [#293](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/293)

## v0.3.5-post1

- Fixes an SM75 NVFP4 Marlin MoE overflow by applying the global scale and
  router weight in FP32 before conversion to FP16. Thanks to @jemitoburt
  for the report, reproducer, and RTX 2080 Ti validation. [#286](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/286)
- Adds prebuilt SM75 Docker images published to GHCR from GitHub Releases.
  Thanks to @Arondight for the publishing workflow. [#280](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/280)

## v0.3.5

- Improves Qwen4-35B-A3B long-context and concurrent throughput. On 4 × T10
  with FP8 weights, 32K/512 single-stream prefill rises 105% and dual-stream
  prefill rises 126%. [v0.3.4-post1 benchmarks](https://github.com/weicj/vLLM-2080Ti-Definitive/blob/v0.3.4-post1/profiles/4xT10/README.md#qwen4-35b-a3b) · [v0.3.5 benchmarks](profiles/4xT10/qwen4-35b-a3b/README.md)
- Expands the four-card FP8 profile lineup to 1 × 850K, 2 × 360K, and
  3 × 200K. [4 × T10 profiles](profiles/4xT10/qwen4-35b-a3b/README.md)
- Speeds up the 2 × T10 AutoRound INT4 420K profile to 4,985 tok/s prefill
  at 4K/128. [2 × T10 profile](profiles/2xT10/qwen4-35b-a3b/README.md)
- Adds experimental Looped Qwen4 to the Launcher and groups experimental
  presets in a dedicated menu. [Experimental profiles](profiles/experimental/README.md) · [LoopedQwen by Jason Titus](https://github.com/jasontitus/loopedqwen)

## v0.3.4-post1

- Adds Qwen4-35B-A3B AutoRound INT4 support for 2 × T10 16 GiB with
  Marlin, FP8 KV, DFlash2 (n=7), and text and image inputs.
- Adds profiles for one 426,000-token conversation or two concurrent
  164,000-token conversations. At 32K/512, the profiles reach 1,744.88 /
  319.95 and 2,029.98 / 515.35 tok/s in prefill / decode, respectively.
  Context limits are verified against the startup KV pool. [2 × T10 profiles](profiles/2xT10/qwen4-35b-a3b/README.md)
- The launcher detects AutoRound weights and filters Qwen4 profiles by
  the detected quantization.

## v0.3.4

- Tunes Qwen4 35B-A3B sparse index selection for SM75. Long prefill
  distributes query rows across two or four tensor-parallel ranks. Decode
  uses smaller score tiles, and single-request DFlash2 verification can
  split its query rows across a two-rank decode context group.
- Improves Qwen4 long-context performance. On 4 × T10 with NVFP4, a single
  request with 100K input tokens and 512 output tokens went from 1,506.43 to
  2,700.39 tok/s in prefill (+79.3%) and from 205.25 to 245.86 tok/s in decode
  (+19.8%). Compared with the same profile at 4K/128, the 100K run loses
  about 12% prefill and 18% decode throughput.
- Defaults to a fixed KV cache for Qwen GDN MoE on SM75 TP2 to address the
  Qwen3.6-35B-A3B FP8 262K startup failure. [#277](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/277)
- Selects LBNHC for Qwen3.8-27B TP2 × PP1 with DFlash2 and FP8 KV so FlashInfer
  can split packed KV pages. The launcher also resolves the layout for Qwen4,
  Flash Next, and Inkling profiles and honors explicit overrides. [#278](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/278)

## v0.3.3

- Falls back to NCCL shared memory when a Docker launch cannot verify GPU peer
  access within TP groups or between adjacent PP stages.
- Adapts Qwen4 35B-A3B to the vLLM v0.34.0 Docker runtime, including native
  chat rendering, reasoning, tool-call parsing, and FP16 execution on SM75
  with NVFP4 or FP8 weights and Marlin.
- Adds Qwen4 DFlash2/7 profiles for 2xT10 NVFP4 and 4xT10 NVFP4 or FP8.
  They use FP8 target KV, FP16 draft KV, and capture the pre-attention
  HyperConnection mix expected by the RadixArk draft.
- The 4xT10 NVFP4 profiles size the startup KV pool for 1 × 1,048,576,
  2 × 524,288, or 4 × 262,144 tokens. DCP=2 shards the long attention history.
  The extensible KV cache preserves the packed layout when rebuilding layer views.
- Adds automatic Qwen4 Engram placement. The launcher uses pinned RAM when
  loading the table leaves at least 32 GiB available and supports explicit
  RAM or SSD placement.

## v0.3.2

- Adds an experimental native vLLM DeepSeek V4.1 Flash 1017 Coder IQ2_XXS GGUF
  profile for 8 × T10 with TP8 + EP8, NVFP4/MXFP8/FP8 mixed KV, FP8 Marlin
  projections, sparse MLA, and piecewise CUDA Graph. Startup validation confirmed
  capacity for two 1,048,576-token sequences. The experiment guide records AR and
  experimental DSpark `n=7` benchmarks with prompts up to 32K.
- Restores the reference MXFP8 activation rounding before the grouped
  attention output projection and adds the SM75 sparse MLA, Indexer, Engram,
  grouped-prefill, and DeepSeek loader integration used by the profile.
- Adds CUDA IPC P2P checks before multi-GPU startup. Failed TP checks fall back
  to NCCL shared memory while preserving custom all-reduce where the topology
  remains valid.
- Fixes prefix-cache handling for DeepSeek, Inkling 2 Mini, and Qwen Flash
  Next. Validates Qwen Flash Next GGUF with TP2 × PP2 on four T10s.
- Records DeepSeek cache validation and output quality checks in the [experiment guide](profiles/experimental/deepseek-v41-flash-1017/README.md).

## v0.3.1

- Adds Qwen3.8 Flash Next profiles for eight T10s with NVFP4 and four T10s with
  experimental UD-Q2_0 and ISTA GSQ-RCO Coder IQ1_M GGUF. All profiles use
  DFlash2 with seven draft tokens, DCP=2, and FP8 KV. UD-Q2_0 offers one
  262,144-token slot. IQ1_M offers three 262,144-token slots, and NVFP4
  offers three 240,000-token slots.
- Adds a launcher PLE placement setting for SSD direct reads and pinned host
  memory. SSD is the default.
- Adds experimental Flash Next GGUF options for QSA active KV in pinned RAM
  or GPU-first overflow, routed-expert RAM placement, and GPU caching for
  repeatedly routed experts during single-token decode.
- Adds a Docker base-image mirror option that retains the official AMD64 digest.
- Excludes `profiles/local` from the official profile matrix check.

## v0.3.0

- Adds an experimental Docker runtime based on the official vLLM v0.34.0
  release image with the SM75 FlashQLA prefill extension, FlashInfer FP8 KV
  compatibility, and a fixed KV cache default for local Qwen GDN on SM75 TP2.
- Removes the bundled vLLM source tree and native build tooling from 0.3.x.
  The build, launcher, and update commands manage Docker deployments. Native
  source builds are available in the 0.2.x release line.
- Uses FlashInfer for TurboQuant prefill on SM75. Records Docker results for
  the 2xT10 Qwen3.8-27B-INT4 MTP/3 profiles with FP8, TQK8V4 and TQ4NC KV.
- Validates the shipped 4xT10 throughput profiles on the Docker runtime.
  Uses BLHNC pages and batched DFlash verification for TurboQuant and unit
  cache scales for unquantized compressed-tensors KV.
- Groups TP4 Qwen DFlash2 target layers independently of the draft layer
  count to recover usable KV capacity on SM75.
- Includes Inkling 2 Mini support in the default Docker build, using the
  upstream model implementation and lvb-s's SM75 port. Adapts image
  preprocessing and vision profiling to vLLM v0.34.0, and adds DFlash2/7
  draft support.
- Records Inkling 2 Mini AR, DFlash2/7 and DSpark/7 profile results in the
  hardware guides for T10 and dual RTX 2080 Ti. The dual 2080 Ti results
  cover one to four concurrent image requests per route and use the
  patched runtime extracted from the Docker image.
- Uses repeated `1 2 3 4` continuation for launcher startup benchmarks and
  reports failed benchmark requests in the startup performance log.
- Renames the Qwen3.8-27B and Qwen3.6-35B profile directories to `qwen38-27b`
  and `qwen36-35b`. The launcher resolves the previous paths. The hardware
  guides report the current Docker measurements and test environment.

## v0.2.2-post3 - 2026-10-01

Patch release following `v0.2.2-post2`.

### Optional local SSD prefix KV persistence (#243)

Adds experimental, opt-in prefix KV persistence on local SSD through the
launcher, with checkpoint fingerprints and stable hashes for reuse across
restarts. Cache recovery was validated after a host reboot on 4xT10 and after
service restarts on dual RTX 2080 Ti MTP4 and DFlash2 routes.

### Hybrid Mamba prefix-cache correctness (#241)

Restricts fine-grained Mamba prefix hits to backends that can restore their
recurrent state, including for Mooncake Store; GDN/FlashQLA uses block-aligned
hits while FlashKDA retains supported fine-grained reuse. The growing-prefix
reproducer passed 40/40 checks on both 4xT10 and dual RTX 2080 Ti routes.

### Launcher interaction and GPU topology (#244)

Adds confirmed Esc cancellation during startup, wraparound menu navigation,
separate histories of up to 10 local target and draft directories, and
topology-aware TP grouping and PP stage ordering with P2P checks.

## v0.2.2-post2 - 2026-09-26

Patch release following `v0.2.2-post1`. This release further strengthens
DFlash2 prefix-cache replay and target-state handling.

### DFlash2 prefix cache and target state

- Retains DFlash2 target replay state across prefix-cache reuse and alternating
  prefill/decode requests, so reusable target state is not lost between turns.
- Restores the configured target Mamba speculative state pages for DFlash2 and
  DSpark while keeping draft KV pages in their independent pools.
- Accounts for the resident replay and hashed-boundary pages together with the
  target speculative pages in Mamba align mode, keeping target block tables and
  KV capacity consistent during speculative replay.
- Adds regression coverage for prefix-cache replay and DFlash target state
  sizing and accounting.

## v0.2.2-post1 - 2026-09-26

Patch release following `v0.2.2`, based on the latest `main` runtime.

### DFlash and hybrid Mamba correctness

- Keeps requests that already emitted decode tokens active while a later request
  continues chunked prefill, preventing unnecessary decode pauses.
- Stops reserving speculative Mamba state pages for DFlash2 and DSpark target
  KV, while retaining the resident replay state required by align mode.
- Preserves hashed Mamba align boundary state across decode and releases only
  obsolete unhashed blocks, keeping DFlash target prefix-cache entries reusable.
- Preserves restored-token accounting through the following DFlash decode step.

### Profiles and validation

- Adds four validated 2xT10 Qwen3.8-27B INT4 W4A16 MTP3 routes covering FP8 KV,
  TQ4NC, TQK8V4, text-only, and text-image serving.
- Adds focused scheduler, KV sizing, and prefix-cache regression coverage for
  the repaired paths.

## v0.2.2 - 2026-09-25

Incremental release from the validated `v0.2.1` SM75 serving snapshot
(`b296055efd`) through the current `main` branch. This release focuses on
correctness and reproducibility for Qwen3.8 hybrid Mamba serving on Turing
GPUs, and introduces the published runtime identity `vllm-def-cu130`.

### Prefix caching and speculative decoding

- Reuses DFlash2 target KV across prefix-cache hits and retires replaced
  hashed Mamba states at aligned prefill boundaries.
- Fixes FP8 KV hybrid prefix hits when the Mamba block size equals the hash
  block size, including the 1648-token SM75 route.
- Preserves request-row boundaries and hardens FULL-graph padding during
  speculative replay.
- Keeps SM75 DFlash2 tensor-parallel reductions in one scale domain.

### MTP, GDN, and TurboQuant correctness

- Prevents late prefills from pausing active MTP decode and preserves exact
  verifier KV when a late prefill joins an MTP batch.
- Fixes the hybrid-Mamba prefill barrier livelock and adds explicit alignment
  limits and tail-cohort coverage.
- Stabilizes TurboQuant verifier logits across late prefills and fails closed
  when adaptive query boundaries cannot be honored.
- Partitions stateful Qwen GDN forward execution and fixes SM75 GDN/DFlash
  speculative quality regressions.

### SM75 runtime and launcher

- Prevents unsupported CUTLASS FP8 dispatch on SM75 by selecting the supported
  fallback path.
- Adds safer FULL-graph padding and trace controls for the SM75 runtime.
- Makes the launcher load the model's generation configuration by default.
- Synchronizes renamed validated profile references and refreshes the shipped
- Adds the validated 4xT10 W8A16 FP8KV DFlash2 text-only route at 2x220K.
- Keeps FlashInfer MTP draft metadata correct across metadata rebuilds and
  preserves eager MTP execution for the SM75 compatibility path.

## v0.2.1 - 2026-09-19

Stable release for the CUDA 13 / PyTorch 2.13 SM75 line.

- Promotes the validated SM75 serving routes and profile set from the RC.

## v0.2.1-RC1 - 2026-09-18

Release candidate for the CUDA 13 / PyTorch 2.13 SM75 line.

- Adds validated DFlash2 routes, fused Triton grouped convolution, stable SM75
  FlashInfer FA2 graph buffers, and live metadata refresh for FULL graph replay.
- Fixes concurrent speculative graph sizing, automatic prefill alignment,
  independent target/draft KV pools, and concurrent MTP FA2 execution.
- Generalizes qualified PCIe custom all-reduce to 2–16 GPUs and improves the
  CUDA 13 Torch/Triton mirror build path.
- Converges profiles on validated routes, requires explicit KV precision, and
  removes unsupported concurrency presets.
- Moves profiles to a flat hardware/model/weight route layout and makes `fast`
  the launcher default startup mode.

## v0.2.1-pre4 - 2026-09-14

Nightly-alignment candidate based on upstream `b23433088b`
(`v0.29.1rc0-33`).

- Adopts upstream replacements for previously local runtime fixes and retains
  only the SM75-specific FlashQLA, TurboQuant, parser, and rendezvous paths.
- Keeps `humming-kernels[cu13]==0.1.13` for INT6/AutoRound loading.

## v0.2.1-pre3 - 2026-08-27

Validated true-concurrency candidate for dual RTX 2080 Ti.

- Adds packed-varlen FlashQLA, prefill batch alignment, bounded TurboQuant
  wrapper caching, and long-context workspace handling.
- Improves reasoning/tool parsing, Mamba/offload boundaries, GPU selection, and
  single-node process rendezvous.
- Validates the documented NVFP4 concurrency route and the associated parser,
  serving, TurboQuant, offload, and FlashQLA paths.

## v0.2.1-pre2 - 2026-08-21

First validated preview based on upstream vLLM `v0.27.1`.

- Adds Qwen3.8 FP8/NVFP4 profiles, TP/PP launcher selection, stricter preflight
  checks, and the required SM75 FlashInfer/FlashQLA compatibility paths.
- Ports the validated reasoning, tool-call, CUDA Graph, and TurboQuant fixes to
  the newer runtime architecture.
- Validates the documented dual-2080-Ti TP=2 routes; broader PP and additional
  long-context routes remained experimental.

## v0.2.1-pre

Initial CUDA 13.0, PyTorch 2.13, Python 3.12, and SM75 migration snapshot based
on upstream vLLM `v0.27.1`.

Thanks to upstream vLLM and its contributors. Fork release and validation work
is maintained by [@weicj](https://github.com/weicj), with contributions from
the project community.
