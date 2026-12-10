# Qwen4-35B-A3B-NVFP4 Dual RTX 2080 Ti Deep Lossless Optimization Notes

English | [简体中文](qwen4-2x2080ti-tp2-optimization.zh-CN.md)

Built on [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive) (`v0.3.5-post2`) and upstream [vLLM](https://github.com/vllm-project/vllm) (`v0.34.0`), integrating `@cghgoe`'s [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292) (`933d945a`). All retained optimizations are strictly lossless to target verification (verified by 0-ULP / FP64 operator checks, multi-reference KL and greedy token checks, 66.7K needle retrieval, thinking parser, and tool-calling acceptance). Upstream licenses and attribution are preserved.

## 1. Test Hardware & Baseline

- GPUs: `2x RTX 2080 Ti 22GB` (SM75, NVLink NV2, TP2, `250 W` power limit locked).
- Host: `AMD EPYC 7302 16-Core`, `31.17 GiB` RAM.
- Checkpoints: `RadixArk/Qwen4-35B-A3B-NVFP4` (including 19.1 GiB PLE table) + `RadixArk/Qwen4-35B-A3B-Dflash2`, FP8 KV, DFlash2 `K=7`, `147k` pruned draft head.
- Comparison baseline (`ckpt00_base`): `v0.3.5-post2` + PR #292 + initial shared-`mmap` PLE + TP2 GDN decode unlock + `147k` pruned draft vocab + QSA prefill threshold `8192`.

## 2. Quick Start & Runtime Toggles

```bash
# 1. Build ~1.5-2 min overlay (for v0.3.5-post1 base pass --build-arg BASE_IMAGE=ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post1)
docker build --platform linux/amd64 \
  -f docker/sm75/Dockerfile.qwen4-tp2-overlay \
  -t vllm-2080ti-qwen4-tp2-opt:v0.3.5-post2 .

# 2. Configure MODEL_DIR / DRAFT_DIR / GPU_DEVICES and start
cp tools/qwen4_2x2080ti_opt.env.example qwen4_2x2080ti.env
./tools/serve_qwen4_2x2080ti.sh start qwen4_2x2080ti.env
./tools/serve_qwen4_2x2080ti.sh health qwen4_2x2080ti.env

# 3. Zero-dependency Python 3 stdlib benchmark (smoke | quick | full)
python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite quick
```

Runtime 4-level NF12 lossless toggle in `EXTRA_ENVS` (no rebuild required; code defaults to `off` so other models and `./launcher.sh` are unaffected unless opted in):
- `VLLM_SM75_NF12_MODE=all_dense VLLM_SM75_NF12_HC=1` (example default, Phase 2 final verified): `T=1 139.43` (`7.17 ms`), `T=8 S4K 607.7` (`PP 6409.3`), `S32K 615.9`, `C4K 345.4`, `C32K 349.2`, `zh_4k 202.5`, `B=4 460.5 tok/s`.
- `VLLM_SM75_NF12_MODE=all_dense VLLM_SM75_NF12_HC=0`: leaves HC uncompressed to trade a few tok/s of decode for higher 4K prefill.
- `VLLM_SM75_NF12_MODE=lm_head_only`: compresses only target/draft `lm_head` with zero prefill impact.
- `VLLM_SM75_NF12_MODE=off`: disables weight compression while retaining all non-NF12 Phase 1 + Phase 2 kernel, PLE, and communication speedups.

## 3. Two-Phase Strictly Lossless Optimizations

All 7 custom SM75 CUDA extensions (8 total including PR #292's `qwen4_sm75_qsa_indexer`) are compiled via `docker/sm75/qwen4/build-sm75.py` with `-O3` and strictly NO `--use_fast_math`, preserving exact IEEE-754 arithmetic and FP32 accumulation.

### 3.1 Phase 1 Foundations (Retained)

1. **Route 5 — PLE Shared `mmap`, Hot-Row Cache & Fused N-gram Context (`ple_mmap_gather.cpp`, `model_state.py`)**: Lock-free direct-mapped hot-row cache and adaptive `madvise` over read-only shared `mmap`, 1-kernel `_prepare_ngram_context`, and post-load `malloc_trim`.
2. **Route 3A — SM75 Fused FP16 HyperConnection v3 (`sm75_hc.cu`, `hyperconnection.py`)**: Single-kernel FP32-accumulated SIMT (`M=1`) and L2-coherent Split-K MMA (`2<=M<=32`) across all 81 HC layers (4–16x lower error vs FP64 than default cuBLAS FP16 accumulation).
3. **Route 3B/3C — GDN Merge, Strided Norm & Deterministic MoE Routing (`sm75_router_gemm.cu`, `sm75_moe_ops.cu`, `qwen_gdn_linear_attn.py`, `fused_topk_router.py`, `qwen2_moe.py`)**: Zero-extra-VRAM `in_proj_qkvz + in_proj_ba` merge, strided gated RMSNorm, `is_padding`-aware deterministic MoE `topk + align`, and `M<=32` single-kernel `shared_expert_gate`.
4. **Route 2A/2B — 0-ULP Bit-Exact `FP16-NF12` Weight Compression (`nf12_sm75.cu`, `nf12_linear.py`)**: Fixed 12-bit super-atoms plus compact escape table (`0.43%–1.82%` escapes, `75.43%–76.82%` size, bit-exact reversible), branchlessly decompressed in registers straight into `M=1` GEMV and SM75 `mma.sync.m16n8k8`, hitting `711 GB/s` effective FP16 bandwidth on `lm_head` (above 2080 Ti's `616 GB/s` physical GDDR6 ceiling).

### 3.2 Phase 2 Extreme Lossless Optimizations (New)

1. **P0 — Zero-Copy GDN, Async PLE Worker & 2-Kernel Greedy Rejection (`sm75_async_ple.cu`, `fused_sigmoid_gating.py`, `rejection_sampler.py`)**:
   - P0-A: GDN `out=` in-place output eliminating intermediate allocations;
   - P0-B: GPU-triggered pinned-memory ring buffer driving a background async PLE worker thread that writes directly back into VRAM with zero CPU sync bubbles;
   - P0-C: 2-kernel greedy rejection fast path for DFlash2.
2. **P1-IPC — TP2 NVLink IPC Fused Communication Suite (`sm75_ipc_ops.cu`, `sm75_ipc_bridge.py`, `hyperconnection.py`, `dflash2_pruned_vocab.py`)**:
   - Single-kernel fused `AllReduce + HC Combine + GroupedGemmaRMSNorm` using an in-band IEEE-754 `+0.0 -> -0.0` sentinel;
   - Direct NVLink P2P 2D AllGather and 1-kernel TP2 `topk1` reduction.
3. **P1-MoE — Native SM75 Warp-Specialized Tensor-Core NVFP4 MoE (`sm75_nvfp4_moe.cu`, `marlin_moe.py`, `moe_runner.py`)**:
   - Reads Marlin-repacked NVFP4 weights and `S0E5M3` scales directly in-place via `mma.sync.aligned.m16n8k8` (zero extra weight VRAM);
   - `2.24x` over Marlin at `M=1` and `1.28x` at `M=8`, lifting pure `T=1` decode by `+7.9 tok/s` (`-0.52 ms`) and cutting `T=8` step time by `0.49 ms`.
4. **P2-3C — NF12 1-Kernel Router+TopK & 2-Kernel In-Place Shared Expert (`nf12_sm75.cu`, `nf12_linear.py`, `gate_linear.py`, `qwen2_moe.py`)**:
   - Compresses MoE router weights in 0-ULP NF12 and fuses `GEMV/MMA + TopK(256, k=8)` into 1 kernel;
   - Fuses Shared Expert into 2 in-place kernels (`nf12_gate_up_silu` + `nf12_down_scaled_add`);
   - Multi-stream race fix: keyed `_NF12_SCRATCH` by `(dev_idx, stream_id)` (keeping `_NF12_WS` per `dev_idx` for CUDA Graph compatibility) to eliminate concurrent scratch overwrites between `GateLinear` (`default_stream`) and `shared_experts` (`aux_stream`) at `M > 32` (`kl_code step0_kl` dropped from `0.0095` to `1.58e-6`).
5. **P2-4A/B/C/D — GDN Strided Zero-Copy, PLE Multi-Miss Prefetch, SM75 Fused `qsa_prepare` & 1-Kernel DFlash2 Scale Sync**:
   - P2-4A: Eliminates 60 decode copy launches (`sm75_packed_qkv_split` + `sm75_pack_ba`), 0-ULP across `T=1..32`;
   - P2-4B: Doubles async PLE hot cache to `262,144` slots (`35.6 MB/worker`) with concurrent multi-miss prefetch (`num_miss >= 2`);
   - P2-4C: Exact IEEE-754 RNE saturating software FP32->FP8 E4M3FN (`uint8`, `0 / 65,536` mismatches across all FP16 bit patterns) enabling fused `qsa_prepare` on SM75 FP16, reducing 10-layer prepare from `0.361 -> 0.026 ms` (`14.16x` @ `T=1`) and `0.445 -> 0.061 ms` (`7.30x` @ `T=8`);
   - P2-4D: 1-kernel TP2 NVLink IPC DFlash2 scale-sync (in-band `0u` sentinel, `2.58 us/call`) and folded `1/32` MLP input scale in `_dflash2_grouped_conv_kernel`.
6. **P3-4C — Coalesced 128B `uint4` SMEM-Staged NF12 Prefill Decoder (`nf12_sm75.cu`)**:
   - Bank-conflict-free 4-warp SMEM staging (`smem[4][16][36]`) achieving `446.3 GB/s` R+W and 0-ULP bit-exactness across all 8 Qwen4 shapes, pushing both `T=1` and `T=8` 4K prefill above `ckpt00_base`.

## 4. End-to-End Benchmarks & Ablation Log (2x RTX 2080 Ti 22GB, 250W, FP8 KV)

### 4.1 Major Checkpoints

| Checkpoint | `T=1` Pure Decode (`Short / S4K / C4K / C32K / zh_4k / B=4`, tok/s) | `T=1` `S4K PP` | `T=8` DFlash2 (`S4K / S32K / C4K / C32K / zh_4k / B=4`, tok/s) | `T=8` Step Latency (`S4K / C4K / zh_4k / B=4`, ms) | `T=8` `S4K / C32K PP` | Available KV (`T=1 / T=8`) |
| --- | --- | ---: | --- | --- | ---: | ---: |
| `ckpt00_base` | `89.15 / 88.36 / 88.16 / 87.16 / 87.82 / 241.31` | `6168.2` | `465.5 / 471.8 / 278.3 / 258.1 / 160.7 / 431.0` | `17.05 / 18.00 / 17.66 / 40.79` | `6282.6 / 5819.9` | `6.71 / 5.53 GiB` |
| Phase 1 `NF12=off` (`ckpt_pre_compress`) | `101.99 / 100.65 / 99.65 / 99.34 / 99.72 / 262.33` | `6493.2` | `496.0 / 503.2 / 277.1 / 279.4 / 172.6 / 441.1` | `16.00 / 16.61 / 16.35 / 38.37` | `6588.8 / 5810.2` | `6.61 / 5.28 GiB` |
| Phase 1 Full NF12 (`ckpt_nf12_decode_boost`) | `115.50 / 113.91 / 112.27 / 112.11 / 112.42 / 282.73` | `6029.9` | `540.7 / 548.7 / 308.1 / 310.8 / 168.9 / 448.8` | `14.68 / 15.36 / 15.05 / 40.03` | `6230.1 / 5805.9` | `6.68 / 5.53 GiB` |
| **Phase 2 Final (`ckpt-phase2-extreme`)** | **`139.43 / 137.17 / 135.95 / 135.02 / 136.02 / 314.73`** | **`6276.0`** | **`607.7 / 615.9 / 345.4 / 349.2 / 202.5 / 460.5`** | **`13.06 / 13.33 / 13.07 / 39.36`** | **`6409.3 / 5782.4`** | **`6.51 / 5.34 GiB`** |

### 4.2 Incremental Ablation Trajectory

| Stage | Key Additions | `T=1` Short / `B=4` (tok/s) | `T=8` `S4K / S32K` (ms/step) |
| --- | --- | --- | --- |
| 0. `ckpt00_base` | `v0.3.5-post2` + initial 5 opts | `89.15 / 241.31` (`11.22 ms`) | `17.05 / 16.92 ms` |
| 1. Phase 1 `NF12=off` | PLE cache + HC v3 + GDN merge + fused routing + DFlash2 IPC | `101.99 / 262.33` (`9.80 ms`) | `16.00 / 15.87 ms` |
| 2. Phase 1 Full NF12 | 0-ULP `FP16-NF12` dense + `NF12-HC` | `115.50 / 282.73` (`8.66 ms`) | `14.68 / 14.55 ms` |
| 3. Phase 2 P0 | GDN `out=` zero-copy + async PLE + 2-kernel greedy reject | `117.94 / 285.27` (`8.48 ms`) | `14.56 / 14.40 ms` |
| 4. Phase 2 P1-IPC | TP2 NVLink IPC fused AR+HC+Norm / AllGather / topk1 | `119.81 / 285.52` (`8.35 ms`) | `14.48 / 14.28 ms` |
| 5. Phase 2 P1-MoE | Native SM75 warp-specialized Tensor-Core NVFP4 MoE | `127.71 / 299.67` (`7.83 ms`) | `13.99 / 13.92 ms` |
| 6. Phase 2 P2-3C | NF12 1-kernel Router+TopK + 2-kernel in-place Shared Expert | `133.02 / 306.04` (`7.52 ms`) | `13.62 / 13.47 ms` |
| 7. Phase 2 P2-4 | GDN strided zero-copy + PLE prefetch + fused `qsa_prepare` + 1-kernel DFlash2 scale sync | `139.38 / 315.65` (`7.17 ms`) | `13.10 / 12.95 ms` |
| 8. Phase 2 Final | Coalesced 128B `uint4` NF12 prefill decoder + immutable image (zero external mounts) | `139.43 / 314.73` (`7.17 ms`) | `13.06 / 12.96 ms` |

### 4.3 Multi-Reference KL & Functional Acceptance

| Comparison Pair | `kl_en` (match / `step0_kl` / `agree_mean_kl`) | `kl_code` (match / `step0_kl` / `agree_mean_kl`) | `kl_zh` (match / `step0_kl` / `agree_mean_kl`) |
| --- | --- | --- | --- |
| `Phase 2 T=1` vs `Phase 1 NF12 T=1` | `16/16` / `3.02e-3` / `6.34e-3` | `16/16` / `1.58e-6` / `2.09e-4` | `16/16` / `3.35e-3` / `4.37e-3` |
| `Phase 2 T=1` vs `ckpt_pre_compress T=1` | `16/16` / `2.14e-3` / `7.46e-3` | `16/16` / `1.39e-6` / `1.31e-4` | `16/16` / `1.78e-4` / `1.48e-3` |
| `Phase 2 T=8` vs `Phase 1 NF12 T=8` | `16/16` / `3.02e-3` / `1.01e-2` | `16/16` / `2.09e-6` / `6.69e-4` | `16/16` / `3.35e-3` / `2.76e-3` |
| `Phase 2 T=8` vs `ckpt_pre_compress T=8` | `16/16` / `2.14e-3` / `5.88e-3` | `16/16` / `2.15e-6` / `1.05e-3` | `16/16` / `1.78e-4` / `2.67e-3` |
| `Phase 2 T=8` vs `Phase 2 T=1` (speculative equiv) | `16/16` / `0.00e+0` / `3.27e-3` | `16/16` / `1.25e-6` / `3.06e-4` | `16/16` / `0.00e+0` / `6.70e-4` |
| `Phase 2 T=8` vs `ckpt00_base T=8` | `7/16` / `6.90e-3` / `7.36e-3` | `16/16` / `1.96e-6` / `6.74e-5` | `16/16` / `2.02e-3` / `4.81e-3` |

Functional acceptance on immutable `ckpt-phase2-extreme`:
- Thinking mode (`enable_thinking=True`, `reasoning-parser qwen4`): PASS (`reasoning_chars=106`, exact answer `86.25`).
- Tool calling (`tool-call-parser qwen4`): PASS (`query_gpu_telemetry({"host": "gpu-node-02", "device_index": 2})`).
- True >64K needle-in-a-haystack (`66,752` prompt tokens): PASS (`TITAN-9472-COBALT` in `11.93 s`, ~`5596.3 tok/s` end-to-end).

## 5. Reverted or Disabled Ablations

- **Phase 2 `nf12_hc_up_gate_mix_mma_k256_fast`**: Slower than the original 4-warp HC MMA kernel; reverted.
- **Phase 2 `N/2` 2-Stream Prefill Overlap (`nf12_linear.py`)**: Splitting NF12 decode + cuBLAS along `N/2` added 160 CUDA events and 80 cuBLAS splits, hurting `dflash2` prefill by `50–200 tok/s`; reverted, retaining only the single-shot coalesced 128B `uint4` SMEM-staged decode kernel.
- **Phase 1 Route 1B Suffix Skip Mode (`skip`)**: Requires `.item()` host sync and breaks CUDA Graph capture on SM75, regressing `S4K` step time from `16.00` to `17.31 ms` (`+1.30 ms`); reverted. Zero-sync `blend` mode remains opt-in (`VLLM_SM75_HYBRID_SUFFIX_MODE=blend`, default `off`).
- **Phase 1 Route 1C `SPEC_TOKENS=5 / 9 / 11`**: `K=5` hurts single-stream workloads; `K=9 / 11` exceeds DFlash2 `block_size=8` (`<=7`). Kept default `K=7`.
- **ZipServ Variable-Length Bitstream vs NF12**: Saves only ~`0.75 bit/weight` theoretically while adding shared-memory prefix sums and branching unsuitable for SM75 register-to-MMA feeding.
- **Earlier Reverts**: `engram cpu_offload=true`, `GDN_WARPS=4/2`, `VLLM_MARLIN_USE_ATOMIC_ADD=1`, `KV_CACHE_LAYOUT=BLNHC`, `DRAFT_ATTN_BACKEND=FLASHINFER`, `MAX_BATCHED_TOKENS=16384`.
