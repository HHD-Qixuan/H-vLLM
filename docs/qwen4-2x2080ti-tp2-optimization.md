# Qwen4-35B-A3B-NVFP4 Dual RTX 2080 Ti Deep Lossless Optimization Notes

English | [简体中文](qwen4-2x2080ti-tp2-optimization.zh-CN.md)

Built on [`weicj/vLLM-2080Ti-Definitive`](https://github.com/weicj/vLLM-2080Ti-Definitive) (`v0.3.5-post2`) and upstream [vLLM](https://github.com/vllm-project/vllm) (`v0.34.0`), integrating `@cghgoe`'s [PR #292](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/292) (`933d945a`). All retained optimizations are mathematically lossless to target verification (verified by 0-ULP / FP64 operator checks, dual-mode 16/16 greedy exact-match checks, 64K needle retrieval, thinking parser, and tool-calling acceptance). Upstream licenses and attribution are preserved.

## 1. Test Hardware & Baseline

- GPUs: `2x RTX 2080 Ti 22GB` (SM75, NVLink NV2, TP2, `250 W` power limit).
- Host: `AMD EPYC 7302 16-Core`, `31.17 GiB` RAM.
- Checkpoints: `RadixArk/Qwen4-35B-A3B-NVFP4` (including 19.1 GiB PLE table) + `RadixArk/Qwen4-35B-A3B-Dflash2`, FP8 KV, DFlash2 `K=7`, `147k` pruned draft head.
- Comparison baseline (`ckpt00_base`): `v0.3.5-post2` + PR #292 + initial shared-`mmap` PLE + TP2 GDN decode unlock + `147k` pruned draft vocab + QSA prefill threshold `8192`.

## 2. Quick Start & 4-Level NF12 Toggle

```bash
# 1. Build ~2-min overlay (for v0.3.5-post1 base pass --build-arg BASE_IMAGE=ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post1)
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
- `VLLM_SM75_NF12_MODE=all_dense VLLM_SM75_NF12_HC=1` (example default): maximum decode (`T=1 115.5`, `T=8 S32K 548.7`, `C32K 310.8 tok/s`), 32K prefill unchanged (`-0.1%`), 4K prefill `-5.4% to -7.1%` vs `off`.
- `VLLM_SM75_NF12_MODE=all_dense VLLM_SM75_NF12_HC=0`: balanced (`T=1 112.2`, `T=8 S32K 537.4`, `T=8 4K PP 6556.6` at `-0.5%`).
- `VLLM_SM75_NF12_MODE=lm_head_only`: 0.00% prefill loss (`S4K PP 6533 / 6568`), `KL ~ 10^-16`, `T=1 104.6`, `T=8 S32K 515.7`.
- `VLLM_SM75_NF12_MODE=off`: disables weight compression while keeping all kernel, PLE, and communication speedups (`T=1 102.0`, `T=8 S32K 503.2`, `4K PP 6588.8`).

## 3. Multi-Route Lossless Optimizations

All new SM75 CUDA extensions are compiled via `docker/sm75/qwen4/build-sm75.py` with `-O3` (strictly no `--use_fast_math`) for exact IEEE-754 arithmetic and FP32 accumulation.

1. **Route 5 — PLE 18MB Hot-Row Cache & Fused N-gram Context (`ple_mmap_gather.cpp`, `model_state.py`)**: Adds a lock-free direct-mapped 18MB hot-row cache (131,072 x 128B slots) and adaptive parallel `madvise(MADV_WILLNEED)` over shared read-only `mmap`, fuses `_prepare_ngram_context` into 1 kernel, and runs `malloc_trim` after PLE setup.
2. **Route 3A — SM75 Fused FP16 HyperConnection v3 (`sm75_hc.cu`, `hyperconnection.py`)**: Fuses all 81 HC layers into single-kernel FP32-accumulated SIMT (`M=1`) and L2-coherent Split-K MMA (`2<=M<=32`), achieving 4–16x lower error vs FP64 than default FP16-accumulated cuBLAS (`+10.2%` on pure `T=1` decode alone).
3. **Route 3B — GDN Projection Merge, Strided Norm & MoE Router / Shared Gate (`sm75_router_gemm.cu`, `qwen_gdn_linear_attn.py`, `gate_linear.py`, `qwen2_moe.py`)**: Zero-extra-VRAM merge of `in_proj_qkvz + in_proj_ba` (decode & prefill); single-kernel strided gated RMSNorm (`<= 1 FP16 ULP`); L2-cold-tuned single-kernel SM75 Router GEMM (`M<=16`); wired single-kernel fused `shared_expert_gate` (`M<=32`, `0.00000` bitwise diff).
4. **Route 3C — `is_padding`-Aware Deterministic Fused MoE TopK + Align (`sm75_moe_ops.cu`, `fused_topk_router.py`, `moe_align_block_size.py`)**: Fixes upstream CUDA Graph fallback caused by non-None padding masks; uses 1-kernel fusion for `M<=8` and deterministic 2-kernel path for `9<=M<=32`.
5. **Route 4A — DFlash2 Exact Integer-Exponent IPC Sync (`dflash2_sm75.py`)**: Eliminates 8 per-step `ncclDevKernel_AllGather_RING` launches inside DFlash2 via exact integer-exponent packing over FlashInfer PCIe IPC (`KL=0.0`, `-0.13 ms/step`).
6. **Route 2A/2B — 0-ULP Bit-Exact `FP16-NF12` Weight Compression (`nf12_sm75.cu`, `nf12_linear.py`, `linear.py`, `vocab_parallel_embedding.py`, `dflash2_pruned_vocab.py`, `hyperconnection.py`)**: Real Qwen4 BF16-origin FP16 weights exhibit only `0.43%–1.82%` escapes under a 12-bit exponent window, compressing to `75.43%–76.82%` (`12.07–12.29 bits/weight`) with 100% 0-ULP bit-exact reversibility. Fixed 12-bit super-atoms decompress branchlessly in registers straight into `M=1` GEMV and SM75 `mma.sync.m16n8k8` (`2<=M<=32`) with zero VRAM write-back, hitting `711.0 GB/s` (`M=1`) and `674.9 GB/s` (`M=8`) effective FP16 bandwidth on `lm_head` (above 2080 Ti's `616 GB/s` physical GDDR6 peak), and directly fuses all 81 HC layers (`680 MB`).
7. **Baseline 5 Optimizations (Retained)**: PR #292 WMMA QSA decode in CUDA graphs, TP2 GDN decode unlock (`BV=8, WARPS=2, STAGES=1`), opt-in `147k` pruned draft vocab, QSA prefill threshold `8192`, FlashInfer PCIe IPC AllReduce.

## 4. End-to-End Benchmarks (2x RTX 2080 Ti 22GB, 250W, FP8 KV)

| Preset | `T=1` Pure Decode (`Short / S4K / C4K / C32K / zh_4k / B=4`, tok/s) | `T=1` `S4K PP` | `T=8` DFlash2 (`S4K / S32K / C4K / C32K / zh_4k / B=4`, tok/s) | `T=8` Step Latency (`S4K / C4K / zh_4k / B=4`, ms) | `T=8` `S4K / C32K PP` | Available KV (`T=1 / T=8`) |
| --- | --- | ---: | --- | --- | ---: | ---: |
| Previous Base (`ckpt00_base`) | `89.15 / 88.36 / 88.16 / 87.16 / 87.82 / 241.31` | `6168.2` | `465.5 / 471.8 / 278.3 / 258.1 / 160.7 / 431.0` | `17.05 / 18.00 / 17.66 / 40.79` | `6282.6 / 5819.9` | `6.71 / 5.53 GiB` |
| Zero-PP-Loss (`NF12=off`) | `101.99 / 100.65 / 99.65 / 99.34 / 99.72 / 262.33` | `6493.2` | `496.0 / 503.2 / 277.1 / 279.4 / 172.6 / 441.1` | `16.00 / 16.61 / 16.35 / 38.37` | `6588.8 / 5810.2` | `6.61 / 5.28 GiB` |
| `NF12=lm_head_only` | `104.63 / 103.39 / - / - / - / 261.82` | `6532.6` | `505.2 / 515.7 / 295.8 / 258.9 / 178.0 / 448.2` | `15.71 / 16.30 / 16.03 / 38.89` | `6568.0 / 5810+` | `-182 MiB/GPU` |
| `NF12=all_dense, HC=0` | `112.20 / 110.74 / 109.55 / 108.98 / 109.32 / 277.50` | `6311.4` | `526.9 / 537.4 / 274.5 / 276.7 / 176.5 / 444.8` | `15.06 / 15.65 / 15.32 / 40.39` | `6556.6 / 5813.7` | `-379 MiB/GPU` |
| `NF12=all_dense, HC=1` (Full) | `115.50 / 113.91 / 112.27 / 112.11 / 112.42 / 282.73` | `6029.9` | `540.7 / 548.7 / 308.1 / 310.8 / 168.9 / 448.8` | `14.68 / 15.36 / 15.05 / 40.03` | `6230.1 / 5805.9` | `6.68 / 5.53 GiB` |

## 5. Reverted or Disabled Ablations

- **Route 1B Suffix Skip Mode (`skip`)**: Requires `.item()` host sync and breaks CUDA Graph capture on SM75 (no device-side conditional graph nodes), regressing `S4K` step time from `16.00` to `17.31 ms` (`+1.30 ms`); reverted. Zero-sync `blend` mode remains opt-in via `VLLM_SM75_HYBRID_SUFFIX_MODE=blend` (default `off`).
- **Route 1C `SPEC_TOKENS=5 / 9 / 11`**: `K=5` raises `B=4` to `451.4 tok/s` but hurts all single-stream workloads; `K=9 / 11` exceeds DFlash2 `block_size=8` (`<=7`). Kept default `K=7`.
- **ZipServ Variable-Length Bitstream vs NF12**: Saves only ~`0.75 bit/weight` theoretically (`11.34–11.50` vs `12.07–12.29`), while requiring shared-memory prefix sums and branching that prevent direct SM75 register-to-MMA feeding.
- **Earlier Reverts**: `engram cpu_offload=true` (34.5 min stall on 31 GiB RAM), `GDN_WARPS=4/2`, `VLLM_MARLIN_USE_ATOMIC_ADD=1`, `KV_CACHE_LAYOUT=BLNHC`, `DRAFT_ATTN_BACKEND=FLASHINFER`, `MAX_BATCHED_TOKENS=16384`.
