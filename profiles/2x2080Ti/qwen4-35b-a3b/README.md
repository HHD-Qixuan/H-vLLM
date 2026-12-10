# Qwen4 35B-A3B · 2x2080Ti 22GB

Language: English | [简体中文](README.zh-CN.md)

[Back to Profile guide](../README.md)

[NVFP4 weights](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [DFlash2 draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

| Profile | Context | KV | Speculative decoding | Messages |
|---|---:|---|---|---|
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4/dflash2-fp8kv-1x1M-text-image.env) | 1 x 1M | FP8 | DFlash2/7 | text+image |
| [dflash2-fp8kv-2x524K-text-image.env](nvfp4/dflash2-fp8kv-2x524K-text-image.env) | 2 x 524K | FP8 | DFlash2/7 | text+image |
| [dflash2-fp8kv-3x300K-text-image.env](nvfp4/dflash2-fp8kv-3x300K-text-image.env) | 3 x 300K | FP8 | DFlash2/7 | text+image |
| [dflash2-fp8kv-4x262K-text-image.env](nvfp4/dflash2-fp8kv-4x262K-text-image.env) | 4 x 262K | FP8 | DFlash2/7 | text+image |

These four profiles target two 22 GiB RTX 2080 Ti GPUs with NVLink and TP2. For this fork's `v0.3.5-post4` lossless optimization overlay, portable launcher (`tools/serve_qwen4_2x2080ti.sh`), side-by-side benchmarks vs upstream `v0.3.5-post4`, and KL audit, see [qwen4-2x2080ti-tp2-optimization.md](../../../docs/qwen4-2x2080ti-tp2-optimization.md).
