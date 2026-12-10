# Qwen4 35B-A3B · 2x2080Ti 22G

语言：[English](README.md) | 简体中文

[返回 Profile 指南](../README.zh-CN.md)

[NVFP4 权重](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) · [DFlash2 草稿](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)

| Profile | 上下文 | KV | 投机解码 | 消息 |
|---|---:|---|---|---|
| [dflash2-fp8kv-1x1M-text-image.env](nvfp4/dflash2-fp8kv-1x1M-text-image.env) | 1 x 1M | FP8 | DFlash2/7 | text+image |
| [dflash2-fp8kv-2x524K-text-image.env](nvfp4/dflash2-fp8kv-2x524K-text-image.env) | 2 x 524K | FP8 | DFlash2/7 | text+image |
| [dflash2-fp8kv-3x300K-text-image.env](nvfp4/dflash2-fp8kv-3x300K-text-image.env) | 3 x 300K | FP8 | DFlash2/7 | text+image |
| [dflash2-fp8kv-4x262K-text-image.env](nvfp4/dflash2-fp8kv-4x262K-text-image.env) | 4 x 262K | FP8 | DFlash2/7 | text+image |

以上四档面向两张 22 GiB RTX 2080 Ti（NVLink，TP2）。针对双 2080 Ti 深度无损优化增量镜像、启动脚本（`tools/serve_qwen4_2x2080ti.sh`）以及与上游 `v0.3.5-post4` 的同机双模式实测对比和 KL 验收，详见 [qwen4-2x2080ti-tp2-optimization.zh-CN.md](../../../docs/qwen4-2x2080ti-tp2-optimization.zh-CN.md)。
