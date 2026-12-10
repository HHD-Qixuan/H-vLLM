# Profile 指南（双 RTX 2080 Ti · Qwen4 专用）

语言：[English](README.md) | 简体中文

本仓库仅面向 `2x RTX 2080 Ti 22GB`（TP2）上的 `Qwen4-35B-A3B` 系列，移除了 T10 及其他模型的配置档：

- [2x2080Ti · Qwen4-35B-A3B](2x2080Ti/qwen4-35b-a3b/README.zh-CN.md)

推荐使用独立启动模板 [qwen4_2x2080ti_opt.env.example](../tools/qwen4_2x2080ti_opt.env.example) 与 `./tools/serve_qwen4_2x2080ti.sh` 启动，或通过 `./launcher.sh` 选择 `2x2080Ti/qwen4-35b-a3b/nvfp4/` 下的路线。运行 `bash tools/validate_profiles.sh` 校验本地 Profile。
