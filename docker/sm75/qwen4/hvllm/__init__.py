# SPDX-License-Identifier: Apache-2.0
"""H-vLLM cross-architecture capability, extension loading, and dispatch registry."""
from __future__ import annotations

from vllm.hvllm.arch_caps import (
    ArchCaps,
    detect_interconnect,
    dispatch_tier,
    get_arch_caps,
    get_device_sm_count,
    hvllm_kernels_enabled,
    hvllm_tuning_enabled,
    is_turing,
    load_hvllm_extension,
    supports_cp_async,
    supports_native_bf16,
    supports_native_fp8,
    supports_tma,
)

__all__ = [
    "ArchCaps",
    "detect_interconnect",
    "dispatch_tier",
    "get_arch_caps",
    "get_device_sm_count",
    "hvllm_kernels_enabled",
    "hvllm_tuning_enabled",
    "is_turing",
    "load_hvllm_extension",
    "supports_cp_async",
    "supports_native_bf16",
    "supports_native_fp8",
    "supports_tma",
]
