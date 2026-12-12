# SPDX-License-Identifier: Apache-2.0
"""Unified GPU capability, binary-compatibility, interconnect, and extension loader.

Replaces scattered ``get_device_capability() == (7, 5)`` checks across the codebase
with cached, architecture-aware capability predicates so H-vLLM extensions scale
cleanly from SM75 (Turing) to SM80/SM86 (Ampere), SM89 (Ada), SM90 (Hopper), and
SM100+ (Blackwell), while falling back cleanly to stock vLLM when an extension
binary does not contain code for the active GPU.
"""
from __future__ import annotations

import importlib.util
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_EXT_CACHE: dict[str, Any] = {}
_EXT_TRIED: set[str] = set()
_SM_COUNT_CACHE: dict[int, int] = {}
_INTERCONNECT_CACHE: dict[tuple[int, int | None], str] = {}


def _parse_cc(arch_str: str) -> tuple[int, int] | None:
    s = arch_str.strip().upper().replace("+PTX", "")
    if not s or "." not in s:
        return None
    parts = s.split(".", 1)
    try:
        return (int(parts[0]), int(parts[1]))
    except ValueError:
        return None


def _load_build_meta() -> tuple[tuple[str, ...], tuple[int, int] | None]:
    meta_path = Path(__file__).with_name("_build_meta.json")
    if not meta_path.is_file():
        return (), None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return (), None
    arches = tuple(str(a) for a in data.get("arches", ()))
    ptx_ccs = [
        cc for cc in (_parse_cc(str(a)) for a in data.get("ptx_arches", ()))
        if cc is not None
    ]
    ptx_min = min(ptx_ccs) if ptx_ccs else None
    return arches, ptx_min


@dataclass(frozen=True)
class ArchCaps:
    is_cuda: bool
    cc: tuple[int, int]
    sm_count: int
    is_turing: bool
    supports_native_bf16: bool
    supports_cp_async: bool
    supports_native_fp8: bool
    supports_tma: bool
    compiled_arches: tuple[str, ...]
    compiled_ptx_min: tuple[int, int] | None
    binary_compatible: bool
    kernels_enabled: bool
    tuning_enabled: bool


@lru_cache(maxsize=1)
def get_arch_caps() -> ArchCaps:
    is_cuda = bool(current_platform.is_cuda())
    if not is_cuda:
        return ArchCaps(
            is_cuda=False,
            cc=(0, 0),
            sm_count=0,
            is_turing=False,
            supports_native_bf16=False,
            supports_cp_async=False,
            supports_native_fp8=False,
            supports_tma=False,
            compiled_arches=(),
            compiled_ptx_min=None,
            binary_compatible=False,
            kernels_enabled=False,
            tuning_enabled=False,
        )

    raw_cc = current_platform.get_device_capability()
    cc = (int(raw_cc[0]), int(raw_cc[1])) if raw_cc is not None else (0, 0)
    try:
        dev = torch.cuda.current_device()
        sm_count = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    except Exception:
        sm_count = 0

    arches, ptx_min = _load_build_meta()
    cc_str = f"{cc[0]}.{cc[1]}"
    if not arches and ptx_min is None:
        # Unpackaged dev/editable mode: allow any CUDA SM75+.
        binary_compatible = cc >= (7, 5)
    else:
        binary_compatible = (cc_str in arches) or (
            ptx_min is not None and cc >= ptx_min
        )

    master_disable = os.environ.get("VLLM_HVLLM_ENABLE", "1").strip().lower() in (
        "0",
        "false",
        "off",
        "no",
    )
    kernels_enabled = (not master_disable) and (cc >= (7, 5)) and binary_compatible
    if (not master_disable) and cc >= (7, 5) and not binary_compatible:
        logger.warning_once(
            "H-vLLM native extensions were compiled for SM %s, but active GPU is SM %s. "
            "Rebuild with TORCH_CUDA_ARCH_LIST='%s' to enable H-vLLM kernels; "
            "falling back cleanly to stock vLLM.",
            list(arches),
            cc_str,
            cc_str,
        )

    tuning_raw = os.environ.get("VLLM_HVLLM_TUNING")
    if tuning_raw is None:
        tuning_raw = os.environ.get("VLLM_QWEN4_SM75_TUNING", "0")
    tuning_enabled = (not master_disable) and (
        tuning_raw.strip().lower() in ("1", "true", "on", "yes")
    )

    return ArchCaps(
        is_cuda=True,
        cc=cc,
        sm_count=sm_count,
        is_turing=(cc == (7, 5)),
        supports_native_bf16=(cc >= (8, 0)),
        supports_cp_async=(cc >= (8, 0)),
        supports_native_fp8=(cc >= (8, 9)),
        supports_tma=(cc >= (9, 0)),
        compiled_arches=arches,
        compiled_ptx_min=ptx_min,
        binary_compatible=binary_compatible,
        kernels_enabled=kernels_enabled,
        tuning_enabled=tuning_enabled,
    )


def hvllm_kernels_enabled() -> bool:
    """True when active GPU is CUDA SM75+ and matches compiled H-vLLM kernels."""
    return get_arch_caps().kernels_enabled


def hvllm_tuning_enabled() -> bool:
    """True when H-vLLM / legacy Qwen4 decode tuning flag is active."""
    return get_arch_caps().tuning_enabled


def is_turing() -> bool:
    """True only on SM75 Turing GPUs (64 KiB SMEM, no native BF16/FP8 TC)."""
    return get_arch_caps().is_turing


def supports_native_bf16() -> bool:
    return get_arch_caps().supports_native_bf16


def supports_cp_async() -> bool:
    return get_arch_caps().supports_cp_async


def supports_native_fp8() -> bool:
    return get_arch_caps().supports_native_fp8


def supports_tma() -> bool:
    return get_arch_caps().supports_tma


def get_device_sm_count(device: torch.device | None = None) -> int:
    """Cached multi-processor count for `device` (zero hot-path overhead)."""
    if not torch.cuda.is_available():
        return 0
    idx = (
        torch.cuda.current_device()
        if device is None or device.index is None
        else int(device.index)
    )
    sm_count = _SM_COUNT_CACHE.get(idx)
    if sm_count is None:
        sm_count = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm_count
    return sm_count


def dispatch_tier(num_tokens: int) -> str:
    """Canonical token-count tier separating decode, spec-verify, and prefill/batch.

    - ``m1``: single-token autoregressive decode (M == 1).
    - ``small_m``: speculative verification / small-batch decode (2 <= M <= 8).
    - ``prefill_or_batch``: prefill or high-concurrency batch (M > 8).
    """
    if num_tokens <= 1:
        return "m1"
    if num_tokens <= 8:
        return "small_m"
    return "prefill_or_batch"


def detect_interconnect(tp_size: int = 1, peer_device: int | None = None) -> str:
    """Classify multi-GPU interconnect for communication backend selection.

    Returns one of: ``single_gpu``, ``nvlink``, ``pcie_p2p``, ``host_shm``.
    """
    if tp_size <= 1 or not torch.cuda.is_available():
        return "single_gpu"
    local_dev = torch.cuda.current_device()
    peer = peer_device if peer_device is not None else (1 - local_dev if tp_size == 2 else None)
    key = (local_dev, peer)
    cached = _INTERCONNECT_CACHE.get(key)
    if cached is not None:
        return cached

    kind = "host_shm"
    if peer is not None and peer != local_dev and peer < torch.cuda.device_count():
        try:
            can_p2p = bool(torch.cuda.can_device_access_peer(local_dev, peer))
        except Exception:
            can_p2p = False
        if can_p2p:
            # Distinguish NVLink vs PCIe P2P via CUDA P2P native-atomic attribute
            # when ctypes libcudart is available; default to pcie_p2p otherwise.
            kind = "pcie_p2p"
            try:
                import ctypes

                cudart = ctypes.CDLL("libcudart.so")
                val = ctypes.c_int(0)
                # cudaDevP2PAttrNativeAtomicSupported == 3
                rc = cudart.cudaDeviceGetP2PAttribute(
                    ctypes.byref(val), ctypes.c_int(3), ctypes.c_int(local_dev), ctypes.c_int(peer)
                )
                if rc == 0 and val.value > 0:
                    kind = "nvlink"
            except Exception:
                pass
    _INTERCONNECT_CACHE[key] = kind
    return kind


def load_hvllm_extension(
    name: str,
    anchor_file: str | Path,
    filename: str | None = None,
    *,
    env_var: str | None = None,
    env_default: str = "1",
    min_sm_count: int = 1,
):
    """Load and cache a compiled H-vLLM CUDA extension next to ``anchor_file``.

    Returns ``None`` cleanly when disabled by env var, GPU is incompatible, SM count
    is below ``min_sm_count``, or the ``.so`` is absent — allowing callers to fall
    back seamlessly to stock vLLM kernels.
    """
    if name in _EXT_TRIED:
        return _EXT_CACHE.get(name)
    _EXT_TRIED.add(name)

    if env_var is not None:
        val = os.environ.get(env_var, env_default).strip().lower()
        if val in ("0", "false", "off", "no"):
            return None

    caps = get_arch_caps()
    if not caps.kernels_enabled:
        return None
    if min_sm_count > 1 and caps.sm_count < min_sm_count:
        logger.info_once(
            "Skipping %s: active GPU has %d SMs (< required %d SMs).",
            name,
            caps.sm_count,
            min_sm_count,
        )
        return None

    so_name = filename or f"{name}.so"
    so_path = Path(anchor_file).with_name(so_name)
    if not so_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(name, str(so_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _EXT_CACHE[name] = mod
    return mod
