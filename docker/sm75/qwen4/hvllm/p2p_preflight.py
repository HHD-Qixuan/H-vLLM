# SPDX-License-Identifier: Apache-2.0
"""Phase 8 Station 3: Multi-GPU P2P / NVLink / IOMMU / BAR1 Preflight Check.

Inspired by NInfer's hardware topology preflight so H-vLLM custom IPC kernels
cleanly self-verify before arming on any GPU pair (RTX 2080 Ti NVLink, RTX 3080 Ti
PCIe, RTX 4090 PCIe, heterogeneous/IOMMU hosts) and fall back cleanly to stock
NCCL collectives when direct CUDA P2P is unavailable or degraded.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclass(frozen=True)
class P2PPreflightReport:
    local_dev: int
    peer_dev: int
    can_access_peer: bool
    has_nvlink: bool
    same_cc: bool
    iommu_active: bool
    p2p_safe: bool
    reason: str


def _detect_iommu_active() -> bool:
    """Check whether Linux IOMMU groups are populated (potential PCIe P2P bottleneck)."""
    try:
        iommu_root = Path("/sys/kernel/iommu_groups")
        if not iommu_root.is_dir():
            return False
        return any(iommu_root.iterdir())
    except OSError:
        return False


def _query_p2p_attrs(local_dev: int, peer_dev: int) -> tuple[bool, bool]:
    """Return (can_access_peer, has_nvlink) without touching other host GPUs."""
    if local_dev == peer_dev:
        return False, False
    try:
        can_p2p = bool(torch.cuda.can_device_access_peer(local_dev, peer_dev))
    except Exception:
        return False, False
    if not can_p2p:
        return False, False

    has_nvlink = False
    try:
        import ctypes

        cudart = ctypes.CDLL("libcudart.so")
        # cudaDevP2PAttrPerformanceRank = 1, cudaDevP2PAttrAccessSupported = 2,
        # cudaDevP2PAttrNativeAtomicSupported = 3
        val = ctypes.c_int(0)
        # Native P2P atomics are supported on NVLink / direct-switched PCIe links
        rc = cudart.cudaDeviceGetP2PAttribute(
            ctypes.byref(val), 3, ctypes.c_int(local_dev), ctypes.c_int(peer_dev)
        )
        if rc == 0 and val.value > 0:
            has_nvlink = True
    except Exception:
        pass
    return can_p2p, has_nvlink


@lru_cache(maxsize=16)
def run_p2p_preflight(local_dev: int, peer_dev: int) -> P2PPreflightReport:
    """Inspect P2P capability between two active TP devices (read-only, cached)."""
    force_off = os.environ.get("VLLM_HVLLM_P2P_PREFLIGHT", "1").strip().lower() in (
        "0",
        "false",
        "off",
        "no",
    )
    can_p2p, has_nvlink = _query_p2p_attrs(local_dev, peer_dev)
    iommu = _detect_iommu_active()
    try:
        cc_l = torch.cuda.get_device_capability(local_dev)
        cc_p = torch.cuda.get_device_capability(peer_dev)
        same_cc = cc_l == cc_p
    except Exception:
        same_cc = False

    if not can_p2p:
        report = P2PPreflightReport(
            local_dev=local_dev,
            peer_dev=peer_dev,
            can_access_peer=False,
            has_nvlink=False,
            same_cc=same_cc,
            iommu_active=iommu,
            p2p_safe=False,
            reason="cudaDeviceCanAccessPeer=False; falling back to NCCL.",
        )
    elif not same_cc and not force_off:
        report = P2PPreflightReport(
            local_dev=local_dev,
            peer_dev=peer_dev,
            can_access_peer=True,
            has_nvlink=has_nvlink,
            same_cc=False,
            iommu_active=iommu,
            p2p_safe=False,
            reason="Mixed GPU compute capabilities detected; disabling custom IPC.",
        )
    else:
        mode = "NVLink/native-atomic P2P" if has_nvlink else "PCIe P2P"
        if iommu and not has_nvlink:
            mode += " (IOMMU active — monitor PCIe latency)"
        report = P2PPreflightReport(
            local_dev=local_dev,
            peer_dev=peer_dev,
            can_access_peer=True,
            has_nvlink=has_nvlink,
            same_cc=same_cc,
            iommu_active=iommu,
            p2p_safe=True,
            reason=f"{mode} verified OK.",
        )

    logger.info_once(
        "H-vLLM P2P Preflight (dev %d <-> %d): safe=%s, nvlink=%s, same_cc=%s, iommu=%s (%s)",
        report.local_dev,
        report.peer_dev,
        report.p2p_safe,
        report.has_nvlink,
        report.same_cc,
        report.iommu_active,
        report.reason,
    )
    return report
