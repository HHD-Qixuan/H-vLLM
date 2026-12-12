# SPDX-License-Identifier: Apache-2.0
"""Runtime bridge for SM75 TP2 NVLink CUDA-IPC fused ops."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist

from vllm.distributed import get_tp_group
from vllm.hvllm.arch_caps import hvllm_kernels_enabled, load_hvllm_extension
from vllm.logger import init_logger

logger = init_logger(__name__)

_EXT = None
_INIT_DONE = False
_READY = False
_HC_TP2_PTRS: tuple[int, int, int, int, int, int, int] | None = None
_M1_HC_PTRS: tuple[int, int, int, int, int, int, int, int, int] | None = None
_SM_HC_PTRS: tuple[int, int, int, int, int, int, int, int, int, int] | None = None
_LMH_CAND_PTRS: tuple[int, int, int, int, int, int] | None = None
_PREPUSH_PTRS: tuple[int, int, int] | None = None
_PREPUSH_ARMED: bool = False
_PREPUSH_PENDING: bool = False
_SM_PREPUSH_ARMED: bool = False
_SM_PREPUSH_PENDING: bool = False
_MAX_AG_BYTES = 8 * 1024 * 1024  # 8 MiB/slot -> covers M<=32 x 124,160 fp16
_IPC_FUSED_ENABLED = os.environ.get("VLLM_SM75_IPC_FUSED", "1") != "0"
_IPC_ALLGATHER_ENABLED = os.environ.get("VLLM_SM75_IPC_ALLGATHER", "1") != "0"
_IPC_DFLASH2_SYNC_ENABLED = os.environ.get("VLLM_DFLASH2_SM75_IPC_SCALE_SYNC", "1") != "0"
_IPC_EPILOGUE_PREPUSH_ENABLED = os.environ.get("VLLM_SM75_EPILOGUE_PREPUSH", "1") != "0"


def _load_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    _EXT = load_hvllm_extension("sm75_ipc_ops_ext", __file__)
    return _EXT


def ensure_sm75_ipc_ready() -> bool:
    """Lazily initialize TP2 P2P/NVLink IPC workspace in lockstep on both TP ranks."""
    global _INIT_DONE, _READY
    if _INIT_DONE:
        return _READY
    if torch.cuda.is_current_stream_capturing():
        return False
    _INIT_DONE = True
    if not _IPC_FUSED_ENABLED or not hvllm_kernels_enabled():
        return False

    try:
        tp_group = get_tp_group()
        if tp_group.world_size != 2:
            return False
        ext = _load_ext()
        if ext is None:
            return False

        rank = tp_group.rank_in_group
        local_dev = torch.cuda.current_device()
        handle_bytes = ext.alloc_workspace(rank, local_dev, _MAX_AG_BYTES)

        gathered = [None, None]
        dist.all_gather_object(
            gathered,
            (rank, local_dev, handle_bytes),
            group=tp_group.cpu_group,
        )
        peer_info = gathered[1 - rank]
        assert peer_info is not None
        peer_rank, peer_dev, peer_handle = peer_info
        assert peer_rank == 1 - rank

        from vllm.hvllm.p2p_preflight import run_p2p_preflight

        pf = run_p2p_preflight(local_dev, peer_dev)
        pf_all = [None, None]
        dist.all_gather_object(pf_all, pf.p2p_safe, group=tp_group.cpu_group)
        if not all(pf_all):
            ext.shutdown()
            logger.warning(
                "H-vLLM P2P preflight blocked custom IPC (%s); falling back to NCCL.",
                pf.reason,
            )
            return False

        ok = bool(ext.open_peer_handle(peer_dev, peer_handle))
        ok_all = [None, None]
        dist.all_gather_object(ok_all, ok, group=tp_group.cpu_group)
        if not all(ok_all):
            ext.shutdown()
            logger.warning("SM75 TP2 IPC peer open failed on at least one rank; disabled.")
            return False

        dist.barrier(group=tp_group.cpu_group)
        _READY = bool(ext.is_ready())
        if _READY:
            logger.info_once(
                "P1 SM75 TP2 NVLink IPC fused ops ACTIVE (rank=%d, dev=%d, peer=%d, ag_slot=%d MiB).",
                rank,
                local_dev,
                peer_dev,
                _MAX_AG_BYTES // (1024 * 1024),
            )
        return _READY
    except Exception as exc:
        logger.warning("SM75 TP2 IPC init failed (%s); falling back.", exc)
        return False


def sm75_ipc_ready() -> bool:
    return _READY and _EXT is not None


def ipc_allreduce_hc_combine_norm(
    x_local: torch.Tensor,
    residual: torch.Tensor,
    injection: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _EXT.ipc_allreduce_hc_combine_norm(x_local, residual, injection, norm_weight, eps)


def ipc_allreduce_hc_combine(
    x_local: torch.Tensor,
    residual: torch.Tensor,
    injection: torch.Tensor | None,
) -> torch.Tensor:
    return _EXT.ipc_allreduce_hc_combine(x_local, residual, injection)


def can_use_ipc_allgather_2d(src: torch.Tensor) -> bool:
    if not _READY or _EXT is None or not _IPC_ALLGATHER_ENABLED:
        return False
    if not (src.is_cuda and src.is_contiguous() and src.dim() == 2):
        return False
    row_bytes = src.shape[1] * src.element_size()
    if row_bytes <= 0 or (row_bytes % 16) != 0:
        return False
    return src.shape[0] * row_bytes <= _MAX_AG_BYTES


def ipc_allgather_2d(src: torch.Tensor) -> torch.Tensor:
    return _EXT.ipc_allgather_2d(src)


def can_use_ipc_topk1(local_val: torch.Tensor, local_id: torch.Tensor) -> bool:
    if not _READY or _EXT is None or not _IPC_ALLGATHER_ENABLED:
        return False
    return (
        local_val.is_cuda
        and local_id.is_cuda
        and local_val.dtype == torch.float16
        and local_id.dtype == torch.int64
        and 0 < local_val.numel() <= 64
        and local_id.numel() == local_val.numel()
    )


def ipc_tp2_topk1_reduce(
    local_val: torch.Tensor,
    local_id: torch.Tensor,
    scale: float,
    soft_cap: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    cap = float(soft_cap) if soft_cap is not None else 0.0
    return _EXT.ipc_tp2_topk1_reduce(local_val, local_id, float(scale), cap)


def can_use_ipc_topk_merge(local_val: torch.Tensor, local_id: torch.Tensor) -> bool:
    if not _READY or _EXT is None or not _IPC_ALLGATHER_ENABLED:
        return False
    return (
        hasattr(_EXT, "ipc_tp2_topk_merge")
        and local_val.is_cuda
        and local_id.is_cuda
        and local_val.dim() == 2
        and local_id.dim() == 2
        and local_val.shape == local_id.shape
        and local_val.dtype in (torch.float16, torch.float32)
        and local_id.dtype == torch.int64
        and 1 <= local_val.shape[0] <= 32
        and 1 <= local_val.shape[1] <= 16
    )


def ipc_tp2_topk_merge(
    local_val: torch.Tensor,
    local_id: torch.Tensor,
    scale: float,
    soft_cap: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    cap = float(soft_cap) if soft_cap is not None else 0.0
    return _EXT.ipc_tp2_topk_merge(local_val, local_id, float(scale), cap)


def ipc_tp2_topk1_reduce_f32_into(
    local_val: torch.Tensor,
    local_id: torch.Tensor,
    out_val: torch.Tensor,
    out_id: torch.Tensor,
) -> None:
    _EXT.ipc_tp2_topk1_reduce_f32_into(local_val, local_id, out_val, out_id)


def can_use_ipc_dflash2_sync_scales(
    payload: torch.Tensor, scales: torch.Tensor
) -> bool:
    if not _READY or _EXT is None or not _IPC_DFLASH2_SYNC_ENABLED:
        return False
    return (
        hasattr(_EXT, "ipc_tp2_dflash2_sync_scales")
        and payload.is_cuda
        and payload.is_contiguous()
        and payload.dtype == torch.float16
        and scales.is_cuda
        and scales.is_contiguous()
        and scales.dtype == torch.float32
        and 0 < scales.numel() <= 64
        and payload.numel() == scales.numel() * payload.shape[-1]
    )


def ipc_tp2_dflash2_sync_scales(
    payload: torch.Tensor, scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return _EXT.ipc_tp2_dflash2_sync_scales(payload, scales)


def get_hc_tp2_ptrs() -> tuple[int, int, int, int, int, int, int] | None:
    global _HC_TP2_PTRS
    if _HC_TP2_PTRS is not None:
        return _HC_TP2_PTRS
    if not _READY or _EXT is None or not hasattr(_EXT, "get_hc_tp2_ptrs"):
        return None
    _HC_TP2_PTRS = tuple(int(v) for v in _EXT.get_hc_tp2_ptrs())
    return _HC_TP2_PTRS


def get_m1_hc_ptrs() -> tuple[int, int, int, int, int, int, int, int, int] | None:
    global _M1_HC_PTRS
    if _M1_HC_PTRS is not None:
        return _M1_HC_PTRS
    if not _READY or _EXT is None or not hasattr(_EXT, "get_m1_hc_ptrs"):
        return None
    _M1_HC_PTRS = tuple(int(v) for v in _EXT.get_m1_hc_ptrs())
    return _M1_HC_PTRS


def get_sm_hc_ptrs() -> tuple[int, int, int, int, int, int, int, int, int, int] | None:
    global _SM_HC_PTRS
    if _SM_HC_PTRS is not None:
        return _SM_HC_PTRS
    if not _READY or _EXT is None or not hasattr(_EXT, "get_sm_hc_ptrs"):
        return None
    _SM_HC_PTRS = tuple(int(v) for v in _EXT.get_sm_hc_ptrs())
    return _SM_HC_PTRS


def get_lmh_cand_ptrs() -> tuple[int, int, int, int, int, int] | None:
    global _LMH_CAND_PTRS
    if _LMH_CAND_PTRS is not None:
        return _LMH_CAND_PTRS
    if not _READY or _EXT is None or not hasattr(_EXT, "get_lmh_cand_ptrs"):
        return None
    _LMH_CAND_PTRS = tuple(int(v) for v in _EXT.get_lmh_cand_ptrs())
    return _LMH_CAND_PTRS


def get_prepush_ptrs() -> tuple[int, int, int] | None:
    global _PREPUSH_PTRS
    if _PREPUSH_PTRS is not None:
        return _PREPUSH_PTRS
    if (
        not _READY
        or _EXT is None
        or not _IPC_EPILOGUE_PREPUSH_ENABLED
        or not hasattr(_EXT, "get_prepush_ptrs")
    ):
        return None
    _PREPUSH_PTRS = tuple(int(v) for v in _EXT.get_prepush_ptrs())
    return _PREPUSH_PTRS


def arm_epilogue_prepush() -> bool:
    global _PREPUSH_ARMED, _PREPUSH_PENDING
    if _PREPUSH_PENDING or get_prepush_ptrs() is None:
        _PREPUSH_ARMED = False
        return False
    _PREPUSH_ARMED = True
    return True


def disarm_epilogue_prepush() -> None:
    global _PREPUSH_ARMED
    _PREPUSH_ARMED = False


def consume_epilogue_prepush_ptrs() -> tuple[int, int] | None:
    global _PREPUSH_ARMED, _PREPUSH_PENDING
    if not _PREPUSH_ARMED:
        return None
    ptrs = get_prepush_ptrs()
    if ptrs is None:
        _PREPUSH_ARMED = False
        return None
    _PREPUSH_ARMED = False
    _PREPUSH_PENDING = True
    return (ptrs[0], ptrs[2])


def consume_prepush_pending() -> bool:
    global _PREPUSH_PENDING
    if _PREPUSH_PENDING:
        _PREPUSH_PENDING = False
        return True
    return False


def arm_sm_epilogue_prepush() -> bool:
    global _SM_PREPUSH_ARMED, _SM_PREPUSH_PENDING
    if (
        not _IPC_EPILOGUE_PREPUSH_ENABLED
        or os.environ.get("VLLM_SM75_HC_FUSED_1K", "1") == "0"
        or os.environ.get("VLLM_SM75_HC_TP2", "1") == "0"
        or os.environ.get("VLLM_SM75_NF12_HC", "1") == "0"
        or _SM_PREPUSH_PENDING
        or get_sm_hc_ptrs() is None
    ):
        _SM_PREPUSH_ARMED = False
        return False
    _SM_PREPUSH_ARMED = True
    return True


def disarm_sm_epilogue_prepush() -> None:
    global _SM_PREPUSH_ARMED
    _SM_PREPUSH_ARMED = False


def consume_sm_epilogue_prepush_ptrs() -> tuple[int, int] | None:
    global _SM_PREPUSH_ARMED, _SM_PREPUSH_PENDING
    if not _SM_PREPUSH_ARMED:
        return None
    ptrs = get_sm_hc_ptrs()
    if ptrs is None:
        _SM_PREPUSH_ARMED = False
        return None
    _SM_PREPUSH_ARMED = False
    _SM_PREPUSH_PENDING = True
    return (ptrs[5], ptrs[7])


def consume_sm_prepush_pending() -> bool:
    global _SM_PREPUSH_PENDING
    if _SM_PREPUSH_PENDING:
        _SM_PREPUSH_PENDING = False
        return True
    return False


def ipc_allreduce_hc_combine_norm_prepushed(
    x_local: torch.Tensor,
    residual: torch.Tensor,
    injection: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    logger.info_once(
        "Phase 4 Track C1 SM75 GEMV Epilogue Direct NVLink IPC Prepush ACTIVE (M=1, 0-ULP)."
    )
    return _EXT.ipc_allreduce_hc_combine_norm_prepushed(
        x_local, residual, injection, norm_weight, eps
    )


def ipc_allreduce_hc_combine_prepushed(
    x_local: torch.Tensor,
    residual: torch.Tensor,
    injection: torch.Tensor | None,
) -> torch.Tensor:
    return _EXT.ipc_allreduce_hc_combine_prepushed(x_local, residual, injection)
