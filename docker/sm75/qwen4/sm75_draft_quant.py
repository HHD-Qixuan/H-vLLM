# SPDX-License-Identifier: Apache-2.0
"""Phase 7 Step 2: SM75 Draft-Only W8A16 Tensor Core Quantization Engine.

Applied strictly to the DFlash2 draft model (PrunedDraftLMHead and 5-layer backbone).
Target model weights and verification remain 100% mathematically lossless over the full
248,320-token NF12 vocabulary.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from vllm.hvllm.arch_caps import get_device_sm_count, load_hvllm_extension
from vllm.logger import init_logger
from vllm.model_executor.layers.nf12_linear import _ensure_scratch, _ensure_ws

logger = init_logger(__name__)

_EXT = None
_TRIED = False
_LMH_WS: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_DRAFT_W8_V2_ENABLED = os.environ.get("VLLM_HVLLM_DRAFT_W8_V2", "1") != "0"


def get_draft_lmhead_quant_mode() -> str:
    mode = os.environ.get("VLLM_DFLASH2_LMHEAD_QUANT", "w8").strip().lower()
    if mode in ("q8", "w8", "int8"):
        return "w8"
    return "off"


def get_draft_backbone_quant_mode() -> str:
    mode = os.environ.get("VLLM_DFLASH2_BACKBONE_QUANT", "w8").strip().lower()
    if mode in ("q8", "w8", "int8"):
        return "w8"
    return "off"


def get_draft_quant_ext():
    global _EXT, _TRIED
    if _TRIED:
        return _EXT
    _TRIED = True
    _EXT = load_hvllm_extension("sm75_draft_quant_ext", __file__)
    return _EXT


def _ensure_lmh_ws(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    bufs = _LMH_WS.get(idx)
    if bufs is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Draft quant lmhead workspace must be allocated before capture")
        sm_count = get_device_sm_count(device) or 68
        num_ctas = max(4, (min(sm_count * 2, 256) // 4) * 4)
        ws_vals = torch.empty((num_ctas, 32, 16), dtype=torch.float32, device=device)
        ws_pos = torch.empty((num_ctas, 32, 16), dtype=torch.int32, device=device)
        bufs = (ws_vals, ws_pos)
        _LMH_WS[idx] = bufs
    return bufs


@dataclass
class DraftQuantWeight:
    packed: torch.Tensor
    scales: torch.Tensor
    N: int
    K: int
    warps: int
    split_k: int


def encode_draft_quant(
    w: torch.Tensor, mode: str, *, need_prefill_scratch: bool = True
) -> DraftQuantWeight | None:
    if mode != "w8":
        return None
    ext = get_draft_quant_ext()
    if ext is None or torch.cuda.is_current_stream_capturing():
        return None
    if not (w.is_cuda and w.dtype == torch.float16 and w.ndim == 2 and w.is_contiguous()):
        return None
    N, K = int(w.shape[0]), int(w.shape[1])
    if N < 16 or (N % 16) != 0 or K < 32 or (K % 32) != 0:
        return None

    _ensure_ws(w.device)
    if need_prefill_scratch:
        _ensure_scratch(w.device)
    else:
        _ensure_lmh_ws(w.device)

    with torch.no_grad():
        packed, scales = ext.encode_w8(w)

    if N >= 5120:
        warps, split_k = 2, 1
    elif N < 1024 and K >= 2048:
        warps, split_k = 4, 4
    elif N == 2048 and K >= 3072:
        warps, split_k = 4, 2
    else:
        warps, split_k = 4, 1

    return DraftQuantWeight(
        packed=packed,
        scales=scales,
        N=N,
        K=K,
        warps=warps,
        split_k=split_k,
    )


def draft_quant_linear(
    x: torch.Tensor,
    dq_w: DraftQuantWeight,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    ext = get_draft_quant_ext()
    assert ext is not None
    orig_shape = x.shape
    N, K = dq_w.N, dq_w.K
    x_2d = x if x.ndim == 2 else x.reshape(-1, K)
    M = int(x_2d.shape[0])
    if M == 0:
        return torch.empty((*orig_shape[:-1], N), dtype=x.dtype, device=x.device)

    if M <= 32:
        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        if _DRAFT_W8_V2_ENABLED and M >= 9 and hasattr(ext, "w8_linear_medm_v2"):
            ws, td = _ensure_ws(x.device)
            n_ctas = (N + 63) // 64
            if N <= 2048 and K > 2048 and n_ctas * 8 * M * 64 <= ws.numel():
                sk = 8
            elif N <= 4096 and n_ctas * 4 * M * 64 <= ws.numel():
                sk = 4
            elif n_ctas * 2 * M * 64 <= ws.numel():
                sk = 2
            else:
                sk = 1
            ext.w8_linear_medm_v2(
                x_c, dq_w.packed, dq_w.scales, bias, y, N, K, sk,
                ws if sk > 1 else None, td if sk > 1 else None,
            )
            return y if len(orig_shape) == 2 else y.reshape(*orig_shape[:-1], N)
        sk = dq_w.split_k if M <= 8 else (2 if (M <= 16 and dq_w.split_k >= 2) else 1)
        ws, td = _ensure_ws(x.device) if sk > 1 else (None, None)
        ext.w8_linear_sm75(x_c, dq_w.packed, dq_w.scales, bias, y, N, K, dq_w.warps, sk, ws, td)
        return y if len(orig_shape) == 2 else y.reshape(*orig_shape[:-1], N)

    # M > 32 (prefill context KV projection): decode into shared scratch + cuBLAS GEMM.
    # Layers larger than the shared 16M-elem scratch (e.g. draft fc [2048, 10240]) use a
    # transient prefill-only buffer (never executed inside CUDA graph decode capture).
    scratch = _ensure_scratch(dq_w.packed.device, N * K)
    if N * K <= scratch.numel():
        w_dec = scratch[: N * K].view(N, K)
    else:
        w_dec = torch.empty((N, K), dtype=torch.float16, device=dq_w.packed.device)
    ext.decode_w8_into(dq_w.packed, dq_w.scales, w_dec)
    y = F.linear(x_2d, w_dec, bias)
    return y if len(orig_shape) == 2 else y.reshape(*orig_shape[:-1], N)


def draft_quant_lmhead_topk16(
    x: torch.Tensor,
    dq_w: DraftQuantWeight,
    local_d2t: torch.Tensor | None,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (values [M, k] float32, global_ids [M, k] int64)."""
    ext = get_draft_quant_ext()
    assert ext is not None
    x_2d = x if x.ndim == 2 else x.reshape(-1, dq_w.K)
    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
    M = int(x_c.shape[0])
    ws_vals, ws_pos = _ensure_lmh_ws(x_c.device)
    if M <= 32:
        if _DRAFT_W8_V2_ENABLED and M >= 9 and hasattr(ext, "w8_lmhead_topk16_v2"):
            return ext.w8_lmhead_topk16_v2(x_c, dq_w.packed, dq_w.scales, local_d2t, ws_vals, ws_pos, dq_w.N, dq_w.K, k)
        return ext.w8_lmhead_topk16(x_c, dq_w.packed, dq_w.scales, local_d2t, ws_vals, ws_pos, dq_w.N, dq_w.K, k)
    vals_list, ids_list = [], []
    for r0 in range(0, M, 32):
        v_c, i_c = ext.w8_lmhead_topk16(x_c[r0 : r0 + 32], dq_w.packed, dq_w.scales, local_d2t, ws_vals, ws_pos, dq_w.N, dq_w.K, k)
        vals_list.append(v_c)
        ids_list.append(i_c)
    return torch.cat(vals_list, dim=0), torch.cat(ids_list, dim=0)
