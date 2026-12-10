# SPDX-License-Identifier: Apache-2.0
"""Route 2 SM75 Bit-Exact 0-ULP Lossless FP16-NF12 Linear Engine.

Compresses BF16-origin FP16 dense weights to ~12.2 bits/weight (0-ULP bit-exact
via escape table) and executes register-fused GEMV (M=1) and native SM75
mma.sync.m16n8k8 Tensor Core MMA (2<=M<=32) with zero VRAM write-back.
For M > 32 (prefill), decodes into a shared reusable FP16 scratch buffer and
delegates to cuBLAS F.linear.

Controlled by VLLM_SM75_NF12_MODE:
  - "off"          : disabled (default)
  - "lm_head_only" : compress target ParallelLMHead + DFlash2 PrunedDraftLMHead only (0% PP impact)
  - "all_dense"    : compress lm_head + GDN qkvz_ba/out + QSA q/k/v/o + shared_expert + DFlash2 dense
"""
from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_NF12_EXT = None
_NF12_TRIED = False
_NF12_WS: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_NF12_SCRATCH: dict[int, torch.Tensor] = {}
_NF12_STATS: dict[int, list[int]] = {}  # [count, raw_bytes, comp_bytes]

# 16M FP16 elements = 32 MiB shared prefill decode scratch (covers 6176x2048 in 1 shot)
_PREFILL_SCRATCH_ELEMS = 16 * 1024 * 1024


def get_nf12_mode() -> str:
    mode = os.environ.get("VLLM_SM75_NF12_MODE", "off").strip().lower()
    if mode in ("", "0", "off", "false", "none"):
        return "off"
    if mode in ("lm_head", "lm_head_only", "head"):
        return "lm_head_only"
    if mode in ("all", "all_dense", "1", "true", "on"):
        return "all_dense"
    return "off"


def get_nf12_ext():
    global _NF12_EXT, _NF12_TRIED
    if _NF12_TRIED:
        return _NF12_EXT
    _NF12_TRIED = True
    if get_nf12_mode() == "off":
        return None
    if not current_platform.is_cuda() or current_platform.get_device_capability() != (7, 5):
        return None
    so_path = Path(__file__).with_name("nf12_sm75_ext.so")
    if not so_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("nf12_sm75_ext", str(so_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _NF12_EXT = mod
    logger.info_once(
        "Route 2 SM75 0-ULP FP16-NF12 lossless weight compression ACTIVE (mode=%s).",
        get_nf12_mode(),
    )
    return _NF12_EXT


def _ensure_ws(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    bufs = _NF12_WS.get(idx)
    if bufs is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("NF12 workspace must be allocated before CUDA graph capture")
        ws = torch.empty((4 * 32 * 8192,), dtype=torch.float32, device=device)
        td = torch.zeros((8192,), dtype=torch.int32, device=device)
        bufs = (ws, td)
        _NF12_WS[idx] = bufs
    return bufs


def _ensure_scratch(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _NF12_SCRATCH.get(idx)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("NF12 prefill scratch must be allocated before CUDA graph capture")
        buf = torch.empty((_PREFILL_SCRATCH_ELEMS,), dtype=torch.float16, device=device)
        _NF12_SCRATCH[idx] = buf
    return buf


@dataclass
class NF12Weight:
    packed: torch.Tensor
    escapes: torch.Tensor
    exp_base: int
    N: int
    K: int
    # Shape-tuned dispatch params from strictly L2-cold SM75 microbenchmarks
    gemv_rpc: int
    gemv_warps: int
    mma_warps: int
    mma_split_k: int


def can_encode_nf12(w: torch.Tensor) -> bool:
    return (
        w.is_cuda
        and w.dtype == torch.float16
        and w.ndim == 2
        and w.is_contiguous()
        and w.shape[0] >= 16
        and w.shape[1] >= 64
        and w.shape[0] % 16 == 0
        and w.shape[1] % 64 == 0
    )


def encode_nf12(w: torch.Tensor, *, need_prefill_scratch: bool = True) -> NF12Weight | None:
    ext = get_nf12_ext()
    if ext is None or not can_encode_nf12(w) or torch.cuda.is_current_stream_capturing():
        return None
    N, K = int(w.shape[0]), int(w.shape[1])
    _ensure_ws(w.device)
    if need_prefill_scratch:
        _ensure_scratch(w.device)

    with torch.no_grad():
        packed, escapes, exp_base = ext.encode_fp16(w)

    # Shape-optimal configs verified on RTX 2080 Ti (strictly >=24MB L2-cold real Qwen4 weights)
    if N >= 65536:
        gemv_rpc, gemv_warps = 4, 4
    elif N >= 1024:
        gemv_rpc, gemv_warps = 4, 2
    else:
        gemv_rpc, gemv_warps = 4, 4

    kb = K // 64
    if N >= 16384:
        mma_warps, mma_split_k = 8, 1
    elif N >= 5120 and K >= 1024:
        mma_warps, mma_split_k = 2, 1
    elif N >= 1024 and K >= 1024:
        mma_warps, mma_split_k = 4, 1
    elif N < 1024 and K >= 2048 and (N // 16) <= 512 and kb >= 32:
        mma_warps, mma_split_k = 8, 4
    elif K < 1024:
        mma_warps, mma_split_k = 8, 1
    else:
        mma_warps, mma_split_k = 4, 1

    idx = w.device.index if w.device.index is not None else 0
    st = _NF12_STATS.setdefault(idx, [0, 0, 0])
    st[0] += 1
    st[1] += N * K * 2
    st[2] += int(packed.numel()) + int(escapes.numel()) * 2
    if st[0] in (1, 10, 50, 150, 250):
        saved_mib = (st[1] - st[2]) / (1024 * 1024)
        logger.info(
            "Route 2 NF12 [dev%d]: compressed %d layers (%.1f -> %.1f MiB, saved %.1f MiB, %.2f%%).",
            idx,
            st[0],
            st[1] / (1024 * 1024),
            st[2] / (1024 * 1024),
            saved_mib,
            100.0 * st[2] / max(1, st[1]),
        )

    return NF12Weight(
        packed=packed,
        escapes=escapes,
        exp_base=int(exp_base),
        N=N,
        K=K,
        gemv_rpc=gemv_rpc,
        gemv_warps=gemv_warps,
        mma_warps=mma_warps,
        mma_split_k=mma_split_k,
    )


def nf12_decode_to_scratch(nf12_w: NF12Weight) -> torch.Tensor:
    ext = get_nf12_ext()
    assert ext is not None
    N, K = nf12_w.N, nf12_w.K
    assert N * K <= _PREFILL_SCRATCH_ELEMS, f"Weight {(N, K)} exceeds prefill scratch"
    scratch = _ensure_scratch(nf12_w.packed.device)
    w_view = scratch[: N * K].view(N, K)
    ext.decode_fp16_into(nf12_w.packed, nf12_w.escapes, nf12_w.exp_base, 0, N, K, w_view)
    return w_view


def nf12_linear(
    x: torch.Tensor,
    nf12_w: NF12Weight,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    ext = get_nf12_ext()
    assert ext is not None
    orig_shape = x.shape
    N, K = nf12_w.N, nf12_w.K
    x_2d = x if x.ndim == 2 else x.reshape(-1, K)
    M = int(x_2d.shape[0])
    if M == 0:
        return torch.empty((*orig_shape[:-1], N), dtype=x.dtype, device=x.device)

    if M == 1:
        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        y = torch.empty((1, N), dtype=x.dtype, device=x.device)
        ext.gemv_sm75(
            x_c,
            nf12_w.packed,
            nf12_w.escapes,
            nf12_w.exp_base,
            N,
            K,
            bias,
            y,
            nf12_w.gemv_rpc,
            nf12_w.gemv_warps,
        )
        return y if len(orig_shape) == 2 else y.reshape(*orig_shape[:-1], N)

    if M <= 32:
        x_c = x_2d if x_2d.stride(1) == 1 else x_2d.contiguous()
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        if M <= 8:
            mw, sk = nf12_w.mma_warps, nf12_w.mma_split_k
        elif N >= 16384:
            # Avoid MGroups=2/4 register spills on lm_head at M=16..32
            mw, sk = 2, 1
        elif N >= 2048:
            mw, sk = 4, 1
        else:
            mw, sk = nf12_w.mma_warps, nf12_w.mma_split_k
        ws, td = _ensure_ws(x.device) if sk > 1 else (None, None)
        ext.small_m_mma_sm75(
            x_c,
            nf12_w.packed,
            nf12_w.escapes,
            nf12_w.exp_base,
            N,
            K,
            bias,
            y,
            mw,
            sk,
            ws,
            td,
        )
        return y if len(orig_shape) == 2 else y.reshape(*orig_shape[:-1], N)

    # M > 32 (prefill): decode into shared zero-alloc FP16 scratch + cuBLAS GEMM
    scratch = _ensure_scratch(nf12_w.packed.device)
    if N * K <= _PREFILL_SCRATCH_ELEMS:
        w_dec = scratch[: N * K].view(N, K)
        ext.decode_fp16_into(nf12_w.packed, nf12_w.escapes, nf12_w.exp_base, 0, N, K, w_dec)
        y = F.linear(x_2d, w_dec, bias)
    else:
        chunk_n = max(16, ((_PREFILL_SCRATCH_ELEMS // K) // 16) * 16)
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        for r0 in range(0, N, chunk_n):
            cur_n = min(chunk_n, N - r0)
            w_chunk = scratch[: cur_n * K].view(cur_n, K)
            ext.decode_fp16_into(
                nf12_w.packed, nf12_w.escapes, nf12_w.exp_base, r0, cur_n, K, w_chunk
            )
            b_chunk = bias[r0 : r0 + cur_n] if bias is not None else None
            y[:, r0 : r0 + cur_n] = F.linear(x_2d, w_chunk, b_chunk)
    return y if len(orig_shape) == 2 else y.reshape(*orig_shape[:-1], N)
