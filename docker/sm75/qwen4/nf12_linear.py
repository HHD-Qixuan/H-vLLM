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

import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from vllm.hvllm.arch_caps import load_hvllm_extension
from vllm.logger import init_logger

logger = init_logger(__name__)

_NF12_EXT = None
_NF12_TRIED = False
_NF12_WS: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_NF12_P2_BUFS: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_NF12_SCRATCH: dict[tuple[int, int], torch.Tensor] = {}
_NF12_STATS: dict[int, list[int]] = {}  # [count, raw_bytes, comp_bytes]

# Per-stream reusable prefill decode scratch (grows up to 16M elems = 32 MiB on main stream,
# stays 4M elems = 8 MiB on aux_stream where only shared_experts 1024x2048 runs).
_PREFILL_SCRATCH_ELEMS = 16 * 1024 * 1024
_AUX_PREFILL_SCRATCH_ELEMS = 4 * 1024 * 1024
_ROUTER_1BAR_ENABLED = os.environ.get("VLLM_SM75_ROUTER_1BAR", "1") != "0"
_NF12_MEDM_ENABLED = os.environ.get("VLLM_HVLLM_NF12_MEDM", "1") != "0"
_NF12_MEDM_V2_ENABLED = os.environ.get("VLLM_HVLLM_NF12_MEDM_V2", "1") != "0"
_NF12_MEDM_V3_ENABLED = os.environ.get("VLLM_HVLLM_NF12_MEDM_V3", "1") != "0"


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
    mod = load_hvllm_extension("nf12_sm75_ext", __file__)
    if mod is None:
        return None
    _NF12_EXT = mod
    logger.info_once(
        "H-vLLM 0-ULP FP16-NF12 lossless weight compression ACTIVE (mode=%s).",
        get_nf12_mode(),
    )
    return _NF12_EXT


def _ensure_ws(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    key = (idx, stream_id)
    bufs = _NF12_WS.get(key)
    if bufs is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("NF12 workspace must be allocated before CUDA graph capture")
        ws = torch.empty((8 * 32 * 8192,), dtype=torch.float32, device=device)
        td = torch.zeros((8192,), dtype=torch.int32, device=device)
        bufs = (ws, td)
        _NF12_WS[key] = bufs
    return bufs


def _ensure_p2_buffers(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ensure tiny P2-3C scratch buffers (logits [8,256] fp16, layer_done [1] i32, gate_scale [32] fp32)."""
    _ensure_ws(device)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    key = (idx, stream_id)
    bufs = _NF12_P2_BUFS.get(key)
    if bufs is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("NF12 P2 buffers must be allocated before CUDA graph capture")
        logits_buf = torch.empty((8, 256), dtype=torch.float16, device=device)
        layer_done = torch.zeros((1,), dtype=torch.int32, device=device)
        gate_scale = torch.empty((32,), dtype=torch.float32, device=device)
        bufs = (logits_buf, layer_done, gate_scale)
        _NF12_P2_BUFS[key] = bufs
    return bufs


def nf12_router_topk_softmax_256_k8(
    x: torch.Tensor,
    nf12_w: NF12Weight,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    renormalize: bool = True,
    pad_mask: torch.Tensor | None = None,
    meta_i32: torch.Tensor | None = None,
    active_m: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = get_nf12_ext()
    assert ext is not None
    M = int(x.shape[0])
    ws, td = _ensure_ws(x.device)
    logits_buf, layer_done, _ = _ensure_p2_buffers(x.device)
    rsk = 0 if M == 1 else 4
    if (
        2 <= M <= 4
        and hasattr(ext, "nf12_router_topk_softmax_1bar_256_k8")
        and _ROUTER_1BAR_ENABLED
    ):
        ext.nf12_router_topk_softmax_1bar_256_k8(
            x,
            nf12_w.packed,
            nf12_w.escapes,
            nf12_w.exp_base,
            nf12_w.K,
            topk_weights,
            topk_ids,
            renormalize,
            pad_mask,
            ws,
            layer_done,
            rsk,
            meta_i32,
            active_m,
        )
        return topk_weights, topk_ids
    if (meta_i32 is not None or active_m is not None) and M > 1:
        ext.nf12_router_topk_softmax_256_k8(
            x,
            nf12_w.packed,
            nf12_w.escapes,
            nf12_w.exp_base,
            nf12_w.K,
            topk_weights,
            topk_ids,
            renormalize,
            pad_mask,
            ws,
            td,
            logits_buf,
            layer_done,
            rsk,
            meta_i32,
            active_m,
        )
    else:
        ext.nf12_router_topk_softmax_256_k8(
            x,
            nf12_w.packed,
            nf12_w.escapes,
            nf12_w.exp_base,
            nf12_w.K,
            topk_weights,
            topk_ids,
            renormalize,
            pad_mask,
            ws,
            td,
            logits_buf,
            layer_done,
            rsk,
        )
    return topk_weights, topk_ids


def nf12_router_shared_gate_up_m1(
    x: torch.Tensor,
    router_nf12: NF12Weight,
    sh_gu_nf12: NF12Weight,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    renormalize: bool = True,
    pad_mask: torch.Tensor | None = None,
    gate_w: torch.Tensor | None = None,
    sh_inter_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Phase 3 Track 5A: Single-stream M=1 fused Router+TopK + Shared GateUp+SiLU (+ Shared Gate)."""
    ext = get_nf12_ext()
    assert ext is not None
    N_half = sh_gu_nf12.N // 2
    if sh_inter_out is None:
        sh_inter_out = torch.empty((1, N_half), dtype=x.dtype, device=x.device)
    logits_buf, layer_done, gs_buf = _ensure_p2_buffers(x.device)
    gate_scale = gs_buf[:1] if gate_w is not None else None
    ext.nf12_router_shared_gate_up_m1(
        x,
        router_nf12.packed,
        router_nf12.escapes,
        router_nf12.exp_base,
        topk_weights,
        topk_ids,
        renormalize,
        pad_mask,
        logits_buf,
        layer_done,
        sh_gu_nf12.packed,
        sh_gu_nf12.escapes,
        sh_gu_nf12.exp_base,
        N_half,
        router_nf12.K,
        gate_w,
        gate_scale,
        sh_inter_out,
    )
    return sh_inter_out, gate_scale


def nf12_router_shared_gate_up_smallm(
    x: torch.Tensor,
    router_nf12: NF12Weight,
    sh_gu_nf12: NF12Weight,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    renormalize: bool = True,
    pad_mask: torch.Tensor | None = None,
    meta_i32: torch.Tensor | None = None,
    gate_w: torch.Tensor | None = None,
    sh_inter_out: torch.Tensor | None = None,
    active_m: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Phase 7 P7-1b: Single-stream 65-CTA M=2..8 fused Router+TopK+Group + Shared GateUp+SiLU (+ Shared Gate)."""
    ext = get_nf12_ext()
    assert ext is not None
    M = int(x.shape[0])
    N_half = sh_gu_nf12.N // 2
    if sh_inter_out is None:
        sh_inter_out = torch.empty((M, N_half), dtype=x.dtype, device=x.device)
    ws, td = _ensure_ws(x.device)
    _, layer_done, gs_buf = _ensure_p2_buffers(x.device)
    gate_scale = gs_buf[:M] if gate_w is not None else None
    ext.nf12_router_shared_gate_up_smallm(
        x,
        router_nf12.packed,
        router_nf12.escapes,
        router_nf12.exp_base,
        topk_weights,
        topk_ids,
        renormalize,
        pad_mask,
        ws,
        td,
        layer_done,
        meta_i32,
        sh_gu_nf12.packed,
        sh_gu_nf12.escapes,
        sh_gu_nf12.exp_base,
        N_half,
        router_nf12.K,
        gate_w,
        gate_scale,
        sh_inter_out,
        active_m,
    )
    return sh_inter_out, gate_scale


def nf12_gate_up_silu(
    x: torch.Tensor,
    nf12_w: NF12Weight,
    gate_w: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    ext = get_nf12_ext()
    assert ext is not None
    M = int(x.shape[0])
    N_half = nf12_w.N // 2
    if out is None:
        out = torch.empty((M, N_half), dtype=x.dtype, device=x.device)
    gate_scale = None
    if gate_w is not None:
        _, _, gs_buf = _ensure_p2_buffers(x.device)
        gate_scale = gs_buf[:M]
    if (
        _NF12_MEDM_V2_ENABLED
        and 9 <= M <= 32
        and N_half <= 512
        and nf12_w.K >= 1024
        and hasattr(ext, "nf12_gate_up_silu_medm_v2")
    ):
        ws, td = _ensure_ws(x.device)
        ext.nf12_gate_up_silu_medm_v2(
            x,
            nf12_w.packed,
            nf12_w.escapes,
            nf12_w.exp_base,
            N_half,
            nf12_w.K,
            gate_w,
            gate_scale,
            out,
            8,
            ws,
            td,
        )
        return out, gate_scale
    if M == 1:
        sk = 0
        ws, td = None, None
    elif N_half <= 512 and nf12_w.K >= 1024:
        sk = 4
        ws, td = _ensure_ws(x.device)
    else:
        sk = 1
        ws, td = None, None
    ext.nf12_gate_up_silu(
        x,
        nf12_w.packed,
        nf12_w.escapes,
        nf12_w.exp_base,
        N_half,
        nf12_w.K,
        gate_w,
        gate_scale,
        out,
        sk,
        ws,
        td,
    )
    return out, gate_scale


def nf12_down_scaled_add(
    inter: torch.Tensor,
    nf12_w: NF12Weight,
    gate_scale: torch.Tensor | None,
    inout: torch.Tensor,
    accumulate: bool = True,
) -> torch.Tensor:
    ext = get_nf12_ext()
    assert ext is not None
    pp_ptr, seq_ptr = 0, 0
    if accumulate and inter.shape[0] == 1 and nf12_w.N == 2048:
        from vllm.models.qwen4_exp.nvidia.sm75_ipc_bridge import (
            consume_epilogue_prepush_ptrs,
        )

        ptrs = consume_epilogue_prepush_ptrs()
        if ptrs is not None:
            pp_ptr, seq_ptr = ptrs
    # force_mma=True beats SIMT even at M=1 (lean M=1 MMA kernel + optional C1 NVLink prepush)
    ext.nf12_down_scaled_add(
        inter,
        nf12_w.packed,
        nf12_w.escapes,
        nf12_w.exp_base,
        nf12_w.N,
        nf12_w.K,
        gate_scale,
        accumulate,
        inout,
        True,
        pp_ptr,
        seq_ptr,
    )
    return inout


def _ensure_scratch(device: torch.device, min_elems: int = _AUX_PREFILL_SCRATCH_ELEMS) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    key = (idx, stream_id)
    need = min(_PREFILL_SCRATCH_ELEMS, max(_AUX_PREFILL_SCRATCH_ELEMS, int(min_elems)))
    buf = _NF12_SCRATCH.get(key)
    if buf is None or buf.numel() < need:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("NF12 prefill scratch must be allocated before CUDA graph capture")
        alloc_elems = _PREFILL_SCRATCH_ELEMS if need > _AUX_PREFILL_SCRATCH_ELEMS else _AUX_PREFILL_SCRATCH_ELEMS
        buf = torch.empty((alloc_elems,), dtype=torch.float16, device=device)
        _NF12_SCRATCH[key] = buf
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
    scratch = _ensure_scratch(nf12_w.packed.device, N * K)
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
        pp_ptr, seq_ptr = 0, 0
        if N == 2048 and bias is None and nf12_w.gemv_rpc == 4:
            from vllm.models.qwen4_exp.nvidia.sm75_ipc_bridge import (
                consume_epilogue_prepush_ptrs,
            )

            ptrs = consume_epilogue_prepush_ptrs()
            if ptrs is not None:
                pp_ptr, seq_ptr = ptrs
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
            pp_ptr,
            seq_ptr,
        )
        return y if len(orig_shape) == 2 else y.reshape(*orig_shape[:-1], N)

    if M <= 32:
        x_c = x_2d if x_2d.stride(1) == 1 else x_2d.contiguous()
        y = torch.empty((M, N), dtype=x.dtype, device=x.device)
        if (
            _NF12_MEDM_V3_ENABLED
            and 9 <= M <= 32
            and N <= 2048
            and (K % 64) == 0
            and (x_c.data_ptr() & 15) == 0
            and (x_c.stride(0) & 7) == 0
            and (y.data_ptr() & 15) == 0
            and (y.stride(0) & 7) == 0
            and hasattr(ext, "small_m_mma_medm_v3")
        ):
            pp_ptr, seq_ptr = 0, 0
            if N == 2048 and bias is None:
                from vllm.models.qwen4_exp.nvidia.sm75_ipc_bridge import (
                    consume_sm_epilogue_prepush_ptrs,
                )

                ptrs = consume_sm_epilogue_prepush_ptrs()
                if ptrs is not None:
                    pp_ptr, seq_ptr = ptrs
            ext.small_m_mma_medm_v3(
                x_c,
                nf12_w.packed,
                nf12_w.escapes,
                nf12_w.exp_base,
                N,
                K,
                bias,
                y,
                pp_ptr,
                seq_ptr,
            )
            return y if len(orig_shape) == 2 else y.reshape(*orig_shape[:-1], N)
        if (
            _NF12_MEDM_V2_ENABLED
            and 9 <= M <= 32
            and N <= 16384
            and (K % 64) == 0
            and (x_c.data_ptr() & 15) == 0
            and (x_c.stride(0) & 7) == 0
            and (y.data_ptr() & 15) == 0
            and (y.stride(0) & 7) == 0
            and hasattr(ext, "small_m_mma_medm_v2")
        ):
            ws, td = _ensure_ws(x.device)
            if N <= 2048 and N * 8 * M <= ws.numel():
                sk = 8
            elif N <= 8192 and N * 4 * M <= ws.numel():
                sk = 4
            else:
                sk = 1
            pp_ptr, seq_ptr = 0, 0
            if N == 2048 and bias is None:
                from vllm.models.qwen4_exp.nvidia.sm75_ipc_bridge import (
                    consume_sm_epilogue_prepush_ptrs,
                )

                ptrs = consume_sm_epilogue_prepush_ptrs()
                if ptrs is not None:
                    pp_ptr, seq_ptr = ptrs
            ext.small_m_mma_medm_v2(
                x_c,
                nf12_w.packed,
                nf12_w.escapes,
                nf12_w.exp_base,
                N,
                K,
                bias,
                y,
                4,
                sk,
                ws if sk > 1 else None,
                td if sk > 1 else None,
                pp_ptr,
                seq_ptr,
            )
            return y if len(orig_shape) == 2 else y.reshape(*orig_shape[:-1], N)
        if M <= 8:
            mw, sk = nf12_w.mma_warps, nf12_w.mma_split_k
        elif (
            _NF12_MEDM_ENABLED
            and (N >= 6176 or (N >= 4096 and M >= 24))
            and (x_c.data_ptr() & 15) == 0
            and (x_c.stride(0) & 7) == 0
            and (y.data_ptr() & 15) == 0
            and (y.stride(0) & 7) == 0
        ):
            mw, sk = -2, 1
        elif N >= 16384:
            # Avoid MGroups=2/4 register spills on lm_head at M=16..32
            mw, sk = 2, 1
        elif N >= 2048:
            mw, sk = 4, 1
        else:
            mw, sk = nf12_w.mma_warps, nf12_w.mma_split_k
        ws, td = _ensure_ws(x.device) if sk > 1 else (None, None)
        pp_ptr, seq_ptr = 0, 0
        if 2 <= M <= 32 and N == 2048 and bias is None and sk <= 1:
            from vllm.models.qwen4_exp.nvidia.sm75_ipc_bridge import (
                consume_sm_epilogue_prepush_ptrs,
            )

            ptrs = consume_sm_epilogue_prepush_ptrs()
            if ptrs is not None:
                pp_ptr, seq_ptr = ptrs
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
            pp_ptr,
            seq_ptr,
        )
        return y if len(orig_shape) == 2 else y.reshape(*orig_shape[:-1], N)

    # M > 32 (prefill): decode into per-stream zero-alloc FP16 scratch + cuBLAS GEMM
    scratch = _ensure_scratch(nf12_w.packed.device, N * K)
    scratch_elems = scratch.numel()
    if N * K <= scratch_elems:
        w_dec = scratch[: N * K].view(N, K)
        ext.decode_fp16_into(nf12_w.packed, nf12_w.escapes, nf12_w.exp_base, 0, N, K, w_dec)
        y = F.linear(x_2d, w_dec, bias)
    else:
        chunk_n = max(16, ((scratch_elems // K) // 16) * 16)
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
