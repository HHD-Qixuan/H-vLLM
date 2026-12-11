# SPDX-License-Identifier: Apache-2.0
"""Phase 4 Track A1: Strictly Lossless Exact MIPS lm_head Upper-Bound Pruning Runtime.

Zero calibration, 100% mathematically exact for all h in R^2048:
  - Exact T=0 greedy argmax (0-mismatch bit-exact to full NF12 lm_head + argmax)
  - Exact T>0 pure-temperature Gumbel-Max (bit-exact to vLLM murmur3_uniform32 gumbel_sample)
  - Automatic exact fallback whenever logprobs, top_p<1, min_p>0, top_k<V, penalties,
    logit_bias, bad_words, thinking_budget, grammar, batch_size>1, or spec_decode is active.
"""
from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_EXT = None
_TRIED = False
_IPC_FUNCS = None
_EXACT_LMHEAD_ENABLED = os.environ.get("VLLM_SM75_EXACT_LMHEAD", "1").strip().lower() not in (
    "0",
    "off",
    "false",
    "no",
)
_EXACT_LMHEAD_M_ENABLED = _EXACT_LMHEAD_ENABLED and (
    os.environ.get("VLLM_SM75_EXACT_LMHEAD_M", "1").strip().lower()
    not in ("0", "off", "false", "no")
)


def is_exact_lmhead_enabled() -> bool:
    return _EXACT_LMHEAD_ENABLED


def is_exact_lmhead_m_enabled() -> bool:
    return _EXACT_LMHEAD_M_ENABLED


def _get_ipc_funcs():
    global _IPC_FUNCS
    if _IPC_FUNCS is None:
        from vllm.models.qwen4_exp.nvidia.sm75_ipc_bridge import (
            get_lmh_cand_ptrs,
            ipc_tp2_topk1_reduce_f32_into,
            sm75_ipc_ready,
        )

        _IPC_FUNCS = (ipc_tp2_topk1_reduce_f32_into, sm75_ipc_ready, get_lmh_cand_ptrs)
    return _IPC_FUNCS


def get_exact_lmhead_ext():
    global _EXT, _TRIED
    if _TRIED:
        return _EXT
    _TRIED = True
    if not is_exact_lmhead_enabled():
        return None
    if not current_platform.is_cuda() or current_platform.get_device_capability() != (7, 5):
        return None
    so_path = Path(__file__).with_name("sm75_exact_lmhead_ext.so")
    if not so_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("sm75_exact_lmhead_ext", str(so_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _EXT = mod
    return _EXT


@dataclass
class ExactLMHeadState:
    q4_packed: torch.Tensor
    row_meta: torch.Tensor
    N: int
    valid_n: int
    vocab_start: int
    tp_size: int
    # Preallocated zero-alloc per-step scratch tensors
    h_i8_even: torch.Tensor
    h_i8_odd: torch.Tensor
    h_stats: torch.Tensor
    ub_buf: torch.Tensor
    ctrl_u64: torch.Tensor
    ctrl_u32: torch.Tensor
    tau_local: torch.Tensor
    tau_global: torch.Tensor
    cand_ids: torch.Tensor
    cand_vals: torch.Tensor
    cand_gids: torch.Tensor
    e_tail_f32: torch.Tensor
    out_val: torch.Tensor
    out_id: torch.Tensor
    global_val: torch.Tensor
    global_id: torch.Tensor
    global_id_ring: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    out_id_ring: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ring_idx: int
    dummy_id: torch.Tensor
    # Phase 4 Track A1b (2 <= M <= 8 greedy spec verification, ~3.6 MiB extra scratch)
    h_packed_i4: torch.Tensor
    h_stats_m: torch.Tensor
    ub_buf_m: torch.Tensor
    cand_masks: torch.Tensor
    ctrl_u64_m: torch.Tensor
    tau_local_m: torch.Tensor
    tau_global_m: torch.Tensor
    out_val_m: torch.Tensor
    out_id_m: torch.Tensor
    global_val_m: torch.Tensor
    global_id_m: torch.Tensor
    dummy_id_m: torch.Tensor


def maybe_build_exact_lmhead_state(layer: torch.nn.Module, w_fp16: torch.Tensor) -> ExactLMHeadState | None:
    ext = get_exact_lmhead_ext()
    if ext is None or torch.cuda.is_current_stream_capturing():
        return None
    if not (
        w_fp16.is_cuda
        and w_fp16.dtype == torch.float16
        and w_fp16.ndim == 2
        and w_fp16.is_contiguous()
        and w_fp16.shape[0] >= 65536
        and w_fp16.shape[1] == 2048
    ):
        return None
    if getattr(layer, "bias", None) is not None:
        return None

    N = int(w_fp16.shape[0])
    dev = w_fp16.device
    shard_indices = getattr(layer, "shard_indices", None)
    if shard_indices is None:
        return None
    vocab_start = int(shard_indices.org_vocab_start_index)
    valid_n = N
    if int(shard_indices.num_org_vocab_padding) > 0:
        valid_n = max(0, valid_n - int(shard_indices.num_org_vocab_padding))
    org_vocab_size = int(getattr(layer, "org_vocab_size", 0))
    if org_vocab_size > 0:
        cutoff = org_vocab_size - vocab_start
        if cutoff < valid_n:
            valid_n = max(0, cutoff)
    tp_size = int(getattr(layer, "tp_size", 1))
    if tp_size not in (1, 2):
        return None

    with torch.no_grad():
        q4_packed, row_meta = ext.build_q4_index(w_fp16)

    mb = (q4_packed.numel() * 4 + row_meta.numel() * 4) / (1024.0 * 1024.0)
    logger.info_once(
        "Phase 4 Track A1 SM75 Exact MIPS lm_head ACTIVE (N=%d, valid_n=%d, start=%d, tp=%d, idx=%.1f MiB).",
        N,
        valid_n,
        vocab_start,
        tp_size,
        mb,
    )
    ub_buf_m = torch.empty((N, 8), dtype=torch.float32, device=dev)
    return ExactLMHeadState(
        q4_packed=q4_packed,
        row_meta=row_meta,
        N=N,
        valid_n=valid_n,
        vocab_start=vocab_start,
        tp_size=tp_size,
        h_i8_even=torch.empty((512,), dtype=torch.int32, device=dev),
        h_i8_odd=torch.empty((512,), dtype=torch.int32, device=dev),
        h_stats=torch.empty((8,), dtype=torch.float32, device=dev),
        ub_buf=ub_buf_m.view(-1)[:N],
        ctrl_u64=torch.empty((4,), dtype=torch.int64, device=dev),
        ctrl_u32=torch.empty((8,), dtype=torch.int32, device=dev),
        tau_local=torch.empty((1,), dtype=torch.float32, device=dev),
        tau_global=torch.empty((1,), dtype=torch.float32, device=dev),
        cand_ids=torch.empty((N,), dtype=torch.int32, device=dev),
        cand_vals=torch.empty((4096,), dtype=torch.float32, device=dev),
        cand_gids=torch.empty((4096,), dtype=torch.int32, device=dev),
        e_tail_f32=torch.empty((4,), dtype=torch.float32, device=dev),
        out_val=torch.empty((1,), dtype=torch.float32, device=dev),
        out_id=torch.empty((1,), dtype=torch.int64, device=dev),
        global_val=torch.empty((1,), dtype=torch.float32, device=dev),
        global_id=torch.empty((1,), dtype=torch.int64, device=dev),
        global_id_ring=(
            torch.empty((1,), dtype=torch.int64, device=dev),
            torch.empty((1,), dtype=torch.int64, device=dev),
            torch.empty((1,), dtype=torch.int64, device=dev),
            torch.empty((1,), dtype=torch.int64, device=dev),
        ),
        out_id_ring=(
            torch.empty((1,), dtype=torch.int64, device=dev),
            torch.empty((1,), dtype=torch.int64, device=dev),
            torch.empty((1,), dtype=torch.int64, device=dev),
            torch.empty((1,), dtype=torch.int64, device=dev),
        ),
        ring_idx=0,
        dummy_id=torch.zeros((1,), dtype=torch.int64, device=dev),
        h_packed_i4=torch.empty((8, 8, 32, 4), dtype=torch.int32, device=dev),
        h_stats_m=torch.empty((8, 8), dtype=torch.float32, device=dev),
        ub_buf_m=ub_buf_m,
        cand_masks=torch.empty((N,), dtype=torch.uint8, device=dev),
        ctrl_u64_m=torch.empty((16,), dtype=torch.int64, device=dev),
        tau_local_m=torch.empty((8,), dtype=torch.float32, device=dev),
        tau_global_m=torch.empty((8,), dtype=torch.float32, device=dev),
        out_val_m=torch.empty((8,), dtype=torch.float32, device=dev),
        out_id_m=torch.empty((8,), dtype=torch.int64, device=dev),
        global_val_m=torch.empty((8,), dtype=torch.float32, device=dev),
        global_id_m=torch.empty((8,), dtype=torch.int64, device=dev),
        dummy_id_m=torch.zeros((8,), dtype=torch.int64, device=dev),
    )


def exact_lmhead_sample_m1(
    h_row: torch.Tensor,  # [1, 2048] fp16
    lm_head: torch.nn.Module,
    temperature: float,
    seed: int,
    pos_gpu: torch.Tensor | None,
) -> torch.Tensor | None:
    """Returns [1] int64 exact sampled token ID, or None if ineligible."""
    st: ExactLMHeadState | None = getattr(lm_head, "_exact_lmhead_state", None)
    nf12_w = getattr(lm_head, "_nf12_w", None)
    ext = get_exact_lmhead_ext()
    if st is None or nf12_w is None or ext is None:
        return None
    if st.tp_size == 2:
        ipc_tp2_topk1_reduce_f32_into, sm75_ipc_ready, _ = _get_ipc_funcs()
        if not sm75_ipc_ready():
            return None

    h_c = h_row if (h_row.is_contiguous() and h_row.shape == (1, 2048)) else h_row.reshape(1, 2048).contiguous()
    if h_c.dtype != torch.float16:
        return None
    pos_arg = pos_gpu if (temperature > 0.0 and pos_gpu is not None) else None
    if pos_arg is not None and pos_arg.dtype != torch.int64:
        pos_arg = pos_arg.to(torch.int64)

    ext.stage1_incumbent(
        h_c,
        st.q4_packed,
        st.row_meta,
        nf12_w.packed,
        nf12_w.escapes,
        nf12_w.exp_base,
        st.valid_n,
        st.vocab_start,
        float(temperature),
        int(seed),
        pos_arg,
        st.h_i8_even,
        st.h_i8_odd,
        st.h_stats,
        st.ub_buf,
        st.ctrl_u64,
        st.ctrl_u32,
        st.tau_local,
    )

    if st.tp_size == 2:
        ipc_tp2_topk1_reduce_f32_into(st.tau_local, st.dummy_id, st.tau_global, st.global_id)
        tau_g = st.tau_global
    else:
        tau_g = st.tau_local

    slot = st.ring_idx
    st.ring_idx = (slot + 1) & 3
    out_id_dst = st.out_id if st.tp_size == 2 else st.out_id_ring[slot]

    ext.stage2_verify(
        h_c,
        nf12_w.packed,
        nf12_w.escapes,
        nf12_w.exp_base,
        st.valid_n,
        st.vocab_start,
        float(temperature),
        int(seed),
        pos_arg,
        st.ub_buf,
        tau_g,
        st.cand_ids,
        st.ctrl_u64,
        st.ctrl_u32,
        st.out_val,
        out_id_dst,
    )

    if st.tp_size == 2:
        dst = st.global_id_ring[slot]
        ipc_tp2_topk1_reduce_f32_into(st.out_val, out_id_dst, st.global_val, dst)
        logger.info_once(
            "Phase 4 Track A1 Exact MIPS lm_head fast-path FIRED (temp=%.3f, tp=2).",
            float(temperature),
        )
        return dst
    return out_id_dst


def exact_lmhead_sample_filtered_m1(
    h_row: torch.Tensor,  # [1, 2048] fp16
    lm_head: torch.nn.Module,
    temperature: float,
    min_p: float,
    top_k: int,
    top_p: float,
    rep_p: float,
    freq_p: float,
    pres_p: float,
    seed: int,
    pos_gpu: torch.Tensor,
    prompt_bin_mask_row: torch.Tensor | None,
    output_bin_counts_row: torch.Tensor | None,
) -> torch.Tensor | None:
    """Zero-sync universal exact MIPS lm_head for T>0 + min_p/top_k/top_p/non-increasing penalties."""
    st: ExactLMHeadState | None = getattr(lm_head, "_exact_lmhead_state", None)
    nf12_w = getattr(lm_head, "_nf12_w", None)
    ext = get_exact_lmhead_ext()
    if (
        st is None
        or nf12_w is None
        or ext is None
        or not hasattr(ext, "stage1_filtered_incumbent")
    ):
        return None
    if st.tp_size == 2:
        ipc_tp2_topk1_reduce_f32_into, sm75_ipc_ready, get_lmh_cand_ptrs = _get_ipc_funcs()
        if not sm75_ipc_ready():
            return None
        lmh_ptrs = get_lmh_cand_ptrs()
        if lmh_ptrs is None:
            return None
        tp_rank, peer_cand, local_cand, peer_hdr, local_hdr, d_lmh_seq = lmh_ptrs
    else:
        tp_rank = 0
        peer_cand = local_cand = peer_hdr = local_hdr = d_lmh_seq = 0

    h_c = h_row if (h_row.is_contiguous() and h_row.shape == (1, 2048)) else h_row.reshape(1, 2048).contiguous()
    if h_c.dtype != torch.float16:
        return None
    pos_arg = pos_gpu if pos_gpu.dtype == torch.int64 else pos_gpu.to(torch.int64)

    slot = st.ring_idx
    st.ring_idx = (slot + 1) & 3
    dst = st.global_id_ring[slot]

    # Route min_p > 0 through 4-bit MIPS Stage 1+2+3 (~0.28 ms, ~98% cert rate -> 172-177 tok/s).
    # Route min_p == 0 directly through 4-row NF12 + 68-CTA 256-bin Stage 4 (~0.71 ms -> ~165 tok/s),
    # avoiding wasted Stage 1 overhead when real-weight Cauchy-Schwarz slack prevents tail certification.
    use_direct_s4 = (min_p <= 0.0)
    if use_direct_s4 and hasattr(ext, "direct_stage4_sample"):
        ext.direct_stage4_sample(
            h_c,
            nf12_w.packed,
            nf12_w.escapes,
            nf12_w.exp_base,
            st.valid_n,
            st.vocab_start,
            float(temperature),
            float(min_p),
            int(top_k),
            float(top_p),
            float(rep_p),
            float(freq_p),
            float(pres_p),
            int(seed),
            pos_arg,
            prompt_bin_mask_row,
            output_bin_counts_row,
            st.ub_buf,
            st.cand_ids,
            st.cand_vals,
            st.cand_gids,
            st.ctrl_u32,
            dst,
            int(tp_rank),
            int(st.tp_size),
            int(peer_cand),
            int(local_cand),
            int(peer_hdr),
            int(local_hdr),
            int(d_lmh_seq),
        )
        logger.info_once(
            "Phase 5 Track 6 Direct 68-CTA Exact NF12 Sampler FIRED (temp=%.3f, top_k=%d, top_p=%.3f, pen=%d).",
            float(temperature),
            int(top_k),
            float(top_p),
            1 if output_bin_counts_row is not None else 0,
        )
        return dst

    ext.stage1_filtered_incumbent(
        h_c,
        st.q4_packed,
        st.row_meta,
        nf12_w.packed,
        nf12_w.escapes,
        nf12_w.exp_base,
        st.valid_n,
        st.vocab_start,
        prompt_bin_mask_row,
        output_bin_counts_row,
        float(rep_p),
        float(freq_p),
        float(pres_p),
        st.h_i8_even,
        st.h_i8_odd,
        st.h_stats,
        st.ub_buf,
        st.ctrl_u64,
        st.ctrl_u32,
        st.e_tail_f32,
        st.tau_local,
    )

    if st.tp_size == 2:
        ipc_tp2_topk1_reduce_f32_into(st.tau_local, st.dummy_id, st.tau_global, st.global_id)
        tau_g = st.tau_global
    else:
        tau_g = st.tau_local

    ext.stage2_filtered_sample(
        h_c,
        nf12_w.packed,
        nf12_w.escapes,
        nf12_w.exp_base,
        st.valid_n,
        st.vocab_start,
        float(temperature),
        float(min_p),
        int(top_k),
        float(top_p),
        float(rep_p),
        float(freq_p),
        float(pres_p),
        int(seed),
        pos_arg,
        prompt_bin_mask_row,
        output_bin_counts_row,
        st.ub_buf,
        tau_g,
        st.cand_ids,
        st.cand_vals,
        st.cand_gids,
        st.ctrl_u64,
        st.ctrl_u32,
        st.e_tail_f32,
        dst,
        int(tp_rank),
        int(st.tp_size),
        int(peer_cand),
        int(local_cand),
        int(peer_hdr),
        int(local_hdr),
        int(d_lmh_seq),
    )
    logger.info_once(
        "Phase 5 Track 6 Universal Zero-Sync Exact MIPS lm_head FIRED (temp=%.3f, min_p=%.3f, top_k=%d, top_p=%.3f, pen=%d).",
        float(temperature),
        float(min_p),
        int(top_k),
        float(top_p),
        1 if output_bin_counts_row is not None else 0,
    )
    return dst


def exact_lmhead_greedy_reject_m(
    h_rows: torch.Tensor,  # [M, 2048] fp16 (2 <= M <= 8)
    lm_head: torch.nn.Module,
    draft_sampled: torch.Tensor,  # [M] int32/int64
    cu_num_logits: torch.Tensor,  # [2] int32
    num_speculative_steps: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Returns (sampled [1, num_spec_steps+1] int64, num_sampled [1] int32), or None."""
    if not is_exact_lmhead_m_enabled():
        return None
    st: ExactLMHeadState | None = getattr(lm_head, "_exact_lmhead_state", None)
    nf12_w = getattr(lm_head, "_nf12_w", None)
    ext = get_exact_lmhead_ext()
    if (
        st is None
        or nf12_w is None
        or ext is None
        or not hasattr(ext, "stage1_incumbent_m")
    ):
        return None
    M = int(h_rows.shape[0])
    if M < 2 or M > 8 or h_rows.ndim != 2 or int(h_rows.shape[1]) != 2048:
        return None
    if h_rows.dtype != torch.float16:
        return None
    if st.tp_size == 2:
        ipc_tp2_topk1_reduce_f32_into, sm75_ipc_ready, _ = _get_ipc_funcs()
        if not sm75_ipc_ready():
            return None

    h_c = h_rows if h_rows.is_contiguous() else h_rows.contiguous()
    ext.stage1_incumbent_m(
        h_c,
        st.q4_packed,
        st.row_meta,
        nf12_w.packed,
        nf12_w.escapes,
        nf12_w.exp_base,
        st.valid_n,
        st.h_packed_i4,
        st.h_stats_m,
        st.ub_buf_m,
        st.ctrl_u64_m,
        st.ctrl_u32,
        st.tau_local_m[:M],
    )

    if st.tp_size == 2:
        ipc_tp2_topk1_reduce_f32_into(
            st.tau_local_m[:M],
            st.dummy_id_m[:M],
            st.tau_global_m[:M],
            st.global_id_m[:M],
        )
        tau_g = st.tau_global_m[:M]
    else:
        tau_g = st.tau_local_m[:M]

    ext.stage2_verify_m(
        h_c,
        nf12_w.packed,
        nf12_w.escapes,
        nf12_w.exp_base,
        st.N,
        st.valid_n,
        st.vocab_start,
        st.ub_buf_m,
        tau_g,
        st.cand_ids,
        st.cand_masks,
        st.ctrl_u64_m,
        st.ctrl_u32,
        st.out_val_m[:M],
        st.out_id_m[:M],
    )

    if st.tp_size == 2:
        ipc_tp2_topk1_reduce_f32_into(
            st.out_val_m[:M],
            st.out_id_m[:M],
            st.global_val_m[:M],
            st.global_id_m[:M],
        )
        target_argmax = st.global_id_m[:M]
    else:
        target_argmax = st.out_id_m[:M]

    sampled = h_c.new_empty((1, num_speculative_steps + 1), dtype=torch.int64)
    num_sampled = h_c.new_empty((1,), dtype=torch.int32)
    ext.greedy_reject_from_argmax(
        sampled, num_sampled, target_argmax, draft_sampled, cu_num_logits
    )
    logger.info_once(
        "Phase 4 Track A1b Exact MIPS lm_head M=%d greedy-spec fast-path FIRED (tp=%d).",
        M,
        st.tp_size,
    )
    return sampled, num_sampled
