# SPDX-License-Identifier: Apache-2.0
"""Strictly Lossless Exact MIPS lm_head Upper-Bound Pruning Runtime.

Zero calibration, 100% mathematically exact (0-ULP) for all h in R^K:
  - Q4-MIPS (K == 2048):
      * M == 1 T == 0 greedy / pure-T Gumbel-Max / min_p > 0
      * 2 <= M <= 8 T == 0 greedy speculative verification
  - Q8-MIPS (arbitrary K % 64 == 0, multi-arch SM75+):
      * 1 <= M <= 8 T > 0 with 1 <= top_k <= 256, optional top_p <= 1.0,
        optional non-increasing penalties (rep_p >= 1, freq_p >= 0, pres_p >= 0)
        including exact intra-block speculative draft counts.
      * M == 1 samples inline via exact murmur3_uniform32 Gumbel-Max;
        2 <= M <= 8 feeds single-CTA exact Triton sparse_topk_rejection_sample.
  - Automatic exact fallback whenever logprobs, logit_bias, bad_words,
    thinking_budget, grammar, custom logits processors, batch_size > 1, or
    unsupported sampler modes are active.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from vllm.hvllm.arch_caps import get_device_sm_count, load_hvllm_extension
from vllm.logger import init_logger

logger = init_logger(__name__)

_EXT = None
_TRIED = False
_IPC_FUNCS = None
_RUNNER_HELPERS = None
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
_EXACT_LMHEAD_Q8_ENABLED = _EXACT_LMHEAD_ENABLED and (
    os.environ.get("VLLM_HVLLM_EXACT_LMHEAD_Q8", "1").strip().lower()
    not in ("0", "off", "false", "no")
)
_Q8_MAX_TOP_K = 256
_Q8_MAX_SURV_PER_TOK = 2048
_EXACT_LMHEAD_GREEDY_MAX_M = int(os.environ.get("VLLM_HVLLM_EXACT_LMHEAD_GREEDY_MAX_M", "32"))
# Live 250W TP=2 benchmark: for T>0 C>=2, 1-pass NF12 MedM Top-K beats both full LMHead (-1.78 ms) and chunked Q8-MIPS.
_EXACT_LMHEAD_Q8_SPEC_MAX_REQS = int(os.environ.get("VLLM_HVLLM_EXACT_LMHEAD_Q8_SPEC_MAX_REQS", "1"))
_NF12_MEDM_TOPK_ENABLED = _EXACT_LMHEAD_ENABLED and (
    os.environ.get("VLLM_HVLLM_NF12_TOPK", "1").strip().lower()
    not in ("0", "off", "false", "no")
)
_NF12_MEDM_MAX_TOP_K = 64


def is_exact_lmhead_enabled() -> bool:
    return _EXACT_LMHEAD_ENABLED


def is_exact_lmhead_m_enabled() -> bool:
    return _EXACT_LMHEAD_M_ENABLED


def is_exact_lmhead_q8_enabled() -> bool:
    return _EXACT_LMHEAD_Q8_ENABLED


def _get_runner_helpers():
    global _RUNNER_HELPERS
    if _RUNNER_HELPERS is None:
        from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
        from vllm.v1.worker.gpu.sample.output import SamplerOutput
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled
        from vllm.v1.worker.gpu.spec_decode.sparse_topk_reject import (
            sparse_topk_gumbel_sample,
            sparse_topk_rejection_sample,
        )

        _RUNNER_HELPERS = (
            get_num_sampled_and_rejected,
            SamplerOutput,
            gather_draft_sampled,
            sparse_topk_rejection_sample,
            sparse_topk_gumbel_sample,
        )
    return _RUNNER_HELPERS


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
    _EXT = load_hvllm_extension("sm75_exact_lmhead_ext", __file__)
    return _EXT


@dataclass
class ExactLMHeadState:
    q4_packed: torch.Tensor | None
    row_meta: torch.Tensor | None
    q8_packed: torch.Tensor | None
    row_meta_q8: torch.Tensor | None
    N: int
    K: int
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
    # Multi-token (2 <= M <= 8) scratch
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
    # Phase 8 Station 1 Q8-MIPS Top-K scratch (~200 KiB total)
    h_q8_mma: torch.Tensor | None
    q8_ctrl_u32: torch.Tensor | None
    q8_hist_u32: torch.Tensor | None
    q8_inc_rows: torch.Tensor | None
    q8_inc_vals: torch.Tensor | None
    q8_surv_vals: torch.Tensor | None
    q8_surv_gids: torch.Tensor | None
    q8_out_vals: torch.Tensor | None
    q8_out_ids: torch.Tensor | None
    q8_eff_seed: torch.Tensor | None
    # Phase 8 1-Pass NF12 MedM Exact Argmax scratch (M=9..32, ~1 KiB total)
    medm_packed_buf: torch.Tensor
    medm_out_val: torch.Tensor
    medm_out_id: torch.Tensor
    medm_global_val: torch.Tensor
    medm_global_id: torch.Tensor
    # Phase 9 1-Pass NF12 MedM Exact Top-K scratch (1 <= M <= 32, 1 <= top_k <= 64)
    medm_topk_grid_ctas: int
    medm_topk_ws: torch.Tensor
    medm_topk_loc_vals: torch.Tensor
    medm_topk_loc_ids: torch.Tensor
    medm_topk_out_vals: torch.Tensor
    medm_topk_out_ids: torch.Tensor
    medm_topk_eff_seeds: torch.Tensor
    # Pinned-CPU + GPU 4-slot ring buffers for zero-sync non_blocking H2D params
    medm_topk_temps_cpu: torch.Tensor
    medm_topk_temps_gpu: torch.Tensor
    medm_topk_topps_cpu: torch.Tensor
    medm_topk_topps_gpu: torch.Tensor
    medm_topk_topks_cpu: torch.Tensor
    medm_topk_topks_gpu: torch.Tensor
    medm_topk_seeds_cpu: torch.Tensor
    medm_topk_seeds_gpu: torch.Tensor
    medm_topk_ring_idx: int


def maybe_build_exact_lmhead_state(layer: torch.nn.Module, w_fp16: torch.Tensor) -> ExactLMHeadState | None:
    ext = get_exact_lmhead_ext()
    if ext is None or torch.cuda.is_current_stream_capturing():
        return None
    if not (
        w_fp16.is_cuda
        and w_fp16.dtype == torch.float16
        and w_fp16.ndim == 2
        and w_fp16.is_contiguous()
        and w_fp16.shape[0] >= 8192
        and w_fp16.shape[1] > 0
        and (w_fp16.shape[1] % 64) == 0
    ):
        return None
    if getattr(layer, "bias", None) is not None:
        return None

    N = int(w_fp16.shape[0])
    K = int(w_fp16.shape[1])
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

    q4_packed = None
    row_meta = None
    if K == 2048 and N >= 65536:
        with torch.no_grad():
            q4_packed, row_meta = ext.build_q4_index(w_fp16)

    q8_packed = None
    row_meta_q8 = None
    if is_exact_lmhead_q8_enabled() and hasattr(ext, "build_q8_index"):
        with torch.no_grad():
            q8_packed, row_meta_q8 = ext.build_q8_index(w_fp16)

    if q4_packed is None and q8_packed is None:
        return None

    q4_mb = (
        (q4_packed.numel() * 4 + row_meta.numel() * 4) / (1024.0 * 1024.0)
        if q4_packed is not None and row_meta is not None
        else 0.0
    )
    q8_mb = (
        (q8_packed.numel() * 4 + row_meta_q8.numel() * 4) / (1024.0 * 1024.0)
        if q8_packed is not None and row_meta_q8 is not None
        else 0.0
    )
    logger.info_once(
        "Exact MIPS lm_head ACTIVE (N=%d, K=%d, valid_n=%d, start=%d, tp=%d, q4=%.1f MiB, q8=%.1f MiB).",
        N,
        K,
        valid_n,
        vocab_start,
        tp_size,
        q4_mb,
        q8_mb,
    )
    ub_buf_m = torch.empty((N, 8), dtype=torch.float32, device=dev)
    has_q8 = q8_packed is not None
    sm_count = get_device_sm_count(dev) or 68
    medm_topk_grid_ctas = max(32, min(sm_count * 2, 256))
    return ExactLMHeadState(
        q4_packed=q4_packed,
        row_meta=row_meta,
        q8_packed=q8_packed,
        row_meta_q8=row_meta_q8,
        N=N,
        K=K,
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
        h_q8_mma=torch.empty((2, K // 16, 32), dtype=torch.int32, device=dev) if has_q8 else None,
        q8_ctrl_u32=torch.empty((64,), dtype=torch.int32, device=dev) if has_q8 else None,
        q8_hist_u32=torch.empty((8, 64), dtype=torch.int32, device=dev) if has_q8 else None,
        q8_inc_rows=torch.empty((8, _Q8_MAX_TOP_K), dtype=torch.int32, device=dev) if has_q8 else None,
        q8_inc_vals=torch.empty((8, _Q8_MAX_TOP_K), dtype=torch.float32, device=dev) if has_q8 else None,
        q8_surv_vals=torch.empty((8, _Q8_MAX_SURV_PER_TOK), dtype=torch.float32, device=dev) if has_q8 else None,
        q8_surv_gids=torch.empty((8, _Q8_MAX_SURV_PER_TOK), dtype=torch.int32, device=dev) if has_q8 else None,
        q8_out_vals=torch.empty((8, _Q8_MAX_TOP_K), dtype=torch.float32, device=dev) if has_q8 else None,
        q8_out_ids=torch.empty((8, _Q8_MAX_TOP_K), dtype=torch.int64, device=dev) if has_q8 else None,
        q8_eff_seed=torch.empty((1,), dtype=torch.int64, device=dev) if has_q8 else None,
        medm_packed_buf=torch.zeros((32,), dtype=torch.int64, device=dev),
        medm_out_val=torch.empty((32,), dtype=torch.float32, device=dev),
        medm_out_id=torch.empty((32,), dtype=torch.int64, device=dev),
        medm_global_val=torch.empty((32,), dtype=torch.float32, device=dev),
        medm_global_id=torch.empty((32,), dtype=torch.int64, device=dev),
        medm_topk_grid_ctas=medm_topk_grid_ctas,
        medm_topk_ws=torch.empty((32 * medm_topk_grid_ctas * _NF12_MEDM_MAX_TOP_K,), dtype=torch.int64, device=dev),
        medm_topk_loc_vals=torch.empty((32, _NF12_MEDM_MAX_TOP_K), dtype=torch.float32, device=dev),
        medm_topk_loc_ids=torch.empty((32, _NF12_MEDM_MAX_TOP_K), dtype=torch.int64, device=dev),
        medm_topk_out_vals=torch.empty((32, _NF12_MEDM_MAX_TOP_K), dtype=torch.float32, device=dev),
        medm_topk_out_ids=torch.empty((32, _NF12_MEDM_MAX_TOP_K), dtype=torch.int64, device=dev),
        medm_topk_eff_seeds=torch.empty((32,), dtype=torch.int64, device=dev),
        medm_topk_temps_cpu=torch.empty((4, 32), dtype=torch.float32, pin_memory=True),
        medm_topk_temps_gpu=torch.empty((4, 32), dtype=torch.float32, device=dev),
        medm_topk_topps_cpu=torch.empty((4, 32), dtype=torch.float32, pin_memory=True),
        medm_topk_topps_gpu=torch.empty((4, 32), dtype=torch.float32, device=dev),
        medm_topk_topks_cpu=torch.empty((4, 32), dtype=torch.int32, pin_memory=True),
        medm_topk_topks_gpu=torch.empty((4, 32), dtype=torch.int32, device=dev),
        medm_topk_seeds_cpu=torch.empty((4, 32), dtype=torch.int64, pin_memory=True),
        medm_topk_seeds_gpu=torch.empty((4, 32), dtype=torch.int64, device=dev),
        medm_topk_ring_idx=0,
    )


def _get_tp2_lmh_ptrs(st: ExactLMHeadState) -> tuple[int, int, int, int, int, int] | None:
    if st.tp_size == 2:
        _, sm75_ipc_ready, get_lmh_cand_ptrs = _get_ipc_funcs()
        if not sm75_ipc_ready():
            return None
        return get_lmh_cand_ptrs()
    return (0, 0, 0, 0, 0, 0)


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
    if st is None or st.q4_packed is None or st.K != 2048 or nf12_w is None or ext is None:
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
    """Zero-sync universal exact MIPS lm_head for M=1 T>0 + min_p/top_k/top_p/penalties."""
    st: ExactLMHeadState | None = getattr(lm_head, "_exact_lmhead_state", None)
    nf12_w = getattr(lm_head, "_nf12_w", None)
    ext = get_exact_lmhead_ext()
    if (
        st is None
        or st.q4_packed is None
        or st.K != 2048
        or nf12_w is None
        or ext is None
        or not hasattr(ext, "stage1_filtered_incumbent")
    ):
        return None
    lmh_ptrs = _get_tp2_lmh_ptrs(st)
    if lmh_ptrs is None:
        return None
    tp_rank, peer_cand, local_cand, peer_hdr, local_hdr, d_lmh_seq = lmh_ptrs
    if st.tp_size == 2:
        ipc_tp2_topk1_reduce_f32_into, _, _ = _get_ipc_funcs()

    h_c = h_row if (h_row.is_contiguous() and h_row.shape == (1, 2048)) else h_row.reshape(1, 2048).contiguous()
    if h_c.dtype != torch.float16:
        return None
    pos_arg = pos_gpu if pos_gpu.dtype == torch.int64 else pos_gpu.to(torch.int64)

    slot = st.ring_idx
    st.ring_idx = (slot + 1) & 3
    dst = st.global_id_ring[slot]

    if min_p <= 0.0 and hasattr(ext, "direct_stage4_sample"):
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
            "Phase 5 Track 6 Direct Exact NF12 Sampler FIRED (temp=%.3f, top_k=%d, top_p=%.3f, pen=%d).",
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


def exact_lmhead_q8_topk_sample_m1(
    h_row: torch.Tensor,  # [1, K] fp16
    lm_head: torch.nn.Module,
    temperature: float,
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
    """Q8-MIPS exact Top-K (+ top_p + non-increasing penalties) M=1 sampler."""
    st: ExactLMHeadState | None = getattr(lm_head, "_exact_lmhead_state", None)
    nf12_w = getattr(lm_head, "_nf12_w", None)
    ext = get_exact_lmhead_ext()
    if (
        st is None
        or st.q8_packed is None
        or nf12_w is None
        or ext is None
        or not hasattr(ext, "q8_topk_m")
        or top_k < 1
        or top_k > _Q8_MAX_TOP_K
    ):
        return None
    if h_row.dtype != torch.float16 or int(h_row.shape[-1]) != st.K:
        return None
    lmh_ptrs = _get_tp2_lmh_ptrs(st)
    if lmh_ptrs is None:
        return None
    tp_rank, peer_cand, local_cand, peer_hdr, local_hdr, d_lmh_seq = lmh_ptrs

    h_c = h_row if (h_row.is_contiguous() and h_row.shape == (1, st.K)) else h_row.reshape(1, st.K).contiguous()
    pos_arg = pos_gpu if pos_gpu.dtype == torch.int64 else pos_gpu.to(torch.int64)

    slot = st.ring_idx
    st.ring_idx = (slot + 1) & 3
    dst = st.global_id_ring[slot]

    ext.q8_topk_m(
        h_c,
        st.q8_packed,
        st.row_meta_q8,
        nf12_w.packed,
        nf12_w.escapes,
        nf12_w.exp_base,
        st.valid_n,
        st.vocab_start,
        float(temperature),
        int(top_k),
        float(top_p),
        float(rep_p),
        float(freq_p),
        float(pres_p),
        int(seed),
        pos_arg,
        prompt_bin_mask_row,
        output_bin_counts_row,
        None,
        True,
        st.h_q8_mma,
        st.h_stats_m,
        st.ub_buf_m,
        st.cand_ids,
        st.cand_masks,
        st.q8_ctrl_u32,
        st.q8_hist_u32,
        st.q8_inc_rows,
        st.q8_inc_vals,
        st.tau_global_m,
        st.q8_surv_vals,
        st.q8_surv_gids,
        None,
        dst,
        None,
        int(tp_rank),
        int(st.tp_size),
        int(peer_cand),
        int(local_cand),
        int(peer_hdr),
        int(local_hdr),
        int(d_lmh_seq),
    )
    logger.info_once(
        "Phase 8 Station 1 Q8-MIPS Exact Top-K M=1 Sampler FIRED (K=%d, temp=%.3f, top_k=%d, top_p=%.3f, pen=%d).",
        st.K,
        float(temperature),
        int(top_k),
        float(top_p),
        1 if output_bin_counts_row is not None else 0,
    )
    return dst


def exact_lmhead_q8_topk_m(
    h_rows: torch.Tensor,  # [M, K] fp16 (2 <= M <= 8)
    lm_head: torch.nn.Module,
    temperature: float,
    top_k: int,
    top_p: float,
    rep_p: float,
    freq_p: float,
    pres_p: float,
    seed: int,
    prompt_bin_mask_row: torch.Tensor | None,
    output_bin_counts_row: torch.Tensor | None,
    draft_sampled: torch.Tensor | None,
    active_m: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Q8-MIPS exact Top-K (+ /T + top_p + intra-block penalties) for 1 <= M <= 8."""
    if not is_exact_lmhead_m_enabled():
        return None
    st: ExactLMHeadState | None = getattr(lm_head, "_exact_lmhead_state", None)
    nf12_w = getattr(lm_head, "_nf12_w", None)
    ext = get_exact_lmhead_ext()
    if (
        st is None
        or st.q8_packed is None
        or nf12_w is None
        or ext is None
        or not hasattr(ext, "q8_topk_m")
        or top_k < 1
        or top_k > _Q8_MAX_TOP_K
    ):
        return None
    M = int(h_rows.shape[0])
    if M < 1 or M > 8 or h_rows.ndim != 2 or int(h_rows.shape[1]) != st.K:
        return None
    if h_rows.dtype != torch.float16:
        return None
    lmh_ptrs = _get_tp2_lmh_ptrs(st)
    if lmh_ptrs is None:
        return None
    tp_rank, peer_cand, local_cand, peer_hdr, local_hdr, d_lmh_seq = lmh_ptrs

    h_c = h_rows if h_rows.is_contiguous() else h_rows.contiguous()
    out_vals = st.q8_out_vals.view(-1)[: M * top_k].view(M, top_k)
    out_ids = st.q8_out_ids.view(-1)[: M * top_k].view(M, top_k)

    ext.q8_topk_m(
        h_c,
        st.q8_packed,
        st.row_meta_q8,
        nf12_w.packed,
        nf12_w.escapes,
        nf12_w.exp_base,
        st.valid_n,
        st.vocab_start,
        float(temperature),
        int(top_k),
        float(top_p),
        float(rep_p),
        float(freq_p),
        float(pres_p),
        int(seed),
        None,
        prompt_bin_mask_row,
        output_bin_counts_row,
        draft_sampled,
        False,
        st.h_q8_mma,
        st.h_stats_m,
        st.ub_buf_m,
        st.cand_ids,
        st.cand_masks,
        st.q8_ctrl_u32,
        st.q8_hist_u32,
        st.q8_inc_rows,
        st.q8_inc_vals,
        st.tau_global_m,
        st.q8_surv_vals,
        st.q8_surv_gids,
        out_vals,
        out_ids,
        st.q8_eff_seed,
        int(tp_rank),
        int(st.tp_size),
        int(peer_cand),
        int(local_cand),
        int(peer_hdr),
        int(local_hdr),
        int(d_lmh_seq),
        active_m,
    )
    logger.info_once(
        "Phase 8 Station 1 Q8-MIPS Exact Top-K M=%d Spec FIRED (K=%d, temp=%.3f, top_k=%d, top_p=%.3f, pen=%d).",
        M,
        st.K,
        float(temperature),
        int(top_k),
        float(top_p),
        1 if output_bin_counts_row is not None else 0,
    )
    return out_vals, out_ids, st.q8_eff_seed


def exact_lmhead_nf12_medm_topk(
    h_rows: torch.Tensor,          # [M, K] fp16 (1 <= M <= 32)
    lm_head: torch.nn.Module,
    tok_temps: list[float],        # len M
    tok_top_ps: list[float],       # len M
    tok_top_ks: list[int],         # len M (each 1..64)
    req_seeds: list[int],          # len num_reqs
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Phase 9: 1-Pass Fused NF12 MedM Exact Top-K + 1-CTA TP2 Merge + /T + Top-P + Seed Sync."""
    if not _NF12_MEDM_TOPK_ENABLED:
        return None
    st: ExactLMHeadState | None = getattr(lm_head, "_exact_lmhead_state", None)
    nf12_w = getattr(lm_head, "_nf12_w", None)
    if st is None or nf12_w is None:
        return None
    from vllm.model_executor.layers.nf12_linear import get_nf12_ext

    nf12_ext = get_nf12_ext()
    if (
        nf12_ext is None
        or not hasattr(nf12_ext, "nf12_medm_topk")
        or not hasattr(nf12_ext, "nf12_tp2_topk_merge_filter")
    ):
        return None
    M = int(h_rows.shape[0])
    max_tk = max(tok_top_ks)
    num_reqs = len(req_seeds)
    if (
        M < 1
        or M > 32
        or max_tk < 1
        or max_tk > _NF12_MEDM_MAX_TOP_K
        or num_reqs > 32
        or h_rows.ndim != 2
        or int(h_rows.shape[1]) != st.K
        or h_rows.dtype != torch.float16
    ):
        return None
    lmh_ptrs = _get_tp2_lmh_ptrs(st)
    if lmh_ptrs is None:
        return None
    tp_rank, peer_cand, local_cand, peer_hdr, local_hdr, d_lmh_seq = lmh_ptrs

    h_c = h_rows if h_rows.is_contiguous() else h_rows.contiguous()
    dev = h_c.device
    loc_vals = st.medm_topk_loc_vals.view(-1)[: M * max_tk].view(M, max_tk)
    loc_ids = st.medm_topk_loc_ids.view(-1)[: M * max_tk].view(M, max_tk)
    out_vals = st.medm_topk_out_vals.view(-1)[: M * max_tk].view(M, max_tk)
    out_ids = st.medm_topk_out_ids.view(-1)[: M * max_tk].view(M, max_tk)
    eff_seeds = st.medm_topk_eff_seeds[:num_reqs]

    nf12_ext.nf12_medm_topk(
        h_c,
        nf12_w.packed,
        nf12_w.escapes,
        int(nf12_w.exp_base),
        int(st.N),
        int(st.K),
        int(st.valid_n),
        int(st.vocab_start),
        None,
        int(max_tk),
        st.medm_topk_ws,
        loc_vals,
        loc_ids,
        int(st.medm_topk_grid_ctas),
    )
    slot = st.medm_topk_ring_idx & 3
    st.medm_topk_ring_idx = (slot + 1) & 3
    c_temps = st.medm_topk_temps_cpu[slot, :M]
    c_topps = st.medm_topk_topps_cpu[slot, :M]
    c_topks = st.medm_topk_topks_cpu[slot, :M]
    c_seeds = st.medm_topk_seeds_cpu[slot, :num_reqs]
    c_temps.numpy()[:] = tok_temps
    c_topps.numpy()[:] = tok_top_ps
    c_topks.numpy()[:] = tok_top_ks
    c_seeds.numpy()[:] = req_seeds
    t_temps = st.medm_topk_temps_gpu[slot, :M]
    t_top_ps = st.medm_topk_topps_gpu[slot, :M]
    t_top_ks = st.medm_topk_topks_gpu[slot, :M]
    t_seeds = st.medm_topk_seeds_gpu[slot, :num_reqs]
    t_temps.copy_(c_temps, non_blocking=True)
    t_top_ps.copy_(c_topps, non_blocking=True)
    t_top_ks.copy_(c_topks, non_blocking=True)
    t_seeds.copy_(c_seeds, non_blocking=True)
    nf12_ext.nf12_tp2_topk_merge_filter(
        loc_vals,
        loc_ids,
        t_temps,
        t_top_ps,
        t_top_ks,
        t_seeds,
        int(tp_rank),
        int(st.tp_size),
        int(peer_cand),
        int(local_cand),
        int(peer_hdr),
        int(local_hdr),
        int(d_lmh_seq),
        out_vals,
        out_ids,
        eff_seeds,
    )
    logger.info_once(
        "Phase 9 1-Pass NF12 MedM Exact Top-K LMHead FIRED (M=%d, reqs=%d, max_k=%d, tp=%d).",
        M,
        num_reqs,
        max_tk,
        st.tp_size,
    )
    return out_vals, out_ids, eff_seeds


def exact_lmhead_argmax_m(
    h_rows: torch.Tensor,  # [M, 2048] fp16 (2 <= M <= 32)
    lm_head: torch.nn.Module,
    active_m: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Returns [M] int64 exact global argmax for 2 <= M <= 32 (8-row chunked for M > 8)."""
    if not is_exact_lmhead_m_enabled():
        return None
    st: ExactLMHeadState | None = getattr(lm_head, "_exact_lmhead_state", None)
    nf12_w = getattr(lm_head, "_nf12_w", None)
    ext = get_exact_lmhead_ext()
    if (
        st is None
        or st.q4_packed is None
        or st.K != 2048
        or nf12_w is None
        or ext is None
        or not hasattr(ext, "stage1_incumbent_m")
    ):
        return None
    M = int(h_rows.shape[0])
    if M < 2 or M > 32 or h_rows.ndim != 2 or int(h_rows.shape[1]) != 2048:
        return None
    if h_rows.dtype != torch.float16:
        return None
    if st.tp_size == 2:
        ipc_tp2_topk1_reduce_f32_into, sm75_ipc_ready, _ = _get_ipc_funcs()
        if not sm75_ipc_ready():
            return None

    h_c = h_rows if h_rows.is_contiguous() else h_rows.contiguous()

    def _run_chunk(hc_sub: torch.Tensor, am_sub: torch.Tensor | None) -> torch.Tensor:
        mc = int(hc_sub.shape[0])
        if mc == 1:
            tok1 = exact_lmhead_sample_m1(hc_sub, lm_head, 0.0, 0, None)
            assert tok1 is not None
            return tok1
        ext.stage1_incumbent_m(
            hc_sub,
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
            st.tau_local_m[:mc],
            am_sub,
        )
        if st.tp_size == 2:
            ipc_tp2_topk1_reduce_f32_into(
                st.tau_local_m[:mc],
                st.dummy_id_m[:mc],
                st.tau_global_m[:mc],
                st.global_id_m[:mc],
            )
            tau_g = st.tau_global_m[:mc]
        else:
            tau_g = st.tau_local_m[:mc]

        ext.stage2_verify_m(
            hc_sub,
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
            st.out_val_m[:mc],
            st.out_id_m[:mc],
            am_sub,
        )
        if st.tp_size == 2:
            ipc_tp2_topk1_reduce_f32_into(
                st.out_val_m[:mc],
                st.out_id_m[:mc],
                st.global_val_m[:mc],
                st.global_id_m[:mc],
            )
            return st.global_id_m[:mc]
        return st.out_id_m[:mc]

    if M <= 8:
        return _run_chunk(h_c, active_m)
    if os.environ.get("VLLM_HVLLM_NF12_MEDM_ARGMAX", "1") != "0":
        from vllm.model_executor.layers.nf12_linear import get_nf12_ext

        nf12_ext = get_nf12_ext()
        if nf12_ext is not None and hasattr(nf12_ext, "nf12_medm_argmax"):
            nf12_ext.nf12_medm_argmax(
                h_c,
                nf12_w.packed,
                nf12_w.escapes,
                int(nf12_w.exp_base),
                int(st.N),
                int(st.K),
                int(st.valid_n),
                int(st.vocab_start),
                st.medm_packed_buf,
                st.medm_out_val,
                st.medm_out_id,
            )
            logger.info_once(
                "Phase 8 1-Pass NF12 MedM Exact Argmax lm_head M=%d ACTIVE (0-ULP).",
                M,
            )
            if st.tp_size == 2:
                ipc_tp2_topk1_reduce_f32_into(
                    st.medm_out_val[:M],
                    st.medm_out_id[:M],
                    st.medm_global_val[:M],
                    st.medm_global_id[:M],
                )
                return st.medm_global_id[:M]
            return st.medm_out_id[:M]
    out = h_c.new_empty((M,), dtype=torch.int64)
    for r0 in range(0, M, 8):
        r1 = min(M, r0 + 8)
        am_sub = (
            active_m[r0 // 8 : r0 // 8 + 1]
            if (active_m is not None and active_m.numel() > r0 // 8)
            else None
        )
        out[r0:r1].copy_(_run_chunk(h_c[r0:r1], am_sub))
    return out


def exact_lmhead_greedy_reject_m(
    h_rows: torch.Tensor,  # [M, 2048] fp16 (2 <= M <= 32)
    lm_head: torch.nn.Module,
    draft_sampled: torch.Tensor,  # [M] int32/int64
    cu_num_logits: torch.Tensor,  # [num_reqs + 1] int32
    num_speculative_steps: int,
    active_m: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Returns (sampled [num_reqs, num_spec_steps+1] int64, num_sampled [num_reqs] int32), or None."""
    target_argmax = exact_lmhead_argmax_m(h_rows, lm_head, active_m=active_m)
    if target_argmax is None:
        return None
    ext = get_exact_lmhead_ext()
    assert ext is not None
    num_reqs = int(cu_num_logits.shape[0]) - 1
    sampled = h_rows.new_empty((num_reqs, num_speculative_steps + 1), dtype=torch.int64)
    num_sampled = h_rows.new_empty((num_reqs,), dtype=torch.int32)
    ext.greedy_reject_from_argmax(
        sampled, num_sampled, target_argmax, draft_sampled, cu_num_logits
    )
    logger.info_once(
        "Phase 8 Exact MIPS lm_head M=%d (reqs=%d) greedy-spec fast-path FIRED.",
        int(h_rows.shape[0]),
        num_reqs,
    )
    return sampled, num_sampled


def _extract_supported_filter_params(
    sampler,
    req_idx: int,
    vocab_size: int,
) -> tuple[float, float, int, float, float, float, torch.Tensor | None, torch.Tensor | None] | None:
    """Validate logits processors and return (min_p, top_p, top_k, rep_p, freq_p, pres_p, pm_row, oc_row)."""
    if len(sampler.logits_processors) != 3:
        return None
    logit_bias_st, pen_st, bad_words_st = sampler.logits_processors
    if bool(logit_bias_st.use_logit_bias[req_idx]):
        return None
    if int(bad_words_st.num_bad_words.np[req_idx]) > 0:
        return None
    tb = sampler.thinking_budget_state
    if tb.enabled and bool(tb.use_thinking_budget[req_idx]):
        return None

    rep_p, freq_p, pres_p = 1.0, 0.0, 0.0
    pm_row = None
    oc_row = None
    if bool(pen_st.use_penalty[req_idx]):
        rep_p = float(pen_st.repetition_penalty.np[req_idx])
        freq_p = float(pen_st.frequency_penalty.np[req_idx])
        pres_p = float(pen_st.presence_penalty.np[req_idx])
        if rep_p < 1.0 or freq_p < 0.0 or pres_p < 0.0:
            return None
        pm_row = pen_st.prompt_bin_mask[req_idx]
        oc_row = pen_st.output_bin_counts[req_idx]

    ss = sampler.sampling_states
    min_p = float(ss.min_p.np[req_idx])
    top_p = float(ss.top_p.np[req_idx])
    top_k = int(ss.top_k.np[req_idx])
    if top_p <= 0.0 or top_p > 1.0:
        return None
    return (min_p, top_p, top_k, rep_p, freq_p, pres_p, pm_row, oc_row)


def try_exact_lmhead_sample(
    runner,
    hidden_states: torch.Tensor,
    input_batch,
    grammar_output,
    *,
    active_m: torch.Tensor | None = None,
):
    """Unified ModelRunner fast-path dispatcher for single- and multi-request Exact MIPS lm_head."""
    sampler = runner.sampler
    num_reqs = int(input_batch.num_reqs)
    if (
        runner.batch_sharder is not None
        or grammar_output is not None
        or sampler is None
        or num_reqs < 1
        or num_reqs > 8
        or sampler.compute_nans
        or sampler.return_sampling_mask
        or sampler.trace_replay_state is not None
    ):
        return None

    M = int(input_batch.logits_indices.shape[0])
    is_spec = input_batch.num_draft_tokens > 0
    if not is_spec:
        if M != num_reqs or M > 8 or sampler.use_fp64_gumbel:
            return None
    else:
        if M < 2 or M > 32:
            return None

    idx_mapping_np = input_batch.idx_mapping_np
    if sampler.get_logprobs_dims(idx_mapping_np) is not None:
        return None

    ss = sampler.sampling_states
    lm = getattr(runner.model, "language_model", runner.model)
    lm_head = getattr(lm, "lm_head", None)
    logits_proc = getattr(lm, "logits_processor", None)
    st: ExactLMHeadState | None = getattr(lm_head, "_exact_lmhead_state", None) if lm_head is not None else None
    if (
        st is None
        or logits_proc is None
        or getattr(logits_proc, "scale", 1.0) != 1.0
        or getattr(logits_proc, "soft_cap", None) is not None
        or getattr(logits_proc, "head_dtype", None) not in (None, torch.float16)
        or getattr(logits_proc, "logits_as_input", False)
    ):
        return None

    (
        get_num_sampled_and_rejected,
        SamplerOutput,
        gather_draft_sampled,
        sparse_topk_rejection_sample,
        sparse_topk_gumbel_sample,
    ) = _get_runner_helpers()

    # ------------------------------------------------------------------
    # Path A: Non-speculative decode (M == num_reqs, 1 <= M <= 8)
    # ------------------------------------------------------------------
    if not is_spec:
        if num_reqs == 1:
            req_idx = int(idx_mapping_np[0])
            temp = float(ss.temperature.np[req_idx])
            if temp < 0.0:
                return None
            may_mask = bool(sampler.may_mask_logits[req_idx])
            filter_params = None
            if may_mask:
                if temp == 0.0:
                    return None
                filter_params = _extract_supported_filter_params(sampler, req_idx, runner.vocab_size)
                if filter_params is None:
                    return None
            sample_hidden_states = (
                hidden_states if hidden_states.shape[0] == 1 else hidden_states[input_batch.logits_indices]
            )
            seed = int(ss.seeds.np[req_idx]) if temp > 0.0 else 0
            if temp > 0.0:
                pos_gpu = (
                    input_batch.positions[:1]
                    if hidden_states.shape[0] == 1
                    else input_batch.positions[input_batch.logits_indices]
                )
            else:
                pos_gpu = None

            if filter_params is not None:
                min_p, top_p, top_k, rep_p, freq_p, pres_p, pm_row, oc_row = filter_params
                if min_p == 0.0 and 1 <= top_k <= _Q8_MAX_TOP_K and top_k < runner.vocab_size and st.q8_packed is not None:
                    sampled = exact_lmhead_q8_topk_sample_m1(
                        sample_hidden_states,
                        lm_head,
                        temp,
                        top_k,
                        top_p,
                        rep_p,
                        freq_p,
                        pres_p,
                        seed,
                        pos_gpu,
                        pm_row,
                        oc_row,
                    )
                else:
                    sampled = exact_lmhead_sample_filtered_m1(
                        sample_hidden_states,
                        lm_head,
                        temp,
                        min_p,
                        top_k,
                        top_p,
                        rep_p,
                        freq_p,
                        pres_p,
                        seed,
                        pos_gpu,
                        pm_row,
                        oc_row,
                    )
            else:
                sampled = exact_lmhead_sample_m1(sample_hidden_states, lm_head, temp, seed, pos_gpu)
            if sampled is None:
                return None

            if int(runner.req_states.num_computed_tokens_np[req_idx]) >= int(
                runner.req_states.prefill_len.np[req_idx]
            ):
                const_pair = getattr(runner, "_p5_const_sampled_1_0", None)
                if const_pair is None or const_pair[0].dtype != input_batch.seq_lens.dtype:
                    const_pair = (
                        torch.ones((1,), dtype=input_batch.seq_lens.dtype, device=input_batch.seq_lens.device),
                        torch.zeros((1,), dtype=input_batch.seq_lens.dtype, device=input_batch.seq_lens.device),
                    )
                    runner._p5_const_sampled_1_0 = const_pair
                num_sampled, num_rejected = const_pair
            else:
                num_sampled, num_rejected = get_num_sampled_and_rejected(
                    input_batch.seq_lens.new_ones(1),
                    input_batch.seq_lens,
                    input_batch.cu_num_logits,
                    input_batch.idx_mapping,
                    runner.req_states.prefill_len.gpu,
                )
            return SamplerOutput(
                sampled_token_ids=sampled.view(1, 1),
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                sampling_mask_tensors=None,
            )

        # Multi-request non-speculative (2 <= num_reqs <= 8)
        temps = [float(ss.temperature.np[int(r)]) for r in idx_mapping_np]
        if any(t < 0.0 for t in temps):
            return None
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        if all(t == 0.0 for t in temps) and not any(bool(sampler.may_mask_logits[int(r)]) for r in idx_mapping_np):
            argmax = exact_lmhead_argmax_m(sample_hidden_states, lm_head)
            if argmax is None:
                return None
            sampled_ids = argmax.clone().view(num_reqs, 1)
            logger.info_once(
                "Phase 8 Multi-Req Exact Q4-MIPS lm_head greedy FIRED (num_reqs=%d).",
                num_reqs,
            )
        elif all(t > 0.0 for t in temps) and st.q8_packed is not None:
            # Uniform (temp, top_k, top_p) with min_p == 0 and no penalties -> single-pass Q8-MIPS!
            t0 = temps[0]
            if any(t != t0 for t in temps):
                return None
            fp0 = _extract_supported_filter_params(sampler, int(idx_mapping_np[0]), runner.vocab_size)
            if fp0 is None:
                return None
            min_p0, top_p0, top_k0, rep_p0, freq_p0, pres_p0, _, oc0 = fp0
            if (
                min_p0 != 0.0
                or top_k0 < 1
                or top_k0 > _Q8_MAX_TOP_K
                or top_k0 >= runner.vocab_size
                or oc0 is not None
            ):
                return None
            for r in idx_mapping_np[1:]:
                fpr = _extract_supported_filter_params(sampler, int(r), runner.vocab_size)
                if fpr is None or fpr[:6] != fp0[:6] or fpr[7] is not None:
                    return None
            q8_res = exact_lmhead_q8_topk_m(
                sample_hidden_states,
                lm_head,
                t0,
                top_k0,
                top_p0,
                1.0,
                0.0,
                0.0,
                int(ss.seeds.np[int(idx_mapping_np[0])]),
                None,
                None,
                None,
            )
            if q8_res is None:
                return None
            target_vals, target_ids, _ = q8_res
            pos_gpu = input_batch.positions[input_batch.logits_indices]
            sampled_ids = sparse_topk_gumbel_sample(
                target_vals,
                target_ids,
                pos_gpu,
                input_batch.idx_mapping,
                ss.temperature.gpu,
                ss.seeds.gpu,
                use_fp64=sampler.use_fp64_gumbel,
            ).view(num_reqs, 1)
            logger.info_once(
                "Phase 8 Multi-Req Exact Q8-MIPS lm_head T>0 FIRED (num_reqs=%d, top_k=%d).",
                num_reqs,
                top_k0,
            )
        else:
            return None

        num_sampled, num_rejected = get_num_sampled_and_rejected(
            input_batch.seq_lens.new_ones(num_reqs),
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            runner.req_states.prefill_len.gpu,
        )
        return SamplerOutput(
            sampled_token_ids=sampled_ids,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sampling_mask_tensors=None,
        )

    # ------------------------------------------------------------------
    # Path B: Speculative verification (1 <= num_reqs <= 8, 2 <= M <= 32)
    # ------------------------------------------------------------------
    rs = runner.rejection_sampler
    if (
        rs is None
        or runner.speculator is None
        or rs.synthetic_conditional_rates is not None
        or rs.fly_window_size != 0
        or rs.watermark_key is not None
        or rs.enable_adaptive_verification
        or int(input_batch.cu_num_logits_np[0]) != 0
        or int(input_batch.cu_num_logits_np[num_reqs]) != M
    ):
        return None
    dl = runner.speculator.draft_logits
    if dl is not None and dl.values is not None and int(dl.values.size(-1)) < runner.vocab_size:
        return None

    temps = [float(ss.temperature.np[int(r)]) for r in idx_mapping_np]
    if any(t < 0.0 for t in temps):
        return None

    # Validate per-req logit counts <= num_speculative_steps + 1
    cu_np = input_batch.cu_num_logits_np
    max_step_rows = int(rs.num_speculative_steps) + 1
    req_lens = [int(cu_np[i + 1] - cu_np[i]) for i in range(num_reqs)]
    if any(ml < 1 or ml > max_step_rows for ml in req_lens):
        return None

    sample_hidden_states = hidden_states[input_batch.logits_indices]
    am_arg = (
        active_m
        if (
            active_m is not None
            and (
                (num_reqs == 1 and M <= 8)
                or (
                    int(active_m.numel()) == num_reqs
                    and all(ml == req_lens[0] for ml in req_lens)
                )
            )
        )
        else None
    )

    if all(t == 0.0 for t in temps):
        if M > _EXACT_LMHEAD_GREEDY_MAX_M:
            return None
        if any(bool(sampler.may_mask_logits[int(r)]) for r in idx_mapping_np):
            return None
        draft_sampled, _ = gather_draft_sampled(
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            runner.req_states.prefill_len.gpu,
            active_m=am_arg,
        )
        res = exact_lmhead_greedy_reject_m(
            sample_hidden_states,
            lm_head,
            draft_sampled,
            input_batch.cu_num_logits,
            int(rs.num_speculative_steps),
            active_m=am_arg,
        )
        if res is None:
            return None
        sampled, num_sampled_raw = res
    elif all(t > 0.0 for t in temps):
        # T > 0 speculative fast path:
        #   1) 1-pass NF12 MedM Exact Top-K for C>=2 or M>=9 (1<=top_k<=64, min_p==0, pen==0) -> -1.78 ms vs full LMHead!
        #   2) Q8-MIPS Top-K for C==1 M<=8 (supports penalties & top_k<=256).
        if dl is not None and getattr(dl, "sparse_ids", None) is None:
            return None
        if dl is not None and getattr(dl, "vocab_size", 0) > 0 and int(dl.vocab_size) < runner.vocab_size:
            return None
        fps = []
        for r in idx_mapping_np:
            fp = _extract_supported_filter_params(sampler, int(r), runner.vocab_size)
            if fp is None:
                return None
            min_p, top_p, top_k, rep_p, freq_p, pres_p, pm_row, oc_row = fp
            if min_p != 0.0 or top_k < 1 or top_k > _Q8_MAX_TOP_K or top_k >= runner.vocab_size:
                return None
            fps.append(fp)

        for i, ml in enumerate(req_lens):
            if ml < 2:
                return None
            if ml > 8 and fps[i][7] is not None:
                return None

        can_nf12_topk = (
            _NF12_MEDM_TOPK_ENABLED
            and (num_reqs >= 2 or M >= 9)
            and M <= 32
            and all(fp[2] <= _NF12_MEDM_MAX_TOP_K and fp[7] is None for fp in fps)
        )
        if not can_nf12_topk and (st.q8_packed is None or num_reqs > _EXACT_LMHEAD_Q8_SPEC_MAX_REQS):
            return None

        draft_sampled, pos = gather_draft_sampled(
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            runner.req_states.prefill_len.gpu,
            active_m=am_arg,
        )

        if can_nf12_topk:
            tok_temps: list[float] = []
            tok_top_ps: list[float] = []
            tok_top_ks: list[int] = []
            req_seeds: list[int] = []
            for i in range(num_reqs):
                r_state = int(idx_mapping_np[i])
                ml = req_lens[i]
                _, top_p, top_k, _, _, _, _, _ = fps[i]
                tok_temps.extend([temps[i]] * ml)
                tok_top_ps.extend([top_p] * ml)
                tok_top_ks.extend([top_k] * ml)
                req_seeds.append(int(ss.seeds.np[r_state]))
            nf12_res = exact_lmhead_nf12_medm_topk(
                sample_hidden_states,
                lm_head,
                tok_temps,
                tok_top_ps,
                tok_top_ks,
                req_seeds,
            )
            if nf12_res is None:
                return None
            target_vals, target_ids, eff_seeds = nf12_res
        elif num_reqs == 1 and M <= 8:
            _, top_p, top_k, rep_p, freq_p, pres_p, pm_row, oc_row = fps[0]
            q8_res = exact_lmhead_q8_topk_m(
                sample_hidden_states,
                lm_head,
                temps[0],
                top_k,
                top_p,
                rep_p,
                freq_p,
                pres_p,
                int(ss.seeds.np[int(idx_mapping_np[0])]),
                pm_row,
                oc_row,
                draft_sampled,
                active_m=am_arg,
            )
            if q8_res is None:
                return None
            target_vals, target_ids, eff_seeds = q8_res
        else:
            max_tk = max(fp[2] for fp in fps)
            target_vals = sample_hidden_states.new_full((M, max_tk), float("-inf"), dtype=torch.float32)
            target_ids = sample_hidden_states.new_full((M, max_tk), -1, dtype=torch.int64)
            eff_seeds = sample_hidden_states.new_empty((num_reqs,), dtype=torch.int64)
            for i in range(num_reqs):
                r_state = int(idx_mapping_np[i])
                s0, s1 = int(cu_np[i]), int(cu_np[i + 1])
                _, top_p, top_k, rep_p, freq_p, pres_p, pm_row, oc_row = fps[i]
                seed_i = int(ss.seeds.np[r_state])
                if s1 - s0 <= 8:
                    q8_r = exact_lmhead_q8_topk_m(
                        sample_hidden_states[s0:s1],
                        lm_head,
                        temps[i],
                        top_k,
                        top_p,
                        rep_p,
                        freq_p,
                        pres_p,
                        seed_i,
                        pm_row,
                        oc_row,
                        draft_sampled[s0:s1],
                        active_m=None,
                    )
                    if q8_r is None:
                        return None
                    tv, ti, es = q8_r
                    target_vals[s0:s1, :top_k].copy_(tv)
                    target_ids[s0:s1, :top_k].copy_(ti)
                    eff_seeds[i : i + 1].copy_(es)
                else:
                    for c0 in range(s0, s1, 8):
                        c1 = min(s1, c0 + 8)
                        q8_c = exact_lmhead_q8_topk_m(
                            sample_hidden_states[c0:c1],
                            lm_head,
                            temps[i],
                            top_k,
                            top_p,
                            1.0,
                            0.0,
                            0.0,
                            seed_i,
                            None,
                            None,
                            None,
                            active_m=None,
                        )
                        if q8_c is None:
                            return None
                        tv, ti, es = q8_c
                        target_vals[c0:c1, :top_k].copy_(tv)
                        target_ids[c0:c1, :top_k].copy_(ti)
                        if c0 == s0:
                            eff_seeds[i : i + 1].copy_(es)

        sampled, num_sampled_raw = sparse_topk_rejection_sample(
            target_vals,
            target_ids,
            dl,
            draft_sampled,
            pos,
            input_batch.idx_mapping,
            ss.temperature.gpu,
            ss.seeds.gpu,
            int(rs.num_speculative_steps),
            runner.vocab_size,
            cu_num_logits=input_batch.cu_num_logits,
            eff_seed=eff_seeds,
            use_block_verification=rs.use_block_verification,
            use_fp64=sampler.use_fp64_gumbel,
        )
    else:
        return None

    num_sampled, num_rejected = get_num_sampled_and_rejected(
        num_sampled_raw,
        input_batch.seq_lens,
        input_batch.cu_num_logits,
        input_batch.idx_mapping,
        runner.req_states.prefill_len.gpu,
    )
    return SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
        sampling_mask_tensors=None,
    )
