# SPDX-License-Identifier: Apache-2.0
"""Phase 8 Station 1: Single-CTA Exact Sparse Top-K Rejection Sampler.

Operates directly on compact Top-K target logits `(target_vals [M, K],
target_ids [M, K])` produced by Q8-MIPS Exact LMHead (`1 <= K <= 256`,
already penalized, temperature-scaled, and top_k/top_p masked with `-inf`),
reusing vLLM's exact native RNG (`tl_rand32`, `spec_step_seed`,
`gumbel_noised_argmax`) and sparse `DraftLogitsCache` helpers.

Supports:
  - Standard speculative rejection sampling (Leviathan et al., 2023)
  - Block verification (Sun et al., 2024)
  - Both sparse Top-K draft logits (`DraftLogitsCache.sparse_ids/scores`)
    and one-hot drafts (`draft_logits_cache is None`).
"""
from __future__ import annotations

import torch

from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    gumbel_noised_argmax,
    spec_step_seed,
    tl_rand32,
)
from vllm.v1.worker.gpu.spec_decode.draft_logits import (
    DraftLogitsCache,
    draft_logits_row,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _DRAFT_TEMP_SCALE,
    _sparse_draft_logprob_and_lse,
    _sparse_draft_lse_only,
)


@triton.jit
def _load_target_row(
    target_vals_ptr,
    target_vals_stride,
    target_ids_ptr,
    target_ids_stride,
    row_idx,
    k_samp,
    K_PO2: tl.constexpr,
):
    k_offs = tl.arange(0, K_PO2)
    k_mask = k_offs < k_samp
    t_vals = tl.load(
        target_vals_ptr + row_idx * target_vals_stride + k_offs,
        mask=k_mask,
        other=float("-inf"),
    ).to(tl.float32)
    t_ids = tl.load(
        target_ids_ptr + row_idx * target_ids_stride + k_offs,
        mask=k_mask,
        other=-1,
    ).to(tl.int64)
    valid_t = k_mask & (t_ids >= 0) & (t_vals > float("-inf"))
    t_vals = tl.where(valid_t, t_vals, float("-inf"))
    t_max = tl.max(t_vals, axis=0)
    t_lse = tl.where(
        t_max > float("-inf"),
        t_max + tl.log(tl.sum(tl.exp(t_vals - t_max), axis=0)),
        0.0,
    )
    return t_vals, t_ids, valid_t, t_lse


@triton.jit(
    do_not_specialize=(
        "target_vals_stride",
        "target_ids_stride",
        "k_samp",
    )
)
def _sparse_topk_gumbel_sample_kernel(
    sampled_ptr,           # [num_reqs] int64
    target_vals_ptr,       # [num_reqs, K_SAMP] fp32 (post-penalty, /T, top_k/top_p masked)
    target_vals_stride,
    target_ids_ptr,        # [num_reqs, K_SAMP] int64 (-1 for masked)
    target_ids_stride,
    pos_ptr,               # [num_reqs] int64
    idx_mapping_ptr,       # [num_reqs] int32
    temp_ptr,              # [max_num_reqs] fp32
    seed_ptr,              # [max_num_reqs] int64
    k_samp,
    K_PO2: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    req = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req).to(tl.int64)
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    seed = tl.load(seed_ptr + req_state_idx).to(tl.int64)
    pos = tl.load(pos_ptr + req)
    t_vals, t_ids, valid_t, _ = _load_target_row(
        target_vals_ptr,
        target_vals_stride,
        target_ids_ptr,
        target_ids_stride,
        req,
        k_samp,
        K_PO2,
    )
    val, idx = gumbel_noised_argmax(
        t_vals,
        t_ids,
        valid_t,
        seed,
        pos,
        temp,
        IS_DRAFTING=False,
        USE_FP64=USE_FP64,
        APPLY_TEMPERATURE=False,
    )
    has_valid = val > float("-inf")
    safe_idx = tl.where(has_valid, idx, 0)
    tok = tl.load(target_ids_ptr + req * target_ids_stride + safe_idx).to(tl.int64)
    out_tok = tl.where(has_valid & (tok >= 0), tok, 0)
    tl.store(sampled_ptr + req, out_tok)


def sparse_topk_gumbel_sample(
    target_vals: torch.Tensor,          # [num_reqs, K_samp] fp32
    target_ids: torch.Tensor,           # [num_reqs, K_samp] int64
    pos: torch.Tensor,                  # [num_reqs] int64
    idx_mapping: torch.Tensor,          # [num_reqs] int32
    temperature: torch.Tensor,          # [max_num_reqs] fp32
    seed: torch.Tensor,                 # [max_num_reqs] int64
    *,
    use_fp64: bool = False,
) -> torch.Tensor:
    """Exact Gumbel-Max sampling over compact [num_reqs, K_samp] Q8-MIPS Top-K."""
    num_reqs, k_samp = int(target_vals.shape[0]), int(target_vals.shape[1])
    assert num_reqs >= 1 and 1 <= k_samp <= 256
    sampled = target_ids.new_empty((num_reqs,), dtype=torch.int64)
    _sparse_topk_gumbel_sample_kernel[(num_reqs,)](
        sampled,
        target_vals,
        target_vals.stride(0),
        target_ids,
        target_ids.stride(0),
        pos,
        idx_mapping,
        temperature,
        seed,
        k_samp,
        K_PO2=256,
        USE_FP64=use_fp64,
        num_warps=4,
    )
    return sampled


@triton.jit(
    do_not_specialize=(
        "sampled_stride",
        "target_vals_stride",
        "target_ids_stride",
        "sparse_stride_0",
        "sparse_stride_1",
        "draft_temp_scale",
        "vocab_size",
        "k_samp",
    )
)
def _sparse_topk_reject_kernel(
    sampled_ptr,           # [num_reqs, sampled_stride] int64
    sampled_stride,
    num_sampled_ptr,       # [num_reqs] int32
    target_vals_ptr,       # [M_tot, K_SAMP] fp32 (post-penalty, /T, top_k/top_p masked)
    target_vals_stride,
    target_ids_ptr,        # [M_tot, K_SAMP] int64 (-1 for masked)
    target_ids_stride,
    sparse_ids_ptr,        # [num_rows, num_steps, SPARSE_K] int64 or None
    sparse_scores_ptr,     # [num_rows, num_steps, SPARSE_K] fp16/fp32 or None
    sparse_stride_0,
    sparse_stride_1,
    draft_logits_row_mapping_ptr,
    draft_sampled_ptr,     # [M_tot] int32 or int64
    pos_ptr,               # [M_tot] int64
    cu_num_logits_ptr,     # [num_reqs + 1] int32
    idx_mapping_ptr,       # [num_reqs] int32
    temp_ptr,              # [max_num_reqs] fp32
    seed_ptr,              # [max_num_reqs] int64
    eff_seed_ptr,          # [num_reqs] int64 or None (TP2 rank-0 synced seed)
    draft_temp_scale,
    vocab_size,
    k_samp,                # runtime 1 <= k_samp <= 256 (avoids per-top_k JIT stalls)
    K_PO2: tl.constexpr,
    SPARSE_DRAFT_LOGITS: tl.constexpr,
    SPARSE_K: tl.constexpr,
    SPARSE_K_PO2: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    req = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req).to(tl.int64)
    start_row = tl.load(cu_num_logits_ptr + req).to(tl.int64)
    end_row = tl.load(cu_num_logits_ptr + req + 1).to(tl.int64)
    num_draft_tokens = end_row - start_row - 1
    row_sampled_ptr = sampled_ptr + req * sampled_stride

    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    draft_temp = temp * draft_temp_scale
    if eff_seed_ptr is not None:
        seed = tl.load(eff_seed_ptr + req).to(tl.int64)
    else:
        seed = tl.load(seed_ptr + req_state_idx).to(tl.int64)

    accepted_length = tl.zeros((), tl.int64)
    log_p = tl.zeros((), tl.float32)
    accepted_log_p_tau = tl.zeros((), tl.float32)
    verifying = True

    for i in range(num_draft_tokens):
        row_i = start_row + i
        draft_tok = tl.load(draft_sampled_ptr + row_i + 1).to(tl.int64)
        is_valid_draft = draft_tok >= 0
        draft_tok_safe = tl.maximum(0, draft_tok)
        verifying &= is_valid_draft
        if verifying:
            t_vals, t_ids, valid_t, t_lse = _load_target_row(
                target_vals_ptr,
                target_vals_stride,
                target_ids_ptr,
                target_ids_stride,
                row_i,
                k_samp,
                K_PO2,
            )
            hit_d = valid_t & (t_ids == draft_tok_safe)
            t_logit_d = tl.max(tl.where(hit_d, t_vals, float("-inf")), axis=0)
            target_logprob = t_logit_d - t_lse

            if SPARSE_DRAFT_LOGITS:
                draft_logprob, _ = _sparse_draft_logprob_and_lse(
                    draft_tok_safe,
                    is_valid_draft,
                    req_state_idx,
                    i,
                    draft_temp,
                    sparse_ids_ptr,
                    sparse_scores_ptr,
                    sparse_stride_0,
                    sparse_stride_1,
                    draft_logits_row_mapping_ptr,
                    vocab_size,
                    SPARSE_K,
                    SPARSE_K_PO2,
                )
            else:
                draft_logprob = 0.0

            pos_i = tl.load(pos_ptr + row_i)
            if USE_BLOCK_VERIFICATION:
                log_p = tl.minimum(log_p + (target_logprob - draft_logprob), 0.0)
                prefix_joint_ratio = tl.exp(log_p)
                next_draft_token = tl.load(
                    draft_sampled_ptr + row_i + 2,
                    mask=i < num_draft_tokens - 1,
                    other=-1,
                ).to(tl.int64)
                if next_draft_token >= 0:
                    t_vals_n, t_ids_n, valid_t_n, t_lse_n = _load_target_row(
                        target_vals_ptr,
                        target_vals_stride,
                        target_ids_ptr,
                        target_ids_stride,
                        row_i + 1,
                        k_samp,
                        K_PO2,
                    )
                    if SPARSE_DRAFT_LOGITS:
                        sk_offs = tl.arange(0, SPARSE_K_PO2)
                        sk_mask = sk_offs < SPARSE_K
                        cache_row = tl.maximum(
                            draft_logits_row(
                                req_state_idx, draft_logits_row_mapping_ptr
                            ),
                            0,
                        )
                        s_base = cache_row * sparse_stride_0 + (i + 1) * sparse_stride_1
                        cand_ids = tl.load(
                            sparse_ids_ptr + s_base + sk_offs,
                            mask=sk_mask,
                            other=-1,
                        ).to(tl.int64)
                        cand_scores = (
                            tl.load(
                                sparse_scores_ptr + s_base + sk_offs,
                                mask=sk_mask,
                                other=float("-inf"),
                            ).to(tl.float32)
                            / draft_temp
                        )
                        valid_k = (
                            sk_mask
                            & (cand_ids >= 0)
                            & (cand_ids < vocab_size)
                            & (cand_scores > float("-inf"))
                        )
                        cand_scores = tl.where(valid_k, cand_scores, float("-inf"))
                        d_max = tl.max(cand_scores, axis=0)
                        d_lse = tl.where(
                            d_max > float("-inf"),
                            d_max + tl.log(tl.sum(tl.exp(cand_scores - d_max), axis=0)),
                            0.0,
                        )
                        m_s = tl.where(valid_k, tl.exp(cand_scores - d_lse), 0.0)
                        match = (
                            (cand_ids[:, None] == t_ids_n[None, :])
                            & valid_k[:, None]
                            & valid_t_n[None, :]
                        )
                        t_logits_c = tl.max(
                            tl.where(match, t_vals_n[None, :], float("-inf")), axis=1
                        )
                        m_b = tl.where(valid_k, tl.exp(t_logits_c - t_lse_n), 0.0)
                        overlap = tl.sum(
                            tl.minimum(prefix_joint_ratio * m_b, m_s), axis=0
                        )
                        residual_mass = tl.maximum(prefix_joint_ratio - overlap, 0.0)
                    else:
                        hit_n = valid_t_n & (t_ids_n == next_draft_token)
                        t_logit_n = tl.max(
                            tl.where(hit_n, t_vals_n, float("-inf")), axis=0
                        )
                        m_b = tl.exp(t_logit_n - t_lse_n)
                        residual_mass = prefix_joint_ratio * (1.0 - m_b)
                    denom = residual_mass + 1.0 - prefix_joint_ratio
                    h = tl.where(denom > 0.0, residual_mass / denom, 1.0)
                else:
                    h = prefix_joint_ratio
                u = tl_rand32(spec_step_seed(seed, i), pos_i, includes_zero=False)
                take = u <= h
                accepted_length = tl.where(take, i + 1, accepted_length)
                accepted_log_p_tau = tl.where(take, log_p, accepted_log_p_tau)
                tl.store(row_sampled_ptr + i, draft_tok_safe)
            else:
                u = tl_rand32(seed, pos_i, includes_zero=False)
                accepted = target_logprob > tl.log(u) + draft_logprob
                verifying = accepted
                accepted_length += accepted
                tl.store(row_sampled_ptr + i, draft_tok_safe)

    # Resample the rejected or bonus token at resample_idx = accepted_length
    resample_idx = accepted_length
    resample_row = start_row + resample_idx
    is_bonus = resample_idx == num_draft_tokens
    rejected_draft_tok = tl.load(
        draft_sampled_ptr + resample_row + 1,
        mask=not is_bonus,
        other=0,
    ).to(tl.int64)
    is_valid_rejected = rejected_draft_tok >= 0

    t_vals, t_ids, valid_t, target_lse = _load_target_row(
        target_vals_ptr,
        target_vals_stride,
        target_ids_ptr,
        target_ids_stride,
        resample_row,
        k_samp,
        K_PO2,
    )

    if is_bonus or not is_valid_rejected:
        residual_logits = t_vals
    elif SPARSE_DRAFT_LOGITS:
        log_p_tau = 0.0
        if USE_BLOCK_VERIFICATION:
            log_p_tau = tl.where(resample_idx > 0, accepted_log_p_tau, 0.0)
        base_shift = log_p_tau - target_lse
        t_lp = (t_vals + base_shift).to(tl.float32)

        sk_offs = tl.arange(0, SPARSE_K_PO2)
        sk_mask = sk_offs < SPARSE_K
        cache_row = tl.maximum(
            draft_logits_row(req_state_idx, draft_logits_row_mapping_ptr), 0
        )
        s_base = cache_row * sparse_stride_0 + resample_idx * sparse_stride_1
        cand_ids = tl.load(
            sparse_ids_ptr + s_base + sk_offs, mask=sk_mask, other=-1
        ).to(tl.int64)
        cand_scores = (
            tl.load(
                sparse_scores_ptr + s_base + sk_offs,
                mask=sk_mask,
                other=float("-inf"),
            ).to(tl.float32)
            / draft_temp
        )
        valid_k = (
            sk_mask
            & (cand_ids >= 0)
            & (cand_ids < vocab_size)
            & (cand_scores > float("-inf"))
        )
        cand_scores = tl.where(valid_k, cand_scores, float("-inf"))
        draft_lse = _sparse_draft_lse_only(
            req_state_idx,
            resample_idx,
            draft_temp,
            sparse_ids_ptr,
            sparse_scores_ptr,
            sparse_stride_0,
            sparse_stride_1,
            draft_logits_row_mapping_ptr,
            vocab_size,
            SPARSE_K,
            SPARSE_K_PO2,
        )
        match = (
            (t_ids[:, None] == cand_ids[None, :])
            & valid_t[:, None]
            & valid_k[None, :]
        )
        d_score = tl.max(tl.where(match, cand_scores[None, :], float("-inf")), axis=1)
        has_draft = d_score > float("-inf")
        d_lp = d_score - draft_lse
        ratio = tl.exp(d_lp - t_lp)
        keep_mod = valid_t & has_draft & (ratio < 1.0)
        safe_ratio = tl.where(keep_mod, ratio, 0.0)
        mod_val = tl.where(
            keep_mod,
            t_lp + tldevice.log1p(-safe_ratio),
            float("-inf"),
        ).to(tl.float32)
        residual_logits = tl.where(
            valid_t, tl.where(has_draft, mod_val, t_lp), float("-inf")
        )
    else:
        residual_logits = tl.where(
            valid_t & (t_ids != rejected_draft_tok),
            t_vals,
            float("-inf"),
        ).to(tl.float32)

    pos_res = tl.load(pos_ptr + resample_row)
    val, idx = gumbel_noised_argmax(
        residual_logits,
        t_ids,
        valid_t,
        seed,
        pos_res,
        temp,
        IS_DRAFTING=False,
        USE_FP64=USE_FP64,
        APPLY_TEMPERATURE=False,
    )
    has_valid = val > float("-inf")
    safe_idx = tl.where(has_valid, idx, 0)
    tok = tl.load(target_ids_ptr + resample_row * target_ids_stride + safe_idx).to(
        tl.int64
    )
    resampled = tl.where(has_valid & (tok >= 0), tok, 0)

    tl.store(row_sampled_ptr + resample_idx, resampled)
    tl.store(num_sampled_ptr + req, (accepted_length + 1).to(tl.int32))


def sparse_topk_rejection_sample(
    target_vals: torch.Tensor,          # [M_tot, K_samp] fp32
    target_ids: torch.Tensor,           # [M_tot, K_samp] int64
    draft_logits_cache: DraftLogitsCache | None,
    draft_sampled: torch.Tensor,        # [M_tot] int32/int64
    pos: torch.Tensor,                  # [M_tot] int64
    idx_mapping: torch.Tensor,          # [num_reqs] int32
    temperature: torch.Tensor,          # [max_num_reqs] fp32
    seed: torch.Tensor,                 # [max_num_reqs] int64
    num_speculative_steps: int,
    vocab_size: int,
    *,
    cu_num_logits: torch.Tensor | None = None,
    eff_seed: torch.Tensor | None = None,
    use_block_verification: bool = False,
    use_fp64: bool = False,
    draft_temp_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact multi-request rejection sampling over compact [M_tot, K_samp] target Top-K."""
    M, K_samp = int(target_vals.shape[0]), int(target_vals.shape[1])
    num_reqs = int(idx_mapping.shape[0])
    assert M >= 2 and 1 <= K_samp <= 256 and num_reqs >= 1
    if cu_num_logits is None:
        assert num_reqs == 1
        cu_num_logits = torch.tensor([0, M], dtype=torch.int32, device=target_vals.device)

    eff_draft_temp_scale = (
        _DRAFT_TEMP_SCALE
        if draft_temp_scale is None
        else max(1e-4, float(draft_temp_scale))
    )

    sparse_ids = None
    sparse_scores = None
    row_mapping = None
    sparse_k = 0
    sparse_stride_0 = 0
    sparse_stride_1 = 0
    if draft_logits_cache is not None:
        row_mapping = draft_logits_cache.row_mapping
        sparse_ids = getattr(draft_logits_cache, "sparse_ids", None)
        sparse_scores = getattr(draft_logits_cache, "sparse_scores", None)
        if sparse_ids is not None:
            assert sparse_scores is not None
            sparse_k = int(sparse_ids.shape[-1])
            sparse_stride_0 = sparse_ids.stride(0)
            sparse_stride_1 = sparse_ids.stride(1)
            if getattr(draft_logits_cache, "vocab_size", 0) > 0:
                vocab_size = min(vocab_size, int(draft_logits_cache.vocab_size))

    sparse_draft = sparse_ids is not None
    k_po2 = 256
    sparse_k_po2 = max(16, triton.next_power_of_2(sparse_k)) if sparse_draft else 16

    sampled = target_ids.new_empty((num_reqs, num_speculative_steps + 1), dtype=torch.int64)
    num_sampled = target_ids.new_empty((num_reqs,), dtype=torch.int32)

    _sparse_topk_reject_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        target_vals,
        target_vals.stride(0),
        target_ids,
        target_ids.stride(0),
        sparse_ids,
        sparse_scores,
        sparse_stride_0,
        sparse_stride_1,
        row_mapping,
        draft_sampled,
        pos,
        cu_num_logits,
        idx_mapping,
        temperature,
        seed,
        eff_seed,
        eff_draft_temp_scale,
        vocab_size,
        K_samp,
        K_PO2=k_po2,
        SPARSE_DRAFT_LOGITS=sparse_draft,
        SPARSE_K=sparse_k,
        SPARSE_K_PO2=sparse_k_po2,
        USE_BLOCK_VERIFICATION=use_block_verification,
        USE_FP64=use_fp64,
        num_warps=4,
    )
    return sampled, num_sampled
