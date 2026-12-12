# SPDX-License-Identifier: Apache-2.0
"""Phase 8 Station 2 (2a-2): Zero-Sync Hybrid GPU SAM (Suffix + Cross-Request Corpus).

Overlays an exact, zero-CPU-sync GPU suffix matcher + cross-request corpus ring
onto DFlash2 proposals, reusing vLLM's native order-independent Triton kernels
(`_suffix_local_scan_kernel`, `_corpus_draft`, `_suffix_ingest_kernel`).

Guarantees:
  - Strictly lossless (0-KL) on both T=0 and T>0: whenever SAM overrides a
    request's draft tokens, it writes exact one-hot sparse draft logits into
    `DraftLogitsCache` (`p_draft(tok) = 1.0`) so rejection sampling and block
    verification remain mathematically exact to the target distribution.
  - Strictly TP-identical without any collective: finished documents are
    ingested in sorted request-ID order using order-independent atomic_max.
  - Zero GPU->CPU sync in the propose hot path.
  - Seamlessly updates `HybridSpec.active_m[b]` on SAM hits so valid suffix
    continuations are never prematurely truncated.
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from vllm.hvllm.arch_caps import hvllm_kernels_enabled
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.spec_decode.draft_logits import (
    DraftLogitsCache,
    draft_logits_row,
)
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import (
    _BUCKET_SLOTS,
    _HASH_MUL,
    _INGEST_BLOCK,
    _PROMPT_CONTEXT,
    _corpus_draft,
    _suffix_ingest_kernel,
    _suffix_local_scan_kernel,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.states import RequestState

logger = init_logger(__name__)


def _env_flag(name: str, default: str = "1") -> bool:
    val = os.environ.get(name, default).strip().lower()
    return val not in ("0", "false", "off", "no")


def is_sam_suffix_enabled() -> bool:
    return HAS_TRITON and hvllm_kernels_enabled() and _env_flag("VLLM_HVLLM_SAM", "1")


def get_sam_max_k(default_k: int) -> int:
    try:
        v = int(os.environ.get("VLLM_HVLLM_SAM_MAX_K", str(default_k)))
        return max(default_k, min(31, v))
    except ValueError:
        return default_k


@triton.jit
def _sam_hybrid_merge_kernel(
    token_ids_ptr,         # *int32 [max_num_reqs, token_ids_stride]
    token_ids_stride,
    idx_mapping_ptr,       # *int32 [B]
    total_len_ptr,         # *int32 [max_num_reqs]
    num_sampled_ptr,       # *int32 [B]
    scratch_ptr,           # *int64 [B, scratch_stride]
    scratch_stride,
    num_blocks,
    Lp1,                   # int64 packing radix (> max_model_len)
    corpus_ptr,            # *int32 [corpus_len]
    corpus_len,
    table_ptr,             # *int64 [2, NUM_BUCKETS, SLOTS]
    draft_tokens_ptr,      # *int64 [B, draft_stride] (in/out)
    draft_stride,
    sparse_ids_ptr,        # *int64 [rows, num_steps, top_k] (optional in/out)
    sparse_scores_ptr,     # *fp32  [rows, num_steps, top_k] (optional in/out)
    row_mapping_ptr,       # *int32 [max_num_reqs] (optional)
    sparse_stride_0,
    sparse_stride_1,
    active_m_ptr,          # *int32 [max_num_reqs] (optional in/out)
    temperature_ptr,       # *fp32  [max_num_reqs] (optional, indexed by req)
    sam_hit_valid_ptr,     # *int32 [B] (output: 0 if miss, else num_valid)
    min_match_low: tl.constexpr,
    min_valid_low: tl.constexpr,
    min_match_high: tl.constexpr,
    min_valid_high: tl.constexpr,
    HAS_CORPUS: tl.constexpr,
    HAS_SPARSE_CACHE: tl.constexpr,
    HAS_ACTIVE_M: tl.constexpr,
    HAS_TEMP: tl.constexpr,
    FORCE_OVERRIDE: tl.constexpr,
    HASH_MUL: tl.constexpr,
    NUM_BUCKETS: tl.constexpr,
    SLOTS: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    DEPTH_PO2: tl.constexpr,
    K: tl.constexpr,
    K_PO2: tl.constexpr,
    TOP_K: tl.constexpr,
    TOP_K_PO2: tl.constexpr,
    NB_PO2: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    req = tl.load(idx_mapping_ptr + b).to(tl.int64)
    seq_len = tl.load(total_len_ptr + req).to(tl.int64)
    num_sampled = tl.load(num_sampled_ptr + b)
    row = token_ids_ptr + req * token_ids_stride

    # Best local suffix match in request's own history.
    nb = tl.arange(0, NB_PO2).to(tl.int64)
    l_score = tl.max(
        tl.load(scratch_ptr + b * scratch_stride + nb, mask=nb < num_blocks, other=0),
        axis=0,
    )
    l_len = l_score // Lp1
    l_pos = l_score - l_len * Lp1

    k_iota = tl.arange(0, K_PO2).to(tl.int64)
    k_mask = k_iota < K
    idx = l_pos + k_iota
    draft_ok = k_mask & (idx < seq_len) & (l_len > 0)
    draft = tl.load(row + idx, mask=draft_ok, other=0).to(tl.int64)

    if HAS_CORPUS:
        g_len, g_draft, g_n = _corpus_draft(
            row,
            seq_len,
            table_ptr,
            corpus_ptr,
            corpus_len,
            HASH_MUL,
            NUM_BUCKETS,
            SLOTS,
            MAX_DEPTH,
            DEPTH_PO2,
            K,
            K_PO2,
        )
        use_corpus = g_len > l_len
        draft = tl.where(use_corpus, g_draft, draft)
        draft_ok = tl.where(use_corpus, k_mask & (k_iota < g_n), draft_ok)
        match_len = tl.where(use_corpus, g_len, l_len)
    else:
        match_len = l_len

    draft_ok = draft_ok & (num_sampled > 0)
    num_valid = tl.sum(draft_ok.to(tl.int32), axis=0)
    if FORCE_OVERRIDE:
        # C=1 SAM burst step (K=15/31): DFlash2 query pass was skipped; emit all
        # available suffix/corpus continuation tokens when match_len >= 6.
        hit = (num_sampled > 0) & (match_len >= 6) & (num_valid >= 2)
    else:
        # Normal K=7 DFlash2 overlay:
        #   1) Never downgrade T>0 calibrated DFlash2 distributions with one-hot p=1.0
        #      (which mathematically caps acceptance at p_target(x*) < sum min(p,q)).
        #   2) Never overwrite DFlash2 when it is already confident (dflash_am >= 6),
        #      eliminating edit-boundary / JSON-template regressions.
        #   3) When DFlash2 is uncertain (dflash_am < 6, e.g. cross-request corpus),
        #      also verify step-0 agreement against DFlash2's top-K candidate support.
        is_greedy = True
        if HAS_TEMP:
            req_temp = tl.load(temperature_ptr + req).to(tl.float32)
            is_greedy = req_temp <= 0.05
        if HAS_ACTIVE_M:
            dflash_am = tl.load(active_m_ptr + b).to(tl.int32)
            dflash_uncertain = dflash_am < 6
        else:
            dflash_uncertain = True
        hit = (
            (num_sampled > 0)
            & is_greedy
            & dflash_uncertain
            & (match_len >= min_match_low)
            & (num_valid >= min_valid_low)
        )
        if hit:
            sam_tok_0 = tl.sum(tl.where(k_iota == 0, draft, 0), axis=0)
            dflash_tok_0 = tl.load(draft_tokens_ptr + b * draft_stride)
            agrees = sam_tok_0 == dflash_tok_0
            if HAS_SPARSE_CACHE:
                cache_row_chk = draft_logits_row(req, row_mapping_ptr)
                if cache_row_chk >= 0:
                    tk_iota_chk = tl.arange(0, TOP_K_PO2)
                    tk_mask_chk = tk_iota_chk < TOP_K
                    s0_off = cache_row_chk * sparse_stride_0 + tk_iota_chk
                    c_ids = tl.load(
                        sparse_ids_ptr + s0_off, mask=tk_mask_chk, other=-1
                    ).to(tl.int64)
                    c_sc = tl.load(
                        sparse_scores_ptr + s0_off, mask=tk_mask_chk, other=float("-inf")
                    ).to(tl.float32)
                    s0_max = tl.max(c_sc, axis=0)
                    sam_sc = tl.max(
                        tl.where(tk_mask_chk & (c_ids == sam_tok_0), c_sc, float("-inf")),
                        axis=0,
                    )
                    agrees = agrees | ((s0_max > float("-inf")) & (sam_sc >= s0_max - 2.5))
            hit = hit & agrees

    tl.store(sam_hit_valid_ptr + b, tl.where(hit, num_valid, 0))

    if hit | FORCE_OVERRIDE:
        # When SAM hits: emit SAM continuation tokens (and -1 past num_valid so
        # partial matches cleanly stop verification without mixing with stale DFlash2).
        # When FORCE_OVERRIDE and miss: leave -1 (used only in SAM-only burst fallback).
        out_tok = tl.where(draft_ok & hit, draft, -1)
        tl.store(draft_tokens_ptr + b * draft_stride + k_iota, out_tok, mask=k_mask)

        if HAS_SPARSE_CACHE:
            cache_row = draft_logits_row(req, row_mapping_ptr)
            if cache_row >= 0:
                tk_iota = tl.arange(0, TOP_K_PO2)
                tk_mask = tk_iota < TOP_K
                mask_2d = k_mask[:, None] & tk_mask[None, :]
                is_zero_2d = tk_iota[None, :] == 0
                tok_2d = out_tok[:, None]
                offs_2d = (
                    cache_row * sparse_stride_0
                    + k_iota[:, None] * sparse_stride_1
                    + tk_iota[None, :]
                )
                ids_2d = tl.where(is_zero_2d, tok_2d, -1)
                sc_2d = tl.where(is_zero_2d & (tok_2d >= 0), 0.0, float("-inf"))
                tl.store(sparse_ids_ptr + offs_2d, ids_2d, mask=mask_2d)
                tl.store(sparse_scores_ptr + offs_2d, sc_2d, mask=mask_2d)

        if HAS_ACTIVE_M:
            am_val = tl.where(hit, tl.minimum(num_valid, K) + 1, 2)
            tl.store(active_m_ptr + b, am_val.to(tl.int32))


class SamSuffixOverlay:
    """Zero-sync GPU suffix matcher + cross-request corpus overlay for DFlash2."""

    def __init__(
        self,
        *,
        max_num_reqs: int,
        max_model_len: int,
        num_spec_steps: int,
        device: torch.device,
        top_k: int = 16,
    ) -> None:
        self.device = device
        self.max_num_reqs = int(max_num_reqs)
        self.max_model_len = int(max_model_len)
        self.num_spec_steps = int(num_spec_steps)
        self.top_k = int(top_k)

        self.min_match = max(2, int(os.environ.get("VLLM_HVLLM_SAM_MIN_MATCH", "7")))
        self.min_match_high = max(
            self.min_match, int(os.environ.get("VLLM_HVLLM_SAM_MIN_MATCH_HIGH", "10"))
        )
        self.min_valid = max(
            1, min(self.num_spec_steps, int(os.environ.get("VLLM_HVLLM_SAM_MIN_VALID", "4")))
        )
        self.min_valid_high = max(
            self.min_valid, min(self.num_spec_steps, int(os.environ.get("VLLM_HVLLM_SAM_MIN_VALID_HIGH", "6")))
        )
        self.max_depth = max(8, min(64, int(os.environ.get("VLLM_HVLLM_SAM_MAX_DEPTH", "32"))))
        self.corpus_len = max(
            0, int(os.environ.get("VLLM_HVLLM_SAM_CORPUS_SIZE", str(262144)))
        )  # 262,144 int32 = 1 MiB
        self.has_corpus = self.corpus_len > 0

        # Scan window capped to 64K tokens for <30 us latency while covering typical prompts/outputs
        self.scan_cap = min(self.max_model_len, 65536)
        self.block_l = 1024
        self.n_blocks = max(1, triton.cdiv(self.scan_cap, self.block_l))
        self.scratch = torch.zeros(
            (self.max_num_reqs, self.n_blocks), dtype=torch.int64, device=device
        )
        self.sam_hit_valid = torch.zeros(
            (self.max_num_reqs,), dtype=torch.int32, device=device
        )

        # Cross-request device corpus + 2/4-gram hash index (~9 MiB total VRAM)
        if self.has_corpus:
            self.num_buckets = 1 << 16  # 65,536 buckets
            self.corpus = torch.full(
                (self.corpus_len,), -1, dtype=torch.int32, device=device
            )
            self.table = torch.full(
                (2 * self.num_buckets * _BUCKET_SLOTS,),
                -1,
                dtype=torch.int64,
                device=device,
            )
            self.corpus_head = torch.zeros((1,), dtype=torch.int64, device=device)
            self.doc_seq = torch.zeros((1,), dtype=torch.int64, device=device)
            self.ingest_out = torch.zeros((2,), dtype=torch.int64, device=device)
            self.num_docs = 0
        else:
            self.num_buckets = 1
            self.corpus = torch.empty((1,), dtype=torch.int32, device=device)
            self.table = torch.empty((1,), dtype=torch.int64, device=device)
            self.corpus_head = torch.zeros((1,), dtype=torch.int64, device=device)
            self.doc_seq = torch.zeros((1,), dtype=torch.int64, device=device)
            self.ingest_out = torch.zeros((2,), dtype=torch.int64, device=device)
            self.num_docs = 0

        self._logged_active = False

    def ingest_finished(
        self,
        finished_req_ids: list[str] | set[str],
        req_states: "RequestState",
    ) -> None:
        """Ingest finished requests into cross-request corpus in sorted ID order."""
        if not self.has_corpus or not finished_req_ids:
            return
        docs: list[int] = []
        for req_id in sorted(finished_req_ids):
            slot = req_states.req_id_to_index.get(req_id)
            if slot is None:
                continue
            start = max(int(req_states.prompt_len.np[slot]) - _PROMPT_CONTEXT, 0)
            docs += [int(slot), start]
        if not docs:
            return
        num_docs = len(docs) // 2
        if self.num_docs + num_docs >= (1 << 31):
            self.table.fill_(-1)
            self.doc_seq.zero_()
            self.num_docs = 0
        self.num_docs += num_docs
        docs_gpu = async_tensor_h2d(docs, self.device, torch.int32)
        token_ids = req_states.all_token_ids.gpu
        _suffix_ingest_kernel[
            (num_docs, triton.cdiv(self.scan_cap, _INGEST_BLOCK))
        ](
            token_ids,
            token_ids.stride(0),
            docs_gpu,
            num_docs,
            req_states.total_len.gpu,
            self.corpus,
            self.corpus_len,
            self.corpus_head,
            self.doc_seq,
            self.ingest_out[0:1],
            self.ingest_out[1:2],
            self.table,
            HASH_MUL=_HASH_MUL,
            NUM_BUCKETS=self.num_buckets,
            SLOTS=_BUCKET_SLOTS,
            BLOCK=_INGEST_BLOCK,
            num_warps=4,
        )
        self.corpus_head.copy_(self.ingest_out[0:1])
        self.doc_seq.copy_(self.ingest_out[1:2])

    def apply_overlay(
        self,
        *,
        req_states: "RequestState",
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        draft_tokens: torch.Tensor,
        num_spec_tokens: int,
        draft_logits: DraftLogitsCache | None,
        active_m: torch.Tensor | None = None,
        temperature: torch.Tensor | None = None,
        force_override: bool = False,
    ) -> torch.Tensor:
        """Overlay SAM suffix/corpus drafts onto DFlash2 draft_tokens (zero sync)."""
        num_reqs = int(idx_mapping.shape[0])
        k = int(num_spec_tokens)
        if num_reqs <= 0 or k <= 0 or k > int(draft_tokens.shape[1]):
            return self.sam_hit_valid[:num_reqs]
        if draft_logits is not None and getattr(draft_logits, "sparse_ids", None) is None:
            # Never desync a dense full-vocab DraftLogitsCache on T>0.
            return self.sam_hit_valid[:num_reqs]

        token_ids = req_states.all_token_ids.gpu
        total_len = req_states.total_len.gpu
        lp1 = self.max_model_len + 1

        _suffix_local_scan_kernel[(num_reqs, self.n_blocks)](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            total_len,
            num_sampled,
            self.scratch,
            self.scratch.stride(0),
            lp1,
            MAX_DEPTH=self.max_depth,
            BLOCK=self.block_l,
            num_warps=4,
        )

        use_sparse = (
            draft_logits is not None
            and getattr(draft_logits, "sparse_ids", None) is not None
            and getattr(draft_logits, "sparse_scores", None) is not None
        )
        sparse_ids = draft_logits.sparse_ids if use_sparse else draft_tokens
        sparse_scores = draft_logits.sparse_scores if use_sparse else draft_tokens
        row_mapping = draft_logits.row_mapping if use_sparse else None
        s0 = sparse_ids.stride(0) if use_sparse else 0
        s1 = sparse_ids.stride(1) if use_sparse else 0
        top_k = int(draft_logits.sparse_top_k) if use_sparse else self.top_k

        has_am = active_m is not None and int(active_m.numel()) >= num_reqs
        am_ptr = active_m if has_am else self.sam_hit_valid
        has_temp = temperature is not None
        temp_ptr = temperature if has_temp else self.sam_hit_valid

        _sam_hybrid_merge_kernel[(num_reqs,)](
            token_ids,
            token_ids.stride(0),
            idx_mapping,
            total_len,
            num_sampled,
            self.scratch,
            self.scratch.stride(0),
            self.n_blocks,
            lp1,
            self.corpus,
            self.corpus_len,
            self.table,
            draft_tokens,
            draft_tokens.stride(0),
            sparse_ids,
            sparse_scores,
            row_mapping,
            s0,
            s1,
            am_ptr,
            temp_ptr,
            self.sam_hit_valid,
            min_match_low=self.min_match,
            min_valid_low=min(self.min_valid, k),
            min_match_high=self.min_match_high,
            min_valid_high=min(self.min_valid_high, k),
            HAS_CORPUS=self.has_corpus,
            HAS_SPARSE_CACHE=use_sparse,
            HAS_ACTIVE_M=has_am,
            HAS_TEMP=has_temp,
            FORCE_OVERRIDE=force_override,
            HASH_MUL=_HASH_MUL,
            NUM_BUCKETS=self.num_buckets,
            SLOTS=_BUCKET_SLOTS,
            MAX_DEPTH=self.max_depth,
            DEPTH_PO2=triton.next_power_of_2(self.max_depth),
            K=k,
            K_PO2=max(1, triton.next_power_of_2(k)),
            TOP_K=top_k,
            TOP_K_PO2=max(1, triton.next_power_of_2(top_k)),
            NB_PO2=max(1, triton.next_power_of_2(self.n_blocks)),
            num_warps=4,
        )
        if not self._logged_active:
            self._logged_active = True
            logger.info_once(
                "Phase 8 Station 2a-2 Zero-Sync GPU SAM Suffix+Corpus Overlay ACTIVE "
                "(K=%d, min_match=%d/%d, min_valid=%d/%d, corpus=%d toks, 0-KL one-hot).",
                k,
                self.min_match,
                self.min_match_high,
                self.min_valid,
                self.min_valid_high,
                self.corpus_len,
            )
        return self.sam_hit_valid[:num_reqs]
