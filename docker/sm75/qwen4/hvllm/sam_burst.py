# SPDX-License-Identifier: Apache-2.0
"""Phase 8 Station 2 (2a-2): Zero-Sync CPU SAM Adaptive Burst Controller (K=15/31).

Works in lockstep with GPU ``SamSuffixOverlay`` and ``DFlash2Speculator``:
  - Keeps normal decoding at DFlash2's native depth ``base_k`` (e.g. K=7) across
    all batch sizes C=1..max_num_seqs so non-repetitive workloads pay zero extra
    verification cost.
  - Only when C=1 is decoding (no prefill, no structured output) AND the request's
    committed token tail matches an exact >=10-token suffix in its own history or
    in the finished-request corpus with ample continuation remaining beyond
    in-flight async tokens, schedules a burst verification depth (K=15 or K=31).
  - On burst steps, DFlash2 skips its query forward pass (only updating context KV)
    while GPU ``SamSuffixOverlay`` fills all K draft tokens + exact 0-KL one-hot
    ``DraftLogitsCache`` entries.

Controlled via ``VLLM_HVLLM_SAM_BURST_K`` (0 = disabled, 15, or 31). Automatically
disables if ``VLLM_HVLLM_SAM=0`` or ``num_spec_tokens <= base_k``.
"""
from __future__ import annotations

import os
from collections import deque
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

_GRAM_LEN = 8
_MAX_PROMPT_INDEX = 32768
_MAX_CORPUS_TOKENS = 262144
_MAX_CORPUS_DOC = 16384


def _env_flag(name: str, default: str = "1") -> bool:
    val = os.environ.get(name, default).strip().lower()
    return val not in ("0", "false", "off", "no")


def get_configured_sam_burst_k() -> int:
    if not _env_flag("VLLM_HVLLM_SAM", "1"):
        return 0
    raw = os.environ.get("VLLM_HVLLM_SAM_BURST_K", "0").strip()
    try:
        val = int(raw)
    except ValueError:
        return 0
    if val >= 31:
        return 31
    if val >= 15:
        return 15
    return 0


def get_dflash_native_steps(vllm_config: Any) -> int | None:
    """Return DFlash2's trained native spec steps (block_size - 1), or None."""
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    if spec_cfg is None:
        return None
    draft_cfg_obj = getattr(spec_cfg, "draft_model_config", None)
    hf_cfg = getattr(draft_cfg_obj, "hf_config", None) if draft_cfg_obj else None
    dflash_cfg = getattr(hf_cfg, "dflash_config", None) if hf_cfg else None
    if not isinstance(dflash_cfg, dict) or "block_size" not in dflash_cfg:
        return None
    block_size = int(dflash_cfg["block_size"])
    if block_size <= 1:
        return None
    return min(int(vllm_config.num_speculative_tokens), block_size - 1)


def get_sam_burst_decode_query_lens(
    vllm_config: Any,
    max_num_seqs: int,
) -> dict[int, int] | None:
    """Return target decode_query_lens map when SAM adaptive burst is active."""
    burst_k = get_configured_sam_burst_k()
    native_k = get_dflash_native_steps(vllm_config)
    total_k = int(getattr(vllm_config, "num_speculative_tokens", 0) or 0)
    if native_k is None or total_k <= native_k:
        return None
    eff_burst = min(burst_k, total_k)
    qlens: dict[int, int] = {native_k + 1: max_num_seqs}
    if eff_burst >= 15 and total_k >= 15:
        qlens[16] = 1
    if eff_burst >= 31 and total_k >= 31:
        qlens[32] = 1
    return qlens


class SamBurstController:
    """Lightweight O(1) 8-gram CPU suffix/corpus controller for C=1 SAM bursts."""

    def __init__(self, *, base_k: int, max_spec_tokens: int) -> None:
        self.base_k = int(base_k)
        self.max_spec_tokens = int(max_spec_tokens)
        self.burst_k = min(get_configured_sam_burst_k(), self.max_spec_tokens)
        self.enabled = self.burst_k > self.base_k and self.base_k >= 1
        # Per-active-request incremental index: req_id -> [indexed_end, {8gram: last_end_pos}]
        self._req_idx: dict[str, list[Any]] = {}
        # Cross-request finished corpus: list of token tuples + global 8-gram map
        self._corpus_docs: deque[tuple[int, tuple[int, ...]]] = deque()
        self._corpus_tokens: int = 0
        self._corpus_seq: int = 0
        self._corpus_map: dict[tuple[int, ...], tuple[int, int]] = {}
        self._corpus_lookup: dict[int, tuple[int, ...]] = {}
        self._min_match_len = 16
        try:
            self._max_temp = float(os.environ.get("VLLM_HVLLM_SAM_BURST_MAX_TEMP", "0.05"))
        except ValueError:
            self._max_temp = 0.05
        if self.enabled:
            logger.info_once(
                "Phase 8 Station 2 SAM Adaptive Long Burst Controller ACTIVE "
                "(base_k=%d, burst_k=%d, C=1 verbatim suffix+corpus).",
                self.base_k,
                self.burst_k,
            )

    def _update_req_index(self, req_id: str, toks: list[int]) -> dict[tuple[int, ...], int]:
        n = len(toks)
        entry = self._req_idx.get(req_id)
        if entry is None:
            start = max(0, n - _MAX_PROMPT_INDEX)
            idx: dict[tuple[int, ...], int] = {}
            # Leave the last _GRAM_LEN tokens unindexed until more tokens arrive
            # so a tail never self-matches itself.
            end_lim = max(start, n - _GRAM_LEN)
            for pos in range(start, end_lim - _GRAM_LEN + 1):
                idx[tuple(toks[pos : pos + _GRAM_LEN])] = pos + _GRAM_LEN
            self._req_idx[req_id] = [end_lim, idx]
            return idx
        prev_lim, idx = entry
        new_lim = max(prev_lim, n - _GRAM_LEN)
        if new_lim > prev_lim:
            lo = max(0, prev_lim - _GRAM_LEN + 1)
            for pos in range(lo, new_lim - _GRAM_LEN + 1):
                idx[tuple(toks[pos : pos + _GRAM_LEN])] = pos + _GRAM_LEN
            entry[0] = new_lim
        return idx

    def _match_len_and_avail(
        self,
        tail: list[int],
        ref: list[int] | tuple[int, ...],
        ref_end: int,
    ) -> tuple[int, int]:
        """Verify backward match length from ref_end and return (match_len, avail_len)."""
        t_len = len(tail)
        max_back = min(t_len, ref_end, 32)
        m = 0
        while m < max_back and tail[t_len - 1 - m] == ref[ref_end - 1 - m]:
            m += 1
        avail = len(ref) - ref_end
        return m, avail

    def choose_num_spec_tokens(self, request: Any, num_scheduled_reqs: int) -> int:
        """Choose K for next step: always base_k unless C=1 verbatim burst triggers."""
        if not self.enabled:
            return self.base_k
        if num_scheduled_reqs != 1:
            return self.base_k
        if getattr(request, "is_prefill_chunk", False) or getattr(
            request, "use_structured_output", False
        ):
            return self.base_k
        # Guard against T > 0 random sampling where one-hot bursts can reduce acceptance
        # unless temperature is very low or zero.
        sp = getattr(request, "sampling_params", None)
        temp = float(getattr(sp, "temperature", 0.0) or 0.0) if sp is not None else 0.0
        if temp > self._max_temp:
            return self.base_k

        toks = request.all_token_ids
        n = len(toks)
        if n < _GRAM_LEN + 2:
            return self.base_k

        # Check remaining max_tokens budget so we don't overshoot EOS/max_tokens wildly.
        max_toks = getattr(request, "max_tokens", None)
        if max_toks is not None:
            rem_budget = int(max_toks) - len(request.output_token_ids)
            if rem_budget <= self.base_k + 4:
                return self.base_k

        idx = self._update_req_index(request.request_id, toks)
        key = tuple(toks[n - _GRAM_LEN : n])
        tail = toks[max(0, n - 32) : n]

        best_m = 0
        best_avail = 0

        # 1. Local request history lookup
        l_end = idx.get(key)
        if l_end is not None and l_end <= n - _GRAM_LEN:
            m, av = self._match_len_and_avail(tail, toks, l_end)
            if m > best_m:
                best_m, best_avail = m, av

        # 2. Cross-request finished corpus lookup
        c_hit = self._corpus_map.get(key)
        if c_hit is not None:
            doc_id, c_end = c_hit
            doc = self._corpus_lookup.get(doc_id)
            if doc is not None:
                m, av = self._match_len_and_avail(tail, doc, c_end)
                if m > best_m or (m == best_m and av > best_avail):
                    best_m, best_avail = m, av

        if best_m < self._min_match_len:
            return self.base_k

        # Account for async in-flight tokens that will consume part of the match
        # before the newly scheduled draft tokens are verified.
        in_flight = int(getattr(request, "num_output_placeholders", 0) or 0)
        rem_avail = best_avail - in_flight

        if self.burst_k >= 31 and rem_avail >= 30:
            return 31
        if self.burst_k >= 15 and rem_avail >= 16:
            return 15
        return self.base_k

    def on_request_finished(self, request: Any) -> None:
        """Drop per-request index and ingest finished sequence into corpus ring."""
        req_id = request.request_id
        self._req_idx.pop(req_id, None)
        if not self.enabled:
            return
        toks = request.all_token_ids
        if not toks or len(toks) < _GRAM_LEN + 8:
            return
        prompt_len = int(getattr(request, "num_prompt_tokens", 0) or 0)
        start = max(0, prompt_len - 256)
        doc_slice = tuple(toks[start : start + _MAX_CORPUS_DOC])
        if len(doc_slice) < _GRAM_LEN + 8:
            return

        doc_id = self._corpus_seq
        self._corpus_seq += 1
        self._corpus_docs.append((doc_id, doc_slice))
        self._corpus_lookup[doc_id] = doc_slice
        self._corpus_tokens += len(doc_slice)

        for pos in range(0, len(doc_slice) - _GRAM_LEN + 1):
            gram = doc_slice[pos : pos + _GRAM_LEN]
            new_end = pos + _GRAM_LEN
            new_avail = len(doc_slice) - new_end
            prev = self._corpus_map.get(gram)
            if prev is not None and prev[0] == doc_id:
                old_avail = len(doc_slice) - prev[1]
                if new_avail < 16 and old_avail > new_avail:
                    continue
            self._corpus_map[gram] = (doc_id, new_end)

        # Evict oldest docs if over token ring budget
        while self._corpus_tokens > _MAX_CORPUS_TOKENS and len(self._corpus_docs) > 1:
            old_id, old_doc = self._corpus_docs.popleft()
            self._corpus_lookup.pop(old_id, None)
            self._corpus_tokens -= len(old_doc)
            # Clean stale entries owned by evicted doc
            for pos in range(0, len(old_doc) - _GRAM_LEN + 1):
                k = old_doc[pos : pos + _GRAM_LEN]
                cur = self._corpus_map.get(k)
                if cur is not None and cur[0] == old_id:
                    del self._corpus_map[k]
