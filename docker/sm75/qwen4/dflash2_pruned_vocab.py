# SPDX-License-Identifier: Apache-2.0
"""Lossless-to-target balanced-TP2 pruned draft vocabulary for DFlash2.

Prunes ONLY the DFlash2 draft model's candidate proposal lm_head while keeping
the target model's full 248,320-token lm_head completely untouched. Target
verification remains mathematically exact over the full vocabulary.
"""

from __future__ import annotations

import os
import torch
import torch.nn.functional as F

from vllm.distributed import (
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import _topk

logger = init_logger(__name__)

# All presets are multiples of 256 (128 per TP2 rank for optimal Tensor Core alignment)
# and retain all 276 Qwen4 special/control tokens [248044..248320).
_PRESETS: dict[str, list[tuple[int, int]]] = {
    # 90,112 tokens (36.3% of 248,320; 45,056/rank): core code/ASCII + top 24.3K CJK + specials
    "90k": [(0, 65536), (98304, 122604), (248044, 248320)],
    # 114,688 tokens (46.2% of 248,320; 57,344/rank): 82K code/ASCII + 32.5K CJK + specials
    "114k": [(0, 81920), (98304, 130796), (248044, 248320)],
    # 147,456 tokens (59.4% of 248,320; 73,728/rank): 100% ASCII/code + 99.9% CJK + specials
    "147k": [(0, 147180), (248044, 248320)],
}


def get_pruned_vocab_mode() -> str:
    mode = os.environ.get("VLLM_DFLASH2_PRUNED_VOCAB_MODE", "off").strip().lower()
    if mode in ("", "0", "off", "false", "none"):
        return "off"
    return mode


def build_kept_ids(mode: str, org_vocab_size: int, tp_size: int) -> torch.Tensor | None:
    spans = _PRESETS.get(mode)
    if spans is None:
        logger.warning("Unknown VLLM_DFLASH2_PRUNED_VOCAB_MODE=%r; using full vocab.", mode)
        return None
    if org_vocab_size < 248320:
        logger.warning(
            "Vocab size %d < 248320; skipping DFlash2 pruned vocab.", org_vocab_size
        )
        return None
    parts = [torch.arange(lo, hi, dtype=torch.int64) for lo, hi in spans]
    kept = torch.cat(parts, dim=0)
    if kept.numel() % tp_size != 0:
        logger.warning(
            "Pruned vocab size %d not divisible by tp_size=%d; using full vocab.",
            kept.numel(),
            tp_size,
        )
        return None
    return kept


class PrunedDraftLMHead:
    """Balanced TP-sharded FP16 draft lm_head + global-id d2t table."""

    def __init__(
        self,
        local_weight: torch.Tensor,
        local_d2t: torch.Tensor,
        tp_size: int,
        scale: float,
        soft_cap: float | None,
        mode: str,
        total_kept: int,
    ) -> None:
        self.local_weight = local_weight  # [N_local, H], fp16 contiguous on GPU
        self._nf12_w = None
        try:
            from vllm.model_executor.layers.nf12_linear import (
                encode_nf12,
                get_nf12_mode,
            )

            if get_nf12_mode() in ("lm_head_only", "all_dense"):
                enc = encode_nf12(local_weight, need_prefill_scratch=False)
                if enc is not None:
                    self._nf12_w = enc
                    self.local_weight = None
        except Exception:
            pass
        self.local_d2t = local_d2t        # [N_local], int64 contiguous on GPU
        self.tp_size = tp_size
        self.scale = scale
        self.soft_cap = soft_cap
        self.mode = mode
        self.total_kept = total_kept

    @classmethod
    def try_build(
        cls,
        lm_head: torch.nn.Module,
        org_vocab_size: int,
        scale: float,
        soft_cap: float | None,
    ) -> "PrunedDraftLMHead | None":
        mode = get_pruned_vocab_mode()
        if mode == "off":
            return None
        try:
            weight = getattr(lm_head, "weight", None)
            bias = getattr(lm_head, "bias", None)
            shard_indices = getattr(lm_head, "shard_indices", None)
            if weight is None or bias is not None or shard_indices is None:
                return None
            if weight.dtype != torch.float16 or not weight.is_cuda:
                return None

            tp_group = get_tp_group()
            tp_size = tp_group.world_size
            tp_rank = tp_group.rank_in_group
            kept = build_kept_ids(mode, org_vocab_size, tp_size)
            if kept is None:
                return None

            total_kept = kept.numel()
            n_local = total_kept // tp_size
            my_start = tp_rank * n_local
            my_end = my_start + n_local

            shard_start = int(shard_indices.org_vocab_start_index)
            shard_end = int(shard_indices.org_vocab_end_index)
            hidden = weight.shape[1]
            device = weight.device

            local_w = torch.empty((n_local, hidden), dtype=weight.dtype, device=device)
            kept_gpu = kept.to(device=device)

            # Chunked all-reduce keeps peak temporary VRAM <= 32 MiB.
            chunk = 8192
            for pos in range(0, total_kept, chunk):
                end_pos = min(pos + chunk, total_kept)
                c_ids = kept_gpu[pos:end_pos]
                buf = torch.zeros((end_pos - pos, hidden), dtype=weight.dtype, device=device)
                mask = (c_ids >= shard_start) & (c_ids < shard_end)
                if mask.any():
                    buf[mask] = weight[c_ids[mask] - shard_start]
                if tp_size > 1:
                    buf = tensor_model_parallel_all_reduce(buf)
                ov_lo = max(pos, my_start)
                ov_hi = min(end_pos, my_end)
                if ov_lo < ov_hi:
                    local_w[ov_lo - my_start : ov_hi - my_start].copy_(
                        buf[ov_lo - pos : ov_hi - pos]
                    )

            local_d2t = kept_gpu[my_start:my_end].contiguous()
            logger.info_once(
                "SM75 DFlash2 pruned draft lm_head ACTIVE: mode=%s V_draft=%d "
                "(N_local=%d/rank, %.1f MiB/rank, tp=%d).",
                mode,
                total_kept,
                n_local,
                local_w.numel() * local_w.element_size() / (1024 * 1024),
                tp_size,
            )
            return cls(local_w, local_d2t, tp_size, scale, soft_cap, mode, total_kept)
        except Exception as exc:
            logger.warning("DFlash2 pruned draft lm_head init failed (%s); falling back.", exc)
            return None

    def get_top_k_tokens(
        self, hidden_states: torch.Tensor, k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._nf12_w is not None:
            from vllm.model_executor.layers.nf12_linear import nf12_linear

            local_logits = nf12_linear(hidden_states, self._nf12_w)
        else:
            local_logits = F.linear(hidden_states, self.local_weight)
        values, local_pos = _topk(local_logits, k)
        ids = self.local_d2t[local_pos]
        if self.tp_size == 2 and k == 1:
            try:
                from vllm.models.qwen4_exp.nvidia.sm75_ipc_bridge import (
                    can_use_ipc_topk1,
                    ipc_tp2_topk1_reduce,
                )

                if can_use_ipc_topk1(values, ids):
                    return ipc_tp2_topk1_reduce(
                        values, ids, self.scale, self.soft_cap
                    )
            except Exception:
                pass
        if self.tp_size > 1:
            values = tensor_model_parallel_all_gather(values, dim=-1)
            ids = tensor_model_parallel_all_gather(ids, dim=-1)
            values, selected = _topk(values, k)
            ids = ids.gather(-1, selected)
        values = values.float()
        if self.scale != 1.0:
            values = values * self.scale
        if self.soft_cap is not None:
            values = torch.tanh(values / self.soft_cap) * self.soft_cap
        return ids, values
