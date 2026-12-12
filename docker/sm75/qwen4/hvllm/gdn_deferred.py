# SPDX-License-Identifier: Apache-2.0
"""Phase 9 Wave 3B-1: Pluggable Zero-ULP Deferred 1-State GDN Speculative Commit.

During pure speculative decode batches (1 <= num_reqs <= 8, 2 <= T <= 16, total tokens <= 32),
each GDN layer skips writing all T intermediate FP32 [HV, 128, 128] state snapshots to HBM
(cutting GDN HBM traffic 2.9x: 1,080 MB -> 372 MB at C=4 K=7 across 30 layers) and instead
stashes compact normalized (k_norm, v, decay, beta) (~5.9 MB across 30L).

Immediately after rejection sampling computes exact `num_sampled` (`new_num_accepted`) on GPU,
a single batched multi-layer commit kernel replays exact IEEE-754 rank-1 state updates in
registers and writes ONLY the single accepted slot (plus the block-boundary slot on the ~1%
of steps that cross a `mamba_block_size` boundary in `mamba_cache_mode="align"`).

Model-agnostic: dynamically registers any number of GDN layers and any (H, HV) dimensions
before CUDA graph capture. Cleanly toggleable via `VLLM_HVLLM_GDN_DEFERRED=1|0`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_GDN_DEFERRED_ENABLED = os.environ.get("VLLM_HVLLM_GDN_DEFERRED", "1").strip().lower() not in (
    "0",
    "off",
    "false",
    "no",
)
_MAX_TOKS = 32
_MAX_REQS = 8
_MAX_SPEC = 16


def is_gdn_deferred_enabled() -> bool:
    return _GDN_DEFERRED_ENABLED


@dataclass
class _DeviceGdnDeferredState:
    device: torch.device
    H: int
    HV: int
    stride_state_slot: int
    layer_id_by_key: dict[str, int] = field(default_factory=dict)
    state_ptrs_list: list[int] = field(default_factory=list)
    ssm_state_ptrs_gpu: torch.Tensor | None = None
    ptrs_dirty: bool = True
    cap_layers: int = 0
    stash_k: torch.Tensor | None = None
    stash_v: torch.Tensor | None = None
    stash_decay: torch.Tensor | None = None
    stash_beta: torch.Tensor | None = None
    stash_init: torch.Tensor | None = None
    stash_final: torch.Tensor | None = None
    stash_bos: torch.Tensor | None = None
    stash_T: torch.Tensor | None = None
    stash_armed: torch.Tensor | None = None
    compatible: bool = True

    def ensure_capacity(self, needed_layers: int) -> None:
        if needed_layers <= self.cap_layers and self.stash_k is not None:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("GDN deferred stash must be allocated before CUDA graph capture")
        new_cap = max(32, ((needed_layers + 15) // 16) * 16)
        dev = self.device
        with torch.inference_mode(False):
            self.stash_k = torch.empty((new_cap, _MAX_TOKS, self.H, 128), dtype=torch.float32, device=dev)
            self.stash_v = torch.empty((new_cap, _MAX_TOKS, self.HV, 128), dtype=torch.float16, device=dev)
            self.stash_decay = torch.empty((new_cap, _MAX_TOKS, self.HV), dtype=torch.float32, device=dev)
            self.stash_beta = torch.empty((new_cap, _MAX_TOKS, self.HV), dtype=torch.float32, device=dev)
            self.stash_init = torch.zeros((new_cap, _MAX_REQS), dtype=torch.int32, device=dev)
            self.stash_final = torch.zeros((new_cap, _MAX_REQS, _MAX_SPEC), dtype=torch.int32, device=dev)
            if self.stash_bos is None:
                self.stash_bos = torch.zeros((_MAX_REQS,), dtype=torch.int32, device=dev)
                self.stash_T = torch.zeros((_MAX_REQS,), dtype=torch.int32, device=dev)
                self.stash_armed = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.cap_layers = new_cap

    def register_or_get(
        self, layer_key: str, ssm_state: torch.Tensor, H: int, HV: int
    ) -> int | None:
        if not self.compatible:
            return None
        ptr = int(ssm_state.data_ptr())
        stride0 = int(ssm_state.stride(0))
        lid = self.layer_id_by_key.get(layer_key)
        if lid is not None:
            if self.state_ptrs_list[lid] != ptr or self.stride_state_slot != stride0:
                if torch.cuda.is_current_stream_capturing():
                    return None
                self.state_ptrs_list[lid] = ptr
                if lid == 0:
                    self.stride_state_slot = stride0
                self.ptrs_dirty = True
            return lid
        # New layer registration (must occur before CUDA graph capture)
        if torch.cuda.is_current_stream_capturing():
            return None
        if H != self.H or HV != self.HV or stride0 != self.stride_state_slot:
            self.compatible = False
            logger.warning_once(
                "GDN deferred commit disabled due to heterogeneous GDN layer shapes across layers."
            )
            return None
        lid = len(self.state_ptrs_list)
        self.ensure_capacity(lid + 1)
        self.layer_id_by_key[layer_key] = lid
        self.state_ptrs_list.append(ptr)
        self.ptrs_dirty = True
        return lid

    def get_ptrs_gpu(self) -> torch.Tensor:
        if self.ptrs_dirty or self.ssm_state_ptrs_gpu is None:
            self.ssm_state_ptrs_gpu = torch.tensor(
                self.state_ptrs_list, dtype=torch.int64, device=self.device
            )
            self.ptrs_dirty = False
        return self.ssm_state_ptrs_gpu


_STATES: dict[int, _DeviceGdnDeferredState] = {}


def _dev_idx(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def reset(device: torch.device) -> None:
    """Clear layer registrations after KV/Mamba cache reallocation (before real CG capture)."""
    st = _STATES.get(_dev_idx(device))
    if st is not None:
        st.layer_id_by_key.clear()
        st.state_ptrs_list.clear()
        st.ssm_state_ptrs_gpu = None
        st.ptrs_dirty = True
        st.compatible = True
        if st.stash_armed is not None:
            with torch.inference_mode():
                st.stash_armed.zero_()


def get_layer_deferred_stash(
    layer_key: str,
    ssm_state: torch.Tensor,
    H: int,
    HV: int,
    num_spec_decodes: int,
    num_tokens: int,
    stride_idx_seq: int,
) -> tuple[
    int,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
] | None:
    if not _GDN_DEFERRED_ENABLED:
        return None
    if not (1 <= num_spec_decodes <= _MAX_REQS and 2 <= num_tokens <= _MAX_TOKS and 2 <= stride_idx_seq <= _MAX_SPEC):
        return None
    dev = ssm_state.device
    idx = _dev_idx(dev)
    st = _STATES.get(idx)
    if st is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        st = _DeviceGdnDeferredState(
            device=dev,
            H=int(H),
            HV=int(HV),
            stride_state_slot=int(ssm_state.stride(0)),
        )
        _STATES[idx] = st
    elif not st.state_ptrs_list and not torch.cuda.is_current_stream_capturing():
        st.H = int(H)
        st.HV = int(HV)
        st.stride_state_slot = int(ssm_state.stride(0))
    lid = st.register_or_get(layer_key, ssm_state, int(H), int(HV))
    if lid is None or st.stash_k is None:
        return None
    assert (
        st.stash_v is not None
        and st.stash_decay is not None
        and st.stash_beta is not None
        and st.stash_init is not None
        and st.stash_final is not None
        and st.stash_bos is not None
        and st.stash_T is not None
        and st.stash_armed is not None
    )
    return (
        lid,
        st.stash_k[lid],
        st.stash_v[lid],
        st.stash_decay[lid],
        st.stash_beta[lid],
        st.stash_init[lid],
        st.stash_final[lid],
        st.stash_bos,
        st.stash_T,
        st.stash_armed,
    )


def disarm(device: torch.device) -> None:
    st = _STATES.get(_dev_idx(device))
    if st is not None and st.stash_armed is not None:
        st.stash_armed.zero_()


def maybe_commit(
    device: torch.device,
    num_sampled: torch.Tensor,
    num_reqs: int,
    pre_computed: torch.Tensor | None = None,
    idx_mapping: torch.Tensor | None = None,
    mamba_block_size: int = 0,
) -> None:
    if not _GDN_DEFERRED_ENABLED or num_reqs <= 0 or num_reqs > _MAX_REQS:
        return
    st = _STATES.get(_dev_idx(device))
    if (
        st is None
        or not st.compatible
        or not st.state_ptrs_list
        or st.stash_k is None
        or st.stash_armed is None
    ):
        return
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import _get_sm75_gdn_ext

    ext = _get_sm75_gdn_ext()
    if ext is None or not hasattr(ext, "sm75_gdn_deferred_commit_all_layers"):
        return

    nl = len(st.state_ptrs_list)
    ptrs_gpu = st.get_ptrs_gpu()
    num_acc_i32 = (
        num_sampled if num_sampled.dtype == torch.int32 else num_sampled.to(torch.int32)
    )
    pre_i32 = None
    idx_i32 = None
    if mamba_block_size > 0 and pre_computed is not None and idx_mapping is not None:
        pre_i32 = (
            pre_computed if pre_computed.dtype == torch.int32 else pre_computed.to(torch.int32)
        )
        idx_i32 = (
            idx_mapping if idx_mapping.dtype == torch.int32 else idx_mapping.to(torch.int32)
        )
    ext.sm75_gdn_deferred_commit_all_layers(
        ptrs_gpu,
        st.stride_state_slot,
        st.stash_k[:nl],
        st.stash_v[:nl],
        st.stash_decay[:nl],
        st.stash_beta[:nl],
        st.stash_init[:nl],
        st.stash_final[:nl],
        st.stash_bos,
        st.stash_T,
        st.stash_armed,
        num_acc_i32,
        int(num_reqs),
        st.H,
        st.HV,
        pre_i32,
        idx_i32,
        int(mamba_block_size),
    )
    st.stash_armed.zero_()
    logger.info_once(
        "Phase 9 Wave 3B-1 GDN Deferred 1-State Commit ACTIVE (layers=%d, align_bs=%d).",
        nl,
        int(mamba_block_size),
    )
