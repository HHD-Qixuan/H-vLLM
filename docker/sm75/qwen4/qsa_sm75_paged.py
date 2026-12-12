# SPDX-License-Identifier: Apache-2.0
"""Dispatch cghgoe's SM75 paged QSA kernel from GitHub issue #279."""

from functools import lru_cache
import os

import torch

from vllm.hvllm.arch_caps import load_hvllm_extension
from vllm.logger import init_logger

logger = init_logger(__name__)

_HVLLM_QSA_MQ_ENABLED = os.environ.get("VLLM_HVLLM_QSA_MQ", "1") != "0"
# Microbench L2-cold E2E (2080 Ti, FP8 E4M3, 80% overlap):
#   M=8:  old=0.082ms vs mq=0.096ms (half-wave 32 CTAs + union overhead) -> keep old
#   M=16: old=0.131ms -> mq=0.109ms (1.21x, -0.23ms/10L)
#   M=24: old=0.184ms -> mq=0.141ms (1.30x, -0.43ms/10L)
#   M=32: old=0.238ms -> mq=0.156ms (1.53x, -0.82ms/10L)
_HVLLM_QSA_MQ_MIN_ROWS = int(os.environ.get("VLLM_HVLLM_QSA_MQ_MIN_ROWS", "12"))
_MQ_WS_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_MQ_MAX_GROUPS = 16
_MQ_MAX_UNION_BLKS = 2056


@lru_cache(maxsize=1)
def _load_mq_extension():
    if not _HVLLM_QSA_MQ_ENABLED:
        return None
    return load_hvllm_extension("hvllm_qsa_attn_ext", __file__, env_var="VLLM_HVLLM_QSA_MQ")


def _ensure_mq_ws(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    ws = _MQ_WS_CACHE.get(device)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        uk = torch.empty((_MQ_MAX_GROUPS, _MQ_MAX_UNION_BLKS), dtype=torch.int32, device=device)
        um = torch.empty((_MQ_MAX_GROUPS, _MQ_MAX_UNION_BLKS), dtype=torch.int16, device=device)
        gn = torch.empty((_MQ_MAX_GROUPS,), dtype=torch.int32, device=device)
        ws = (uk, um, gn)
        _MQ_WS_CACHE[device] = ws
    return ws


@lru_cache(maxsize=1)
def _load_extension():
    try:
        from . import qwen4_sm75_qsa_paged
    except ImportError as exc:
        logger.warning("SM75 paged QSA extension unavailable: %s", exc)
        return None
    return qwen4_sm75_qsa_paged


_FP8_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_NVFP4_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_EMPTY_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _build_fp8_lut(device: torch.device, nvfp4: bool = False) -> torch.Tensor:
    # Match Triton's E4M3 byte decode, whose scale is folded into the launch.
    codes = torch.arange(256, dtype=torch.int16, device="cpu")
    if nvfp4:
        return codes.to(torch.uint8).view(torch.float8_e4m3fn).half().to(device)
    bits = ((codes & 0x80) << 8) | ((codes & 0x78) << 7) | ((codes & 7) << 7)
    return bits.view(torch.float16).to(device)


def warmup_paged_wmma(device: torch.device) -> bool:
    # Pre-fill the capture-safe LUT caches. Safe only outside a capture:
    # building a LUT allocates and H2D-copies, which capture forbids.
    if torch.cuda.is_current_stream_capturing():
        return False
    extension = _load_extension()
    if extension is None:
        return False
    _FP8_LUT_CACHE[device] = _build_fp8_lut(device, nvfp4=False)
    _NVFP4_LUT_CACHE[device] = _build_fp8_lut(device, nvfp4=True)
    _EMPTY_LUT_CACHE[device] = torch.empty(0, dtype=torch.float16, device=device)
    if _load_mq_extension() is not None:
        _ensure_mq_ws(device)
    return True


def launch_paged_mq_wmma(
    query,
    key_cache,
    value_cache,
    indices,
    block_table,
    token_to_req,
    partial_output,
    partial_lse,
    output,
    output_gate,
    softmax_scale,
    output_scale,
    num_splits,
    return_lse,
):
    if not _HVLLM_QSA_MQ_ENABLED:
        return False
    num_rows = int(query.shape[0])
    if num_rows < _HVLLM_QSA_MQ_MIN_ROWS or num_rows > _MQ_MAX_GROUPS * 4:
        return False
    if query.dtype != torch.float16 or int(query.shape[2]) != 256:
        return False
    group_size = int(query.shape[1]) // int(key_cache.shape[2])
    if group_size < 1 or group_size > 8:
        return False
    if key_cache.dtype not in (torch.uint8, torch.float16):
        return False
    if key_cache.dtype == torch.uint8 and int(key_cache.shape[-1]) != 256:
        return False
    if value_cache.dtype != key_cache.dtype or value_cache.shape != key_cache.shape:
        return False
    selection_width = int(indices.shape[1]) - 1
    if selection_width < 1 or selection_width > 2052:
        return False
    if int(block_table.shape[0]) > 1024:
        return False
    if int(block_table.shape[1]) * int(key_cache.shape[1]) > (1 << 24):
        return False
    if int(key_cache.shape[1]) % 4 != 0:
        return False
    if num_splits < 1:
        return False
    for cache in (key_cache, value_cache):
        if cache.data_ptr() % 16 or any(
            stride * cache.element_size() % 16 for stride in cache.stride()[:3]
        ):
            return False
    ext = _load_mq_extension()
    if ext is None:
        return False
    ws = _ensure_mq_ws(query.device)
    if ws is None:
        return False
    capturing = torch.cuda.is_current_stream_capturing()
    if key_cache.dtype == torch.uint8:
        lut = _FP8_LUT_CACHE.get(query.device)
        if lut is None:
            if capturing:
                return False
            lut = _build_fp8_lut(query.device, nvfp4=False)
            _FP8_LUT_CACHE[query.device] = lut
    else:
        lut = _EMPTY_LUT_CACHE.get(query.device)
        if lut is None:
            if capturing:
                return False
            lut = query.new_empty(0)
            _EMPTY_LUT_CACHE[query.device] = lut
    uk, um, gn = ws
    ext.qsa_mq_paged_attn_launch(
        query, key_cache, value_cache, indices, block_table, token_to_req,
        partial_output, partial_lse, output, output_gate,
        uk, um, gn, lut,
        float(softmax_scale), float(output_scale), int(num_splits), bool(return_lse),
    )
    logger.info_once(
        "Phase 8 Multi-Query Shared-KV Paged QSA (Q_TILE=4) ACTIVE (%s, rows=%d, splits=%d).",
        "CUDA graph capture" if capturing else "eager",
        num_rows,
        num_splits,
    )
    return True


def launch_paged_wmma(
    query,
    key_cache,
    value_cache,
    indices,
    block_table,
    token_to_req,
    partial_output,
    partial_lse,
    output,
    output_gate,
    softmax_scale,
    output_scale,
    num_splits,
    return_lse,
):
    if key_cache.dtype not in (torch.uint8, torch.float16):
        return False
    if value_cache.dtype != key_cache.dtype or value_cache.shape != key_cache.shape:
        return False
    if num_splits < 1 or num_splits > (indices.shape[1] - 1 + 31) // 32:
        return False
    for cache in (key_cache, value_cache):
        if cache.data_ptr() % 16 or any(
            stride * cache.element_size() % 16 for stride in cache.stride()[:3]
        ):
            return False
    extension = _load_extension()
    if extension is None:
        return False
    capturing = torch.cuda.is_current_stream_capturing()
    if key_cache.dtype == torch.uint8:
        is_nvfp4 = key_cache.shape[-1] == 144
        cache_dict = _NVFP4_LUT_CACHE if is_nvfp4 else _FP8_LUT_CACHE
        lut = cache_dict.get(query.device)
        if lut is None:
            if capturing:
                # Never H2D-copy or allocate inside a CUDA graph capture.
                return False
            lut = _build_fp8_lut(query.device, nvfp4=is_nvfp4)
            cache_dict[query.device] = lut
    else:
        lut = _EMPTY_LUT_CACHE.get(query.device)
        if lut is None:
            if capturing:
                return False
            lut = query.new_empty(0)
            _EMPTY_LUT_CACHE[query.device] = lut
    extension.qsa_attn_wmma_launch(
        query, key_cache, value_cache, indices, block_table, token_to_req,
        partial_output, partial_lse, output, output_gate, softmax_scale,
        output_scale, num_splits, return_lse, lut,
    )
    logger.info_once(
        "Using SM75 WMMA paged QSA (%s)",
        "CUDA graph capture" if capturing else "eager",
    )
    return True
