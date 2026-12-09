# SPDX-License-Identifier: Apache-2.0
"""ctypes bridge to ple_mmap_gather.so for zero-syscall PLE staging."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

_LIB: ctypes.CDLL | None = None
_LOAD_TRIED = False


def _load_lib() -> ctypes.CDLL | None:
    global _LIB, _LOAD_TRIED
    if _LOAD_TRIED:
        return _LIB
    _LOAD_TRIED = True
    so_path = Path(__file__).with_name("ple_mmap_gather.so")
    if not so_path.exists():
        return None
    lib = ctypes.CDLL(str(so_path))
    lib.ple_mmap_open.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)]
    lib.ple_mmap_open.restype = ctypes.c_void_p
    lib.ple_mmap_close.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.ple_mmap_close.restype = None
    lib.ple_gather_direct.argtypes = [
        ctypes.c_void_p,  # shard_addrs (uint64*)
        ctypes.c_int64,   # num_shards
        ctypes.c_int64,   # shard_size
        ctypes.c_int64,   # org_vocab_size
        ctypes.c_int64,   # row_bytes
        ctypes.c_void_p,  # ids (int64*)
        ctypes.c_int64,   # num_ids
        ctypes.c_void_p,  # out (uint8*)
        ctypes.c_int,     # num_threads
    ]
    lib.ple_gather_direct.restype = ctypes.c_int
    lib.ple_gather_indexed.argtypes = [
        ctypes.c_void_p,  # shard_addrs (uint64*)
        ctypes.c_int64,   # num_shards
        ctypes.c_int64,   # shard_size
        ctypes.c_int64,   # org_vocab_size
        ctypes.c_int64,   # row_bytes
        ctypes.c_void_p,  # unique_ids (int64*)
        ctypes.c_int64,   # num_unique
        ctypes.c_void_p,  # inverse (int64*)
        ctypes.c_int64,   # num_out
        ctypes.c_void_p,  # tmp_unique (uint8*)
        ctypes.c_void_p,  # out (uint8*)
        ctypes.c_int,     # num_threads
    ]
    lib.ple_gather_indexed.restype = ctypes.c_int
    _LIB = lib
    return _LIB


def ple_mmap_enabled() -> bool:
    if os.environ.get("VLLM_QWEN4_PLE_MMAP_GATHER", "1") == "0":
        return False
    return _load_lib() is not None


def ple_mmap_threads() -> int:
    default_threads = min(8, max(1, (os.cpu_count() or 8) // 2))
    raw = os.environ.get("VLLM_QWEN4_PLE_MMAP_THREADS", "").strip()
    if not raw:
        return default_threads
    try:
        return max(1, int(raw))
    except ValueError:
        return default_threads


def ple_mmap_open(fd: int) -> tuple[int, int]:
    lib = _load_lib()
    if lib is None:
        raise RuntimeError("ple_mmap_gather.so is unavailable")
    sz = ctypes.c_size_t(0)
    addr = lib.ple_mmap_open(int(fd), ctypes.byref(sz))
    if not addr:
        raise OSError(f"ple_mmap_open failed for fd={fd}")
    return int(addr), int(sz.value)


def ple_mmap_close(addr: int, size: int) -> None:
    lib = _load_lib()
    if lib is not None and addr and size > 0:
        lib.ple_mmap_close(ctypes.c_void_p(addr), ctypes.c_size_t(size))


def ple_gather_direct(
    shard_addrs: torch.Tensor,
    shard_size: int,
    org_vocab_size: int,
    ids: torch.Tensor,
    out: torch.Tensor,
) -> None:
    lib = _load_lib()
    assert lib is not None
    if not ids.is_contiguous():
        ids = ids.contiguous()
    assert out.is_contiguous() and out.dtype == torch.uint8 and out.ndim == 2
    rc = lib.ple_gather_direct(
        ctypes.c_void_p(shard_addrs.data_ptr()),
        int(shard_addrs.numel()),
        int(shard_size),
        int(org_vocab_size),
        int(out.shape[1]),
        ctypes.c_void_p(ids.data_ptr()),
        int(ids.numel()),
        ctypes.c_void_p(out.data_ptr()),
        ple_mmap_threads(),
    )
    if rc != 0:
        raise IndexError(f"PLE id out of range for {org_vocab_size} rows")


def ple_gather_indexed(
    shard_addrs: torch.Tensor,
    shard_size: int,
    org_vocab_size: int,
    unique_ids: torch.Tensor,
    inverse: torch.Tensor,
    tmp_unique: torch.Tensor,
    out: torch.Tensor,
) -> None:
    lib = _load_lib()
    assert lib is not None
    if not unique_ids.is_contiguous():
        unique_ids = unique_ids.contiguous()
    if not inverse.is_contiguous():
        inverse = inverse.contiguous()
    assert tmp_unique.is_contiguous() and tmp_unique.dtype == torch.uint8
    assert out.is_contiguous() and out.dtype == torch.uint8
    rc = lib.ple_gather_indexed(
        ctypes.c_void_p(shard_addrs.data_ptr()),
        int(shard_addrs.numel()),
        int(shard_size),
        int(org_vocab_size),
        int(out.shape[1]),
        ctypes.c_void_p(unique_ids.data_ptr()),
        int(unique_ids.numel()),
        ctypes.c_void_p(inverse.data_ptr()),
        int(out.shape[0]),
        ctypes.c_void_p(tmp_unique.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ple_mmap_threads(),
    )
    if rc != 0:
        raise IndexError(f"PLE id out of range for {org_vocab_size} rows")
