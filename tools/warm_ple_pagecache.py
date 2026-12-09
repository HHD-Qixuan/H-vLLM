#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pre-warm Qwen4-35B-A3B PLE (Engram) safetensors shards into Linux OS Page Cache
and measure exact physical RAM residency via mincore(2).

Designed for 32 GiB host RAM systems where engram cpu_offload=true triggers
severe memory pressure, while disk_offload=true + PageCache warming keeps
~90-95% of the ~19.1 GiB PLE table resident in shared OS Page Cache with zero
anonymous memory duplication across TP workers.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.mmap.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_longlong,
]
libc.mmap.restype = ctypes.c_void_p
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.munmap.restype = ctypes.c_int
POSIX_FADV_WILLNEED = 3
POSIX_FADV_DONTNEED = 4


def evict_non_ple_shards(
    model_dir: Path, draft_dir: Path | None, ple_shards: dict[str, list[str]]
) -> None:
    """Drop OS page cache for already-on-GPU weight shards so PLE gets the full RAM budget."""
    for p in sorted(model_dir.glob("*.safetensors")):
        if p.name not in ple_shards:
            fd = os.open(str(p), os.O_RDONLY)
            try:
                libc.posix_fadvise(
                    fd, ctypes.c_longlong(0), ctypes.c_longlong(0), POSIX_FADV_DONTNEED
                )
            finally:
                os.close(fd)
    if draft_dir is not None and draft_dir.exists():
        for p in sorted(draft_dir.glob("*.safetensors")):
            fd = os.open(str(p), os.O_RDONLY)
            try:
                libc.posix_fadvise(
                    fd, ctypes.c_longlong(0), ctypes.c_longlong(0), POSIX_FADV_DONTNEED
                )
            finally:
                os.close(fd)


def check_mincore(fd: int, offset: int, length: int) -> tuple[int, int]:
    page = os.sysconf("SC_PAGE_SIZE")
    fsize = os.fstat(fd).st_size
    aligned_off = (offset // page) * page
    delta = offset - aligned_off
    aligned_len = min(((length + delta + page - 1) // page) * page, fsize - aligned_off)
    addr = libc.mmap(None, aligned_len, mmap.PROT_READ, mmap.MAP_SHARED, fd, aligned_off)
    if addr == ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_errno(), "mmap failed")
    try:
        num_pages = (aligned_len + page - 1) // page
        vec = (ctypes.c_ubyte * num_pages)()
        rc = libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(aligned_len), vec)
        if rc != 0:
            raise OSError(ctypes.get_errno(), "mincore failed")
        resident = sum(1 for b in vec if b & 1)
        return resident, num_pages
    finally:
        libc.munmap(ctypes.c_void_p(addr), aligned_len)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Warm Qwen4 PLE safetensors ranges into Linux Page Cache and verify residency."
    )
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("MODEL_DIR", ""),
        help="Path to Qwen4 model checkpoint directory (or set MODEL_DIR).",
    )
    parser.add_argument(
        "--draft-dir",
        default=os.environ.get("DRAFT_DIR", ""),
        help="Optional path to DFlash2 draft directory whose cached shards can be evicted.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Measure mincore residency without evicting or reading shards.",
    )
    args = parser.parse_args()

    if not args.model_dir:
        parser.error("--model-dir (or MODEL_DIR env var) is required.")

    model_dir = Path(args.model_dir)
    index_file = model_dir / "model.safetensors.index.json"
    if not index_file.is_file():
        print(f"ERROR: {index_file} not found", file=sys.stderr)
        sys.exit(1)
    draft_dir = Path(args.draft_dir) if args.draft_dir else None

    wm = json.loads(index_file.read_text())["weight_map"]
    shards: dict[str, list[str]] = defaultdict(list)
    for k, s in wm.items():
        if ".ple.ple_embedding.ngram_embedding." in k:
            shards[s].append(k)

    if not shards:
        print("No PLE ngram_embedding tensors found in model.safetensors.index.json.")
        return

    # Compute contiguous byte span of PLE tensors per shard.
    spans: list[tuple[Path, int, int]] = []
    for s in sorted(shards):
        p = model_dir / s
        with p.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        data_base = 8 + hlen
        lo = min(hdr[k]["data_offsets"][0] for k in shards[s]) + data_base
        hi = max(hdr[k]["data_offsets"][1] for k in shards[s]) + data_base
        spans.append((p, lo, hi - lo))

    t0 = time.perf_counter()
    if not args.check_only:
        evict_non_ple_shards(model_dir, draft_dir, shards)
        # Also evict non-PLE tail regions of mixed shards.
        for p, lo, length in spans:
            fsize = p.stat().st_size
            tail_off = lo + length
            if fsize - tail_off > 64 * 1024 * 1024:
                fd = os.open(str(p), os.O_RDONLY)
                try:
                    libc.posix_fadvise(
                        fd,
                        ctypes.c_longlong(tail_off),
                        ctypes.c_longlong(fsize - tail_off),
                        POSIX_FADV_DONTNEED,
                    )
                finally:
                    os.close(fd)
        buf_size = 16 * 1024 * 1024
        for p, lo, length in spans:
            fd = os.open(str(p), os.O_RDONLY)
            try:
                libc.posix_fadvise(
                    fd, ctypes.c_longlong(lo), ctypes.c_longlong(length), POSIX_FADV_WILLNEED
                )
                pos = lo
                end = lo + length
                while pos < end:
                    chunk = os.pread(fd, min(buf_size, end - pos), pos)
                    if not chunk:
                        break
                    pos += len(chunk)
            finally:
                os.close(fd)

    res_pages = 0
    tot_pages = 0
    for p, lo, length in spans:
        fd = os.open(str(p), os.O_RDONLY)
        try:
            r, t = check_mincore(fd, lo, length)
            res_pages += r
            tot_pages += t
        finally:
            os.close(fd)

    dt = time.perf_counter() - t0
    pct = 100.0 * res_pages / max(1, tot_pages)
    res_gib = res_pages * os.sysconf("SC_PAGE_SIZE") / (1024**3)
    tot_gib = tot_pages * os.sysconf("SC_PAGE_SIZE") / (1024**3)
    mode = "CHECK" if args.check_only else "WARMED"
    print(
        f"[PLE PageCache {mode}] {res_gib:.2f} / {tot_gib:.2f} GiB resident in RAM "
        f"({pct:.1f}%) in {dt:.2f}s ({len(spans)} shards)",
        flush=True,
    )


if __name__ == "__main__":
    main()
