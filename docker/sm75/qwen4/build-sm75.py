# SPDX-License-Identifier: Apache-2.0
"""Build the Qwen4 / H-vLLM extensions against the runtime's CUDA and Torch.

Supports arbitrary TORCH_CUDA_ARCH_LIST (default "7.5;8.6;8.9", e.g. "7.5" for
faster single-arch builds), injects docker/sm75/qwen4/common for hvllm_arch.cuh
and hvllm_doorbell.cuh, writes vllm/hvllm/_build_meta.json, and enforces
strictly exact IEEE-754 compilation (ZERO --use_fast_math).

Usage:
  python3 build-sm75.py <site_packages_dir> [ext_name ...]
When extension names are omitted, all Qwen4 / H-vLLM extensions are built.
Independent CUDA extensions are built in parallel (bounded by MAX_JOBS).
"""
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def parse_arch_list(raw: str | None) -> tuple[list[str], list[str], list[str]]:
    spec = (raw or "7.5;8.6;8.9").strip()
    if not spec:
        spec = "7.5;8.6;8.9"
    tokens = [t.strip() for t in re.split(r"[;,\s]+", spec) if t.strip()]
    gencodes: list[str] = []
    sm_arches: list[str] = []
    ptx_arches: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        want_ptx = tok.upper().endswith("+PTX")
        base = tok[:-4] if want_ptx else tok
        m = re.fullmatch(r"(\d+)\.(\d+)([a-zA-Z]?)", base)
        if not m:
            raise SystemExit(f"Unsupported CUDA arch entry in TORCH_CUDA_ARCH_LIST: {tok!r}")
        major, minor, suffix = m.group(1), m.group(2), m.group(3)
        cc_num = f"{major}{minor}{suffix}"
        cc_str = f"{major}.{minor}{suffix}"
        if cc_str not in sm_arches:
            sm_arches.append(cc_str)
        flag_sm = f"-gencode=arch=compute_{cc_num},code=sm_{cc_num}"
        if flag_sm not in seen:
            seen.add(flag_sm)
            gencodes.append(flag_sm)
        if want_ptx:
            if cc_str not in ptx_arches:
                ptx_arches.append(cc_str)
            flag_ptx = f"-gencode=arch=compute_{cc_num},code=compute_{cc_num}"
            if flag_ptx not in seen:
                seen.add(flag_ptx)
                gencodes.append(flag_ptx)
    if not gencodes:
        raise SystemExit("Empty TORCH_CUDA_ARCH_LIST")
    return gencodes, sm_arches, ptx_arches


def get_extensions(site: Path):
    qwen4 = site / "vllm/models/qwen4_exp/nvidia"
    layers = site / "vllm/model_executor/layers"
    router = layers / "fused_moe/router"
    experts = layers / "fused_moe/experts"
    gdn = layers / "mamba/gdn"
    return (
        ("qwen4_sm75_gdn", "gdn_checkpoints.cu", site, True, ["-DQWEN4_SM75_GDN_COLS=1"]),
        ("qwen4_sm75_qsa_wmma", "qsa_sm75_wmma.cu", qwen4, False, []),
        ("qwen4_sm75_qsa_paged", "qsa_sm75_paged.cu", qwen4 / "ops", True, []),
        ("qwen4_sm75_qsa_indexer", "qsa_sm75_indexer.cu", qwen4 / "ops", True, ["-lineinfo"]),
        ("qwen4_sm75_dcp_direct_fp32", "dcp_direct_a2a_fp32.cu", qwen4, False, []),
        # Strictly exact IEEE-754 (ZERO --use_fast_math) H-vLLM opt5 multi-arch kernels
        ("nf12_sm75_ext", "nf12_sm75.cu", layers, True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("sm75_hc_fused_ext", "sm75_hc_fused.cu", qwen4, True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("sm75_ipc_ops_ext", "sm75_ipc_ops.cu", qwen4, True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("sm75_nvfp4_moe_ext", "sm75_nvfp4_moe.cu", experts, True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("sm75_gdn_decode_ext", "sm75_gdn_decode.cu", gdn, True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("sm75_exact_lmhead_ext", "sm75_exact_lmhead.cu", layers, True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("sm75_draft_quant_ext", "sm75_draft_quant.cu", layers, True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("sm75_qsa_topk_ext", "sm75_qsa_topk.cu", qwen4 / "ops", True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("sm75_async_ple_ext", "sm75_async_ple.cu", qwen4, True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("sm75_moe_ops_ext", "sm75_moe_ops.cu", router, True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("hvllm_qsa_attn_ext", "hvllm_qsa_attn.cu", qwen4 / "ops", True, ["--expt-relaxed-constexpr", "-lineinfo"]),
    )


def build_one(source: Path, entry, gencodes: list[str]) -> None:
    from torch.utils.cpp_extension import load

    name, filename, target, python_module, defines = entry
    common_inc = source / "common"
    cuda_cflags = ["-O3", *gencodes, *defines]
    if common_inc.is_dir():
        cuda_cflags.append(f"-I{common_inc}")
    cuda_cflags.append(f"-I{source}")
    assert "--use_fast_math" not in cuda_cflags, "Strictly forbidden: --use_fast_math"

    t0 = time.monotonic()
    print(f"[build-sm75] Compiling {name} ({filename}, {gencodes})...", flush=True)
    with tempfile.TemporaryDirectory(prefix=name) as build_dir:
        load(
            name=name,
            sources=[str(source / filename)],
            build_directory=build_dir,
            extra_cuda_cflags=cuda_cflags,
            extra_cflags=["-O3"],
            is_python_module=python_module,
        )
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(build_dir) / f"{name}.so", target)
    print(f"[build-sm75] Built {name} in {time.monotonic() - t0:.1f}s -> {target}", flush=True)


def write_build_meta(site: Path, sm_arches: list[str], ptx_arches: list[str]) -> None:
    hvllm_dir = site / "vllm/hvllm"
    hvllm_dir.mkdir(parents=True, exist_ok=True)
    meta = {"arches": sm_arches, "ptx_arches": ptx_arches, "fast_math": False}
    meta_path = hvllm_dir / "_build_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[build-sm75] Wrote {meta_path}: {meta}", flush=True)


def main() -> None:
    source = Path(__file__).parent.resolve()
    arch_raw = os.environ.get("TORCH_CUDA_ARCH_LIST", "7.5;8.6;8.9")
    gencodes, sm_arches, ptx_arches = parse_arch_list(arch_raw)

    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        site = Path(sys.argv[2])
        target_name = sys.argv[3]
        ext_map = {item[0]: item for item in get_extensions(site)}
        build_one(source, ext_map[target_name], gencodes)
        return

    site = Path(sys.argv[1])
    selected = set(sys.argv[2:])
    extensions = get_extensions(site)
    known = {item[0] for item in extensions}
    unknown = selected - known
    if unknown:
        raise SystemExit(f"Unknown extension target(s): {sorted(unknown)}")

    todo = [item for item in extensions if not selected or item[0] in selected]
    max_jobs = max(1, int(os.environ.get("MAX_JOBS", "4") or "4"))
    workers = min(len(todo), max_jobs)
    if workers <= 1:
        for entry in todo:
            build_one(source, entry, gencodes)
    else:
        env = os.environ.copy()
        env["MAX_JOBS"] = "1"
        env["TORCH_CUDA_ARCH_LIST"] = arch_raw
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    subprocess.run,
                    [sys.executable, str(Path(__file__).resolve()), "--worker", str(site), entry[0]],
                    check=True,
                    env=env,
                )
                for entry in todo
            ]
            for fut in futs:
                fut.result()

    write_build_meta(site, sm_arches, ptx_arches)


if __name__ == "__main__":
    main()
