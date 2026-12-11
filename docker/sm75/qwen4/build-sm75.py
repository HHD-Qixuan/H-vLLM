# SPDX-License-Identifier: Apache-2.0
"""Build the Qwen4 extensions against the runtime's CUDA and Torch.

Usage:
  python3 build-sm75.py <site_packages_dir> [ext_name ...]
When extension names are omitted, all SM75 Qwen4 extensions are built.
Independent CUDA extensions are built in parallel (bounded by MAX_JOBS).
"""
import concurrent.futures
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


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
        # Strictly exact IEEE-754 (ZERO --use_fast_math) SM75 extreme-opt4 kernels
        ("nf12_sm75_ext", "nf12_sm75.cu", layers, True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("sm75_hc_fused_ext", "sm75_hc_fused.cu", qwen4, True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("sm75_ipc_ops_ext", "sm75_ipc_ops.cu", qwen4, True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("sm75_nvfp4_moe_ext", "sm75_nvfp4_moe.cu", experts, True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("sm75_gdn_decode_ext", "sm75_gdn_decode.cu", gdn, True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("sm75_exact_lmhead_ext", "sm75_exact_lmhead.cu", layers, True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("sm75_qsa_topk_ext", "sm75_qsa_topk.cu", qwen4 / "ops", True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("sm75_async_ple_ext", "sm75_async_ple.cu", qwen4, True, ["--expt-relaxed-constexpr", "-lineinfo"]),
        ("sm75_moe_ops_ext", "sm75_moe_ops.cu", router, True, ["--expt-relaxed-constexpr", "-lineinfo"]),
    )


def build_one(source: Path, entry) -> None:
    from torch.utils.cpp_extension import load

    name, filename, target, python_module, defines = entry
    t0 = time.monotonic()
    print(f"[build-sm75] Compiling {name} ({filename})...", flush=True)
    with tempfile.TemporaryDirectory(prefix=name) as build_dir:
        load(
            name=name,
            sources=[str(source / filename)],
            build_directory=build_dir,
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_75,code=sm_75", *defines],
            extra_cflags=["-O3"],
            is_python_module=python_module,
        )
        shutil.copy2(Path(build_dir) / f"{name}.so", target)
    print(f"[build-sm75] Built {name} in {time.monotonic() - t0:.1f}s -> {target}", flush=True)


def main() -> None:
    source = Path(__file__).parent
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        site = Path(sys.argv[2])
        target_name = sys.argv[3]
        ext_map = {item[0]: item for item in get_extensions(site)}
        build_one(source, ext_map[target_name])
        return

    site = Path(sys.argv[1])
    selected = set(sys.argv[2:])
    extensions = get_extensions(site)
    known = {item[0] for item in extensions}
    unknown = selected - known
    if unknown:
        raise SystemExit(f"Unknown extension target(s): {sorted(unknown)}")

    todo = [item for item in extensions if not selected or item[0] in selected]
    max_jobs = max(1, int(os.environ.get("MAX_JOBS", "2") or "2"))
    workers = min(len(todo), max_jobs)
    if workers <= 1:
        for entry in todo:
            build_one(source, entry)
        return

    env = os.environ.copy()
    env["MAX_JOBS"] = "1"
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


if __name__ == "__main__":
    main()
