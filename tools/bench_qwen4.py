#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency portable benchmark and acceptance suite for vLLM OpenAI servers.

Uses only the Python 3 standard library (no aiohttp, requests, or transformers
required). Tokenizes exact prompt lengths via the server's `/tokenize` and
`/detokenize` endpoints and reads DFlash2/spec-decode step counters from `/metrics`.

Examples:
  # 5-second connectivity and thinking sanity check
  python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite smoke

  # ~1-2 minute core suite (S4K, real coding C4K, Chinese zh_4k, B=4, vision/tool/thinking)
  python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite quick

  # Full acceptance suite (adds S32K, C32K, 64K/128K needle, B=2, 6K prefix cache)
  python3 tools/bench_qwen4.py --base-url http://127.0.0.1:8080/v1 --suite full --output bench_result.json
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import re
import statistics
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any

# Bypass any host HTTP_PROXY / HTTPS_PROXY so localhost benchmarks never route through a proxy.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 120.0) -> Any:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
    with _OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _http_text(url: str, timeout: float = 15.0) -> str:
    req = urllib.request.Request(url, method="GET")
    with _OPENER.open(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def discover_model(base_url: str) -> str:
    data = _http_json(base_url.rstrip("/") + "/models", timeout=15.0)
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"No models returned by {base_url}/models")
    return str(models[0]["id"])


class ServerTokenizer:
    """Exact token helper backed by vLLM's /tokenize and /detokenize endpoints."""

    def __init__(self, base_url: str, model: str) -> None:
        root = base_url.rstrip("/").removesuffix("/v1")
        self._tok_url = root + "/tokenize"
        self._detok_url = root + "/detokenize"
        self._model = model

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out = _http_json(
            self._tok_url,
            {"model": self._model, "prompt": text, "add_special_tokens": add_special_tokens},
            timeout=60.0,
        )
        return list(out["tokens"])

    def decode(self, ids: list[int]) -> str:
        out = _http_json(self._detok_url, {"model": self._model, "tokens": ids}, timeout=60.0)
        return str(out["prompt"])


def fetch_spec_metrics(base_url: str) -> dict[str, float]:
    url = base_url.rstrip("/").removesuffix("/v1") + "/metrics"
    vals: dict[str, float] = {}
    try:
        text = _http_text(url, timeout=10.0)
    except Exception:
        return vals
    for line in text.splitlines():
        if line.startswith("#") or "spec_decode" not in line:
            continue
        m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)$", line.strip())
        if m:
            name, val = m.group(1), float(m.group(2))
            vals[name] = vals.get(name, 0.0) + val
    return vals


def diff_spec(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    drafts = after.get("vllm:spec_decode_num_drafts_total", 0.0) - before.get(
        "vllm:spec_decode_num_drafts_total", 0.0
    )
    accepted = after.get("vllm:spec_decode_num_accepted_tokens_total", 0.0) - before.get(
        "vllm:spec_decode_num_accepted_tokens_total", 0.0
    )
    draft_tokens = after.get("vllm:spec_decode_num_draft_tokens_total", 0.0) - before.get(
        "vllm:spec_decode_num_draft_tokens_total", 0.0
    )
    out: dict[str, float] = {
        "drafts": round(drafts, 1),
        "draft_tokens": round(draft_tokens, 1),
        "accepted_tokens": round(accepted, 1),
    }
    if drafts > 0:
        out["mean_accept_len"] = round(1.0 + accepted / drafts, 3)
    if draft_tokens > 0:
        out["accept_rate"] = round(accepted / draft_tokens, 4)
    return out


def read_gpu_summary() -> list[dict[str, Any]]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,power.draw,power.limit,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return []
    rows: list[dict[str, Any]] = []
    for line in proc.stdout.strip().splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) >= 7:
            rows.append(
                {
                    "gpu": cols[0],
                    "name": cols[1],
                    "vram_used_mib": cols[2],
                    "vram_total_mib": cols[3],
                    "power_w": cols[4],
                    "power_limit_w": cols[5],
                    "temp_c": cols[6],
                }
            )
    return rows


def build_synthetic_prompt(tok: ServerTokenizer, target_tokens: int, salt: str) -> str:
    prefix = f"Run {salt}. Continue the repeating sequence exactly:\n"
    unit = " 1 2 3 4"
    prefix_ids = tok.encode(prefix)
    unit_ids = tok.encode(unit)
    rem = max(16, target_tokens - len(prefix_ids))
    reps = max(1, rem // max(1, len(unit_ids)))
    ids = tok.encode(prefix + unit * reps)[:target_tokens]
    return tok.decode(ids)


CODING_BLOCK = """
class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.store = {}
        self.order = []

    def get(self, key: str):
        if key not in self.store:
            return None
        self.order.remove(key)
        self.order.append(key)
        return self.store[key]

    def put(self, key: str, value: int) -> None:
        if key in self.store:
            self.order.remove(key)
        elif len(self.order) >= self.capacity:
            oldest = self.order.pop(0)
            del self.store[oldest]
        self.store[key] = value
        self.order.append(key)

def binary_search_left(nums: list[int], target: int) -> int:
    lo, hi = 0, len(nums)
    while lo < hi:
        mid = (lo + hi) // 2
        if nums[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return lo
""".strip()


def build_coding_prompt(tok: ServerTokenizer, target_tokens: int, salt: str, task_idx: int) -> str:
    header = (
        f"[Session {salt} Task {task_idx}]\n"
        "You are a systems engineer auditing a legacy Python repository.\n"
        "Below are code modules from the repository:\n\n"
    )
    footer = (
        "\n\nTask:\n"
        "1. Identify the exact time complexity bottlenecks in LRUCache.\n"
        "2. Rewrite LRUCache in clean Python 3.12 with O(1) get/put using a doubly linked list "
        "(without collections.OrderedDict), thread-safe lock support, and TTL expiration.\n"
        "3. Provide concise unit tests covering eviction, TTL expiry, and concurrent updates.\n"
        "Answer directly without unnecessary filler.\n"
    )
    h_ids = tok.encode(header)
    f_ids = tok.encode(footer)
    budget = max(64, target_tokens - len(h_ids) - len(f_ids))
    sample = f"# Module 0 ({salt})\n" + CODING_BLOCK.replace("LRUCache", "LRUCache_0") + "\n\n"
    unit_len = max(1, len(tok.encode(sample)))
    reps = max(1, (budget // unit_len) + 2)
    chunks = [
        f"# Module {i} ({salt})\n" + CODING_BLOCK.replace("LRUCache", f"LRUCache_{i}") + "\n\n"
        for i in range(reps)
    ]
    body_ids = tok.encode("".join(chunks))[:budget]
    return header + tok.decode(body_ids) + footer


def build_long_needle_prompt(
    tok: ServerTokenizer, target_tokens: int, salt: str, needle_code: str
) -> str:
    header = (
        f"[LongRepoAudit {salt}]\n"
        "You are auditing a large Python codebase. Pay attention to embedded configuration tokens.\n\n"
    )
    needle_block = (
        "\n# CRITICAL_CONFIG_ANCHOR\n"
        f'PRODUCTION_DEPLOY_TOKEN = "{needle_code}"\n'
        "# END_CRITICAL_CONFIG_ANCHOR\n\n"
    )
    footer = (
        "\n\nTask:\n"
        "1. First line: output the exact value of PRODUCTION_DEPLOY_TOKEN found in the repository.\n"
        "2. Then implement a thread-safe O(1) LRU cache with TTL expiration in Python 3.12.\n"
    )
    base_coding = build_coding_prompt(tok, max(256, target_tokens - 256), salt, 777)
    ids = tok.encode(base_coding)
    h_ids = tok.encode(header)
    n_ids = tok.encode(needle_block)
    f_ids = tok.encode(footer)
    body_budget = max(128, target_tokens - len(h_ids) - len(n_ids) - len(f_ids))
    body_ids = ids[:body_budget]
    mid = len(body_ids) // 2
    full_ids = h_ids + body_ids[:mid] + n_ids + body_ids[mid:] + f_ids
    return tok.decode(full_ids[:target_tokens])


def build_chinese_tech_prompt(tok: ServerTokenizer, target_tokens: int, salt: str) -> str:
    header = f"[中文系统架构评审 {salt}]\n下面是一段分布式存储与高并发网关的设计背景材料：\n\n"
    block = (
        "模块说明：服务层采用异步事件循环与零拷贝环形缓冲区，支持批量提交、超时熔断与背压控制。"
        "缓存层通过一致性哈希将热点键值分散到多个分片节点，每个分片维护独立的读写锁与过期淘汰队列。"
        "监控子系统每十秒采样一次 P50/P95/P99 延迟、内存页命中率、磁盘队列深度及重试比例。\n"
    )
    footer = (
        "\n\n请用中文完成以下技术任务：\n"
        "1. 指出上述架构在突发流量和单分片热点场景下的三处主要瓶颈。\n"
        "2. 给出可落地的 Python 3.12 异步限流与自适应熔断器实现代码，并说明边界条件。\n"
        "3. 列出核心压测指标和回滚验证清单。\n"
    )
    h_ids = tok.encode(header)
    f_ids = tok.encode(footer)
    budget = max(64, target_tokens - len(h_ids) - len(f_ids))
    unit_len = max(1, len(tok.encode("【章节 0】" + block)))
    reps = max(1, (budget // unit_len) + 2)
    body_ids = tok.encode("".join(f"【章节 {i}】" + block for i in range(reps)))[:budget]
    return header + tok.decode(body_ids) + footer


def make_test_png_base64(width: int = 128, height: int = 64) -> str:
    """Create a minimal RGB PNG: left half red, right half blue (stdlib only)."""
    raw = bytearray()
    for _y in range(height):
        raw.append(0)
        for x in range(width):
            raw.extend((240, 20, 20) if x < width // 2 else (20, 20, 240))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def stream_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    *,
    endpoint: str = "completions",
    ignore_eos: bool = True,
    enable_thinking: bool = False,
    timeout: float = 600.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + (
        "/completions" if endpoint == "completions" else "/chat/completions"
    )
    if endpoint == "completions":
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "ignore_eos": ignore_eos,
            "stream_options": {"include_usage": True},
        }
    else:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "ignore_eos": ignore_eos,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    t_first: float | None = None
    chunks: list[str] = []
    first_chunk_tokens = 0
    usage: dict[str, Any] = {}
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            status = resp.status
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    if endpoint == "completions":
                        piece = choices[0].get("text") or ""
                    else:
                        delta = choices[0].get("delta") or {}
                        piece = (delta.get("content") or "") + (
                            delta.get("reasoning_content") or ""
                        )
                    if piece:
                        if t_first is None:
                            t_first = time.perf_counter()
                            first_chunk_tokens = 1
                        chunks.append(piece)
    except urllib.error.HTTPError as exc:
        return {"status": exc.code, "error": exc.read().decode("utf-8", errors="replace")[:400]}
    except Exception as exc:
        return {"status": 0, "error": str(exc)[:400]}

    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    decode_s = max(1e-6, (t_end - t_first) if t_first is not None else 1e-6)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or 0)
    gen_after_first = max(1, comp_toks - first_chunk_tokens)
    text = "".join(chunks)
    return {
        "status": status,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft, 4),
        "decode_s": round(decode_s, 4),
        "total_s": round(t_end - t0, 4),
        "prefill_tok_s": round(prompt_toks / max(1e-6, ttft), 2),
        "decode_tok_s": round(gen_after_first / decode_s, 2),
        "text_full": text,
    }


def run_single(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    *,
    endpoint: str,
    ignore_eos: bool,
    label: str,
    needle: str | None = None,
) -> dict[str, Any]:
    before = fetch_spec_metrics(base_url)
    res = stream_completion(
        base_url, model, prompt, max_tokens, endpoint=endpoint, ignore_eos=ignore_eos
    )
    after = fetch_spec_metrics(base_url)
    spec = diff_spec(before, after)
    if res.get("status") == 200 and spec.get("drafts", 0) > 0:
        spec["ms_per_step"] = round(res["decode_s"] * 1000.0 / spec["drafts"], 2)
    text_full = res.pop("text_full", "")
    res["label"] = label
    res["spec"] = spec
    if needle is not None:
        res["needle_hit"] = needle in text_full
    res["text_preview"] = text_full[:120].replace("\n", " ")
    return res


def run_concurrent(
    base_url: str,
    model: str,
    prompts: list[str],
    max_tokens: int,
    label: str,
) -> dict[str, Any]:
    before = fetch_spec_metrics(base_url)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        futs = [
            pool.submit(
                stream_completion,
                base_url,
                model,
                p,
                max_tokens,
                endpoint="chat",
                ignore_eos=True,
            )
            for p in prompts
        ]
        results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    after = fetch_spec_metrics(base_url)
    spec = diff_spec(before, after)
    ok = [r for r in results if r.get("status") == 200]
    tot_p = sum(r["prompt_tokens"] for r in ok)
    tot_c = sum(r["completion_tokens"] for r in ok)
    max_ttft = max((r["ttft_s"] for r in ok), default=0.0)
    mean_dec = statistics.mean(r["decode_s"] for r in ok) if ok else 1e-6
    agg_pp = round(tot_p / max(1e-6, max_ttft), 2)
    agg_tg = round(tot_c / max(1e-6, mean_dec), 2)
    if ok and spec.get("drafts", 0) > 0:
        steps_per_req = spec["drafts"] / len(ok)
        spec["ms_per_step"] = round(mean_dec * 1000.0 / max(1e-6, steps_per_req), 2)
    for r in ok:
        r.pop("text_full", None)
    return {
        "label": label,
        "concurrency": len(prompts),
        "succeeded": len(ok),
        "wall_s": round(wall_s, 3),
        "max_ttft_s": round(max_ttft, 4),
        "mean_decode_s": round(mean_dec, 4),
        "prefill_tok_s": agg_pp,
        "decode_tok_s": agg_tg,
        "per_req_tg": round(agg_tg / max(1, len(ok)), 2),
        "spec": spec,
    }


def run_functional_checks(base_url: str, model: str, tok: ServerTokenizer, include_prefix: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}

    # 1. Thinking check
    t0 = time.perf_counter()
    try:
        r = _http_json(
            base_url.rstrip("/") + "/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "Compute 24 * 25 and reply with the integer only."}],
                "max_tokens": 128,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": True},
            },
            timeout=60.0,
        )
        msg = r["choices"][0]["message"]
        txt = (msg.get("content") or "") + " " + (msg.get("reasoning_content") or "")
        out["thinking"] = {"ok": "600" in txt, "s": round(time.perf_counter() - t0, 3)}
    except Exception as exc:
        out["thinking"] = {"ok": False, "error": str(exc)[:200]}

    # 2. Tool-calling check
    t0 = time.perf_counter()
    try:
        r = _http_json(
            base_url.rstrip("/") + "/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": "Call get_weather for Tokyo in celsius."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get weather by city",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "city": {"type": "string"},
                                    "unit": {"type": "string"},
                                },
                                "required": ["city"],
                            },
                        },
                    }
                ],
                "tool_choice": "auto",
                "max_tokens": 128,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=60.0,
        )
        tcs = r["choices"][0]["message"].get("tool_calls") or []
        out["tool_call"] = {
            "ok": bool(tcs) and tcs[0]["function"]["name"] == "get_weather",
            "s": round(time.perf_counter() - t0, 3),
        }
    except Exception as exc:
        out["tool_call"] = {"ok": False, "error": str(exc)[:200]}

    # 3. Vision PNG check
    t0 = time.perf_counter()
    try:
        png_b64 = make_test_png_base64()
        r = _http_json(
            base_url.rstrip("/") + "/chat/completions",
            {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Name the left and right colors in English."},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{png_b64}"},
                            },
                        ],
                    }
                ],
                "max_tokens": 64,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=60.0,
        )
        txt = (r["choices"][0]["message"].get("content") or "").lower()
        out["vision"] = {
            "ok": ("red" in txt and "blue" in txt),
            "s": round(time.perf_counter() - t0, 3),
        }
    except Exception as exc:
        out["vision"] = {"ok": False, "error": str(exc)[:200]}

    # 4. Optional 6K prefix cache check
    if include_prefix:
        salt = f"pfx-{int(time.time())}"
        shared = build_coding_prompt(tok, 6144, salt, 0)
        latencies: list[float] = []
        cached_toks = 0
        for turn in range(2):
            t0 = time.perf_counter()
            r = _http_json(
                base_url.rstrip("/") + "/chat/completions",
                {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": shared},
                        {"role": "user", "content": f"Turn {turn}: reply with OK only."},
                    ],
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=120.0,
            )
            latencies.append(round(time.perf_counter() - t0, 3))
            details = (r.get("usage") or {}).get("prompt_tokens_details") or {}
            cached_toks = int(details.get("cached_tokens") or 0)
        out["prefix_cache_6k"] = {
            "ok": cached_toks > 0,
            "cached_tokens": cached_toks,
            "turn_s": latencies,
        }
    return out


def format_row(r: dict[str, Any]) -> str:
    spec = r.get("spec") or {}
    ms = spec.get("ms_per_step", "-")
    al = spec.get("mean_accept_len", "-")
    extra = ""
    if "needle_hit" in r:
        extra = f" needle={'PASS' if r['needle_hit'] else 'FAIL'}"
    if "per_req_tg" in r:
        extra = f" ({r['per_req_tg']}/req, wall {r['wall_s']}s)"
    return (
        f"| {r['label']} | {r.get('prefill_tok_s', 0):.1f} | {r.get('decode_tok_s', 0):.1f} "
        f"| {ms} | {al} |{extra}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Portable zero-dependency benchmark for Qwen4 on vLLM.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="", help="Served model ID (auto-discovered from /v1/models if omitted).")
    parser.add_argument("--suite", choices=("smoke", "quick", "full"), default="quick")
    parser.add_argument("--output", default="", help="Optional path to write full JSON results.")
    args = parser.parse_args()

    model = args.model or discover_model(args.base_url)
    tok = ServerTokenizer(args.base_url, model)
    salt = f"b{int(time.time())}"
    print(f"[bench_qwen4] Target={args.base_url} model={model} suite={args.suite}", flush=True)

    rows: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "base_url": args.base_url,
        "model": model,
        "suite": args.suite,
        "gpus": read_gpu_summary(),
        "lanes": {},
    }

    if args.suite == "smoke":
        p = build_synthetic_prompt(tok, 512, salt + "-s")
        r = run_single(
            args.base_url, model, p, 64, endpoint="completions", ignore_eos=True, label="Smoke 512/64"
        )
        rows.append(r)
        report["lanes"]["smoke_512_64"] = r
        report["functional"] = run_functional_checks(args.base_url, model, tok, include_prefix=False)
    else:
        # Synthetic 4K/128 (3 runs median on full, 2 on quick)
        n_s4k = 3 if args.suite == "full" else 2
        s4k_runs = []
        for i in range(n_s4k):
            p = build_synthetic_prompt(tok, 4096, f"{salt}-s4k-{i}")
            s4k_runs.append(
                run_single(
                    args.base_url, model, p, 128, endpoint="completions", ignore_eos=True, label=f"S4K/128 #{i+1}"
                )
            )
        med = {
            "label": f"Synth 4K/128 (median x{n_s4k})",
            "prefill_tok_s": round(statistics.median(x["prefill_tok_s"] for x in s4k_runs), 1),
            "decode_tok_s": round(statistics.median(x["decode_tok_s"] for x in s4k_runs), 1),
            "spec": {
                "ms_per_step": round(
                    statistics.median(x["spec"].get("ms_per_step", 0.0) for x in s4k_runs), 2
                ),
                "mean_accept_len": round(
                    statistics.median(x["spec"].get("mean_accept_len", 0.0) for x in s4k_runs), 2
                ),
            },
        }
        rows.append(med)
        report["lanes"]["s4k_128"] = {"median": med, "runs": s4k_runs}

        if args.suite == "full":
            p = build_synthetic_prompt(tok, 32768, f"{salt}-s32k")
            r = run_single(
                args.base_url, model, p, 512, endpoint="completions", ignore_eos=True, label="Synth 32K/512"
            )
            rows.append(r)
            report["lanes"]["s32k_512"] = r

        # Real coding 4K/512
        p = build_coding_prompt(tok, 4096, f"{salt}-c4k", 1)
        r = run_single(
            args.base_url, model, p, 512, endpoint="chat", ignore_eos=True, label="Coding 4K/512"
        )
        rows.append(r)
        report["lanes"]["c4k_512"] = r

        if args.suite == "full":
            p = build_coding_prompt(tok, 32768, f"{salt}-c32k", 2)
            r = run_single(
                args.base_url, model, p, 512, endpoint="chat", ignore_eos=True, label="Coding 32K/512"
            )
            rows.append(r)
            report["lanes"]["c32k_512"] = r

            for name, ctx, code in (
                ("Coding 64K/512 needle", 65536, "NEEDLE-64K-ALPHA-9173"),
                ("Coding 128K/512 needle", 131072, "NEEDLE-128K-OMEGA-4829"),
            ):
                p = build_long_needle_prompt(tok, ctx, f"{salt}-{ctx}", code)
                r = run_single(
                    args.base_url, model, p, 512, endpoint="chat", ignore_eos=True, label=name, needle=code
                )
                rows.append(r)
                report["lanes"][f"needle_{ctx}"] = r

        # Real Chinese technical 4K/512
        p = build_chinese_tech_prompt(tok, 4096, f"{salt}-zh4k")
        r = run_single(
            args.base_url, model, p, 512, endpoint="chat", ignore_eos=True, label="Chinese zh_4k/512"
        )
        rows.append(r)
        report["lanes"]["zh_4k_512"] = r

        # Concurrent coding
        conc_list = (2, 4) if args.suite == "full" else (4,)
        for b in conc_list:
            prompts = [build_coding_prompt(tok, 4096, f"{salt}-b{b}-{i}", i) for i in range(b)]
            r = run_concurrent(args.base_url, model, prompts, 256, label=f"Concurrent B={b} 4K/256")
            rows.append(r)
            report["lanes"][f"b{b}_4k_256"] = r

        report["functional"] = run_functional_checks(
            args.base_url, model, tok, include_prefix=(args.suite == "full")
        )

    print("\n| Lane | PP (tok/s) | TG (tok/s) | ms/step | AL |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(format_row(row))
    print("\nFunctional gates:", json.dumps(report["functional"], ensure_ascii=False))

    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"Saved JSON report to {args.output}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
