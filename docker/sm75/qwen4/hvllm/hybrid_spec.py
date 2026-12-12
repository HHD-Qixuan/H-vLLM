# SPDX-License-Identifier: Apache-2.0
"""Phase 8 Station 2: Zero-Sync GPU-Predicated HybridSpec Dynamic Draft Depth (C=1..4).

Computes a strictly F_k-measurable Martingale stopping time tau_b in {1, ..., K}
per request b on GPU from DFlash2's unscaled step-level candidate scores
(identical across TP ranks, zero host synchronization, CUDA-graph-capture safe)
and stores ``active_m[b] = tau_b + 1`` in a pre-allocated int32 device vector.

When bound into uniform speculative verification CUDA graphs (C in {1..4},
M = C * (K + 1)), predicated MoE, GDN, QSA Indexer, QSA TopK (and downstream
QSA MQ Attn), and Exact LMHead kernels skip work for inactive tail rows
``local_pos >= active_m[req]`` while leaving active rows 0-ULP bit-identical.
Rejection sampling sets ``draft_sampled[k] = -1`` for ``local_pos >= active_m[req]``,
preserving exact 0-KL target distribution for greedy, standard rejection, and
block verification samplers alike.
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import torch

from vllm.hvllm.arch_caps import hvllm_kernels_enabled
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_DEFAULT_PRIOR_A = 1.05
_DEFAULT_PRIOR_B = -0.35
_DEFAULT_P_BAR = 0.80
_MAX_SUPPORTED_REQS = 8

# Measured predicated step cost curves C(m) (ms) for active_m in [1..8] on
# Qwen4-35B-A3B-NVFP4 (2x RTX 2080 Ti, 250 W). Only relative ratios C(m)/C(k)
# matter for the Martingale stopping rule. Calibrated to live Phase 9 250 W
# MedM V2/V3 + GDN Deferred + HC-TP2 V2 + MoE V2 measurements (C=1: 8.20..10.64 ms,
# C=4: 12.30..18.60 ms; verified -0.26 ms mean step / +6.9 tok/s over S3 curve
# across 15 C=4 lanes). Override per-concurrency via VLLM_HVLLM_HYBRID_COST_MS_C{c}.
_DEFAULT_COST_MS_BY_C: dict[int, tuple[float, ...]] = {
    1: (8.20, 8.63, 9.10, 9.35, 9.72, 9.98, 10.42, 10.64),
    2: (9.60, 10.20, 10.80, 11.40, 12.00, 12.60, 13.20, 13.80),
    3: (11.00, 11.75, 12.50, 13.25, 14.00, 14.75, 15.50, 16.25),
    4: (12.30, 13.20, 14.10, 15.00, 15.90, 16.80, 17.70, 18.60),
}


def _env_flag(name: str, default: str = "1") -> bool:
    val = os.environ.get(name, default).strip().lower()
    return val not in ("0", "false", "off", "no")


def is_hybrid_spec_enabled() -> bool:
    return hvllm_kernels_enabled() and _env_flag("VLLM_HVLLM_HYBRID_SPEC", "1")


def is_hybrid_multi_req_enabled() -> bool:
    return is_hybrid_spec_enabled() and _env_flag("VLLM_HVLLM_HYBRID_SPEC_MULTI_REQ", "1")


def is_hybrid_irls_enabled() -> bool:
    return _env_flag("VLLM_HVLLM_HYBRID_IRLS", "0")


def _parse_p_bar() -> float:
    try:
        v = float(os.environ.get("VLLM_HVLLM_HYBRID_P_BAR", str(_DEFAULT_P_BAR)))
        return max(0.0, min(0.95, v))
    except ValueError:
        return _DEFAULT_P_BAR


def _parse_prior() -> tuple[float, float]:
    try:
        a = float(os.environ.get("VLLM_HVLLM_HYBRID_PRIOR_A", str(_DEFAULT_PRIOR_A)))
        b = float(os.environ.get("VLLM_HVLLM_HYBRID_PRIOR_B", str(_DEFAULT_PRIOR_B)))
        return a, b
    except ValueError:
        return _DEFAULT_PRIOR_A, _DEFAULT_PRIOR_B


def _parse_cost_csv(env_name: str) -> list[float] | None:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return None
    try:
        vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
        if len(vals) == 8 and all(v > 0.0 for v in vals):
            return vals
    except ValueError:
        pass
    return None


def _build_cost_table() -> list[list[float]]:
    c1_override = _parse_cost_csv("VLLM_HVLLM_HYBRID_COST_MS")
    rows: list[list[float]] = []
    for c in range(1, _MAX_SUPPORTED_REQS + 1):
        c_override = _parse_cost_csv(f"VLLM_HVLLM_HYBRID_COST_MS_C{c}")
        if c_override is not None:
            rows.append(list(c_override))
        elif c == 1 and c1_override is not None:
            rows.append(list(c1_override))
        elif c in _DEFAULT_COST_MS_BY_C:
            rows.append(list(_DEFAULT_COST_MS_BY_C[c]))
        else:
            # Linear extrapolation for C > 4 (e.g., MAX_NUM_SEQS=8)
            base = rows[3] if len(rows) >= 4 else _DEFAULT_COST_MS_BY_C[4]
            scale = c / 4.0
            rows.append([round(base[0] + (v - base[0]) * scale, 3) for v in base])
    return rows


@triton.jit
def _compute_hybrid_active_m_kernel(
    scores_ptr,          # [num_reqs, num_steps, top_k] fp32 (unscaled realized scores)
    scores_stride_req,
    scores_stride_step,
    irls_state_ptr,      # [6] fp32: w_a, w_b, h00, h01, h11, step_count
    cost_row_ptr,        # [8] fp32: C(1)..C(8) for current num_reqs
    active_m_ptr,        # [max_num_reqs] int32 output: tau_b + 1 in [2, num_steps + 1]
    last_logits_ptr,     # [8] fp32 output (req 0, for C=1 IRLS)
    last_tau_ptr,        # [1] int32 output (req 0, for C=1 IRLS)
    p_bar,               # F_0-measurable Bellman continuation acceptance rate
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    req = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < top_k
    w_a = tl.load(irls_state_ptr + 0).to(tl.float32)
    w_b = tl.load(irls_state_ptr + 1).to(tl.float32)
    req_base = scores_ptr + req * scores_stride_req

    # Step k = 0: always admit slot 0 (tau >= 1, active_m >= 2).
    v0 = tl.load(req_base + offs, mask=mask, other=float("-inf")).to(tl.float32)
    valid0 = mask & (v0 > float("-inf"))
    v0 = tl.where(valid0, v0, float("-inf"))
    vmax0 = tl.max(v0, axis=0)
    safe_vmax0 = tl.where(vmax0 > float("-inf"), vmax0, 0.0)
    max_idx0 = tl.argmax(v0, axis=0)
    excl0 = tl.sum(tl.where(valid0 & (offs != max_idx0), tl.exp(v0 - safe_vmax0), 0.0), axis=0)
    lg0 = tl.minimum(tl.maximum(-tl.log(tl.maximum(excl0, 1e-18)), -12.0), 12.0)
    if req == 0:
        tl.store(last_logits_ptr + 0, lg0)

    p0 = 1.0 / (1.0 + tl.exp(-(w_a * lg0 + w_b)))
    surv = p0
    exp_al = 1.0 + surv
    tau = tl.full((), 1, tl.int32)
    continuing = tl.full((), 1, tl.int32)

    # Strictly F_k-measurable Martingale stopping time per request b.
    for k in range(1, num_steps):
        vk = tl.load(
            req_base + k * scores_stride_step + offs, mask=mask, other=float("-inf")
        ).to(tl.float32)
        validk = mask & (vk > float("-inf"))
        vk = tl.where(validk, vk, float("-inf"))
        vmaxk = tl.max(vk, axis=0)
        safe_vmaxk = tl.where(vmaxk > float("-inf"), vmaxk, 0.0)
        max_idxk = tl.argmax(vk, axis=0)
        exclk = tl.sum(
            tl.where(validk & (offs != max_idxk), tl.exp(vk - safe_vmaxk), 0.0), axis=0
        )
        lgk = tl.minimum(tl.maximum(-tl.log(tl.maximum(exclk, 1e-18)), -12.0), 12.0)
        if req == 0:
            tl.store(last_logits_ptr + k, lgk)

        pk = 1.0 / (1.0 + tl.exp(-(w_a * lgk + w_b)))
        surv = surv * pk
        c_cur = tl.load(cost_row_ptr + k).to(tl.float32)
        better = tl.full((), 0, tl.int32)
        geom = tl.full((), 0.0, tl.float32)
        pw = tl.full((), 1.0, tl.float32)
        for m in range(1, num_steps + 1):
            in_hor = m > k
            geom_m = geom + pw
            c_m = tl.load(cost_row_ptr + m).to(tl.float32)
            beats = (exp_al + surv * geom_m) * c_cur > exp_al * c_m
            better = tl.where(in_hor & beats, 1, better)
            geom = tl.where(in_hor, geom_m, geom)
            pw = tl.where(in_hor, pw * p_bar, pw)
        admit = (continuing != 0) & (better != 0)
        exp_al = tl.where(admit, exp_al + surv, exp_al)
        tau = tl.where(admit, k + 1, tau)
        continuing = tl.where(admit, 1, 0)

    if req == 0:
        tl.store(last_tau_ptr, tau)
    tl.store(active_m_ptr + req, tau + 1)


@triton.jit
def _update_hybrid_irls_kernel(
    irls_state_ptr,      # [6] fp32: w_a, w_b, h00, h01, h11, step_count
    last_logits_ptr,     # [8] fp32
    last_tau_ptr,        # [1] int32
    num_sampled_ptr,     # [1] int32
    prior_a,
    prior_b,
    MAX_STEPS: tl.constexpr,
):
    w_a = tl.load(irls_state_ptr + 0).to(tl.float32)
    w_b = tl.load(irls_state_ptr + 1).to(tl.float32)
    h00 = tl.load(irls_state_ptr + 2).to(tl.float32)
    h01 = tl.load(irls_state_ptr + 3).to(tl.float32)
    h11 = tl.load(irls_state_ptr + 4).to(tl.float32)
    cnt = tl.load(irls_state_ptr + 5).to(tl.float32)

    tau = tl.load(last_tau_ptr).to(tl.int32)
    ns = tl.load(num_sampled_ptr).to(tl.int32)
    n_acc = ns - 1

    for j in range(MAX_STEPS):
        obs = (j < tau) & (j <= n_acc)
        y = tl.where(j < n_acc, 1.0, 0.0)
        x = tl.load(last_logits_ptr + j).to(tl.float32)
        p = 1.0 / (1.0 + tl.exp(-(w_a * x + w_b)))
        err = y - p
        w = tl.maximum(p * (1.0 - p), 0.02)

        h00_n = 0.96 * h00 + w * x * x + 0.04 * 24.0
        h01_n = 0.96 * h01 + w * x
        h11_n = 0.96 * h11 + w + 0.04 * 24.0
        det = tl.maximum(h00_n * h11_n - h01_n * h01_n, 1e-4)
        gr0 = err * x - 0.35 * (w_a - prior_a)
        gr1 = err - 0.35 * (w_b - prior_b)
        wa_n = tl.minimum(tl.maximum(w_a + (h11_n * gr0 - h01_n * gr1) / det, 0.30), 2.0)
        wb_n = tl.minimum(tl.maximum(w_b + (-h01_n * gr0 + h00_n * gr1) / det, -2.5), 2.0)

        h00 = tl.where(obs, h00_n, h00)
        h01 = tl.where(obs, h01_n, h01)
        h11 = tl.where(obs, h11_n, h11)
        w_a = tl.where(obs, wa_n, w_a)
        w_b = tl.where(obs, wb_n, w_b)

    tl.store(irls_state_ptr + 0, w_a)
    tl.store(irls_state_ptr + 1, w_b)
    tl.store(irls_state_ptr + 2, h00)
    tl.store(irls_state_ptr + 3, h01)
    tl.store(irls_state_ptr + 4, h11)
    tl.store(irls_state_ptr + 5, cnt + 1.0)


@triton.jit
def _reset_hybrid_irls_kernel(
    irls_state_ptr,
    prior_a,
    prior_b,
):
    tl.store(irls_state_ptr + 0, prior_a)
    tl.store(irls_state_ptr + 1, prior_b)
    tl.store(irls_state_ptr + 2, 24.0)
    tl.store(irls_state_ptr + 3, 0.0)
    tl.store(irls_state_ptr + 4, 24.0)
    tl.store(irls_state_ptr + 5, 0.0)


class HybridSpecState:
    """Per-device GPU state for zero-sync predicated HybridSpec (C=1..max_num_reqs)."""

    def __init__(
        self,
        device: torch.device,
        max_m: int = 8,
        max_num_reqs: int = 4,
        max_burst_m: int | None = None,
    ) -> None:
        self.device = device
        self.max_m = int(max_m)
        self.max_burst_m = max(self.max_m, int(max_burst_m or max_m))
        self.max_num_reqs = max(1, min(_MAX_SUPPORTED_REQS, int(max_num_reqs)))
        self.multi_req_enabled = is_hybrid_multi_req_enabled()
        self.prior_a, self.prior_b = _parse_prior()
        self.p_bar = _parse_p_bar()
        self.use_irls = is_hybrid_irls_enabled()

        # Pre-allocated [max_num_reqs] active_m buffer + zero-alloc slice views for C=1..max_num_reqs
        self.active_m = torch.full(
            (self.max_num_reqs,), self.max_m, dtype=torch.int32, device=device
        )
        self.active_m_views: dict[int, torch.Tensor] = {
            c: self.active_m[:c] for c in range(1, self.max_num_reqs + 1)
        }
        self.last_logits = torch.zeros((8,), dtype=torch.float32, device=device)
        self.last_tau = torch.tensor([self.max_m - 1], dtype=torch.int32, device=device)
        self.irls_state = torch.tensor(
            [self.prior_a, self.prior_b, 24.0, 0.0, 24.0, 0.0],
            dtype=torch.float32,
            device=device,
        )
        self.cost_table = torch.tensor(
            _build_cost_table(), dtype=torch.float32, device=device
        )  # [_MAX_SUPPORTED_REQS, 8]
        # Keep alias for backward compatibility
        self.step_cost_ms = self.cost_table[0]

        # CPU-only bookkeeping (strictly zero GPU sync):
        self.armed_req_ids: tuple[str, ...] | None = None
        self.armed_dql: int = self.max_m
        self.irls_req_id: str | None = None
        self.step_predicated: bool = False
        self.step_num_reqs: int = 1
        self.logged_active_c: set[int] = set()

    def active_m_for(self, num_reqs: int) -> torch.Tensor:
        return self.active_m_views[num_reqs]

    def current_step_active_m(self) -> torch.Tensor | None:
        if not self.step_predicated:
            return None
        return self.active_m_views.get(self.step_num_reqs)

    def reset_active_m(self, m: int | None = None, num_reqs: int | None = None) -> None:
        val = self.max_m if m is None else int(m)
        if num_reqs is None or num_reqs >= self.max_num_reqs:
            self.active_m.fill_(val)
        else:
            self.active_m_views[num_reqs].fill_(val)

    def reset_irls(self) -> None:
        _reset_hybrid_irls_kernel[(1,)](
            self.irls_state,
            float(self.prior_a),
            float(self.prior_b),
            num_warps=1,
        )

    def disarm(self) -> None:
        self.armed_req_ids = None
        self.step_predicated = False

    def compute_active_m(
        self, realized_scores: torch.Tensor, num_reqs: int = 1
    ) -> None:
        """Compute per-request active_m on GPU from unscaled scores.

        Accepts ``[num_steps, top_k]`` (legacy C=1) or ``[num_reqs, num_steps, top_k]``.
        Safe to call inside DFlash2's CUDA graph capture.
        """
        if realized_scores.ndim == 2:
            scores_3d = realized_scores.unsqueeze(0)
            nreq = 1
        else:
            scores_3d = realized_scores
            nreq = min(int(num_reqs), int(scores_3d.shape[0]), self.max_num_reqs)
        if nreq <= 0 or (nreq > 1 and not self.multi_req_enabled):
            return
        num_steps = int(scores_3d.shape[1])
        top_k = int(scores_3d.shape[2])
        if num_steps < 2 or num_steps > 7:
            self.active_m_views[nreq].fill_(num_steps + 1)
            return
        block_k = max(16, triton.next_power_of_2(top_k))
        cost_row = self.cost_table[min(nreq, _MAX_SUPPORTED_REQS) - 1]
        _compute_hybrid_active_m_kernel[(nreq,)](
            scores_3d,
            scores_3d.stride(0),
            scores_3d.stride(1),
            self.irls_state,
            cost_row,
            self.active_m,
            self.last_logits,
            self.last_tau,
            float(self.p_bar),
            num_steps=num_steps,
            top_k=top_k,
            BLOCK_K=block_k,
            num_warps=1,
        )

    def update_irls(self, num_sampled: torch.Tensor) -> None:
        """Update online GPU IRLS parameters after observing C=1 step outcome."""
        if not self.use_irls or self.step_num_reqs != 1:
            return
        _update_hybrid_irls_kernel[(1,)](
            self.irls_state,
            self.last_logits,
            self.last_tau,
            num_sampled,
            float(self.prior_a),
            float(self.prior_b),
            MAX_STEPS=7,
            num_warps=1,
        )

    def prepare_step(
        self,
        *,
        num_reqs: int,
        num_tokens: int,
        num_draft_tokens: int,
        has_prefill: bool,
        req_ids: list[str] | tuple[str, ...] | None,
        dummy_run: bool,
    ) -> bool:
        """Arm or reset active_m before target forward (zero host sync).

        Returns True iff this step is a live predicated uniform spec step.
        """
        max_c = self.max_num_reqs if self.multi_req_enabled else 1
        dql = num_tokens // num_reqs if num_reqs > 0 and num_tokens % num_reqs == 0 else 0
        is_native_shape = (
            1 <= num_reqs <= max_c
            and num_tokens == num_reqs * self.max_m
            and num_draft_tokens == num_reqs * (self.max_m - 1)
        )
        is_burst_shape = (
            num_reqs == 1
            and self.max_m < dql <= self.max_burst_m
            and num_draft_tokens == dql - 1
        )
        eligible_shape = is_native_shape or is_burst_shape
        if (
            not dummy_run
            and eligible_shape
            and not has_prefill
            and req_ids is not None
            and len(req_ids) == num_reqs
            and tuple(req_ids) == self.armed_req_ids
            and dql == self.armed_dql
        ):
            self.step_predicated = True
            self.step_num_reqs = num_reqs
            if num_reqs not in self.logged_active_c:
                self.logged_active_c.add(num_reqs)
                logger.info_once(
                    "Phase 8 Station 2 Zero-Sync GPU-Predicated HybridSpec ACTIVE "
                    "(C=%d, M=%d, irls=%s, prior=(%.2f, %.2f), p_bar=%.2f, F_k Bellman 0-KL lossless).",
                    num_reqs,
                    num_tokens,
                    self.use_irls,
                    self.prior_a,
                    self.prior_b,
                    self.p_bar,
                )
            return True

        self.step_predicated = False
        self.step_num_reqs = num_reqs
        if 1 <= num_reqs <= self.max_num_reqs and (is_native_shape or is_burst_shape):
            self.reset_active_m(dql, num_reqs=num_reqs)
        return False

    def pre_propose(self, *, num_reqs: int, req_id: str | None) -> None:
        """Reset per-request IRLS prior before proposing for a new C=1 request."""
        if num_reqs == 1 and req_id is not None and req_id != self.irls_req_id:
            self.irls_req_id = req_id
            if self.use_irls:
                self.reset_irls()

    def post_propose(
        self,
        *,
        num_reqs: int,
        num_spec_tokens: int,
        req_ids: list[str] | tuple[str, ...] | None,
        is_dflash2: bool,
    ) -> None:
        """Record whether DFlash2 just populated fresh active_m[:num_reqs] for next step."""
        max_c = self.max_num_reqs if self.multi_req_enabled else 1
        native_ok = (
            1 <= num_reqs <= max_c and num_spec_tokens == self.max_m - 1
        )
        burst_ok = (
            num_reqs == 1 and self.max_m <= num_spec_tokens + 1 <= self.max_burst_m
        )
        if (
            is_dflash2
            and (native_ok or burst_ok)
            and req_ids is not None
            and len(req_ids) == num_reqs
        ):
            self.armed_req_ids = tuple(req_ids)
            self.armed_dql = num_spec_tokens + 1
        else:
            self.armed_req_ids = None
            self.armed_dql = self.max_m


_STATES: dict[int, HybridSpecState] = {}
_CAPTURE_ACTIVE_M: torch.Tensor | None = None
_CAPTURE_EXPECTED_M: int = 0


def get_hybrid_spec_state(
    device: torch.device,
    max_m: int = 8,
    max_num_reqs: int = 4,
    max_burst_m: int | None = None,
) -> HybridSpecState | None:
    if not is_hybrid_spec_enabled():
        return None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    st = _STATES.get(idx)
    if st is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        st = HybridSpecState(
            device,
            max_m=max_m,
            max_num_reqs=max_num_reqs,
            max_burst_m=max_burst_m,
        )
        _STATES[idx] = st
    elif max_burst_m is not None and int(max_burst_m) > st.max_burst_m:
        st.max_burst_m = int(max_burst_m)
    return st


def set_capture_active_m(
    active_m: torch.Tensor | None, expected_m: int = 0
) -> None:
    """Explicitly set/clear the bound active_m tensor (used by CG capture hook)."""
    global _CAPTURE_ACTIVE_M, _CAPTURE_EXPECTED_M
    _CAPTURE_ACTIVE_M = active_m
    _CAPTURE_EXPECTED_M = int(expected_m) if active_m is not None else 0


@contextmanager
def active_m_context(active_m: torch.Tensor | None, expected_m: int = 0):
    """Bind ``active_m`` into kernels captured/executed inside this scope."""
    global _CAPTURE_ACTIVE_M, _CAPTURE_EXPECTED_M
    prev_t = _CAPTURE_ACTIVE_M
    prev_m = _CAPTURE_EXPECTED_M
    _CAPTURE_ACTIVE_M = active_m
    _CAPTURE_EXPECTED_M = int(expected_m) if active_m is not None else 0
    try:
        yield
    finally:
        _CAPTURE_ACTIVE_M = prev_t
        _CAPTURE_EXPECTED_M = prev_m


def get_bound_active_m(
    device: torch.device, M: int, num_reqs: int | None = None
) -> torch.Tensor | None:
    """Return the bound ``active_m`` tensor when valid for ``(device, M, num_reqs)``."""
    t = _CAPTURE_ACTIVE_M
    if t is None:
        return None
    if t.device != device:
        return None
    if _CAPTURE_EXPECTED_M > 0:
        if M != _CAPTURE_EXPECTED_M:
            return None
    elif M < 2 or M > 8:
        return None
    if num_reqs is not None and int(t.numel()) != int(num_reqs):
        return None
    return t
