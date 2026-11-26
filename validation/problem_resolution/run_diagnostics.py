#!/usr/bin/env python3
"""Isolated Root-Cause & Minimum-Change Problem Resolution Diagnostics (Agent A28).

Strictly isolated inside `validation/problem_resolution/`. Does NOT modify `src/`,
`tests/`, `results/`, or any manuscript artifacts.

Experiments:
  1. Experiment 1 (WR-C2): RouterBench-0shot MBPP Burst Block-Length Phase Transition
     Sweeps contiguous OOD block length L in {1 (interleaved), 10, 50, 150, 600 (single block)}
     with identical total OOD count = 600 (pi_ood = 0.40, T = 1500, split_seed = 101,
     b_frac = 0.20, seeds = 0..4), measuring mean_quality, id_quality, ood_quality,
     mean(lam_ID), mean(lam_OOD), |mean(lam_OOD) - mean(lam_ID)|, and ID/OOD spend
     ratios for PD-Base, BiCaR-Hier+PD, and TrueC-PD.

  2. Experiment 2 (WR-C1): AutoBench-2026-10 Minimum-Change Heavy-Tail Single-Call Guard
     Evaluates frozen BiCaR-Hier+PD, PD-Base, Static-Lambda, TrueC-PD, Pathwise-Pacer,
     and BiCaR-Hier+Pathwise against 1-line isolated deployment guards:
       - Single-query candidate cost cap: c_eff <= K * target_b (K in {10, 20})
       - Dual excess clip: clip((c_t - target_b) / scale_b, -5.0, 5.0)
       - Combined SingleCap + DualClip
     on the exact disjoint 50/50 split (seed=101; Deepseek-v4-flash-0731 & Gpt-5.6-luna
     x {3x, 5x} x bf in {0.04, 0.10}; primary 5 seeds 0..4 + full 10-seed corroboration),
     plus a zero-side-effect check on contextual RouterBench MBPP & SPROUT 5x shock.

Run with deterministic single-threaded BLAS:
  VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    PYTHONPATH=. python3 validation/problem_resolution/run_diagnostics.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import RoutingDataset, load_routerbench, load_sprout_o3mini, make_lodo_splits
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.bicar import run_bicar_policy
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda, run_online_policy


def prepare_lodo_fold(ds: RoutingDataset, ood_domain: str, split_seed: int = 101) -> Dict[str, object]:
    """Exact mirror of confirmatory LODO fold preparation (zero leakage)."""
    splits = make_lodo_splits(ds, ood_domain=ood_domain, seed=split_seed, train_frac=0.60, val_frac=0.20)
    tr, va, te_id, te_oo = splits["id_train"], splits["id_val"], splits["id_test"], splits["ood_test"]

    feat = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, ngram_range=(1, 2), random_state=split_seed)
    f_tr = feat.fit_transform_all(ds.prompts[tr])
    f_va = feat.transform_all(ds.prompts[va])
    f_id = feat.transform_all(ds.prompts[te_id])
    f_oo = feat.transform_all(ds.prompts[te_oo])

    pred = ExAnteRoutingPredictors(backbone="ridge_dense", alpha_q=10.0, alpha_c=10.0, n_ensemble=2, random_state=split_seed)
    pred.fit(f_tr, ds.Q[tr], ds.C[tr])

    prior_q = ds.Q[tr].mean(axis=0)
    prior_c = ds.C[tr].mean(axis=0)
    c0 = int(np.argmin(prior_c))
    s0 = int(np.argmax(prior_q))
    return {
        "dataset": ds.name,
        "ood_domain": ood_domain,
        "model_names": list(ds.model_names),
        "c0": c0,
        "s0": s0,
        "prior_q": prior_q,
        "prior_c": prior_c,
        "C_va": ds.C[va],
        "Qh_va": pred.predict_quality(f_va),
        "Ch_va": pred.predict_cost(f_va),
        "Q_id": ds.Q[te_id],
        "C_id": ds.C[te_id],
        "Qh_id": pred.predict_quality(f_id),
        "Ch_id": pred.predict_cost(f_id),
        "Xctx_id": f_id["bicar_ctx"],
        "Q_oo": ds.Q[te_oo],
        "C_oo": ds.C[te_oo],
        "Qh_oo": pred.predict_quality(f_oo),
        "Ch_oo": pred.predict_cost(f_oo),
        "Xctx_oo": f_oo["bicar_ctx"],
    }


def build_block_length_stream(
    fold: Dict[str, object],
    block_len: int,
    seed: int,
    T: int = 1500,
    pi_ood: float = 0.40,
    mode_tag: str = "canonical",
) -> Tuple[StreamBatch, np.ndarray]:
    """Construct a stream of length T=1500 with EXACTLY n_ood=600 OOD queries grouped into
    contiguous OOD blocks of length `block_len`.

    Canonical modes:
      - block_len == 1 and mode_tag == 'canonical': exact `mixed_uniform` (i.i.d. interleaved)
        matching confirmatory Suite 2 bit-for-bit.
      - block_len == 600 and mode_tag == 'canonical': exact `ood_mid_burst` ([450:1050])
        matching confirmatory Suite 2 bit-for-bit.
      - block_len in {10, 50, 150}: centered periodic contiguous blocks of exact length L
        with period P = 2.5 * L (n_blocks = 600 // L), guaranteeing total OOD == 600 and
        exact common-random-numbers query pool with L=600.
      - mode_tag == 'periodic_crn' (for L=1): deterministic interleaved pattern (period 5:
        [ID, ID, OOD, OOD, ID] or [ID, OOD, ID, OOD, ID] for exact run-length 1) sharing
        exact common-random-numbers query pool with L in {10, 50, 150, 600}.
      - mode_tag == 'front_burst' (for L=600): exact `ood_front_burst` ([0:600]).
    """
    n_o = int(round(T * pi_ood))
    assert n_o == 600 and T == 1500

    zeros_id = np.zeros(len(fold["Q_id"]), dtype=np.float64)
    zeros_oo = np.zeros(len(fold["Q_oo"]), dtype=np.float64)

    if block_len == 1 and mode_tag == "canonical":
        st = build_stream(
            fold["Q_id"], fold["C_id"], fold["Qh_id"], fold["Ch_id"], zeros_id, np.zeros_like(fold["Q_id"]),
            fold["Q_oo"], fold["C_oo"], fold["Qh_oo"], fold["Ch_oo"], zeros_oo, np.zeros_like(fold["Q_oo"]),
            T=T, pi_ood=pi_ood, schedule="mixed_uniform", seed=seed,
        )
    elif block_len == 600 and mode_tag == "canonical":
        st = build_stream(
            fold["Q_id"], fold["C_id"], fold["Qh_id"], fold["Ch_id"], zeros_id, np.zeros_like(fold["Q_id"]),
            fold["Q_oo"], fold["C_oo"], fold["Qh_oo"], fold["Ch_oo"], zeros_oo, np.zeros_like(fold["Q_oo"]),
            T=T, pi_ood=pi_ood, schedule="ood_mid_burst", seed=seed,
        )
    elif block_len == 600 and mode_tag == "front_burst":
        st = build_stream(
            fold["Q_id"], fold["C_id"], fold["Qh_id"], fold["Ch_id"], zeros_id, np.zeros_like(fold["Q_id"]),
            fold["Q_oo"], fold["C_oo"], fold["Qh_oo"], fold["Ch_oo"], zeros_oo, np.zeros_like(fold["Q_oo"]),
            T=T, pi_ood=pi_ood, schedule="ood_front_burst", seed=seed,
        )
    else:
        is_ood = np.zeros(T, dtype=bool)
        if block_len == 1 and mode_tag == "periodic_crn":
            # Exact run-length 1 periodic interleaving: 300 periods of [ID, OOD, ID, OOD, ID] -> 600 OOD, 900 ID
            for k in range(T // 5):
                is_ood[5 * k + 1] = True
                is_ood[5 * k + 3] = True
        else:
            assert n_o % block_len == 0, f"block_len={block_len} must divide {n_o}"
            n_blocks = n_o // block_len
            assert T % n_blocks == 0, f"n_blocks={n_blocks} must divide {T}"
            period = T // n_blocks
            pad_left = (period - block_len) // 2
            for k in range(n_blocks):
                s = k * period + pad_left
                is_ood[s : s + block_len] = True

        assert int(is_ood.sum()) == n_o, f"Expected {n_o} OOD, got {int(is_ood.sum())}"

        rng = np.random.default_rng(seed)
        n_id = len(fold["Q_id"])
        n_oo = len(fold["Q_oo"])
        n_need_id = T - n_o
        id_draw = rng.choice(n_id, size=n_need_id, replace=(n_need_id > n_id))
        ood_draw = rng.choice(n_oo, size=n_o, replace=(n_o > n_oo))

        M = fold["Q_id"].shape[1]
        Q_true = np.empty((T, M), dtype=np.float64)
        C_true = np.empty((T, M), dtype=np.float64)
        Q_hat = np.empty((T, M), dtype=np.float64)
        C_hat = np.empty((T, M), dtype=np.float64)
        indices = np.empty(T, dtype=np.int64)

        id_pos = np.where(~is_ood)[0]
        ood_pos = np.where(is_ood)[0]

        Q_true[id_pos] = fold["Q_id"][id_draw]
        C_true[id_pos] = fold["C_id"][id_draw]
        Q_hat[id_pos] = fold["Qh_id"][id_draw]
        C_hat[id_pos] = fold["Ch_id"][id_draw]
        indices[id_pos] = id_draw

        Q_true[ood_pos] = fold["Q_oo"][ood_draw]
        C_true[ood_pos] = fold["C_oo"][ood_draw]
        Q_hat[ood_pos] = fold["Qh_oo"][ood_draw]
        C_hat[ood_pos] = fold["Ch_oo"][ood_draw]
        indices[ood_pos] = ood_draw

        st = StreamBatch(
            indices=indices,
            is_ood=is_ood,
            Q_true=Q_true,
            C_true=C_true,
            Q_hat=Q_hat,
            C_hat=C_hat,
            z_ood=np.zeros(T, dtype=np.float64),
            ens_std=np.zeros((T, M), dtype=np.float64),
            schedule=f"block_L{block_len}_{mode_tag}",
            pi_ood=float(n_o / T),
            seed=seed,
        )

    X_ctx = np.empty((T, fold["Xctx_id"].shape[1]), dtype=np.float64)
    ip = np.where(~st.is_ood)[0]
    op = np.where(st.is_ood)[0]
    X_ctx[ip] = fold["Xctx_id"][st.indices[ip]]
    X_ctx[op] = fold["Xctx_oo"][st.indices[op]]
    return st, X_ctx


def run_bicar_policy_guarded(
    stream: StreamBatch,
    X_ctx: np.ndarray,
    target_b: float,
    cheapest_idx: int,
    prior_c_mean: np.ndarray,
    lambda_init: float,
    pacer: str = "pd_base",
    eta: float = 0.02,
    ema_beta: float = 0.10,
    mode: str = "hier",
    gamma_sh: float = 0.992,
    gamma_m: float = 0.985,
    reg_sh: float = 30.0,
    reg_m: float = 15.0,
    clip_y: float = 3.0,
    clip_corr_lo: float = -2.2,
    clip_corr_hi: float = 2.5,
    enforce_hard_cap: bool = True,
    resolve_every: int = 5,
    pm_cols: Tuple[int, ...] = (3,),
    max_single_mult: Optional[float] = None,
    dual_excess_clip: Optional[float] = None,
) -> Dict[str, object]:
    """Isolated copy of `src.routing.bicar.run_bicar_policy` extended ONLY with two
    optional 1-line production guardrails:
      1. `max_single_mult`: if set (e.g. 10.0 or 20.0), masks candidate arms with
         `c_eff > max_single_mult * target_b` (provided at least one arm remains affordable).
      2. `dual_excess_clip`: if set (e.g. 5.0), clips normalized dual excess
         `(c_t - target_b) / scale_b` to `[-dual_excess_clip, +dual_excess_clip]`.

    When both flags are `None`, this function is verified bit-identical (`max_abs_diff = 0.0`)
    to frozen `src.routing.bicar.run_bicar_policy`.
    """
    assert pacer in ("pd_base", "ema", "pathwise")
    assert mode in ("none", "shared", "per_model", "hier", "unbounded_rls")

    T, M = stream.Q_true.shape
    d = X_ctx.shape[1]
    p = d + 1
    pm = 1 + len(pm_cols)

    A_sh = np.zeros((p, p), dtype=np.float64)
    b_sh = np.zeros(p, dtype=np.float64)
    w_sh = np.zeros(p, dtype=np.float64)
    I_sh = np.eye(p, dtype=np.float64) * reg_sh

    A_m = np.zeros((M, pm, pm), dtype=np.float64)
    b_m = np.zeros((M, pm), dtype=np.float64)
    w_m = np.zeros((M, pm), dtype=np.float64)
    I_m = np.eye(pm, dtype=np.float64) * reg_m

    scale_b = max(float(target_b), 1e-6)
    lam_max = 100.0 / scale_b
    lam = float(np.clip(lambda_init, 0.0, lam_max))
    ema_excess = 0.0
    total_budget = float(T * target_b)
    c_fallback = float(prior_c_mean[cheapest_idx])
    cum_cost = 0.0

    chosen = np.empty(T, dtype=np.int64)
    q_real = np.empty(T, dtype=np.float64)
    c_real = np.empty(T, dtype=np.float64)
    lam_trace = np.empty(T, dtype=np.float64)
    forced_fb = np.zeros(T, dtype=bool)
    single_cap_triggered = np.zeros(T, dtype=bool)
    log_err_raw = np.empty(T, dtype=np.float64)
    log_err_cal = np.empty(T, dtype=np.float64)
    w_sh_norm = np.empty(T, dtype=np.float64)

    use_sh = mode in ("shared", "hier")
    use_pm = mode in ("per_model", "hier")

    Psi = np.empty((T, p), dtype=np.float64)
    Psi[:, 0] = 1.0
    Psi[:, 1:] = X_ctx

    Psi_m = np.empty((T, pm), dtype=np.float64)
    Psi_m[:, 0] = 1.0
    for idx_j, col_j in enumerate(pm_cols):
        Psi_m[:, idx_j + 1] = X_ctx[:, col_j] if col_j < d else 0.0

    Q_hat_arr = stream.Q_hat
    C_hat_arr = stream.C_hat
    Q_true_arr = stream.Q_true
    C_true_arr = stream.C_true

    for t in range(T):
        lam_trace[t] = lam
        w_sh_norm[t] = float(np.sqrt(np.dot(w_sh, w_sh)))
        rem_steps = T - t
        rem_budget = total_budget - cum_cost
        psi = Psi[t]
        psi_m = Psi_m[t]

        if enforce_hard_cap and rem_budget <= (rem_steps - 1) * c_fallback + 0.5 * c_fallback:
            m_t = cheapest_idx
            forced_fb[t] = True
            c_eff_chosen = float(C_hat_arr[t, cheapest_idx])
        else:
            if mode == "none":
                c_eff = C_hat_arr[t]
            else:
                sh_corr = float(psi @ w_sh) if use_sh else 0.0
                mod_corr = (w_m @ psi_m) if use_pm else 0.0
                tot_corr = np.clip(sh_corr + mod_corr, clip_corr_lo, clip_corr_hi)
                c_eff = C_hat_arr[t] * np.exp(tot_corr)

            if pacer == "pathwise":
                b_rem = max(rem_budget / max(rem_steps, 1), 1e-8)
                lam_eff = float(np.clip(lam * ((target_b / b_rem) ** 1.5), 0.0, lam_max))
                scores = Q_hat_arr[t] - lam_eff * c_eff
            else:
                scores = Q_hat_arr[t] - lam * c_eff

            if enforce_hard_cap:
                max_aff = max(rem_budget - (rem_steps - 1) * c_fallback, c_fallback)
                aff = c_eff <= max_aff * 1.15
                # --- 1-LINE DEPLOYMENT GUARD #1: single-query candidate cost cap ---
                if max_single_mult is not None:
                    cap_mask = c_eff <= (max_single_mult * target_b)
                    aff_capped = aff & cap_mask
                    if aff_capped.any():
                        if not np.array_equal(aff_capped, aff):
                            single_cap_triggered[t] = True
                        aff = aff_capped
                if aff.any():
                    scores = np.where(aff, scores, -1e18)

            m_t = int(np.argmax(scores))
            c_eff_chosen = float(c_eff[m_t])

        c_t = float(C_true_arr[t, m_t])
        q_t = float(Q_true_arr[t, m_t])
        chosen[t] = m_t
        c_real[t] = c_t
        q_real[t] = q_t
        cum_cost += c_t

        y_raw = float(np.log(max(c_t, 1e-8) / max(C_hat_arr[t, m_t], 1e-8)))
        y_r = float(np.clip(y_raw, -clip_y, clip_y))
        log_err_raw[t] = abs(y_raw)
        log_err_cal[t] = abs(float(np.log(max(c_t, 1e-8) / max(c_eff_chosen, 1e-8))))

        if mode != "none":
            if use_sh:
                target_sh = y_r - (float(w_m[m_t] @ psi_m) if use_pm else 0.0)
                A_sh *= gamma_sh
                A_sh += np.outer(psi, psi)
                b_sh *= gamma_sh
                b_sh += target_sh * psi
                if (t + 1) % resolve_every == 0 or t < 20:
                    w_sh = np.linalg.solve(A_sh + I_sh, b_sh)
            if use_pm:
                rem_y = y_r - (float(psi @ w_sh) if use_sh else 0.0)
                Am = A_m[m_t]
                bm = b_m[m_t]
                Am *= gamma_m
                bm *= gamma_m
                if pm == 2:
                    v0, v1 = psi_m[0], psi_m[1]
                    Am[0, 0] += v0 * v0
                    Am[0, 1] += v0 * v1
                    Am[1, 0] += v1 * v0
                    Am[1, 1] += v1 * v1
                    bm[0] += rem_y * v0
                    bm[1] += rem_y * v1
                    a00 = Am[0, 0] + reg_m
                    a01 = Am[0, 1]
                    a11 = Am[1, 1] + reg_m
                    inv_det = 1.0 / (a00 * a11 - a01 * a01)
                    w_m[m_t, 0] = (a11 * bm[0] - a01 * bm[1]) * inv_det
                    w_m[m_t, 1] = (-a01 * bm[0] + a00 * bm[1]) * inv_det
                else:
                    Am += np.outer(psi_m, psi_m)
                    bm += rem_y * psi_m
                    w_m[m_t] = np.linalg.solve(Am + I_m, bm)

        # Dual update with optional 1-LINE DEPLOYMENT GUARD #2: dual excess clip
        if pacer == "pd_base":
            excess = (c_t - target_b) / scale_b
            if dual_excess_clip is not None:
                excess = float(np.clip(excess, -dual_excess_clip, dual_excess_clip))
            step = (eta / scale_b) * excess
            lam = float(np.clip(lam + step, 0.0, lam_max))
        elif pacer == "ema":
            excess = (c_t - target_b) / scale_b
            if dual_excess_clip is not None:
                excess = float(np.clip(excess, -dual_excess_clip, dual_excess_clip))
            ema_excess = (1.0 - ema_beta) * ema_excess + ema_beta * excess
            step = (eta / scale_b) * ema_excess
            lam = float(np.clip(lam + step, 0.0, lam_max))
        elif pacer == "pathwise":
            b_rem_next = max((total_budget - cum_cost) / max(T - t - 1, 1), 1e-8)
            excess = (c_t - b_rem_next) / scale_b
            if dual_excess_clip is not None:
                excess = float(np.clip(excess, -dual_excess_clip, dual_excess_clip))
            step = (eta / scale_b) * excess
            lam = float(np.clip(lam + step, 0.0, lam_max))

    id_mask = ~stream.is_ood
    ood_mask = stream.is_ood
    q_mean = float(q_real.mean())
    c_mean = float(c_real.mean())
    return {
        "mean_quality": q_mean,
        "id_quality": float(q_real[id_mask].mean()) if id_mask.any() else float("nan"),
        "ood_quality": float(q_real[ood_mask].mean()) if ood_mask.any() else float("nan"),
        "mean_cost": c_mean,
        "id_cost": float(c_real[id_mask].mean()) if id_mask.any() else float("nan"),
        "ood_cost": float(c_real[ood_mask].mean()) if ood_mask.any() else float("nan"),
        "target_b": float(target_b),
        "budget_ratio": float(c_mean / max(target_b, 1e-12)),
        "budget_violation_pct": float(max(0.0, (c_mean - target_b) / max(target_b, 1e-12)) * 100.0),
        "hard_cap_fallback_rate": float(forced_fb.mean()),
        "single_cap_trigger_rate": float(single_cap_triggered.mean()),
        "mean_lambda": float(lam_trace.mean()),
        "max_lambda": float(lam_trace.max()),
        "std_lambda": float(lam_trace.std()),
        "log_cost_mae_raw_post_warmup": float(log_err_raw[T // 5 :].mean()),
        "log_cost_mae_cal_post_warmup": float(log_err_cal[T // 5 :].mean()),
        "chosen": chosen,
        "lam_trace": lam_trace,
        "c_realized": c_real,
        "q_realized": q_real,
    }


def run_experiment_1_burst_phase_transition(rb_mbpp_fold: Dict[str, object]) -> Dict[str, object]:
    """Experiment 1 (WR-C2): Sweep OOD block length L in {1, 10, 50, 150, 600} on MBPP."""
    print("\n=== Experiment 1 (WR-C2): MBPP Burst Block-Length Phase Transition ===")
    t0 = time.perf_counter()

    pc = rb_mbpp_fold["prior_c"]
    pq = rb_mbpp_fold["prior_q"]
    c0, s0 = rb_mbpp_fold["c0"], rb_mbpp_fold["s0"]
    b_frac = 0.20
    target_b = float(pc[c0] + b_frac * (pc[s0] - pc[c0]))
    lam0 = calibrate_static_lambda(rb_mbpp_fold["Qh_va"], rb_mbpp_fold["Ch_va"], rb_mbpp_fold["C_va"], target_b, c0)

    # Primary sweep + diagnostic sanity anchors (L=1_periodic_crn and L=600_front_burst)
    sweep_specs = [
        (1, "canonical", "L=1 (interleaved / mixed_uniform)"),
        (10, "canonical", "L=10 (60 blocks of 10)"),
        (50, "canonical", "L=50 (12 blocks of 50)"),
        (150, "canonical", "L=150 (4 blocks of 150)"),
        (600, "canonical", "L=600 (single contiguous mid-burst)"),
        (1, "periodic_crn", "L=1_periodic_crn (exact run-len 1, CRN pool)"),
        (600, "front_burst", "L=600_front (single contiguous front-burst)"),
    ]
    seeds = list(range(5))
    raw_rows: List[Dict[str, object]] = []

    for L, mtag, label in sweep_specs:
        for seed in seeds:
            st, X_ctx = build_block_length_stream(rb_mbpp_fold, block_len=L, seed=seed, T=1500, pi_ood=0.40, mode_tag=mtag)
            id_mask = ~st.is_ood
            ood_mask = st.is_ood
            assert int(ood_mask.sum()) == 600 and int(id_mask.sum()) == 900

            r_pd = run_bicar_policy(st, X_ctx, target_b, c0, pc, lam0, pacer="pd_base", eta=0.02, mode="none")
            r_bc = run_bicar_policy(st, X_ctx, target_b, c0, pc, lam0, pacer="pd_base", eta=0.02, mode="hier")
            r_tc = run_online_policy(st, target_b, c0, s0, pq, pc, lam0, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)

            for meth, r in [("PD-Base", r_pd), ("BiCaR-Hier+PD", r_bc), ("TrueC-PD", r_tc)]:
                lam_tr = r["lam_trace"]
                lam_id = float(lam_tr[id_mask].mean())
                lam_ood = float(lam_tr[ood_mask].mean())
                raw_rows.append({
                    "block_len": L,
                    "mode_tag": mtag,
                    "label": label,
                    "seed": seed,
                    "method": meth,
                    "mean_quality": float(r["mean_quality"]),
                    "id_quality": float(r["id_quality"]),
                    "ood_quality": float(r["ood_quality"]),
                    "mean_lam_id": lam_id,
                    "mean_lam_ood": lam_ood,
                    "lam_sep_signed": float(lam_ood - lam_id),
                    "abs_lam_sep": float(abs(lam_ood - lam_id)),
                    "std_lam": float(lam_tr.std()),
                    "id_spend_over_b": float(r["id_cost"] / target_b),
                    "ood_spend_over_b": float(r["ood_cost"] / target_b),
                    "budget_ratio": float(r["budget_ratio"]),
                    "budget_violation_pct": float(r["budget_violation_pct"]),
                    "hard_cap_fallback_rate": float(r["hard_cap_fallback_rate"]),
                    "log_cost_mae_raw": float(r.get("log_cost_mae_raw_post_warmup", np.nan)),
                    "log_cost_mae_cal": float(r.get("log_cost_mae_cal_post_warmup", np.nan)),
                })

    df = pd.DataFrame(raw_rows)

    # Bit-identity verification against frozen results/metrics/main_suite2_routerbench.csv
    s2 = pd.read_csv(ROOT / "results" / "metrics" / "main_suite2_routerbench.csv", float_precision="round_trip")
    parity_checks = {}
    for L_val, sched_name in [(1, "mixed_uniform"), (600, "ood_mid_burst")]:
        sub_new = df[(df["block_len"] == L_val) & (df["mode_tag"] == "canonical")].copy()
        sub_new["method_csv"] = sub_new["method"].replace({"TrueC-PD": "TrueC-PD (OracleCost-UB)"})
        sub_ref = s2[
            (s2["ood_domain"] == "MBPP")
            & (s2["budget_frac"] == 0.2)
            & (s2["schedule"] == sched_name)
            & (s2["seed"].isin(seeds))
            & (s2["method"].isin(["PD-Base", "BiCaR-Hier+PD", "TrueC-PD (OracleCost-UB)"]))
        ]
        m = sub_new.merge(sub_ref, left_on=["seed", "method_csv"], right_on=["seed", "method"], suffixes=("_new", "_ref"), validate="one_to_one")
        max_diff = max(
            float(np.max(np.abs(m["mean_quality_new"] - m["mean_quality_ref"]))),
            float(np.max(np.abs(m["id_quality_new"] - m["id_quality_ref"]))),
            float(np.max(np.abs(m["ood_quality_new"] - m["ood_quality_ref"]))),
        )
        parity_checks[sched_name] = {"n_matched": int(len(m)), "max_abs_diff": max_diff}
        assert max_diff < 1e-12, f"Parity mismatch on {sched_name}: {max_diff}"

    # Aggregate summary per (block_len, mode_tag)
    summary_table = []
    for L, mtag, label in sweep_specs:
        g = df[(df["block_len"] == L) & (df["mode_tag"] == mtag)]
        piv = g.groupby("method").mean(numeric_only=True)
        pd_row = piv.loc["PD-Base"]
        bc_row = piv.loc["BiCaR-Hier+PD"]
        tc_row = piv.loc["TrueC-PD"]
        d_q = float(bc_row["mean_quality"] - pd_row["mean_quality"])
        d_id = float(bc_row["id_quality"] - pd_row["id_quality"])
        d_oo = float(bc_row["ood_quality"] - pd_row["ood_quality"])
        d_tc = float(tc_row["mean_quality"] - pd_row["mean_quality"])
        # Per-seed win rate of BiCaR vs PD
        g_pd = g[g["method"] == "PD-Base"].set_index("seed")["mean_quality"]
        g_bc = g[g["method"] == "BiCaR-Hier+PD"].set_index("seed")["mean_quality"]
        seed_diffs = (g_bc - g_pd).to_numpy()
        wins = int((seed_diffs > 0).sum())

        entry = {
            "block_len": int(L),
            "mode_tag": mtag,
            "label": label,
            "L_over_tau_dual": float(L / (1.0 / 0.02)),  # L / (1/eta) with eta=0.02 -> tau_dual=50
            "PD_Base": {
                "mean_quality": float(pd_row["mean_quality"]),
                "id_quality": float(pd_row["id_quality"]),
                "ood_quality": float(pd_row["ood_quality"]),
                "mean_lam_id": float(pd_row["mean_lam_id"]),
                "mean_lam_ood": float(pd_row["mean_lam_ood"]),
                "abs_lam_sep": float(pd_row["abs_lam_sep"]),
                "lam_sep_signed": float(pd_row["lam_sep_signed"]),
                "id_spend_over_b": float(pd_row["id_spend_over_b"]),
                "ood_spend_over_b": float(pd_row["ood_spend_over_b"]),
                "budget_ratio": float(pd_row["budget_ratio"]),
                "log_cost_mae_raw": float(pd_row["log_cost_mae_raw"]),
            },
            "BiCaR_Hier_PD": {
                "mean_quality": float(bc_row["mean_quality"]),
                "id_quality": float(bc_row["id_quality"]),
                "ood_quality": float(bc_row["ood_quality"]),
                "mean_lam_id": float(bc_row["mean_lam_id"]),
                "mean_lam_ood": float(bc_row["mean_lam_ood"]),
                "abs_lam_sep": float(bc_row["abs_lam_sep"]),
                "lam_sep_signed": float(bc_row["lam_sep_signed"]),
                "id_spend_over_b": float(bc_row["id_spend_over_b"]),
                "ood_spend_over_b": float(bc_row["ood_spend_over_b"]),
                "budget_ratio": float(bc_row["budget_ratio"]),
                "log_cost_mae_cal": float(bc_row["log_cost_mae_cal"]),
            },
            "TrueC_PD": {
                "mean_quality": float(tc_row["mean_quality"]),
                "id_quality": float(tc_row["id_quality"]),
                "ood_quality": float(tc_row["ood_quality"]),
                "mean_lam_id": float(tc_row["mean_lam_id"]),
                "mean_lam_ood": float(tc_row["mean_lam_ood"]),
                "abs_lam_sep": float(tc_row["abs_lam_sep"]),
                "lam_sep_signed": float(tc_row["lam_sep_signed"]),
                "id_spend_over_b": float(tc_row["id_spend_over_b"]),
                "ood_spend_over_b": float(tc_row["ood_spend_over_b"]),
                "budget_ratio": float(tc_row["budget_ratio"]),
            },
            "deltas_pp": {
                "bicar_vs_pd_q_pp": d_q * 100.0,
                "bicar_vs_pd_id_pp": d_id * 100.0,
                "bicar_vs_pd_ood_pp": d_oo * 100.0,
                "truec_vs_pd_q_pp": d_tc * 100.0,
                "bicar_vs_truec_q_pp": float(bc_row["mean_quality"] - tc_row["mean_quality"]) * 100.0,
                "bicar_wins_out_of_5": wins,
                "seed_diffs_pp": [float(x * 100.0) for x in seed_diffs],
            },
        }
        summary_table.append(entry)
        print(
            f"  {label:43s} | PD={pd_row['mean_quality']:.4f} (ID={pd_row['id_quality']:.4f}, OO={pd_row['ood_quality']:.4f}) "
            f"| BiCaR={bc_row['mean_quality']:.4f} (dQ={d_q*100:+.2f}pp, dID={d_id*100:+.2f}pp, dOO={d_oo*100:+.2f}pp, {wins}/5) "
            f"| TrueC={tc_row['mean_quality']:.4f} (dTC={d_tc*100:+.2f}pp) "
            f"| PD |lam_OO-lam_ID|={pd_row['abs_lam_sep']:6.1f} (ID={pd_row['mean_lam_id']:5.1f}, OO={pd_row['mean_lam_ood']:5.1f}) "
            f"| PD spend ID/OO={pd_row['id_spend_over_b']:.2f}b/{pd_row['ood_spend_over_b']:.2f}b"
        )

    elapsed = time.perf_counter() - t0
    print(f"  [Exp 1 done in {elapsed:.1f}s; CSV parity: {parity_checks}]")
    return {
        "config": {
            "dataset": "RouterBench-0shot",
            "ood_domain": "MBPP",
            "split_seed": 101,
            "b_frac": b_frac,
            "target_b": target_b,
            "lam0": lam0,
            "pi_ood": 0.40,
            "T": 1500,
            "n_ood": 600,
            "n_id": 900,
            "eta": 0.02,
            "dual_relaxation_scale_1_over_eta": 50.0,
            "seeds": seeds,
        },
        "frozen_csv_parity": parity_checks,
        "elapsed_sec": elapsed,
        "phase_transition": summary_table,
    }


def run_experiment_2_autobench_guards(
    rb_mbpp_fold: Dict[str, object],
    sp_rag_fold: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Experiment 2 (WR-C1): Minimum-change heavy-tail single-call guard diagnostic on AutoBench-2026-10."""
    print("\n=== Experiment 2 (WR-C1): AutoBench-2026-10 Minimum-Change Heavy-Tail Guard Diagnostic ===")
    t0 = time.perf_counter()

    # Exact mirror of run_main_experiments.py lines 317-345
    ab_ans = pd.read_parquet(ROOT / "data" / "raw" / "autobench_2026_answers.parquet")
    ab_ans["score_num"] = pd.to_numeric(ab_ans["score"], errors="coerce") / 5.0
    ab_ans["cost_num"] = pd.to_numeric(ab_ans["cost"], errors="coerce").clip(lower=1e-6)
    p_q = ab_ans.pivot(index="prompt_id", columns="model", values="score_num")
    p_c = ab_ans.pivot(index="prompt_id", columns="model", values="cost_num")
    valid_ids = sorted(p_q.dropna().index.intersection(p_c.dropna().index))
    p_q = p_q.loc[valid_ids]
    p_c = p_c.loc[valid_ids]
    ab_models = list(p_q.columns)

    rng_ab = np.random.default_rng(101)
    perm = rng_ab.permutation(len(valid_ids))
    n_cal = len(valid_ids) // 2
    cal_idx, te_idx = perm[:n_cal], perm[n_cal:]

    Q_cal, C_cal = p_q.to_numpy()[cal_idx], p_c.to_numpy()[cal_idx]
    Q_te, C_te = p_q.to_numpy()[te_idx], p_c.to_numpy()[te_idx]
    pq_ab = Q_cal.mean(axis=0)
    pc_ab = C_cal.mean(axis=0)
    Qh_cal = np.tile(pq_ab, (len(cal_idx), 1))
    Ch_cal = np.tile(pc_ab, (len(cal_idx), 1))
    Qh_te = np.tile(pq_ab, (len(te_idx), 1))
    Ch_te = np.tile(pc_ab, (len(te_idx), 1))
    X_te = np.zeros((len(te_idx), 1), dtype=np.float64)
    c0_ab = int(np.argmin(pc_ab))
    s0_ab = int(np.argmax(pq_ab))
    sol_idx = ab_models.index("Gpt-5.6-sol")
    T_ab = 1000
    t_shk_ab = T_ab // 3

    # Record exact outlier stats
    b_04 = float(pc_ab[c0_ab] + 0.04 * (pc_ab[s0_ab] - pc_ab[c0_ab]))
    b_10 = float(pc_ab[c0_ab] + 0.10 * (pc_ab[s0_ab] - pc_ab[c0_ab]))
    sol_cal_mean = float(pc_ab[sol_idx])
    sol_te_mean = float(C_te[:, sol_idx].mean())
    sol_te_max = float(C_te[:, sol_idx].max())

    # Evaluate across all 10 seeds (0..9), report primary 5 seeds (0..4) AND full 10-seed corroboration!
    # Running all 10 seeds takes < 3 seconds total.
    all_seeds = list(range(10))
    rows: List[Dict[str, object]] = []
    bit_id_max_diff = 0.0

    for m_name in ["Deepseek-v4-flash-0731", "Gpt-5.6-luna"]:
        m_idx = ab_models.index(m_name)
        for mult in [3.0, 5.0]:
            for bf in [0.04, 0.10]:
                b = float(pc_ab[c0_ab] + bf * (pc_ab[s0_ab] - pc_ab[c0_ab]))
                lam0 = calibrate_static_lambda(Qh_cal, Ch_cal, C_cal, b, c0_ab)
                active_static_shock = bool(m_name == "Gpt-5.6-luna" and bf == 0.10)
                for seed in all_seeds:
                    r_s = np.random.default_rng(seed + 700)
                    draw = r_s.choice(len(te_idx), size=T_ab, replace=True)
                    C_shk = C_te[draw].copy()
                    C_shk[t_shk_ab:, m_idx] *= mult
                    is_shk = np.zeros(T_ab, dtype=bool)
                    is_shk[t_shk_ab:] = True
                    st = StreamBatch(
                        draw, is_shk, Q_te[draw], C_shk, Qh_te[draw], Ch_te[draw],
                        np.zeros(T_ab), np.zeros((T_ab, len(ab_models))), f"autobench_shock_{int(mult)}x", float(is_shk.mean()), seed + 700,
                    )
                    X_stream = X_te[draw]

                    # Verify guarded wrapper with None flags == exact frozen src.routing.bicar.run_bicar_policy
                    r_bc_src = run_bicar_policy(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pd_base", eta=0.02, mode="hier")
                    r_bc_chk = run_bicar_policy_guarded(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pd_base", eta=0.02, mode="hier", max_single_mult=None, dual_excess_clip=None)
                    diff_here = max(
                        abs(r_bc_src["mean_quality"] - r_bc_chk["mean_quality"]),
                        abs(r_bc_src["budget_ratio"] - r_bc_chk["budget_ratio"]),
                        abs(r_bc_src["mean_lambda"] - r_bc_chk["mean_lambda"]),
                    )
                    if diff_here > bit_id_max_diff:
                        bit_id_max_diff = diff_here

                    # All policy variants
                    policy_outputs = [
                        ("Static-Lambda", run_online_policy(st, b, c0_ab, s0_ab, pq_ab, pc_ab, lam0, policy_type="static")),
                        ("TrueC-PD", run_online_policy(st, b, c0_ab, s0_ab, pq_ab, pc_ab, lam0, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)),
                        ("PD-Base", run_bicar_policy_guarded(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pd_base", eta=0.02, mode="none")),
                        ("BiCaR-Hier+PD (Frozen)", r_bc_src),
                        ("BiCaR-Hier+PD + SingleCap(K=20)", run_bicar_policy_guarded(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pd_base", eta=0.02, mode="hier", max_single_mult=20.0)),
                        ("BiCaR-Hier+PD + SingleCap(K=10)", run_bicar_policy_guarded(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pd_base", eta=0.02, mode="hier", max_single_mult=10.0)),
                        ("BiCaR-Hier+PD + SingleCap(K=5)", run_bicar_policy_guarded(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pd_base", eta=0.02, mode="hier", max_single_mult=5.0)),
                        ("BiCaR-Hier+PD + DualClip(5.0)", run_bicar_policy_guarded(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pd_base", eta=0.02, mode="hier", dual_excess_clip=5.0)),
                        ("BiCaR-Hier+PD + Cap(K=20)+Clip(5)", run_bicar_policy_guarded(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pd_base", eta=0.02, mode="hier", max_single_mult=20.0, dual_excess_clip=5.0)),
                        ("BiCaR-Hier+PD + Cap(K=10)+Clip(5)", run_bicar_policy_guarded(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pd_base", eta=0.02, mode="hier", max_single_mult=10.0, dual_excess_clip=5.0)),
                        ("PD-Base + SingleCap(K=20)", run_bicar_policy_guarded(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pd_base", eta=0.02, mode="none", max_single_mult=20.0)),
                        ("PD-Base + SingleCap(K=10)", run_bicar_policy_guarded(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pd_base", eta=0.02, mode="none", max_single_mult=10.0)),
                        ("PD-Base + DualClip(5.0)", run_bicar_policy_guarded(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pd_base", eta=0.02, mode="none", dual_excess_clip=5.0)),
                        ("PD-Base + Cap(K=10)+Clip(5)", run_bicar_policy_guarded(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pd_base", eta=0.02, mode="none", max_single_mult=10.0, dual_excess_clip=5.0)),
                        ("Pathwise-Pacer (Frozen)", run_bicar_policy_guarded(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pathwise", eta=0.02, mode="none")),
                        ("Pathwise-Pacer + SingleCap(K=10)", run_bicar_policy_guarded(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pathwise", eta=0.02, mode="none", max_single_mult=10.0)),
                        ("BiCaR-Hier+Pathwise (Frozen)", run_bicar_policy_guarded(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pathwise", eta=0.02, mode="hier")),
                        ("BiCaR-Hier+Pathwise + SingleCap(K=20)", run_bicar_policy_guarded(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pathwise", eta=0.02, mode="hier", max_single_mult=20.0)),
                        ("BiCaR-Hier+Pathwise + SingleCap(K=10)", run_bicar_policy_guarded(st, X_stream, b, c0_ab, pc_ab, lam0, pacer="pathwise", eta=0.02, mode="hier", max_single_mult=10.0)),
                    ]
                    for label, r in policy_outputs:
                        chosen_arr = r["chosen"]
                        rows.append({
                            "shock_model": m_name,
                            "shock_mult": float(mult),
                            "budget_frac": float(bf),
                            "active_static_shock": active_static_shock,
                            "seed": int(seed),
                            "method": label,
                            "mean_quality": float(r["mean_quality"]),
                            "pre_shock_quality": float(r["id_quality"]),
                            "post_shock_quality": float(r["ood_quality"]),
                            "budget_ratio": float(r["budget_ratio"]),
                            "budget_violation_pct": float(r["budget_violation_pct"]),
                            "hard_cap_fallback_rate": float(r["hard_cap_fallback_rate"]),
                            "mean_lambda": float(r["mean_lambda"]),
                            "max_lambda": float(r["max_lambda"]),
                            "sol_call_rate": float((chosen_arr == sol_idx).mean()),
                        })

    assert bit_id_max_diff == 0.0, f"Guarded wrapper not bit-identical when None: {bit_id_max_diff}"

    df = pd.DataFrame(rows)

    # Verify frozen parity against main_suite3_price_shocks.csv
    s3 = pd.read_csv(ROOT / "results" / "metrics" / "main_suite3_price_shocks.csv", float_precision="round_trip")
    s3_ab = s3[(s3["dataset"] == "AutoBench-2026-10") & (s3["method"].isin(["Static-Lambda", "PD-Base", "BiCaR-Hier+PD", "Pathwise-Pacer", "BiCaR-Hier+Pathwise"]))]
    sub_chk = df[df["method"].isin(["Static-Lambda", "PD-Base", "BiCaR-Hier+PD (Frozen)", "Pathwise-Pacer (Frozen)", "BiCaR-Hier+Pathwise (Frozen)"])].copy()
    sub_chk["method_csv"] = sub_chk["method"].str.replace(" (Frozen)", "", regex=False)
    m_s3 = sub_chk.merge(
        s3_ab,
        left_on=["shock_model", "shock_mult", "budget_frac", "seed", "method_csv"],
        right_on=["shock_model", "shock_mult", "budget_frac", "seed", "method"],
        suffixes=("_new", "_ref"),
        validate="one_to_one",
    )
    s3_max_diff = max(
        float(np.max(np.abs(m_s3["mean_quality_new"] - m_s3["mean_quality_ref"]))),
        float(np.max(np.abs(m_s3["budget_violation_pct_new"] - m_s3["budget_violation_pct_ref"]))),
    )
    assert s3_max_diff < 1e-12, f"AutoBench CSV parity mismatch: {s3_max_diff}"

    def _summarize(sub: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        out = {}
        order = list(dict.fromkeys(sub["method"].tolist()))
        for meth in order:
            g = sub[sub["method"] == meth]
            out[meth] = {
                "n_streams": int(len(g)),
                "mean_quality": float(g["mean_quality"].mean()),
                "pre_shock_quality": float(g["pre_shock_quality"].mean()),
                "post_shock_quality": float(g["post_shock_quality"].mean()),
                "mean_budget_ratio": float(g["budget_ratio"].mean()),
                "max_budget_ratio": float(g["budget_ratio"].max()),
                "mean_budget_violation_pct": float(g["budget_violation_pct"].mean()),
                "max_budget_violation_pct": float(g["budget_violation_pct"].max()),
                "pct_streams_viol_gt_1pct": float((g["budget_violation_pct"] > 1.0).mean() * 100.0),
                "pct_streams_viol_gt_5pct": float((g["budget_violation_pct"] > 5.0).mean() * 100.0),
                "mean_fallback_pct": float(g["hard_cap_fallback_rate"].mean() * 100.0),
                "max_fallback_pct": float(g["hard_cap_fallback_rate"].max() * 100.0),
                "mean_lambda": float(g["mean_lambda"].mean()),
                "max_lambda": float(g["max_lambda"].max()),
                "sol_call_pct": float(g["sol_call_rate"].mean() * 100.0),
            }
        return out

    df5 = df[df["seed"] < 5]
    summary_5seeds_all = _summarize(df5)
    summary_5seeds_bf04 = _summarize(df5[df5["budget_frac"] == 0.04])
    summary_5seeds_bf10 = _summarize(df5[df5["budget_frac"] == 0.10])
    summary_5seeds_active = _summarize(df5[df5["active_static_shock"]])
    summary_10seeds_all = _summarize(df)
    summary_10seeds_bf04 = _summarize(df[df["budget_frac"] == 0.04])

    print("  --- Primary 5 Seeds (0..4, all 8 cells = 40 streams) ---")
    for meth, stats in summary_5seeds_all.items():
        print(
            f"  {meth:38s} | Q={stats['mean_quality']:.4f} (post={stats['post_shock_quality']:.4f}) "
            f"| BR={stats['mean_budget_ratio']:.4f} (max={stats['max_budget_ratio']:.4f}) "
            f"| Viol={stats['mean_budget_violation_pct']:5.2f}% (max={stats['max_budget_violation_pct']:5.2f}%, >5%={stats['pct_streams_viol_gt_5pct']:4.1f}%) "
            f"| FB={stats['mean_fallback_pct']:4.2f}% | sol={stats['sol_call_pct']:4.2f}%"
        )

    print("  --- Active-Shock Slice (Gpt-5.6-luna @ bf=0.10, 5 seeds = 10 streams) ---")
    for meth in [
        "Static-Lambda", "PD-Base", "BiCaR-Hier+PD (Frozen)",
        "BiCaR-Hier+PD + SingleCap(K=20)", "BiCaR-Hier+PD + SingleCap(K=10)",
        "BiCaR-Hier+PD + DualClip(5.0)", "BiCaR-Hier+PD + Cap(K=10)+Clip(5)",
        "PD-Base + SingleCap(K=10)", "TrueC-PD",
    ]:
        st_m = summary_5seeds_active[meth]
        print(
            f"  {meth:38s} | Q={st_m['mean_quality']:.4f} (post={st_m['post_shock_quality']:.4f}) "
            f"| Viol_max={st_m['max_budget_violation_pct']:5.2f}% | FB={st_m['mean_fallback_pct']:5.2f}%"
        )

    # Experiment 2B: Non-invasiveness check on standard contextual benchmarks
    print("\n  --- Non-Invasiveness Check of SingleCap(K=20 / K=10) on Contextual Benchmarks ---")
    non_invasiveness = {}
    # (i) RouterBench MBPP mixed_uniform bf=0.20 seeds=0..4
    pc_mb = rb_mbpp_fold["prior_c"]
    c0_mb, s0_mb = rb_mbpp_fold["c0"], rb_mbpp_fold["s0"]
    b_mb = float(pc_mb[c0_mb] + 0.20 * (pc_mb[s0_mb] - pc_mb[c0_mb]))
    lam0_mb = calibrate_static_lambda(rb_mbpp_fold["Qh_va"], rb_mbpp_fold["Ch_va"], rb_mbpp_fold["C_va"], b_mb, c0_mb)
    for K_val in [20.0, 10.0]:
        diffs_q, diffs_br, trig_rates = [], [], []
        for seed in range(5):
            st_mb, X_mb = build_block_length_stream(rb_mbpp_fold, block_len=1, seed=seed, T=1500, pi_ood=0.40, mode_tag="canonical")
            r_frz = run_bicar_policy(st_mb, X_mb, b_mb, c0_mb, pc_mb, lam0_mb, pacer="pd_base", eta=0.02, mode="hier")
            r_cap = run_bicar_policy_guarded(st_mb, X_mb, b_mb, c0_mb, pc_mb, lam0_mb, pacer="pd_base", eta=0.02, mode="hier", max_single_mult=K_val)
            diffs_q.append(float(r_cap["mean_quality"] - r_frz["mean_quality"]))
            diffs_br.append(float(r_cap["budget_ratio"] - r_frz["budget_ratio"]))
            trig_rates.append(float(r_cap["single_cap_trigger_rate"]))
        key = f"RB_MBPP_mixed_bf0.20_K{int(K_val)}"
        non_invasiveness[key] = {
            "mean_delta_q_pp": float(np.mean(diffs_q) * 100.0),
            "max_abs_delta_q": float(np.max(np.abs(diffs_q))),
            "max_abs_delta_br": float(np.max(np.abs(diffs_br))),
            "mean_trigger_rate_pct": float(np.mean(trig_rates) * 100.0),
        }
        print(f"  {key:36s} | mean_dQ={non_invasiveness[key]['mean_delta_q_pp']:+.4f}pp | max|dQ|={non_invasiveness[key]['max_abs_delta_q']:.6f} | trigger={non_invasiveness[key]['mean_trigger_rate_pct']:.3f}%")

    # (ii) SPROUT-o3mini 5x gpt-4o-mini price shock bf=0.12 seeds=0..4 (if fold provided)
    if sp_rag_fold is not None:
        pc_sp = sp_rag_fold["prior_c"]
        c0_sp, s0_sp = sp_rag_fold["c0"], sp_rag_fold["s0"]
        b_sp = float(pc_sp[c0_sp] + 0.12 * (pc_sp[s0_sp] - pc_sp[c0_sp]))
        lam0_sp = calibrate_static_lambda(sp_rag_fold["Qh_va"], sp_rag_fold["Ch_va"], sp_rag_fold["C_va"], b_sp, c0_sp)
        m_idx_sp = sp_rag_fold["model_names"].index("openai-gpt-4o-mini")
        zeros_id = np.zeros(len(sp_rag_fold["Q_id"]), dtype=np.float64)
        zeros_oo = np.zeros(len(sp_rag_fold["Q_oo"]), dtype=np.float64)
        for K_val in [20.0, 10.0]:
            diffs_q, diffs_br, trig_rates = [], [], []
            for seed in range(5):
                st0 = build_stream(
                    sp_rag_fold["Q_id"], sp_rag_fold["C_id"], sp_rag_fold["Qh_id"], sp_rag_fold["Ch_id"], zeros_id, np.zeros_like(sp_rag_fold["Q_id"]),
                    sp_rag_fold["Q_oo"], sp_rag_fold["C_oo"], sp_rag_fold["Qh_oo"], sp_rag_fold["Ch_oo"], zeros_oo, np.zeros_like(sp_rag_fold["Q_oo"]),
                    T=1500, pi_ood=0.0, schedule="id_only", seed=seed + 300,
                )
                X_sp = sp_rag_fold["Xctx_id"][st0.indices]
                C_shk = st0.C_true.copy()
                C_shk[500:, m_idx_sp] *= 5.0
                is_shk = np.zeros(1500, dtype=bool)
                is_shk[500:] = True
                st_sp = StreamBatch(st0.indices, is_shk, st0.Q_true, C_shk, st0.Q_hat, st0.C_hat, st0.z_ood, st0.ens_std, "price_shock_5x", float(is_shk.mean()), seed + 300)
                r_frz = run_bicar_policy(st_sp, X_sp, b_sp, c0_sp, pc_sp, lam0_sp, pacer="pd_base", eta=0.02, mode="hier")
                r_cap = run_bicar_policy_guarded(st_sp, X_sp, b_sp, c0_sp, pc_sp, lam0_sp, pacer="pd_base", eta=0.02, mode="hier", max_single_mult=K_val)
                diffs_q.append(float(r_cap["mean_quality"] - r_frz["mean_quality"]))
                diffs_br.append(float(r_cap["budget_ratio"] - r_frz["budget_ratio"]))
                trig_rates.append(float(r_cap["single_cap_trigger_rate"]))
            key = f"SPROUT_5x_gpt4omini_bf0.12_K{int(K_val)}"
            non_invasiveness[key] = {
                "mean_delta_q_pp": float(np.mean(diffs_q) * 100.0),
                "max_abs_delta_q": float(np.max(np.abs(diffs_q))),
                "max_abs_delta_br": float(np.max(np.abs(diffs_br))),
                "mean_trigger_rate_pct": float(np.mean(trig_rates) * 100.0),
            }
            print(f"  {key:36s} | mean_dQ={non_invasiveness[key]['mean_delta_q_pp']:+.4f}pp | max|dQ|={non_invasiveness[key]['max_abs_delta_q']:.6f} | trigger={non_invasiveness[key]['mean_trigger_rate_pct']:.3f}%")

    elapsed = time.perf_counter() - t0
    print(f"  [Exp 2 done in {elapsed:.1f}s; bit_id_max_diff={bit_id_max_diff:.1e}, CSV parity={s3_max_diff:.1e}]")
    return {
        "config": {
            "dataset": "AutoBench-2026-10",
            "split_seed": 101,
            "n_complete_prompts": int(len(valid_ids)),
            "n_cal": int(len(cal_idx)),
            "n_test": int(len(te_idx)),
            "shock_models": ["Deepseek-v4-flash-0731", "Gpt-5.6-luna"],
            "shock_multipliers": [3.0, 5.0],
            "budget_fracs": [0.04, 0.10],
            "target_b_by_bf": {"0.04": b_04, "0.10": b_10},
            "T": T_ab,
            "t_shock": t_shk_ab,
            "primary_seeds": [0, 1, 2, 3, 4],
            "corroboration_seeds": all_seeds,
            "heavy_tail_outlier_gpt56_sol": {
                "cal_mean_cost_usd": sol_cal_mean,
                "cal_mean_over_b04": float(sol_cal_mean / b_04),
                "cal_mean_over_b10": float(sol_cal_mean / b_10),
                "test_mean_cost_usd": sol_te_mean,
                "test_max_single_prompt_usd": sol_te_max,
                "test_max_over_b04": float(sol_te_max / b_04),
                "test_max_pct_of_entire_1000q_budget_bf04": float(sol_te_max / (T_ab * b_04) * 100.0),
            },
        },
        "verification": {
            "guarded_wrapper_none_bit_identity_max_diff": float(bit_id_max_diff),
            "frozen_suite3_csv_parity_max_diff": float(s3_max_diff),
            "frozen_suite3_csv_rows_matched": int(len(m_s3)),
        },
        "elapsed_sec": elapsed,
        "summary_5seeds_all_8cells": summary_5seeds_all,
        "summary_5seeds_bf04": summary_5seeds_bf04,
        "summary_5seeds_bf10": summary_5seeds_bf10,
        "summary_5seeds_active_static_shock_luna_bf10": summary_5seeds_active,
        "summary_10seeds_all_8cells": summary_10seeds_all,
        "summary_10seeds_bf04": summary_10seeds_bf04,
        "non_invasiveness_contextual_benchmarks": non_invasiveness,
    }


def main() -> None:
    t_all = time.perf_counter()
    print("=== Agent A28: Isolated Problem Resolution Diagnostics (WR-C1 & WR-C2) ===")

    print("Loading RouterBench-0shot and preparing MBPP LODO fold (split_seed=101)...")
    t_load = time.perf_counter()
    rb0 = load_routerbench("0shot")
    rb_mbpp_fold = prepare_lodo_fold(rb0, ood_domain="MBPP", split_seed=101)
    print(f"  RouterBench MBPP fold ready in {time.perf_counter() - t_load:.1f}s.")

    exp1 = run_experiment_1_burst_phase_transition(rb_mbpp_fold)

    print("\nLoading SPROUT-o3mini RAGBench fold (split_seed=101) for non-invasiveness verification...")
    t_sp = time.perf_counter()
    sp = load_sprout_o3mini()
    sp_rag_fold = prepare_lodo_fold(sp, ood_domain="RAGBench", split_seed=101)
    print(f"  SPROUT RAGBench fold ready in {time.perf_counter() - t_sp:.1f}s.")

    exp2 = run_experiment_2_autobench_guards(rb_mbpp_fold, sp_rag_fold)

    total_elapsed = time.perf_counter() - t_all
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S+05:30"),
        "agent": "A28 (Root-Cause & Minimum-Change Problem Resolution Investigator)",
        "evidence_status": "OBSERVED",
        "isolation_verified": "Read-only imports from src/; outputs strictly inside validation/problem_resolution/",
        "total_elapsed_sec": float(total_elapsed),
        "experiment_1_wr_c2_burst_phase_transition": exp1,
        "experiment_2_wr_c1_autobench_guards": exp2,
    }

    out_path = Path(__file__).resolve().parent / "resolution_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nALL DIAGNOSTICS COMPLETE in {total_elapsed:.1f}s! Saved -> {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
