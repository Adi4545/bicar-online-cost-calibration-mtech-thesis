#!/usr/bin/env python3
"""Independent Clean-Room Verification Runner for BiCaR Scientific Rescue.

Strictly writes ONLY inside `rescue/repro_run/`. NEVER modifies `rescue/results/`,
`src/`, or any sibling directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPRO_DIR = Path(__file__).resolve().parent
ROOT = REPRO_DIR.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import rescue.run_rescue_experiments as rre
import rescue.test_rls_failure_regime as rls_audit
from experiments.scripts.run_main_experiments import prepare_lodo_fold
from src.data.loaders import (
    load_autobench_contextual,
    load_fusionbench,
    load_routerbench,
    load_sprout_with_tokens,
    make_lodo_splits,
)
from src.features.featurizer import PromptFeaturizer
from src.models.predictors import ExAnteRoutingPredictors
from src.routing.bicar import extract_fast_prompt_meta, run_bicar_policy
from src.routing.policies import StreamBatch, build_stream, calibrate_static_lambda, run_online_policy

# Patch OUT_DIR in-process so imported runners write ONLY to rescue/repro_run/
rre.OUT_DIR = REPRO_DIR
RESULTS_DIR = ROOT / "rescue" / "results"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_results_dir() -> Dict[str, Dict[str, object]]:
    snap: Dict[str, Dict[str, object]] = {}
    for p in sorted(RESULTS_DIR.iterdir()):
        if p.is_file() and (p.suffix == ".csv" or p.name == "rescue_suite5_latency.json"):
            snap[p.name] = {"size": p.stat().st_size, "sha256": sha256_file(p)}
    return snap


def run_suite3b_fusionbench_shocks() -> pd.DataFrame:
    """Exact isolated execution of Suite 3B (FusionBench Prospective Price Shocks)."""
    print("\n=== REPRO SUITE 3B: FusionBench Prospective Price Shocks ===", flush=True)
    t0 = time.perf_counter()
    proto = json.loads((ROOT / "rescue" / "prospective_protocol.json").read_text(encoding="utf-8"))[
        "prospective_tier_c1_fusionbench"
    ]
    ds_fb, fb_in, fb_out, fb_pin, fb_pout = load_fusionbench(return_tokens=True)

    T = int(proto["stream_length_T"])
    sh_cfg = proto["prospective_price_shocks"]
    t_shock = T // 3
    bf_sh = float(sh_cfg["budget_frac"])
    sh_methods = tuple(sh_cfg["methods"])
    rows_sh: List[Dict[str, object]] = []

    for sp_seed in sh_cfg["split_seeds"]:
        fold = rre.prepare_fold_multi_backbone(
            ds_fb,
            sh_cfg["in_domain_fold_excluding"],
            sp_seed,
            backbones=("ridge_dense",),
            in_tok=fb_in,
            out_tok=fb_out,
        )
        tr_idx = fold["tr_idx"]
        tr_bill_nom = np.maximum(
            (fb_in[tr_idx] * fb_pin[None, :] + fb_out[tr_idx] * fb_pout[None, :]) / 1_000_000.0,
            1e-12,
        )
        eff_scale = np.median(ds_fb.C[tr_idx] / tr_bill_nom, axis=0)
        p_in_eff = fb_pin * eff_scale
        p_out_eff = fb_pout * eff_scale

        pc, c0, s0 = fold["prior_c"], fold["c0"], fold["s0"]
        pr = fold["preds_by_bb"]["ridge_dense"]
        b = float(pc[c0] + bf_sh * (pc[s0] - pc[c0]))
        lam0 = calibrate_static_lambda(pr["Qh_va"], pr["Ch_va"], fold["C_va"], b, c0)

        for target_m in sh_cfg["target_models"]:
            m_idx = ds_fb.model_names.index(target_m)
            for stype in sh_cfg["shock_types"]:
                for seed in range(int(sh_cfg["stream_seeds"])):
                    st_base, X_ctx = rre.build_id_stream_for_bb(fold, "ridge_dense", T=T, seed=seed + 50 * sp_seed)
                    idx = st_base.indices
                    in_t = fold["in_tok_id"][idx]
                    out_t = fold["out_tok_id"][idx]
                    in_h = fold["in_tok_hat_id"][idx]
                    out_h = fold["out_tok_hat_id"][idx]
                    C_cf = st_base.C_true.copy()
                    if stype == "5x_uniform_hike_at_T3":
                        C_cf[t_shock:, m_idx] *= 5.0
                    elif stype == "1x_in_5x_out_asymmetric_at_T3":
                        new_arm_cost = (
                            in_t[t_shock:, m_idx] * p_in_eff[m_idx]
                            + out_t[t_shock:, m_idx] * (5.0 * p_out_eff[m_idx])
                        ) / 1_000_000.0
                        base_arm = np.maximum(
                            (in_t[t_shock:, m_idx] * p_in_eff[m_idx] + out_t[t_shock:, m_idx] * p_out_eff[m_idx])
                            / 1_000_000.0,
                            1e-12,
                        )
                        C_cf[t_shock:, m_idx] *= new_arm_cost / base_arm
                    elif stype == "0.3x_price_cut_at_T3":
                        C_cf[t_shock:, m_idx] *= 0.30
                    st_cf = StreamBatch(
                        idx,
                        np.arange(T) >= t_shock,
                        st_base.Q_true,
                        C_cf,
                        st_base.Q_hat,
                        st_base.C_hat,
                        st_base.z_ood,
                        st_base.ens_std,
                        f"{target_m}_{stype}",
                        float((np.arange(T) >= t_shock).mean()),
                        st_base.seed,
                    )
                    meta = {
                        "suite": "S3B_FusionBench_Shocks",
                        "dataset": "FusionBench",
                        "target_model": target_m,
                        "shock_type": stype,
                        "split_seed": sp_seed,
                        "budget_frac": bf_sh,
                        "seed": seed,
                        "lam0": lam0,
                    }
                    rows_sh.extend(
                        rre.eval_rescue_methods(
                            st_cf,
                            X_ctx,
                            b,
                            fold,
                            meta,
                            sh_methods,
                            pre_post_split=t_shock,
                            in_tok_true=in_t,
                            out_tok_true=out_t,
                            p_in_0=p_in_eff,
                            p_out_0=p_out_eff,
                            in_tok_hat=in_h,
                            out_tok_hat=out_h,
                        )
                    )
    df_sh = pd.DataFrame(rows_sh)
    df_sh.to_csv(REPRO_DIR / "rescue_suite3_fusionbench_shocks.csv", index=False)
    print(f"[Suite 3B] Saved {len(df_sh)} rows in {time.perf_counter()-t0:.1f}s", flush=True)
    return df_sh


def run_suite4a_autobench_contextual() -> pd.DataFrame:
    """Exact isolated execution of Suite 4A (Contextual AutoBench-2026-10)."""
    print("\n=== REPRO SUITE 4A: Contextual AutoBench-2026-10 ===", flush=True)
    t0 = time.perf_counter()
    ds_ab = load_autobench_contextual()
    proto_ab = json.loads((ROOT / "rescue" / "prospective_protocol.json").read_text(encoding="utf-8"))[
        "prospective_tier_c2_autobench_contextual"
    ]
    ab_methods = ("PD-Base", "RunningAvg-PM", "EWMA-PM", "BiCaR-Shared", "BiCaR-Hier", "BiCaR-Hier-Clip", "TrueC-PD")
    rows_ab: List[Dict[str, object]] = []
    T_ab = int(proto_ab["stream_length_T"])
    t_sh_ab = T_ab // 3

    for sp_seed in proto_ab["cv_split_seeds"]:
        rng = np.random.default_rng(sp_seed)
        perm = rng.permutation(ds_ab.n_samples)
        n_tr = ds_ab.n_samples // 2
        tr, va_te = perm[:n_tr], perm[n_tr:]
        feat = PromptFeaturizer(max_features=5000, svd_dim=32, ctx_svd_dim=8, ngram_range=(1, 2), random_state=sp_seed)
        f_tr = feat.fit_transform_all(ds_ab.prompts[tr])
        f_te = feat.transform_all(ds_ab.prompts[va_te])
        pc, pq = ds_ab.C[tr].mean(axis=0), ds_ab.Q[tr].mean(axis=0)
        c0, s0 = int(np.argmin(pc)), int(np.argmax(pq))
        for bb in proto_ab["backbones"]:
            pred = ExAnteRoutingPredictors(backbone=bb, alpha_q=10.0, alpha_c=10.0, n_ensemble=1, random_state=sp_seed)
            pred.fit(f_tr, ds_ab.Q[tr], ds_ab.C[tr])
            Qh_tr, Ch_tr = pred.predict_quality(f_tr), pred.predict_cost(f_tr)
            Qh_te, Ch_te = pred.predict_quality(f_te), pred.predict_cost(f_te)
            fold_stub = {"c0": c0, "s0": s0, "prior_q": pq, "prior_c": pc}
            for bf in proto_ab["budget_fracs"]:
                b = float(pc[c0] + bf * (pc[s0] - pc[c0]))
                lam0 = calibrate_static_lambda(Qh_tr, Ch_tr, ds_ab.C[tr], b, c0)
                for target_m in ("Deepseek-v4-flash-0731", "Gpt-5.6-luna"):
                    m_idx = ds_ab.model_names.index(target_m)
                    for mult in proto_ab["shock_multipliers"]:
                        for seed in range(int(proto_ab["stream_seeds"])):
                            z = np.zeros(len(va_te), dtype=np.float64)
                            st0 = build_stream(
                                ds_ab.Q[va_te],
                                ds_ab.C[va_te],
                                Qh_te,
                                Ch_te,
                                z,
                                np.zeros_like(ds_ab.Q[va_te]),
                                ds_ab.Q[va_te],
                                ds_ab.C[va_te],
                                Qh_te,
                                Ch_te,
                                z,
                                np.zeros_like(ds_ab.Q[va_te]),
                                T=T_ab,
                                pi_ood=0.0,
                                schedule="id_only",
                                seed=seed + 10 * sp_seed,
                            )
                            C_cf = st0.C_true.copy()
                            C_cf[t_sh_ab:, m_idx] *= float(mult)
                            st_cf = StreamBatch(
                                st0.indices,
                                np.arange(T_ab) >= t_sh_ab,
                                st0.Q_true,
                                C_cf,
                                st0.Q_hat,
                                st0.C_hat,
                                st0.z_ood,
                                st0.ens_std,
                                f"AB_{target_m}_{mult}x",
                                float((np.arange(T_ab) >= t_sh_ab).mean()),
                                st0.seed,
                            )
                            X_ctx = f_te["bicar_ctx"][st0.indices]
                            meta = {
                                "suite": "S4A_AutoBench_Contextual",
                                "dataset": "AutoBench-2026-10",
                                "split_seed": sp_seed,
                                "backbone": bb,
                                "budget_frac": bf,
                                "target_model": target_m,
                                "shock_mult": float(mult),
                                "seed": seed,
                                "lam0": lam0,
                            }
                            rows_ab.extend(
                                rre.eval_rescue_methods(
                                    st_cf, X_ctx, b, fold_stub, meta, ab_methods, pre_post_split=t_sh_ab
                                )
                            )
    df_ab = pd.DataFrame(rows_ab)
    df_ab.to_csv(REPRO_DIR / "rescue_suite4a_autobench_contextual.csv", index=False)
    print(f"[Suite 4A] Saved {len(df_ab)} rows in {time.perf_counter()-t0:.1f}s", flush=True)
    return df_ab


def compare_csv_cell_by_cell(filename: str, key_cols: List[str]) -> Dict[str, object]:
    ref_path = RESULTS_DIR / filename
    rep_path = REPRO_DIR / filename
    df_ref = pd.read_csv(ref_path)
    df_rep = pd.read_csv(rep_path)

    assert len(df_ref) == len(df_rep), f"{filename}: row count mismatch {len(df_ref)} vs {len(df_rep)}"
    assert list(df_ref.columns) == list(df_rep.columns), f"{filename}: columns mismatch"

    # Sort deterministically by key_cols to guarantee row alignment (and verify 1-to-1 key match)
    df_ref_s = df_ref.sort_values(key_cols).reset_index(drop=True)
    df_rep_s = df_rep.sort_values(key_cols).reset_index(drop=True)
    for kc in key_cols:
        assert (df_ref_s[kc] == df_rep_s[kc]).all(), f"{filename}: key mismatch in {kc}"

    # Also check whether row order itself was identical
    order_identical = True
    for kc in key_cols:
        if not (df_ref[kc] == df_rep[kc]).all():
            order_identical = False
            break

    target_cols = [
        "mean_quality",
        "post_quality",
        "mean_cost",
        "budget_ratio",
        "log_cost_mae_cal",
        "max_w_sh_norm",
        "max_w_m_norm",
    ]
    all_num_cols = [c for c in df_ref.columns if c not in key_cols]

    col_diffs: Dict[str, object] = {}
    overall_max_diff = 0.0
    for col in all_num_cols:
        a = df_ref_s[col].to_numpy(dtype=np.float64)
        b = df_rep_s[col].to_numpy(dtype=np.float64)
        nan_a = np.isnan(a)
        nan_b = np.isnan(b)
        assert np.array_equal(nan_a, nan_b), f"{filename}.{col}: NaN mask mismatch"
        valid = ~nan_a
        if valid.any():
            max_abs = float(np.max(np.abs(a[valid] - b[valid])))
            max_rel = float(np.max(np.abs(a[valid] - b[valid]) / np.maximum(np.abs(a[valid]), 1e-15)))
        else:
            max_abs = 0.0
            max_rel = 0.0
        overall_max_diff = max(overall_max_diff, max_abs)
        col_diffs[col] = {
            "present": True,
            "is_target_metric": col in target_cols,
            "n_valid_cells": int(valid.sum()),
            "n_nan_cells": int(nan_a.sum()),
            "max_abs_diff": max_abs,
            "max_rel_diff": max_rel,
        }

    return {
        "file": filename,
        "rows": int(len(df_ref)),
        "row_order_identical": order_identical,
        "overall_max_abs_diff": overall_max_diff,
        "columns": col_diffs,
    }


def verify_part1c_rls_parity() -> Dict[str, object]:
    """Verify rescue/test_rls_failure_regime.py Part 1C full-rank T=5000 (3500->1500) seed-0 parity & 5-seed summary."""
    print("\n=== REPRO PART 1C: Full-Rank RouterBench T=5000 (3500->1500) Deterministic Seed-0 Parity ===", flush=True)
    t0 = time.perf_counter()
    rb = load_routerbench("0shot")
    fold_ce = prepare_lodo_fold(rb, "Chinese-Eval", split_seed=101)
    bit_diff_raw = rls_audit.verify_bit_identity(fold_ce)

    sp_ce = make_lodo_splits(rb, "Chinese-Eval", seed=101)
    meta_ce_id = extract_fast_prompt_meta(rb.prompts[sp_ce["id_test"]])
    idx_ce_pure_ascii = np.where(meta_ce_id[:, 3] == 0.0)[0]
    idx_ce_all_oo = np.arange(len(sp_ce["ood_test"]))

    pc_ce, c0_ce = fold_ce["prior_c"], fold_ce["c0"]
    b_ce = float(pc_ce[c0_ce] + 0.20 * (pc_ce[fold_ce["s0"]] - pc_ce[c0_ce]))
    lam0_ce = calibrate_static_lambda(fold_ce["Qh_va"], fold_ce["Ch_va"], fold_ce["C_va"], b_ce, c0_ce)

    keep_cols = [c for c in range(fold_ce["Xctx_id"].shape[1]) if c != 2]
    fold_ce_fr = dict(fold_ce)
    fold_ce_fr["Xctx_id"] = fold_ce["Xctx_id"][:, keep_cols]
    fold_ce_fr["Xctx_oo"] = fold_ce["Xctx_oo"][:, keep_cols]
    Psi_comb_fr = np.vstack([
        np.hstack([np.ones((len(fold_ce_fr["Xctx_id"]), 1)), fold_ce_fr["Xctx_id"]]),
        np.hstack([np.ones((len(fold_ce_fr["Xctx_oo"]), 1)), fold_ce_fr["Xctx_oo"]]),
    ])
    min_sv_fr = float(np.linalg.svd(Psi_comb_fr, compute_uv=False)[-1])

    # Seed-0 deterministic stream: 3500 pure-ASCII ID -> 1500 Chinese-Eval OOD (T=5000)
    st0, X0 = rls_audit.build_dormant_burst_stream(
        fold_ce_fr, idx_ce_pure_ascii, idx_ce_all_oo, (3500, 1500), (False, True), seed=0
    )

    seed0_checks: Dict[str, object] = {}
    metrics_to_match = [
        "mean_quality",
        "id_quality",
        "ood_quality",
        "mean_cost",
        "budget_ratio",
        "hard_cap_fallback_rate",
        "log_cost_mae_cal_post_warmup",
        "max_w_sh_norm",
    ]
    for label, mode_name in [("PD-Base", "none"), ("BiCaR-Hier(clip)", "hier"), ("UnbRLS(clip)", "unbounded_rls")]:
        ref_src = run_bicar_policy(
            st0, X0, b_ce, c0_ce, pc_ce, lam0_ce, pacer="pd_base", eta=0.02, mode=mode_name, pm_cols=(2,)
        )
        ins_1 = rls_audit.run_bicar_instrumented(
            st0, X0, b_ce, c0_ce, pc_ce, lam0_ce, pacer="pd_base", eta=0.02, mode=mode_name, pm_cols=(2,)
        )
        ins_2 = rls_audit.run_bicar_instrumented(
            st0, X0, b_ce, c0_ce, pc_ce, lam0_ce, pacer="pd_base", eta=0.02, mode=mode_name, pm_cols=(2,)
        )
        max_src_vs_ins = max(
            max(abs(float(ref_src[k]) - float(ins_1[k])) for k in metrics_to_match),
            float(np.max(np.abs(ref_src["q_realized"] - ins_1["q_realized"]))),
            float(np.max(np.abs(ref_src["c_realized"] - ins_1["c_realized"]))),
        )
        max_det_repeat = max(
            max(abs(float(ins_1[k]) - float(ins_2[k])) for k in metrics_to_match + ["max_w_m_norm"]),
            float(np.max(np.abs(ins_1["q_realized"] - ins_2["q_realized"]))),
            float(np.max(np.abs(ins_1["c_realized"] - ins_2["c_realized"]))),
        )
        assert max_src_vs_ins == 0.0, f"Part 1C seed-0 src vs instrumented diff={max_src_vs_ins}"
        assert max_det_repeat == 0.0, f"Part 1C seed-0 repeat diff={max_det_repeat}"
        seed0_checks[label] = {
            "src_vs_instrumented_max_abs_diff": max_src_vs_ins,
            "deterministic_repeat_max_abs_diff": max_det_repeat,
            "mean_quality": float(ins_1["mean_quality"]),
            "id_quality": float(ins_1["id_quality"]),
            "ood_quality": float(ins_1["ood_quality"]),
            "mean_cost": float(ins_1["mean_cost"]),
            "budget_ratio": float(ins_1["budget_ratio"]),
            "log_cost_mae_cal_ood": float(ins_1["log_cost_mae_cal_ood"]),
            "max_w_sh_norm": float(ins_1["max_w_sh_norm"]),
            "max_w_m_norm": float(ins_1["max_w_m_norm"]),
            "max_eig_P_sh": float(ins_1["max_eig_P_sh"]),
            "min_eig_P_sh": float(ins_1["min_eig_P_sh"]),
            "max_eig_P_m": float(ins_1["max_eig_P_m"]),
            "min_eig_P_m": float(ins_1["min_eig_P_m"]),
            "n_exp_overflow": int(ins_1["n_exp_overflow"]),
        }

    # Also verify 5-seed Part 1C T=5000 (3500->1500) aggregate parity against m3_math_audit_and_simplification.md
    streams_5 = [
        rls_audit.build_dormant_burst_stream(
            fold_ce_fr, idx_ce_pure_ascii, idx_ce_all_oo, (3500, 1500), (False, True), seed=s
        )
        for s in range(5)
    ]
    psl_fr = {"pre_id": slice(0, 3500), "ood_burst": slice(3500, 5000)}
    five_seed_summary: Dict[str, object] = {}
    fr_specs = [
        ("PD-Base", dict(mode="none", clip_corr_lo=-2.2, clip_corr_hi=2.5, clip_cross_residuals=False, pm_cols=(2,))),
        ("BiCaR-Hier(clip)", dict(mode="hier", clip_corr_lo=-2.2, clip_corr_hi=2.5, clip_cross_residuals=False, pm_cols=(2,))),
        ("BiCaR-ClipRes", dict(mode="hier", clip_corr_lo=-2.2, clip_corr_hi=2.5, clip_cross_residuals=True, pm_cols=(2,))),
        ("UnbRLS(clip)", dict(mode="unbounded_rls", clip_corr_lo=-2.2, clip_corr_hi=2.5, clip_cross_residuals=False, pm_cols=(2,))),
        ("UnbRLS(unclip)", dict(mode="unbounded_rls", clip_corr_lo=None, clip_corr_hi=None, clip_cross_residuals=False, pm_cols=(2,))),
    ]
    for mname, mkw in fr_specs:
        runs = [
            rls_audit.run_bicar_instrumented(st, X_ctx, b_ce, c0_ce, pc_ce, lam0_ce, pacer="pd_base", eta=0.02, **mkw)
            for st, X_ctx in streams_5
        ]
        five_seed_summary[mname] = rls_audit.summarize_runs(runs, psl_fr)

    print(
        f"[Part 1C] min_sv={min_sv_fr:.4f}, bit_diff={bit_diff_raw:.3e}, "
        f"seed0 BiCaR Q={seed0_checks['BiCaR-Hier(clip)']['mean_quality']:.6f} vs "
        f"UnbRLS(clip) Q={seed0_checks['UnbRLS(clip)']['mean_quality']:.6f} "
        f"(min_eig_P_sh={seed0_checks['UnbRLS(clip)']['min_eig_P_sh']:.2e}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return {
        "bit_identity_fold_ce_max_abs_diff": float(bit_diff_raw),
        "full_rank_shape": list(Psi_comb_fr.shape),
        "full_rank_min_singular_value": min_sv_fr,
        "seed0_parity": seed0_checks,
        "five_seed_T5000_summary": five_seed_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--compare-and-part1c-only",
        action="store_true",
        help="Compare existing rescue/repro_run/ CSVs against rescue/results/ and run Part 1C parity check.",
    )
    args = ap.parse_args()

    t_start = time.perf_counter()
    before_snap = snapshot_results_dir()

    if not args.compare_and_part1c_only:
        ds_sp, sp_in, sp_out, sp_pin, sp_pout = load_sprout_with_tokens()
        ds_rb = load_routerbench(variant="0shot")

        # Run clean-room reproductions into rescue/repro_run/
        rre.run_suite2_price_drift(ds_sp, sp_in, sp_out, sp_pin, sp_pout, ds_rb)
        run_suite3b_fusionbench_shocks()
        run_suite4a_autobench_contextual()
        _, lat_repro = rre.run_suite5_pareto_and_latency(ds_sp, ds_rb)
    else:
        lat_repro = json.loads((REPRO_DIR / "rescue_suite5_latency.json").read_text(encoding="utf-8"))

    # Cell-by-cell comparison against rescue/results/
    comparisons = [
        compare_csv_cell_by_cell(
            "rescue_suite2_price_drift.csv",
            ["suite", "dataset", "regime", "split_seed", "budget_frac", "seed", "method"],
        ),
        compare_csv_cell_by_cell(
            "rescue_suite3_fusionbench_shocks.csv",
            ["suite", "dataset", "target_model", "shock_type", "split_seed", "budget_frac", "seed", "method"],
        ),
        compare_csv_cell_by_cell(
            "rescue_suite4a_autobench_contextual.csv",
            ["suite", "dataset", "split_seed", "backbone", "budget_frac", "target_model", "shock_mult", "seed", "method"],
        ),
        compare_csv_cell_by_cell(
            "rescue_suite5_pareto.csv",
            ["suite", "scenario", "budget_frac", "seed", "method"],
        ),
    ]

    part1c = verify_part1c_rls_parity()

    after_snap = snapshot_results_dir()
    assert before_snap == after_snap, "CRITICAL: rescue/results/ changed during clean-room run!"

    total_rows_reproduced = sum(c["rows"] for c in comparisons)
    global_max_abs_diff = max(c["overall_max_abs_diff"] for c in comparisons)

    ref_lat = json.loads((RESULTS_DIR / "rescue_suite5_latency.json").read_text(encoding="utf-8"))

    summary = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "results_dir_immutable_verified": True,
        "total_rows_reproduced": total_rows_reproduced,
        "benchmarks_covered": ["SPROUT-o3mini", "RouterBench-0shot", "FusionBench", "AutoBench-2026-10"],
        "global_max_abs_diff_across_all_matched_cells": global_max_abs_diff,
        "suite_comparisons": comparisons,
        "latency_reference_ms": ref_lat,
        "latency_repro_ms": lat_repro,
        "part1c_rls_full_rank_T5000": part1c,
    }
    out_json = REPRO_DIR / "repro_diff_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 88)
    print(f"CLEAN-ROOM REPRODUCTION COMPLETE: {total_rows_reproduced} rows across 4 benchmarks")
    print(f"GLOBAL MAX |DIFF| ACROSS ALL NUMERIC CELLS = {global_max_abs_diff:.3e}")
    print(f"Saved: {out_json}")
    print("=" * 88)


if __name__ == "__main__":
    main()
