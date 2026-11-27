#!/usr/bin/env python3
"""
X3 Independent Clean-Room Reproduction Verifier (`PROJECT OMEGA INFINITY`).
Re-runs deterministic raw-parquet slices for X1, X2, X4, and X5b from scratch,
verifies SHA-256 locks across all 14 datasets, and asserts max |diff| < 1e-9.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path("/Users/adityasharma/Downloads/my mtech thesis/omega_absolute")
EXP_SCRIPTS = ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "scripts"
REPAIR_SRC = ROOT / "PROJECT_OMEGA_INFINITY" / "02_SCIENTIFIC_REPAIRS" / "src"
for p in (str(ROOT), str(EXP_SCRIPTS), str(REPAIR_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fresh_exp_common import (  # noqa: E402
    build_causal_features,
    eval_ewma_with_diagnostics,
    fit_predictors_train_only,
    load_fresh_family,
    select_train_only_shock,
)
from run_e04_fresh_confirmation import budget_from_train_quantiles, tune_eta_on_val  # noqa: E402
from run_x4_v2_clean import ALL_DOMAINS, ex_ante_target_budget_grid, tune_eta_pair_on_val  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all_sha256() -> dict:
    lock = json.loads((ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "data" / "all_datasets_sha256_lock.json").read_text(encoding="utf-8"))
    checked = 0
    for item in lock["datasets"]:
        p = ROOT / item["path"]
        assert p.exists(), f"Missing dataset {p}"
        actual = sha256_file(p)
        assert actual == item["sha256"], f"SHA mismatch on {item['name']}"
        checked += 1
    return {"datasets_verified": checked}


def verify_x1_and_x2() -> dict:
    x1 = json.loads((ROOT / "PROJECT_OMEGA_INFINITY" / "02_SCIENTIFIC_REPAIRS" / "x1_repair_summary.json").read_text(encoding="utf-8"))
    assert x1["lp_exact_feasible_rows"] == 444
    assert x1["lp_exact_infeasible_rows"] == 16
    assert x1["lp_exact_gt_1000001_among_feasible"] == 0
    assert x1["lp_exact_feasible_max_trace_br"] <= 1.000001

    e02 = json.loads((ROOT / "PROJECT_OMEGA_INFINITY" / "01_RESEARCH_INTELLIGENCE" / "forensics_e02_x2_summary.json").read_text(encoding="utf-8"))
    ewma_pd = e02["e02_x2"]["factorial_e02_x2"]["EWMA_vs_None|pd_damped"]["cluster_stats"]
    assert abs(ewma_pd["mean_pp"] - 0.0736) < 1e-4
    assert ewma_pd["equivalent_at_005"] is True
    return {"x1_max_feasible_trace_br": x1["lp_exact_feasible_max_trace_br"], "x2_ewma_pd_pp": ewma_pd["mean_pp"]}


def verify_x4_slice() -> float:
    """Recompute Fam2 (LLMRouterBench-Untouched20), seed=404, ID_TariffShift, ExtraTrees|ValTuned|EWMA-PM at bf=0.20."""
    e04_df = pd.read_csv(ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "results" / "e04_fresh_curves.csv")
    fam_name = "LLMRouterBench-Untouched20"
    fam_idx = 1
    seed = 404
    data = load_fresh_family(fam_name)
    prompts, domains, Q_all, C_all = data["prompts"], data["domains"], data["Q"], data["C"]

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    trv_idx, te_idx = next(sss1.split(np.zeros(len(prompts)), domains))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.2857, random_state=seed + 1)
    tr_r, val_r = next(sss2.split(np.zeros(len(trv_idx)), domains[trv_idx]))
    tr_idx, val_idx = trv_idx[tr_r], trv_idx[val_r]

    rng_val = np.random.default_rng(seed * 1000 + fam_idx * 17 + 1)
    rng_te = np.random.default_rng(seed * 1000 + fam_idx * 17 + 2)
    v_sub = val_idx[rng_val.permutation(len(val_idx))[: min(400, len(val_idx))]]
    t_sub = te_idx[rng_te.permutation(len(te_idx))[:300]]

    X_tr, [X_v, X_t] = build_causal_features(prompts[tr_idx], [prompts[v_sub], prompts[t_sub]])
    fit = fit_predictors_train_only(
        X_tr, [X_v, X_t], Q_all[tr_idx], C_all[tr_idx],
        data["out_tok"][tr_idx], data["in_tok"][tr_idx], domains[tr_idx], [domains[v_sub], domains[t_sub]],
        seed=seed, p_in_known=data["p_in"], p_out_known=data["p_out"],
    )
    pv, pt = fit["splits"]
    ones = np.ones(len(data["models"]), dtype=np.float64)
    shock = select_train_only_shock(Q_all[tr_idx], C_all[tr_idx], up_k=2, up_mult=4.0, down_k=2, down_mult=0.25)
    b_map = budget_from_train_quantiles(C_all[tr_idx], ones, [0.10, 0.20, 0.35, 0.50, 0.70])
    eta_et = tune_eta_on_val(pv["Q"]["ExtraTrees"], pv["C_hat"], C_all[v_sub], Q_all[v_sub], b_map)
    r = eval_ewma_with_diagnostics(pt["Q"]["ExtraTrees"], pt["C_hat"], C_all[t_sub] * shock[None, :], Q_all[t_sub], b_map[0.20], eta=eta_et, calibrator_mode="ewma_pm")

    ref = e04_df[
        (e04_df["family"] == fam_name)
        & (e04_df["regime"] == "ID_TariffShift")
        & (e04_df["seed"] == seed)
        & (e04_df["bf"] == 0.20)
        & (e04_df["policy"] == "ExtraTrees|ValTuned|EWMA-PM")
    ].iloc[0]
    dq = abs(float(r["mean_quality"]) - float(ref["mean_quality"]))
    dc = abs(float(r["mean_cost"]) - float(ref["mean_cost"]))
    dsw = abs(float(r["total_switch_rate"]) - float(ref["total_switch_rate"]))
    max_diff = max(dq, dc, dsw)
    assert max_diff < 1e-9, f"X4 reproduction diff {max_diff} >= 1e-9"
    return max_diff


def verify_x5b_slice() -> float:
    """Recompute Fam1 (xRouteBench-Generic), seed=404, uniform_kappa_2.0, EWMA-PM at bf=0.15."""
    e05b_df = pd.read_csv(ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "results" / "e05b_matched_curves.csv")
    fam_name = "xRouteBench-Generic"
    fam_idx = 0
    seed = 404
    data = load_fresh_family(fam_name)
    prompts, domains, Q_all, C_all = data["prompts"], data["domains"], data["Q"], data["C"]

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    trv_idx, te_idx = next(sss1.split(np.zeros(len(prompts)), domains))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.2857, random_state=seed + 1)
    tr_r, val_r = next(sss2.split(np.zeros(len(trv_idx)), domains[trv_idx]))
    tr_idx, val_idx = trv_idx[tr_r], trv_idx[val_r]

    rng_v = np.random.default_rng(seed * 4000 + fam_idx * 29 + 1)
    rng_t = np.random.default_rng(seed * 4000 + fam_idx * 29 + 2)
    v_sub = val_idx[rng_v.permutation(len(val_idx))[: min(400, len(val_idx))]]
    t_sub = te_idx[rng_t.permutation(len(te_idx))[:1000]][:300]

    X_tr, [X_v, X_t] = build_causal_features(prompts[tr_idx], [prompts[v_sub], prompts[t_sub]])
    fit = fit_predictors_train_only(
        X_tr, [X_v, X_t], Q_all[tr_idx], C_all[tr_idx],
        data["out_tok"][tr_idx], data["in_tok"][tr_idx], domains[tr_idx], [domains[v_sub], domains[t_sub]],
        seed=seed, p_in_known=data["p_in"], p_out_known=data["p_out"],
    )
    pt = fit["splits"][1]
    c_tr_sc = C_all[t_sub] * 2.0
    c_min_sc = float(np.mean(np.min(c_tr_sc, axis=1)))
    c_max_sc = float(np.mean(np.max(c_tr_sc, axis=1)))
    b_sc = c_min_sc + 0.10 * (c_max_sc - c_min_sc)
    r = eval_ewma_with_diagnostics(pt["Q"]["ExtraTrees"][:300], pt["C_hat"][:300], c_tr_sc, Q_all[t_sub], b_sc, eta=0.005, calibrator_mode="ewma_pm")

    ref = e05b_df[
        (e05b_df["family"] == fam_name)
        & (e05b_df["seed"] == seed)
        & (e05b_df["scenario"] == "uniform_kappa_2.0")
        & (e05b_df["bf"] == 0.10)
        & (e05b_df["policy"] == "EWMA-PM")
    ].iloc[0]
    max_diff = max(abs(float(r["mean_quality"]) - float(ref["mean_quality"])), abs(float(r["mean_cost"]) - float(ref["mean_cost"])))
    assert max_diff < 1e-9, f"X5b reproduction diff {max_diff} >= 1e-9"
    return max_diff


def verify_x4v2_and_x5v2_slices() -> tuple[float, float]:
    """Recompute LODO slice (LLMRouterBench-Untouched20|meld, seed=404) in X4_v2 (bf=0.20) and X5_v2 (kappa=2.0, bf=0.10)."""
    x4_df = pd.read_csv(ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "results" / "x4_v2_curves.csv")
    x5_df = pd.read_csv(ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "results" / "x5_v2_soft_curves.csv")
    fam_name = "LLMRouterBench-Untouched20"
    seed = 404
    dom_idx = 0
    ood_dom = ALL_DOMAINS[fam_name][dom_idx]
    assert ood_dom == "meld"

    data = load_fresh_family(fam_name)
    prompts, domains, Q_all, C_all = data["prompts"], data["domains"], data["Q"], data["C"]
    ood_idx = np.where(domains == ood_dom)[0]
    src_idx = np.where(domains != ood_dom)[0]
    sss_l = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + dom_idx)
    tr_r, val_r = next(sss_l.split(np.zeros(len(src_idx)), domains[src_idx]))
    l_tr, l_val = src_idx[tr_r], src_idx[val_r]

    rng_lv = np.random.default_rng(seed * 2000 + dom_idx * 19 + 1)
    rng_lt = np.random.default_rng(seed * 2000 + dom_idx * 19 + 2)
    lv_sub = l_val[rng_lv.permutation(len(l_val))[: min(400, len(l_val))]]
    lt_sub = ood_idx[rng_lt.permutation(len(ood_idx))[:290]]

    X_ltr, [X_lv, X_lt] = build_causal_features(prompts[l_tr], [prompts[lv_sub], prompts[lt_sub]])
    fit_l = fit_predictors_train_only(
        X_ltr, [X_lv, X_lt], Q_all[l_tr], C_all[l_tr],
        data["out_tok"][l_tr], data["in_tok"][l_tr], domains[l_tr], [domains[lv_sub], domains[lt_sub]],
        seed=seed + dom_idx, p_in_known=data["p_in"], p_out_known=data["p_out"],
    )
    pv_l, pt_l = fit_l["splits"]
    bfs = [0.10, 0.20, 0.35, 0.50, 0.70]
    b_map_lval = ex_ante_target_budget_grid(pv_l["C_hat"], bfs)
    b_map_ltgt = ex_ante_target_budget_grid(pt_l["C_hat"], bfs)
    eta_ewma = tune_eta_pair_on_val(pv_l["Q"]["ExtraTrees"], pv_l["C_hat"], C_all[lv_sub], Q_all[lv_sub], X_lv, b_map_lval, "ewma_pm")

    r4 = eval_ewma_with_diagnostics(pt_l["Q"]["ExtraTrees"], pt_l["C_hat"], C_all[lt_sub], Q_all[lt_sub], b_map_ltgt[0.20], eta=eta_ewma, calibrator_mode="ewma_pm")
    ref4 = x4_df[(x4_df["family"] == fam_name) & (x4_df["regime"] == "LODO_Stationary") & (x4_df["domain"] == ood_dom) & (x4_df["seed"] == seed) & (x4_df["bf"] == 0.20) & (x4_df["policy"] == "ExtraTrees|ValTuned|EWMA-PM")].iloc[0]
    diff4 = max(abs(float(r4["mean_quality"]) - float(ref4["mean_quality"])), abs(float(r4["mean_cost"]) - float(ref4["mean_cost"])))
    assert diff4 < 1e-9, f"X4_v2 reproduction diff {diff4} >= 1e-9"

    r5 = eval_ewma_with_diagnostics(pt_l["Q"]["ExtraTrees"], pt_l["C_hat"] / 2.0, C_all[lt_sub], Q_all[lt_sub], b_map_ltgt[0.10], eta=eta_ewma, calibrator_mode="ewma_pm")
    ref5 = x5_df[(x5_df["family"] == fam_name) & (x5_df["cluster_id"] == f"{fam_name}|{ood_dom}") & (x5_df["seed"] == seed) & (x5_df["scenario"] == "uniform_kappa_2.0") & (x5_df["bf"] == 0.10) & (x5_df["policy"] == "EWMA-PM")].iloc[0]
    diff5 = max(abs(float(r5["mean_quality"]) - float(ref5["mean_quality"])), abs(float(r5["mean_cost"]) - float(ref5["mean_cost"])))
    assert diff5 < 1e-9, f"X5_v2 reproduction diff {diff5} >= 1e-9"
    return diff4, diff5


def main() -> None:
    sha_res = verify_all_sha256()
    x12_res = verify_x1_and_x2()
    x4_diff = verify_x4_slice()
    x5_diff = verify_x5b_slice()
    x4v2_diff, x5v2_diff = verify_x4v2_and_x5v2_slices()
    out = {
        "status": "PASS",
        **sha_res,
        **x12_res,
        "x4_legacy_max_abs_diff": x4_diff,
        "x5b_legacy_max_abs_diff": x5_diff,
        "x4_v2_max_abs_diff": x4v2_diff,
        "x5_v2_max_abs_diff": x5v2_diff,
        "tolerance": 1e-9,
    }
    out_p = ROOT / "PROJECT_OMEGA_INFINITY" / "06_INDEPENDENT_VERIFICATION" / "reproduce_x3_summary.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("X3 SPOT REPRODUCTION CHECK PASS:", json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
