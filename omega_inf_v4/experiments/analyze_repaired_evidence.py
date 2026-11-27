"""Reaggregate preserved v4 CSVs with explicit spend support and dependence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


OMEGA = Path(__file__).resolve().parents[1]
CAUSAL_KEYS = ["dataset", "fold", "regime", "is_lodo", "has_shock", "T", "backbone"]
FACTORIAL_KEYS = ["dataset", "ood_domain", "suite", "regime", "split_seed", "T", "backbone", "controller"]
TOURNAMENT_KEYS = ["dataset", "suite", "fold", "regime", "split_seed", "T"]


def shared_spend_contrast(curve, weights):
    """Integrate a linear contrast on one shared interval, without extrapolation."""
    points = {}
    for name in weights:
        arm = curve.loc[curve.method == name, ["mean_cost", "mean_quality"]].dropna()
        if not np.isfinite(arm.to_numpy()).all():
            return None
        # At duplicate spend points an achievable higher score dominates.
        arm = arm.groupby("mean_cost", as_index=False).mean_quality.max()
        if len(arm) < 2:
            return None
        points[name] = arm.mean_cost.to_numpy(), arm.mean_quality.to_numpy()
    low = max(spend[0] for spend, _ in points.values())
    high = min(spend[-1] for spend, _ in points.values())
    if high <= low + 1e-12:
        return None
    knots = [np.array([low, high])]
    knots.extend(spend[(spend > low) & (spend < high)] for spend, _ in points.values())
    x = np.unique(np.concatenate(knots))
    y = sum(weights[name] * np.interp(x, spend, quality) for name, (spend, quality) in points.items())
    integral = np.sum(np.diff(x) * (y[1:] + y[:-1]) * 0.5)
    return {"effect_pp": float(100.0 * integral / (high - low)), "spend_low": float(low), "spend_high": float(high)}


def contrast_rows(frame, keys, weights):
    rows = []
    for values, curve in frame.groupby(keys, sort=True, dropna=False):
        record = dict(zip(keys, values))
        contrast = shared_spend_contrast(curve, weights)
        if contrast is None:
            rows.append({**record, "supported": False})
        else:
            rows.append({**record, "supported": True, **contrast})
    return pd.DataFrame(rows)


def describe(rows):
    observed = rows.loc[rows.supported]
    if observed.empty:
        return {"curves": len(rows), "supported": 0}
    by_family = observed.groupby("dataset").effect_pp.mean()
    return {
        "curves": len(rows),
        "supported": len(observed),
        "positive": int((observed.effect_pp > 0).sum()),
        "curve_weighted_pp": float(observed.effect_pp.mean()),
        "family_mean_pp": by_family.to_dict(),
        "leave_one_family_out_pp": {
            key: float(by_family.drop(key).mean()) for key in by_family.index if len(by_family) > 1
        },
        "median_spend_overlap_usd_per_query": float((observed.spend_high - observed.spend_low).median()),
    }


def retrospective_tost(effects, margin=0.30):
    """Exploratory paired cluster-mean TOST. Never treats missing support as zero."""
    effects = np.asarray(effects, dtype=float)
    effects = effects[np.isfinite(effects)]
    count = len(effects)
    result = {"n": count, "margin_pp": margin, "status": "retrospective"}
    if count < 2:
        return result
    mean = float(effects.mean())
    se = float(effects.std(ddof=1) / np.sqrt(count))
    lower, upper = mean + student_t.ppf([0.05, 0.95], count - 1) * se
    if se == 0:
        p_value = 0.0 if -margin < mean < margin else 1.0
    else:
        p_value = max(student_t.sf((mean + margin) / se, count - 1), student_t.cdf((mean - margin) / se, count - 1))
    return {**result, "effect_pp": mean, "ci90_pp": [float(lower), float(upper)], "p_tost": float(p_value),
            "within_margin_under_model": bool(p_value < 0.05)}


def audit(out_dir):
    manifest = json.loads((OMEGA / "config/artifact_manifest_v4.json").read_text())
    inputs = {}
    for artifact in sorted((OMEGA / "results").glob("*.csv")):
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
        recorded = manifest["files"][f"omega_inf_v4/results/{artifact.name}"]["sha256"]
        if digest != recorded:
            raise ValueError(f"archive hash mismatch: {artifact.name}")
        inputs[artifact.name] = digest
    expected = {Path(name).name for name in manifest["files"] if name.startswith("omega_inf_v4/results/") and name.endswith(".csv")}
    if inputs.keys() != expected:
        raise ValueError(f"missing archive CSVs: {sorted(expected - inputs.keys())}")
    out_dir.mkdir(parents=True, exist_ok=False)
    causal = pd.read_csv(OMEGA / "results/causal_bottleneck_v4.csv", keep_default_na=False, na_values=[""])
    factorial = pd.read_csv(OMEGA / "results/factorial_2x3_eval.csv", keep_default_na=False)
    tournament = pd.read_csv(OMEGA / "results/quality_tournament_eval.csv", keep_default_na=False)
    comparison = {
        "quality": {"EWMA_BestTrainQ_TunedCtrl": 1, "EWMA_OldQ_HorizonCtrl": -1},
        "pacing": {"EWMA_OldQ_HorizonCtrl": 1, "EWMA_OldQ_OldCtrl": -1},
        "ewma_on_extra_trees": {"EWMA_BestTrainQ_TunedCtrl": 1, "OldPredC_BestTrainQ_TunedCtrl": -1},
        "quality_by_ewma": {"EWMA_BestTrainQ_TunedCtrl": 1, "OldPredC_BestTrainQ_TunedCtrl": -1,
                            "EWMA_OldQ_HorizonCtrl": -1, "OldPredC_OldQ_HorizonCtrl": 1},
    }
    result = {"input_sha256": inputs, "causal_status": "retrospective; original budget knots may use different workloads"}
    for name, weights in comparison.items():
        rows = contrast_rows(causal, CAUSAL_KEYS, weights)
        rows.to_csv(out_dir / f"{name}_support.csv", index=False)
        result[name] = describe(rows)
        if name == "quality":
            result["quality_ridge_only"] = describe(rows.loc[rows.backbone == "ridge_dense"])
    uncalibrated = tournament.loc[tournament.calibrator == "none"].rename(columns={"predictor": "method"})
    for baseline in ("Ridge-Dense", "Domain-Mean", "Global-Mean"):
        rows = contrast_rows(uncalibrated, TOURNAMENT_KEYS, {"ExtraTreesRegressor": 1, baseline: -1})
        rows.to_csv(out_dir / f"tournament_{baseline}_support.csv", index=False)
        result[f"tournament_vs_{baseline}"] = describe(rows)
    core = factorial.loc[(factorial.guard == "NoGuard") & (factorial.is_tight == 0)
                         & (factorial.split_seed == 202) & factorial.controller.isin(["pd_damped", "horizon_sqrt"])]
    for cal in ("EWMA-PM", "BiCaR-Shared"):
        parts = []
        for controller, rows in core.groupby("controller"):
            parts.append(contrast_rows(rows, FACTORIAL_KEYS, {f"{cal}|{controller}": 1, f"PD-Base|{controller}": -1}))
        detail = pd.concat(parts, ignore_index=True)
        detail.to_csv(out_dir / f"tost_{cal}_support.csv", index=False)
        valid = detail.loc[detail.supported]
        cluster_effects = valid.groupby(["dataset", "ood_domain"]).effect_pp.mean()
        family_effects = cluster_effects.groupby(level="dataset").mean()
        result[f"tost_{cal}"] = {
            "domain_clusters": retrospective_tost(cluster_effects),
            "family_sensitivity": retrospective_tost(family_effects),
            "family_effect_pp": family_effects.to_dict(),
            "support": describe(detail),
            "comparison": "tuned controller, seed 202, same-calibrator pair support; reused dataset domains",
        }
    lp = causal.loc[causal.method == "OfflineLP_TrueCQ"]
    result["archived_lp"] = {"rows": len(lp), "mean_ratio_gt_1_00005": int((lp.budget_ratio > 1.00005).sum()),
                             "mean_ratio_gt_1_05": int((lp.budget_ratio > 1.05).sum()),
                             "max_mean_ratio": float(lp.budget_ratio.max()), "max_reported_trace_ratio": float(lp.max_br.max())}
    risk = factorial.groupby(["is_tight", "method"], as_index=False).agg(
        evaluations=("budget_ratio", "size"), mean_ratio=("budget_ratio", "mean"),
        max_ratio=("max_br", "max"), mean_exceedance_pct=("pct_gt_105", "mean"),
        mean_fallback=("fb_rate", "mean"),
    )
    risk.to_csv(out_dir / "fixed_target_risk.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path, help="new directory for the audit output")
    args = parser.parse_args()
    print(json.dumps(audit(args.out_dir), indent=2, allow_nan=False))
