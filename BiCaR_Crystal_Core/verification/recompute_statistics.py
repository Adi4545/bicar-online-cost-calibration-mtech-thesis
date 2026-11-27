"""Independent audit of saved curves. No imports from the research implementation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE
INPUTS = HERE / "stat_inputs"
EWMA = "ExtraTrees|ValTuned|EWMA-PM"
NONE = "ExtraTrees|ValTuned|None"
BICAR = "ExtraTrees|ValTuned|BiCaR-Shared"
BASE = "ExtraTrees|PD_Base002|None"
SIMPLE = "BestSimple|ValTuned|None"


def index_checksum(path):
    data = path.read_bytes()
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "git_blob_sha1": hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest(),
    }


def curve_averages(curves, *, monotone=True, grid=False):
    """Integrate piecewise-linear curves over intersecting observed spending."""
    knots = {}
    for name, points in curves.items():
        finite = points.replace([np.inf, -np.inf], np.nan).dropna()
        series = finite.groupby("mean_cost").mean_quality.max().sort_index()
        if len(series) < 2:
            return None
        values = series.to_numpy()
        knots[name] = series.index.to_numpy(), np.maximum.accumulate(values) if monotone else values
    low = max(x[0] for x, _ in knots.values())
    high = min(x[-1] for x, _ in knots.values())
    if high <= low + 1e-12:
        return None
    if grid:
        points = np.linspace(low, high, 201)
        return {key: 100 * np.interp(points, x, y).mean() for key, (x, y) in knots.items()}
    points = np.unique(np.concatenate(([low, high], *(x[(low < x) & (x < high)] for x, _ in knots.values()))))
    midpoints = (points[:-1] + points[1:]) / 2
    return {key: 100 * np.dot(np.interp(midpoints, x, y), np.diff(points)) / (high - low)
            for key, (x, y) in knots.items()}


def delta_by_cell(rows, expression, *, support=(), monotone=True, grid=False):
    policies = list(dict.fromkeys((*expression.keys(), *support)))
    outcomes = {}
    exclusions = []
    for keys, group in rows.groupby(["cluster_id", "seed"]):
        values = curve_averages(
            {k: group.loc[group.policy == k, ["mean_cost", "mean_quality"]] for k in policies},
            monotone=monotone, grid=grid,
        )
        if values is None:
            exclusions.append([keys[0], int(keys[1])])
        else:
            outcomes[keys] = sum(values[policy] * weight for policy, weight in expression.items())
    return outcomes, exclusions


def aggr(cells):
    if not cells:
        return {}
    data = pd.Series(cells).groupby(level=0).mean()
    family = data.groupby(lambda key: key.split("|")[0]).mean()
    scores = data.to_numpy()
    bootstrap = np.random.default_rng(20261127).integers(0, len(scores), size=(2000, len(scores)))
    se = stats.sem(scores)
    confidence = np.percentile(scores[bootstrap].mean(axis=1), [2.5, 97.5]) if len(scores) > 1 else [None, None]

    def tost(margin):
        if len(scores) < 2:
            return None
        estimate = scores.mean()
        if se == 0:
            return 0.0 if abs(estimate) < margin else 1.0
        return float(max(stats.t.sf((estimate + margin) / se, len(scores) - 1),
                         stats.t.sf((margin - estimate) / se, len(scores) - 1)))

    return {
        "paired_cells": len(cells), "domain_clusters": len(data), "mean_pp": float(scores.mean()),
        "median_pp": float(np.median(scores)), "wins": int((scores > 1e-9).sum()),
        "benchmark_means_pp": family.to_dict(), "equal_benchmark_mean_pp": float(family.mean()),
        "without_kandk_mean_pp": float(data[~data.index.str.endswith("|kandk")].mean()) if len(data) > 1 else None,
        "domain_bootstrap_95": list(confidence), "domain_tost_p": {str(m): tost(m) for m in (0.20, 0.25, 0.30)},
        "domains": data.to_dict(),
    }


def safety(rows, policy):
    group = rows.loc[rows.policy == policy]
    return {"rows": len(group), "overrun_gt_105": int((group.budget_ratio > 1.05).sum()),
            "max_budget_ratio": group.budget_ratio.max(), "mean_fallback_rate": group.fallback_rate.mean()}


def x4_curve_audit(rows):
    output = {}
    for regime, group in rows.groupby("regime"):
        metrics = {}
        for name, expression in {"E1": {NONE: 1, SIMPLE: -1}, "E2": {NONE: 1, BASE: -1},
                                 "EWMA": {EWMA: 1, NONE: -1}, "BiCaR-Shared": {BICAR: 1, NONE: -1}}.items():
            for metric, options in [("repo_grid", {"grid": True}), ("exact", {}), ("exact_no_monotone", {"monotone": False})]:
                values, missing = delta_by_cell(group, expression, **options)
                metrics[f"{name}_{metric}"] = aggr(values) | {"excluded_cells": missing}
        for metric, options in [("exact", {}), ("exact_no_monotone", {"monotone": False})]:
            values, missing = delta_by_cell(group, {BASE: 1, SIMPLE: -1}, support=[NONE], **options)
            metrics[f"E4_three_way_{metric}"] = aggr(values) | {"excluded_cells": missing}
        e1 = metrics["E1_repo_grid"]["domains"]
        e2 = metrics["E2_repo_grid"]["domains"]
        pairwise_e4 = [e1[k] - e2[k] for k in sorted(e1.keys() & e2.keys())]
        metrics["E4_original_subtract_two_supports"] = {
            "domain_clusters": len(pairwise_e4), "mean_pp": float(np.mean(pairwise_e4)),
        }
        metrics["fixed_target"] = {p: safety(group, p) for p in [NONE, EWMA, BICAR, BASE]}
        output[regime] = metrics
    return output


def paired_shift_audit(rows, split):
    subset = rows[rows.regime.str.startswith(split + "_") & rows.policy.isin((EWMA, NONE))]
    subset = subset.assign(policy=subset.regime.str.split("_", n=1).str[1] + ":" + subset.policy)
    contrast = {
        "TariffShift:" + EWMA: 1, "TariffShift:" + NONE: -1,
        "Stationary:" + EWMA: -1, "Stationary:" + NONE: 1,
    }
    values, missing = delta_by_cell(subset, contrast, monotone=False)
    return aggr(values) | {"excluded_cells": missing}


def fixed_quality_audit(path):
    rows = pd.read_csv(path)
    metrics = {}
    for label, group in [("pooled", rows), *((str(k), g) for k, g in rows.groupby("seed"))]:
        curves = {}
        for key, subgroup in group[group.validation_feasible].groupby(["cost", "eta", "method"]):
            curves[key] = subgroup.groupby("target_b")[["mean_cost", "mean_quality"]].mean()
        values = curve_averages(curves, monotone=False)
        if len(curves) != 8 or values is None:
            metrics[label] = {"supported": False}
            continue
        shift = {}
        for predictor in ["ridge_dense", "hgb"]:
            fast = values[predictor, .020, "EWMA-PM"] - values[predictor, .020, "identity"]
            slow = values[predictor, .005, "EWMA-PM"] - values[predictor, .005, "identity"]
            shift[predictor] = {"fast": fast, "slow": slow, "I": slow - fast}
        metrics[label] = shift | {"D": shift["ridge_dense"]["I"] - shift["hgb"]["I"]}
    metrics["worst_budget_ratio"] = rows.budget_ratio.max()
    metrics["overrun_count"] = int((rows.budget_ratio > 1.05).sum())
    return metrics


def main(output):
    x4_path = INPUTS / "x4_v2_curves.csv"
    x5_path = INPUTS / "x5_v2_soft_curves.csv"
    hard_path = INPUTS / "x5_v2_hardstop.csv"
    x4, x5, hard = [pd.read_csv(p) for p in (x4_path, x5_path, hard_path)]
    out = {"inputs": {p.name: index_checksum(p) for p in (x4_path, x5_path, hard_path)},
           "rows": {"X4": len(x4), "X5_soft": len(x5), "X5_hardstop": len(hard)},
           "X4": x4_curve_audit(x4),
           "X4_exact_four_way_shift_minus_stationary": {part: paired_shift_audit(x4, part)
                                                        for part in ("ID", "LODO")},
           "X5_soft": {}, "X5_hardstop": {}}
    for scenario, frame in x5.groupby("scenario"):
        cells, missing = delta_by_cell(frame, {"EWMA-PM": 1, "None_Tuned": -1}, grid=True)
        out["X5_soft"][scenario] = aggr(cells) | {
            "excluded_cells": missing,
            "fixed_target": {p: safety(frame, p) for p in ("None_Tuned", "EWMA-PM")},
        }
    for (regime, policy), frame in hard.groupby(["hs_regime", "policy"]):
        out["X5_hardstop"].setdefault(regime, {})[policy] = {
            "n_runs": len(frame),
            "score_pp": 100 * frame.hard_stop_quality.mean(),
            "completion_pct": 100 * frame.completion_rate.mean(),
            "max_budget_ratio": frame.budget_ratio.max(),
        }
    old_path = (ROOT / "github_rating_check" / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS"
                / "results" / "e04_fresh_curves.csv")
    if old_path.is_file():
        archived = pd.read_csv(old_path)
        c, excluded = delta_by_cell(archived[archived.regime == "LODO_TariffShift"],
                                    {EWMA: 1, NONE: -1}, grid=True)
        out["archived_X4"] = aggr(c) | {"excluded_cells": excluded, "input": index_checksum(old_path)}
    fixed_paths = list((ROOT / "reconfirm" / "results").glob("*_replays.csv"))
    out["fixed_quality"] = {p.stem: fixed_quality_audit(p) for p in sorted(fixed_paths)}
    passage = pd.read_csv(ROOT / "reconfirm/results/DARS-DROP_passage_bootstrap.csv")
    out["DARS_bootstrap"] = {"resamples": len(passage), "support": int(passage.supported.sum()),
                             "conditional_95": passage.loc[passage.supported, "D"].quantile([.025, .975]).values.tolist()}
    output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
