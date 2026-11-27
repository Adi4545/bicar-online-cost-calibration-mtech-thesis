"""Independently integrate receipt-by-pacing contrasts in the frozen factorial CSV."""

import argparse
import csv
import hashlib
import json
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


CONFIG = ("dataset", "suite", "regime", "ood_domain", "split_seed", "T")
BACKBONES = ("ridge_dense", "hgb")
CALIBRATORS = ("PD-Base", "EWMA-PM")
PACE_PAIRS = ("pd_damped", "horizon_sqrt", "pd_fixed_tuned")
BUDGETS = {0.05, 0.10, 0.20, 0.35, 0.50}


def read_panels(path):
    panels = defaultdict(lambda: defaultdict(dict))
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["guard"] != "NoGuard" or row["is_tight"] != "0" or row["is_a1"] != "0":
                continue
            regime = row["regime"]
            if not (regime.endswith("_ID") or ("_LODO_" in regime and "+" not in regime)):
                continue
            if row["calibrator"] not in CALIBRATORS:
                continue
            if row["controller"] not in (*PACE_PAIRS, "pd_base"):
                continue
            panel = tuple(row[k] for k in CONFIG)
            policy = (row["backbone"], row["controller"], row["calibrator"])
            point = float(row["mean_cost"]), float(row["mean_quality"])
            budget = float(row["budget_frac"])
            if budget in panels[panel][policy]:
                raise ValueError(f"duplicate input for {panel}, {policy}, {budget}")
            panels[panel][policy][budget] = point
    return panels


def interpolate(points, target):
    start = max(0, bisect_right(points, (target, float("inf"))) - 1)
    c0, q0 = points[start]
    if c0 == target or start == len(points) - 1:
        return q0
    c1, q1 = points[start + 1]
    return q0 + (q1 - q0) * (target - c0) / (c1 - c0)


def average_quality(points, low, high):
    knots = sorted({low, high, *(cost for cost, _ in points if low < cost < high)})
    values = [interpolate(points, cost) for cost in knots]
    return sum(
        (right - left) * (q_left + q_right) / 2
        for left, right, q_left, q_right in zip(knots, knots[1:], values, values[1:])
    ) / (high - low)


def evaluate(panels, slow, middle=False, extra_support_pace=None):
    details = []
    missing = []
    for panel, policies in panels.items():
        paces = ("pd_base", slow) if extra_support_pace is None else ("pd_base", slow, extra_support_pace)
        required = [(b, p, c) for b in BACKBONES for p in paces for c in CALIBRATORS]
        absent = [k for k in required if set(policies.get(k, {})) != BUDGETS]
        if absent:
            missing.append((panel, absent))
            continue
        knots = {k: sorted(policies[k].values()) for k in required}
        if any(len(set(cost for cost, _ in row)) != len(row) for row in knots.values()):
            raise ValueError(f"duplicate realized-spend knots in {panel}")
        low = max(row[0][0] for row in knots.values())
        high = min(row[-1][0] for row in knots.values())
        if low >= high:
            raise ValueError(f"empty common spend support in {panel}")
        full_span = max(row[-1][0] for row in knots.values()) - min(row[0][0] for row in knots.values())
        support_fraction = (high - low) / full_span
        if middle:
            quarter = (high - low) / 4
            low += quarter
            high -= quarter
        avg_quality = {k: average_quality(row, low, high) for k, row in knots.items()}
        for backbone in BACKBONES:
            fast = 100 * (avg_quality[backbone, "pd_base", "EWMA-PM"] -
                          avg_quality[backbone, "pd_base", "PD-Base"])
            slower = 100 * (avg_quality[backbone, slow, "EWMA-PM"] -
                            avg_quality[backbone, slow, "PD-Base"])
            details.append((*panel, backbone, fast, slower, slower - fast, support_fraction))
    return details, missing


def summarize(details, missing):
    per_family = defaultdict(list)
    for row in details:
        per_family[row[0]].append(row)
    bench = {
        label: {
            "configurations": len(rows) // len(BACKBONES),
            "receipt_at_base_pp": mean(r[-4] for r in rows),
            "receipt_at_slow_pp": mean(r[-3] for r in rows),
            "interaction_pp": mean(r[-2] for r in rows),
            **{b + "_interaction_pp": mean(r[-2] for r in rows if r[-5] == b) for b in BACKBONES},
        }
        for label, rows in sorted(per_family.items())
    }
    return {
        "complete_configurations": len(details) // len(BACKBONES),
        "incomplete_configurations": len(missing),
        "missing_policy_cells": sorted({"/".join(key) for _, keys in missing for key in keys}),
        "equal_benchmark_interaction_pp": mean(v["interaction_pp"] for v in bench.values()) if bench else None,
        "equal_configuration_interaction_pp": mean(r[-2] for r in details) if details else None,
        "median_common_fraction": median(r[-1] for r in details) if details else None,
        "minimum_common_fraction": min((r[-1] for r in details), default=None),
        "by_benchmark": bench,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    args = parser.parse_args()
    panels = read_panels(args.csv_file)
    out = {"sha256": hashlib.sha256(args.csv_file.read_bytes()).hexdigest()}
    for slow in PACE_PAIRS:
        out[slow] = summarize(*evaluate(panels, slow))
    out["middle_half_pd_damped"] = summarize(*evaluate(panels, "pd_damped", middle=True))
    out["shared_fixed_and_horizon_support"] = {
        pace: summarize(*evaluate(panels, pace, extra_support_pace=other))
        for pace, other in (("pd_damped", "horizon_sqrt"), ("horizon_sqrt", "pd_damped"))
    }
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
