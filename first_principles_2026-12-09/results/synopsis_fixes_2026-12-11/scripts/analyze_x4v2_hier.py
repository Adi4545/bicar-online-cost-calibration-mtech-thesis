"""X4v2 + BiCaR-Hier analysis. Matched-spend = X4v2's own cluster_contrast (stats_repaired.common_interval_multi_contrast
on the 5-budget curves per cluster x seed, mean over seeds; values from x4_v2_summary.json, plus a recomputation here for
the no-kandk subset). Raw = mean quality over 5 budgets x 3 seeds per cluster (domain). Parity: all non-Hier rows vs the
committed pinned re-run review_fixes_2026-12-09/results/x4v2_rerun_pinned/x4_v2_curves.csv."""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/scripts"))
from fresh_exp_common import common_interval_multi_contrast
O = Path(__file__).resolve().parents[1] / "x4v2_hier"
c = pd.read_csv(O / "x4_v2_curves.csv")
ref = pd.read_csv(ROOT / "review_fixes_2026-12-09/results/x4v2_rerun_pinned/x4_v2_curves.csv")
k = ["family", "regime", "cluster_id", "seed", "bf", "policy"]
m = c.merge(ref, on=k, suffixes=("", "_r"))
par = dict(n_ref=len(ref), n_matched=len(m), max_abs_q_diff=float((m.mean_quality - m.mean_quality_r).abs().max()),
           max_abs_cost_diff=float((m.mean_cost - m.mean_cost_r).abs().max()), n_hier_rows=int((c.policy == "ExtraTrees|ValTuned|BiCaR-Hier").sum()))
P = {"PD": "ExtraTrees|PD_Base002|None", "None": "ExtraTrees|ValTuned|None", "EWMA": "ExtraTrees|ValTuned|EWMA-PM",
     "Shared": "ExtraTrees|ValTuned|BiCaR-Shared", "Hier": "ExtraTrees|ValTuned|BiCaR-Hier"}
def matched(sub, a, b):
    by = {}
    for (cid, sd), g in sub.groupby(["cluster_id", "seed"]):
        g1, g0 = g[g.policy == a], g[g.policy == b]
        if len(g1) < 2 or len(g0) < 2: continue
        ci = common_interval_multi_contrast({"1": (g1.mean_cost.to_numpy(float), g1.mean_quality.to_numpy(float)), "0": (g0.mean_cost.to_numpy(float), g0.mean_quality.to_numpy(float))})
        if ci["supported"]: by.setdefault(cid, []).append(ci["means_pp"]["1"] - ci["means_pp"]["0"])
    return pd.Series({k: np.mean(v) for k, v in by.items()})
def raw(sub, a, b):
    q = sub.groupby(["cluster_id", "policy"]).mean_quality.mean().unstack() * 100
    return (q[a] - q[b]).dropna()
rows = []
for reg in ["ID_Stationary", "ID_TariffShift", "LODO_Stationary", "LODO_TariffShift"]:
    s = c[c.regime == reg]
    for lab, a, b in [("Hier-None", "Hier", "None"), ("Hier-PD_Base002", "Hier", "PD"), ("Hier-EWMA", "Hier", "EWMA"), ("Hier-Shared", "Hier", "Shared"),
                      ("Shared-None", "Shared", "None"), ("Shared-EWMA", "Shared", "EWMA"), ("EWMA-None", "EWMA", "None")]:
        for kind, fn in (("raw", raw), ("matched", matched)):
            v = fn(s, P[a], P[b]); w = v.drop([i for i in v.index if i.endswith("|kandk")])
            rows.append(dict(regime=reg, contrast=lab, kind=kind, n=len(v), mean_pp=v.mean(), median_pp=v.median(), wins=int((v > 0).sum()),
                             mean_no_kandk=w.mean(), median_no_kandk=w.median(), wins_no_kandk=int((w > 0).sum()), n_no_kandk=len(w),
                             kandk=float(v.get("LLMRouterBench-Untouched20|kandk", np.nan))))
T = pd.DataFrame(rows); T.to_csv(O / "x4v2_hier_contrasts.csv", index=False)
cell = c[c.policy.isin(P.values())].groupby(["regime", "policy"]).agg(quality_pct=("mean_quality", lambda x: 100 * x.mean()), br=("budget_ratio", "mean"),
        over105_pct=("overrun_gt_105", lambda x: 100 * pd.to_numeric(x, errors="coerce").mean())).reset_index()
cell.to_csv(O / "x4v2_policy_table.csv", index=False)
open(O / "parity_vs_committed_pinned.txt", "w").write(json.dumps(par) + "\n")
pd.set_option("display.width", 250, "display.float_format", lambda x: f"{x:.3f}")
print(json.dumps(par)); print(cell.to_string(index=False)); print(T.to_string(index=False))
