"""Part C.3h: the `kandk` outlier, analysed from the committed X4v2 curves (no re-run):
matched-spend EWMA-PM vs uncalibrated (ExtraTrees|ValTuned) per domain/seed/regime, robust
aggregates (mean, median, 10%-trimmed mean, jackknife), and what is special about kandk."""
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "PROJECT_OMEGA_INFINITY" / "02_SCIENTIFIC_REPAIRS" / "src"))
import numpy as np, pandas as pd
from scipy import stats
from stats_repaired import common_interval_multi_contrast
d = pd.read_csv(REPO / "PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/results/x4_v2_curves.csv")
A, B = "ExtraTrees|ValTuned|EWMA-PM", "ExtraTrees|ValTuned|None"
rows = []
for (reg, fam, dom, sd), g in d[d.policy.isin([A, B])].groupby(["regime", "family", "domain", "seed"]):
    cur = {p: (gg.mean_cost.values, gg.mean_quality.values) for p, gg in g.groupby("policy")}
    if len(cur) < 2: continue
    r = common_interval_multi_contrast(cur)
    if not r["supported"]: continue
    ga, gb = g[g.policy == A], g[g.policy == B]
    rows.append(dict(regime=reg, family=fam, domain=dom, seed=sd, delta_pp=r["means_pp"][A] - r["means_pp"][B], span=r["span_frac"],
                     mae_none=gb.all_arms_log_mae.mean(), br_none=gb.budget_ratio.mean(), br_ewma=ga.budget_ratio.mean(),
                     over105_none=gb.overrun_gt_105.astype(str).eq("True").mean(), over105_ewma=ga.overrun_gt_105.astype(str).eq("True").mean(), q_none=gb.mean_quality.mean()))
s = pd.DataFrame(rows)
OUT = REPO / "first_principles_2026-12-09/results/kandk"; OUT.mkdir(parents=True, exist_ok=True)
s.to_csv(OUT / "x4v2_matched_deltas.csv", index=False)
agg = []
for reg, g in s.groupby("regime"):
    dm = g.groupby("domain").delta_pp.mean()
    jk = {k: dm.drop(k).mean() for k in dm.index}
    agg.append(dict(regime=reg, n_domains=len(dm), mean=dm.mean(), median=dm.median(), trimmed10=stats.trim_mean(dm, 0.1),
                    mean_wo_kandk=dm.drop("kandk").mean() if "kandk" in dm else np.nan, kandk=dm.get("kandk", np.nan),
                    jackknife_min=min(jk.values()), jackknife_max=max(jk.values()), wins=int((dm > 0).sum()),
                    kandk_mae_none=g[g.domain == "kandk"].mae_none.mean(), median_mae_none=g.groupby("domain").mae_none.mean().median(),
                    kandk_br_none=g[g.domain == "kandk"].br_none.mean(), kandk_over105_none=g[g.domain == "kandk"].over105_none.mean()))
pd.DataFrame(agg).to_csv(OUT / "kandk_summary.csv", index=False)
print(pd.DataFrame(agg).round(3).to_string())
