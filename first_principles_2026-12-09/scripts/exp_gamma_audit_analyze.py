"""Analysis for exp_gamma_audit.py: tables, validation selection, paired tests, (gamma, mu) grid."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
OUT = Path(__file__).resolve().parents[1] / "results" / "gamma_audit"
df = pd.concat([pd.read_csv(f) for f in sorted((OUT / "raw").glob("*.csv"))], ignore_index=True)
df["cluster"] = df.dataset.str[:2] + ":" + df.domain
def parse(c):
    if not c.startswith("H|"):
        return pd.Series(dict(gsh=np.nan, gm=np.nan, mush=np.nan, mum=np.nan))
    d = dict(kv.split("=") for kv in c.split("|")[1:]); return pd.Series({k: float(v) for k, v in d.items()})
cfg = pd.DataFrame({"config": df.config.unique()}); cfg = pd.concat([cfg, cfg.config.apply(parse)], axis=1)
df = df.merge(cfg, on="config")
KEY = ["split", "dataset", "domain", "seed", "regime"]

# ---------------- matched-spend delta vs PD-Base on the common realised-spend interval of the 3-budget curves
def curve_delta(g, p):
    a = g.sort_values("cost"); b = p.sort_values("cost")
    lo, hi = max(a.cost.min(), b.cost.min()), min(a.cost.max(), b.cost.max())
    if hi <= lo:
        return np.nan
    x = np.linspace(lo, hi, 50)
    return float(np.mean(np.interp(x, a.cost, a.quality) - np.interp(x, b.cost, b.quality)))
pdb = {k: g for k, g in df[df.config == "PD-Base"].groupby(KEY)}
rows = []
for k, g in df.groupby(KEY + ["config"]):
    rows.append(dict(zip(KEY + ["config"], k), msd=curve_delta(g, pdb[k[:5]])))
ms = pd.DataFrame(rows)
pdq = df[df.config == "PD-Base"][KEY + ["bf", "quality"]].rename(columns={"quality": "pdq"})
df = df.merge(pdq, on=KEY + ["bf"]); df["dq"] = df.quality - df.pdq
df.to_csv(OUT / "all_runs.csv", index=False); ms.to_csv(OUT / "matched_spend_deltas.csv", index=False)

def summ(d):
    m = ms.merge(d[KEY + ["config"]].drop_duplicates(), on=KEY + ["config"])
    r = dict(n=len(d), quality=d.quality.mean(), dq_vs_PD=d.dq.mean(), msd_vs_PD=m.msd.mean(), msd_cov=m.msd.notna().mean(),
             mae=d.mae.mean(), rmse=d.rmse.mean(), over_pct=100 * (d.br > 1).mean(), over5_pct=100 * (d.br > 1.05).mean(), max_br=d.br.max())
    if d.regime.iloc[0] == "step":
        r.update(mae_post50=d.mae_post50.mean(), mae_post150=d.mae_post150.mean(), rec80_med=d.rec80.fillna(9999).median(),
                 rec80_reached_pct=100 * d.rec80.notna().mean(), frac_end=d.frac_end.mean())
    if d.regime.iloc[0] == "drift":
        r.update(mae_h2=d.mae_h2.mean())
    if d.regime.iloc[0] == "spikes":
        r.update(mae_nonspike=d.mae_nonspike.mean())
    return pd.Series(r)

def fam(d):
    base = (d.mush == 30) & (d.mum == 15)
    out = {"PD-Base": d.config == "PD-Base", "EWMA-PM": d.config == "EWMA-PM", "BASE(0.992/0.985)": base & (d.gsh == 0.992) & (d.gm == 0.985)}
    for g in sorted(d.gsh.dropna().unique()):
        if ((d.gsh == g) & (d.gm == g) & base).any():
            out[f"tied {g:g}"] = base & (d.gsh == g) & (d.gm == g)
    for g in sorted(d.gsh.dropna().unique()):
        out[f"sh={g:g},m=.985"] = base & (d.gsh == g) & (d.gm == 0.985)
    for g in sorted(d.gm.dropna().unique()):
        out[f"sh=.992,m={g:g}"] = base & (d.gsh == 0.992) & (d.gm == g)
    return out

tabs = []
for (sp, rg), d in df.groupby(["split", "regime"]):
    for name, mask in fam(d).items():
        if mask.any():
            tabs.append(dict(split=sp, regime=rg, method=name, **summ(d[mask])))
T = pd.DataFrame(tabs); T.to_csv(OUT / "table_all.csv", index=False)

# ---------------- validation selection (tied family and all 30 (gsh,gm) pairs), criterion = mean matched-spend delta over 4 regimes
std = (df.mush == 30) & (df.mum == 15)
H = ms.merge(df[std][KEY + ["config", "gsh", "gm"]].drop_duplicates(), on=KEY + ["config"])
crit = H.groupby(["split", "gsh", "gm"]).msd.mean().unstack(0).reset_index()
crit["tied"] = crit.gsh == crit.gm
crit.to_csv(OUT / "selection_criterion.csv", index=False)
tied = crit[crit.tied]
g_star = float(tied.loc[tied.val.idxmax(), "gsh"]); pair_star = crit.loc[crit.val.idxmax(), ["gsh", "gm"]].tolist()
g_star_mae = None
# also selection by validation log-MAE (cost accuracy), averaged over 4 regimes
Hm = df[std & df.config.str.startswith("H|")].groupby(["split", "gsh", "gm"]).mae.mean().unstack(0).reset_index()
tm = Hm[Hm.gsh == Hm.gm]; g_star_mae = float(tm.loc[tm.val.idxmin(), "gsh"])

# ---------------- paired cluster bootstrap (10 domain clusters) for test differences in matched-spend delta
def paired(cfgA, cfgB, split="test", regime=None, metric="msd"):
    src = ms if metric == "msd" else df
    a = src[(src.split == split) & (src.config == cfgA)]; b = src[(src.split == split) & (src.config == cfgB)]
    if regime:
        a, b = a[a.regime == regime], b[b.regime == regime]
    keys = KEY + (["bf"] if metric != "msd" else [])
    m = a.merge(b, on=keys, suffixes=("_a", "_b")); m["d"] = m[f"{metric}_a"] - m[f"{metric}_b"]
    m["cl"] = m.dataset.str[:2] + m.domain
    cl = m.groupby("cl").d.mean(); rng = np.random.default_rng(0)
    bs = [cl.sample(len(cl), replace=True, random_state=int(rng.integers(1e9))).mean() for _ in range(4000)]
    return dict(mean=m.d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), wins=int((cl > 0).sum()), n=len(cl))
name = lambda gs, gm, a=30, b=15: f"H|gsh={gs}|gm={gm}|mush={a}|mum={b}"
BASE = name(0.992, 0.985)
pr = []
for rg in [None, "stationary", "step", "drift", "spikes"]:
    for lab, c in [("tied 1.0 (no forgetting) - BASE", name(1.0, 1.0)), (f"val-selected tied {g_star:g} - BASE", name(g_star, g_star)),
                   (f"val-selected pair {pair_star} - BASE", name(*pair_star)), ("BASE - PD-Base", None), ("EWMA-PM - BASE", "EWMA-PM"),
                   ("tied 0.95 - BASE", name(0.95, 0.95))]:
        if c is None:
            r = paired(BASE, "PD-Base", regime=rg)
        else:
            r = paired(c, BASE, regime=rg)
        rm = paired(c if c else BASE, BASE if c else "PD-Base", regime=rg, metric="mae") if True else {}
        pr.append(dict(regime=rg or "ALL", contrast=lab, msd_diff_pp=r["mean"], ci95=f"[{r['lo']:+.3f}, {r['hi']:+.3f}]",
                       wins=f"{r['wins']}/{r['n']}", mae_diff=rm["mean"], mae_ci95=f"[{rm['lo']:+.4f}, {rm['hi']:+.4f}]"))
P = pd.DataFrame(pr); P.to_csv(OUT / "paired_tests_test.csv", index=False)

# ---------------- (gamma, mu) grid
mu = df[(df.gsh == df.gm) & (df.mush == df.mum) & df.regime.isin(["stationary", "step"])]
mg = []
for (sp, rg, g, m_), d in mu.groupby(["split", "regime", "gsh", "mush"]):
    s = summ(d); mg.append(dict(split=sp, regime=rg, gamma=g, mu=m_, N_eff=(np.inf if g == 1 else 1 / (1 - g)),
                                 shrink_factor=1 / (1 + m_ * (1 - g)), mu_1mg=m_ * (1 - g), **s))
MG = pd.DataFrame(mg); MG.to_csv(OUT / "gamma_mu_grid.csv", index=False)

# ---------------- markdown
def md(d, cols, fmt=3):
    d = d[cols].copy()
    h = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in d.iterrows():
        h += "| " + " | ".join((f"{v:.{fmt}f}" if isinstance(v, float) else str(v)) for v in r.values) + " |\n"
    return h
L = []
order = ["PD-Base", "EWMA-PM", "BASE(0.992/0.985)"] + [f"tied {g:g}" for g in [0.9, 0.95, 0.97, 0.98, 0.985, 0.99, 0.992, 0.995, 0.998, 0.999, 1.0]]
for sp in ("test", "val"):
    for rg in ("stationary", "step", "drift", "spikes"):
        d = T[(T.split == sp) & (T.regime == rg) & T.method.isin(order)].set_index("method").loc[order].reset_index()
        extra = {"step": ["mae_post50", "mae_post150", "rec80_med", "rec80_reached_pct", "frac_end"], "drift": ["mae_h2"], "spikes": ["mae_nonspike"]}.get(rg, [])
        L.append(f"\n#### {sp.upper()} — {rg}\n\n" + md(d, ["method", "quality", "dq_vs_PD", "msd_vs_PD", "mae", "rmse"] + extra + ["over_pct", "over5_pct", "max_br"]))
sep = []
for sp in ("test",):
    for fam_ in ("sh=", "sh=.992,m="):
        pass
d = T[(T.split == "test") & T.method.str.startswith("sh=")].groupby("method")[["msd_vs_PD", "mae"]].mean().reset_index()
d2 = T[(T.split == "val") & T.method.str.startswith("sh=")].groupby("method")[["msd_vs_PD", "mae"]].mean().reset_index()
sepm = d.merge(d2, on="method", suffixes=("_test", "_val"))
(OUT / "tables.md").write_text("".join(L) + "\n\n#### Separate sweeps (mean over 4 regimes)\n\n" + md(sepm, list(sepm.columns), 4)
    + "\n\n#### Selection criterion (mean matched-spend delta vs PD over 4 regimes), all (gsh,gm) pairs\n\n" + md(crit.sort_values("val", ascending=False), ["gsh", "gm", "val", "test"], 4)
    + "\n\n#### Paired test contrasts (10 domain-cluster bootstrap)\n\n" + md(P, list(P.columns), 4)
    + "\n\n#### (gamma, mu) grid — TEST\n\n" + md(MG[MG.split == "test"], ["regime", "gamma", "mu", "N_eff", "mu_1mg", "shrink_factor", "quality", "msd_vs_PD", "mae", "mae_post50", "mae_post150", "rec80_med", "rec80_reached_pct", "frac_end"], 3)
    + "\n\n#### (gamma, mu) grid — VAL\n\n" + md(MG[MG.split == "val"], ["regime", "gamma", "mu", "quality", "msd_vs_PD", "mae", "mae_post50", "frac_end"], 3))
print("gamma* (val, tied, matched-spend) =", g_star, "| pair* =", pair_star, "| gamma* (val, tied, log-MAE) =", g_star_mae)
print(tied.sort_values("gsh").to_string(index=False))
