"""Aggregate every CSV into summary tables (results/summary/*.md|csv) and figures (figures/*.png)."""
import sys, json, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "PROJECT_OMEGA_INFINITY" / "02_SCIENTIFIC_REPAIRS" / "src"))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from stats_repaired import common_interval_multi_contrast, cluster_and_family_inference

FP = REPO / "first_principles_2026-12-09"; R = FP / "results"; F = FP / "figures"; S = R / "summary"
S.mkdir(exist_ok=True, parents=True); F.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 8})
KEY = {}


def save(fig, name):
    fig.tight_layout(); fig.savefig(F / f"{name}.png", dpi=130); plt.close(fig)


def md(df, name, floatfmt=3):
    df.round(floatfmt).to_csv(S / f"{name}.csv", index=False)
    t = df.round(floatfmt).astype(str)
    lines = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)] + ["| " + " | ".join(map(str, r)) + " |" for r in t.values.tolist()]
    (S / f"{name}.md").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ sweeps
def order_vals(vals):
    try:
        return sorted(vals, key=lambda v: float(v))
    except ValueError:
        return list(vals)


cls_rows = []
for f in sorted(glob.glob(str(R / "sweeps" / "sweep_*.csv"))):
    d = pd.read_csv(f, dtype={"value": str, "chosen": str})
    name = d.param.iloc[0]; chosen = str(d.chosen.iloc[0])
    d["over105"] = d.br > 1.05
    has_ref = "ref_quality" in d
    if has_ref:
        d["gain"] = d.quality - d.ref_quality
    g = d.groupby("value").agg(q=("quality", "mean"), br=("br", "mean"), over=("over105", "mean"), fb=("fb", "mean"),
                               mae=("mae_cal", "mean"), lam_sd=("lam_std_rel", "mean"),
                               gain=("gain", "mean") if has_ref else ("quality", "size"),
                               ref_q=("ref_quality", "mean") if has_ref else ("quality", "size"),
                               n=("quality", "size"))
    g = g.reindex(order_vals(g.index)); g["q"] *= 100; g["over"] *= 100
    if has_ref:
        g["gain"] *= 100; g["ref_q"] *= 100
    g.reset_index().to_csv(S / f"sweep_{name}.csv", index=False)
    vals = list(g.index)
    ch = chosen if chosen in vals else next((v for v in vals if v.replace(".0", "") == chosen.replace(".0", "")), None)
    if ch is None and name == "bf":
        ch = "0.2"
    q = g.q.values; i = vals.index(ch) if ch in vals else None
    rng_q = q.max() - q.min(); rng_o = g.over.max() - g.over.min()
    if i is not None:
        best = q.max() - q[i]
        nb = [j for j in (i - 1, i + 1) if 0 <= j < len(q)]
        nb_drop = max([q[i] - q[j] for j in nb] + [0]); nb_over = max([g.over.values[j] - g.over.values[i] for j in nb] + [0])
        if rng_q <= 0.15 and rng_o <= 2:
            c = "flat"
        elif nb_drop >= 0.5 or nb_over >= 5:
            c = "fragile"
        elif best <= 0.10:
            c = "near-optimal"
        else:
            c = "moderate"
        sens = {"flat": "robust", "near-optimal": "robust", "moderate": "moderate", "fragile": "fragile"}[c]
        if c == "near-optimal" and nb_drop >= 0.25:
            sens = "moderate"
    else:
        best = nb_drop = nb_over = np.nan; c = sens = "n/a"
    bestv = vals[int(np.argmax(q))]
    cls_rows.append(dict(param=name, chosen=ch, best_value=bestv, q_chosen=q[i] if i is not None else np.nan, best_minus_chosen_pp=best,
                         range_pp=rng_q, worst_neighbour_drop_pp=nb_drop, overrun_range_pct=rng_o, classification=c, sensitivity=sens,
                         gain_chosen=g.gain.values[i] if (has_ref and i is not None) else np.nan))
    # figure
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    x = np.arange(len(vals))
    ax[0].plot(x, g.q, "o-", label="BiCaR-Hier quality")
    if has_ref:
        ax[0].plot(x, g.ref_q, "s--", label="reference (PD-Base)", alpha=.7)
    if "ewma_quality" in d:
        e = d.groupby("value").ewma_quality.mean().reindex(vals) * 100; t = d.groupby("value").truec_quality.mean().reindex(vals) * 100
        ax[0].plot(x, e, "^:", label="EWMA-PM"); ax[0].plot(x, t, "v:", label="TrueC (leaky)")
    ax[0].set_ylabel("mean quality (pp)")
    ax2 = ax[1]; ax2.plot(x, g.br, "o-", color="C3", label="mean BR"); ax2.set_ylabel("mean budget ratio", color="C3")
    ax3 = ax2.twinx(); ax3.bar(x, g.over, alpha=.25, color="C4", label="% streams BR>1.05"); ax3.set_ylabel("% BR>1.05", color="C4")
    for a in (ax[0], ax2):
        a.set_xticks(x); a.set_xticklabels([v[:9] for v in vals], rotation=45)
        if i is not None:
            a.axvline(i, color="k", ls=":", lw=1)
    ax[0].legend(fontsize=6); ax[0].set_title(f"{name}: quality (dotted line = chosen value)")
    ax2.set_title(f"{name}: spend / overspend   [{c}]")
    save(fig, f"sweep_{name}")
cls = pd.DataFrame(cls_rows); md(cls, "sweep_classification")

# ------------------------------------------------------------------ ablations at matched spend
fa = R / "ablations_streams.csv"
if fa.exists():
    a = pd.read_csv(fa)
    rows = []
    meths = [m for m in a.method.unique() if m != "PD-Base"]
    for (ds, dom, sc, sd), g in a.groupby(["dataset", "domain", "schedule", "seed"]):
        pdc = g[g.method == "PD-Base"]
        for m in meths:
            gm = g[g.method == m]
            r = common_interval_multi_contrast({"A": (gm.mean_cost.values, gm.quality.values), "B": (pdc.mean_cost.values, pdc.quality.values)})
            rows.append(dict(dataset=ds, domain=dom, schedule=sc, seed=sd, method=m, delta_pp=(r["means_pp"]["A"] - r["means_pp"]["B"]) if r["supported"] else np.nan,
                             span=r["span_frac"]))
    dd = pd.DataFrame(rows); dd.to_csv(R / "ablations_matched_deltas.csv", index=False)
    out = []
    for m, g in dd.groupby("method"):
        cl = g.groupby(["dataset", "domain"]).delta_pp.mean().reset_index()
        inf = cluster_and_family_inference(cl.delta_pp.values, cl.dataset.tolist())
        raw = a[(a.method == m) & (a.bf == 0.20)]
        out.append(dict(method=m, matched_delta_vs_PD_pp=inf["mean_pp"], ci95=str(inf["ci95"]), median=inf["median_pp"], wins=f'{inf["wins"]}/{inf["n_clusters"]}',
                        wilcoxon_p=inf["wilcoxon_p"], sprout=inf["family_means_pp"].get("SPROUT-o3mini"), routerbench=inf["family_means_pp"].get("RouterBench-0shot"),
                        support_frac=g.span.mean(), unsupported_cells=int(g.delta_pp.isna().sum()),
                        q_at_bf020=raw.quality.mean() * 100, br_at_bf020=raw.br.mean(), pct_br_gt105=(raw.br > 1.05).mean() * 100))
    ab = pd.DataFrame(out).sort_values("matched_delta_vs_PD_pp", ascending=False); md(ab, "ablations")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ab2 = ab[~ab.method.str.contains("LP-oracle")]
    lo = [float(s.strip("[]").split(",")[0]) for s in ab2.ci95]; hi = [float(s.strip("[]").split(",")[1]) for s in ab2.ci95]
    y = np.arange(len(ab2)); ax.errorbar(ab2.matched_delta_vs_PD_pp, y, xerr=[ab2.matched_delta_vs_PD_pp - lo, np.array(hi) - ab2.matched_delta_vs_PD_pp], fmt="o")
    ax.set_yticks(y); ax.set_yticklabels(ab2.method); ax.axvline(0, color="k", lw=.8); ax.set_xlabel("matched-spend quality vs PD-Base (pp), 10 domain clusters, 95% bootstrap CI")
    save(fig, "ablations_matched_spend")
    KEY["ablations"] = ab.to_dict("records")

# ------------------------------------------------------------------ main grid statistics
fm = R / "main_grid_streams.csv"
if fm.exists():
    m = pd.read_csv(fm)
    main = m[m.get("extra", pd.Series(index=m.index, dtype=object)).isna()] if "extra" in m else m
    piv = main.pivot_table(index=["dataset", "domain", "bf", "schedule", "seed"], columns="method", values="quality").reset_index()
    rows = []; pvals = {}
    for c in ["Hier", "EWMA-PM", "TrueC"]:
        piv[f"d_{c}"] = (piv[c] - piv["PD"]) * 100
        dstream = piv[f"d_{c}"].values
        cl = piv.groupby(["dataset", "domain"])[f"d_{c}"].mean().reset_index()
        inf = cluster_and_family_inference(cl[f"d_{c}"].values, cl.dataset.tolist())
        # ICC (one-way ANOVA) and design effect over streams within domain clusters
        k = piv.groupby("domain").size().mean()
        grp = [g[f"d_{c}"].values for _, g in piv.groupby("domain")]
        msb = k * np.var([x.mean() for x in grp], ddof=1); msw = np.mean([np.var(x, ddof=1) for x in grp])
        icc = max(0.0, (msb - msw) / (msb + (k - 1) * msw)); de = 1 + (k - 1) * icc
        p_stream = stats.wilcoxon(dstream).pvalue
        pvals[c] = inf["wilcoxon_p"]
        rows.append(dict(contrast=f"{c} - PD", mean_pp=inf["mean_pp"], ci95=str(inf["ci95"]), wins=f'{inf["wins"]}/10', p_cluster_wilcoxon=inf["wilcoxon_p"],
                         p_stream_wilcoxon_naive=p_stream, icc=icc, design_effect=de, n_eff=len(dstream) / de, sign_p=inf["sign_p"],
                         sprout=inf["family_means_pp"].get("SPROUT-o3mini"), routerbench=inf["family_means_pp"].get("RouterBench-0shot"),
                         tost_p_025=cluster_and_family_inference(cl[f"d_{c}"].values, cl.dataset.tolist(), tost_margin=0.25)["tost_p"]))
    st = pd.DataFrame(rows)
    # Holm over the 3 contrasts
    ps = st.p_cluster_wilcoxon.values; o = np.argsort(ps); adj = np.empty(3); run = 0
    for r_, j in enumerate(o):
        run = max(run, (3 - r_) * ps[j]); adj[j] = min(1, run)
    st["p_holm"] = adj; md(st, "main_grid_stats", 5)
    # bootstrap B sensitivity
    cl = piv.groupby(["dataset", "domain"])["d_Hier"].mean().values
    br_ = []
    for B in (100, 200, 500, 1000, 2000, 5000, 20000):
        los, his = [], []
        for rep in range(30):
            rng = np.random.default_rng(rep)
            bs = cl[rng.integers(0, len(cl), size=(B, len(cl)))].mean(1)
            los.append(np.percentile(bs, 2.5)); his.append(np.percentile(bs, 97.5))
        br_.append(dict(B=B, lo_mean=np.mean(los), lo_mc_sd=np.std(los), hi_mean=np.mean(his), hi_mc_sd=np.std(his)))
    md(pd.DataFrame(br_), "bootstrap_B", 4)
    # TOST margin sweep
    tr = [dict(margin=mg, tost_p=cluster_and_family_inference(cl, ["x"] * len(cl), tost_margin=mg)["tost_p"]) for mg in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0)]
    md(pd.DataFrame(tr), "tost_margin_sweep", 4)
    # exact Wilcoxon floor
    fl = [dict(n=n, min_two_sided_p=2.0 ** (1 - n), observed_min_p=stats.wilcoxon(np.arange(1, n + 1, dtype=float)).pvalue) for n in (3, 4, 5, 6, 8, 10, 14, 20)]
    md(pd.DataFrame(fl), "wilcoxon_floor", 5)
    # seed / arrival-order robustness
    rb = m[m.get("extra") == "robust"] if "extra" in m else m.iloc[0:0]
    if len(rb):
        pr = rb.pivot_table(index=["dataset", "domain", "schedule", "seed"], columns="method", values="quality").reset_index()
        pr["d"] = (pr.Hier - pr.PD) * 100; pr["de"] = (pr["EWMA-PM"] - pr.PD) * 100
        rr = pr.groupby(["schedule", "dataset"]).agg(hier_minus_pd=("d", "mean"), ewma_minus_pd=("de", "mean"), sd_over_seeds=("d", "std"), n=("d", "size")).reset_index()
        md(rr, "robust_schedule_family")
        # seed subsampling: how often is the 10-cluster mean positive with 3 seeds?
        sub = []
        rng = np.random.default_rng(0)
        for sc, g in pr[pr.schedule == "mixed_uniform"].groupby("schedule"):
            for rep in range(500):
                seeds = rng.choice(g.seed.unique(), 3, replace=False)
                sub.append(g[g.seed.isin(seeds)].groupby("domain").d.mean().mean())
        KEY["seed_subsample_3seeds_mixed"] = dict(mean=float(np.mean(sub)), sd=float(np.std(sub)), frac_pos=float(np.mean(np.array(sub) > 0)))
    fig, ax = plt.subplots(figsize=(6, 2.6))
    clt = piv.groupby(["dataset", "domain"])[["d_Hier", "d_EWMA-PM", "d_TrueC"]].mean()
    clt.plot.bar(ax=ax); ax.set_ylabel("quality - PD (pp)"); ax.axhline(0, color="k", lw=.7); ax.set_xticklabels([i[1] for i in clt.index], rotation=45)
    ax.set_title("Full 900-stream grid: per-domain mean differences vs PD-Base"); save(fig, "main_grid_domains")
    KEY["main_stats"] = st.to_dict("records")

# ------------------------------------------------------------------ failures
FD = R / "failures"
def fsum(name, by, extra=None):
    p = FD / f"{name}.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    agg = dict(quality=("quality", "mean"), br=("br", "mean"))
    for e in (extra or []):
        if e in d: agg[e] = (e, "mean")
    g = d.groupby(by).agg(**agg).reset_index(); g["quality"] *= 100
    md(g, f"fail_{name}", 3); return d, g

r = fsum("censoring", ["case", "method"], ["pre_share", "post_share"])
if r:
    d, g = r; fig, ax = plt.subplots(1, 2, figsize=(7, 2.5))
    for k, (case, gg) in enumerate(g.groupby("case")):
        ax[k].bar(gg.method, gg.post_share * 100); ax[k].set_title(f"{case}: post-shock share of that arm (%)"); ax[k].tick_params(axis="x", rotation=30)
    save(fig, "fail_censoring")
r = fsum("uniform_vs_hetero", ["case", "t0", "method"])
if r:
    d, g = r
    p = g.pivot_table(index=["case", "t0"], columns="method", values="quality")
    for c in ["Hier", "EWMA-PM", "TrueC"]:
        p[f"{c}-PD"] = p[c] - p["PD"]
    p = p.reset_index(); md(p, "fail_uniform_vs_hetero_gains")
    fig, ax = plt.subplots(figsize=(7, 2.8)); q0 = p[p.t0 == 0]
    x = np.arange(len(q0)); w = .27
    for k, c in enumerate(["Hier-PD", "EWMA-PM-PD", "TrueC-PD"]):
        ax.bar(x + (k - 1) * w, q0[c], w, label=c)
    ax.set_xticks(x); ax.set_xticklabels(q0.case, rotation=25); ax.axhline(0, color="k", lw=.7); ax.legend(); ax.set_ylabel("pp vs PD")
    ax.set_title("Obs 1 vs Thm 1 on real folds (shift present from t=0, ID-only stream)"); save(fig, "fail_uniform_vs_hetero")
    cp = p[p.case.isin(["hetero_used_arm_x5", "uniform_x5.0"])]
    fig, ax = plt.subplots(figsize=(5, 2.5))
    for case, gg in cp.groupby("case"):
        ax.plot(gg.t0, gg["Hier-PD"], "o-", label=f"{case} Hier-PD"); ax.plot(gg.t0, gg["TrueC-PD"], "s--", label=f"{case} TrueC-PD")
    ax.axhline(0, color="k", lw=.7); ax.set_xlabel("change-point t0"); ax.set_ylabel("pp"); ax.legend(fontsize=6); ax.set_title("Change point timing")
    save(fig, "fail_changepoint")
p = FD / "eta_step.csv"
if p.exists():
    d = pd.read_csv(p); g = d.groupby(["eta", "method"]).agg(quality=("quality", "mean"), br=("br", "mean"), lam_sd=("lam_std_post", "mean"),
                                                                win_sd=("spend_win_sd", "mean"), max_win=("max_win_ratio", "mean"), shock_share=("share_shocked_post", "mean")).reset_index()
    g["quality"] *= 100; md(g, "fail_eta_step")
    tr = pd.read_csv(FD / "eta_traces_seed0.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.6))
    for k, dom in enumerate(["MBPP", "RAGBench"]):
        for eta in (0.002, 0.02, 0.25):
            col = f"{dom}|none|{eta}"
            if col in tr: ax[k].plot(tr[col], lw=.8, label=f"PD eta={eta}")
        ax[k].axvline(500, color="k", ls=":"); ax[k].set_yscale("log"); ax[k].set_title(f"{dom}: u_t = lambda_t*b, used arm x5 at t=500"); ax[k].legend(fontsize=6)
    save(fig, "fail_eta_traces")
r = fsum("rls_windup", ["T", "method"], ["wmax", "ood_q", "mae_cal"])
if r:
    d, g = r; fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.6))
    for T, gg in g.groupby("T"):
        ax[0].bar([f"{m}\nT={T}" for m in gg.method], gg.wmax); ax[1].bar([f"{m}\nT={T}" for m in gg.method], gg.quality)
    ax[0].set_yscale("log"); ax[0].set_title("max ||w_sh|| (log)"); ax[1].set_title("quality (pp)"); ax[1].set_ylim(g.quality.min() - 2, g.quality.max() + 1)
    for a in ax: a.tick_params(axis="x", rotation=90, labelsize=5)
    save(fig, "fail_rls_windup")
r = fsum("quality_predictor", ["case", "method"], ["q_corr"])
if r:
    d, g = r; p = g.pivot_table(index="case", columns="method", values="quality")
    for c in ["Hier", "EWMA-PM", "TrueC"]: p[f"{c}-PD"] = p[c] - p["PD"]
    p["q_corr"] = g.groupby("case").q_corr.mean(); p = p.reset_index().sort_values("q_corr"); md(p, "fail_quality_predictor_gains")
    fig, ax = plt.subplots(figsize=(5, 2.6))
    for c in ["Hier-PD", "EWMA-PM-PD", "TrueC-PD"]: ax.plot(p.q_corr, p[c], "o-", label=c)
    ax.axhline(0, color="k", lw=.7); ax.set_xlabel("corr(Q_hat, Q_true)"); ax.set_ylabel("pp vs PD"); ax.legend(); ax.set_title("Value of cost calibration vs quality-predictor strength")
    save(fig, "fail_quality_predictor")
r = fsum("heavy_tails", ["case", "method"], ["final_over", "max_single_bill_over_b", "fb"])
if r:
    d, g = r
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.6))
    for meth in ["PD", "Hier", "Hier_clipy1", "Hier_clipy20", "PD_eta0.005"]:
        gg = g[g.method == meth]; ax[0].plot(gg.case, gg.quality, "o-", label=meth); ax[1].plot(gg.case, gg.br, "o-", label=meth)
    for a in ax: a.tick_params(axis="x", rotation=45, labelsize=6)
    ax[0].set_title("quality (pp)"); ax[1].set_title("mean budget ratio"); ax[0].legend(fontsize=6); save(fig, "fail_heavy_tails")
r = fsum("split_seed", ["split_seed", "method"])
if r:
    d, g = r; p = g.pivot_table(index="split_seed", columns="method", values="quality")
    for c in ["Hier", "EWMA-PM", "TrueC"]: p[f"{c}-PD"] = p[c] - p["PD"]
    md(p.reset_index(), "robust_split_seed")

# ------------------------------------------------------------------ synthetic
SY = R / "synthetic"
if SY.exists():
    o = pd.read_csv(SY / "obs1_thm1_gap.csv"); fig, ax = plt.subplots(1, 3, figsize=(9, 2.6))
    for kind, gg in o.groupby("kind"):
        ax[0].plot(gg.dispersion, gg.kkt_gap_uncal * 100, "o-", label=f"{kind} uncalibrated"); ax[0].plot(gg.dispersion, gg.kkt_gap_cal * 100, "x:", label=f"{kind} calibrated")
    ax[0].set_xlabel("shift factor"); ax[0].set_ylabel("KKT gap (pp)"); ax[0].legend(fontsize=5); ax[0].set_title("Obs 1 / Thm 1")
    rl = pd.read_csv(SY / "thm1_runlength.csv")
    for eta, gg in rl.groupby("eta"): ax[1].semilogx(gg.run_length, gg.gap * 100, "o-", label=f"eta={eta}")
    ax[1].set_xlabel("run length L"); ax[1].set_ylabel("gap to LP at same spend (pp)"); ax[1].legend(fontsize=6); ax[1].set_title("Thm 1 scope: bursts vs iid")
    p2 = pd.read_csv(SY / "prop2_starvation.csv"); pp = p2[p2.rho_ood > 1]
    ax[2].plot(pp.bound_tight * 100, pp.L_starve_ID * 100, "o"); mx = pp.L_starve_ID.max() * 100; ax[2].plot([0, mx], [0, mx], "k--", lw=.7)
    ax[2].set_xlabel("Prop 2 lower bound (pp)"); ax[2].set_ylabel("simulated ID loss (pp)"); ax[2].set_title("Prop 2: bound <= truth")
    save(fig, "syn_obs1_thm1_prop2")
    p3 = pd.read_csv(SY / "prop3_jensen.csv"); fr = pd.read_csv(SY / "prop3_frontier.csv")
    fig, ax = plt.subplots(1, 3, figsize=(9, 2.6))
    ax[0].plot(fr.b, fr.Qstar); ax[0].set_title("Q*(b) is concave (Prop 3.1)"); ax[0].set_xlabel("b")
    ax[1].loglog(p3.var_B, p3.jensen_loss.clip(lower=1e-6) * 100, "o-"); [ax[1].annotate(f"eta={e}", (v, l * 100), fontsize=6) for e, v, l in zip(p3.eta, p3.var_B, p3.jensen_loss.clip(lower=1e-6))]
    ax[1].set_xlabel("Var(B_t)"); ax[1].set_ylabel("Jensen loss (pp)"); ax[1].set_title("Prop 3: loss grows with spend variance")
    p4 = pd.read_csv(SY / "prop4_gram_vs_rls.csv")
    ax[2].semilogy(p4.t, p4.P_dormant, label="RLS P[dormant] sim"); ax[2].semilogy(p4.t, p4.P_theory, "--", label="0.25*gamma^-t")
    ax[2].semilogy(p4.t, p4.w_norm, label="Gram ||w||"); ax[2].semilogy(p4.t, p4.w_bound, ":", label="Prop 4 bound"); ax[2].legend(fontsize=6); ax[2].set_title("Prop 4")
    save(fig, "syn_prop3_prop4")
    gs = pd.read_csv(SY / "gauss_seidel_leakage.csv"); ew = pd.read_csv(SY / "ewma_step.csv")
    fig, ax = plt.subplots(1, 3, figsize=(9, 2.6))
    ax[0].plot(gs.p1, gs.w_sh_sim, "o", label="simulated"); ax[0].plot(gs.p1, gs.w_sh_formula, "-", label="(75/173) p1 Delta"); ax[0].legend(); ax[0].set_xlabel("p1"); ax[0].set_title("Gauss-Seidel leakage into w_sh")
    for e, gg in ew.groupby("estimator"):
        ax[1].plot(gg.visits, gg.theta_over_Delta_sim, label=e)
    ax[1].set_xlabel("visits after a step"); ax[1].set_ylabel("theta / Delta"); ax[1].legend(fontsize=6); ax[1].set_title("Step response & steady-state shrinkage")
    pl = pd.read_csv(SY / "pacer_linear_response.csv")
    for _, rw in pl.iterrows(): ax[2].plot(json.loads(rw.trace), label=f"G={rw.G}")
    ax[2].set_ylim(-2, 2); ax[2].legend(fontsize=6); ax[2].set_title("Linearised PD pacer: e_{t+1}=(1-G)e_t")
    save(fig, "syn_leakage_ewma_pacer")
    tb = pd.read_csv(SY / "tail_bounds.csv"); p5 = pd.read_csv(SY / "prop5_overrun.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.5))
    for dist, gg in tb.groupby("dist"):
        ax[0].semilogy(gg.k, gg.empirical_P_gt_k_mean, "o-", label=f"{dist} P(c>k*mean)")
    ax[0].semilogy(gg.k, gg.markov, "k--", label="Markov 1/k"); ax[0].semilogy(gg.k, gg.cantelli, "k:", label="Cantelli 1/(1+k^2) [for mean+k*sd]"); ax[0].legend(fontsize=5)
    ax[1].plot(p5.tail_alpha, p5.p_overrun_mask * 100, "o-"); ax[1].set_xlabel("Pareto tail index"); ax[1].set_ylabel("% runs over budget"); ax[1].set_title("Prop 5: ex-ante mask still overruns")
    save(fig, "syn_tails_prop5")

# ------------------------------------------------------------------ real checks
RC = R / "real_checks"
if (RC / "coverage.csv").exists():
    cv = pd.read_csv(RC / "coverage.csv"); g = cv.groupby("quantile")[["cov_id", "cov_ood", "median_u"]].median().reset_index(); md(g, "guard_coverage")
    md(cv.pivot_table(index="domain", columns="quantile", values="cov_ood").reset_index(), "guard_coverage_ood_by_domain")
    cp = pd.read_csv(RC / "ex_ante_cap_sweep.csv")
    g2 = cp.groupby(["calibrator", "quantile"]).agg(quality=("quality", "mean"), abstain=("abstain_rate", "mean"), br=("budget_ratio", "mean"),
                                                   overrun=("overrun", "mean"), bound_viol=("bound_violation_rate", "mean")).reset_index()
    g2["quality"] *= 100; g2["overrun"] *= 100; md(g2, "ex_ante_cap_quantile_sweep")
    pg = pd.read_csv(RC / "pacer_gain.csv"); md(pg.groupby("eta")[["G", "pred_lam_sd_rel", "settle_steps"]].median().reset_index(), "pacer_gain")
    jn = pd.read_csv(RC / "jensen.csv"); md(jn, "jensen")
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.5))
    ax[0].plot(g["quantile"], g.cov_id, "o-", label="ID test"); ax[0].plot(g["quantile"], g.cov_ood, "s-", label="OOD test"); ax[0].plot([0.5, 1], [0.5, 1], "k--", lw=.7)
    ax[0].set_xlabel("validation quantile level"); ax[0].set_ylabel("empirical coverage"); ax[0].legend(); ax[0].set_title("Quantile guard coverage (median over 10 folds)")
    for cal, gg in g2.groupby("calibrator"): ax[1].plot(gg["quantile"], gg.quality, "o-", label=f"{cal} quality")
    ax1 = ax[1].twinx(); [ax1.plot(gg["quantile"], gg.overrun, "x:", label=f"{cal} %overrun") for cal, gg in g2.groupby("calibrator")]
    ax[1].legend(fontsize=6, loc="lower left"); ax1.legend(fontsize=6, loc="upper right"); ax[1].set_title("Ex-ante cap: quantile level")
    save(fig, "real_guard_cap")
K = R / "kandk" / "kandk_summary.csv"
if K.exists():
    md(pd.read_csv(K), "kandk")
(S / "key_numbers.json").write_text(json.dumps(KEY, indent=1, default=str))
print("analysis done")
