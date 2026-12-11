"""Gamma (forgetting factor) audit for BiCaR — 2026-12-10.

Does NOT modify src/. src/routing/bicar.py and src/routing/baselines.py are exec'd from source with
three purely additive instrumentation patches (per-step |log err| and per-arm correction trace are
returned); a selftest asserts that decisions are bit-identical to the unpatched repo functions.

Splits (strict):
  VAL  : streams drawn ONLY from each fold's id_val pool (id_only schedule, seeds 100-102).
         Used to pick gamma*. No OOD-domain or id_test data touched.
  TEST : the repo's standard streams (id_test + held-out OOD domain, mixed_uniform, pi_ood=0.4,
         seeds 0-2). Reported for every gamma; never used for selection.
Both: 10 LODO folds (5 SPROUT + 5 RouterBench), budgets bf in {0.10,0.20,0.35}, T=1500, eta=0.02.
Regimes (identical recipe & RNG on every config):
  stationary : bills unchanged
  step       : t>=750 multiply bills by train-only shock vector (4x on 2 most cost-efficient arms,
               0.25x on 2 most expensive remaining arms; fresh_exp_common.select_train_only_shock recipe)
  drift      : linear ramp over t: top-half-efficiency arms 1x->3x, other arms 1x->0.5x
  spikes     : 2% of queries (Bernoulli, rng seed 10000+seed) have every arm's bill x10
Usage: python exp_gamma_audit.py [selftest|run|analyze]
"""
from __future__ import annotations
import sys, types, dataclasses, itertools, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, pandas as pd
from fp_common import *  # noqa
from src.routing import bicar as _bicar_src, baselines as _base_src

OUT = RES / "gamma_audit"; OUT.mkdir(parents=True, exist_ok=True)
T, T0, BFS = 1500, 750, (0.10, 0.20, 0.35)
GAMMAS = [0.90, 0.95, 0.97, 0.98, 0.985, 0.99, 0.992, 0.995, 0.998, 0.999, 1.0]
MU_G = [0.95, 0.985, 0.992, 0.998, 1.0]; MUS = [1, 5, 15, 30, 100]
REGIMES = ["stationary", "step", "drift", "spikes"]


def _patched(modname, src_path, repl):
    s = Path(src_path).read_text()
    for a, b in repl:
        assert s.count(a) == 1, (modname, a)
        s = s.replace(a, b)
    m = types.ModuleType(modname); m.__dict__["__name__"] = modname
    sys.modules[modname] = m
    exec(compile(s, modname, "exec"), m.__dict__)
    return m

LOOP = "    for t in range(T):\n"
BIC = _patched("ga_bicar", REPO / "src/routing/bicar.py", [
    (LOOP, "    CORR_ = np.full((T, M), np.nan)\n" + LOOP),
    ("                c_eff = C_hat_arr[t] * np.exp(tot_corr)\n",
     "                c_eff = C_hat_arr[t] * np.exp(tot_corr)\n                CORR_[t] = tot_corr\n"),
    ('        "chosen": chosen,', '        "chosen": chosen, "err_cal": log_err_cal, "corr": CORR_,')])
BAS = _patched("ga_base", REPO / "src/routing/baselines.py", [
    (LOOP, "    CORR_ = np.full((T, M), np.nan)\n" + LOOP),
    ("                c_eff = C_hat_arr[t] * np.exp(np.clip(theta_pm, clip_corr_lo, clip_corr_hi))\n",
     "                c_eff = C_hat_arr[t] * np.exp(np.clip(theta_pm, clip_corr_lo, clip_corr_hi))\n"
     "                CORR_[t] = np.clip(theta_pm, clip_corr_lo, clip_corr_hi)\n"),
    ('        "chosen": chosen,', '        "chosen": chosen, "err_cal": log_err_cal, "corr": CORR_,')])


def configs():
    C = {"PD-Base": ("none", {}), "EWMA-PM": ("ewma", {})}
    pairs = set()
    for g in GAMMAS:
        pairs |= {(g, g), (g, 0.985), (0.992, g)}
    for gs, gm in sorted(pairs):
        C[f"H|gsh={gs}|gm={gm}|mush=30|mum=15"] = ("hier", dict(gamma_sh=gs, gamma_m=gm))
    return C


def mu_configs():
    return {f"H|gsh={g}|gm={g}|mush={mu}|mum={mu}": ("hier", dict(gamma_sh=g, gamma_m=g, reg_sh=float(mu), reg_m=float(mu)))
            for g in MU_G for mu in MUS}


def run_cfg(kind, kw, st, X, f, b, l0):
    if kind == "ewma":
        return BAS.run_calibration_baseline(st, b, f["c0"], f["prior_c"], l0, mode="ewma_pm", eta=0.02)
    return BIC.run_bicar_policy(st, X, b, f["c0"], f["prior_c"], l0, pacer="pd_base", eta=0.02, mode=kind, **kw)


def shock_vec(f):
    from importlib import import_module
    sys.path.insert(0, str(REPO / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "scripts"))
    return import_module("fresh_exp_common").select_train_only_shock(f["prior_q"][None], f["prior_c"][None])


def regime_stream(st, f, regime, seed):
    C = st.C_true.copy(); M = C.shape[1]; info = {}
    if regime == "step":
        mult = shock_vec(f); C[T0:] *= mult; info["mult"] = mult
    elif regime == "drift":
        eff = f["prior_q"] / np.maximum(f["prior_c"], 1e-12); top = np.argsort(-eff)[: (M + 1) // 2]
        r = np.arange(T)[:, None] / (T - 1); up = np.zeros(M, bool); up[top] = True
        C *= np.where(up[None], 1 + 2 * r, 1 - 0.5 * r)
    elif regime == "spikes":
        sp = np.random.default_rng(10000 + seed).random(T) < 0.02; C[sp] *= 10.0; info["spk"] = sp
    return dataclasses.replace(st, C_true=C), info


def val_stream(f, Xva, seed):
    z = np.zeros(len(f["Q_va"]))
    st = build_stream(f["Q_va"], f["C_va"], f["Qh_va"], f["Ch_va"], z, np.zeros_like(f["Q_va"]),
                      f["Q_va"], f["C_va"], f["Qh_va"], f["Ch_va"], z, np.zeros_like(f["Q_va"]),
                      T=T, pi_ood=0.0, schedule="id_only", seed=seed)
    return st, Xva[st.indices]


def metrics(r, regime, info, b):
    e = np.asarray(r["err_cal"]); w = T // 5
    d = dict(quality=100 * r["mean_quality"], br=r["budget_ratio"], cost=r["mean_cost"], fb=r["hard_cap_fallback_rate"],
             mae=float(e[w:].mean()), rmse=float(np.sqrt((e[w:] ** 2).mean())))
    if regime == "step":
        d.update(mae_pre=float(e[T0 - 150:T0].mean()), mae_post50=float(e[T0:T0 + 50].mean()), mae_post150=float(e[T0:T0 + 150].mean()),
                 mae_post_all=float(e[T0:].mean()))
        mult = info["mult"]; arms = np.where(mult != 1)[0]
        cor = pd.DataFrame(r["corr"]).ffill().fillna(0.0).values
        pre = cor[T0 - 50:T0, arms].mean(0)
        frac = ((cor[T0:, arms] - pre) / np.log(mult[arms])).mean(1)
        hit = np.where(frac >= 0.8)[0]
        d.update(rec80=float(hit[0]) if len(hit) else np.nan, frac_end=float(frac[-100:].mean()), frac_150=float(frac[:150].mean()))
    elif regime == "drift":
        d.update(mae_h2=float(e[T0:].mean()))
    elif regime == "spikes":
        ns = ~info["spk"]; ns[:w] = False
        d.update(mae_nonspike=float(e[ns].mean()))
    return d


def task(args):
    split, ds, dom, with_mu = args
    f = get_fold(ds, dom); Cs = configs(); Cs.update(mu_configs() if with_mu else {})
    Xva = np.load(OUT / "val_ctx" / f"{ds}__{dom}.npy") if split == "val" else None
    rows = []
    seeds = (100, 101, 102) if split == "val" else (0, 1, 2)
    for bf in BFS:
        b = budget(f, bf)
        for sd in seeds:
            if split == "val":
                st0, X = val_stream(f, Xva, sd)
                l0 = calibrate_static_lambda(f["Qh_va"], f["Ch_va"], f["C_va"], b, f["c0"])
            else:
                st0, X = make_stream(f, T=T, pi_ood=0.40, schedule="mixed_uniform", seed=sd); l0 = lam0(f, b)
            for rg in REGIMES:
                st, info = regime_stream(st0, f, rg, sd)
                for name, (kind, kw) in Cs.items():
                    if "mush=30|mum=15" not in name and name.startswith("H|") and rg not in ("stationary", "step"):
                        continue  # mu-grid only on stationary + step
                    r = run_cfg(kind, kw, st, X, f, b, l0)
                    rows.append(dict(split=split, dataset=ds, domain=dom, bf=bf, seed=sd, regime=rg, config=name, **metrics(r, rg, info, b)))
    pd.DataFrame(rows).to_csv(OUT / "raw" / f"{split}__{ds}__{dom}.csv", index=False)
    return len(rows)


def selftest():
    from src.routing.bicar import run_bicar_policy
    from src.routing.baselines import run_calibration_baseline
    f = get_fold(*ALL_FOLDS[5]); b = budget(f, 0.2); l0 = lam0(f, b)
    st, X = make_stream(f, T=T, pi_ood=0.4, seed=0); st, _ = regime_stream(st, f, "step", 0)
    for kw in ({}, dict(gamma_sh=1.0, gamma_m=1.0), dict(mode="none")):
        a = run_bicar_policy(st, X, b, f["c0"], f["prior_c"], l0, **kw); c = BIC.run_bicar_policy(st, X, b, f["c0"], f["prior_c"], l0, **kw)
        assert np.array_equal(a["chosen"], c["chosen"]) and a["mean_quality"] == c["mean_quality"]
    a = run_calibration_baseline(st, b, f["c0"], f["prior_c"], l0, mode="ewma_pm"); c = BAS.run_calibration_baseline(st, b, f["c0"], f["prior_c"], l0, mode="ewma_pm")
    assert np.array_equal(a["chosen"], c["chosen"])
    # spot-check reproduction of the existing sweep CSVs (exact same fold/seed/budget)
    sw = pd.concat([pd.read_csv(RES / "sweeps" / f"sweep_{p}.csv") for p in ("gamma_sh", "gamma_m")])
    sw = sw[(sw.schedule == "mixed_uniform") & (sw.seed == 1) & (sw.bf == 0.2) & sw.domain.isin(["RAGBench", "MBPP", "MMLU"])]
    out = []
    for _, row in sw.iterrows():
        if row.value not in (0.9, 0.985, 0.992, 1.0):
            continue
        fo = get_fold(row.dataset, row.domain); bb = budget(fo, row.bf); ll = lam0(fo, bb)
        s2, X2 = make_stream(fo, T=T, pi_ood=0.4, schedule=row.schedule, seed=int(row.seed))
        r = run_bicar_policy(s2, X2, bb, fo["c0"], fo["prior_c"], ll, mode="hier", **{row.param: float(row.value)})
        out.append(dict(domain=row.domain, param=row.param, value=row.value, csv_q=row.quality, rerun_q=r["mean_quality"],
                        csv_br=row.br, rerun_br=r["budget_ratio"], quality_exact=bool(r["mean_quality"] == row.quality), br_absdiff=abs(r["budget_ratio"] - row.br)))
    o = pd.DataFrame(out); o.to_csv(OUT / "spotcheck_existing_sweeps.csv", index=False)
    print("selftest OK; quality bit-exact:", int(o.quality_exact.sum()), "/", len(o), "max|dBR|=%.1e" % o.br_absdiff.max())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "selftest":
        selftest()
    elif cmd == "run":
        from multiprocessing import Pool
        (OUT / "raw").mkdir(exist_ok=True)
        jobs = [(sp, ds, dom, True) for sp in ("val", "test") for ds, dom in ALL_FOLDS
                if not (OUT / "raw" / f"{sp}__{ds}__{dom}.csv").exists()]
        with Pool(int(os.environ.get("NPROC", 7))) as p:
            for n in p.imap_unordered(task, jobs):
                print("done", n, flush=True)
