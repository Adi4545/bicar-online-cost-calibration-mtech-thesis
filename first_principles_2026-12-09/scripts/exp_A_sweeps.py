"""Part C.1: one-at-a-time sensitivity sweeps (reduced main grid: 10 LODO domains x bf{.10,.20,.35}
x 3 schedules x seeds{0,1,2} = 270 streams per value; T=1500, pi_OOD=0.40, split_seed=101).
Each row = one stream x one parameter value; PD-Base reference on the same stream is stored too."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, pandas as pd
from fp_common import *
import fp_bicar

which = sys.argv[1:] or ["core"]
OUT = RES / "sweeps"
OUT.mkdir(exist_ok=True)


def hier(st, X, f, b, l0, kw=None, knobs=None, mode="hier", pacer="pd_base", eta=0.02):
    return fp_bicar.run(st, X, b, f["c0"], f["prior_c"], l0, pacer=pacer, eta=eta, mode=mode, knobs=knobs, **(kw or {}))


def sweep(name, values, fn, ref_fn=None, grid_kw=None, chosen=None):
    out = OUT / f"sweep_{name}.csv"
    if out.exists():
        print("skip", name); return
    rows = []
    with Timer(f"sweep_{name}") as tm:
        for meta, f, st, X, b, l0 in stream_grid(**(grid_kw or {})):
            refs = {}
            for v in values:
                r = fn(v, st, X, f, b, l0)
                if ref_fn is not None:
                    key = ref_fn[1](v)
                    if key not in refs:
                        refs[key] = ref_fn[0](v, st, X, f, b, l0)
                    rr = refs[key]
                else:
                    rr = None
                s = summarize(r)
                row = dict(meta, param=name, value=str(v), chosen=str(chosen), **s)
                if rr is not None:
                    row.update(ref_quality=rr["mean_quality"], ref_br=rr["budget_ratio"])
                rows.append(row)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(name, f"{tm.dt:.1f}s", len(rows))


PD = (lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, mode="none"), lambda v: "pd")

if "core" in which:
    # dual step size: Hier and PD at the same eta
    etas = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.08, 0.15, 0.25, 0.5]
    sweep("eta", etas, lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, eta=v),
          (lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, mode="none", eta=v), lambda v: v), chosen=0.02)
    sweep("gamma_sh", [0.9, 0.95, 0.97, 0.98, 0.99, 0.992, 0.995, 0.998, 0.999, 1.0],
          lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, kw=dict(gamma_sh=v)), PD, chosen=0.992)
    sweep("gamma_m", [0.9, 0.95, 0.97, 0.98, 0.985, 0.99, 0.995, 0.999, 1.0],
          lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, kw=dict(gamma_m=v)), PD, chosen=0.985)
    sweep("reg_sh", [0.01, 0.1, 1, 3, 10, 30, 100, 300, 1000, 1e4],
          lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, kw=dict(reg_sh=v)), PD, chosen=30.0)
    sweep("reg_m", [0.01, 0.1, 1, 3, 15, 50, 150, 500, 1e4],
          lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, kw=dict(reg_m=v)), PD, chosen=15.0)
    sweep("clip_y", [0.25, 0.5, 1, 2, 3, 4, 6, 20],
          lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, kw=dict(clip_y=v)), PD, chosen=3.0)
    clips = [(-0.25, 0.25), (-0.5, 0.5), (-1, 1), (-1.5, 1.5), (-2.2, 2.5), (-2.5, 2.2), (-3, 3), (-5, 5), (-50, 50)]
    sweep("clip_corr", clips,
          lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, kw=dict(clip_corr_lo=v[0], clip_corr_hi=v[1])), PD, chosen=(-2.2, 2.5))
    sweep("resolve_every", [1, 2, 5, 10, 25, 50, 150],
          lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, kw=dict(resolve_every=v)), PD, chosen=5)
    sweep("warmup_resolve", [0, 5, 20, 100, 300],
          lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, knobs=dict(WARM=v)), PD, chosen=20)
    sweep("lam_max_num", [1, 3, 10, 30, 100, 300, 1e4],
          lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, knobs=dict(LAM_NUM=v)),
          (lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, mode="none", knobs=dict(LAM_NUM=v)), lambda v: v), chosen=100.0)
    sweep("lam_init_mult", [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0],
          lambda v, st, X, f, b, l0: hier(st, X, f, b, l0 * v),
          (lambda v, st, X, f, b, l0: hier(st, X, f, b, l0 * v, mode="none"), lambda v: v), chosen=1.0)
    sweep("reserve_factor", [0.0, 0.25, 0.5, 1.0, 2.0, 5.0],
          lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, knobs=dict(RESERVE=v)),
          (lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, mode="none", knobs=dict(RESERVE=v)), lambda v: v), chosen=0.5)
    sweep("aff_slack", [1.0, 1.05, 1.15, 1.5, 2.0, 1e9],
          lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, knobs=dict(AFF=v)),
          (lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, mode="none", knobs=dict(AFF=v)), lambda v: v), chosen=1.15)
    sweep("hard_cap", [True, False],
          lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, kw=dict(enforce_hard_cap=v)),
          (lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, mode="none", kw=dict(enforce_hard_cap=v)), lambda v: v), chosen=True)
    sweep("pathwise_exp", [0.0, 0.5, 1.0, 1.5, 2.0, 3.0],
          lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, pacer="pathwise", knobs=dict(PW_EXP=v)),
          (lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, mode="none", pacer="pathwise", knobs=dict(PW_EXP=v)), lambda v: v), chosen=1.5)
    sweep("ema_beta", [0.01, 0.05, 0.1, 0.2, 0.5, 1.0],
          lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, pacer="ema", eta=0.05, kw=dict(ema_beta=v)),
          (lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, mode="none", pacer="ema", eta=0.05, kw=dict(ema_beta=v)), lambda v: v), chosen=0.10)
    sweep("pm_cols", [(), (3,), (0,), (1,), (3, 7), tuple(range(10))],
          lambda v, st, X, f, b, l0: hier(st, X, f, b, l0, kw=dict(pm_cols=v)), PD, chosen=(3,))
    ew = lambda kw: (lambda v, st, X, f, b, l0: run_calibration_baseline(st, b, f["c0"], f["prior_c"], l0, mode="ewma_pm", eta=0.02, **kw(v)))
    sweep("ewma_gamma_pm", [0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.999, 1.0], ew(lambda v: dict(gamma_pm=v)), PD, chosen=0.95)
    sweep("ewma_reg_pm", [0.0, 0.5, 2.0, 5.0, 20.0, 100.0], ew(lambda v: dict(reg_pm=v)), PD, chosen=2.0)

if "stream" in which:
    def trio(v, st, X, f, b, l0):
        return hier(st, X, f, b, l0)
    for name, vals, gk, ch in [
        ("T", [300, 750, 1500, 3000, 6000], lambda v: dict(T=v), 1500),
        ("pi_ood", [0.0, 0.1, 0.2, 0.4, 0.6, 0.8], lambda v: dict(pi_ood=v), 0.40),
    ]:
        out = OUT / f"sweep_{name}.csv"
        if out.exists():
            continue
        rows = []
        with Timer(f"sweep_{name}") as tm:
            for v in vals:
                for meta, f, st, X, b, l0 in stream_grid(**gk(v)):
                    rp = hier(st, X, f, b, l0, mode="none"); rh = hier(st, X, f, b, l0)
                    re = run_calibration_baseline(st, b, f["c0"], f["prior_c"], l0, mode="ewma_pm", eta=0.02)
                    rt = run_method("TrueC", st, X, f, b, l0)
                    rows.append(dict(meta, param=name, value=str(v), chosen=str(ch), **summarize(rh), ref_quality=rp["mean_quality"], ref_br=rp["budget_ratio"],
                                     ewma_quality=re["mean_quality"], truec_quality=rt["mean_quality"], ewma_br=re["budget_ratio"], truec_br=rt["budget_ratio"]))
        pd.DataFrame(rows).to_csv(out, index=False); print(name, f"{tm.dt:.1f}s")
    out = OUT / "sweep_bf.csv"
    if not out.exists():
        rows = []
        with Timer("sweep_bf") as tm:
            for meta, f, st, X, b, l0 in stream_grid(bfs=(0.03, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90)):
                rp = hier(st, X, f, b, l0, mode="none"); rh = hier(st, X, f, b, l0)
                re = run_calibration_baseline(st, b, f["c0"], f["prior_c"], l0, mode="ewma_pm", eta=0.02)
                rt = run_method("TrueC", st, X, f, b, l0)
                rows.append(dict(meta, param="bf", value=str(meta["bf"]), chosen="0.10/0.20/0.35", **summarize(rh), ref_quality=rp["mean_quality"], ref_br=rp["budget_ratio"],
                                 ewma_quality=re["mean_quality"], truec_quality=rt["mean_quality"], ewma_br=re["budget_ratio"], truec_br=rt["budget_ratio"]))
        pd.DataFrame(rows).to_csv(out, index=False); print("bf", f"{tm.dt:.1f}s")

if "features" in which:
    for name, vals, key, ch in [
        ("ridge_alpha", [0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 1000.0], "alpha", 10.0),
        ("svd_dim", [8, 16, 32, 48, 96], "svd_dim", 48),
        ("ctx_svd_dim", [1, 2, 4, 8, 16, 32], "ctx_svd_dim", 8),
        ("max_features", [1000, 3000, 10000, 30000], "max_features", 10000),
    ]:
        out = OUT / f"sweep_{name}.csv"
        if out.exists():
            continue
        rows = []
        with Timer(f"sweep_{name}") as tm:
            for v in vals:
                for meta, f, st, X, b, l0 in stream_grid(fold_kw={key: v}):
                    rp = hier(st, X, f, b, l0, mode="none"); rh = hier(st, X, f, b, l0)
                    re = run_calibration_baseline(st, b, f["c0"], f["prior_c"], l0, mode="ewma_pm", eta=0.02)
                    rt = run_method("TrueC", st, X, f, b, l0)
                    rows.append(dict(meta, param=name, value=str(v), chosen=str(ch), **summarize(rh), ref_quality=rp["mean_quality"], ref_br=rp["budget_ratio"],
                                     ewma_quality=re["mean_quality"], truec_quality=rt["mean_quality"], ewma_br=re["budget_ratio"], truec_br=rt["budget_ratio"]))
                print(name, v, flush=True)
        pd.DataFrame(rows).to_csv(out, index=False); print(name, f"{tm.dt:.1f}s")
