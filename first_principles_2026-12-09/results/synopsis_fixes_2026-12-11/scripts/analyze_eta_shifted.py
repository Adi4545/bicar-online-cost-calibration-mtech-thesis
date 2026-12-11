"""Analysis of eta sweep under tariff shift (and same-run stationary). Per eta x method x regime: mean quality (%) and
budget ratio over 270 streams; Hier - PD per eta (fold-cluster bootstrap 5000, rng 0); span = max-min of mean Hier quality.
Parity: stationary Hier/PD rows vs committed results/sweeps/sweep_eta.csv."""
import glob, numpy as np, pandas as pd
from pathlib import Path
O = Path(__file__).resolve().parents[1] / "eta_shifted"
D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(O / "eta_*.csv")))]); D.to_csv(O / "eta_runs_all.csv", index=False)
T = D.groupby(["regime", "method", "eta"]).agg(quality_pct=("quality", lambda x: 100 * x.mean()), br=("br", "mean"),
      br_max=("br", "max"), over_105_pct=("br", lambda x: 100 * (x > 1.05).mean()), fb=("fb", "mean"), n=("quality", "size")).reset_index()
T.to_csv(O / "eta_table.csv", index=False)
rng = np.random.default_rng(0); rows = []
K = ["dataset", "domain", "bf", "schedule", "seed"]
for reg in ("stationary", "tariff_shift"):
    for eta in sorted(D.eta.unique()):
        g = D[(D.regime == reg) & (D.eta == eta)]
        for a, b in (("Hier", "PD"), ("EWMA-PM", "PD"), ("Shared", "PD"), ("Hier", "EWMA-PM")):
            m = g[g.method == a].set_index(K).quality.sub(g[g.method == b].set_index(K).quality) * 100
            cl = m.groupby(level="domain").mean()
            bs = [rng.choice(cl.values, len(cl)).mean() for _ in range(5000)]
            rows.append(dict(regime=reg, eta=eta, comparison=f"{a} - {b}", mean_pp=m.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), folds_pos=int((cl > 0).sum()), n_folds=len(cl)))
C = pd.DataFrame(rows); C.to_csv(O / "eta_contrasts.csv", index=False)
S = pd.read_csv(Path(__file__).resolve().parents[2] / "sweeps/sweep_eta.csv")
st = D[D.regime == "stationary"]
h = st[st.method == "Hier"].merge(S.assign(eta=S.value.astype(float)), on=K + ["eta"])
p = st[st.method == "PD"].merge(S.assign(eta=S.value.astype(float)), on=K + ["eta"])
par = dict(n_hier=len(h), hier_identical=int((h.quality_x - h.quality_y).abs().lt(1e-12).sum()), n_pd=len(p), pd_identical=int((p.quality_x - p.ref_quality).abs().lt(1e-12).sum()))
open(O / "parity_vs_committed_sweep_eta.txt", "w").write(str(par) + "\n")
pd.set_option("display.width", 250, "display.float_format", lambda x: f"{x:.3f}")
print(T.pivot_table(index="eta", columns=["regime", "method"], values="quality_pct").to_string())
print(T.pivot_table(index="eta", columns=["regime", "method"], values="br").to_string())
print(T[T.regime == "tariff_shift"].pivot_table(index="eta", columns="method", values="over_105_pct").to_string())
for reg in ("stationary", "tariff_shift"):
    for m in ("PD", "EWMA-PM", "Shared", "Hier"):
        q = T[(T.regime == reg) & (T.method == m)].set_index("eta").quality_pct
        print(reg, m, "best eta", q.idxmax(), "best %.3f" % q.max(), "at0.02 %.3f" % q[0.02], "span %.3f" % (q.max() - q.min()), "rank0.02", int((q > q[0.02]).sum()) + 1)
print(C.to_string(index=False)); print("parity", par)
