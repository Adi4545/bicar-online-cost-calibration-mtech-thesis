"""Part C.4: synthetic ground-truth checks of Prop 1, Obs 1, Thm 1, Props 2-5, the Gauss-Seidel
leakage constant, EWMA/ridge steady-state shrinkage, the PD-pacer linear step response and the
quantile-guard tail bounds.  Everything here has a known analytic answer."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, pandas as pd
from fp_common import RES, Timer
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "PROJECT_OMEGA_INFINITY" / "02_SCIENTIFIC_REPAIRS" / "src"))
from lp_oracle_repaired import solve_fractional_lp_exact

OUT = RES / "synthetic"; OUT.mkdir(exist_ok=True)
summary = {}


def instance(n, M=3, seed=0):
    """Ordered arms: cost c_m(x) increasing in m, quality increasing & concave-ish in cost."""
    rng = np.random.default_rng(seed)
    base = np.array([1.0, 3.0, 9.0])[:M]
    c = base[None, :] * np.exp(rng.normal(0, 0.3, size=(n, M)))
    c = np.sort(c, axis=1)
    diff = rng.uniform(0, 1, size=(n, 1))  # query difficulty
    q = 1.0 / (1.0 + np.exp(-(np.log(c) * 1.2 - 3.0 * diff + 0.5 + rng.normal(0, 0.3, size=(n, M)))))
    q = np.maximum.accumulate(q, axis=1)
    return q, c


def best_scalar(q, chat, c, b, lam_grid):
    """Best budget-feasible quality of argmax(q - lam*chat) over a lambda grid (true costs c),
    then refined by 60 bisection steps between the best feasible grid point and its infeasible
    neighbour (exact when realised cost is monotone in lambda, e.g. chat = c)."""
    ar = np.arange(len(q))
    def ev(lam):
        m = np.argmax(q - lam * chat, axis=1); return c[ar, m].mean(), q[ar, m].mean()
    best = -np.inf; best_lam = np.nan; feas = []
    for i, lam in enumerate(lam_grid):
        cost, val = ev(lam)
        ok = cost <= b * (1 + 1e-9); feas.append(ok)
        if ok and val > best:
            best, best_lam, bi = val, lam, i
    if np.isfinite(best) and bi > 0 and not feas[bi - 1]:
        lo, hi = lam_grid[bi - 1], lam_grid[bi]
        for _ in range(60):
            mid = 0.5 * (lo + hi); cost, val = ev(mid)
            if cost <= b * (1 + 1e-9):
                hi = mid
                if val > best: best, best_lam = val, mid
            else:
                lo = mid
    return best, best_lam


with Timer("synthetic_all") as tm:
    n = 4000
    q, c = instance(n)
    lam_grid = np.concatenate([[0], np.logspace(-4, 1, 1500)])
    # ---------- Prop 1: dual = LP ; integrality gap O(1/T)
    rows = []
    for bf in (0.1, 0.3, 0.5, 0.7):
        b = c.min(1).mean() + bf * (c[:, -1].mean() - c.min(1).mean())
        lp = solve_fractional_lp_exact(q, c, b)
        g = [lam * b + np.mean(np.max(q - lam * c, axis=1)) for lam in lam_grid]
        det, _ = best_scalar(q, c, c, b, lam_grid)
        rows.append(dict(bf=bf, lp=lp["mean_quality"], dual_min=float(np.min(g)), best_deterministic_scalar=det,
                         gap_det=lp["mean_quality"] - det, one_over_T=1.0 / n))
    pd.DataFrame(rows).to_csv(OUT / "prop1_duality.csv", index=False); summary["prop1"] = rows

    # ---------- Obs 1 vs Thm 1: uniform kappa vs heterogeneous rho
    rows = []
    b = c.min(1).mean() + 0.3 * (c[:, -1].mean() - c.min(1).mean())
    for kind in ("uniform", "model_hetero", "query_hetero"):
        for disp in (1.0, 1.5, 2.0, 3.0, 5.0):
            if kind == "uniform":
                rho = np.full_like(c, disp)
            elif kind == "model_hetero":
                rho = np.ones_like(c); rho[:, 1] = disp          # mid arm under-predicted by disp
            else:
                half = (np.arange(n) % 2 == 0)[:, None]             # half the queries (an 'OOD' slice)
                rho = np.where(half, disp, 1.0) * np.ones_like(c)
            ctrue = c * rho  # truth; router sees chat = c
            lp = solve_fractional_lp_exact(q, ctrue, b * (disp if kind == "uniform" else 1.0))
            bb = b * (disp if kind == "uniform" else 1.0)
            sc, lam_s = best_scalar(q, c, ctrue, bb, lam_grid * (1 if kind != "uniform" else 1))
            cal, _ = best_scalar(q, ctrue, ctrue, bb, lam_grid)
            rows.append(dict(kind=kind, dispersion=disp, Q_star=lp["mean_quality"], best_scalar_uncalibrated=sc,
                             best_scalar_calibrated=cal, kkt_gap_uncal=lp["mean_quality"] - sc, kkt_gap_cal=lp["mean_quality"] - cal))
    pd.DataFrame(rows).to_csv(OUT / "obs1_thm1_gap.csv", index=False)

    # Thm 1 part 2 scope: adaptive PD on iid-mixed vs bursts of run length L
    rows = []
    rho = np.ones_like(c); rho[n // 2:] = 3.0  # second half = shifted slice (ordering decides)
    ctrue = c * rho
    for L in (1, 10, 50, 200, 1000, 2000):
        rng = np.random.default_rng(5)
        idx_a = rng.permutation(np.arange(n // 2)); idx_b = rng.permutation(np.arange(n // 2, n))
        order = []
        ia = ib = 0
        while ia < len(idx_a) or ib < len(idx_b):
            order += list(idx_a[ia:ia + L]); ia += L
            order += list(idx_b[ib:ib + L]); ib += L
        order = np.array(order)
        Q, Ct, Ch = q[order], ctrue[order], c[order]
        bb = ctrue.min(1).mean() + 0.3 * (ctrue[:, -1].mean() - ctrue.min(1).mean())
        for eta in (0.005, 0.02, 0.1):
            lam = 1.0; qs = 0.0; cs = 0.0
            for t in range(n):
                m = int(np.argmax(Q[t] - lam * Ch[t]))
                qs += Q[t, m]; cs += Ct[t, m]
                lam = max(0.0, lam + eta / bb * (Ct[t, m] - bb) / bb)
            lp = solve_fractional_lp_exact(Q, Ct, cs / n)  # same realised spend
            rows.append(dict(run_length=L, eta=eta, quality=qs / n, br=cs / n / bb, lp_at_same_spend=lp["mean_quality"], gap=lp["mean_quality"] - qs / n))
    pd.DataFrame(rows).to_csv(OUT / "thm1_runlength.csv", index=False)

    # ---------- Prop 2: ID starvation bound
    rows = []
    nid = n // 2
    for pi in (0.2, 0.4, 0.6):
        for r_ood in (0.33, 0.5, 0.8, 1.25, 2.0, 3.0):
            n_ood = int(round(pi / (1 - pi) * nid)); n_ood = min(n_ood, n - nid)
            pi_act = n_ood / (nid + n_ood)
            qi, ci = q[:nid], c[:nid]; qo, co = q[nid:nid + n_ood], c[nid:nid + n_ood]
            b = ci.min(1).mean() + 0.3 * (ci[:, -1].mean() - ci.min(1).mean())
            def cbar(qx, cx, ctx, lam):
                m = np.argmax(qx - lam * cx, axis=1); return ctx[np.arange(len(qx)), m].mean(), qx[np.arange(len(qx)), m].mean()
            # lambda_ID*: clears pure-ID budget
            lo, hi = 0.0, 50.0
            for _ in range(80):
                mid = (lo + hi) / 2
                (lo, hi) = (mid, hi) if cbar(qi, ci, ci, mid)[0] > b else (lo, mid)
            lam_id = hi
            Qm = np.vstack([qi, qo]); Cm = np.vstack([ci, co]); Ctm = np.vstack([ci, co * r_ood])
            lo, hi = 0.0, 50.0
            for _ in range(80):
                mid = (lo + hi) / 2
                (lo, hi) = (mid, hi) if cbar(Qm, Cm, Ctm, mid)[0] > b else (lo, mid)
            lam_mix = hi
            cid_mix, qid_mix = cbar(qi, ci, ci, lam_mix); cid_star, qid_star = cbar(qi, ci, ci, lam_id)
            cood_mix, qood_mix = cbar(qo, co, co * r_ood, lam_mix)
            cood_star, qood_star = cbar(qo, co, co * r_ood, lam_id)
            bound = lam_id * pi_act / (1 - pi_act) * (cood_mix - b)
            lo, hi = 0.0, 50.0
            for _ in range(80):
                mid = (lo + hi) / 2
                (lo, hi) = (mid, hi) if cbar(Qm, Ctm, Ctm, mid)[0] > b else (lo, mid)
            lam_cal = hi
            _, qid_cal = cbar(qi, ci, ci, lam_cal); _, qood_cal = cbar(qo, co * r_ood, co * r_ood, lam_cal)
            rows.append(dict(pi_ood=pi, pi_actual=pi_act, rho_ood=r_ood, lam_cal=lam_cal, id_q_uncal=qid_mix, id_q_cal=qid_cal, ood_q_uncal=qood_mix, ood_q_cal=qood_cal, lam_id=lam_id, lam_mix=lam_mix, L_starve_ID=qid_star - qid_mix,
                             bound_mid=lam_id * (b - cid_mix), bound_tight=bound, ood_loss=qood_star - qood_mix))
    pd.DataFrame(rows).to_csv(OUT / "prop2_starvation.csv", index=False)

    # ---------- Prop 3: Jensen / variance penalty of a noisy dual
    rows = []
    b = c.min(1).mean() + 0.3 * (c[:, -1].mean() - c.min(1).mean())
    bs = np.linspace(c.min(1).mean() * 1.01, c[:, -1].mean(), 240)
    Qs = np.array([solve_fractional_lp_exact(q, c, bb)["mean_quality"] for bb in bs])
    pd.DataFrame(dict(b=bs, Qstar=Qs)).to_csv(OUT / "prop3_frontier.csv", index=False)
    for eta in (0.001, 0.005, 0.02, 0.08, 0.3, 1.0):
        rng = np.random.default_rng(11)
        lam = 0.1; lams = []; Bt = []; Qt = []
        for t in range(20000):
            i = rng.integers(n)
            m = int(np.argmax(q[i] - lam * c[i]))
            lams.append(lam)
            lam = max(0.0, lam + eta / b * (c[i, m] - b) / b)
        lams = np.array(lams[2000:])
        sub = lams[::20]
        for lv in sub:
            m = np.argmax(q - lv * c, axis=1)
            Bt.append(c[np.arange(n), m].mean()); Qt.append(q[np.arange(n), m].mean())
        Bt = np.array(Bt); Qt = np.array(Qt)
        bbar = Bt.mean(); Qbar_star = np.interp(bbar, bs, Qs)
        h = 1e-3 * (bs[-1] - bs[0])
        rows.append(dict(eta=eta, mean_B=bbar, var_B=Bt.var(), EQ=Qt.mean(), Qstar_at_meanB=Qbar_star, jensen_loss=Qbar_star - Qt.mean(),
                         E_Qstar_Bt=float(np.mean(np.interp(Bt, bs, Qs))), lam_sd_rel=float(lams.std() / lams.mean())))
    pd.DataFrame(rows).to_csv(OUT / "prop3_jensen.csv", index=False)

    # ---------- Prop 4: bounded Gram vs RLS wind-up (dormant coordinate)
    rows = []
    p = 5; gamma = 0.99; mu = 30.0; R = np.sqrt(p); By = 3.0
    rng = np.random.default_rng(3)
    A = np.zeros((p, p)); bv = np.zeros(p); P = np.eye(p) * 0.25; w_rls = np.zeros(p)
    for t in range(1, 3001):
        psi = np.concatenate([[1.0], rng.normal(0, 0.5, p - 2), [0.0]])  # last coord dormant
        psi = psi / max(1.0, np.linalg.norm(psi) / R)
        y = float(np.clip(rng.standard_t(2) * 0.7 + 0.8, -By, By))  # adversarially heavy residual stream
        A = gamma * A + np.outer(psi, psi); bv = gamma * bv + y * psi
        w = np.linalg.solve(A + mu * np.eye(p), bv)
        Pv = P @ psi; g = Pv / (gamma + psi @ Pv); w_rls = w_rls + g * (y - psi @ w_rls); P = (P - np.outer(g, Pv)) / gamma
        if t % 25 == 0:
            rows.append(dict(t=t, lam_min_gram=float(np.linalg.eigvalsh(A + mu * np.eye(p))[0]), w_norm=float(np.linalg.norm(w)),
                             w_bound=By * R / mu * (1 - gamma ** t) / (1 - gamma), P_dormant=float(P[-1, -1]),
                             P_theory=0.25 * gamma ** (-t), rls_min_eig=float(np.linalg.eigvalsh((P + P.T) / 2)[0])))
    pd.DataFrame(rows).to_csv(OUT / "prop4_gram_vs_rls.csv", index=False)

    # ---------- Gauss-Seidel intercept leakage + steady-state shrinkage (code constants)
    rows = []
    for p1 in (0.1, 0.3, 0.5, 0.8):
        Delta = np.log(5.0)
        gsh, gm, msh, mm = 0.992, 0.985, 30.0, 15.0
        A_sh = 0.0; b_sh = 0.0; w_sh = 0.0
        A_m = np.zeros(2); b_m = np.zeros(2); w_m = np.zeros(2)
        rng = np.random.default_rng(9)
        tr = []
        for t in range(40000):
            arm = 1 if rng.random() < p1 else 0
            y = Delta if arm == 1 else 0.0
            A_sh = gsh * A_sh + 1; b_sh = gsh * b_sh + (y - w_m[arm])
            w_sh = b_sh / (A_sh + msh)
            A_m[arm] = gm * A_m[arm] + 1; b_m[arm] = gm * b_m[arm] + (y - w_sh)
            w_m[arm] = b_m[arm] / (A_m[arm] + mm)
            tr.append(w_sh)
        csh = (1 - gsh) * msh; cm = (1 - gm) * mm
        rows.append(dict(p1=p1, w_sh_sim=float(np.mean(tr[-5000:])), w_sh_formula=cm / ((1 + csh) * (1 + cm) - 1) * p1 * Delta,
                         w_m1_sim=float(w_m[1]), w_m0_sim=float(w_m[0]), total_arm1=float(w_sh + w_m[1]), total_arm0=float(w_sh + w_m[0]), Delta=Delta))
    pd.DataFrame(rows).to_csv(OUT / "gauss_seidel_leakage.csv", index=False)

    # ---------- EWMA-as-WLS step response: theta_n = Delta * S_n/(S_n + mu), S_n=(1-g^n)/(1-g)
    rows = []
    for name, g, mu in [("EWMA-PM", 0.95, 2.0), ("BiCaR per-model", 0.985, 15.0), ("BiCaR shared", 0.992, 30.0), ("running avg", 1.0, 0.0)]:
        S = 0.0; s = 0.0
        for k in range(1, 401):
            S = g * S + 1; s = g * s + 1.0
            th = s / (S + mu) if S + mu > 0 else 0.0
            Sth = (1 - g ** k) / (1 - g) if g < 1 else k
            rows.append(dict(estimator=name, visits=k, theta_over_Delta_sim=th, theta_over_Delta_theory=Sth / (Sth + mu)))
    pd.DataFrame(rows).to_csv(OUT / "ewma_step.csv", index=False)

    # ---------- PD pacer linear step response: e_{t+1} = (1-G) e_t, G = eta*k/b^2
    rows = []
    for G in (0.05, 0.5, 0.95, 1.5, 1.95, 2.2):
        e = 1.0; tr = [e]
        for t in range(40):
            e = (1 - G) * e; tr.append(e)
        rows.append(dict(G=G, trace=json.dumps([round(v, 5) for v in tr])))
    pd.DataFrame(rows).to_csv(OUT / "pacer_linear_response.csv", index=False)

    # ---------- Prop 5 + quantile guard: P(overrun) for a pre-call mask under heavy tails
    rows = []
    for alpha in (1.2, 1.5, 2.0, 3.0, 5.0):
        rng = np.random.default_rng(21)
        overs = 0; R_ = 2000
        for rep in range(R_):
            T = 200; B = 1.0 * T
            spent = 0.0
            for t in range(T):
                chat = 1.0
                u = np.quantile(rng.pareto(alpha, 5000) + 1, 0.99) if (rep == 0 and t == 0) else None
                if B - spent < chat:  # ex-ante mask: only admit if predicted cost fits
                    break
                bill = (rng.pareto(alpha) + 1) * (alpha - 1) / alpha  # mean-one Pareto
                spent += bill
            overs += spent > B
        rows.append(dict(tail_alpha=alpha, p_overrun_mask=overs / R_))
    pd.DataFrame(rows).to_csv(OUT / "prop5_overrun.csv", index=False)

    rows = []
    rng = np.random.default_rng(4)
    for dist in ("lognormal1", "pareto2.5", "pareto1.5"):
        x = np.exp(rng.normal(-0.5, 1.0, 200000)) if dist == "lognormal1" else (rng.pareto(float(dist[6:]), 200000) + 1)
        mu_, sd_ = x.mean(), x.std()
        for k in (1.5, 2, 3, 5, 10):
            rows.append(dict(dist=dist, k=k, empirical_P_gt_k_mean=float(np.mean(x > k * mu_)), markov=1 / k,
                             empirical_P_gt_mu_plus_k_sd=float(np.mean(x - mu_ >= k * sd_)), cantelli=1 / (1 + k * k)))
    pd.DataFrame(rows).to_csv(OUT / "tail_bounds.csv", index=False)

print("synthetic done", tm.dt)
