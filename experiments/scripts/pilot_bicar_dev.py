#!/usr/bin/env python3
"""Dev-only Stage F Pilot for BiCaR: Hierarchical Online Label-Free Billing Calibration."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import load_routerbench, load_sprout_o3mini, make_lodo_splits
from src.routing.policies import StreamBatch, calibrate_static_lambda, run_online_policy


def fast_prompt_meta(prompts: np.ndarray) -> np.ndarray:
    """Fast ex-ante structural cues including non-ASCII/CJK ratio (captures tokenizer cost shifts!)."""
    n = len(prompts)
    F = np.zeros((n, 10), dtype=np.float64)
    for i, p in enumerate(prompts):
        s = str(p)
        L = max(len(s), 1)
        non_ascii = sum(ord(ch) > 127 for ch in s)
        digits = sum(ch.isdigit() for ch in s)
        newlines = s.count("\n")
        qmarks = s.count("?")
        code_sig = s.count("def ") + s.count("return ") + s.count("```") + s.count("function") + s.count("import ")
        math_sig = s.count("$") + s.count("\\") + s.count("=") + s.count("+")
        mcq_sig = s.count("(A)") + s.count("(B)") + s.count("A.") + s.count("B.")
        words = s.split()
        F[i] = [
            np.log1p(L),
            np.log1p(len(words)),
            np.log1p(newlines),
            non_ascii / L,
            digits / L,
            np.log1p(qmarks),
            np.log1p(code_sig),
            np.log1p(math_sig),
            np.log1p(mcq_sig),
            L / max(len(words), 1),
        ]
    return F


def run_bicar(
    stream: StreamBatch,
    Xs_ctx: np.ndarray,
    target_b: float,
    c0: int,
    prior_c: np.ndarray,
    lam0: float,
    pacer: str = "pd_base",
    eta: float = 0.02,
    forgetting: float = 0.996,
    p_reg_shared: float = 0.25,
    p_reg_model: float = 0.40,
    use_per_model: bool = True,
) -> dict:
    """BiCaR: Hierarchical Shared + Per-Model Online Label-Free Billing Calibration via RLS."""
    T, M = stream.Q_true.shape
    d = Xs_ctx.shape[1]
    p = d + 1
    P_sh = np.eye(p) * p_reg_shared
    w_sh = np.zeros(p)

    # Per-model compact residual model: intercept + top surface/domain cues (first 10 meta cues)
    pm = min(p, 11)
    P_m = np.array([np.eye(pm) * p_reg_model for _ in range(M)])
    w_m = np.zeros((M, pm))

    scale_b = max(target_b, 1e-6)
    lam_max = 100.0 / scale_b
    lam = float(np.clip(lam0, 0.0, lam_max))
    ema_ex = 0.0
    total_budget = T * target_b
    c_fallback = float(prior_c[c0])
    cum_cost = 0.0
    q_real = np.empty(T)
    c_real = np.empty(T)
    err_raw = np.empty(T)
    err_cal = np.empty(T)

    for t in range(T):
        rem_steps = T - t
        rem_budget = total_budget - cum_cost
        psi = np.concatenate([[1.0], Xs_ctx[t]])
        psi_m = psi[:pm]

        if rem_budget <= (rem_steps - 1) * c_fallback + 0.5 * c_fallback:
            m_t = c0
            c_eff_chosen = float(stream.C_hat[t, c0])
        else:
            sh_corr = float(psi @ w_sh)
            mod_corr = (w_m @ psi_m) if use_per_model else 0.0
            tot_corr = np.clip(sh_corr + mod_corr, -3.5, 3.5)
            c_eff = stream.C_hat[t] * np.exp(tot_corr)

            if pacer == "pathwise":
                b_rem = max(rem_budget / max(rem_steps, 1), 1e-8)
                lam_eff = float(np.clip(lam * ((target_b / b_rem) ** 1.5), 0.0, lam_max))
                scores = stream.Q_hat[t] - lam_eff * c_eff
            else:
                scores = stream.Q_hat[t] - lam * c_eff

            max_aff = max(rem_budget - (rem_steps - 1) * c_fallback, c_fallback)
            aff = c_eff <= max_aff * 1.15
            if aff.any():
                scores = np.where(aff, scores, -1e18)
            m_t = int(np.argmax(scores))
            c_eff_chosen = float(c_eff[m_t])

        c_t = float(stream.C_true[t, m_t])
        q_t = float(stream.Q_true[t, m_t])
        c_real[t] = c_t
        q_real[t] = q_t
        cum_cost += c_t

        # 100% LABEL-FREE online log-billing-ratio update!
        y_r = float(np.clip(np.log(max(c_t, 1e-8) / max(stream.C_hat[t, m_t], 1e-8)), -4.0, 4.0))
        err_raw[t] = abs(y_r)
        err_cal[t] = abs(np.log(max(c_t, 1e-8) / max(c_eff_chosen, 1e-8)))

        pred_m = float(w_m[m_t] @ psi_m) if use_per_model else 0.0
        err_sh = (y_r - pred_m) - float(psi @ w_sh)
        Pv = P_sh @ psi
        g_sh = Pv / (forgetting + float(psi @ Pv))
        w_sh = w_sh + g_sh * err_sh
        P_sh = (P_sh - np.outer(g_sh, Pv)) / forgetting

        if use_per_model:
            rem_y = y_r - float(psi @ w_sh)
            err_m = rem_y - float(w_m[m_t] @ psi_m)
            Pm_v = P_m[m_t] @ psi_m
            g_m = Pm_v / (forgetting + float(psi_m @ Pm_v))
            w_m[m_t] = w_m[m_t] + g_m * err_m
            P_m[m_t] = (P_m[m_t] - np.outer(g_m, Pm_v)) / forgetting

        # Dual shadow-price update
        if pacer == "pd_base":
            exc = float(np.clip((c_t - target_b) / scale_b, -1.0, 4.0))
            lam = float(np.clip(lam + (eta / scale_b) * exc, 0.0, lam_max))
        elif pacer == "ema":
            ema_ex = 0.90 * ema_ex + 0.10 * float(np.clip((c_t - target_b) / scale_b, -1.0, 4.0))
            lam = float(np.clip(lam + (0.05 / scale_b) * ema_ex, 0.0, lam_max))
        elif pacer == "pathwise":
            b_rem_next = max((total_budget - cum_cost) / max(T - t - 1, 1), 1e-8)
            exc = float(np.clip((c_t - b_rem_next) / scale_b, -1.0, 4.0))
            lam = float(np.clip(lam + (eta / scale_b) * exc, 0.0, lam_max))

    id_m, oo_m = ~stream.is_ood, stream.is_ood
    return {
        "q": float(q_real.mean()),
        "id_q": float(q_real[id_m].mean()),
        "oo_q": float(q_real[oo_m].mean()) if oo_m.any() else np.nan,
        "br": float(c_real.mean() / target_b),
        "log_mae_raw": float(err_raw[T // 4 :].mean()),
        "log_mae_cal": float(err_cal[T // 4 :].mean()),
    }


def main() -> None:
    t0 = time.perf_counter()
    sp = load_sprout_o3mini()
    sp_dev = sp.subset(np.where(sp.official_splits != "test")[0])
    rb0 = load_routerbench("0shot")
    rb_dev = rb0.subset(np.arange(0, rb0.n_samples, 2))

    for ds, doms in [
        (rb_dev, ["MBPP", "Chinese-Eval", "GSM8K", "Enterprise-NLP"]),
        (sp_dev, ["RAGBench", "MMLU-Pro", "GPQA", "MuSR", "MATH"]),
    ]:
        print(f"\n==================== {ds.name} (mixed_uniform, pi_ood=0.40, b=0.15) ====================")
        for dom in doms:
            splits = make_lodo_splits(ds, ood_domain=dom, seed=42, train_frac=0.60, val_frac=0.20)
            tr, va, te_id, te_oo = splits["id_train"], splits["id_val"], splits["id_test"], splits["ood_test"]
            rng = np.random.default_rng(42)
            if len(tr) > 8000:
                tr = rng.choice(tr, 8000, replace=False)
            vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
            Xtr_s = vec.fit_transform(ds.prompts[tr])
            svd = TruncatedSVD(n_components=32, random_state=42).fit(Xtr_s)

            def mk(pr):
                return np.hstack([fast_prompt_meta(pr), svd.transform(vec.transform(pr))])

            Xr = mk(ds.prompts[tr])
            mu, sd = Xr.mean(0), np.maximum(Xr.std(0), 1e-6)
            Xtr, Xva, Xid, Xoo = [np.clip((mk(ds.prompts[idx]) - mu) / sd, -5.0, 5.0) for idx in (tr, va, te_id, te_oo)]

            rq = Ridge(alpha=10.0).fit(Xtr, ds.Q[tr])
            rc = Ridge(alpha=10.0).fit(Xtr, np.log(ds.C[tr] + 1e-7))
            sm = np.clip(np.mean(np.exp(np.clip(np.log(ds.C[tr] + 1e-7) - rc.predict(Xtr), -3, 3)), axis=0), 0.5, 3.0)

            def pqc(X):
                return np.clip(rq.predict(X), 0, 1), np.maximum(np.exp(np.clip(rc.predict(X), -18, 2)) * sm[None, :] - 1e-7, 1e-8)

            Qh_va, Ch_va = pqc(Xva)
            Qhi, Chi = pqc(Xid)
            Qho, Cho = pqc(Xoo)
            c0, s0 = ds.cheapest_model_idx(), ds.strongest_model_idx()
            c_tr, q_tr = ds.C[tr].mean(0), ds.Q[tr].mean(0)
            b = float(c_tr[c0] + 0.15 * (c_tr[s0] - c_tr[c0]))
            lam0 = calibrate_static_lambda(Qh_va, Ch_va, ds.C[va], b, c0)

            T = 1500
            n_o = 600
            n_i = 900
            is_ood = np.zeros(T, dtype=bool)
            is_ood[:n_o] = True
            rng.shuffle(is_ood)
            id_d = rng.choice(len(te_id), n_i, replace=(n_i > len(te_id)))
            oo_d = rng.choice(len(te_oo), n_o, replace=(n_o > len(te_oo)))
            M = ds.n_models
            Qt, Ct, Qh, Ch = np.empty((T, M)), np.empty((T, M)), np.empty((T, M)), np.empty((T, M))
            Xc = np.empty((T, 18))  # 10 surface cues (incl non-ASCII/code/math) + top 8 SVD
            ip, op = np.where(~is_ood)[0], np.where(is_ood)[0]
            Qt[ip], Ct[ip], Qh[ip], Ch[ip], Xc[ip] = ds.Q[te_id][id_d], ds.C[te_id][id_d], Qhi[id_d], Chi[id_d], Xid[id_d, :18]
            Qt[op], Ct[op], Qh[op], Ch[op], Xc[op] = ds.Q[te_oo][oo_d], ds.C[te_oo][oo_d], Qho[oo_d], Cho[oo_d], Xoo[oo_d, :18]
            st = StreamBatch(np.arange(T), is_ood, Qt, Ct, Qh, Ch, np.zeros(T), np.zeros((T, M)), "mixed_uniform", 0.40, 42)

            r_st = run_online_policy(st, b, c0, s0, q_tr, c_tr, lam0, policy_type="static")
            r_pd = run_online_policy(st, b, c0, s0, q_tr, c_tr, lam0, policy_type="pd_base", eta=0.02)
            r_ema = run_online_policy(st, b, c0, s0, q_tr, c_tr, lam0, policy_type="ema", eta=0.05)
            r_pw = run_online_policy(st, b, c0, s0, q_tr, c_tr, lam0, policy_type="pathwise", eta=0.02)
            r_tc = run_online_policy(st, b, c0, s0, q_tr, c_tr, lam0, policy_type="pd_base", eta=0.02, use_realized_cost_leakage=True)
            r_bc_sh = run_bicar(st, Xc, b, c0, c_tr, lam0, use_per_model=False)
            r_bc_pm = run_bicar(st, Xc, b, c0, c_tr, lam0, use_per_model=True)
            r_bc_ema = run_bicar(st, Xc, b, c0, c_tr, lam0, pacer="ema", use_per_model=True)
            print(
                f"  {dom:14s} | Static={r_st['mean_quality']:.4f} PD={r_pd['mean_quality']:.4f}(ID:{r_pd['id_quality']:.4f}) "
                f"EMA={r_ema['mean_quality']:.4f} PW={r_pw['mean_quality']:.4f} | "
                f"BiCaR-Sh={r_bc_sh['q']:.4f} BiCaR-PM={r_bc_pm['q']:.4f}(ID:{r_bc_pm['id_q']:.4f},d={r_bc_pm['q']-r_pd['mean_quality']:+.4f}) "
                f"BiCaR+EMA={r_bc_ema['q']:.4f} | TrueC={r_tc['mean_quality']:.4f} | logC_MAE:{r_bc_pm['log_mae_raw']:.2f}->{r_bc_pm['log_mae_cal']:.2f}"
            )
    print(f"\nElapsed: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
