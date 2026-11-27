"""Few-Shot Labelled Domain Probe Adaptation and Economics Module (omega_inf_v4).

EXPLICIT TRACK DISCLOSURE:
  This module implements **Few-Shot Labelled Adaptation** — it is NEVER label-free.
  It acquires a small set of labelled probe queries (n in {5..50} prompts) from a
  target domain, strictly disjoint by prompt_hash from all evaluation prompts, while
  keeping the out-of-domain source predictor (Q_hat, C_hat) completely frozen.

Implements:
  - FewShotProbeAdapter:
      * no_adapt          : Q_eff = Q_hat
      * unshrunk_residual : Q_eff = clip(Q_hat + delta[m], 0, 1)
      * shrunk_residual   : Q_eff = clip(Q_hat + w[m] * delta[m], 0, 1), w[m] = n_m / (n_m + k)
      * direct_probe_mean : Q_eff = mu_probe[m] (fallback Q_hat where n_m == 0)
  - Disjoint Probe/Eval Split & Sampling Strategies:
      * balanced_random, uncertainty_margin, uncertainty_entropy,
        top_k_models, top_k_matched, selected_arm_only_n, selected_arm_only_matched
  - Unsupervised Shift Trigger (ZOODShiftTrigger) calibrated strictly on id_train/id_val
  - Full Probe Economics (inference USD + annotation sensitivity c_ann, amortized over T, break-even T*)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from path_b.src.stats import matched_spend_pareto_delta
from src.models.ood import CosineKNNOOD, MahalanobisOOD
from omega_inf_v3.src.mechanisms_v3 import matched_quality_dollar_savings


VALID_ADAPT_METHODS = (
    "no_adapt",
    "shrunk_residual",
    "unshrunk_residual",
    "direct_probe_mean",
)

VALID_SAMPLING_STRATEGIES = (
    "balanced_random",
    "uncertainty_margin",
    "uncertainty_entropy",
    "top_k_models",
    "top_k_matched",
    "selected_arm_only_n",
    "selected_arm_only_matched",
)


@dataclass
class ProbeSplit:
    """Strictly disjoint probe and evaluation index pools for a target domain."""

    probe_pool: np.ndarray
    eval_pool: np.ndarray
    probe_selected: np.ndarray
    obs_mask: np.ndarray  # bool (n_selected, M)
    sampling: str

    def assert_disjoint(self, prompt_hashes: np.ndarray) -> None:
        h_probe = set(str(x) for x in prompt_hashes[self.probe_selected])
        h_eval = set(str(x) for x in prompt_hashes[self.eval_pool])
        overlap = h_probe & h_eval
        if overlap:
            raise AssertionError(
                f"STRICT PROBE-EVAL DISJOINTNESS VIOLATION: {len(overlap)} overlapping prompt hashes!"
            )


def split_target_probe_and_eval_pools(
    target_idx: np.ndarray,
    prompt_hashes: np.ndarray,
    seed: int,
    max_probe_pool: int = 200,
    min_eval_keep: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """Partition target_idx into strictly hash-disjoint (probe_pool, eval_pool).

    For domains with enough samples (N >= 110), reserves a fixed probe candidate pool
    and keeps the remaining samples as a fixed eval pool across all n <= 50 and
    sampling strategies, eliminating eval-set confounding across n.
    For ultra-small domains (N < 110, e.g., AIME N=55), returns the full target_idx
    permutation as both candidate and eval base so per-n slicing can keep perm[:n] vs perm[n:].
    """
    rng = np.random.default_rng(seed)
    uniq_hashes = list(dict.fromkeys(str(prompt_hashes[i]) for i in target_idx))
    rng.shuffle(uniq_hashes)
    n_u = len(uniq_hashes)

    if n_u < max(110, min_eval_keep + 50):
        # Small-domain mode: caller slices perm[:n] for probe and perm[n:] for eval
        hash_to_idx: Dict[str, List[int]] = {}
        for i in target_idx:
            hash_to_idx.setdefault(str(prompt_hashes[i]), []).append(int(i))
        ordered = np.array([idx for h in uniq_hashes for idx in hash_to_idx[h]], dtype=np.int64)
        return ordered, ordered

    n_probe_h = min(max_probe_pool, max(50, n_u // 2))
    if n_u - n_probe_h < min_eval_keep:
        n_probe_h = max(50, n_u - min_eval_keep)

    h_probe = set(uniq_hashes[:n_probe_h])
    h_eval = set(uniq_hashes[n_probe_h:])
    assert len(h_probe & h_eval) == 0

    probe_pool = np.array([i for i in target_idx if str(prompt_hashes[i]) in h_probe], dtype=np.int64)
    eval_pool = np.array([i for i in target_idx if str(prompt_hashes[i]) in h_eval], dtype=np.int64)
    return probe_pool, eval_pool


def _compute_uncertainty_scores(Q_hat: np.ndarray, mode: str) -> np.ndarray:
    """Return higher-is-more-uncertain score per prompt from frozen Q_hat (N, M)."""
    if mode == "uncertainty_margin":
        q_sorted = np.sort(Q_hat, axis=1)
        margin = q_sorted[:, -1] - q_sorted[:, -2] if Q_hat.shape[1] >= 2 else np.zeros(len(Q_hat))
        return -margin  # smaller margin => higher uncertainty
    if mode == "uncertainty_entropy":
        p = np.clip(Q_hat, 1e-6, 1.0 - 1e-6)
        ent = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
        return np.mean(ent, axis=1)
    raise ValueError(f"Unknown uncertainty mode: {mode!r}")


def sample_probe_set(
    target_idx: np.ndarray,
    prompt_hashes: np.ndarray,
    Q_hat_all: np.ndarray,
    C_hat_all: np.ndarray,
    Q_true_all: np.ndarray,
    n_prompts: int,
    sampling: str = "balanced_random",
    seed: int = 0,
    shrinkage_k: float = 10.0,
    lambda_ref: float = 0.0,
    top_k: Optional[int] = None,
) -> ProbeSplit:
    """Sample a strictly disjoint probe set and observation mask for a target domain."""
    if sampling not in VALID_SAMPLING_STRATEGIES:
        raise ValueError(f"Unsupported sampling strategy: {sampling!r}")

    M = Q_hat_all.shape[1]
    probe_pool, eval_pool = split_target_probe_and_eval_pools(
        target_idx=target_idx,
        prompt_hashes=prompt_hashes,
        seed=seed,
    )
    small_domain_mode = np.array_equal(probe_pool, eval_pool)

    if n_prompts <= 0:
        if small_domain_mode:
            ev = eval_pool
        else:
            ev = eval_pool
        return ProbeSplit(
            probe_pool=probe_pool,
            eval_pool=ev,
            probe_selected=np.array([], dtype=np.int64),
            obs_mask=np.zeros((0, M), dtype=bool),
            sampling=sampling,
        )

    rng = np.random.default_rng(seed + 991)

    if small_domain_mode:
        # Must split ordered unique hashes into [:n_eff] and [n_eff:] for strict disjointness
        uniq_ord = list(dict.fromkeys(str(prompt_hashes[i]) for i in probe_pool))
        n_eff = min(int(n_prompts), max(1, len(uniq_ord) - 1))
        if sampling in ("uncertainty_margin", "uncertainty_entropy"):
            cand_h = set(uniq_ord[: min(len(uniq_ord) - 1, max(n_eff, len(uniq_ord) // 2))])
            cand_slice = np.array([i for i in probe_pool if str(prompt_hashes[i]) in cand_h], dtype=np.int64)
            scores = _compute_uncertainty_scores(Q_hat_all[cand_slice], sampling)
            order = np.argsort(-scores, kind="mergesort")[:n_eff]
            selected = cand_slice[order]
            sel_hashes = set(str(x) for x in prompt_hashes[selected])
            ev = np.array([i for i in eval_pool if str(prompt_hashes[i]) not in sel_hashes], dtype=np.int64)
        else:
            sel_h = set(uniq_ord[:n_eff])
            selected = np.array([i for i in probe_pool if str(prompt_hashes[i]) in sel_h], dtype=np.int64)[:n_eff]
            ev = np.array([i for i in eval_pool if str(prompt_hashes[i]) not in sel_h], dtype=np.int64)
    else:
        ev = eval_pool
        if sampling == "balanced_random":
            n_eff = min(int(n_prompts), len(probe_pool))
            selected = rng.choice(probe_pool, size=n_eff, replace=False)
        elif sampling in ("uncertainty_margin", "uncertainty_entropy"):
            n_eff = min(int(n_prompts), len(probe_pool))
            scores = _compute_uncertainty_scores(Q_hat_all[probe_pool], sampling)
            # Tiny jitter for deterministic tie-breaking
            scores = scores + rng.uniform(0.0, 1e-9, size=len(scores))
            order = np.argsort(-scores, kind="mergesort")[:n_eff]
            selected = probe_pool[order]
        elif sampling == "top_k_models":
            n_eff = min(int(n_prompts), len(probe_pool))
            selected = rng.choice(probe_pool, size=n_eff, replace=False)
        elif sampling == "top_k_matched":
            k_use = top_k if top_k is not None else max(2, int(round(0.30 * M)))
            n_target = int(np.ceil((int(n_prompts) * M) / max(k_use, 1)))
            n_eff = min(n_target, len(probe_pool))
            selected = rng.choice(probe_pool, size=n_eff, replace=False)
        elif sampling == "selected_arm_only_n":
            n_eff = min(int(n_prompts), len(probe_pool))
            selected = rng.choice(probe_pool, size=n_eff, replace=False)
        elif sampling == "selected_arm_only_matched":
            n_eff = min(int(n_prompts) * M, len(probe_pool))
            selected = rng.choice(probe_pool, size=n_eff, replace=False)
        else:
            raise ValueError(f"Unhandled sampling: {sampling!r}")

    n_sel = len(selected)
    if sampling in ("balanced_random", "uncertainty_margin", "uncertainty_entropy"):
        obs_mask = np.ones((n_sel, M), dtype=bool)
    elif sampling in ("top_k_models", "top_k_matched"):
        k_use = min(M, top_k if top_k is not None else max(2, int(round(0.30 * M))))
        obs_mask = np.zeros((n_sel, M), dtype=bool)
        Qh_sel = Q_hat_all[selected]
        top_idx = np.argpartition(Qh_sel, -k_use, axis=1)[:, -k_use:]
        row_idx = np.arange(n_sel)[:, None]
        obs_mask[row_idx, top_idx] = True
    elif sampling in ("selected_arm_only_n", "selected_arm_only_matched"):
        obs_mask = np.zeros((n_sel, M), dtype=bool)
        cnt_m = np.zeros(M, dtype=np.float64)
        sum_res_m = np.zeros(M, dtype=np.float64)
        for i in range(n_sel):
            idx_i = int(selected[i])
            w_m = cnt_m / (cnt_m + max(float(shrinkage_k), 1e-12)) if shrinkage_k > 0 else (cnt_m > 0).astype(np.float64)
            delta_m = np.where(cnt_m > 0, sum_res_m / np.maximum(cnt_m, 1.0), 0.0)
            q_eff_i = Q_hat_all[idx_i] + w_m * delta_m
            scores_i = q_eff_i - float(lambda_ref) * C_hat_all[idx_i]
            m_t = int(np.argmax(scores_i))
            obs_mask[i, m_t] = True
            cnt_m[m_t] += 1.0
            sum_res_m[m_t] += float(Q_true_all[idx_i, m_t] - Q_hat_all[idx_i, m_t])
    else:
        raise ValueError(f"Unhandled sampling: {sampling!r}")

    split = ProbeSplit(
        probe_pool=probe_pool,
        eval_pool=ev,
        probe_selected=selected,
        obs_mask=obs_mask,
        sampling=sampling,
    )
    split.assert_disjoint(prompt_hashes)
    return split


class FewShotProbeAdapter:
    """Few-Shot Labelled Domain Probe Adapter (explicitly labelled, never label-free).

    Given frozen source predictions Q_hat_probe (n, M), true probe labels y_probe (n, M),
    and observation mask obs_mask (n, M):
      - no_adapt          : delta_eff = 0
      * unshrunk_residual : delta[m] = mean(y_probe - Q_hat_probe)[m], delta_eff = delta
      * shrunk_residual   : w[m] = n_m / (n_m + k), delta_eff = w * delta
      * direct_probe_mean : Q_eff[:, m] = mean(y_probe[:, m]) where n_m > 0 else Q_hat[:, m]
    """

    def __init__(self, method: str = "shrunk_residual", shrinkage_k: float = 10.0) -> None:
        if method not in VALID_ADAPT_METHODS:
            raise ValueError(f"Unknown probe adaptation method: {method!r}")
        if shrinkage_k < 0.0:
            raise ValueError(f"shrinkage_k must be >= 0, got {shrinkage_k}")
        self.method = str(method)
        self.shrinkage_k = float(shrinkage_k)

        self.n_models: int = 0
        self.n_prompts_probed: int = 0
        self.n_model_evals: int = 0
        self.n_obs_per_model: Optional[np.ndarray] = None
        self.delta_raw: Optional[np.ndarray] = None
        self.shrinkage_weights: Optional[np.ndarray] = None
        self.delta_eff: Optional[np.ndarray] = None
        self.probe_mean: Optional[np.ndarray] = None
        self.probe_inf_cost_usd: float = 0.0
        self._fitted: bool = False

    def fit(
        self,
        Q_hat_probe: np.ndarray,
        y_probe: np.ndarray,
        obs_mask: Optional[np.ndarray] = None,
        C_true_probe: Optional[np.ndarray] = None,
    ) -> "FewShotProbeAdapter":
        Qh = np.asarray(Q_hat_probe, dtype=np.float64)
        Yp = np.asarray(y_probe, dtype=np.float64)
        if Qh.shape != Yp.shape:
            raise ValueError(f"Shape mismatch: Q_hat_probe {Qh.shape} vs y_probe {Yp.shape}")

        if Qh.ndim != 2:
            raise ValueError(f"Expected 2D arrays, got ndim={Qh.ndim}")
        n, M = Qh.shape
        self.n_models = M
        self.n_prompts_probed = n

        if obs_mask is None:
            mask = np.ones((n, M), dtype=bool)
        else:
            mask = np.asarray(obs_mask, dtype=bool)
            if mask.shape != (n, M):
                raise ValueError(f"obs_mask shape {mask.shape} != {(n, M)}")

        self.n_obs_per_model = mask.sum(axis=0).astype(np.int64)
        self.n_model_evals = int(mask.sum())

        if C_true_probe is not None and n > 0:
            Cp = np.asarray(C_true_probe, dtype=np.float64)
            self.probe_inf_cost_usd = float(np.sum(np.where(mask, Cp, 0.0)))
        else:
            self.probe_inf_cost_usd = 0.0

        resid = np.where(mask, Yp - Qh, 0.0)
        y_masked = np.where(mask, Yp, 0.0)
        cnt_f = self.n_obs_per_model.astype(np.float64)

        self.delta_raw = np.where(cnt_f > 0.0, resid.sum(axis=0) / np.maximum(cnt_f, 1.0), 0.0)
        self.probe_mean = np.where(cnt_f > 0.0, y_masked.sum(axis=0) / np.maximum(cnt_f, 1.0), np.nan)

        if self.method == "no_adapt" or self.n_model_evals == 0:
            self.shrinkage_weights = np.zeros(M, dtype=np.float64)
            self.delta_eff = np.zeros(M, dtype=np.float64)
        elif self.method == "unshrunk_residual":
            self.shrinkage_weights = np.where(cnt_f > 0.0, 1.0, 0.0)
            self.delta_eff = self.delta_raw.copy()
        elif self.method == "shrunk_residual":
            if self.shrinkage_k == 0.0:
                self.shrinkage_weights = np.where(cnt_f > 0.0, 1.0, 0.0)
            else:
                self.shrinkage_weights = cnt_f / (cnt_f + self.shrinkage_k)
            self.delta_eff = self.shrinkage_weights * self.delta_raw
        elif self.method == "direct_probe_mean":
            self.shrinkage_weights = np.where(cnt_f > 0.0, 1.0, 0.0)
            self.delta_eff = np.zeros(M, dtype=np.float64)

        self._fitted = True
        return self

    def transform_quality(self, Q_hat: np.ndarray, clip_01: bool = False) -> np.ndarray:
        """Apply fitted few-shot adaptation to frozen Q_hat predictions.

        By default leaves residual-corrected scores unclipped (clip_01=False) so
        routing utility Q_eff - lam * C_eff preserves relative model margins near
        the [0, 1] boundaries without saturation collapse. Pass clip_01=True for
        bounded [0, 1] probability / MSE evaluation.
        """
        assert self._fitted and self.delta_eff is not None and self.probe_mean is not None
        Qh = np.asarray(Q_hat, dtype=np.float64)
        if self.method == "no_adapt" or self.n_model_evals == 0:
            out = Qh.copy()
        elif self.method == "direct_probe_mean":
            out = Qh.copy()
            obs = np.isfinite(self.probe_mean)
            out[:, obs] = self.probe_mean[None, obs]
        else:
            out = Qh + self.delta_eff[None, :]
        if clip_01:
            return np.clip(out, 0.0, 1.0)
        return out

    @property
    def model_coverage(self) -> float:
        assert self._fitted and self.n_obs_per_model is not None
        return float(np.mean(self.n_obs_per_model > 0))


class ZOODShiftTrigger:
    """Unsupervised z_ood domain-shift trigger fit strictly on id_train and id_val."""

    def __init__(
        self,
        scorer_type: str = "cosine_knn",
        window_size: int = 50,
        id_fpr_quantile: float = 0.95,
        min_tau: float = 0.35,
        seed: int = 101,
    ) -> None:
        self.scorer_type = str(scorer_type)
        self.window_size = int(window_size)
        self.id_fpr_quantile = float(id_fpr_quantile)
        self.min_tau = float(min_tau)
        self.seed = int(seed)
        if scorer_type == "cosine_knn":
            self.scorer = CosineKNNOOD(k=15, random_state=seed)
        elif scorer_type == "mahalanobis":
            self.scorer = MahalanobisOOD()
        else:
            raise ValueError(f"Unknown scorer_type: {scorer_type!r}")
        self.tau_window_: float = float(min_tau)
        self._fitted: bool = False

    def fit(self, feats_train: Dict[str, np.ndarray], feats_val: Dict[str, np.ndarray]) -> "ZOODShiftTrigger":
        self.scorer.fit(feats_train, feats_cal=feats_val)
        z_val = self.scorer.score_z(feats_val)
        rng = np.random.default_rng(self.seed + 55)
        w = min(self.window_size, max(1, len(z_val)))
        boot_means = np.empty(500, dtype=np.float64)
        for b in range(500):
            idx = rng.choice(len(z_val), size=w, replace=(w > len(z_val)))
            boot_means[b] = float(np.mean(z_val[idx]))
        q_tau = float(np.quantile(boot_means, self.id_fpr_quantile))
        self.tau_window_ = max(self.min_tau, q_tau)
        self._fitted = True
        return self

    def score_z(self, feats: Dict[str, np.ndarray]) -> np.ndarray:
        assert self._fitted
        return self.scorer.score_z(feats)

    def evaluate_trigger(self, feats_stream: Dict[str, np.ndarray]) -> Tuple[bool, float]:
        """Return (should_trigger, mean_window_z_ood) using the first window_size prompts."""
        assert self._fitted
        z = self.score_z(feats_stream)
        w = min(self.window_size, len(z))
        mean_z = float(np.mean(z[:w])) if w > 0 else 0.0
        return bool(mean_z > self.tau_window_), mean_z


def compute_probe_economics(
    costs_cand: np.ndarray,
    quals_cand: np.ndarray,
    costs_ref: np.ndarray,
    quals_ref: np.ndarray,
    probe_inf_usd: float,
    n_model_evals: int,
    horizons_T: Sequence[int] = (300, 600, 1000, 3000, 10000),
    c_ann_grid: Sequence[float] = (0.00, 0.01, 0.10),
) -> Dict[str, object]:
    """Compute diagnostic (excl. probe) and net amortized (incl. probe) Pareto and dollar savings."""
    cc = np.asarray(costs_cand, dtype=np.float64)
    qc = np.asarray(quals_cand, dtype=np.float64)
    cr = np.asarray(costs_ref, dtype=np.float64)
    qr = np.asarray(quals_ref, dtype=np.float64)

    dp_diag = matched_spend_pareto_delta(cc, qc, cr, qr)
    sav_diag = matched_quality_dollar_savings(cc, qc, cr, qr)
    usd_saved_q_diag = float(sav_diag["mean_cost_saved_usd"])

    horizon_rows: List[Dict[str, float]] = []
    for c_ann in c_ann_grid:
        probe_ann_usd = float(n_model_evals) * float(c_ann)
        probe_total_usd = float(probe_inf_usd) + probe_ann_usd
        if np.isfinite(usd_saved_q_diag) and usd_saved_q_diag > 1e-12:
            breakeven_T = float(probe_total_usd / usd_saved_q_diag)
        else:
            breakeven_T = float("inf")

        for T in horizons_T:
            probe_amort_q = probe_total_usd / float(T)
            cc_net = cc + probe_amort_q
            dp_net = matched_spend_pareto_delta(cc_net, qc, cr, qr)
            sav_net_hull = matched_quality_dollar_savings(cc_net, qc, cr, qr)
            if np.isfinite(usd_saved_q_diag):
                net_usd_total_T = float(T) * usd_saved_q_diag - probe_total_usd
                net_usd_per_1k_amort = 1000.0 * (usd_saved_q_diag - probe_amort_q)
            else:
                net_usd_total_T = float("nan")
                net_usd_per_1k_amort = float("nan")

            horizon_rows.append(
                {
                    "c_ann": float(c_ann),
                    "T": int(T),
                    "probe_inf_usd": float(probe_inf_usd),
                    "probe_ann_usd": probe_ann_usd,
                    "probe_total_usd": probe_total_usd,
                    "probe_amort_per_q": probe_amort_q,
                    "pareto_net_pp": float(dp_net * 100.0) if np.isfinite(dp_net) else float("nan"),
                    "pct_saved_net_hull": float(sav_net_hull["pct_cost_saved"]),
                    "usd_saved_per_1k_net_hull": float(sav_net_hull["usd_saved_per_1k"]),
                    "net_usd_total_T": net_usd_total_T,
                    "net_usd_per_1k_amort": net_usd_per_1k_amort,
                    "breakeven_T_star": breakeven_T,
                }
            )

    return {
        "pareto_diag_pp": float(dp_diag * 100.0) if np.isfinite(dp_diag) else float("nan"),
        "pct_saved_diag": float(sav_diag["pct_cost_saved"]),
        "usd_saved_per_q_diag": usd_saved_q_diag,
        "usd_saved_per_1k_diag": float(sav_diag["usd_saved_per_1k"]),
        "q_overlap_span": float(sav_diag["q_overlap_span"]),
        "horizons": horizon_rows,
    }
