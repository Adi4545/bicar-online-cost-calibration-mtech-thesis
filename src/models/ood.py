"""Unsupervised OOD distance scorers fit strictly on ID training prompts."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.covariance import LedoitWolf


class BaseOODScorer:
    """Base class returning standardized z_ood(x) = (d(x) - mu_id) / sigma_id."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.mu_: float = 0.0
        self.sigma_: float = 1.0
        self.q90_: float = 0.0
        self.q95_: float = 0.0
        self._fitted = False

    def _raw_score(self, feats: Dict[str, np.ndarray], ens_std: Optional[np.ndarray] = None) -> np.ndarray:
        raise NotImplementedError

    def _calibrate_stats(self, raw_id: np.ndarray) -> None:
        self.mu_ = float(np.mean(raw_id))
        self.sigma_ = float(max(np.std(raw_id), 1e-8))
        self.q90_ = float(np.quantile(raw_id, 0.90))
        self.q95_ = float(np.quantile(raw_id, 0.95))
        self._fitted = True

    def score_raw(self, feats: Dict[str, np.ndarray], ens_std: Optional[np.ndarray] = None) -> np.ndarray:
        assert self._fitted
        return self._raw_score(feats, ens_std=ens_std)

    def score_z(self, feats: Dict[str, np.ndarray], ens_std: Optional[np.ndarray] = None) -> np.ndarray:
        raw = self.score_raw(feats, ens_std=ens_std)
        return (raw - self.mu_) / self.sigma_

    def excess_above_q90_z(self, feats: Dict[str, np.ndarray], ens_std: Optional[np.ndarray] = None) -> np.ndarray:
        """Zero for typical ID queries (below ID 90th percentile), positive standardized excess above q90."""
        raw = self.score_raw(feats, ens_std=ens_std)
        return np.maximum(0.0, (raw - self.q90_) / self.sigma_)


class MahalanobisOOD(BaseOODScorer):
    """Regularized Mahalanobis distance in standardized SVD+surface prompt space (Ledoit-Wolf)."""

    def __init__(self) -> None:
        super().__init__(name="mahalanobis")
        self.mean_: Optional[np.ndarray] = None
        self.prec_: Optional[np.ndarray] = None

    def fit(self, feats_train: Dict[str, np.ndarray], feats_cal: Optional[Dict[str, np.ndarray]] = None) -> "MahalanobisOOD":
        X = feats_train["dense"]
        lw = LedoitWolf().fit(X)
        self.mean_ = lw.location_.copy()
        self.prec_ = lw.precision_.copy()
        raw_ref = self._raw_score(feats_cal if feats_cal is not None else feats_train)
        self._calibrate_stats(raw_ref)
        return self

    def _raw_score(self, feats: Dict[str, np.ndarray], ens_std: Optional[np.ndarray] = None) -> np.ndarray:
        diff = feats["dense"] - self.mean_[None, :]
        # sqrt( (x-mu)^T Sigma^{-1} (x-mu) )
        d2 = np.einsum("ij,jk,ik->i", diff, self.prec_, diff)
        return np.sqrt(np.maximum(d2, 0.0))


class CosineKNNOOD(BaseOODScorer):
    """Mean cosine distance to k nearest ID training prompts in L2-normalized SVD space."""

    def __init__(self, k: int = 15, max_bank: int = 8000, random_state: int = 42) -> None:
        super().__init__(name="cosine_knn")
        self.k = k
        self.max_bank = max_bank
        self.random_state = random_state
        self.bank_: Optional[np.ndarray] = None

    def fit(self, feats_train: Dict[str, np.ndarray], feats_cal: Optional[Dict[str, np.ndarray]] = None) -> "CosineKNNOOD":
        U = feats_train["svd_unit"]
        if len(U) > self.max_bank:
            rng = np.random.default_rng(self.random_state)
            idx = rng.choice(len(U), size=self.max_bank, replace=False)
            self.bank_ = U[idx].astype(np.float32, copy=True)
        else:
            self.bank_ = U.astype(np.float32, copy=True)
        raw_ref = self._raw_score(feats_cal if feats_cal is not None else feats_train, exclude_self=(feats_cal is None))
        self._calibrate_stats(raw_ref)
        return self

    def _raw_score(
        self,
        feats: Dict[str, np.ndarray],
        ens_std: Optional[np.ndarray] = None,
        exclude_self: bool = False,
    ) -> np.ndarray:
        U = feats["svd_unit"].astype(np.float32, copy=False)
        n = len(U)
        out = np.empty(n, dtype=np.float64)
        k_eff = min(self.k + (1 if exclude_self else 0), len(self.bank_))
        batch = 1024
        B_T = self.bank_.T
        for s in range(0, n, batch):
            sims = U[s : s + batch] @ B_T  # (b, bank)
            # Top-k similarities via argpartition
            topk_idx = np.argpartition(sims, -k_eff, axis=1)[:, -k_eff:]
            topk_vals = np.take_along_axis(sims, topk_idx, axis=1)
            if exclude_self and k_eff > 1:
                topk_vals = np.sort(topk_vals, axis=1)[:, :-1]
            out[s : s + batch] = 1.0 - np.mean(topk_vals, axis=1)
        return out


class EnsembleVarOOD(BaseOODScorer):
    """Mean bootstrap ensemble epistemic std across model quality gains."""

    def __init__(self) -> None:
        super().__init__(name="ensemble_var")

    def fit(self, ens_std_cal: np.ndarray) -> "EnsembleVarOOD":
        raw_ref = np.mean(ens_std_cal, axis=1)
        self._calibrate_stats(raw_ref)
        return self

    def _raw_score(self, feats: Dict[str, np.ndarray], ens_std: Optional[np.ndarray] = None) -> np.ndarray:
        assert ens_std is not None, "EnsembleVarOOD requires ens_std."
        return np.mean(ens_std, axis=1)


class LengthOnlyOOD(BaseOODScorer):
    """Ablation control: standardized absolute z-score of log prompt length only."""

    def __init__(self) -> None:
        super().__init__(name="length_only")
        self.len_mu_: float = 0.0
        self.len_sd_: float = 1.0

    def fit(self, feats_train: Dict[str, np.ndarray], feats_cal: Optional[Dict[str, np.ndarray]] = None) -> "LengthOnlyOOD":
        L_tr = feats_train["surface_raw"][:, 0]
        self.len_mu_ = float(np.mean(L_tr))
        self.len_sd_ = float(max(np.std(L_tr), 1e-8))
        raw_ref = self._raw_score(feats_cal if feats_cal is not None else feats_train)
        self._calibrate_stats(raw_ref)
        return self

    def _raw_score(self, feats: Dict[str, np.ndarray], ens_std: Optional[np.ndarray] = None) -> np.ndarray:
        return np.abs(feats["surface_raw"][:, 0] - self.len_mu_) / self.len_sd_
