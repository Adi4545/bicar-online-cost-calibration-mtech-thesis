"""Ex-ante quality and ex-ante cost predictors (strictly zero realized-cost leakage)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor


class ExAnteRoutingPredictors:
    """Predicts per-model quality q_hat(x) and ex-ante cost c_hat(x) strictly from prompt features.

    Also fits a lightweight K-member bootstrap ensemble on dense/sparse features to quantify
    epistemic prediction uncertainty sigma_ens(x) without any labels at test time.
    """

    def __init__(
        self,
        backbone: str = "ridge_sparse",
        alpha_q: float = 3.0,
        alpha_c: float = 3.0,
        n_ensemble: int = 5,
        random_state: int = 42,
    ) -> None:
        assert backbone in ("ridge_sparse", "ridge_dense", "hgb", "mlp")
        self.backbone = backbone
        self.alpha_q = alpha_q
        self.alpha_c = alpha_c
        self.n_ensemble = n_ensemble
        self.random_state = random_state

        self.q_model = None
        self.c_model = None
        self.ens_q_models: List[object] = []
        self.prior_q_mean: Optional[np.ndarray] = None
        self.prior_c_mean: Optional[np.ndarray] = None
        self.cost_log_std: Optional[np.ndarray] = None
        self.cheapest_idx: int = 0
        self._eps_cost: float = 1e-7
        self._fitted = False

    def _select_X(self, feats: Dict[str, np.ndarray]):
        if self.backbone == "ridge_sparse":
            return feats["sparse"]
        return feats["dense"]

    def _fit_single_multioutput(self, X, Y: np.ndarray, alpha: float, seed: int):
        if self.backbone in ("ridge_sparse", "ridge_dense"):
            m = Ridge(alpha=alpha, random_state=seed)
            m.fit(X, Y)
            return m
        elif self.backbone == "mlp":
            m = MLPRegressor(
                hidden_layer_sizes=(128, 64),
                alpha=1e-2,
                max_iter=40,
                early_stopping=True,
                random_state=seed,
            )
            m.fit(X, Y)
            return m
        else:  # HistGradientBoostingRegressor per output model
            models = []
            for j in range(Y.shape[1]):
                h = HistGradientBoostingRegressor(
                    max_iter=80,
                    max_depth=5,
                    learning_rate=0.08,
                    l2_regularization=1.0,
                    random_state=seed + j,
                )
                h.fit(X, Y[:, j])
                models.append(h)
            return models

    @staticmethod
    def _predict_multioutput(model, X) -> np.ndarray:
        if isinstance(model, list):
            return np.column_stack([m.predict(X) for m in model])
        return np.asarray(model.predict(X), dtype=np.float64)

    def fit(self, feats_train: Dict[str, np.ndarray], Q_train: np.ndarray, C_train: np.ndarray) -> "ExAnteRoutingPredictors":
        X = self._select_X(feats_train)
        n, m = Q_train.shape

        self.prior_q_mean = Q_train.mean(axis=0).copy()
        self.prior_c_mean = C_train.mean(axis=0).copy()
        self.cheapest_idx = int(np.argmin(self.prior_c_mean))

        # Quality predictor on [0, 1]
        self.q_model = self._fit_single_multioutput(X, Q_train, self.alpha_q, self.random_state)

        # Ex-ante log-cost predictor (prevents negative cost predictions and handles heavy tails)
        logC = np.log(np.maximum(C_train, 0.0) + self._eps_cost)
        self.c_model = self._fit_single_multioutput(X, logC, self.alpha_c, self.random_state + 100)
        logC_hat = self._predict_multioutput(self.c_model, X)
        resid = logC - logC_hat
        self.cost_log_std = np.std(resid, axis=0)
        # Smearing correction (Duan's smearing estimator) for unbiased level expectation from log-regression
        self._smearing = np.clip(np.mean(np.exp(np.clip(resid, -3.0, 3.0)), axis=0), 0.5, 3.0)

        # Lightweight bootstrap ensemble (always Ridge on dense/sparse for speed and clean epistemic variance)
        rng = np.random.default_rng(self.random_state + 777)
        self.ens_q_models = []
        X_ens = feats_train["dense"] if self.backbone != "ridge_sparse" else feats_train["sparse"]
        for k in range(self.n_ensemble):
            b_idx = rng.integers(0, n, size=n)
            ek = Ridge(alpha=self.alpha_q, random_state=self.random_state + 200 + k)
            ek.fit(X_ens[b_idx], Q_train[b_idx])
            self.ens_q_models.append(ek)

        self._fitted = True
        return self

    def predict_quality(self, feats: Dict[str, np.ndarray]) -> np.ndarray:
        assert self._fitted
        X = self._select_X(feats)
        q_hat = self._predict_multioutput(self.q_model, X)
        return np.clip(q_hat, 0.0, 1.0)

    def predict_cost(self, feats: Dict[str, np.ndarray], ucb_kappa: float = 0.0) -> np.ndarray:
        """Ex-ante predicted dollar cost per model. NEVER accesses realized test costs."""
        assert self._fitted and self.cost_log_std is not None
        X = self._select_X(feats)
        logC_hat = np.clip(self._predict_multioutput(self.c_model, X), -18.0, 2.0)
        if ucb_kappa > 0.0:
            c_hat = np.exp(logC_hat + ucb_kappa * self.cost_log_std[None, :]) - self._eps_cost
        else:
            c_hat = np.exp(logC_hat) * self._smearing[None, :] - self._eps_cost
        return np.maximum(c_hat, 1e-8)

    def predict_ensemble_gain_std(self, feats: Dict[str, np.ndarray]) -> np.ndarray:
        """Per-query, per-model epistemic std of predicted quality gain over cheapest anchor."""
        assert self._fitted
        X_ens = feats["dense"] if self.backbone != "ridge_sparse" else feats["sparse"]
        c0 = self.cheapest_idx
        preds = []
        for ek in self.ens_q_models:
            q_k = np.clip(ek.predict(X_ens), 0.0, 1.0)
            gains_k = q_k - q_k[:, [c0]]
            preds.append(gains_k)
        stack = np.stack(preds, axis=0)  # (K, N, M)
        return np.std(stack, axis=0)     # (N, M)
