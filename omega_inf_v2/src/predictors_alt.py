"""Track 1: Alternative offline cost predictors holding Q_hat fixed (zero test leakage).

Implements Family A (Huber, ElasticNet, Lasso, GammaGLM, TweedieGLM, QuantileLinear,
Spline+Ridge), Family C (HistGBR-Gamma/MAE/Quantile, ExtraTrees, RandomForest, MLP),
and Factorized Ex-Ante Token Cost Predictors (Ridge & HistGBR) predicting in_tok from
surface prompt cues and log(out_tok) from dense prompt features.
"""
from __future__ import annotations

import time
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import (
    ElasticNet,
    HuberRegressor,
    Lasso,
    QuantileRegressor,
    Ridge,
    TweedieRegressor,
)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import SplineTransformer


EPS_COST = 1e-7


def fit_fixed_quality_backbone(
    feats_train: Dict[str, np.ndarray],
    Q_train: np.ndarray,
    backbone: str = "ridge_dense",
    alpha_q: float = 3.0,
    seed: int = 42,
):
    """Fit Q_hat model identically to src/models/predictors.py so Q_hat is held fixed."""
    assert backbone in ("ridge_dense", "ridge_sparse", "hgb")
    if backbone == "ridge_sparse":
        m = Ridge(alpha=alpha_q, random_state=seed)
        m.fit(feats_train["sparse"], Q_train)
        return m
    if backbone == "ridge_dense":
        m = Ridge(alpha=alpha_q, random_state=seed)
        m.fit(feats_train["dense"], Q_train)
        return m
    models = []
    X = feats_train["dense"]
    for j in range(Q_train.shape[1]):
        h = HistGradientBoostingRegressor(
            max_iter=80,
            max_depth=5,
            learning_rate=0.08,
            l2_regularization=1.0,
            random_state=seed + j,
        )
        h.fit(X, Q_train[:, j])
        models.append(h)
    return models


def predict_fixed_quality(q_model, feats: Dict[str, np.ndarray], backbone: str = "ridge_dense") -> np.ndarray:
    X = feats["sparse"] if backbone == "ridge_sparse" else feats["dense"]
    if isinstance(q_model, list):
        out = np.column_stack([m.predict(X) for m in q_model])
    else:
        out = np.asarray(q_model.predict(X), dtype=np.float64)
    return np.clip(out, 0.0, 1.0)


def _duan_smearing(logC_true: np.ndarray, logC_hat_train: np.ndarray) -> np.ndarray:
    resid = logC_true - logC_hat_train
    return np.clip(np.mean(np.exp(np.clip(resid, -3.0, 3.0)), axis=0), 0.5, 3.0)


class AlternativeCostPredictor:
    """Unified wrapper for Track 1 offline cost predictors (strictly fit on id_train)."""

    SUPPORTED = (
        "Ridge-Dense",
        "Ridge-Sparse",
        "Huber-Dense",
        "ElasticNet-Dense",
        "Lasso-Dense",
        "ElasticNet-Sparse",
        "Lasso-Sparse",
        "GammaGLM-Dense",
        "TweedieGLM-Dense",
        "Quantile-Dense-50",
        "Quantile-Dense-80",
        "Spline-Ridge",
        "HistGBR-LogSq",
        "HistGBR-Gamma",
        "HistGBR-LogMAE",
        "HistGBR-LogQ80",
        "ExtraTrees-Log",
        "RandomForest-Log",
        "MLP-Log",
    )

    def __init__(self, method: str, seed: int = 42) -> None:
        if method not in self.SUPPORTED:
            raise ValueError(f"Unsupported offline predictor: {method!r}")
        self.method = method
        self.seed = int(seed)
        self.models = None
        self.spline: Optional[SplineTransformer] = None
        self.smearing: Optional[np.ndarray] = None
        self.fit_seconds: float = 0.0

    def _get_X(self, feats: Dict[str, np.ndarray], fit_spline: bool = False):
        if self.method in ("Ridge-Sparse", "ElasticNet-Sparse", "Lasso-Sparse"):
            return feats["sparse"]
        X_d = feats["dense"]
        if self.method == "Spline-Ridge":
            X_surf = X_d[:, :10]
            if fit_spline:
                self.spline = SplineTransformer(
                    n_knots=5,
                    degree=3,
                    knots="quantile",
                    extrapolation="constant",
                    include_bias=False,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    S = self.spline.fit_transform(X_surf)
            else:
                assert self.spline is not None
                S = self.spline.transform(X_surf)
            return np.hstack([S, X_d[:, 10:]])
        return X_d

    def fit(self, feats_train: Dict[str, np.ndarray], C_train: np.ndarray) -> "AlternativeCostPredictor":
        t0 = time.perf_counter()
        X = self._get_X(feats_train, fit_spline=True)
        C_pos = np.maximum(C_train, EPS_COST)
        logC = np.log(C_pos)
        M = C_train.shape[1]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.method in ("Ridge-Dense", "Ridge-Sparse"):
                m = Ridge(alpha=3.0, random_state=self.seed)
                m.fit(X, logC)
                self.models = m
                self.smearing = _duan_smearing(logC, m.predict(X))
            elif self.method == "Spline-Ridge":
                m = Ridge(alpha=10.0, random_state=self.seed)
                m.fit(X, logC)
                self.models = m
                self.smearing = _duan_smearing(logC, m.predict(X))
            elif self.method == "Huber-Dense":
                mods = []
                for j in range(M):
                    h = HuberRegressor(epsilon=1.35, alpha=1.0, max_iter=200, tol=1e-4)
                    h.fit(X, logC[:, j])
                    mods.append(h)
                self.models = mods
                pred = np.column_stack([m.predict(X) for m in mods])
                self.smearing = _duan_smearing(logC, pred)
            elif self.method in ("ElasticNet-Dense", "ElasticNet-Sparse"):
                a = 0.005 if "Dense" in self.method else 0.002
                mods = [
                    ElasticNet(alpha=a, l1_ratio=0.5, max_iter=1000, random_state=self.seed + j).fit(X, logC[:, j])
                    for j in range(M)
                ]
                self.models = mods
                pred = np.column_stack([m.predict(X) for m in mods])
                self.smearing = _duan_smearing(logC, pred)
            elif self.method in ("Lasso-Dense", "Lasso-Sparse"):
                a = 0.003 if "Dense" in self.method else 0.0015
                mods = [
                    Lasso(alpha=a, max_iter=1000, random_state=self.seed + j).fit(X, logC[:, j])
                    for j in range(M)
                ]
                self.models = mods
                pred = np.column_stack([m.predict(X) for m in mods])
                self.smearing = _duan_smearing(logC, pred)
            elif self.method == "GammaGLM-Dense":
                self.models = [
                    TweedieRegressor(power=2.0, link="log", alpha=0.05, max_iter=300, tol=1e-4).fit(X, C_pos[:, j])
                    for j in range(M)
                ]
            elif self.method == "TweedieGLM-Dense":
                self.models = [
                    TweedieRegressor(power=1.5, link="log", alpha=0.05, max_iter=300, tol=1e-4).fit(
                        X, np.maximum(C_train[:, j], 0.0)
                    )
                    for j in range(M)
                ]
            elif self.method in ("Quantile-Dense-50", "Quantile-Dense-80"):
                q_lvl = 0.50 if self.method.endswith("50") else 0.80
                if X.shape[0] > 2500:
                    rng_q = np.random.default_rng(self.seed)
                    q_idx = rng_q.choice(X.shape[0], size=2500, replace=False)
                    X_q, y_q = X[q_idx], logC[q_idx]
                else:
                    X_q, y_q = X, logC
                self.models = [
                    QuantileRegressor(quantile=q_lvl, alpha=0.005, solver="highs").fit(X_q, y_q[:, j])
                    for j in range(M)
                ]
            elif self.method == "HistGBR-LogSq":
                mods = [
                    HistGradientBoostingRegressor(
                        loss="squared_error",
                        max_iter=80,
                        max_depth=5,
                        learning_rate=0.08,
                        l2_regularization=1.0,
                        random_state=self.seed + 100 + j,
                    ).fit(X, logC[:, j])
                    for j in range(M)
                ]
                self.models = mods
                pred = np.column_stack([m.predict(X) for m in mods])
                self.smearing = _duan_smearing(logC, pred)
            elif self.method == "HistGBR-Gamma":
                self.models = [
                    HistGradientBoostingRegressor(
                        loss="gamma",
                        max_iter=80,
                        max_depth=5,
                        learning_rate=0.08,
                        l2_regularization=1.0,
                        random_state=self.seed + 100 + j,
                    ).fit(X, C_pos[:, j])
                    for j in range(M)
                ]
            elif self.method == "HistGBR-LogMAE":
                self.models = [
                    HistGradientBoostingRegressor(
                        loss="absolute_error",
                        max_iter=80,
                        max_depth=5,
                        learning_rate=0.08,
                        l2_regularization=1.0,
                        random_state=self.seed + 100 + j,
                    ).fit(X, logC[:, j])
                    for j in range(M)
                ]
            elif self.method == "HistGBR-LogQ80":
                self.models = [
                    HistGradientBoostingRegressor(
                        loss="quantile",
                        quantile=0.80,
                        max_iter=80,
                        max_depth=5,
                        learning_rate=0.08,
                        l2_regularization=1.0,
                        random_state=self.seed + 100 + j,
                    ).fit(X, logC[:, j])
                    for j in range(M)
                ]
            elif self.method == "ExtraTrees-Log":
                m = ExtraTreesRegressor(
                    n_estimators=100,
                    max_depth=12,
                    min_samples_leaf=5,
                    max_features="sqrt",
                    random_state=self.seed,
                    n_jobs=1,
                ).fit(X, logC)
                self.models = m
                self.smearing = _duan_smearing(logC, m.predict(X))
            elif self.method == "RandomForest-Log":
                m = RandomForestRegressor(
                    n_estimators=60,
                    max_depth=10,
                    min_samples_leaf=5,
                    max_features="sqrt",
                    random_state=self.seed,
                    n_jobs=1,
                ).fit(X, logC)
                self.models = m
                self.smearing = _duan_smearing(logC, m.predict(X))
            elif self.method == "MLP-Log":
                m = MLPRegressor(
                    hidden_layer_sizes=(128, 64),
                    alpha=1e-2,
                    max_iter=120,
                    early_stopping=True,
                    random_state=self.seed + 100,
                ).fit(X, logC)
                self.models = m
                self.smearing = _duan_smearing(logC, m.predict(X))

        self.fit_seconds = float(time.perf_counter() - t0)
        return self

    def predict_cost(self, feats: Dict[str, np.ndarray]) -> np.ndarray:
        """Predict strictly ex-ante dollar costs (N, M)."""
        X = self._get_X(feats, fit_spline=False)
        if isinstance(self.models, list):
            raw = np.column_stack([m.predict(X) for m in self.models])
        else:
            raw = np.asarray(self.models.predict(X), dtype=np.float64)

        if self.method in ("GammaGLM-Dense", "TweedieGLM-Dense", "HistGBR-Gamma"):
            return np.clip(raw, 1e-8, 10.0)

        log_pred = np.clip(raw, -18.0, 2.0)
        if self.smearing is not None:
            return np.maximum(np.exp(log_pred) * self.smearing[None, :] - EPS_COST, 1e-8)
        return np.maximum(np.exp(log_pred) - EPS_COST, 1e-8)


class FactorizedTokenCostPredictor:
    """Ex-ante separate input-token + output-token predictor combined via training tariffs.

    Never touches realized test token counts! Predicts:
      - in_tok_hat strictly from dense surface cues (standardized meta_10, cols 0..9)
      - log(out_tok_hat) strictly from dense prompt features (58 dims)
    and multiplies by training baseline tariffs (p_in_0, p_out_0) / 1e6.
    """

    def __init__(self, out_backbone: str = "ridge", seed: int = 42, use_smearing: bool = True) -> None:
        assert out_backbone in ("ridge", "hgb")
        self.out_backbone = out_backbone
        self.seed = int(seed)
        self.use_smearing = bool(use_smearing)
        self.in_model = None
        self.out_model = None
        self.out_smearing: Optional[np.ndarray] = None
        self.p_in_0: Optional[np.ndarray] = None
        self.p_out_0: Optional[np.ndarray] = None
        self.fit_seconds: float = 0.0

    def fit(
        self,
        feats_train: Dict[str, np.ndarray],
        in_tok_train: np.ndarray,
        out_tok_train: np.ndarray,
        p_in_0: np.ndarray,
        p_out_0: np.ndarray,
    ) -> "FactorizedTokenCostPredictor":
        t0 = time.perf_counter()
        X_d = feats_train["dense"]
        X_surf = X_d[:, :10]
        self.p_in_0 = np.asarray(p_in_0, dtype=np.float64).copy()
        self.p_out_0 = np.asarray(p_out_0, dtype=np.float64).copy()

        # Input tokens correlate near-linearly with prompt chars/words/non_ascii
        self.in_model = Ridge(alpha=1.0, random_state=self.seed)
        self.in_model.fit(X_surf, np.maximum(in_tok_train, 0.0))

        log_out = np.log(np.maximum(out_tok_train, 1.0))
        if self.out_backbone == "ridge":
            self.out_model = Ridge(alpha=3.0, random_state=self.seed + 10)
            self.out_model.fit(X_d, log_out)
            log_out_hat = self.out_model.predict(X_d)
        else:
            mods = []
            for j in range(out_tok_train.shape[1]):
                h = HistGradientBoostingRegressor(
                    loss="squared_error",
                    max_iter=80,
                    max_depth=5,
                    learning_rate=0.08,
                    l2_regularization=1.0,
                    random_state=self.seed + 20 + j,
                )
                h.fit(X_d, log_out[:, j])
                mods.append(h)
            self.out_model = mods
            log_out_hat = np.column_stack([m.predict(X_d) for m in mods])

        if self.use_smearing:
            self.out_smearing = _duan_smearing(log_out, log_out_hat)
        else:
            self.out_smearing = np.ones(out_tok_train.shape[1], dtype=np.float64)

        self.fit_seconds = float(time.perf_counter() - t0)
        return self

    def predict_tokens_and_cost(
        self, feats: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.in_model is not None and self.out_model is not None and self.out_smearing is not None
        assert self.p_in_0 is not None and self.p_out_0 is not None
        X_d = feats["dense"]
        in_hat = np.maximum(self.in_model.predict(X_d[:, :10]), 1.0)
        if isinstance(self.out_model, list):
            log_out_hat = np.column_stack([m.predict(X_d) for m in self.out_model])
        else:
            log_out_hat = np.asarray(self.out_model.predict(X_d), dtype=np.float64)
        out_hat = np.maximum(np.exp(np.clip(log_out_hat, 0.0, 12.0)) * self.out_smearing[None, :], 1.0)
        c_hat = np.maximum((in_hat * self.p_in_0[None, :] + out_hat * self.p_out_0[None, :]) / 1_000_000.0, 1e-8)
        return in_hat, out_hat, c_hat
