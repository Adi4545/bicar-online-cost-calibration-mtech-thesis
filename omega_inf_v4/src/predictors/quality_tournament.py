"""Training-only quality predictors, post-hoc calibrators, and ranking metrics (Sections 15-18).

STRICT TRAINING-ONLY FIREWALL:
  - Every predictor in `TournamentQualityPredictor` fits strictly on `id_train` prompt
    features (`feats_train`, optionally `domains_train` ONLY for `Domain-Mean` prior control).
  - Post-hoc `QualityCalibrator` (Platt, Isotonic, Train-Val per-model intercept) fits
    strictly on `(Q_hat_val, Q_val)` from `id_val` — NEVER on `id_test` or `ood_test`.
  - Target domain data NEVER touches training, feature selection, preprocessing,
    hyperparameters, calibration, or intercepts.
"""
from __future__ import annotations

import time
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge


SUPPORTED_PREDICTORS: Tuple[str, ...] = (
    "Ridge-Dense",
    "HistGBR-Reg",
    "LogisticRegression-Sparse",
    "LogisticRegression-Dense",
    "LogisticRegression-Sparse-C02",
    "Ridge-Sparse",
    "Ridge-Sparse-a30",
    "ElasticNet-Dense",
    "HistGradientBoostingClassifier",
    "ExtraTreesRegressor",
    "ExtraTreesClassifier",
    "RandomForestClassifier",
    "Pairwise-Diff-Ridge",
    "Pairwise-BTL-Logit",
    "Domain-Mean",
    "Global-Mean",
)

SUPPORTED_CALIBRATORS: Tuple[str, ...] = (
    "none",
    "platt",
    "isotonic",
    "intercept",
)


def _is_binary_target(y: np.ndarray) -> bool:
    u = np.unique(np.round(y, 6))
    return len(u) <= 2 and set(u.tolist()).issubset({0.0, 1.0})


def _expand_fractional_bernoulli(X, y: np.ndarray) -> Tuple[object, np.ndarray, Optional[np.ndarray]]:
    """Convert soft targets y in [0, 1] into exact fractional-Bernoulli weighted samples.

    For binary y in {0, 1}, returns (X, y_int, None) with zero duplication.
    For continuous y in [0, 1], duplicates positive/negative rows with weights (y, 1 - y)
    so logistic / tree cross-entropy fits exact E[Y | x].
    """
    y_clip = np.clip(np.asarray(y, dtype=np.float64), 0.0, 1.0)
    if _is_binary_target(y_clip):
        return X, (y_clip > 0.5).astype(np.int64), None

    m1 = y_clip > 1e-8
    m0 = (1.0 - y_clip) > 1e-8
    if sparse.issparse(X):
        X_exp = sparse.vstack([X[m1], X[m0]], format="csr")
    else:
        X_exp = np.vstack([X[m1], X[m0]])
    y_exp = np.concatenate([np.ones(int(m1.sum()), dtype=np.int64), np.zeros(int(m0.sum()), dtype=np.int64)])
    w_exp = np.concatenate([y_clip[m1], 1.0 - y_clip[m0]])
    return X_exp, y_exp, w_exp


class _ConstantProbModel:
    """Fallback constant predictor when a training column is degenerate."""

    def __init__(self, p: float) -> None:
        self.p = float(np.clip(p, 0.0, 1.0))

    def predict_pos(self, X) -> np.ndarray:
        return np.full(X.shape[0], self.p, dtype=np.float64)


class _ProbaWrapper:
    """Uniform wrapper extracting positive-class probability from binary sklearn classifiers."""

    def __init__(self, est) -> None:
        self.est = est

    def predict_pos(self, X) -> np.ndarray:
        proba = self.est.predict_proba(X)
        classes = list(self.est.classes_)
        if 1 in classes:
            idx = classes.index(1)
            return np.asarray(proba[:, idx], dtype=np.float64)
        return np.zeros(X.shape[0], dtype=np.float64)


def _fit_binary_or_soft_classifier(est_factory, X, y: np.ndarray):
    y_clip = np.clip(np.asarray(y, dtype=np.float64), 0.0, 1.0)
    if float(np.std(y_clip)) < 1e-9:
        return _ConstantProbModel(float(np.mean(y_clip)))
    X_exp, y_exp, w_exp = _expand_fractional_bernoulli(X, y_clip)
    if len(np.unique(y_exp)) < 2:
        return _ConstantProbModel(float(np.mean(y_clip)))
    est = est_factory()
    est.fit(X_exp, y_exp, sample_weight=w_exp)
    return _ProbaWrapper(est)


def _fit_pair_btl_utilities(
    X_dense: np.ndarray,
    Q_train: np.ndarray,
    reg: float = 20.0,
    maxiter: int = 80,
) -> Tuple[np.ndarray, Ridge, float]:
    """Fit joint BTL pairwise utility matrix W (M, d+1) via L-BFGS-B + anchor/scale on id_train."""
    n, d = X_dense.shape
    M = Q_train.shape[1]
    X_aug = np.column_stack([np.ones(n, dtype=np.float64), X_dense])

    # Pairwise weights |Q_a - Q_b| and signs sign(Q_a - Q_b); ties have weight 0
    diff_true = Q_train[:, :, None] - Q_train[:, None, :]
    W_ab = np.abs(diff_true)
    Y_sgn = np.sign(diff_true)
    z_sum = max(float(W_ab.sum()) * 0.5, 1.0)

    def obj_and_grad(w_flat: np.ndarray) -> Tuple[float, np.ndarray]:
        W = w_flat.reshape(M, d + 1)
        S = X_aug @ W.T  # (n, M)
        D = S[:, :, None] - S[:, None, :]
        margin = np.clip(Y_sgn * D, -30.0, 30.0)
        loss_pair = 0.5 * float(np.sum(W_ab * np.logaddexp(0.0, -margin))) / z_sum
        loss_reg = 0.5 * reg * float(np.sum(W[:, 1:] ** 2)) / max(n, 1)

        # d/dS_{i,a} of 0.5 * sum_{b} W_ab * log(1 + exp(-Y_sgn * (S_a - S_b)))
        sig_neg = 1.0 / (1.0 + np.exp(margin))
        g_pair = (-W_ab * Y_sgn * sig_neg) / z_sum  # skew-symmetric in (a, b)
        g_S = np.sum(g_pair, axis=2)  # (n, M)
        g_W = g_S.T @ X_aug
        g_W[:, 1:] += (reg / max(n, 1)) * W[:, 1:]
        return loss_pair + loss_reg, g_W.ravel()

    w0 = np.zeros(M * (d + 1), dtype=np.float64)
    res = minimize(obj_and_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-6})
    W_fit = res.x.reshape(M, d + 1)

    # Anchor mean quality on id_train and tune 1D logit scale on id_train ONLY
    alpha_anc = 10.0 if n < 1000 else 3.0
    anchor = Ridge(alpha=alpha_anc, random_state=42).fit(X_dense, Q_train.mean(axis=1))
    q_bar = np.clip(anchor.predict(X_dense), 0.02, 0.98)
    b_base = logit(q_bar)

    S_tr = X_aug @ W_fit.T
    S_c = S_tr - S_tr.mean(axis=1, keepdims=True)

    def scale_loss(sc: float) -> float:
        p = expit(np.clip(b_base[:, None] + sc * S_c, -15.0, 15.0))
        return float(np.mean((Q_train - p) ** 2))

    opt_sc = minimize_scalar(scale_loss, bounds=(0.0, 5.0), method="bounded")
    return W_fit, anchor, float(opt_sc.x)


class TournamentQualityPredictor:
    """Unified training-only quality predictor supporting all tournament candidates."""

    def __init__(self, method: str, seed: int = 101) -> None:
        if method not in SUPPORTED_PREDICTORS:
            raise ValueError(f"Unsupported quality predictor: {method!r}")
        self.method = method
        self.seed = int(seed)
        self.n_models: int = 0
        self.model = None
        self.global_mean_: Optional[np.ndarray] = None
        self.domain_means_: Dict[str, np.ndarray] = {}
        self.pair_models_: List[Tuple[int, int, object]] = []
        self.anchor_model_: Optional[Ridge] = None
        self.btl_W_: Optional[np.ndarray] = None
        self.btl_scale_: float = 1.0
        self.fit_seconds: float = 0.0
        self._fitted = False

    def fit(
        self,
        feats_train: Dict[str, np.ndarray],
        Q_train: np.ndarray,
        domains_train: Optional[np.ndarray] = None,
    ) -> "TournamentQualityPredictor":
        t0 = time.perf_counter()
        Q_tr = np.clip(np.asarray(Q_train, dtype=np.float64), 0.0, 1.0)
        n_tr, M = Q_tr.shape
        self.n_models = M
        self.global_mean_ = Q_tr.mean(axis=0).copy()
        X_d = feats_train["dense"]
        X_s = feats_train["sparse"]
        alpha_def = 10.0 if n_tr < 1000 else 3.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.method == "Global-Mean":
                self.model = None
            elif self.method == "Domain-Mean":
                if domains_train is not None:
                    d_arr = np.asarray(domains_train).astype(str)
                    for dv in np.unique(d_arr):
                        mask = d_arr == dv
                        cnt = float(mask.sum())
                        # Empirical-Bayes shrinkage toward global train mean (m_reg=5.0)
                        self.domain_means_[str(dv)] = (Q_tr[mask].sum(axis=0) + 5.0 * self.global_mean_) / (cnt + 5.0)
            elif self.method == "Ridge-Dense":
                self.model = Ridge(alpha=alpha_def, random_state=self.seed).fit(X_d, Q_tr)
            elif self.method == "Ridge-Sparse":
                a_sp = 10.0 if n_tr >= 1000 else 20.0
                self.model = Ridge(alpha=a_sp, random_state=self.seed).fit(X_s, Q_tr)
            elif self.method == "Ridge-Sparse-a30":
                self.model = Ridge(alpha=30.0, random_state=self.seed).fit(X_s, Q_tr)
            elif self.method == "ElasticNet-Dense":
                self.model = [
                    ElasticNet(alpha=0.005, l1_ratio=0.5, max_iter=600, random_state=self.seed + j).fit(X_d, Q_tr[:, j])
                    for j in range(M)
                ]
            elif self.method == "HistGBR-Reg":
                self.model = [
                    HistGradientBoostingRegressor(
                        max_iter=80,
                        max_depth=5,
                        learning_rate=0.08,
                        l2_regularization=1.0,
                        random_state=self.seed + j,
                    ).fit(X_d, Q_tr[:, j])
                    for j in range(M)
                ]
            elif self.method == "LogisticRegression-Dense":
                self.model = [
                    _fit_binary_or_soft_classifier(
                        lambda j=j: LogisticRegression(C=1.0, tol=1e-3, max_iter=100, solver="lbfgs", random_state=self.seed + j),
                        X_d,
                        Q_tr[:, j],
                    )
                    for j in range(M)
                ]
            elif self.method == "LogisticRegression-Sparse":
                self.model = [
                    _fit_binary_or_soft_classifier(
                        lambda j=j: LogisticRegression(C=1.0, tol=1e-3, max_iter=100, solver="lbfgs", random_state=self.seed + j),
                        X_s,
                        Q_tr[:, j],
                    )
                    for j in range(M)
                ]
            elif self.method == "LogisticRegression-Sparse-C02":
                self.model = [
                    _fit_binary_or_soft_classifier(
                        lambda j=j: LogisticRegression(C=0.2, tol=1e-3, max_iter=100, solver="lbfgs", random_state=self.seed + j),
                        X_s,
                        Q_tr[:, j],
                    )
                    for j in range(M)
                ]
            elif self.method == "HistGradientBoostingClassifier":
                self.model = [
                    _fit_binary_or_soft_classifier(
                        lambda j=j: HistGradientBoostingClassifier(
                            max_iter=60,
                            max_depth=5,
                            learning_rate=0.08,
                            l2_regularization=1.0,
                            random_state=self.seed + j,
                        ),
                        X_d,
                        Q_tr[:, j],
                    )
                    for j in range(M)
                ]
            elif self.method == "ExtraTreesRegressor":
                self.model = ExtraTreesRegressor(
                    n_estimators=50,
                    max_depth=12,
                    min_samples_leaf=5,
                    max_features="sqrt",
                    random_state=self.seed,
                    n_jobs=1,
                ).fit(X_d, Q_tr)
            elif self.method == "ExtraTreesClassifier":
                if _is_binary_target(Q_tr):
                    Y_bin = (Q_tr > 0.5).astype(np.int64)
                    # Multi-output ExtraTrees when all columns have both classes
                    if all(len(np.unique(Y_bin[:, j])) == 2 for j in range(M)):
                        self.model = ExtraTreesClassifier(
                            n_estimators=50,
                            max_depth=12,
                            min_samples_leaf=5,
                            max_features="sqrt",
                            random_state=self.seed,
                            n_jobs=1,
                        ).fit(X_d, Y_bin)
                    else:
                        self.model = [
                            _fit_binary_or_soft_classifier(
                                lambda j=j: ExtraTreesClassifier(
                                    n_estimators=40,
                                    max_depth=12,
                                    min_samples_leaf=5,
                                    max_features="sqrt",
                                    random_state=self.seed + j,
                                    n_jobs=1,
                                ),
                                X_d,
                                Q_tr[:, j],
                            )
                            for j in range(M)
                        ]
                else:
                    self.model = [
                        _fit_binary_or_soft_classifier(
                            lambda j=j: ExtraTreesClassifier(
                                n_estimators=40,
                                max_depth=10,
                                min_samples_leaf=8,
                                max_features="sqrt",
                                bootstrap=True,
                                max_samples=min(6000, n_tr),
                                random_state=self.seed + j,
                                n_jobs=1,
                            ),
                            X_d,
                            Q_tr[:, j],
                        )
                        for j in range(M)
                    ]
            elif self.method == "RandomForestClassifier":
                if _is_binary_target(Q_tr):
                    Y_bin = (Q_tr > 0.5).astype(np.int64)
                    if all(len(np.unique(Y_bin[:, j])) == 2 for j in range(M)):
                        self.model = RandomForestClassifier(
                            n_estimators=30,
                            max_depth=9,
                            min_samples_leaf=8,
                            max_features="sqrt",
                            max_samples=min(4000, n_tr),
                            random_state=self.seed,
                            n_jobs=1,
                        ).fit(X_d, Y_bin)
                    else:
                        self.model = [
                            _fit_binary_or_soft_classifier(
                                lambda j=j: RandomForestClassifier(
                                    n_estimators=30,
                                    max_depth=9,
                                    min_samples_leaf=10,
                                    max_features="sqrt",
                                    max_samples=min(4000, n_tr),
                                    random_state=self.seed + j,
                                    n_jobs=1,
                                ),
                                X_d,
                                Q_tr[:, j],
                            )
                            for j in range(M)
                        ]
                else:
                    self.model = [
                        _fit_binary_or_soft_classifier(
                            lambda j=j: RandomForestClassifier(
                                n_estimators=30,
                                max_depth=9,
                                min_samples_leaf=10,
                                max_features="sqrt",
                                max_samples=min(4000, n_tr),
                                random_state=self.seed + j,
                                n_jobs=1,
                            ),
                            X_d,
                            Q_tr[:, j],
                        )
                        for j in range(M)
                    ]
            elif self.method == "Pairwise-Diff-Ridge":
                # Anchor on prompt-mean quality + HodgeRank projection of discordant pairwise Ridge diffs
                self.anchor_model_ = Ridge(alpha=alpha_def, random_state=self.seed).fit(X_d, Q_tr.mean(axis=1))
                alpha_pair = max(15.0, alpha_def * 3.0)
                self.pair_models_ = []
                for a in range(M):
                    for b in range(a + 1, M):
                        diff = Q_tr[:, a] - Q_tr[:, b]
                        disc = np.abs(diff) > 1e-6
                        idx = np.where(disc)[0] if int(disc.sum()) >= 20 else np.arange(n_tr)
                        reg_ab = Ridge(alpha=alpha_pair, random_state=self.seed + a * M + b).fit(X_d[idx], diff[idx])
                        self.pair_models_.append((a, b, reg_ab))
            elif self.method == "Pairwise-BTL-Logit":
                reg_btl = 30.0 if n_tr < 2000 else 50.0
                self.btl_W_, self.anchor_model_, self.btl_scale_ = _fit_pair_btl_utilities(
                    X_d, Q_tr, reg=reg_btl, maxiter=50
                )

        self.fit_seconds = float(time.perf_counter() - t0)
        self._fitted = True
        return self

    def predict_quality(
        self,
        feats: Dict[str, np.ndarray],
        domains: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        assert self._fitted and self.global_mean_ is not None
        X_d = feats["dense"]
        X_s = feats["sparse"]
        n = X_d.shape[0]
        M = self.n_models

        if self.method == "Global-Mean":
            return np.tile(self.global_mean_[None, :], (n, 1))

        if self.method == "Domain-Mean":
            out = np.tile(self.global_mean_[None, :], (n, 1))
            if domains is not None and self.domain_means_:
                d_arr = np.asarray(domains).astype(str)
                for i, dv in enumerate(d_arr):
                    if dv in self.domain_means_:
                        out[i] = self.domain_means_[dv]
            return np.clip(out, 0.0, 1.0)

        if self.method in ("Ridge-Sparse", "Ridge-Sparse-a30"):
            return np.clip(np.asarray(self.model.predict(X_s), dtype=np.float64), 0.0, 1.0)

        if self.method in ("Ridge-Dense", "ExtraTreesRegressor"):
            return np.clip(np.asarray(self.model.predict(X_d), dtype=np.float64), 0.0, 1.0)

        if self.method in ("ElasticNet-Dense", "HistGBR-Reg"):
            out = np.column_stack([m.predict(X_d) for m in self.model])
            return np.clip(out, 0.0, 1.0)

        if self.method in ("LogisticRegression-Sparse", "LogisticRegression-Sparse-C02"):
            out = np.column_stack([m.predict_pos(X_s) for m in self.model])
            return np.clip(out, 0.0, 1.0)

        if self.method in ("LogisticRegression-Dense", "HistGradientBoostingClassifier"):
            out = np.column_stack([m.predict_pos(X_d) for m in self.model])
            return np.clip(out, 0.0, 1.0)

        if self.method in ("ExtraTreesClassifier", "RandomForestClassifier"):
            if isinstance(self.model, list):
                out = np.column_stack([m.predict_pos(X_d) for m in self.model])
            else:
                probas = self.model.predict_proba(X_d)
                cols = []
                for j in range(M):
                    pj = probas[j]
                    cls_j = list(self.model.classes_[j])
                    cols.append(pj[:, cls_j.index(1)] if 1 in cls_j else np.zeros(n, dtype=np.float64))
                out = np.column_stack(cols)
            return np.clip(out, 0.0, 1.0)

        if self.method == "Pairwise-Diff-Ridge":
            assert self.anchor_model_ is not None
            q_bar = np.asarray(self.anchor_model_.predict(X_d), dtype=np.float64)
            sum_diff = np.zeros((n, M), dtype=np.float64)
            for a, b, reg_ab in self.pair_models_:
                d_ab = np.asarray(reg_ab.predict(X_d), dtype=np.float64)
                sum_diff[:, a] += d_ab
                sum_diff[:, b] -= d_ab
            delta = sum_diff / float(M)
            return np.clip(q_bar[:, None] + delta, 0.0, 1.0)

        if self.method == "Pairwise-BTL-Logit":
            assert self.btl_W_ is not None and self.anchor_model_ is not None
            X_aug = np.column_stack([np.ones(n, dtype=np.float64), X_d])
            S = X_aug @ self.btl_W_.T
            S_c = S - S.mean(axis=1, keepdims=True)
            q_bar = np.clip(self.anchor_model_.predict(X_d), 0.02, 0.98)
            b_base = logit(q_bar)
            return np.clip(expit(np.clip(b_base[:, None] + self.btl_scale_ * S_c, -15.0, 15.0)), 0.0, 1.0)

        raise RuntimeError(f"Unhandled predictor method: {self.method}")


class QualityCalibrator:
    """Post-hoc per-model quality probability calibration fit strictly on id_val."""

    def __init__(self, mode: str = "none", intercept_reg: float = 10.0) -> None:
        if mode not in SUPPORTED_CALIBRATORS:
            raise ValueError(f"Unsupported calibration mode: {mode!r}")
        self.mode = mode
        self.intercept_reg = float(intercept_reg)
        self.n_models: int = 0
        self.models_: List[object] = []
        self.deltas_: Optional[np.ndarray] = None
        self._fitted = False

    def fit(self, Q_hat_val: np.ndarray, Q_val: np.ndarray) -> "QualityCalibrator":
        Qh = np.clip(np.asarray(Q_hat_val, dtype=np.float64), 0.0, 1.0)
        Qv = np.clip(np.asarray(Q_val, dtype=np.float64), 0.0, 1.0)
        n_val, M = Qv.shape
        self.n_models = M

        if self.mode == "none":
            self._fitted = True
            return self

        if self.mode == "intercept":
            # Shrunk additive per-model bias correction strictly on id_val
            resid_sum = np.sum(Qv - Qh, axis=0)
            self.deltas_ = resid_sum / (float(n_val) + self.intercept_reg)
            self._fitted = True
            return self

        self.models_ = []
        if self.mode == "platt":
            for j in range(M):
                z_j = logit(np.clip(Qh[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1)
                if float(np.std(z_j)) < 1e-8 or float(np.std(Qv[:, j])) < 1e-8:
                    self.models_.append(("const", float(np.mean(Qv[:, j]))))
                    continue
                X_exp, y_exp, w_exp = _expand_fractional_bernoulli(z_j, Qv[:, j])
                if len(np.unique(y_exp)) < 2:
                    self.models_.append(("const", float(np.mean(Qv[:, j]))))
                    continue
                lr = LogisticRegression(C=10.0, max_iter=200, solver="lbfgs")
                lr.fit(X_exp, y_exp, sample_weight=w_exp)
                # Guard against inverted negative slope on degenerate finite samples
                if float(lr.coef_[0, 0]) <= 0.0:
                    self.models_.append(("identity", 0.0))
                else:
                    self.models_.append(("platt", lr))
        elif self.mode == "isotonic":
            for j in range(M):
                if float(np.std(Qh[:, j])) < 1e-8:
                    self.models_.append(("const", float(np.mean(Qv[:, j]))))
                    continue
                iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                iso.fit(Qh[:, j], Qv[:, j])
                self.models_.append(("iso", iso))

        self._fitted = True
        return self

    def transform(self, Q_hat: np.ndarray) -> np.ndarray:
        assert self._fitted
        Qh = np.clip(np.asarray(Q_hat, dtype=np.float64), 0.0, 1.0)
        if self.mode == "none":
            return Qh
        if self.mode == "intercept":
            assert self.deltas_ is not None
            return np.clip(Qh + self.deltas_[None, :], 0.0, 1.0)

        n, M = Qh.shape
        out = np.empty((n, M), dtype=np.float64)
        for j in range(M):
            kind, obj = self.models_[j]
            if kind == "const":
                out[:, j] = float(obj)
            elif kind == "identity":
                out[:, j] = Qh[:, j]
            elif kind == "platt":
                z_j = logit(np.clip(Qh[:, j], 1e-4, 1.0 - 1e-4)).reshape(-1, 1)
                classes = list(obj.classes_)
                idx = classes.index(1)
                out[:, j] = obj.predict_proba(z_j)[:, idx]
            elif kind == "iso":
                out[:, j] = obj.predict(Qh[:, j])
        return np.clip(out, 0.0, 1.0)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """10-bin uniform Expected Calibration Error on [0, 1] for binary or soft targets."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    n = len(yt)
    if n == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (yp >= edges[b]) & (yp <= edges[b + 1])
        else:
            mask = (yp >= edges[b]) & (yp < edges[b + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / float(n)) * abs(float(yt[mask].mean()) - float(yp[mask].mean()))
    return float(ece)


def _fast_rankdata_2d(A: np.ndarray) -> np.ndarray:
    """Exact average-tie 1-based rank along axis=1 (~2000x faster than scipy.stats.rankdata)."""
    a = np.asarray(A, dtype=np.float64)
    lt = np.sum(a[:, :, None] > a[:, None, :], axis=2)
    eq = np.sum(a[:, :, None] == a[:, None, :], axis=2)
    return 1.0 + lt + 0.5 * (eq - 1.0)


def compute_quality_ranking_metrics(
    Q_true: np.ndarray,
    Q_hat: np.ndarray,
    C_hat: Optional[np.ndarray] = None,
    lambda_ref: Optional[float] = None,
    close_gap_thresh: float = 0.05,
) -> Dict[str, float]:
    """Compute calibration, probabilistic error, and pairwise model-ordering metrics (Sections 16-17)."""
    Yt = np.clip(np.asarray(Q_true, dtype=np.float64), 0.0, 1.0)
    Yp = np.clip(np.asarray(Q_hat, dtype=np.float64), 0.0, 1.0)
    N, M = Yt.shape

    err = Yt - Yp
    mse = float(np.mean(err ** 2))
    mae = float(np.mean(np.abs(err)))
    brier = mse  # Exact proper Brier score E[(Y - P)^2] for Y in {0, 1} or [0, 1]
    p_clip = np.clip(Yp, 1e-6, 1.0 - 1e-6)
    logloss = float(-np.mean(Yt * np.log(p_clip) + (1.0 - Yt) * np.log(1.0 - p_clip)))
    ece = compute_ece(Yt, Yp, n_bins=10)

    # Top-1 quality regret (choosing argmax_m Q_hat vs oracle argmax_m Q_true)
    chosen_q = np.argmax(Yp, axis=1)
    top1_regret = float(np.mean(Yt.max(axis=1) - Yt[np.arange(N), chosen_q]))

    # Vectorized within-prompt Spearman rank correlation
    valid_sp = (np.std(Yt, axis=1) > 1e-9) & (np.std(Yp, axis=1) > 1e-9)
    if int(valid_sp.sum()) > 0:
        rt = _fast_rankdata_2d(Yt[valid_sp])
        rp = _fast_rankdata_2d(Yp[valid_sp])
        rt_c = rt - rt.mean(axis=1, keepdims=True)
        rp_c = rp - rp.mean(axis=1, keepdims=True)
        den = np.sqrt(np.sum(rt_c ** 2, axis=1) * np.sum(rp_c ** 2, axis=1))
        ok = den > 1e-12
        spearman_mean = float(np.mean(np.sum(rt_c[ok] * rp_c[ok], axis=1) / den[ok])) if ok.any() else float("nan")
    else:
        spearman_mean = float("nan")

    # Pairwise model-ordering inversion rate & inversion magnitude across all discordant pairs (a < b)
    iu, ju = np.triu_indices(M, k=1)
    dq_true = Yt[:, iu] - Yt[:, ju]  # (N, P)
    dq_hat = Yp[:, iu] - Yp[:, ju]
    disc = np.abs(dq_true) > 1e-6
    inv_strict = disc & (dq_true * dq_hat < -1e-12)
    inv_tie = disc & (np.abs(dq_hat) <= 1e-12)
    inv_soft = inv_strict.astype(np.float64) + 0.5 * inv_tie.astype(np.float64)

    n_disc = int(disc.sum())
    if n_disc > 0:
        pair_inv_rate = float(inv_soft[disc].mean())
        pair_inv_regret = float((np.abs(dq_true) * inv_soft)[disc].mean())
        n_strict = int(inv_strict.sum())
        pair_inv_mag_cond = float(np.abs(dq_true[inv_strict]).mean()) if n_strict > 0 else 0.0
    else:
        pair_inv_rate = 0.0
        pair_inv_regret = 0.0
        pair_inv_mag_cond = 0.0

    # Near routing score gaps < close_gap_thresh (0.05) using fixed reference lambda & C_hat
    close_query_frac = float("nan")
    pair_inv_rate_close = float("nan")
    pair_inv_regret_close = float("nan")
    pair_inv_rate_pred_close = float("nan")
    pair_inv_rate_top2_close = float("nan")
    if C_hat is not None and lambda_ref is not None and np.isfinite(lambda_ref):
        C_arr = np.asarray(C_hat, dtype=np.float64)
        # Inherently close routing pairs (fixed across all predictors for apples-to-apples comparison)
        S_true_ref = Yt - float(lambda_ref) * C_arr
        ds_true = np.abs(S_true_ref[:, iu] - S_true_ref[:, ju])
        disc_true_close = disc & (ds_true < close_gap_thresh)
        if int(disc_true_close.sum()) > 0:
            pair_inv_rate_close = float(inv_soft[disc_true_close].mean())
            pair_inv_regret_close = float((np.abs(dq_true) * inv_soft)[disc_true_close].mean())

        S_hat = Yp - float(lambda_ref) * C_arr
        s_sorted = np.sort(S_hat, axis=1)
        top2_gap = s_sorted[:, -1] - s_sorted[:, -2]
        close_q = top2_gap < close_gap_thresh
        close_query_frac = float(close_q.mean())

        ds_hat = np.abs(S_hat[:, iu] - S_hat[:, ju])
        disc_pred_close = disc & (ds_hat < close_gap_thresh)
        if int(disc_pred_close.sum()) > 0:
            pair_inv_rate_pred_close = float(inv_soft[disc_pred_close].mean())

        # Top-2 predicted routing arms specifically on close-call queries
        if int(close_q.sum()) > 0:
            ord_s = np.argsort(S_hat[close_q], axis=1)
            m1 = ord_s[:, -1]
            m2 = ord_s[:, -2]
            rows_c = np.where(close_q)[0]
            dq_t2 = Yt[rows_c, m1] - Yt[rows_c, m2]
            dq_h2 = Yp[rows_c, m1] - Yp[rows_c, m2]
            d2 = np.abs(dq_t2) > 1e-6
            if int(d2.sum()) > 0:
                i2 = (dq_t2 * dq_h2 < -1e-12).astype(np.float64) + 0.5 * (np.abs(dq_h2) <= 1e-12).astype(np.float64)
                pair_inv_rate_top2_close = float(i2[d2].mean())

    return {
        "mse": mse,
        "brier": brier,
        "mae": mae,
        "logloss": logloss,
        "ece": ece,
        "top1_q_regret": top1_regret,
        "spearman_within_prompt": spearman_mean,
        "pair_inv_rate": pair_inv_rate,
        "pair_inv_regret": pair_inv_regret,
        "pair_inv_mag_cond": pair_inv_mag_cond,
        "close005_query_frac": close_query_frac,
        "pair_inv_rate_close005": pair_inv_rate_close,
        "pair_inv_regret_close005": pair_inv_regret_close,
        "pair_inv_rate_pred_close005": pair_inv_rate_pred_close,
        "pair_inv_rate_top2_close005": pair_inv_rate_top2_close,
    }
