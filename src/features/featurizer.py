"""Leakage-safe prompt featurizer combining fast structural cues (incl. non-ASCII ratio) + TF-IDF SVD."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from src.routing.bicar import extract_fast_prompt_meta


def extract_surface_features(prompts: np.ndarray) -> np.ndarray:
    """Canonical 10-dim deterministic ex-ante surface features (col 3 = non_ascii_ratio)."""
    return extract_fast_prompt_meta(prompts)


class PromptFeaturizer:
    """Fits TF-IDF, TruncatedSVD, and surface scaler strictly on training prompts.

    Produces:
      - `dense`: (N, 10 + svd_dim) standardized & [-5, 5]-clipped [meta_10 | svd_k]
      - `bicar_ctx`: (N, min(18, 10 + svd_dim)) compact BiCaR context [meta_10 | top-8 SVD]
        where column 3 is strictly standardized `non_ascii_ratio` (matching pm_cols=(3,)).
      - `svd_unit`: L2-normalized SVD vectors for cosine k-NN OOD scoring
      - `sparse`: CSR [TF-IDF | 0.25 * meta_10] for sparse Ridge diagnostics
      - `surface_raw`: unscaled 10-dim structural cues
    """

    def __init__(
        self,
        max_features: int = 10000,
        svd_dim: int = 48,
        ctx_svd_dim: int = 8,
        ngram_range: Tuple[int, int] = (1, 2),
        random_state: int = 42,
    ) -> None:
        self.max_features = max_features
        self.svd_dim = svd_dim
        self.ctx_svd_dim = ctx_svd_dim
        self.ngram_range = ngram_range
        self.random_state = random_state

        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
            min_df=2,
            max_df=0.98,
        )
        self.svd: Optional[TruncatedSVD] = None
        self.surf_scaler = StandardScaler()
        self.dense_scaler = StandardScaler()
        self._fitted = False

    def fit(self, prompts: np.ndarray) -> "PromptFeaturizer":
        self.fit_transform_all(prompts)
        return self

    def fit_transform_all(self, prompts: np.ndarray) -> dict:
        X_tfidf = self.tfidf.fit_transform(prompts)
        eff_dim = min(self.svd_dim, max(2, X_tfidf.shape[1] - 1), max(2, X_tfidf.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=eff_dim, random_state=self.random_state)
        X_svd = self.svd.fit_transform(X_tfidf)
        X_surf_raw = extract_surface_features(prompts)
        X_surf = self.surf_scaler.fit_transform(X_surf_raw)
        X_dense = np.clip(self.dense_scaler.fit_transform(np.hstack([X_surf_raw, X_svd])), -5.0, 5.0)
        ctx_k = min(10 + self.ctx_svd_dim, X_dense.shape[1])
        X_bicar_ctx = X_dense[:, :ctx_k].copy()
        norms = np.linalg.norm(X_svd, axis=1, keepdims=True)
        X_unit = X_svd / np.maximum(norms, 1e-12)
        X_sparse = sparse.hstack([X_tfidf, sparse.csr_matrix(X_surf * 0.25)], format="csr")
        self._fitted = True
        return {
            "dense": X_dense,
            "bicar_ctx": X_bicar_ctx,
            "svd_unit": X_unit,
            "sparse": X_sparse,
            "surface_raw": X_surf_raw,
        }

    def transform_dense(self, prompts: np.ndarray) -> np.ndarray:
        assert self._fitted and self.svd is not None, "Call fit() before transform()."
        X_tfidf = self.tfidf.transform(prompts)
        X_svd = self.svd.transform(X_tfidf)
        X_surf_raw = extract_surface_features(prompts)
        return np.clip(self.dense_scaler.transform(np.hstack([X_surf_raw, X_svd])), -5.0, 5.0)

    def transform_svd_raw(self, prompts: np.ndarray) -> np.ndarray:
        """L2-normalized SVD embedding (ideal for cosine k-NN OOD scoring)."""
        assert self._fitted and self.svd is not None, "Call fit() before transform()."
        X_svd = self.svd.transform(self.tfidf.transform(prompts))
        norms = np.linalg.norm(X_svd, axis=1, keepdims=True)
        return X_svd / np.maximum(norms, 1e-12)

    def transform_sparse_with_surface(self, prompts: np.ndarray) -> sparse.csr_matrix:
        assert self._fitted, "Call fit() before transform()."
        X_tfidf = self.tfidf.transform(prompts)
        X_surf = self.surf_scaler.transform(extract_surface_features(prompts))
        return sparse.hstack([X_tfidf, sparse.csr_matrix(X_surf * 0.25)], format="csr")

    def transform_all(self, prompts: np.ndarray) -> dict:
        assert self._fitted and self.svd is not None, "Call fit() before transform()."
        X_tfidf = self.tfidf.transform(prompts)
        X_svd = self.svd.transform(X_tfidf)
        X_surf_raw = extract_surface_features(prompts)
        X_surf = self.surf_scaler.transform(X_surf_raw)
        X_dense = np.clip(self.dense_scaler.transform(np.hstack([X_surf_raw, X_svd])), -5.0, 5.0)
        ctx_k = min(10 + self.ctx_svd_dim, X_dense.shape[1])
        X_bicar_ctx = X_dense[:, :ctx_k].copy()
        norms = np.linalg.norm(X_svd, axis=1, keepdims=True)
        X_unit = X_svd / np.maximum(norms, 1e-12)
        X_sparse = sparse.hstack([X_tfidf, sparse.csr_matrix(X_surf * 0.25)], format="csr")
        return {
            "dense": X_dense,
            "bicar_ctx": X_bicar_ctx,
            "svd_unit": X_unit,
            "sparse": X_sparse,
            "surface_raw": X_surf_raw,
        }
