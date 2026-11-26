"""Loaders for the newly sealed untouched benchmarks under omega_inf_v2/data/.

STRICT QUARANTINE RULE: Never evaluate routing policies or fit offline predictors on these
datasets until Stage 4 finalists are frozen and SHA-256 locked!
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.data.loaders import RoutingDataset

DATA_DIR_V2 = Path(__file__).resolve().parents[1] / "data"


def infer_tariffs_train_only(
    in_tok_tr: np.ndarray,
    out_tok_tr: np.ndarray,
    C_tr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Infer positive (p_in_0, p_out_0) tariffs ($/1M tok) strictly on training rows via OLS."""
    M = C_tr.shape[1]
    p_in = np.zeros(M, dtype=np.float64)
    p_out = np.zeros(M, dtype=np.float64)
    for j in range(M):
        X_tok = np.column_stack([np.maximum(in_tok_tr[:, j], 0.0) / 1e6, np.maximum(out_tok_tr[:, j], 0.0) / 1e6])
        coef, *_ = np.linalg.lstsq(X_tok, np.maximum(C_tr[:, j], 0.0), rcond=None)
        p_in[j] = max(float(coef[0]), 1e-4)
        p_out[j] = max(float(coef[1]), 1e-4)
    return p_in, p_out


def _load_wide_with_tokens(
    parquet_path: Path,
    name: str,
    cost_scale: float = 1.0,
    return_tokens: bool = False,
):
    df = pd.read_parquet(parquet_path)
    models = sorted([c.replace("score__", "") for c in df.columns if c.startswith("score__")])
    score_cols = [f"score__{m}" for m in models]
    cost_cols = [f"cost__{m}" for m in models]
    Q = np.clip(df[score_cols].to_numpy(dtype=np.float64), 0.0, 1.0)
    C = np.maximum(df[cost_cols].to_numpy(dtype=np.float64), 0.0) * cost_scale
    subdatasets = df["subdataset"].astype(str).to_numpy() if "subdataset" in df.columns else df["domain"].astype(str).to_numpy()
    off_splits = df["official_split"].astype(str).to_numpy() if "official_split" in df.columns else None

    ds = RoutingDataset(
        name=name,
        prompts=df["prompt"].astype(str).to_numpy(),
        prompt_hashes=df["prompt_hash"].astype(str).to_numpy(),
        domains=df["domain"].astype(str).to_numpy(),
        subdatasets=subdatasets,
        Q=Q,
        C=C,
        model_names=models,
        sample_ids=df["prompt_hash"].astype(str).to_numpy(),
        official_splits=off_splits,
        audit_info={"n_rows": len(df), "n_models": len(models), "n_domains": int(df["domain"].nunique())},
    )
    if not return_tokens:
        return ds

    in_tok = df[[f"in_tok__{m}" for m in models]].to_numpy(dtype=np.float64)
    out_tok = df[[f"out_tok__{m}" for m in models]].to_numpy(dtype=np.float64)
    if f"p_in__{models[0]}" in df.columns:
        p_in = df[[f"p_in__{m}" for m in models]].median(axis=0).to_numpy(dtype=np.float64)
        p_out = df[[f"p_out__{m}" for m in models]].median(axis=0).to_numpy(dtype=np.float64)
    else:
        # Force train-only tariff inference via infer_tariffs_train_only(...) at evaluation time
        p_in = None
        p_out = None
    return ds, in_tok, out_tok, p_in, p_out


def load_fusionbench_think_test(
    parquet_path: Optional[Path] = None,
    return_tokens: bool = False,
):
    """Load untouched FusionBench *_think partial_test (126 clean prompts x 20 thinking LLMs)."""
    path = parquet_path or (DATA_DIR_V2 / "fusionbench_think_test_compact.parquet")
    return _load_wide_with_tokens(path, name="FusionBench-ThinkTest", cost_scale=1e-6, return_tokens=return_tokens)


def load_llmrouterbench_frontier(
    parquet_path: Optional[Path] = None,
    return_tokens: bool = False,
):
    """Load sealed LLMRouterBench frontier subset (4,303 prompts x 10 frontier LLMs, 5 domains)."""
    path = parquet_path or (DATA_DIR_V2 / "llmrouterbench_frontier_compact.parquet")
    return _load_wide_with_tokens(path, name="LLMRouterBench-Frontier", cost_scale=1.0, return_tokens=return_tokens)


def load_llmrouterbench_winogrande(
    parquet_path: Optional[Path] = None,
    return_tokens: bool = False,
):
    """Load sealed LLMRouterBench WinoGrande subset (1,267 prompts x 11 open-weight LLMs)."""
    path = parquet_path or (DATA_DIR_V2 / "llmrouterbench_winogrande_compact.parquet")
    return _load_wide_with_tokens(path, name="LLMRouterBench-WinoGrande", cost_scale=1.0, return_tokens=return_tokens)
