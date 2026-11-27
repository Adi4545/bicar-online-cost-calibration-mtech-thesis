"""Read-only loaders for Path B fresh external benchmarks under `path_b/data/`."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.data.loaders import RoutingDataset, load_fusionbench

PATH_B_DATA = Path(__file__).resolve().parents[1] / "data"


def load_llmrouter_qa(
    variant: str = "qa",
    return_tokens: bool = False,
) -> Union[RoutingDataset, Tuple[RoutingDataset, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Load fresh zero-overlap LLMRouter-QA-Bench subsets (`qa` or `multihop`)."""
    if variant == "qa":
        path = PATH_B_DATA / "llmrouter_qa_compact.parquet"
        ds_name = "LLMRouterQA-NQPopQA"
    elif variant == "multihop":
        path = PATH_B_DATA / "llmrouter_qa_multihop_compact.parquet"
        ds_name = "LLMRouterQA-MultiHop"
    else:
        raise ValueError(f"Unknown variant: {variant!r}")

    df = pd.read_parquet(path)
    models = sorted([c.replace("score__", "") for c in df.columns if c.startswith("score__")])
    Q = np.clip(df[[f"score__{m}" for m in models]].to_numpy(dtype=np.float64), 0.0, 1.0)
    C = np.maximum(df[[f"cost__{m}" for m in models]].to_numpy(dtype=np.float64), 1e-9)

    ds = RoutingDataset(
        name=ds_name,
        prompts=df["prompt"].astype(str).to_numpy(),
        prompt_hashes=df["prompt_hash"].astype(str).to_numpy(),
        domains=df["domain"].astype(str).to_numpy(),
        subdatasets=df["subdataset"].astype(str).to_numpy(),
        Q=Q,
        C=C,
        model_names=models,
        sample_ids=df["prompt_hash"].astype(str).to_numpy(),
        official_splits=df["official_split"].astype(str).to_numpy(),
        audit_info={"n_rows": len(df), "n_models": len(models), "n_domains": int(df["domain"].nunique())},
    )
    if not return_tokens:
        return ds
    in_tok = df[[f"in_tok__{m}" for m in models]].to_numpy(dtype=np.float64)
    out_tok = df[[f"out_tok__{m}" for m in models]].to_numpy(dtype=np.float64)
    p_in = df[[f"p_in__{m}" for m in models]].median(axis=0).to_numpy(dtype=np.float64)
    p_out = df[[f"p_out__{m}" for m in models]].median(axis=0).to_numpy(dtype=np.float64)
    return ds, in_tok, out_tok, p_in, p_out


def load_fusionbench_partial_test(return_tokens: bool = False):
    """Load untouched official FusionBench partial_test (661 zero-overlap rows x 20 LLMs)."""
    return load_fusionbench(parquet_path=PATH_B_DATA / "fusionbench_partial_test_compact.parquet", return_tokens=return_tokens)
