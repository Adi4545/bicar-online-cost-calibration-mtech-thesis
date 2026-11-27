"""Loaders for the freshly acquired untouched benchmarks in omega_inf_v3/data/.

Reuses `_load_wide_with_tokens` and `infer_tariffs_train_only` from omega_inf_v2.src.fresh_loaders_v2
so all schemas, clip bounds, and train-only tariff inference guarantees are identical.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from omega_inf_v2.src.fresh_loaders_v2 import _load_wide_with_tokens

DATA_DIR_V3 = Path(__file__).resolve().parents[1] / "data"


def load_r2bench_routerarena(
    parquet_path: Optional[Path] = None,
    return_tokens: bool = False,
):
    """Load untouched R2-Bench-RouterArena compact matrix (8,392 prompts x 12 LLMs, 18 domains)."""
    path = parquet_path or (DATA_DIR_V3 / "r2bench_routerarena_compact.parquet")
    return _load_wide_with_tokens(path, name="R2-Bench-RouterArena", cost_scale=1.0, return_tokens=return_tokens)


def load_xroutebench_memory_ts(
    parquet_path: Optional[Path] = None,
    return_tokens: bool = False,
):
    """Load untouched xRouteBench memory+timeseries compact matrix (2,680 prompts x 18 LLMs, 3 domains)."""
    path = parquet_path or (DATA_DIR_V3 / "xroutebench_memory_ts_compact.parquet")
    return _load_wide_with_tokens(path, name="xRouteBench-MemoryTS", cost_scale=1.0, return_tokens=return_tokens)
