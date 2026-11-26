"""Canonical data loaders and leakage-free LODO splitters for multi-LLM routing benchmarks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"


@dataclass
class RoutingDataset:
    name: str
    prompts: np.ndarray            # shape (N,) dtype=object/str
    prompt_hashes: np.ndarray      # shape (N,) dtype=object/str
    domains: np.ndarray            # shape (N,) coarse domain/benchmark family
    subdatasets: np.ndarray        # shape (N,) fine dataset / eval_name
    Q: np.ndarray                  # shape (N, M) true quality scores in [0, 1]
    C: np.ndarray                  # shape (N, M) true realized dollar costs >= 0
    model_names: List[str]         # length M
    sample_ids: np.ndarray         # shape (N,)
    official_splits: Optional[np.ndarray] = None
    audit_info: Optional[Dict[str, object]] = None

    @property
    def n_samples(self) -> int:
        return int(self.Q.shape[0])

    @property
    def n_models(self) -> int:
        return int(self.Q.shape[1])

    def cheapest_model_idx(self) -> int:
        return int(np.argmin(self.C.mean(axis=0)))

    def strongest_model_idx(self) -> int:
        return int(np.argmax(self.Q.mean(axis=0)))

    def subset(self, idx: np.ndarray) -> "RoutingDataset":
        return RoutingDataset(
            name=self.name,
            prompts=self.prompts[idx],
            prompt_hashes=self.prompt_hashes[idx],
            domains=self.domains[idx],
            subdatasets=self.subdatasets[idx],
            Q=self.Q[idx],
            C=self.C[idx],
            model_names=list(self.model_names),
            sample_ids=self.sample_ids[idx],
            official_splits=self.official_splits[idx] if self.official_splits is not None else None,
            audit_info=self.audit_info,
        )


def load_sprout_o3mini(
    parquet_path: Optional[Path] = None,
    deduplicate: bool = True,
    exclude_models: Optional[List[str]] = None,
) -> RoutingDataset:
    path = parquet_path or (RAW_DIR / "sprout_o3mini_compact.parquet")
    df = pd.read_parquet(path)
    n_raw = len(df)

    # Identify models from score__ columns
    models = sorted([c.replace("score__", "") for c in df.columns if c.startswith("score__")])
    if exclude_models:
        excl = set(exclude_models)
        models = [m for m in models if m not in excl]

    score_cols = [f"score__{m}" for m in models]
    cost_cols = [f"cost__{m}" for m in models]

    # Filter complete finite rows (transparently audited)
    valid_mask = np.isfinite(df[score_cols].to_numpy(dtype=np.float64)).all(axis=1) & (
        np.isfinite(df[cost_cols].to_numpy(dtype=np.float64)).all(axis=1)
    )
    n_dropped_nan = int((~valid_mask).sum())
    df = df.loc[valid_mask].reset_index(drop=True)

    n_dropped_dup = 0
    if deduplicate:
        before = len(df)
        df = df.drop_duplicates(subset=["prompt_hash"], keep="first").reset_index(drop=True)
        n_dropped_dup = before - len(df)

    Q = np.clip(df[score_cols].to_numpy(dtype=np.float64), 0.0, 1.0)
    C = np.maximum(df[cost_cols].to_numpy(dtype=np.float64), 0.0)

    return RoutingDataset(
        name="SPROUT-o3mini",
        prompts=df["prompt"].astype(str).to_numpy(),
        prompt_hashes=df["prompt_hash"].astype(str).to_numpy(),
        domains=df["domain"].astype(str).to_numpy(),
        subdatasets=df["dataset"].astype(str).to_numpy(),
        Q=Q,
        C=C,
        model_names=models,
        sample_ids=df["key"].astype(str).to_numpy(),
        official_splits=df["official_split"].astype(str).to_numpy(),
        audit_info={
            "n_raw": n_raw,
            "n_dropped_nan": n_dropped_nan,
            "n_dropped_duplicate_prompt": n_dropped_dup,
            "n_clean": len(df),
        },
    )


def load_routerbench(
    variant: str = "0shot",
    parquet_path: Optional[Path] = None,
    deduplicate: bool = True,
    exclude_models: Optional[List[str]] = None,
) -> RoutingDataset:
    assert variant in ("0shot", "5shot"), f"Invalid RouterBench variant: {variant}"
    path = parquet_path or (RAW_DIR / f"routerbench_{variant}_compact.parquet")
    df = pd.read_parquet(path)
    n_raw = len(df)

    models = sorted([c.replace("score__", "") for c in df.columns if c.startswith("score__")])
    if exclude_models:
        excl = set(exclude_models)
        models = [m for m in models if m not in excl]

    score_cols = [f"score__{m}" for m in models]
    cost_cols = [f"cost__{m}" for m in models]

    Q_raw = df[score_cols].to_numpy(dtype=np.float64)
    C_raw = df[cost_cols].to_numpy(dtype=np.float64)
    valid_mask = np.isfinite(Q_raw).all(axis=1) & np.isfinite(C_raw).all(axis=1) & (C_raw >= 0).all(axis=1)
    n_dropped_nan = int((~valid_mask).sum())
    df = df.loc[valid_mask].reset_index(drop=True)

    n_dropped_dup = 0
    if deduplicate:
        before = len(df)
        df = df.drop_duplicates(subset=["prompt_hash"], keep="first").reset_index(drop=True)
        n_dropped_dup = before - len(df)

    Q = np.clip(df[score_cols].to_numpy(dtype=np.float64), 0.0, 1.0)
    C = np.maximum(df[cost_cols].to_numpy(dtype=np.float64), 0.0)

    # Canonical coarse benchmark families for RouterBench
    def _canon_rb(dom: str) -> str:
        dl = str(dom).lower()
        if "grade-school-math" in dl or "gsm" in dl:
            return "GSM8K"
        if "chinese" in dl:
            return "Chinese-Eval"
        if dom in ("consensus_summary", "bias_detection", "abstract2title", "accounting_audit"):
            return "Enterprise-NLP"
        return str(dom)

    domains = np.array([_canon_rb(d) for d in df["domain"].astype(str).to_numpy()], dtype=object)

    return RoutingDataset(
        name=f"RouterBench-{variant}",
        prompts=df["prompt"].astype(str).to_numpy(),
        prompt_hashes=df["prompt_hash"].astype(str).to_numpy(),
        domains=domains,
        subdatasets=df["eval_name"].astype(str).to_numpy(),
        Q=Q,
        C=C,
        model_names=models,
        sample_ids=df["sample_id"].astype(str).to_numpy(),
        official_splits=None,
        audit_info={
            "n_raw": n_raw,
            "n_dropped_nan": n_dropped_nan,
            "n_dropped_duplicate_prompt": n_dropped_dup,
            "n_clean": len(df),
        },
    )


def make_lodo_splits(
    ds: RoutingDataset,
    ood_domain: str,
    seed: int = 42,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> Dict[str, np.ndarray]:
    """Create strict disjoint Leave-One-Domain-Out splits with zero prompt-hash overlap.

    Returns dict with keys: 'id_train', 'id_val', 'id_test', 'ood_test'.
    All prompt hashes in any two splits are strictly disjoint.
    """
    ood_mask = ds.domains == ood_domain
    id_idx = np.where(~ood_mask)[0]
    ood_idx = np.where(ood_mask)[0]
    if len(ood_idx) == 0:
        raise ValueError(f"OOD domain '{ood_domain}' not found in {ds.name}. Available: {sorted(set(ds.domains))}")
    if len(id_idx) < 50:
        raise ValueError(f"Too few ID rows ({len(id_idx)}) when holding out '{ood_domain}'.")

    # Group by prompt_hash to guarantee zero duplicate leakage
    rng = np.random.default_rng(seed)
    id_hashes = pd.Series(ds.prompt_hashes[id_idx])
    unique_hashes = id_hashes.unique()
    rng.shuffle(unique_hashes)

    n_u = len(unique_hashes)
    n_tr = int(round(train_frac * n_u))
    n_va = int(round(val_frac * n_u))
    h_tr = set(unique_hashes[:n_tr])
    h_va = set(unique_hashes[n_tr : n_tr + n_va])
    h_te = set(unique_hashes[n_tr + n_va :])

    # Exclude any OOD prompt whose exact prompt_hash also appears in ID
    id_hash_all = h_tr | h_va | h_te
    ood_clean = np.array([i for i in ood_idx if ds.prompt_hashes[i] not in id_hash_all], dtype=np.int64)

    id_train = np.array([i for i in id_idx if ds.prompt_hashes[i] in h_tr], dtype=np.int64)
    id_val = np.array([i for i in id_idx if ds.prompt_hashes[i] in h_va], dtype=np.int64)
    id_test = np.array([i for i in id_idx if ds.prompt_hashes[i] in h_te], dtype=np.int64)

    # Hard assertion: zero prompt overlap across all 4 splits
    s_tr = set(ds.prompt_hashes[id_train])
    s_va = set(ds.prompt_hashes[id_val])
    s_te = set(ds.prompt_hashes[id_test])
    s_oo = set(ds.prompt_hashes[ood_clean])
    assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0
    assert len((s_tr | s_va | s_te) & s_oo) == 0

    return {
        "id_train": id_train,
        "id_val": id_val,
        "id_test": id_test,
        "ood_test": ood_clean,
    }


def load_sprout_with_tokens(
    parquet_path: Optional[Path] = None,
    pricing_path: Optional[Path] = None,
    deduplicate: bool = True,
    exclude_models: Optional[List[str]] = None,
) -> Tuple[RoutingDataset, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load SPROUT-o3mini together with exact per-model token counts and baseline API prices.

    Returns (dataset, in_tok [N, M], out_tok [N, M], p_in_per_1m [M], p_out_per_1m [M]).
    """
    import json

    path = parquet_path or (RAW_DIR / "sprout_o3mini_compact.parquet")
    ppath = pricing_path or (ROOT / "data" / "metadata" / "sprout_pricing.json")
    df = pd.read_parquet(path)
    pricing = json.loads(ppath.read_text(encoding="utf-8"))["models"]

    models = sorted([c.replace("score__", "") for c in df.columns if c.startswith("score__")])
    if exclude_models:
        excl = set(exclude_models)
        models = [m for m in models if m not in excl]

    score_cols = [f"score__{m}" for m in models]
    cost_cols = [f"cost__{m}" for m in models]
    valid_mask = np.isfinite(df[score_cols].to_numpy(dtype=np.float64)).all(axis=1) & (
        np.isfinite(df[cost_cols].to_numpy(dtype=np.float64)).all(axis=1)
    )
    df = df.loc[valid_mask].reset_index(drop=True)
    if deduplicate:
        df = df.drop_duplicates(subset=["prompt_hash"], keep="first").reset_index(drop=True)

    Q = np.clip(df[score_cols].to_numpy(dtype=np.float64), 0.0, 1.0)
    C = np.maximum(df[cost_cols].to_numpy(dtype=np.float64), 0.0)
    in_tok = df[[f"in_tok__{m}" for m in models]].to_numpy(dtype=np.float64)
    out_tok = df[[f"out_tok__{m}" for m in models]].to_numpy(dtype=np.float64)
    p_in = np.array([float(pricing[m]["input_usd_per_1m"]) for m in models], dtype=np.float64)
    p_out = np.array([float(pricing[m]["output_usd_per_1m"]) for m in models], dtype=np.float64)

    ds = RoutingDataset(
        name="SPROUT-o3mini",
        prompts=df["prompt"].astype(str).to_numpy(),
        prompt_hashes=df["prompt_hash"].astype(str).to_numpy(),
        domains=df["domain"].astype(str).to_numpy(),
        subdatasets=df["dataset"].astype(str).to_numpy(),
        Q=Q,
        C=C,
        model_names=models,
        sample_ids=df["key"].astype(str).to_numpy(),
        official_splits=df["official_split"].astype(str).to_numpy(),
    )
    return ds, in_tok, out_tok, p_in, p_out


def load_fusionbench(
    parquet_path: Optional[Path] = None,
    return_tokens: bool = False,
):
    """Load untouched FusionBench compact matrix (N=6,286 complete rows x 20 open-weight LLMs)."""
    path = parquet_path or (RAW_DIR / "fusionbench_compact.parquet")
    df = pd.read_parquet(path)
    models = sorted([c.replace("score__", "") for c in df.columns if c.startswith("score__")])
    score_cols = [f"score__{m}" for m in models]
    cost_cols = [f"cost__{m}" for m in models]
    Q = np.clip(df[score_cols].to_numpy(dtype=np.float64), 0.0, 1.0)
    # ulab-ai/FusionBench cost column is in micro-dollars (= in_tok * p_in_usd_per_1m + out_tok * p_out_usd_per_1m); convert strictly to USD
    C = np.maximum(df[cost_cols].to_numpy(dtype=np.float64), 0.0) / 1_000_000.0
    ds = RoutingDataset(
        name="FusionBench",
        prompts=df["prompt"].astype(str).to_numpy(),
        prompt_hashes=df["prompt_hash"].astype(str).to_numpy(),
        domains=df["domain"].astype(str).to_numpy(),
        subdatasets=df["domain"].astype(str).to_numpy(),
        Q=Q,
        C=C,
        model_names=models,
        sample_ids=df["prompt_hash"].astype(str).to_numpy(),
        audit_info={"n_rows": len(df), "n_models": len(models), "n_domains": int(df["domain"].nunique())},
    )
    if not return_tokens:
        return ds
    in_tok = df[[f"in_tok__{m}" for m in models]].to_numpy(dtype=np.float64)
    out_tok = df[[f"out_tok__{m}" for m in models]].to_numpy(dtype=np.float64)
    # Raw prices in FusionBench are already USD per 1M tokens
    p_in = df[[f"p_in__{m}" for m in models]].median(axis=0).to_numpy(dtype=np.float64)
    p_out = df[[f"p_out__{m}" for m in models]].median(axis=0).to_numpy(dtype=np.float64)
    return ds, in_tok, out_tok, p_in, p_out


def load_autobench_contextual(
    questions_path: Optional[Path] = None,
    matrix_path: Optional[Path] = None,
    answers_path: Optional[Path] = None,
) -> RoutingDataset:
    """Load AutoBench-2026-10 joined with raw prompt texts from questions.csv and numeric costs from matrix.parquet."""
    import hashlib

    qpath = questions_path or (RAW_DIR / "autobench_2026_questions.csv")
    mpath = matrix_path or (RAW_DIR / "autobench_2026_matrix.parquet")
    apath = answers_path or (RAW_DIR / "autobench_2026_answers.parquet")

    qdf = pd.read_csv(qpath)
    mdf = pd.read_parquet(mpath)
    adf = pd.read_parquet(apath)
    models = sorted(adf["model"].astype(str).unique().tolist())

    mdf = mdf[mdf["model"].isin(models)].copy()
    mdf["score_num"] = pd.to_numeric(mdf["score"], errors="coerce")
    mdf["cost_num"] = pd.to_numeric(mdf["cost"], errors="coerce")

    piv_s = mdf.pivot(index="prompt_id", columns="model", values="score_num")
    piv_c = mdf.pivot(index="prompt_id", columns="model", values="cost_num")
    valid = (
        np.isfinite(piv_s.to_numpy(dtype=np.float64)).all(axis=1)
        & np.isfinite(piv_c.to_numpy(dtype=np.float64)).all(axis=1)
        & (piv_c.to_numpy(dtype=np.float64) > 0).all(axis=1)
    )
    kept_ids = piv_s.index[valid]
    piv_s = piv_s.loc[kept_ids, models]
    piv_c = piv_c.loc[kept_ids, models]

    qmeta = qdf.drop_duplicates(subset=["prompt_id"]).set_index("prompt_id").loc[kept_ids]
    prompts = qmeta["question"].astype(str).to_numpy()
    hashes = np.array([hashlib.sha256(p.encode("utf-8", errors="ignore")).hexdigest()[:16] for p in prompts])
    domains = qmeta["ddc_domain"].fillna("Unknown").astype(str).to_numpy()
    skills = qmeta["intended_skill"].fillna("Unknown").astype(str).to_numpy()

    Q = np.clip(piv_s.to_numpy(dtype=np.float64) / 5.0, 0.0, 1.0)
    C = np.maximum(piv_c.to_numpy(dtype=np.float64), 0.0)
    return RoutingDataset(
        name="AutoBench-2026-10",
        prompts=prompts,
        prompt_hashes=hashes,
        domains=domains,
        subdatasets=skills,
        Q=Q,
        C=C,
        model_names=models,
        sample_ids=kept_ids.to_numpy().astype(str),
        audit_info={"n_complete_prompts": int(len(kept_ids)), "n_models": len(models)},
    )
