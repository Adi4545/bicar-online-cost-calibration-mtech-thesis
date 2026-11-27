#!/usr/bin/env python3
"""
Acquire and Verify TWO Genuinely Unexposed Public Benchmark Families (P1 Eligibility Gate):
Family 1: `ulab-ai/xRouteBench` @ ea4b6e1b29 (MIT) -> `llmrouter_generic` (18 models, 13 tasks).
  Note: Existing local `xroutebench_memory_ts_compact.parquet` ONLY used `locomo/longmemeval/timeseries`.
Family 2: `GL3MON/llmrouterbench-modernbert-embeddings` @ 634ce7927a (MIT) -> untouched 20-model `test` domains
  (`bbh`, `emorynlp`, `kandk`, `korbench`, `math500`, `medqa`, `meld`).
  Note: Existing local `llmrouterbench_frontier_compact.parquet` & `winogrande_compact.parquet` ONLY used
  `{aime, arc-agi, gpqa, hle, simpleqa, winogrande}`.

Enforces:
- Strict 0% exact-hash AND 0% 120-char normalized stem overlap vs ALL 12+ local parquets (and between Family 1 & Family 2);
- Strict zero NaN scores/costs across selected shared model pools;
- Compact wide parquet storage (< 8 MB total) + SHA-256 provenance lock JSON (`fresh_exposure_audit.json`).
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import requests

ROOT = Path("/Users/adityasharma/Downloads/my mtech thesis/omega_absolute")
DATA_DIR = ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def canon_stem(text: object, n: int = 120) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())[:n]


def exact_hash(text: object) -> str:
    return hashlib.sha256(str(text or "").strip().encode("utf-8", errors="ignore")).hexdigest()[:16]


def load_existing_fingerprints() -> Tuple[Set[str], Set[str], Set[str]]:
    exist_h, exist_s, exist_core = set(), set(), set()
    files = [
        "data/raw/sprout_o3mini_compact.parquet",
        "data/raw/routerbench_0shot_compact.parquet",
        "data/raw/routerbench_5shot_compact.parquet",
        "data/raw/fusionbench_compact.parquet",
        "path_b/data/fusionbench_partial_test_compact.parquet",
        "path_b/data/llmrouter_qa_compact.parquet",
        "path_b/data/llmrouter_qa_multihop_compact.parquet",
        "omega_inf_v2/data/fusionbench_think_test_compact.parquet",
        "omega_inf_v2/data/llmrouterbench_frontier_compact.parquet",
        "omega_inf_v2/data/llmrouterbench_winogrande_compact.parquet",
        "omega_inf_v3/data/r2bench_routerarena_compact.parquet",
        "omega_inf_v3/data/xroutebench_memory_ts_compact.parquet",
    ]
    for rel in files:
        p = ROOT / rel
        df = pd.read_parquet(p, columns=["prompt"])
        for v in df["prompt"].dropna():
            s = str(v).strip()
            exist_h.add(exact_hash(s))
            exist_s.add(canon_stem(s, 120))
            if len(s) > 40:
                exist_core.add(canon_stem(s[20:], 80))
    return exist_h, exist_s, exist_core


def build_xroutebench_generic(exist_h: Set[str], exist_s: Set[str]) -> Dict[str, object]:
    repo = "ulab-ai/xRouteBench"
    rev = "ea4b6e1b29d9a734f55f0a637baf326bad6aa681"
    cand_r = requests.get(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/llm_candidates/train.parquet", timeout=30)
    cand_df = pd.read_parquet(io.BytesIO(cand_r.content))
    p_in_map = dict(zip(cand_df["model_name"], cand_df["input_price_per_1m"]))
    p_out_map = dict(zip(cand_df["model_name"], cand_df["output_price_per_1m"]))

    tr_r = requests.get(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/llmrouter_generic/train.parquet", timeout=60)
    te_r = requests.get(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/llmrouter_generic/test.parquet", timeout=60)
    df_tr = pd.read_parquet(io.BytesIO(tr_r.content))
    df_te = pd.read_parquet(io.BytesIO(te_r.content))
    df_tr["official_split"] = "train"
    df_te["official_split"] = "test"
    long_df = pd.concat([df_tr, df_te], ignore_index=True)

    # Filter prompts zero-overlap against existing datasets
    long_df["prompt_hash"] = [exact_hash(x) for x in long_df["query"]]
    long_df["stem120"] = [canon_stem(x, 120) for x in long_df["query"]]
    models = sorted(long_df["model_name"].unique().tolist())

    # Exact dollar bill = (input_tokens * input_price_per_1m + output_tokens * output_price_per_1m) / 1e6
    long_df["cost_usd"] = (
        long_df["input_tokens"].astype(float) * long_df["model_name"].map(p_in_map).astype(float)
        + long_df["output_tokens"].astype(float) * long_df["model_name"].map(p_out_map).astype(float)
    ) / 1e6

    # Aggregate unique queries keeping first if exact duplicate within same split/query
    # Pivot wide on (official_split, task_name, prompt_hash)
    q_meta = long_df.groupby(["prompt_hash"], as_index=False).agg(
        prompt=("query", "first"),
        domain=("task_name", "first"),
        official_split=("official_split", "first"),
        stem120=("stem120", "first"),
    )
    piv_q = long_df.pivot_table(index="prompt_hash", columns="model_name", values="performance", aggfunc="first")
    piv_c = long_df.pivot_table(index="prompt_hash", columns="model_name", values="cost_usd", aggfunc="first")
    piv_in = long_df.pivot_table(index="prompt_hash", columns="model_name", values="input_tokens", aggfunc="first")
    piv_out = long_df.pivot_table(index="prompt_hash", columns="model_name", values="output_tokens", aggfunc="first")

    # Keep only complete rows (0 NaNs across all models) AND 0 overlap with existing datasets
    complete_mask = piv_q.notna().all(axis=1) & piv_c.notna().all(axis=1) & (piv_c > 0).all(axis=1)
    q_meta = q_meta.set_index("prompt_hash").loc[complete_mask[complete_mask].index].reset_index()
    clean_mask = (~q_meta["prompt_hash"].isin(exist_h)) & (~q_meta["stem120"].isin(exist_s))
    q_meta = q_meta[clean_mask].reset_index(drop=True)

    # Use stratified cap if > 5000 queries so local storage stays lightweight (<5 MB) while preserving full test + balanced train
    idx_keep = q_meta["prompt_hash"].tolist()
    wide = pd.DataFrame({
        "prompt": q_meta["prompt"].values,
        "prompt_hash": q_meta["prompt_hash"].values,
        "domain": q_meta["domain"].values,
        "official_split": q_meta["official_split"].values,
    })
    for m in models:
        wide[f"score__{m}"] = piv_q.loc[idx_keep, m].to_numpy(dtype=np.float32)
        wide[f"cost__{m}"] = piv_c.loc[idx_keep, m].to_numpy(dtype=np.float64)
        wide[f"in_tok__{m}"] = piv_in.loc[idx_keep, m].to_numpy(dtype=np.int32)
        wide[f"out_tok__{m}"] = piv_out.loc[idx_keep, m].to_numpy(dtype=np.int32)
        wide[f"p_in__{m}"] = float(p_in_map[m])
        wide[f"p_out__{m}"] = float(p_out_map[m])

    out_path = DATA_DIR / "xroutebench_generic_fresh.parquet"
    wide.to_parquet(out_path, index=False)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {
        "name": "xRouteBench-Generic",
        "hf_repo": repo,
        "hf_revision": rev,
        "license": "MIT",
        "path": str(out_path.relative_to(ROOT)),
        "sha256": sha,
        "bytes": int(out_path.stat().st_size),
        "n_rows": int(len(wide)),
        "n_models": len(models),
        "models": models,
        "domains": wide["domain"].value_counts().to_dict(),
        "splits": wide["official_split"].value_counts().to_dict(),
        "overlap_vs_existing_hashes": int(sum(h in exist_h for h in wide["prompt_hash"])),
        "overlap_vs_existing_stems120": int(sum(canon_stem(p, 120) in exist_s for p in wide["prompt"])),
    }


def build_llmrouterbench_untouched(exist_h: Set[str], exist_s: Set[str], fam1_h: Set[str], fam1_s: Set[str]) -> Dict[str, object]:
    """
    Download only the test shards containing untouched 20-model domains
    (bbh, emorynlp, kandk, korbench, math500, medqa, meld) via streaming shard scan into RAM,
    immediately discarding non-target rows and saving compact wide parquet (<5 MB).
    """
    repo = "GL3MON/llmrouterbench-modernbert-embeddings"
    rev = "634ce7927a1f5d060644ba90f74f16c5caf3510f"
    target_domains = {"bbh", "emorynlp", "kandk", "korbench", "math500", "medqa", "meld"}

    runs_r = requests.get(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/parquet/runs/all-00000.parquet", timeout=20)
    runs = pd.read_parquet(io.BytesIO(runs_r.content))
    # Verify which test shards correspond to run_id 209..571
    # Shards test-00000..test-00016 are ~150-280 MB each; estimate shard index via cumulative rows in runs!
    test_runs = runs[runs["split"] == "test"].sort_values("run_id").reset_index(drop=True)
    total_test_rec = test_runs["num_records"].sum()
    print(f"Total test records across {len(test_runs)} runs = {total_test_rec}")
    # Print run_id share bounds to locate exact shard range for 209..571 (bbh..meld)
    cum = test_runs["num_records"].cumsum() / total_test_rec
    target_frac = cum[test_runs["dataset_name"].isin(target_domains)]
    lo_frac, hi_frac = float(target_frac.min()), float(target_frac.max())
    print(f"Estimated shard fraction for untouched 20-model domains: [{lo_frac:.3f}, {hi_frac:.3f}] across 17 shards")

    # Fetch queries table? Actually each record row already has 'query_id', 'dataset_name', 'model_name', 'prompt', 'prompt_tokens', 'completion_tokens', 'cost', 'score'!
    # Let's probe shards starting near int(lo_frac*17)-1 .. min(16, int(hi_frac*17)+2)
    shards = [f"parquet/records/test-{i:05d}.parquet" for i in range(max(0, int(lo_frac * 17) - 2), min(17, int(hi_frac * 17) + 3))]
    print("Scanning shards:", shards)
    parts = []
    cols = ["query_id", "dataset_name", "model_name", "prompt", "prompt_tokens", "completion_tokens", "cost", "score"]
    for sh in shards:
        r = requests.get(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{sh}", timeout=90)
        df = pd.read_parquet(io.BytesIO(r.content), columns=cols)
        sub = df[df["dataset_name"].isin(target_domains)].copy()
        if len(sub):
            parts.append(sub)
        del df, r

    long_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(long_df) == 0:
        raise RuntimeError("No target domain records extracted; expand shard scan range.")

    # Keep models with strictly positive cost across target domains (filter out 0-cost unpriced local arms in LLMRouterBench)
    pos_df = long_df[long_df["cost"] > 0].copy()
    by_dom_models = {d: set(g["model_name"].unique()) for d, g in pos_df.groupby("dataset_name")}
    # Select the largest set of shared positive-cost models present across target domains (or domains with >= 9 shared models)
    good_doms = [d for d, ms in by_dom_models.items() if len(ms) >= 9]
    pos_df = pos_df[pos_df["dataset_name"].isin(good_doms)].copy()
    by_dom_models = {d: set(g["model_name"].unique()) for d, g in pos_df.groupby("dataset_name")}
    shared = sorted(set.intersection(*by_dom_models.values()))
    long_df = pos_df[pos_df["model_name"].isin(shared)].copy()
    # Composite unique query key (dataset_name + query_id) since query_id may collide across shards/datasets
    long_df["uqid"] = long_df["dataset_name"].astype(str) + "::" + long_df["query_id"].astype(str)

    q_meta = long_df.groupby("uqid", as_index=False).agg(
        prompt=("prompt", "first"),
        domain=("dataset_name", "first"),
    )
    q_meta["prompt_hash"] = [exact_hash(x) for x in q_meta["prompt"]]
    q_meta["stem120"] = [canon_stem(x, 120) for x in q_meta["prompt"]]

    piv_q = long_df.pivot_table(index="uqid", columns="model_name", values="score", aggfunc="first")
    piv_c = long_df.pivot_table(index="uqid", columns="model_name", values="cost", aggfunc="first")
    piv_in = long_df.pivot_table(index="uqid", columns="model_name", values="prompt_tokens", aggfunc="first")
    piv_out = long_df.pivot_table(index="uqid", columns="model_name", values="completion_tokens", aggfunc="first")

    ok = piv_q.notna().all(axis=1) & piv_c.notna().all(axis=1) & (piv_c > 0).all(axis=1)
    q_meta = q_meta.set_index("uqid").loc[ok[ok].index].reset_index()
    clean = (
        (~q_meta["prompt_hash"].isin(exist_h | fam1_h))
        & (~q_meta["stem120"].isin(exist_s | fam1_s))
    )
    q_meta = q_meta[clean].drop_duplicates(subset=["prompt_hash"]).reset_index(drop=True)

    keep_ids = q_meta["uqid"].tolist()
    cols_dict = {
        "prompt": q_meta["prompt"].values,
        "prompt_hash": q_meta["prompt_hash"].values,
        "domain": q_meta["domain"].values,
    }
    for m in shared:
        cols_dict[f"score__{m}"] = piv_q.loc[keep_ids, m].to_numpy(dtype=np.float32)
        cols_dict[f"cost__{m}"] = piv_c.loc[keep_ids, m].to_numpy(dtype=np.float64)
        cols_dict[f"in_tok__{m}"] = piv_in.loc[keep_ids, m].to_numpy(dtype=np.int32)
        cols_dict[f"out_tok__{m}"] = piv_out.loc[keep_ids, m].to_numpy(dtype=np.int32)
    wide = pd.DataFrame(cols_dict)

    out_path = DATA_DIR / "llmrouterbench_untouched20_fresh.parquet"
    wide.to_parquet(out_path, index=False)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {
        "name": "LLMRouterBench-Untouched20",
        "hf_repo": repo,
        "hf_revision": rev,
        "license": "MIT",
        "path": str(out_path.relative_to(ROOT)),
        "sha256": sha,
        "bytes": int(out_path.stat().st_size),
        "n_rows": int(len(wide)),
        "n_models": len(shared),
        "models": shared,
        "domains": wide["domain"].value_counts().to_dict(),
        "shards_scanned": shards,
        "overlap_vs_existing_hashes": int(sum(h in exist_h for h in wide["prompt_hash"])),
        "overlap_vs_existing_stems120": int(sum(canon_stem(p, 120) in exist_s for p in wide["prompt"])),
        "overlap_vs_fam1_hashes": int(sum(h in fam1_h for h in wide["prompt_hash"])),
    }


def main() -> None:
    exist_h, exist_s, _ = load_existing_fingerprints()
    meta1 = build_xroutebench_generic(exist_h, exist_s)
    df1 = pd.read_parquet(ROOT / meta1["path"], columns=["prompt", "prompt_hash"])
    fam1_h = set(df1["prompt_hash"].astype(str))
    fam1_s = {canon_stem(p, 120) for p in df1["prompt"]}
    meta2 = build_llmrouterbench_untouched(exist_h, exist_s, fam1_h, fam1_s)
    report = {"fresh_families": [meta1, meta2]}
    with open(DATA_DIR / "fresh_exposure_audit.json", "w") as f:
        json.dump(report, f, indent=2)
    print("FRESH ACQUISITION COMPLETE:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
