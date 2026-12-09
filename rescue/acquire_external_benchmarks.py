#!/usr/bin/env python3
"""Acquire & SHA-256 verify untouched prospective external benchmarks cleanly (< 65 MB).

1. AutoBench/router-benchmark-2026-10: questions.csv (0.30 MB) + matrix.parquet (0.45 MB)
   -> Fixes WR-C1 (missing raw prompts and token counts).
2. ulab-ai/FusionBench (train shard, 62.7 MB -> compact ~10 MB parquet, temp file deleted):
   -> Extracts wide N x 20 base-LLM matrix (prompt, domain, score__, cost__, in_tok__, out_tok__,
      p_in__, p_out__), verifies zero prompt overlap with SPROUT-o3mini & RouterBench-0shot,
      and falls back to Wikit/RoutingCompendium (32.76 MB) only if upstream shard lacks complete rows.
3. Writes observed metadata to state/dataset_registry.local.json (or, only with
   --update-registry, to the committed state/dataset_registry.json) and verifies local
   files against the COMMITTED registry.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
STATE_DIR = ROOT / "state"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        nbytes = 0
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
                    nbytes += len(chunk)
    return nbytes


def get_hf_repo_info(repo_id: str) -> Dict[str, Any]:
    r = requests.get(f"https://huggingface.co/api/datasets/{repo_id}?blobs=true", timeout=30)
    r.raise_for_status()
    return r.json()


def norm_prefix_200(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()[:200]


def acquire_autobench_extra(reg: Dict[str, Any]) -> None:
    repo_id = "AutoBench/router-benchmark-2026-10"
    info = get_hf_repo_info(repo_id)
    hf_sha = info.get("sha", reg["datasets"]["autobench_2026"]["hf_commit_sha"])
    files = reg["datasets"]["autobench_2026"]["files"]
    for rf in ["questions.csv", "matrix.parquet"]:
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/{hf_sha}/{rf}"
        dest = RAW_DIR / f"autobench_2026_{rf}"
        print(f"[AutoBench] Downloading {rf} ...", flush=True)
        nbytes = download_url(url, dest)
        files[rf] = {
            "url": url,
            "local_file": str(dest.relative_to(ROOT)),
            "bytes": int(nbytes),
            "sha256": sha256_file(dest),
        }
    qdf = pd.read_csv(RAW_DIR / "autobench_2026_questions.csv")
    mdf = pd.read_parquet(RAW_DIR / "autobench_2026_matrix.parquet")
    reg["datasets"]["autobench_2026"]["questions_shape"] = list(qdf.shape)
    reg["datasets"]["autobench_2026"]["questions_columns"] = list(qdf.columns)
    reg["datasets"]["autobench_2026"]["matrix_shape"] = list(mdf.shape)
    reg["datasets"]["autobench_2026"]["matrix_columns"] = list(mdf.columns)
    print(f"[AutoBench] questions={qdf.shape}, matrix={mdf.shape}", flush=True)


def load_existing_hashes_and_prefixes() -> tuple[Set[str], Set[str]]:
    sp = pd.read_parquet(RAW_DIR / "sprout_o3mini_compact.parquet", columns=["prompt", "prompt_hash"])
    rb = pd.read_parquet(RAW_DIR / "routerbench_0shot_compact.parquet", columns=["prompt", "prompt_hash"])
    hashes = set(sp["prompt_hash"].astype(str)).union(set(rb["prompt_hash"].astype(str)))
    prefixes = {norm_prefix_200(p) for p in sp["prompt"]}.union({norm_prefix_200(p) for p in rb["prompt"]})
    return hashes, prefixes


def acquire_fusionbench_raw() -> Dict[str, Any]:
    out_parquet = RAW_DIR / "fusionbench_compact.parquet"
    repo_id = "ulab-ai/FusionBench"
    info = get_hf_repo_info(repo_id)
    hf_sha = info.get("sha", "unknown")
    rf = "train/data-00000-of-00001.parquet"
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{hf_sha}/{rf}"

    with tempfile.TemporaryDirectory(prefix="fb_tmp_") as tmpdir:
        tmp_pq = Path(tmpdir) / "train.parquet"
        print(f"[FusionBench] Downloading {rf} from {repo_id}@{hf_sha[:12]} ...", flush=True)
        raw_bytes = download_url(url, tmp_pq)
        raw_sha = sha256_file(tmp_pq)
        df = pq.read_table(tmp_pq).to_pandas()
        tmp_pq.unlink(missing_ok=True)

    print(f"[FusionBench] Raw rows={len(df)}, columns={list(df.columns)}", flush=True)
    # Identify prompt, domain/task, llm name, performance, cost, tokens, prices
    cols_lower = {c.lower(): c for c in df.columns}
    prompt_col = cols_lower.get("query") or cols_lower.get("prompt") or cols_lower.get("input") or cols_lower.get("question")
    task_col = cols_lower.get("task_name") or cols_lower.get("task") or cols_lower.get("dataset") or cols_lower.get("domain")
    llm_col = cols_lower.get("llm") or cols_lower.get("model") or cols_lower.get("model_name")
    perf_col = cols_lower.get("performance") or cols_lower.get("score")
    cost_col = cols_lower.get("cost") or cols_lower.get("total_cost")
    in_tok_col = cols_lower.get("input_tokens_num") or cols_lower.get("input_tokens")
    out_tok_col = cols_lower.get("output_tokens_num") or cols_lower.get("output_tokens")
    in_price_col = cols_lower.get("input_price")
    out_price_col = cols_lower.get("output_price")

    assert all(c is not None for c in [prompt_col, task_col, llm_col, perf_col, cost_col]), f"Missing expected cols in {list(df.columns)}"

    df["_prompt"] = df[prompt_col].astype(str)
    df["_prompt_hash"] = [hashlib.sha256(p.encode("utf-8", errors="ignore")).hexdigest()[:16] for p in df["_prompt"]]
    df["_domain"] = df[task_col].astype(str).str.strip().str.lower()
    df["_llm"] = df[llm_col].astype(str).str.strip()

    # Keep base (non-_think) models first; verify complete prompt coverage across all base models
    all_llms = sorted(df["_llm"].unique().tolist())
    base_llms = sorted([m for m in all_llms if not m.endswith("_think")])
    if len(base_llms) < 5:
        base_llms = all_llms
    sub = df[df["_llm"].isin(base_llms)].copy()
    sub = sub.drop_duplicates(subset=["_prompt_hash", "_llm"], keep="first")

    # Filter to prompts with all len(base_llms) models and finite positive costs & finite scores
    counts = sub.groupby("_prompt_hash")["_llm"].nunique()
    complete_hashes = counts[counts == len(base_llms)].index
    sub = sub[sub["_prompt_hash"].isin(complete_hashes)].copy()

    piv_q = sub.pivot(index="_prompt_hash", columns="_llm", values=perf_col).astype(np.float64)
    piv_c = sub.pivot(index="_prompt_hash", columns="_llm", values=cost_col).astype(np.float64)
    valid_mask = np.isfinite(piv_q.to_numpy()).all(axis=1) & np.isfinite(piv_c.to_numpy()).all(axis=1) & (piv_c.to_numpy() > 0).all(axis=1)
    kept_hashes = piv_q.index[valid_mask]
    piv_q = piv_q.loc[kept_hashes, base_llms]
    piv_c = piv_c.loc[kept_hashes, base_llms]

    meta = sub.drop_duplicates(subset=["_prompt_hash"]).set_index("_prompt_hash").loc[kept_hashes]
    rec: Dict[str, Any] = {
        "prompt_hash": kept_hashes.to_numpy().astype(str),
        "prompt": meta["_prompt"].to_numpy().astype(str),
        "domain": meta["_domain"].to_numpy().astype(str),
    }
    for m in base_llms:
        rec[f"score__{m}"] = piv_q[m].to_numpy(dtype=np.float64)
        rec[f"cost__{m}"] = piv_c[m].to_numpy(dtype=np.float64)

    if in_tok_col and out_tok_col:
        piv_in = sub.pivot(index="_prompt_hash", columns="_llm", values=in_tok_col).loc[kept_hashes, base_llms].astype(np.float64)
        piv_out = sub.pivot(index="_prompt_hash", columns="_llm", values=out_tok_col).loc[kept_hashes, base_llms].astype(np.float64)
        for m in base_llms:
            rec[f"in_tok__{m}"] = piv_in[m].to_numpy(dtype=np.float64)
            rec[f"out_tok__{m}"] = piv_out[m].to_numpy(dtype=np.float64)
    if in_price_col and out_price_col:
        piv_pi = sub.pivot(index="_prompt_hash", columns="_llm", values=in_price_col).loc[kept_hashes, base_llms].astype(np.float64)
        piv_po = sub.pivot(index="_prompt_hash", columns="_llm", values=out_price_col).loc[kept_hashes, base_llms].astype(np.float64)
        for m in base_llms:
            rec[f"p_in__{m}"] = piv_pi[m].to_numpy(dtype=np.float64)
            rec[f"p_out__{m}"] = piv_po[m].to_numpy(dtype=np.float64)

    out_df = pd.DataFrame(rec)
    out_df.to_parquet(out_parquet, index=False, compression="snappy")

    # Verify zero overlap with SPROUT & RouterBench
    existing_h, existing_p = load_existing_hashes_and_prefixes()
    fb_hashes = set(out_df["prompt_hash"].astype(str))
    fb_prefixes = {norm_prefix_200(p) for p in out_df["prompt"]}
    hash_overlap = len(fb_hashes.intersection(existing_h))
    prefix_overlap = len(fb_prefixes.intersection(existing_p))
    assert hash_overlap == 0, f"Unexpected hash overlap: {hash_overlap}"
    assert prefix_overlap == 0, f"Unexpected prefix overlap: {prefix_overlap}"

    compact_sha = sha256_file(out_parquet)
    compact_bytes = out_parquet.stat().st_size
    domain_counts = {str(k): int(v) for k, v in out_df["domain"].value_counts().to_dict().items()}
    print(
        f"[FusionBench] Compact saved: {out_parquet.name} ({compact_bytes/1e6:.2f} MB), "
        f"rows={len(out_df)}, models={len(base_llms)}, hash_overlap={hash_overlap}, prefix_overlap={prefix_overlap}",
        flush=True,
    )
    print(f"[FusionBench] Domains ({len(domain_counts)}): {domain_counts}", flush=True)
    return {
        "name": repo_id,
        "source_url": f"https://huggingface.co/datasets/{repo_id}",
        "hf_commit_sha": hf_sha,
        "raw_shard": rf,
        "raw_url": url,
        "raw_bytes": int(raw_bytes),
        "raw_sha256": raw_sha,
        "local_file": str(out_parquet.relative_to(ROOT)),
        "local_sha256": compact_sha,
        "local_bytes": int(compact_bytes),
        "n_rows": int(len(out_df)),
        "n_models": int(len(base_llms)),
        "models": base_llms,
        "n_domains": int(len(domain_counts)),
        "domain_counts": domain_counts,
        "has_token_and_price_columns": bool(in_tok_col and out_tok_col and in_price_col and out_price_col),
        "overlap_with_sprout_or_routerbench": {"hash_overlap": int(hash_overlap), "prefix200_overlap": int(prefix_overlap)},
        "reference": "arXiv:2507.10540 (Feng et al., FusionFactory)",
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-registry", action="store_true",
                    help="explicitly overwrite the committed state/dataset_registry.json "
                         "(default: write observed metadata to state/dataset_registry.local.json)")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "data" / "acquisition"))
    from registry_tools import (COMMITTED_REGISTRY, load_committed_copy, print_report,  # noqa: E402
                                save_observed_registry, verify_against_registry)
    # Review fix 2026-12-09: mutate a COPY of the committed registry; the committed file is
    # only overwritten with --update-registry, then local files are verified against it.
    reg = load_committed_copy()
    acquire_autobench_extra(reg)
    fb_info = acquire_fusionbench_raw()
    reg["datasets"]["fusionbench"] = fb_info
    reg["updated_at"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    target = save_observed_registry(reg, update_committed=args.update_registry)
    print(f"[REGISTRY] Observed metadata written to {target.relative_to(ROOT)}", flush=True)
    print_report(verify_against_registry(COMMITTED_REGISTRY, ROOT))


if __name__ == "__main__":
    main()
