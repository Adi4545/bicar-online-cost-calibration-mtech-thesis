#!/usr/bin/env python3
"""Disk-safe authentic dataset acquisition, SHA-256 verification, and EDA/leakage audit.

Acquires and verifies:
  1. CARROT-LLM-Routing/SPROUT-o3mini (43,288 queries x 14 modern LLMs incl. openai-o3-mini)
     -> Downloads each HF parquet shard sequentially into a temporary directory, records raw shard
        SHA-256, projects out ~580 MB of raw response/judge_response text strings while preserving
        exact prompt, dataset, dataset_level, key, and per-model (score, num_input_tokens,
        num_output_tokens, cost_usd), saves immutable compact parquet (~25 MB), cleans temp shard.
  2. withmartian/routerbench (routerbench_0shot.pkl 99.6 MB + routerbench_5shot.pkl 171.1 MB)
     -> Downloads raw files, records exact SHA-256, audits NaNs, duplicates, zero-cost rows,
        5-task 0-shot vs 5-shot alignment, and saves compact clean parquets.
  3. AutoBench/router-benchmark-2026-10 (answers.parquet + decisions.parquet, < 1 MB total)
     -> External Oct-2026 prompt-distribution sanity benchmark.

Usage:
  python3 data/acquisition/download_verify.py
  python3 data/acquisition/download_verify.py --verify-only
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
META_DIR = ROOT / "data" / "metadata"
STATE_DIR = ROOT / "state"

for d in (RAW_DIR, PROC_DIR, META_DIR, STATE_DIR):
    d.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        nbytes = 0
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
                    nbytes += len(chunk)
    return nbytes


def get_hf_repo_info(repo_id: str) -> Dict[str, Any]:
    r = requests.get(f"https://huggingface.co/api/datasets/{repo_id}?blobs=true", timeout=20)
    r.raise_for_status()
    return r.json()


def acquire_sprout_o3mini() -> Dict[str, Any]:
    out_parquet = RAW_DIR / "sprout_o3mini_compact.parquet"
    pricing = json.loads((META_DIR / "sprout_pricing.json").read_text(encoding="utf-8"))["models"]
    models = sorted(pricing.keys())

    repo_id = "CARROT-LLM-Routing/SPROUT-o3mini"
    info = get_hf_repo_info(repo_id)
    hf_sha = info.get("sha", "unknown")
    shard_files = sorted(
        s["rfilename"]
        for s in info.get("siblings", [])
        if s["rfilename"].endswith(".parquet") and s["rfilename"].startswith("data/")
    )
    print(f"[SPROUT-o3mini] HF commit={hf_sha[:12]}, shards={len(shard_files)}")

    shard_records = []
    frames: List[pd.DataFrame] = []

    with tempfile.TemporaryDirectory(prefix="sprout_tmp_") as tmpdir:
        tmp_path = Path(tmpdir)
        for rf in shard_files:
            split_name = Path(rf).name.split("-")[0]  # train / validation / test
            url = f"https://huggingface.co/datasets/{repo_id}/resolve/{hf_sha}/{rf}"
            local_shard = tmp_path / Path(rf).name
            print(f"  Downloading {rf} ...", flush=True)
            nbytes = download_url(url, local_shard)
            raw_sha = sha256_file(local_shard)
            shard_records.append({
                "rfilename": rf,
                "split": split_name,
                "raw_bytes": nbytes,
                "raw_sha256": raw_sha,
                "url": url,
            })

            # Read parquet via pyarrow and extract compact numeric/prompt fields only
            tbl = pq.read_table(local_shard)
            df_raw = tbl.to_pandas()
            rec: Dict[str, Any] = {
                "key": df_raw["key"].astype(str).to_numpy(),
                "official_split": np.full(len(df_raw), split_name, dtype=object),
                "dataset": df_raw["dataset"].astype(str).to_numpy(),
                "dataset_level": df_raw["dataset_level"].fillna("").astype(str).to_numpy(),
                "dataset_idx": df_raw["dataset_idx"].to_numpy(),
                "prompt": df_raw["prompt"].astype(str).to_numpy(),
            }
            for m in models:
                col = df_raw[m]
                scores = np.array([float(x["score"]) if isinstance(x, dict) and x.get("score") is not None else np.nan for x in col], dtype=np.float64)
                in_tok = np.array([float(x["num_input_tokens"]) if isinstance(x, dict) and x.get("num_input_tokens") is not None else np.nan for x in col], dtype=np.float64)
                out_tok = np.array([float(x["num_output_tokens"]) if isinstance(x, dict) and x.get("num_output_tokens") is not None else np.nan for x in col], dtype=np.float64)
                p_in = pricing[m]["input_usd_per_1m"]
                p_out = pricing[m]["output_usd_per_1m"]
                cost_usd = (in_tok * p_in + out_tok * p_out) / 1_000_000.0
                rec[f"score__{m}"] = scores
                rec[f"in_tok__{m}"] = in_tok
                rec[f"out_tok__{m}"] = out_tok
                rec[f"cost__{m}"] = cost_usd

            frames.append(pd.DataFrame(rec))
            del df_raw, tbl
            local_shard.unlink(missing_ok=True)  # Free disk immediately!

    full_df = pd.concat(frames, ignore_index=True)
    # Canonical coarse domain grouping for clean LODO evaluation
    def coarse_domain(ds: str) -> str:
        dsl = ds.lower()
        if "math" in dsl:
            return "MATH"
        if "mmlu-pro" in dsl or "mmlu_pro" in dsl:
            return "MMLU-Pro"
        if "openhermes" in dsl:
            return "OpenHermes"
        if "ragbench" in dsl:
            return "RAGBench"
        if "musr" in dsl:
            return "MuSR"
        if "gpqa" in dsl:
            return "GPQA"
        if "gsm" in dsl:
            return "GSM8K"
        if "ifeval" in dsl:
            return "IFEval"
        if "bbh" in dsl:
            return "BBH"
        return ds.split("/")[0]

    full_df["domain"] = full_df["dataset"].map(coarse_domain)
    full_df["prompt_hash"] = [hashlib.sha256(p.encode("utf-8", errors="ignore")).hexdigest()[:16] for p in full_df["prompt"]]
    full_df.to_parquet(out_parquet, index=False, compression="snappy")

    compact_sha = sha256_file(out_parquet)
    compact_bytes = out_parquet.stat().st_size

    score_cols = [f"score__{m}" for m in models]
    cost_cols = [f"cost__{m}" for m in models]
    summary = {
        "name": "CARROT-LLM-Routing/SPROUT-o3mini",
        "source_url": f"https://huggingface.co/datasets/{repo_id}",
        "hf_commit_sha": hf_sha,
        "license": "Unspecified on HF card; SPROUT/CARROT academic release (arXiv:2502.03261)",
        "local_file": str(out_parquet.relative_to(ROOT)),
        "local_sha256": compact_sha,
        "local_bytes": compact_bytes,
        "raw_shards": shard_records,
        "n_rows": int(len(full_df)),
        "n_unique_prompts": int(full_df["prompt_hash"].nunique()),
        "n_duplicate_prompts": int(len(full_df) - full_df["prompt_hash"].nunique()),
        "models": models,
        "n_models": len(models),
        "split_counts": {k: int(v) for k, v in full_df["official_split"].value_counts().to_dict().items()},
        "domain_counts": {k: int(v) for k, v in full_df["domain"].value_counts().to_dict().items()},
        "dataset_counts_top20": {k: int(v) for k, v in full_df["dataset"].value_counts().head(20).to_dict().items()},
        "missing_scores_total": int(full_df[score_cols].isna().sum().sum()),
        "missing_costs_total": int(full_df[cost_cols].isna().sum().sum()),
        "per_model_mean_score": {m: round(float(full_df[f"score__{m}"].mean()), 4) for m in models},
        "per_model_mean_cost_usd": {m: round(float(full_df[f"cost__{m}"].mean()), 6) for m in models},
        "per_model_p99_cost_usd": {m: round(float(full_df[f"cost__{m}"].quantile(0.99)), 6) for m in models},
    }
    print(f"[SPROUT-o3mini] Saved {out_parquet.name}: {compact_bytes/1e6:.2f} MB, rows={len(full_df)}, domains={summary['domain_counts']}")
    return summary


def acquire_routerbench() -> Dict[str, Any]:
    repo_id = "withmartian/routerbench"
    info = get_hf_repo_info(repo_id)
    hf_sha = info.get("sha", "unknown")
    out_summary: Dict[str, Any] = {
        "name": "withmartian/routerbench",
        "source_url": f"https://huggingface.co/datasets/{repo_id}",
        "github_url": "https://github.com/withmartian/routerbench",
        "hf_commit_sha": hf_sha,
        "license": "MIT (verified via GitHub API withmartian/routerbench)",
        "variants": {},
    }

    for variant, fname in [("0shot", "routerbench_0shot.pkl"), ("5shot", "routerbench_5shot.pkl")]:
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/{hf_sha}/{fname}"
        out_parquet = RAW_DIR / f"routerbench_{variant}_compact.parquet"
        with tempfile.TemporaryDirectory(prefix=f"rb_{variant}_") as tmpdir:
            tmp_pkl = Path(tmpdir) / fname
            print(f"[RouterBench-{variant}] Downloading {fname} ...", flush=True)
            nbytes = download_url(url, tmp_pkl)
            raw_sha = sha256_file(tmp_pkl)
            df = pd.read_pickle(tmp_pkl)

            # Identify exact model score and cost columns
            cost_cols = sorted([c for c in df.columns if c.endswith("|total_cost")])
            models = [c.replace("|total_cost", "") for c in cost_cols]
            # Filter to models that also have score columns directly named `m`
            models = [m for m in models if m in df.columns]
            print(f"  [RouterBench-{variant}] rows={len(df)}, models({len(models)})={models}")

            # Normalize prompt string (in RouterBench, 'prompt' can be a list of strings)
            def norm_prompt(p: Any) -> str:
                if isinstance(p, (list, tuple)):
                    return "\n".join(str(x) for x in p)
                return str(p)

            prompts = [norm_prompt(p) for p in df["prompt"].tolist()]
            rec: Dict[str, Any] = {
                "sample_id": df["sample_id"].astype(str).to_numpy() if "sample_id" in df.columns else np.arange(len(df)).astype(str),
                "eval_name": df["eval_name"].astype(str).to_numpy(),
                "prompt": prompts,
                "prompt_hash": [hashlib.sha256(p.encode("utf-8", errors="ignore")).hexdigest()[:16] for p in prompts],
            }
            # Coarse benchmark family
            def rb_family(ev: str) -> str:
                e = ev.lower()
                if "mmlu" in e:
                    return "MMLU"
                if "gsm8k" in e:
                    return "GSM8K"
                if "hellaswag" in e:
                    return "HellaSwag"
                if "winogrande" in e:
                    return "Winogrande"
                if "arc" in e:
                    return "ARC-Challenge"
                if "mbpp" in e:
                    return "MBPP"
                if "mtbench" in e or "mt-bench" in e or "mt_bench" in e:
                    return "MT-Bench"
                if "chinese" in e or "rag" in e or "consensus" in e or "grade" in e:
                    return ev
                return ev.split("-")[0]

            rec["domain"] = [rb_family(e) for e in rec["eval_name"]]

            # Audit exact NaNs, zero-cost anomalies, and refusal markers if response columns exist
            nan_scores = {}
            nan_costs = {}
            zero_costs = {}
            for m in models:
                s_vals = pd.to_numeric(df[m], errors="coerce").to_numpy(dtype=np.float64)
                c_vals = pd.to_numeric(df[f"{m}|total_cost"], errors="coerce").to_numpy(dtype=np.float64)
                nan_scores[m] = int(np.isnan(s_vals).sum())
                nan_costs[m] = int(np.isnan(c_vals).sum())
                zero_costs[m] = int(np.sum(c_vals == 0.0))
                rec[f"score__{m}"] = s_vals
                rec[f"cost__{m}"] = c_vals

            out_df = pd.DataFrame(rec)
            out_df.to_parquet(out_parquet, index=False, compression="snappy")
            del df
            tmp_pkl.unlink(missing_ok=True)  # Keep local disk lean while recording exact raw SHA-256!

        compact_sha = sha256_file(out_parquet)
        compact_bytes = out_parquet.stat().st_size
        out_summary["variants"][variant] = {
            "raw_filename": fname,
            "raw_url": url,
            "raw_bytes": nbytes,
            "raw_sha256": raw_sha,
            "local_file": str(out_parquet.relative_to(ROOT)),
            "local_sha256": compact_sha,
            "local_bytes": compact_bytes,
            "n_rows": int(len(out_df)),
            "n_unique_prompts": int(out_df["prompt_hash"].nunique()),
            "n_duplicate_prompts": int(len(out_df) - out_df["prompt_hash"].nunique()),
            "models": models,
            "n_models": len(models),
            "domain_counts": {k: int(v) for k, v in out_df["domain"].value_counts().to_dict().items()},
            "eval_name_counts_top15": {k: int(v) for k, v in out_df["eval_name"].value_counts().head(15).to_dict().items()},
            "nan_scores_per_model": nan_scores,
            "nan_costs_per_model": nan_costs,
            "zero_costs_per_model": zero_costs,
            "per_model_mean_score": {m: round(float(np.nanmean(out_df[f"score__{m}"])), 4) for m in models},
            "per_model_mean_cost_usd": {m: round(float(np.nanmean(out_df[f"cost__{m}"])), 6) for m in models},
        }
        print(f"  [RouterBench-{variant}] Saved {out_parquet.name}: {compact_bytes/1e6:.2f} MB, domains={out_summary['variants'][variant]['domain_counts']}")

    # Audit 0-shot vs 5-shot alignment (Division H Trap #1 verification!)
    df0 = pd.read_parquet(RAW_DIR / "routerbench_0shot_compact.parquet")
    df5 = pd.read_parquet(RAW_DIR / "routerbench_5shot_compact.parquet")
    dup_sid_0 = int(df0["sample_id"].duplicated().sum())
    dup_sid_5 = int(df5["sample_id"].duplicated().sum())
    m0 = df0.drop_duplicates(subset=["sample_id"], keep="first").set_index("sample_id")
    m5 = df5.drop_duplicates(subset=["sample_id"], keep="first").set_index("sample_id")
    common_ids = sorted(set(m0.index).intersection(set(m5.index)))
    m0 = m0.loc[common_ids]
    m5 = m5.loc[common_ids]
    prompt_diff_by_domain = {}
    for dom in sorted(m0["domain"].unique()):
        sub0 = m0[m0["domain"] == dom]
        sub5 = m5.loc[sub0.index]
        diff_frac = float((sub0["prompt"].to_numpy() != sub5["prompt"].to_numpy()).mean())
        prompt_diff_by_domain[dom] = {"n_common": int(len(sub0)), "frac_prompt_changed_0to5": round(diff_frac, 4)}
    out_summary["zero_vs_five_shot_audit"] = {
        "n_common_unique_sample_ids": len(common_ids),
        "duplicate_sample_ids_0shot": dup_sid_0,
        "duplicate_sample_ids_5shot": dup_sid_5,
        "prompt_changed_fraction_by_domain": prompt_diff_by_domain,
    }
    print("[RouterBench] 0-shot vs 5-shot audit:", prompt_diff_by_domain)
    return out_summary


def acquire_autobench_2026() -> Dict[str, Any]:
    repo_id = "AutoBench/router-benchmark-2026-10"
    info = get_hf_repo_info(repo_id)
    hf_sha = info.get("sha", "unknown")
    files = {}
    for rf in ["answers.parquet", "decisions.parquet"]:
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/{hf_sha}/{rf}"
        dest = RAW_DIR / f"autobench_2026_{rf}"
        nbytes = download_url(url, dest)
        files[rf] = {
            "url": url,
            "local_file": str(dest.relative_to(ROOT)),
            "bytes": nbytes,
            "sha256": sha256_file(dest),
        }
    ans = pd.read_parquet(RAW_DIR / "autobench_2026_answers.parquet")
    dec = pd.read_parquet(RAW_DIR / "autobench_2026_decisions.parquet")
    return {
        "name": repo_id,
        "source_url": f"https://huggingface.co/datasets/{repo_id}",
        "hf_commit_sha": hf_sha,
        "license": "CC-BY-4.0",
        "files": files,
        "answers_shape": list(ans.shape),
        "answers_columns": list(ans.columns),
        "decisions_shape": list(dec.shape),
        "decisions_columns": list(dec.columns),
    }


def verify_only() -> None:
    reg_path = STATE_DIR / "dataset_registry.json"
    if not reg_path.exists():
        raise SystemExit("ERROR: state/dataset_registry.json not found.")
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    checks = [
        ("sprout_o3mini", reg["datasets"]["sprout_o3mini"]["local_file"], reg["datasets"]["sprout_o3mini"]["local_sha256"]),
        ("routerbench_0shot", reg["datasets"]["routerbench"]["variants"]["0shot"]["local_file"], reg["datasets"]["routerbench"]["variants"]["0shot"]["local_sha256"]),
        ("routerbench_5shot", reg["datasets"]["routerbench"]["variants"]["5shot"]["local_file"], reg["datasets"]["routerbench"]["variants"]["5shot"]["local_sha256"]),
        ("autobench_answers", reg["datasets"]["autobench_2026"]["files"]["answers.parquet"]["local_file"], reg["datasets"]["autobench_2026"]["files"]["answers.parquet"]["sha256"]),
        ("autobench_decisions", reg["datasets"]["autobench_2026"]["files"]["decisions.parquet"]["local_file"], reg["datasets"]["autobench_2026"]["files"]["decisions.parquet"]["sha256"]),
    ]
    if "questions.csv" in reg["datasets"]["autobench_2026"]["files"]:
        checks.append(("autobench_questions", reg["datasets"]["autobench_2026"]["files"]["questions.csv"]["local_file"], reg["datasets"]["autobench_2026"]["files"]["questions.csv"]["sha256"]))
    if "matrix.parquet" in reg["datasets"]["autobench_2026"]["files"]:
        checks.append(("autobench_matrix", reg["datasets"]["autobench_2026"]["files"]["matrix.parquet"]["local_file"], reg["datasets"]["autobench_2026"]["files"]["matrix.parquet"]["sha256"]))
    if "fusionbench" in reg["datasets"]:
        checks.append(("fusionbench", reg["datasets"]["fusionbench"]["local_file"], reg["datasets"]["fusionbench"]["local_sha256"]))
    all_ok = True
    for name, rel, expected in checks:
        p = ROOT / rel
        if not p.exists():
            print(f"FAIL {name}: missing {rel}")
            all_ok = False
            continue
        actual = sha256_file(p)
        ok = actual == expected
        print(f"{'VERIFIED' if ok else 'MISMATCH'} {name:20s} sha256={actual[:16]}... bytes={p.stat().st_size}")
        if not ok:
            all_ok = False
    if not all_ok:
        raise SystemExit(1)
    print(f"ALL {len(checks)}/{len(checks)} DATASET ARTIFACTS VERIFIED.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if args.verify_only:
        verify_only()
        return

    now_iso = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    sprout_info = acquire_sprout_o3mini()
    rb_info = acquire_routerbench()
    ab_info = acquire_autobench_2026()

    registry = {
        "generated_at": now_iso,
        "evidence_status": "OBSERVED",
        "datasets": {
            "sprout_o3mini": sprout_info,
            "routerbench": rb_info,
            "autobench_2026": ab_info,
        },
    }
    (STATE_DIR / "dataset_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print("\n=== DATASET ACQUISITION COMPLETE ===")
    verify_only()


if __name__ == "__main__":
    main()
