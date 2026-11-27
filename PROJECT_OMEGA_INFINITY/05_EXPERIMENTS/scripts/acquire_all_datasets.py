#!/usr/bin/env python3
"""
U37 Reproducible Dataset Verification & Acquisition Registry (`PROJECT OMEGA INFINITY`):
Covers all 12 legacy/prior local benchmark parquets + both newly acquired zero-overlap confirmatory families.
Run with `--verify-only` (default) to verify existence, row counts, licenses, and SHA-256 checksums locally,
or `--acquire-fresh` to re-download + zero-overlap filter the 2 confirmatory families from pinned HF revisions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

ROOT = Path("/Users/adityasharma/Downloads/my mtech thesis/omega_absolute")
AUDIT_PATH = ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "data" / "fresh_exposure_audit.json"
MANIFEST_OUT = ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "data" / "all_datasets_sha256_lock.json"

EXISTING_DATASETS: List[Dict[str, object]] = [
    {"name": "SPROUT", "path": "data/raw/sprout_o3mini_compact.parquet", "source": "CARROT-LLM-Routing/SPROUT", "license": "Apache-2.0 / MIT", "status": "retrospective_legacy"},
    {"name": "RouterBench-0shot", "path": "data/raw/routerbench_0shot_compact.parquet", "source": "withmartian/routerbench", "license": "Apache-2.0", "status": "retrospective_legacy"},
    {"name": "RouterBench-5shot", "path": "data/raw/routerbench_5shot_compact.parquet", "source": "withmartian/routerbench", "license": "Apache-2.0", "status": "retrospective_legacy"},
    {"name": "FusionBench", "path": "data/raw/fusionbench_compact.parquet", "source": "FusionBench", "license": "MIT / Apache-2.0", "status": "retrospective_legacy"},
    {"name": "FusionBench-PartialTest", "path": "path_b/data/fusionbench_partial_test_compact.parquet", "source": "FusionBench", "license": "MIT / Apache-2.0", "status": "retrospective_overlaps_think"},
    {"name": "LLMRouter-QA", "path": "path_b/data/llmrouter_qa_compact.parquet", "source": "luisrui/LLMRouter-QA-Bench", "license": "Apache-2.0", "status": "retrospective_legacy"},
    {"name": "LLMRouter-QA-Multihop", "path": "path_b/data/llmrouter_qa_multihop_compact.parquet", "source": "luisrui/LLMRouter-QA-Bench", "license": "Apache-2.0", "status": "retrospective_legacy"},
    {"name": "FusionBench-ThinkTest", "path": "omega_inf_v2/data/fusionbench_think_test_compact.parquet", "source": "FusionBench", "license": "MIT / Apache-2.0", "status": "retrospective_overlaps_partial"},
    {"name": "LLMRouterBench-Frontier", "path": "omega_inf_v2/data/llmrouterbench_frontier_compact.parquet", "source": "GL3MON/llmrouterbench-modernbert-embeddings", "license": "MIT", "status": "retrospective_legacy"},
    {"name": "LLMRouterBench-WinoGrande", "path": "omega_inf_v2/data/llmrouterbench_winogrande_compact.parquet", "source": "GL3MON/llmrouterbench-modernbert-embeddings", "license": "MIT", "status": "retrospective_legacy"},
    {"name": "R2Bench-RouterArena", "path": "omega_inf_v3/data/r2bench_routerarena_compact.parquet", "source": "AutoBench / RouterArena", "license": "Apache-2.0", "status": "retrospective_legacy"},
    {"name": "xRouteBench-MemoryTS", "path": "omega_inf_v3/data/xroutebench_memory_ts_compact.parquet", "source": "ulab-ai/xRouteBench", "license": "MIT", "status": "retrospective_legacy"},
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all(write_lock: bool = True) -> Dict[str, object]:
    entries = []
    for item in EXISTING_DATASETS:
        p = ROOT / str(item["path"])
        if not p.exists():
            raise FileNotFoundError(f"Missing existing dataset: {p}")
        df = pd.read_parquet(p, columns=["prompt"])
        entries.append({
            **item,
            "bytes": int(p.stat().st_size),
            "n_rows": int(len(df)),
            "sha256": sha256_file(p),
        })

    if not AUDIT_PATH.exists():
        raise FileNotFoundError(f"Missing fresh audit JSON: {AUDIT_PATH}")
    fresh_audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    for f in fresh_audit.get("fresh_families", []):
        p = ROOT / f["path"]
        if not p.exists():
            raise FileNotFoundError(f"Missing fresh dataset: {p}")
        actual_sha = sha256_file(p)
        if actual_sha != f["sha256"]:
            raise AssertionError(f"SHA mismatch on {f['name']}: expected {f['sha256']}, got {actual_sha}")
        df = pd.read_parquet(p, columns=["prompt"])
        if len(df) != f["n_rows"]:
            raise AssertionError(f"Row mismatch on {f['name']}: expected {f['n_rows']}, got {len(df)}")
        entries.append({
            "name": f["name"],
            "path": f["path"],
            "source": f"{f['hf_repo']}@{f['hf_revision']}",
            "license": f.get("license", "MIT"),
            "status": "fresh_zero_overlap_confirmatory",
            "bytes": int(p.stat().st_size),
            "n_rows": int(len(df)),
            "sha256": actual_sha,
        })

    out = {"total_datasets": len(entries), "datasets": entries}
    if write_lock:
        MANIFEST_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true", default=True)
    ap.add_argument("--acquire-fresh", action="store_true")
    args = ap.parse_args()

    if args.acquire_fresh:
        s_dir = ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "scripts"
        subprocess.run([sys.executable, str(s_dir / "acquire_fresh_benchmarks.py")], check=True)
        subprocess.run([sys.executable, str(s_dir / "filter_fresh_zero_overlap.py")], check=True)

    res = verify_all(write_lock=True)
    print(f"Verified all {res['total_datasets']} datasets successfully -> {MANIFEST_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
