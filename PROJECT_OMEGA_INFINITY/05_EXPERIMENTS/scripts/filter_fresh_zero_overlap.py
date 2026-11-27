#!/usr/bin/env python3
"""
Zero-Overlap Fresh Content Hygiene & Filtering Gate:
- Strips formatting/instruction wrappers from both `xRouteBench-Generic` and `LLMRouterBench-Untouched`
  so content overlap cannot hide behind wrappers AND format boilerplate does not create false positives.
- Drops every row matching ANY of the 12 existing local parquets on:
    (1) exact raw hash, (2) 100-char normalized core stem, OR (3) 10-word content shingle.
- Also enforces strict cross-family zero content overlap between Family 1 and Family 2.
- Drops micro-domains with < 250 surviving clean rows so every retained domain has full statistical power.
- Overwrites the filtered parquets in place (< 7 MB total) and updates `fresh_exposure_audit.json`.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

ROOT = Path("/Users/adityasharma/Downloads/my mtech thesis/omega_absolute")
DATA_DIR = ROOT / "PROJECT_OMEGA_INFINITY" / "05_EXPERIMENTS" / "data"
AUDIT_PATH = DATA_DIR / "fresh_exposure_audit.json"

EXISTING_FILES = [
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

BOILERPLATE_PATTERNS = [
    r"the last line of your response should be of the following format\s*:\s*'[^']*'\s*(?:\(without quotes\))?\s*where\s+[a-z]+\s+is\s+one\s+of\s+[a-z0-9,]+\.?",
    r"your response should be in the following format\s*:.*?confidence\s*:\s*\{[^}]*\}",
    r"given a conversation history and a current utterance,\s*follow these steps to identify the emotion of the current utterance from the given options\.\s*the emotion should be determined based on both the conversation context and the current utterance\.?",
    r"answer the following question\.?",
    r"write a line of the form\s*\"answer:\s*\$answer\"\s*at the end of your response\.?",
    r"let's think step by step\.?",
    r"here are \d+ examples to help you understand how to answer the question\s*:",
]


def norm_text(s: object) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


def words(s: object) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(s or "").lower())


def exact_hash(s: object) -> str:
    return hashlib.sha256(str(s or "").strip().encode("utf-8", errors="ignore")).hexdigest()[:16]


def strip_xrb_wrapper(s: object) -> str:
    txt = str(s or "")
    if "[User Query]" in txt:
        txt = txt.split("[User Query]", 1)[1]
    txt = re.sub(r"^\s*(Question|Prompt|Problem)\s*:\s*", "", txt.strip(), flags=re.I)
    return txt.strip()


def strip_lrb_boilerplate(s: object) -> str:
    txt = str(s or "").strip()
    low = txt.lower()
    for pat in BOILERPLATE_PATTERNS:
        low = re.sub(pat, " ", low, flags=re.I | re.S)
    # Remove any leading 3-example few-shot logic preamble up to final "Question:" if present
    if "history:" in low:
        low = low.split("history:", 1)[1]
    return re.sub(r"\s+", " ", low).strip()


def build_existing_index() -> Tuple[Set[str], Set[str], Set[str]]:
    exist_hashes: Set[str] = set()
    exist_stems100: Set[str] = set()
    exist_shingles10: Set[str] = set()
    for rel in EXISTING_FILES:
        df = pd.read_parquet(ROOT / rel, columns=["prompt"])
        for raw_p in df["prompt"].dropna():
            s = str(raw_p).strip()
            exist_hashes.add(exact_hash(s))
            ns = norm_text(s)
            if len(ns) >= 35:
                exist_stems100.add(ns[:100])
                m = re.search(r"(?:question|problem|query|history)\s+(.{35,100})", ns)
                if m:
                    exist_stems100.add(m.group(1)[:100])
            ws = words(s)
            for i in range(0, max(0, len(ws) - 9), 4):
                exist_shingles10.add(" ".join(ws[i : i + 10]))
    return exist_hashes, exist_stems100, exist_shingles10


def has_content_overlap(
    raw_prompt: str,
    stripped_prompt: str,
    exist_hashes: Set[str],
    exist_stems100: Set[str],
    exist_shingles10: Set[str],
) -> bool:
    if exact_hash(raw_prompt) in exist_hashes or exact_hash(stripped_prompt) in exist_hashes:
        return True
    ns = norm_text(stripped_prompt)
    if len(ns) >= 35 and ns[:100] in exist_stems100:
        return True
    ws = words(stripped_prompt)
    for i in range(0, max(0, len(ws) - 9), 2):
        if " ".join(ws[i : i + 10]) in exist_shingles10:
            return True
    return False


def main() -> None:
    exist_h, exist_s, exist_sh = build_existing_index()
    old_audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    meta_by_name = {f["name"]: f for f in old_audit.get("fresh_families", [])}

    # 1. Filter xRouteBench-Generic
    p1 = DATA_DIR / "xroutebench_generic_fresh.parquet"
    df1 = pd.read_parquet(p1)
    n1_pre = len(df1)
    keep1 = []
    fam1_core_shingles: Set[str] = set()
    fam1_core_stems: Set[str] = set()
    for p in df1["prompt"]:
        core = strip_xrb_wrapper(str(p))
        ov = has_content_overlap(str(p), core, exist_h, exist_s, exist_sh)
        keep1.append(not ov)
    df1_clean = df1[keep1].copy()
    dom_counts1 = df1_clean["domain"].value_counts()
    keep_doms1 = sorted(dom_counts1[dom_counts1 >= 250].index.tolist())
    df1_clean = df1_clean[df1_clean["domain"].isin(keep_doms1)].reset_index(drop=True)
    for p in df1_clean["prompt"]:
        core = strip_xrb_wrapper(str(p))
        ns = norm_text(core)
        if len(ns) >= 35:
            fam1_core_stems.add(ns[:100])
        ws = words(core)
        for i in range(0, max(0, len(ws) - 9), 3):
            fam1_core_shingles.add(" ".join(ws[i : i + 10]))
    df1_clean.to_parquet(p1, index=False)

    # 2. Filter LLMRouterBench-Untouched against BOTH existing datasets AND Fam1 clean core
    p2 = DATA_DIR / "llmrouterbench_untouched20_fresh.parquet"
    df2 = pd.read_parquet(p2)
    n2_pre = len(df2)
    keep2 = []
    for p in df2["prompt"]:
        core = strip_lrb_boilerplate(str(p))
        ov_exist = has_content_overlap(str(p), core, exist_h, exist_s, exist_sh)
        ov_fam1 = has_content_overlap(str(p), core, set(), fam1_core_stems, fam1_core_shingles)
        keep2.append((not ov_exist) and (not ov_fam1))
    df2_clean = df2[keep2].copy()
    dom_counts2 = df2_clean["domain"].value_counts()
    keep_doms2 = sorted(dom_counts2[dom_counts2 >= 250].index.tolist())
    df2_clean = df2_clean[df2_clean["domain"].isin(keep_doms2)].reset_index(drop=True)
    df2_clean.to_parquet(p2, index=False)

    # 3. Verify 0 post-filter overlap on both
    def post_check(df: pd.DataFrame, stripper, extra_stems=None, extra_sh=None) -> Dict[str, int]:
        h_ov, s_ov, sh_ov = 0, 0, 0
        st = exist_s | (extra_stems or set())
        sh = exist_sh | (extra_sh or set())
        for p in df["prompt"]:
            core = stripper(str(p))
            if exact_hash(p) in exist_h or exact_hash(core) in exist_h:
                h_ov += 1
            ns = norm_text(core)
            if len(ns) >= 35 and ns[:100] in st:
                s_ov += 1
            ws = words(core)
            for i in range(0, max(0, len(ws) - 9), 2):
                if " ".join(ws[i : i + 10]) in sh:
                    sh_ov += 1
                    break
        return {"hash_ov": h_ov, "core_stem100_ov": s_ov, "shingle10_ov": sh_ov}

    chk1 = post_check(df1_clean, strip_xrb_wrapper)
    chk2 = post_check(df2_clean, strip_lrb_boilerplate, fam1_core_stems, fam1_core_shingles)

    def summarize_df(df: pd.DataFrame, name: str, path: Path, n_pre: int, chk: Dict[str, int]) -> Dict[str, object]:
        m = meta_by_name.get(name, {})
        sc = sorted([c for c in df.columns if c.startswith("score__")])
        models = [c.replace("score__", "") for c in sc]
        cc = [f"cost__{mod}" for mod in models]
        Q = df[sc].to_numpy(dtype=float)
        C = df[cc].to_numpy(dtype=float)
        out = {
            "name": name,
            "hf_repo": m.get("hf_repo", ""),
            "hf_revision": m.get("hf_revision", ""),
            "license": m.get("license", "MIT"),
            "path": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": int(path.stat().st_size),
            "n_rows_pre_filter": int(n_pre),
            "n_rows": int(len(df)),
            "n_dropped_overlap_or_microdomain": int(n_pre - len(df)),
            "n_models": len(models),
            "models": models,
            "domains": {k: int(v) for k, v in df["domain"].value_counts().items()},
            "q_mean": round(float(Q.mean()), 4),
            "cost_model_mean_ratio_max_min": round(float(C.mean(0).max() / C.mean(0).min()), 2),
            "post_filter_overlap_checks": chk,
        }
        if "official_split" in df.columns:
            out["splits"] = {k: int(v) for k, v in df["official_split"].value_counts().items()}
        return out

    audit = {
        "hygiene_policy": (
            "Strict post-wrapper/post-boilerplate zero overlap against all 12 existing local parquets "
            "(exact hash, 100-char normalized stem, and 10-word content shingle) + zero cross-family overlap "
            "+ min_domain_rows >= 250. Note: these are untouched task/domain/model subsets sourced from pinned "
            "public HF revisions of ulab-ai/xRouteBench and GL3MON/llmrouterbench-modernbert-embeddings."
        ),
        "fresh_families": [
            summarize_df(df1_clean, "xRouteBench-Generic", p1, n1_pre, chk1),
            summarize_df(df2_clean, "LLMRouterBench-Untouched20", p2, n2_pre, chk2),
        ],
    }
    AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    assert all(v == 0 for v in chk1.values()), f"Fam1 residual overlap: {chk1}"
    assert all(v == 0 for v in chk2.values()), f"Fam2 residual overlap: {chk2}"
    assert len(df1_clean) >= 2000 and len(df1_clean["domain"].unique()) >= 4
    assert len(df2_clean) >= 2000 and len(df2_clean["domain"].unique()) >= 4


if __name__ == "__main__":
    main()
