import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RECONFIRM = ROOT / "reconfirm"
SOURCE = RECONFIRM / "source"
CANDIDATES = RECONFIRM / "candidates"
ARCHIVE = ROOT


def file_sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def without_cot(value):
    return re.sub(r"\s+let[’']s think step by step[.!]?\s*$", "", normalize(value))


def verify_compact():
    raw_path = SOURCE / "fusionbench_train_official.parquet"
    compact_path = SOURCE / "fusionbench_compact.parquet"
    raw = pd.read_parquet(raw_path, columns=["task_name", "query", "llm", "performance", "cost"])
    compact = pd.read_parquet(compact_path)
    models = [x.removeprefix("score__") for x in compact if x.startswith("score__")]
    assert sorted(raw.loc[~raw.llm.str.endswith("_think"), "llm"].unique()) == models

    values = {}
    for entry in raw.itertuples(index=False):
        model = entry.llm.strip()
        if model in models:
            values.setdefault(entry.query, {}).setdefault(
                model, (entry.performance, entry.cost, entry.task_name.strip().lower())
            )
    expected = {
        prompt: record for prompt, record in values.items()
        if len(record) == len(models) and all(
            np.isfinite(q) and np.isfinite(c) and c > 0 for q, c, _ in record.values()
        )
    }
    assert len(compact) == len(expected) == 6286
    assert set(compact["prompt"]) == set(expected)
    assert compact["prompt"].is_unique
    assert compact["prompt_hash"].tolist() == [
        hashlib.sha256(prompt.encode("utf-8", errors="ignore")).hexdigest()[:16]
        for prompt in compact["prompt"]
    ]
    assert compact["prompt_hash"].is_monotonic_increasing
    q_actual = compact[[f"score__{model}" for model in models]].to_numpy()
    c_actual = compact[[f"cost__{model}" for model in models]].to_numpy()
    q_expected = np.array([[expected[prompt][model][0] for model in models] for prompt in compact["prompt"]])
    c_expected = np.array([[expected[prompt][model][1] for model in models] for prompt in compact["prompt"]])
    assert np.array_equal(q_actual, q_expected)
    assert np.array_equal(c_actual, c_expected)
    assert all({domain} == {value[2] for value in expected[prompt].values()}
               for prompt, domain in zip(compact["prompt"], compact["domain"]))
    raw_sha = file_sha(raw_path)
    assert raw_sha == "947168399dd431022e5604a795f70808efc61bf7b7f8c794718139c588efb0f0"
    return {
        "official_revision": "3ccab4823df6c633891fec42aad74e75495f2f8b",
        "official_blob": "https://huggingface.co/datasets/ulab-ai/FusionBench/blob/3ccab4823df6c633891fec42aad74e75495f2f8b/train/data-00000-of-00001.parquet",
        "raw_bytes": raw_path.stat().st_size,
        "raw_sha256": raw_sha,
        "compact_sha256": file_sha(compact_path),
        "archive_compact_sha256": "268d666fdf796b0d43ec17b8594a26d4ff96efb2a8e4a23d020d1e43e58cb51f",
        "compact_path": str(compact_path.relative_to(ROOT)),
        "raw_long_rows": len(raw),
        "compact_shape": list(compact.shape),
        "n_models": len(models),
        "exact_quality_cells": int(q_actual.size),
        "exact_cost_cells": int(c_actual.size),
        "identical_prompt_hash_and_domain_keys": len(compact),
        "domain_sizes": compact["domain"].value_counts().sort_index().to_dict(),
    }


def drop_keys(split):
    keys = {}
    with (CANDIDATES / f"dars_drop_{split}.jsonl").open() as file:
        for entry in map(json.loads, file):
            ident = entry["query_id"]
            context = normalize(entry["context"])
            question = normalize(entry["original_question"])
            keys.setdefault(ident, (context, question, set()))[2].add(normalize(entry["input_question"]))
            assert keys[ident][:2] == (context, question)
    return keys


def code_ids(split):
    ids = set()
    with (CANDIDATES / f"codebench_{split}_ids.jsonl").open() as file:
        for entry in map(json.loads, file):
            task_id = entry["task_id"]
            if task_id.startswith("dim1_bcb_BigCodeBench/"):
                ids.add(task_id.removeprefix("dim1_bcb_"))
    return ids


def read_historical():
    history = {
        "FusionBench train": SOURCE / "fusionbench_compact.parquet",
        "FusionBench PartialTest": ARCHIVE / "path_b/data/fusionbench_partial_test_compact.parquet",
        "FusionBench ThinkTest": ARCHIVE / "omega_inf_v2/data/fusionbench_think_test_compact.parquet",
        "LLMRouter-QA": ARCHIVE / "path_b/data/llmrouter_qa_compact.parquet",
        "LLMRouter-QA MultiHop": ARCHIVE / "path_b/data/llmrouter_qa_multihop_compact.parquet",
        "WinoGrande": ARCHIVE / "omega_inf_v2/data/llmrouterbench_winogrande_compact.parquet",
        "R2-Bench": SOURCE / "r2bench_routerarena_compact.parquet",
        "xRouteBench": SOURCE / "xroutebench_memory_ts_compact.parquet",
        "LLMRouterBench-Frontier": SOURCE / "llmrouterbench_frontier_compact.parquet",
        "SPROUT": SOURCE / "sprout_o3mini_compact.parquet",
        "RouterBench-0shot": SOURCE / "routerbench_0shot_compact.parquet",
        "RouterBench-5shot": SOURCE / "routerbench_5shot_compact.parquet",
    }
    found = {name: pd.read_parquet(path, columns=["prompt"])["prompt"].tolist()
             for name, path in history.items() if path.is_file()}
    auto = ARCHIVE / "data/raw/autobench_2026_questions.csv"
    if auto.exists():
        columns = pd.read_csv(auto, nrows=0).columns
        key = next(x for x in ("prompt", "question", "question_text", "query") if x in columns)
        found["AutoBench questions"] = pd.read_csv(auto, usecols=[key])[key].dropna().astype(str).tolist()
    return found, sorted(set(history) - set(found))


def candidate_overlap():
    hist, absent = read_historical()
    drop_train, drop_test = drop_keys("train"), drop_keys("test")
    drop_sets = {split: set(rows) for split, rows in (("train", drop_train), ("test", drop_test))}
    drop_contexts = {split: {item[0] for item in data.values()}
                     for split, data in (("train", drop_train), ("test", drop_test))}
    drop_prompt_variants = {item for row in drop_test.values() for item in row[2]}
    probe_ids, test_ids = code_ids("probe"), code_ids("test")
    code = pd.read_parquet(CANDIDATES / "bigcodebench_014.parquet",
                           columns=["task_id", "instruct_prompt", "complete_prompt", "code_prompt"])
    code_test = code[code["task_id"].isin(test_ids)]
    code_probe = code[code["task_id"].isin(probe_ids)]
    code_keys = {
        phase: {without_cot(str(prompt)) for field in ("instruct_prompt", "complete_prompt", "code_prompt")
                for prompt in data[field].dropna()}
        for phase, data in (("test", code_test), ("probe", code_probe))
    }
    code_prompts = code_keys["test"]
    code_prompt_leads = {without_cot(prompt)[:160] for prompt in code_prompts if len(prompt) >= 160}

    overlaps = {}
    for name, prompts in hist.items():
        cleaned = [without_cot(prompt) for prompt in prompts]
        clean_set = set(cleaned)
        drop_contexts_found = {context for context in drop_contexts["test"]
                               if context and any(context in prompt for prompt in cleaned)}
        code_leads_found = {lead for lead in code_prompt_leads if any(lead in prompt for prompt in cleaned)}
        overlaps[name] = {
            "unique_prompt_keys_scanned": len(clean_set),
            "drop_exact_input_prompt_keys": len(drop_prompt_variants & clean_set),
            "drop_full_contexts_found_as_substrings": len(drop_contexts_found),
            "code_exact_prompt_keys": len(code_prompts & clean_set),
            "code_prefix160_found_as_substrings": len(code_leads_found),
        }
    return {
        "candidate_fields": "DARS ID/context/question/rendered prompt and BigCodeBench task ID/prompt fields only",
        "dars_train_test_query_counts": [len(drop_train), len(drop_test)],
        "dars_train_test_query_id_intersection": len(drop_sets["train"] & drop_sets["test"]),
        "dars_train_test_context_counts": [len(drop_contexts["train"]), len(drop_contexts["test"])],
        "dars_train_test_exact_context_intersection": len(drop_contexts["train"] & drop_contexts["test"]),
        "dars_test_queries_with_context_in_train": sum(row[0] in drop_contexts["train"] for row in drop_test.values()),
        "dars_test_queries_after_passing_context_purge": sum(row[0] not in drop_contexts["train"] for row in drop_test.values()),
        "dars_test_contexts_after_passing_context_purge": len(drop_contexts["test"] - drop_contexts["train"]),
        "dars_test_rendered_prompt_keys": len(drop_prompt_variants),
        "code_probe_test_id_counts": [len(probe_ids), len(test_ids)],
        "code_probe_test_id_intersection": len(probe_ids & test_ids),
        "code_test_ids_exactly_in_upstream": len(set(code_test["task_id"])),
        "code_probe_ids_exactly_in_upstream": len(set(code_probe["task_id"])),
        "code_exact_text_key_intersection_across_probe_test": len(code_keys["probe"] & code_prompts),
        "checked_historical_prompt_overlap": overlaps,
        "unavailable_historical_files": absent,
        "historical_inventory_metadata": {
            "source_paths": [
                "state/dataset_registry.json",
                "omega_inf_v4/reports/dataset_provenance_audit_v4.md",
                "omega_inf_v3/data/fresh_benchmark_provenance_v3.json",
                "omega_inf_v2/data/sealed_benchmark_provenance.json",
                "path_b/data/fresh_benchmark_provenance.json",
            ],
            "project_git_head": "9514d5718ee8f2183dbeaf638c6b96a957873d8b",
            "declared_source_families": "No named DROP or BigCodeBench. R2 lists LiveCodeBench, which is a different source.",
            "limit": "Declaring different source families and checking available exact keys is weaker than checking every historical prompt, especially wrappers and shared source passages.",
        },
    }


if __name__ == "__main__":
    report = {"fusionbench_semantic_verification": verify_compact(), "candidate_overlap": candidate_overlap()}
    (SOURCE / "dataset_provenance_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
