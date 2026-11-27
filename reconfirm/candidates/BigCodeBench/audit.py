"""Check whether the pinned BigCodeBench subset can support an external replay."""

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
DATA = HERE.parent
TASK_ID = re.compile(r"(dim\d+_bcb.*?)_(BigCodeBench/\d+)")
VIEWS = ("probe", "test")
SPLITS = ("train", "val", "test")


def keyed_rows():
    split_index = {}
    records = defaultdict(dict)
    for view in VIEWS:
        with (DATA / f"codebench_{view}_ids.jsonl").open() as source:
            for row in map(json.loads, source):
                task = row["task_id"]
                if TASK_ID.fullmatch(task):
                    assert task not in split_index
                    split_index[task] = row["source_split"]
        with (DATA / f"codebench_{view}_results.csv").open(newline="") as source:
            for row in csv.DictReader(source):
                task, model = row["task_id"], row["model"]
                if TASK_ID.fullmatch(task):
                    assert model not in records[task]
                    assert row["source_split"] == split_index[task]
                    records[task][model] = row
    assert set(records) == set(split_index)
    return split_index, records


def main():
    splits, records = keyed_rows()
    prices = {
        r["model"]: (r["input_per_1m"], r["output_per_1m"])
        for r in json.loads((HERE / "models.json").read_text())["models"]
    }
    invalid = set()
    all_zero = set()
    by_upstream_id = defaultdict(set)
    max_price_error = 0.0
    for task, arms in records.items():
        upstream_id = TASK_ID.fullmatch(task).group(2)
        by_upstream_id[upstream_id].add(splits[task])
        if set(arms) != set(prices):
            invalid.add(task)
        if all(float(r["score"]) == 0 for r in arms.values()):
            all_zero.add(task)
        for model, row in arms.items():
            if row["cost_source"] != "token_log_pricing":
                invalid.add(task)
                continue
            input_tokens = int(row["input_tokens"])
            output_tokens = int(row["output_tokens"])
            cost = float(row["cost_usd"])
            score = float(row["score"])
            if min(input_tokens, output_tokens, cost) <= 0 or not math.isfinite(cost) or not 0 <= score <= 1:
                invalid.add(task)
            input_rate, output_rate = prices[model]
            max_price_error = max(max_price_error, abs(cost - (input_tokens * input_rate + output_tokens * output_rate) / 1e6))

    upstream = {
        row["task_id"]: row["complete_prompt"]
        for row in pq.read_table(DATA / "bigcodebench_014.parquet", columns=["task_id", "complete_prompt"]).to_pylist()
    }
    with (HERE / "route_anything_tasks.jsonl").open() as source:
        companion = {r["task_id"]: r for r in map(json.loads, source) if TASK_ID.fullmatch(r["task_id"])}
    missing_metadata = set(by_upstream_id) - set(upstream)
    companion_exact = sum(
        r["raw_prompt"].strip() == upstream[TASK_ID.fullmatch(task).group(2)].strip()
        for task, r in companion.items()
    )
    counts = Counter(splits.values())
    zero_counts = Counter(splits[task] for task in all_zero)
    companion_counts = Counter(splits[task] for task in companion)
    sources = (
        DATA / "bigcodebench_014.parquet",
        *(DATA / f"codebench_{v}_{suffix}" for v in VIEWS for suffix in ("ids.jsonl", "results.csv")),
        HERE / "route_anything_tasks.jsonl",
        HERE / "models.json",
    )
    print(json.dumps({
        "task_rows": len(records),
        "task_model_cells": sum(len(arms) for arms in records.values()),
        "portfolio": sorted(prices),
        "invalid_or_missing_cost_tasks": len(invalid),
        "dollar_price_absolute_error_max": max_price_error,
        "distinct_upstream_ids": len(by_upstream_id),
        "upstream_ids_crossing_source_splits": sum(len(values) > 1 for values in by_upstream_id.values()),
        "upstream_ids_missing_in_v0_1_4": len(missing_metadata),
        "companion_raw_prompt_equals_official_complete_prompt": companion_exact,
        "companion_ids_equal_non_all_zero_ids": set(companion) == set(records) - all_zero,
        "source_split_counts": {
            s: {"total": counts[s], "all_zero": zero_counts[s], "companion": companion_counts[s]}
            for s in SPLITS
        },
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
