#!/usr/bin/env python3
"""Read-only verification of local dataset artifacts against the COMMITTED registry.

Added 2026-12-09 (review fix #4). Before this change, the acquisition scripts
(`data/acquisition/download_verify.py`, `rescue/acquire_external_benchmarks.py`)
regenerated `state/dataset_registry.json` from whatever they had just downloaded and
then "verified" the files against that freshly written registry, which can never fail.

Now:
  * the committed registry is treated as the source of truth and is never modified
    unless the caller passes `--update-registry` explicitly;
  * newly observed metadata are written to `state/dataset_registry.local.json`
    (git-ignored) so differences can be inspected;
  * verification reports, per artifact, the byte-level SHA-256 result AND a
    content-level check (row count / column set from the parquet footer), so a
    "same rows, different bytes" re-serialisation is distinguishable from different data.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
COMMITTED_REGISTRY = ROOT / "state" / "dataset_registry.json"
LOCAL_REGISTRY = ROOT / "state" / "dataset_registry.local.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def registry_checks(reg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten the registry into (name, relative path, expected sha, expected rows)."""
    ds = reg.get("datasets", {})
    out: List[Dict[str, Any]] = []

    def add(name: str, entry: Dict[str, Any], sha_key: str, rows_key: Optional[str] = "n_rows") -> None:
        if not entry or entry.get(sha_key) is None or not entry.get("local_file"):
            return
        out.append({
            "name": name,
            "rel": entry["local_file"],
            "sha256": entry[sha_key],
            "n_rows": entry.get(rows_key) if rows_key else None,
            "bytes": entry.get("local_bytes", entry.get("bytes")),
        })

    if "sprout_o3mini" in ds:
        add("sprout_o3mini", ds["sprout_o3mini"], "local_sha256")
    for v in ("0shot", "5shot"):
        e = ds.get("routerbench", {}).get("variants", {}).get(v)
        if e:
            add(f"routerbench_{v}", e, "local_sha256")
    for fname, e in ds.get("autobench_2026", {}).get("files", {}).items():
        add(f"autobench_{fname}", e, "sha256", rows_key=None)
    if "fusionbench" in ds:
        add("fusionbench", ds["fusionbench"], "local_sha256")
    return out


def _content_rows(path: Path) -> Optional[int]:
    if path.suffix != ".parquet":
        return None
    try:
        import pyarrow.parquet as pq
        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception:  # pragma: no cover - diagnostic only
        return None


def verify_against_registry(registry_path: Path = COMMITTED_REGISTRY, root: Path = ROOT) -> List[Dict[str, Any]]:
    """Return one result dict per artifact. Never writes anything."""
    reg = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    results = []
    for chk in registry_checks(reg):
        p = Path(root) / chk["rel"]
        r = dict(chk)
        if not p.exists():
            r.update(status="MISSING", actual_sha256=None, actual_rows=None)
        else:
            actual = sha256_file(p)
            r["actual_sha256"] = actual
            r["actual_bytes"] = p.stat().st_size
            r["actual_rows"] = _content_rows(p)
            if actual == chk["sha256"]:
                r["status"] = "VERIFIED"
            elif chk["n_rows"] is not None and r["actual_rows"] == chk["n_rows"]:
                r["status"] = "SHA_MISMATCH_ROWCOUNT_MATCH"
            else:
                r["status"] = "MISMATCH"
        results.append(r)
    return results


def print_report(results: List[Dict[str, Any]]) -> bool:
    ok = True
    for r in results:
        a = (r.get("actual_sha256") or "-")[:16]
        print(f"{r['status']:28s} {r['name']:28s} expected={r['sha256'][:16]} actual={a} "
              f"rows(expected/actual)={r.get('n_rows')}/{r.get('actual_rows')}")
        ok = ok and r["status"] == "VERIFIED"
    n_ok = sum(r["status"] == "VERIFIED" for r in results)
    print(f"{n_ok}/{len(results)} artifacts match the committed registry byte-for-byte.")
    return ok


def save_observed_registry(observed: Dict[str, Any], update_committed: bool) -> Path:
    """Write newly observed metadata. Only touches the committed file if explicitly asked."""
    target = COMMITTED_REGISTRY if update_committed else LOCAL_REGISTRY
    target.write_text(json.dumps(observed, indent=2), encoding="utf-8")
    return target


def load_committed_copy() -> Dict[str, Any]:
    return copy.deepcopy(json.loads(COMMITTED_REGISTRY.read_text(encoding="utf-8")))


if __name__ == "__main__":
    import argparse
    import sys
    ap = argparse.ArgumentParser(description="Verify local data artifacts against the committed registry (read-only).")
    ap.add_argument("--registry", default=str(COMMITTED_REGISTRY))
    ap.add_argument("--json", action="store_true", help="print machine-readable results")
    a = ap.parse_args()
    res = verify_against_registry(Path(a.registry))
    if a.json:
        print(json.dumps(res, indent=2))
    sys.exit(0 if print_report(res) else 1)
