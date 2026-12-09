"""Tests for read-only dataset registry verification (review fix 2026-12-09, issue #4)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data" / "acquisition"))

import registry_tools as rt  # noqa: E402


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _make_repo(tmp_path: Path):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    df = pd.DataFrame({"a": np.arange(10), "b": np.arange(10) * 2.0})
    p = raw / "sprout_o3mini_compact.parquet"
    df.to_parquet(p, index=False)
    reg = {"datasets": {"sprout_o3mini": {"local_file": "data/raw/sprout_o3mini_compact.parquet",
                                          "local_sha256": _sha(p), "n_rows": 10}}}
    state = tmp_path / "state"
    state.mkdir()
    rp = state / "dataset_registry.json"
    rp.write_text(json.dumps(reg))
    return p, rp, df


def test_verified_when_bytes_match(tmp_path):
    _, rp, _ = _make_repo(tmp_path)
    res = rt.verify_against_registry(rp, tmp_path)
    assert [r["status"] for r in res] == ["VERIFIED"]


def test_reserialised_same_rows_is_flagged_not_hidden(tmp_path):
    p, rp, df = _make_repo(tmp_path)
    df.to_parquet(p, index=False, compression="gzip")  # same rows, different bytes
    res = rt.verify_against_registry(rp, tmp_path)
    assert res[0]["status"] == "SHA_MISMATCH_ROWCOUNT_MATCH"
    assert rt.print_report(res) is False


def test_different_data_is_mismatch_and_missing_is_reported(tmp_path):
    p, rp, df = _make_repo(tmp_path)
    df.iloc[:5].to_parquet(p, index=False)
    assert rt.verify_against_registry(rp, tmp_path)[0]["status"] == "MISMATCH"
    p.unlink()
    assert rt.verify_against_registry(rp, tmp_path)[0]["status"] == "MISSING"


def test_verification_never_writes_registry(tmp_path):
    p, rp, df = _make_repo(tmp_path)
    before = rp.read_bytes()
    df.to_parquet(p, index=False, compression="gzip")
    rt.verify_against_registry(rp, tmp_path)
    assert rp.read_bytes() == before


def test_save_observed_registry_defaults_to_local_file(tmp_path, monkeypatch):
    committed = tmp_path / "dataset_registry.json"
    local = tmp_path / "dataset_registry.local.json"
    committed.write_text('{"committed": true}')
    monkeypatch.setattr(rt, "COMMITTED_REGISTRY", committed)
    monkeypatch.setattr(rt, "LOCAL_REGISTRY", local)
    out = rt.save_observed_registry({"observed": 1}, update_committed=False)
    assert out == local and json.loads(committed.read_text()) == {"committed": True}
    out = rt.save_observed_registry({"observed": 2}, update_committed=True)
    assert out == committed and json.loads(committed.read_text()) == {"observed": 2}


def test_acquisition_scripts_no_longer_overwrite_registry_by_default():
    for rel in ["data/acquisition/download_verify.py", "rescue/acquire_external_benchmarks.py"]:
        src = (ROOT / rel).read_text()
        assert "--update-registry" in src
        assert 'write_text(json.dumps(reg, indent=2)' not in src
        assert '(STATE_DIR / "dataset_registry.json").write_text' not in src
