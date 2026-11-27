"""Verify the packaged result aggregation and live implementation witnesses."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent


def run(script, *args):
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True)


def assert_matches(actual, expected, path="results"):
    if type(actual) is not type(expected):
        raise ValueError(f"Different types at {path}")
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Different keys at {path}")
        for key in actual:
            assert_matches(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(actual, list):
        if len(actual) != len(expected):
            raise ValueError(f"Different lengths at {path}")
        for idx, pair in enumerate(zip(actual, expected)):
            assert_matches(*pair, f"{path}[{idx}]")
    elif isinstance(actual, float):
        if not isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-10):
            raise ValueError(f"Different numerical results at {path}: {actual} vs {expected}")
    elif actual != expected:
        raise ValueError(f"Different values at {path}")


def main():
    checksums = json.loads((PACKAGE / "SHA256SUMS.json").read_text())
    for relative, wanted in checksums.items():
        observed = sha256((PACKAGE / relative).read_bytes()).hexdigest()
        if observed != wanted:
            raise ValueError(f"Checksum mismatch for {relative}")
    print(f"Verified {len(checksums)} package files", flush=True)
    with tempfile.TemporaryDirectory(prefix="bicar-verify-") as temp:
        result = Path(temp) / "results.json"
        run("recompute_statistics.py", "--output", result)
        observed = json.loads(result.read_text())
        expected = json.loads((HERE / "statistics_results.json").read_text())
        assert_matches(observed, expected)
        print(f"Recomputed committed curve summaries: {observed['rows']}", flush=True)

    source = HERE / "pinned_source"
    run("verify_foundations.py", source)
    run("verify_budget_semantics.py", source / "run_x5_v2_clean.py",
        source / "PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/router_repaired.py",
        "--source-hash", "971420893a38e0a08936f81ede1ceedbf6b68b0a")


if __name__ == "__main__":
    main()
