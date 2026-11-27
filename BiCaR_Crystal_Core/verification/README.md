# Reproduce the Crystal Core verification

This package carries the input tables and small source snapshots needed to rerun the independent statistical audit and the two central implementation objections. It deliberately keeps official simulation drivers, experimental inputs, and academic documents at their pinned GitHub paths.

## One-command review reproduction

Use Python 3.12 with NumPy 2.3.5, pandas 2.2.3 and SciPy 1.17.0. These were the analysis versions used here. The original raw Omega reproduction has a separate pinned environment.

```bash
python -m pip install -r verification/requirements.txt
python verification/verify.py
```

The command verifies the SHA-256 manifest, independently regenerates the headline estimates from 11,700 X4v2 curves, 13,050 X5v2 soft records and 900 X5v2 budget-stop records, independently recalculates the three fixed-quality interactions, and runs the worked example and counterexamples against the pinned functions. It writes a fresh numerical report in a temporary location and compares it to this package's committed result values. The CSV and source copies are read-only from the command's perspective.

## What ran and what remains open

| Check | Status and exact scope |
|---|---|
| GitHub state | Verified `main` at `f1a9e3e5f867d2d124d47f7aefcdc109dfdbe505`, `omega-infinity-final` at `234d3962b448505807f640ef05938154710f8e12` and `omega-validated-repairs` at `d40d456f5774bafe9fbe867e8ad410fb97dc75fd`. The latest experimental branch has two commits absent from main. |
| Protocol history | The amendment exists at `bf631dd040f3a167e6e5e8840e96372a729d2e18` and is byte-identical at the amended result tip. Git establishes commit order. It cannot establish a new external holdout or activity before local commits. |
| Independent X4v2 and X5v2 numerical reanalysis | Live. Verified published Git blob identities and re-ran overlap, exact integration, domain summaries and sensitivity checks. |
| Source-level counterexamples | Live. Both published router kernels reproduce the zero-local-switch counterexample. The published X5v2 hard-stop function admits different calls with identical pre-call information when hidden bills differ. |
| Fixed-quality DARS trajectory regeneration | Live in the separate repaired checkout. Rebuilt the prepared DARS dataset from its pinned raw logs, replayed it, and repeated the 399-draw passage bootstrap. All six output artifacts matched byte for byte. The independent implementation in this package separately verifies the saved-curve contrasts and percentile interval. |
| Historical fixed-controller audit | Live. Ran the archived independent verifier on all 49 configurations. The overall 0.020 vs 0.005 interaction remained near zero when pooled while workload signs varied. |
| Repair branch tests | Live. All 12 focused unittest checks in `omega_repair/tests/test_omega_repairs.py` passed. |
| X4v2/X5v2 raw reruns on their two registered Parquets | Incomplete. The available GitHub reads did not return usable binary contents for the two tracked files, and the exact files were absent locally. The stored repository verifier runs a narrow slice of each and does not cover the hard-stop trajectory. |
| Candidate mastery | Unverified. The lesson and examiner questions prepare the candidate. Only a live closed-book response can verify learning. |

## Raw v2 sign-off

From an authorized clean checkout, obtain the exact pinned Parquets and verify the amendment hashes before attempting a raw rerun. Use a disposable analysis copy. Use the included read-only `verify_locked_datasets.py --v2-only` with the pinned dataset lock and checkout before running a replay. The shipped code uses a developer-machine absolute root, and several commands write summaries or lock manifests even when the name suggests verification. Make paths repository-relative or configurable and direct all outputs to a separate run directory. Log NumPy, SciPy, scikit-learn and Parquet versions alongside exact data, code and protocol hashes. Check at least one preagreed record per benchmark family against the committed quality and realized spending. A different dataset or same-family proxy would provide a smoke test only.

| Tracked v2 Parquet | SHA-256 required |
|---|---|
| `xroutebench_generic_fresh.parquet` | `03a19331efcfd770a5fc71bef4a9c377e96a7f33cc79d12d426c46c450456374` |
| `llmrouterbench_untouched20_fresh.parquet` | `a505b00d762d2c270b3f3d0c70e3f27d08b398c95a1c7ce5925d359b5b2711d9` |

Sources: [amended branch](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/tree/234d3962b448505807f640ef05938154710f8e12/PROJECT_OMEGA_INFINITY), [raw verifier](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/234d3962b448505807f640ef05938154710f8e12/PROJECT_OMEGA_INFINITY/06_INDEPENDENT_VERIFICATION/reproduce_omega_infinity.py), [prepared DARS rerun steps](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/d40d456f5774bafe9fbe867e8ad410fb97dc75fd/reconfirm/README.md).
