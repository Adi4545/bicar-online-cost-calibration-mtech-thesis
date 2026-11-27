# Reproduce the fixed-quality experiment

Use Python 3.12 with NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0 and PyArrow 24.0.0. Run the commands from the repository root on the branch containing this report and the replay repairs. The DARS and FusionBench raw files are listed in [inputs.json](inputs.json) with pinned URLs, expected paths and SHA-256 hashes. Download those files before running the raw replays. The archived CSV and remaining input matrices are tracked in this repository. The [completed experiment results](results/) are available without downloads. For the scientific decision, see [DECISION.md](DECISION.md).

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python reconfirm/archive_check.py omega_inf_v4/results/factorial_2x3_eval.csv
python reconfirm/prepare_fusion.py reconfirm/source/fusionbench_train_official.parquet reconfirm/source/fusionbench_compact.parquet
python reconfirm/prepare_dars_drop.py --source reconfirm/candidates --output reconfirm/candidates
python reconfirm/replay.py --repo . --panel WinoGrande --out reconfirm/reproduced
python reconfirm/replay.py --repo . --panel FusionBench --fusion-source reconfirm/source/fusionbench_compact.parquet --out reconfirm/reproduced
python reconfirm/external_replay.py --input reconfirm/candidates/dars_drop_prepared.parquet --group canonical_group --name DARS-DROP --out reconfirm/reproduced
python reconfirm/passage_interval.py reconfirm/candidates/dars_drop_prepared.parquet reconfirm/reproduced
```

The prepared Fusion training Parquet is semantically verified against the pinned raw release. Its current writer hash differs from the archival compact file. The verified rebuild code is included here. The DARS release supplies an upstream score and cost for each selected response. The preparation script checks identifiers, response uniqueness, units, grades, split disjointness and hashes. The BigCodeBench folder contains the eligibility audit only. Its optional verifier needs the additional third-party source files linked in its README. The exposure-check script also needs optional comparison corpora. Those two checks are separate from the three main replay commands.
