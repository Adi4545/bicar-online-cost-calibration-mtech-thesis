"""
Department H (Agents 71-80): Independent Verification Laboratory (`PROJECT OMEGA INFINITY`).
Executes cleanly via `run_workflow` using async `await agent(...)` & `await parallel(items, fn)`.
"""
import time
from pathlib import Path

ROOT = Path("/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/PROJECT_OMEGA_INFINITY")

FILES = {
    "repro": str(ROOT / "06_INDEPENDENT_VERIFICATION" / "reproduce_omega_infinity.py"),
    "repro_json": str(ROOT / "06_INDEPENDENT_VERIFICATION" / "reproduce_x3_summary.json"),
    "reqs": str(ROOT / "06_INDEPENDENT_VERIFICATION" / "requirements_pinned.txt"),
    "all_sha": str(ROOT / "05_EXPERIMENTS" / "data" / "all_datasets_sha256_lock.json"),
    "fresh_aud": str(ROOT / "05_EXPERIMENTS" / "data" / "fresh_exposure_audit.json"),
    "acq": str(ROOT / "05_EXPERIMENTS" / "scripts" / "acquire_all_datasets.py"),
    "filt": str(ROOT / "05_EXPERIMENTS" / "scripts" / "filter_fresh_zero_overlap.py"),
    "common": str(ROOT / "05_EXPERIMENTS" / "scripts" / "fresh_exp_common.py"),
    "prereg": str(ROOT / "05_EXPERIMENTS" / "prereg.yaml"),
    "exp_rep": str(ROOT / "05_EXPERIMENTS" / "experiment_report_omega_infinity.md"),
    "e04_sum": str(ROOT / "05_EXPERIMENTS" / "results" / "e04_fresh_summary.json"),
    "e05_sum": str(ROOT / "05_EXPERIMENTS" / "results" / "e05_mechanism_summary.json"),
    "e02_sum": str(ROOT / "01_RESEARCH_INTELLIGENCE" / "forensics_e02_x2_summary.json"),
    "x1_sum": str(ROOT / "02_SCIENTIFIC_REPAIRS" / "x1_repair_summary.json"),
    "lp": str(ROOT / "02_SCIENTIFIC_REPAIRS" / "src" / "lp_oracle_repaired.py"),
    "sl": str(ROOT / "02_SCIENTIFIC_REPAIRS" / "src" / "static_lambda_repaired.py"),
    "router": str(ROOT / "02_SCIENTIFIC_REPAIRS" / "src" / "router_repaired.py"),
    "stats": str(ROOT / "02_SCIENTIFIC_REPAIRS" / "src" / "stats_repaired.py"),
    "tariff": str(ROOT / "02_SCIENTIFIC_REPAIRS" / "src" / "tariff_repaired.py"),
    "math_deriv": str(ROOT / "04_SCIENTIFIC_DISCOVERY" / "mathematical_derivations.md"),
    "math_ce": str(ROOT / "04_SCIENTIFIC_DISCOVERY" / "math_counterexamples_verified.json"),
    "lit_ref": str(ROOT / "03_LITERATURE_AND_NOVELTY" / "verified_primary_references.md"),
}

ROLES_H = [
    ("A071", "71 Clean-room reproduction verification auditor", "flash",
     f"Read {FILES['repro']}, {FILES['repro_json']}, and {FILES['reqs']}. Verify exact <1e-9 reproduction checks, pinned dependencies, and execution status."),
    ("A072", "72 Dataset provenance and license compliance verifier", "flash",
     f"Read {FILES['all_sha']}, {FILES['fresh_aud']}, and {FILES['acq']}. Verify all 14 dataset sources, pinned commits/revisions, licenses, and SHA-256 verification."),
    ("A073", "73 Zero-overlap and data-leakage firewall verifier", "inherit",
     f"Read {FILES['filt']}, {FILES['common']}, {FILES['fresh_aud']}, and {FILES['e02_sum']}. Verify strict 0-overlap guarantees, train-only TF-IDF/SVD/shock selection, and zero online Q_true leaks."),
    ("A074", "74 Mathematical derivations and counterexamples verifier", "inherit",
     f"Read {FILES['math_deriv']} and {FILES['math_ce']}. Verify all 6 counterexamples (c1..c6), scoped Theorem 1 replacement, and zero-switch polytope algebra."),
    ("A075", "75 Cluster and common-spend statistical verifier", "inherit",
     f"Read {FILES['stats']}, {FILES['e04_sum']}, and {FILES['e02_sum']}. Verify single shared spend intervals, cluster/family aggregation, TOST ±0.30 pp, and exact Wilcoxon/sign tests."),
    ("A076", "76 Information-tier and tariff counterfactual verifier", "flash",
     f"Read {FILES['tariff']} and {FILES['e05_sum']}. Verify strict separation of Tier-1 Blind vs Tier-2 TariffInformed vs Tier-3 [ORACLE] and explicit counterfactual labeling."),
    ("A077", "77 LP oracle and static-lambda optimization verifier", "flash",
     f"Read {FILES['lp']}, {FILES['sl']}, and {FILES['x1_sum']}. Verify two-stage min-cost tie-broken LP feasibility (444/444 feasible, 16 flagged) and breakpoint static-lambda fix."),
    ("A078", "78 Budget-safety tail risk and switch-logger verifier", "flash",
     f"Read {FILES['router']}, {FILES['e05_sum']}, and {FILES['e04_sum']}. Verify fallback cheapest-guarded selection, E06 switch attribution, and TrainP99 Prop 5 tail limits."),
    ("A079", "79 Pre-registration and citation integrity verifier", "flash",
     f"Read {FILES['prereg']}, {FILES['exp_rep']}, and {FILES['lit_ref']}. Verify pre-committed protocol parity, P1 decision execution, banned arXiv:2604.09613 removal, and arXiv:2011.10124 attribution."),
]


async def _call_one(item):
    aid, role, model, prompt = item
    full = (
        f"You are {aid} ({role}) in PROJECT OMEGA INFINITY Department H (Independent Verification Laboratory). "
        "Verify strictly from the exact files specified below; tag unverified items clearly.\n\n" + prompt
    )
    res = await agent(prompt=full, schema={"type": "string"}, role=f"{aid} {role}", type_name="omega_reviewer", model=model)
    return aid, role, model, res


async def main():
    t0 = time.time()
    phase("Department H: Independent Verification Auditors (A071-A079)")
    outs = (await parallel(ROLES_H[:5], _call_one)) + (await parallel(ROLES_H[5:], _call_one))

    findings = {aid: {"role": role, "model": mdl, "report": rep} for aid, role, mdl, rep in outs}
    phase("Department H: Verification Synthesis (A080)")
    synth_prompt = f"""You are A080 (80 Independent Verification Director) in PROJECT OMEGA INFINITY.
Synthesize A071-A079 reports strictly from verified files ({FILES['repro_json']}, {FILES['e04_sum']}, {FILES['e05_sum']}, {FILES['x1_sum']}, {FILES['fresh_aud']}).
Write SIX files strictly inside PROJECT_OMEGA_INFINITY:
1. `{ROOT / '06_INDEPENDENT_VERIFICATION' / 'clean_room_reproduction.md'}`
2. `{ROOT / '06_INDEPENDENT_VERIFICATION' / 'dataset_provenance.md'}`
3. `{ROOT / '06_INDEPENDENT_VERIFICATION' / 'exposure_audit.md'}`
4. `{ROOT / '06_INDEPENDENT_VERIFICATION' / 'mathematical_verification.md'}`
5. `{ROOT / '06_INDEPENDENT_VERIFICATION' / 'statistical_verification.md'}`
6. `{ROOT / '00_EXECUTION_STATE' / 'dept_H_checkpoint.json'}` (JSON with `"department": "H"`, `"elapsed_s"`, and `"agents"` `"A071"`..`"A080"`).

Auditors summary:
""" + "\n\n".join(f"### {aid} ({findings[aid]['role']})\n{findings[aid]['report'][:1800]}" for aid in sorted(findings))
    dir_rep = await agent(prompt=synth_prompt, schema={"type": "string"}, role="A080 Verification Director", type_name="omega_investigator", model="inherit")
    log(f"Dept H finished in {time.time()-t0:.2f}s")
    return {"elapsed_s": round(time.time() - t0, 2), "A080": dir_rep[:800]}


result = await main()
