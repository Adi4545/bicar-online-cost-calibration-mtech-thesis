"""
Department G (Agents 61-70): Fresh Experimental Verification & Reporting (`PROJECT OMEGA INFINITY`).
Executes cleanly via `run_workflow` using async `await agent(...)` & `await parallel(items, fn)`.
"""
import time
from pathlib import Path

ROOT = Path("/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/PROJECT_OMEGA_INFINITY")
EXP = ROOT / "05_EXPERIMENTS"

ABS_FILES = {
    "prereg": str(EXP / "prereg.yaml"),
    "fresh_audit": str(EXP / "data" / "fresh_exposure_audit.json"),
    "e04_sum": str(EXP / "results" / "e04_fresh_summary.json"),
    "e04b_sum": str(EXP / "results" / "e04b_e05b_summary.json"),
    "e04_csv": str(EXP / "results" / "e04_fresh_curves.csv"),
    "fp07_csv": str(EXP / "results" / "e04_fp07_sensitivity.csv"),
    "e05_sum": str(EXP / "results" / "e05_mechanism_summary.json"),
    "e05_csv": str(EXP / "results" / "e05_mechanism_results.csv"),
    "e05_tail": str(EXP / "results" / "e05_tail_safety.csv"),
    "e08_ab": str(EXP / "results" / "e08_ablations.csv"),
    "e08_tm": str(EXP / "results" / "e08_e09_timing_summary.json"),
    "tab1": str(EXP / "tables" / "table1_fresh_lever_hierarchy.csv"),
    "tab2": str(EXP / "tables" / "table2_safety_and_switches.csv"),
    "novelty": str(ROOT / "03_LITERATURE_AND_NOVELTY" / "final_novelty_justification.md"),
}

ROLES_G = [
    ("A061", "61 Dataset acquisition and zero-overlap verifier", "flash",
     f"Audit {ABS_FILES['fresh_audit']} and {ABS_FILES['prereg']}. Verify SHA-256 locks, exact filtered row counts, min domain sizes (>=250), zero raw/stripped/shingle10 overlap, and license provenance for both fresh corpora."),
    ("A062", "62 Clean predictor and feature pipeline auditor", "flash",
     f"Read {EXP / 'scripts' / 'fresh_exp_common.py'} and {EXP / 'scripts' / 'run_e04_fresh_confirmation.py'}. Verify strictly train-only TF-IDF/SVD/StandardScaler fitting, zero Q_true online leakage, and train-only shock arm selection (F-P0-03 fix)."),
    ("A063", "63 Controller tuning and baseline parity auditor", "flash",
     f"Audit {ABS_FILES['prereg']}, {ABS_FILES['e04_sum']}, and {ABS_FILES['tab1']}. Verify equal 6-pt id_val eta grid tuning, GlobalMean/DomainMean/kNN/Ridge/HistGBR/ExtraTrees/Random2ModelMix/StaticLambda parity, and ValTuned vs PD-Base(0.02) gain."),
    ("A064", "64 Confirmatory X4 endpoint and P1 rule auditor", "inherit",
     f"Read {ABS_FILES['prereg']}, {ABS_FILES['e04_sum']}, and {ABS_FILES['e04b_sum']}. Audit EP1..EP4 exact cluster counts, TOST p-values, Shift-vs-Stationary DiD, QxEWMA interaction, T=1000 secondary extension (E04b), and strictly evaluate the P1 decision rule + C01 vs C02 gate."),
    ("A065", "65 Price-drift absorption mechanism (X5) auditor", "inherit",
     f"Read {ABS_FILES['e05_sum']}, {ABS_FILES['e04b_sum']}, and {EXP / 'scripts' / 'run_e05_absorption_mechanism.py'}. Verify uniform kappa invariance, hetero arm sigma sweep vs i.i.d. noise, 5-knot matched-spend E05b results, active 5x hike vs unselected 0.15x cut (U50), and Tier-2 TariffInformed recovery."),
    ("A066", "66 Frozen-state switch and Diag-3 MAE auditor", "flash",
     f"Read {ABS_FILES['e04_sum']} and {ABS_FILES['tab2']}. Verify e06_zero_switch_count & max_abs_dq <= 1e-12, 3-way switch decomposition (score/elig/fb), and all_arms_log_mae vs pd_arms_log_mae separation (Diag 3)."),
    ("A067", "67 Budget-safety tail risk and F-P0-07 sensitivity auditor", "flash",
     f"Read {ABS_FILES['e05_sum']}, {ABS_FILES['e04_sum']}, and {ABS_FILES['fp07_csv']}. Verify Guard_RunningCheapest vs RepairedGuard_TrainP99 overrun >1.05x & max_trace_br (Prop 5 limit), plus F-P0-07 Platt/Isotonic frozen vs retuned eta."),
    ("A068", "68 Hyperparameter ablation and timing auditor", "flash",
     f"Read {ABS_FILES['e08_tm']} and lines 1-60 of {ABS_FILES['e08_ab']}. Summarize gamma_pm / reg_pm / guard_off ablations, CPU latency (ms/query), and peak RSS MB."),
    ("A069", "69 Fresh counterfactual and information-tier compliance auditor", "inherit",
     f"Read {ABS_FILES['prereg']}, {ABS_FILES['e04_sum']}, {ABS_FILES['e05_sum']}, and {ABS_FILES['novelty']}. Verify every counterfactual shock is explicitly labeled counterfactual, and Tier-1 Blind / Tier-2 TariffInformed / Tier-3 [ORACLE] are strictly separated."),
]


async def _call_one(item):
    aid, role, model, prompt = item
    full = (
        f"You are {aid} ({role}) in PROJECT OMEGA INFINITY Department G. "
        "Read the exact files specified below and report strictly verified facts, numbers, and any defects.\n\n" + prompt
    )
    res = await agent(prompt=full, schema={"type": "string"}, role=f"{aid} {role}", type_name="omega_reviewer", model=model)
    return aid, role, model, res


async def main():
    t0 = time.time()
    phase("Department G: Fresh Experiment Auditors (A061-A069)")
    outs = (await parallel(ROLES_G[:5], _call_one)) + (await parallel(ROLES_G[5:], _call_one))

    findings = {aid: {"role": role, "model": mdl, "report": rep} for aid, role, mdl, rep in outs}
    phase("Department G: Director Synthesis (A070)")
    synth_prompt = f"""You are A070 (70 Department G Experimental Verification & Report Director) in PROJECT OMEGA INFINITY.
Synthesize the verified outputs from Agents A061-A069 and directly verify {ABS_FILES['e04_sum']}, {ABS_FILES['e04b_sum']}, {ABS_FILES['e05_sum']}, {ABS_FILES['e08_tm']}, and {ABS_FILES['prereg']}.
Write TWO files strictly inside PROJECT_OMEGA_INFINITY:
1. `{EXP / 'experiment_report_omega_infinity.md'}`: comprehensive preregistered experimental report covering Data Hygiene, `X4` (EP1..EP4, P1 rule verdict `REGIME_LIMITED_OR_NULL`, C01 vs C02 decision, F-P0-07 check, E06 switch verification, Diag 3 MAE, T=1000 secondary E04b), `X5` (uniform kappa, hetero sigma, U50 passive cut vs TariffInformed, 5-knot matched E05b, TrainP99 tail risk), `E08/E09` (ablations, CPU latency/RAM, figures/tables), and explicit limitations/counterfactual labels. Cite ONLY verified values from files you read.
2. `{ROOT / '00_EXECUTION_STATE' / 'dept_G_checkpoint.json'}`: valid JSON recording `"department": "G"`, `"elapsed_s"`, and `"agents"` (`"A061"`..`"A070"` with `status`, `model`, `summary`, `evidence`).

Agent reports summary:
""" + "\n\n".join(f"### {aid} ({findings[aid]['role']})\n{findings[aid]['report'][:2200]}" for aid in sorted(findings))
    dir_rep = await agent(prompt=synth_prompt, schema={"type": "string"}, role="A070 Department G Director", type_name="omega_investigator", model="inherit")
    log(f"Dept G finished in {time.time()-t0:.2f}s")
    return {"elapsed_s": round(time.time() - t0, 2), "A070": dir_rep[:800]}


result = await main()
