"""
Department J (Agents 91-100): Hostile International Peer Review & Supreme Verdict (`PROJECT OMEGA INFINITY`).
ALL agents run on `model="inherit"` per supreme hostile-review rule. Zero inflated scores.
"""
import time
from pathlib import Path

ROOT = Path("/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/PROJECT_OMEGA_INFINITY")

FILES = {
    "audit_md": "/Users/adityasharma/.gemini/antigravity/brain/d22cd8c7-2b06-47dc-9e5a-2fe387be8f6d/.user_uploaded/media_1795778505989_5c81d646.md",
    "contra": str(ROOT / "01_RESEARCH_INTELLIGENCE" / "contradiction_registry.md"),
    "x1_sum": str(ROOT / "02_SCIENTIFIC_REPAIRS" / "x1_repair_summary.json"),
    "lit_ref": str(ROOT / "03_LITERATURE_AND_NOVELTY" / "verified_primary_references.md"),
    "nov_just": str(ROOT / "03_LITERATURE_AND_NOVELTY" / "final_novelty_justification.md"),
    "math_deriv": str(ROOT / "04_SCIENTIFIC_DISCOVERY" / "mathematical_derivations.md"),
    "math_ce": str(ROOT / "04_SCIENTIFIC_DISCOVERY" / "math_counterexamples_verified.json"),
    "prereg": str(ROOT / "05_EXPERIMENTS" / "prereg.yaml"),
    "fresh_aud": str(ROOT / "05_EXPERIMENTS" / "data" / "fresh_exposure_audit.json"),
    "exp_rep": str(ROOT / "05_EXPERIMENTS" / "experiment_report_omega_infinity.md"),
    "e04_sum": str(ROOT / "05_EXPERIMENTS" / "results" / "e04_fresh_summary.json"),
    "e04b_sum": str(ROOT / "05_EXPERIMENTS" / "results" / "e04b_e05b_summary.json"),
    "e05_sum": str(ROOT / "05_EXPERIMENTS" / "results" / "e05_mechanism_summary.json"),
    "repro_md": str(ROOT / "06_INDEPENDENT_VERIFICATION" / "clean_room_reproduction.md"),
    "stat_md": str(ROOT / "06_INDEPENDENT_VERIFICATION" / "statistical_verification.md"),
    "final_syn": str(ROOT / "07_FINAL_RESEARCH" / "final_research_synthesis.md"),
    "rev_bp": str(ROOT / "07_FINAL_RESEARCH" / "revised_manuscript_and_corrections.md"),
    "min_r": str(ROOT / "07_FINAL_RESEARCH" / "minimal_final_router.py"),
    "viva_l3": str(ROOT / "08_STUDENT_MASTERY" / "level3_viva_defense_and_worked_examples.md"),
}

ROLES_J = [
    ("A091", "91 Hostile NeurIPS/ICML Reviewer #1 (Novelty & Prior Art)",
     f"Act as a hostile top-tier ML reviewer. Read {FILES['nov_just']}, {FILES['lit_ref']}, and {FILES['final_syn']}. Attack every novelty claim against 1952-2026 prior art and verify whether C01/C02 avoids primitive overclaiming."),
    ("A092", "92 Hostile NeurIPS/ICML Reviewer #2 (Empirical Soundness & Baselines)",
     f"Act as a strict empirical reviewer. Read {FILES['prereg']}, {FILES['e04_sum']}, {FILES['e04b_sum']}, {FILES['e05_sum']}, and {FILES['exp_rep']}. Attack sample sizes, shock counterfactuals, DomainMean/Random2Model/StaticLambda parity, and P1 verdict."),
    ("A093", "93 Hostile Mathematics & Theory Adversary",
     f"Read {FILES['math_deriv']}, {FILES['math_ce']}, and {FILES['x1_sum']}. Try to break every retained Theorem/Proposition/Identity, tie-breaking, and LP/guard guarantee."),
    ("A094", "94 Hostile Statistical & Reproducibility Reviewer",
     f"Read {FILES['stat_md']}, {FILES['repro_md']}, and {FILES['fresh_aud']}. Attack cluster independence, TOST ±0.30 pp margin, common-spend interval shrinkage, and overlap filtering."),
    ("A095", "95 Critical M.Tech External Thesis Examiner",
     f"Read {FILES['min_r']}, {FILES['viva_l3']}, {FILES['rev_bp']}, and {FILES['audit_md']}. Assess M.Tech thesis defense readiness, simplicity, AI-disclosure compliance, and student explainability; list remaining examiner objections."),
    ("A096", "96 Quantitative Rating & Before/After Scorecard Auditor",
     f"Read {FILES['audit_md']}, {FILES['contra']}, {FILES['final_syn']}, and {FILES['e04_sum']}. Score all 30 dimensions strictly (1-10) for Baseline `main`/`9514d571` vs Repaired `PROJECT_OMEGA_INFINITY`, explicitly penalizing any unapplied external submission doc edits (`thesis/`/`paper/`/`synopsis/` still locked awaiting user approval!)."),
    ("A097", "97 Contradiction & Claim-Discipline Inspector",
     f"Read {FILES['final_syn']}, {FILES['exp_rep']}, and {FILES['rev_bp']}. Check for ANY hidden contradiction, counterfactual mislabeling, or banned arXiv:2604.09613 affirmative citation."),
    ("A098", "98 Industry Systems & Cost-Efficiency Reviewer",
     f"Read {FILES['min_r']}, {FILES['e04_sum']}, {FILES['e05_sum']}, and {FILES['exp_rep']}. Evaluate practical production deployment value, CPU latency arbitrage, and passive price-cut blind spots."),
    ("A099", "99 Negative-Results & Non-Negotiable 30 Q&A Auditor",
     f"Read {FILES['final_syn']}, {FILES['exp_rep']}, {FILES['contra']}, and {FILES['e05_sum']}. Audit rigor of negative findings and draft verified technical answers to tough non-negotiable defense questions."),
]


async def _call_one(item):
    aid, role, prompt = item
    res = await agent(
        prompt=f"You are {aid} ({role}) in PROJECT OMEGA INFINITY Department J. Be strictly hostile, skeptical, and evidence-grounded.\n\n{prompt}",
        schema={"type": "string"}, role=f"{aid} {role}", type_name="omega_reviewer", model="inherit",
    )
    return aid, role, res


async def main():
    t0 = time.time()
    phase("Department J: Hostile Peer Review Panel (A091-A099, inherit)")
    outs = (await parallel(ROLES_J[:5], _call_one)) + (await parallel(ROLES_J[5:], _call_one))
    fmap = {aid: {"role": role, "report": rep} for aid, role, rep in outs}

    phase("Department J: Supreme Verdict Architect (A100, inherit)")
    p100 = f"""You are A100 (100 Supreme Scientific Adjudicator & Final Verdict Architect) in PROJECT OMEGA INFINITY.
Directly verify `{FILES['e04_sum']}`, `{FILES['e04b_sum']}`, `{FILES['e05_sum']}`, `{FILES['x1_sum']}`, `{FILES['fresh_aud']}`, and `{FILES['repro_md']}`.
Write SEVEN files strictly inside PROJECT_OMEGA_INFINITY:
1. `{ROOT / '06_INDEPENDENT_VERIFICATION' / 'hostile_review_reports.md'}` (unedited adversarial findings A091-A099)
2. `{ROOT / '06_INDEPENDENT_VERIFICATION' / 'scientific_disagreement_resolutions.md'}` (formal resolution of every disagreement & open limitation)
3. `{ROOT / '09_FINAL_VERDICT' / 'executive_scientific_verdict.md'}` (supreme decision: C01/C02 verdict, central question answer, verified evidence vs locked external manuscript status, zero fabrication)
4. `{ROOT / '09_FINAL_VERDICT' / 'before_and_after_ratings.md'}` (complete 30-dimension Before vs Inside-OMEGA_INFINITY vs Post-Human-Manuscript-Signoff table)
5. `{ROOT / '09_FINAL_VERDICT' / 'non_negotiable_qa_30.md'}` (all 30 non-negotiable questions Q01-Q30 answered with exact file/number citations)
6. `{ROOT / '09_FINAL_VERDICT' / 'final_recommendations.md'}` (Section 28 deliverables A-R checklist + exact human-approval gates for modifying thesis/paper/synopsis/README/viva)
7. `{ROOT / '00_EXECUTION_STATE' / 'dept_J_checkpoint.json'}` (valid JSON with `"department": "J"`, `"elapsed_s"`, `"agents"` `"A091"`..`"A100"`).

Hostile Reviewer Reports:
""" + "\n\n".join(f"### {aid} ({fmap[aid]['role']})\n{fmap[aid]['report'][:1500]}" for aid in sorted(fmap))
    r100 = await agent(prompt=p100, schema={"type": "string"}, role="A100 Supreme Scientific Adjudicator", type_name="omega_investigator", model="inherit")
    log(f"Dept J finished in {time.time()-t0:.2f}s")
    return {"elapsed_s": round(time.time() - t0, 2), "A100": r100[:500]}


result = await main()
