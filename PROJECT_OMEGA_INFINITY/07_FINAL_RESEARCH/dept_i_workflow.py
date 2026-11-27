"""
Department I (Agents 81-90): Final Synthesis, Simplification & 3-Level Student Mastery (`PROJECT OMEGA INFINITY`).
Executes cleanly via `run_workflow` using async `await agent(...)` & `await parallel(items, fn)`.
"""
import time
from pathlib import Path

ROOT = Path("/Users/adityasharma/Downloads/my mtech thesis/omega_absolute/PROJECT_OMEGA_INFINITY")

FILES = {
    "router": str(ROOT / "02_SCIENTIFIC_REPAIRS" / "src" / "router_repaired.py"),
    "tariff": str(ROOT / "02_SCIENTIFIC_REPAIRS" / "src" / "tariff_repaired.py"),
    "math": str(ROOT / "04_SCIENTIFIC_DISCOVERY" / "mathematical_derivations.md"),
    "mech": str(ROOT / "04_SCIENTIFIC_DISCOVERY" / "mechanism_analysis.md"),
    "contra": str(ROOT / "01_RESEARCH_INTELLIGENCE" / "contradiction_registry.md"),
    "ai_disc": str(ROOT / "01_RESEARCH_INTELLIGENCE" / "ai_assistance_disclosure_audit.md"),
    "nov": str(ROOT / "03_LITERATURE_AND_NOVELTY" / "final_novelty_justification.md"),
    "exp_rep": str(ROOT / "05_EXPERIMENTS" / "experiment_report_omega_infinity.md"),
    "e04_sum": str(ROOT / "05_EXPERIMENTS" / "results" / "e04_fresh_summary.json"),
    "e04b_sum": str(ROOT / "05_EXPERIMENTS" / "results" / "e04b_e05b_summary.json"),
    "e05_sum": str(ROOT / "05_EXPERIMENTS" / "results" / "e05_mechanism_summary.json"),
    "clean_rep": str(ROOT / "06_INDEPENDENT_VERIFICATION" / "clean_room_reproduction.md"),
    "lit_ref": str(ROOT / "03_LITERATURE_AND_NOVELTY" / "verified_primary_references.md"),
}

ROLES_I = [
    ("A081", "81 Occam's razor minimal architecture designer", "inherit",
     f"Read {FILES['router']}, {FILES['tariff']}, and {FILES['math']}. Design a clean, <180-line, single-file minimal budget-paced router + inline self-test keeping only verified 5-equation components."),
    ("A082", "82 Thesis narrative and structural architect", "inherit",
     f"Read {FILES['nov']}, {FILES['exp_rep']}, {FILES['e04_sum']}, {FILES['e04b_sum']}, and {FILES['e05_sum']}. Draft the revised chapter-by-chapter thesis & paper structure staying strictly within the unchanged official title."),
    ("A083", "83 Exact manuscript and citation correction auditor", "flash",
     f"Read {FILES['contra']}, {FILES['lit_ref']}, and {FILES['clean_rep']}. Compile the exact file-by-file retraction/replacement blueprint (for future human-approved updates to README/thesis/paper/synopsis/viva, incl. banning arXiv:2604.09613 -> arXiv:2604.08075 and fixing Balseiro arXiv:2011.10124)."),
    ("A084", "84 Level-1 student intuition and analogies teacher", "flash",
     f"Read {FILES['mech']}, {FILES['math']}, and {FILES['exp_rep']}. Design Level 1 intuition explanations (restaurants/cloud budgets, thermostat vs menu-price shock, why quality ranking beats noisy pricing)."),
    ("A085", "85 Level-2 exact math and algorithm derivations teacher", "inherit",
     f"Read {FILES['math']}, {FILES['router']}, and {FILES['e05_sum']}. Design Level 2 exact step-by-step derivations of Eqs (1)-(5), scale invariance, zero-switch polytope, and negative-result mechanisms."),
    ("A086", "86 Level-3 viva defense and worked numerical examples designer", "inherit",
     f"Read {FILES['exp_rep']}, {FILES['e04_sum']}, and {FILES['math']}. Create 2 complete hand-calculable numerical worked examples (one uniform kappa invariance trace; one asymmetric shock EWMA vs TariffInformed trace) plus tough viva Q&A scripts."),
    ("A087", "87 AI-assistance disclosure and student ownership compliance lead", "flash",
     f"Read {FILES['ai_disc']} and {FILES['contra']}. Draft an honest, institution-ready AI-assistance & student-verification disclosure template and oral defense preparation checklist."),
]


async def _call_one(item):
    aid, role, model, prompt = item
    res = await agent(
        prompt=f"You are {aid} ({role}) in PROJECT OMEGA INFINITY Department I. Use ONLY verified facts from the listed files.\n\n{prompt}",
        schema={"type": "string"}, role=f"{aid} {role}", type_name="omega_reviewer", model=model,
    )
    return aid, role, model, res


async def main():
    t0 = time.time()
    phase("Department I: Research & Pedagogy Specialists (A081-A087)")
    outs = (await parallel(ROLES_I[:4], _call_one)) + (await parallel(ROLES_I[4:], _call_one))
    fmap = {aid: {"role": role, "model": mdl, "report": rep} for aid, role, mdl, rep in outs}

    phase("Department I: Final Code, Mastery Guides & Synthesis (A088-A090)")

    async def _run_writer(tag):
        if tag == "A088":
            p = f"""You are A088 (88 Minimal Router Implementer). Write ONE self-contained clean Python script `{ROOT / '07_FINAL_RESEARCH' / 'minimal_final_router.py'}` (< 180 lines total, including docstring & `if __name__ == "__main__":` self-test asserting budget pacing, EWMA update, explicit fallback, zero-switch invariance, and exit code 0). Read `{FILES['router']}` first and incorporate A081's design:
{fmap['A081']['report'][:2500]}"""
            return await agent(prompt=p, schema={"type": "string"}, role="A088 Minimal Router Implementer", type_name="omega_investigator", model="inherit")
        if tag == "A089":
            p = f"""You are A089 (89 Three-Level Student Mastery Author). Synthesizing A084, A085, A086 and reading `{FILES['exp_rep']}`, write THREE rich markdown guides inside `{ROOT / '08_STUDENT_MASTERY'}`:
1. `{ROOT / '08_STUDENT_MASTERY' / 'level1_intuition_guide.md'}`
2. `{ROOT / '08_STUDENT_MASTERY' / 'level2_math_and_algorithms.md'}`
3. `{ROOT / '08_STUDENT_MASTERY' / 'level3_viva_defense_and_worked_examples.md'}` (MUST include complete step-by-step arithmetic worked examples verified by hand!).
Reports:
### A084\n{fmap['A084']['report'][:2200]}
### A085\n{fmap['A085']['report'][:2200]}
### A086\n{fmap['A086']['report'][:2200]}"""
            return await agent(prompt=p, schema={"type": "string"}, role="A089 Student Mastery Author", type_name="omega_investigator", model="inherit")
        p = f"""You are A090 (90 Department I Director). Directly read `{FILES['exp_rep']}`, `{FILES['e04_sum']}`, `{FILES['e04b_sum']}`, `{FILES['e05_sum']}`, and `{FILES['clean_rep']}`. Write THREE files strictly inside PROJECT_OMEGA_INFINITY (NEVER touch thesis/paper/synopsis/README outside!):
1. `{ROOT / '07_FINAL_RESEARCH' / 'final_research_synthesis.md'}` (complete final scientific story, causal lever hierarchy, X4/E04b/X5/E05b results, limitations, negative-result compendium).
2. `{ROOT / '07_FINAL_RESEARCH' / 'revised_manuscript_and_corrections.md'}` (exact Blueprint for human-approved updates to README, thesis, paper, synopsis, viva, bib corrections banning 2604.09613 -> 2604.08075, Balseiro 2011.10124, and A087 signed AI-disclosure template).
3. `{ROOT / '00_EXECUTION_STATE' / 'dept_I_checkpoint.json'}` (valid JSON with `"department": "I"`, `"elapsed_s"`, `"agents"` `"A081"`..`"A090"`).
Reports:
### A082\n{fmap['A082']['report'][:2000]}
### A083\n{fmap['A083']['report'][:2000]}
### A087\n{fmap['A087']['report'][:1500]}"""
        return await agent(prompt=p, schema={"type": "string"}, role="A090 Department I Director", type_name="omega_investigator", model="inherit")

    r88, r89, r90 = await parallel(["A088", "A089", "A090"], _run_writer)
    log(f"Dept I finished in {time.time()-t0:.2f}s")
    return {"elapsed_s": round(time.time() - t0, 2), "A088": r88[:300], "A089": r89[:300], "A090": r90[:300]}


result = await main()
