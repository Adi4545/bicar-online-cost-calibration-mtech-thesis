"""Scope every '+1.64 pp' claim to the single cell it comes from (2026-12-09).
Numbers: committed rescue_suite5_pareto.csv (reproduced exactly in pinned env) and
rescue_suite1_lodo_core.csv; see review_fixes_2026-12-09/results/claim_164/committed.json."""
import pathlib, re, sys
NOTE_MD = (" [single held-out-domain cell: RouterBench Ridge, MBPP; across all 4 matched-spend Pareto "
           "scenarios `BiCaR-Shared − EWMA-PM` is mean `−0.25 pp` / median `−0.51 pp` (2/4 positive); "
           "across 20 Suite-1 dataset×backbone×domain cells mean `+0.23 pp` / median `+0.19 pp` (16/20 positive)]")
NOTE_TEX = (" [single held-out-domain cell: \\textsc{RouterBench} \\textsc{Ridge}, \\textsc{MBPP}; across all 4 matched-spend Pareto "
            "scenarios \\bicarsh{}$-$\\ewma{} is mean $-0.25$\\,pp / median $-0.51$\\,pp (2/4 positive); "
            "across 20 Suite-1 dataset$\\times$backbone$\\times$domain cells mean $+0.23$\\,pp / median $+0.19$\\,pp (16/20 positive)]")
NOTE_PMD = NOTE_MD.replace("`", "")
done = {}
for f in sys.argv[1:]:
    p = pathlib.Path(f); s = p.read_text(); o = s
    if f.endswith(".tex"):
        s = s.replace("yielding $+1.64\\,\\text{pp}$ and $+1.86\\,\\text{pp}$ Pareto gaps over \\ewma{})",
                      "yielding $+1.64\\,\\text{pp}$ and $+1.86\\,\\text{pp}$ Pareto gaps over \\ewma{}" + NOTE_TEX + ")")
        s = s.replace("(\\textsc{MBPP} Pareto $+1.64$ / $+1.86\\,\\text{pp}$ vs.\\ \\ewma{})",
                      "(\\textsc{MBPP} Pareto $+1.64$ / $+1.86\\,\\text{pp}$ vs.\\ \\ewma{}; one domain only, 4-scenario mean $-0.25$\\,pp)")
    else:
        s = s.replace("yielding $+1.64\\,\\text{pp}$ and $+1.86\\,\\text{pp}$ Pareto gaps over `EWMA-PM`)",
                      "yielding $+1.64\\,\\text{pp}$ and $+1.86\\,\\text{pp}$ Pareto gaps over `EWMA-PM`" + NOTE_PMD + ")")
        s = s.replace("(MBPP Pareto $+1.64$ / $+1.86\\,\\text{pp}$ vs. `EWMA-PM`)",
                      "(MBPP Pareto $+1.64$ / $+1.86\\,\\text{pp}$ vs. `EWMA-PM`; one domain only, 4-scenario mean $-0.25$ pp)")
        s = s.replace("`Shared +1.64 pp` over `EWMA-PM`)", "`Shared +1.64 pp` over `EWMA-PM`" + NOTE_MD + ")")
        s = re.sub(r"(\*\*`\+1\.64 pp`\*\*|`\+1\.64 pp`)(?! \[single)", lambda m: m.group(1) + NOTE_MD, s)
    if s != o:
        p.write_text(s); done[f] = s.count("single held-out-domain cell")
print(done)
