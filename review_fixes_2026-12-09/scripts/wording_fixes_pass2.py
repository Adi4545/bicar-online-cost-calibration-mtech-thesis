import re,sys,pathlib
R=[(r"Strictly Blind External Validation","Later-Acquired External Validation, Same Pipeline, Not Blind"),
(r"\(Blind Prosp\.\)","(later-acquired, not blind)"),
(r"Blinding of `FusionBench`","Prompt-disjointness of `FusionBench`"),
(r"prospective blinding rests on","prospective separation (not blinding) rests on"),
(r"Clean-Room Reproduction \(`0\.000e\+00`\)","Same-Pipeline Re-run (`0.000e+00`, not independent)"),
(r"`HistGBR` blind attenuation","`HistGBR` attenuation on later-acquired `FusionBench`"),
(r"\bBlind (`FusionBench|`FB|FusionBench|\\textsc\{FusionBench)",lambda m:"Later-acquired "+m.group(1)),
(r"\bblind (`FusionBench|`FB|FusionBench|\\textsc\{FusionBench|FB)",lambda m:"later-acquired "+m.group(1)),
(r"blind mixed-domain","later-acquired mixed-domain"),
(r"absolute blind accuracy","absolute later-acquired-benchmark accuracy"),
(r"blind LODO","later-acquired LODO"),
(r"blind Ridge gains","later-acquired Ridge gains"),
(r"`n=8` blind domains","`n=8` later-acquired domains"),
(r"blind out-of-sample","later-acquired out-of-sample"),
(r"blind benchmarks","later-acquired benchmarks"),
(r"blind \\textsc\{Ridge\} gains",lambda m:"later-acquired \\textsc{Ridge} gains"),
(r"bit-identically \(\$\\max",lambda m:"numerically identically ($\\max"),
]
for f in sys.argv[1:]:
    p=pathlib.Path(f); s=p.read_text(); o=s; t=0
    for a,b in R: s,k=re.subn(a,b,s); t+=k
    if s!=o: p.write_text(s); print(f,t)
