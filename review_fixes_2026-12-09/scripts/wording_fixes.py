"""Scoped wording corrections (2026-12-09): blind/virgin/independent/bit-for-bit.
Only phrase-level replacements; 'mathematically blind' / 'model-blind' are untouched."""
import re, sys, pathlib
FILES = sys.argv[1:]
REPL = [
 (r"Independent clean-room reproduction verifies exact byte-for-bit", "A same-pipeline re-run by the author (not an independent replication) reproduces"),
 (r"independent clean-room reproduction", "same-pipeline re-run by the author (not independent)"),
 (r"exact bit-for-bit clean-room reproduction \(`0\.000e\+00`\)", "a same-pipeline re-run (`0.000e+00` diff in the author's environment; see REPRODUCIBILITY.md)"),
 (r"clean-room bit-for-bit reproduction \(`0\.000e\+00`\)", "a same-pipeline re-run (`0.000e+00` diff in the author's environment; see REPRODUCIBILITY.md)"),
 (r"clean-room `0\.000e\+00` parity", "same-pipeline `0.000e+00` re-run parity (not independent; see REPRODUCIBILITY.md)"),
 (r"`0\.000e\+00` clean-room parity", "`0.000e+00` same-pipeline re-run parity (not independent)"),
 (r"Clean-room single-threaded reproduction", "A same-pipeline single-threaded re-run (not an independent replication)"),
 (r"prior clean-room byte-exact checks", "prior same-pipeline exact-match re-runs"),
 (r"clean-room reproduction checks", "same-pipeline re-run checks"),
 (r"tested in clean-room reproduction", "tested in a same-pipeline re-run"),
 (r"independent opposition review", "self-conducted adversarial review"),
 (r"independent opposition reviews", "self-conducted adversarial reviews"),
 (r"independent hostile review", "self-conducted hostile review"),
 (r"remained strictly blind", "was acquired later through the same pipeline (not blind)"),
 (r"Tier C Blind Prospective External Validation", "Tier C Later-Acquired External Validation (same pipeline, not blind)"),
 (r"Blind Prospective `FusionBench`", "Later-Acquired `FusionBench` (same pipeline, not blind)"),
 (r"blind prospective", "later-acquired (same-pipeline, not blind)"),
 (r"strictly blind", "later-acquired (same-pipeline, not blind)"),
 (r"blind external", "later-acquired external (same-pipeline, not blind)"),
 (r"blind `FusionBench`", "later-acquired `FusionBench` (not blind)"),
 (r"Virgin-7", "Unused-split-7 (previously unused split, same pipeline)"),
 (r"`6/7` virgin", "`6/7` previously-unused-split"),
 (r"n=7 virgin", "n=7 previously-unused-split"),
 (r"reproduces all three base pacers bit-for-bit", "reproduces all three base pacers numerically"),
]
for f in FILES:
    p = pathlib.Path(f); s = p.read_text(); n0 = s
    tot = 0
    for a, b in REPL:
        s, k = re.subn(a, b, s); tot += k
    if s != n0:
        p.write_text(s); print(f, tot)
