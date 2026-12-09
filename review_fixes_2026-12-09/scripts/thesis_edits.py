import pathlib
p=pathlib.Path('thesis/mtech_thesis.md'); s=p.read_text()
def R(a,b,n=1):
    global s
    assert s.count(a)==n,(a[:70],s.count(a)); s=s.replace(a,b)
R("# CHAPTER 7: PROSPECTIVE COMPARATIVE EVALUATION, CLEAN-ROOM REPRODUCTION & PRODUCTION EFFICIENCY","# CHAPTER 7: PROSPECTIVE COMPARATIVE EVALUATION, SAME-PIPELINE RE-RUNS & PRODUCTION EFFICIENCY")
R("## 7.1 Independent Opposition Review and Defect Resolution Matrix","## 7.1 Self-Conducted Adversarial Review and Defect Resolution Matrix")
R("Independent opposition reviewers verified","Self-conducted adversarial reviews (by the author and author-directed review passes; not independent examiners) found")
R("## 7.2 Independent Clean-Room Reproduction (`max_abs_diff = 0.000e+00`)","## 7.2 Same-Pipeline Re-run by the Author (`max_abs_diff = 0.000e+00` in a fixed environment; not an independent replication)")
R("Independent clean-room reproduction (`validation/repro_run/repro_independent.py`","A same-pipeline re-run by the author (`validation/repro_run/repro_independent.py`")
R("  - 7.2 Clean-Room Reproduction (`max_abs_diff = 0.000e+00`)","  - 7.2 Same-Pipeline Re-run (`max_abs_diff = 0.000e+00` in a fixed environment)")
R("| **`H3`** | Pure-ID & natural uniform shift (`RB 0->5-shot`, `4.87x–4.97x` on `26,802` pairs) satisfy Observation 1 within `0.50 pp`. | **CONFIRMED** |",
  "| **`H3`** | Pure-ID & natural uniform shift (`RB 0->5-shot`, `4.87x–4.97x` on `26,802` pairs) satisfy Observation 1 within `0.50 pp`. | **SUPPORTED DESCRIPTIVELY** (point estimates inside `±0.50 pp`; no formal equivalence test was run on these suites. On fresh X4v2 stationary workloads, TOST at `±0.25`/`±0.30 pp` is **inconclusive**, see §7.8.2) |")
R("pathwise hard-cap reserve guards","pathwise ex-ante reserve guards (soft guards that use predicted cost; not a hard cap)")
R("and hard-cap compliance across","and budget compliance (soft reserve guard; not a hard cap) across")
R("| `Offline-LP-Oracle` | `0.9827` | — | `1.000` | `0.0%` | `0.8793` | — | `0.822`* | `0.0%` |",
  "| `Offline-LP-Oracle` (exact HiGHS LP, re-verified 2026-12-09) | `0.9827` | — | `0.599`† | `0.0%` | `0.8793` | — | `0.509`† | `0.0%` |")
a="\\*Note: `Offline-LP-Oracle` attains `B/b = 0.822` on RouterBench (`0.641` on `MMLU`) because clairvoyant routing hits maximal quality below budget at `bf = 0.35` ($\\lambda^* = 0$, constraint non-binding).*"
R(a,"†Corrected 2026-12-09 (§7.8.6): the oracle quality values are unchanged and equal the exact LP optimum on all 900 streams (900/900 feasible, 0 infeasible). The previously printed `B/b` (`1.000` SPROUT / `0.822` RouterBench) was not a measured optimal spend: the legacy code returned `cost = target_b` when the budget binds, and the argmax-quality cost when it does not. The values shown are the measured mean minimum-cost optimal spend (max `1.000`). Headroom: exact LP − PD-Base = `+18.67 pp` (SPROUT) / `+21.12 pp` (RouterBench); TrueC-PD − PD-Base = `+1.41` / `+0.45 pp`.*")
k="**Keywords:** Multi-LLM Routing"
R(k,"**Correction notice (2026-12-09).** Several claims in this dissertation have been scoped or withdrawn after review. See §7.8, which takes precedence. (i) The `+1.64 pp` BiCaR-Shared gain over EWMA-PM is a single held-out-domain cell (RouterBench Ridge, MBPP); across the 4 matched-spend Pareto scenarios the mean is `−0.25 pp`. (ii) Stationary-cost equivalence is not established: TOST at `±0.25`/`±0.30 pp` gives p = `0.101`/`0.056` (held-out) and `0.260`/`0.206` (in-distribution). (iii) The held-out tariff-shift mean of `+2.13 pp` is driven by one domain (`kandk`, `+33.4 pp`); the median is `−0.11 pp`, and the mean without it is `−0.28 pp`. (iv) Re-runs are by the same author and pipeline (not independent or bit-for-bit across environments), and later-acquired data are not blind. (v) The X5v2 hard stop is a hindsight-admission diagnostic; a deployable ex-ante cap is reported. (vi) The offline-LP oracle `B/b` column is corrected.\n\n"+k)
p.write_text(s); print('ok')
