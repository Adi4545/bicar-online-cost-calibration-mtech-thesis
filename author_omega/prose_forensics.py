#!/usr/bin/env python3
"""Deterministic Quantitative & Qualitative Writing Forensics Tool (PROJECT OMEGA AUTHOR ∞ — Section 20).

Measures objective prose, clarity, structure, jargon, cliché, abbreviation, numerical,
and reference diagnostics on any Markdown or LaTeX manuscript (zero AI-detector chasing).
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

AI_CLICHES = [
    "in the rapidly evolving", "delve into", "delves into", "paves the way", "pave the way",
    "groundbreaking", "seamlessly", "seamless", "transformative", "multifaceted",
    "paradigm shift", "robust and innovative", "cutting-edge", "a testament to",
    "unprecedented", "revolutionary", "crucially,", "notably,", "importantly,",
    "furthermore,", "moreover,", "interestingly,", "remarkably,", "decisively",
    "starkly", "extraordinarily", "catastrophic", "catastrophically", "illuminate",
    "illuminating", "landscape of", "underscore", "underscores", "pivotal", "tapestry",
    "holistic", "leverage", "leverages", "leveraging", "facilitate", "facilitates",
    "myriad", "plethora", "beacon", "cornerstone", "linchpin", "unleash",
]

INTERNAL_LEAKS = [
    "Rescue v3.0", "rescue_v3", "Option C/E", "1.0_FROZEN", "protocol_version",
    "H5_NEGATIVE_BOUNDARY", "P1_Prospective_FB_Mixed", "H2H_Complexity_Gate",
    "M_Mechanism_MAE", "TierB_Holdouts", "R1b_Retrospective", "War Room",
    "analyze_rescue_results.py", "run_rescue_experiments.py", "Stage F",
]

PASSIVE_RE = re.compile(r"\b(?:is|are|was|were|be|been|being)\s+[a-z]+(?:ed|en)\b", re.I)
NOMINAL_RE = re.compile(r"\b[a-z]{5,}(?:tion|sion|ment|ness|ity|ance|ence)\b", re.I)


def count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def strip_markdown_to_prose(md: str) -> str:
    lines = []
    in_code = False
    in_math = False
    for ln in md.splitlines():
        s = ln.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if s == "$$":
            in_math = not in_math
            continue
        if in_math:
            continue
        if s.startswith(("#", "|", "![", "---", "***")):
            continue
        if s.startswith("*Figure ") or s.startswith("*Table "):
            continue
        # Remove inline math, code spans, markdown formatting, links
        s = re.sub(r"\$\$.*?\$\$", " EQUATION ", s)
        s = re.sub(r"(?<!\\)\$[^$]+?(?<!\\)\$", " X ", s)
        s = re.sub(r"`[^`]+`", " CODE ", s)
        s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
        s = re.sub(r"[*_>#]", "", s)
        if s.strip():
            lines.append(s.strip())
    return "\n".join(lines)


def analyze_manuscript(md_path: Path, tex_path: Path | None = None) -> Dict[str, object]:
    raw_md = md_path.read_text(encoding="utf-8")
    prose = strip_markdown_to_prose(raw_md)
    # Split into sentences cleanly (avoiding e.g., i.e., Fig., vs., et al., decimal numbers)
    cleaned = re.sub(r"\b(e\.g|i\.e|vs|Fig|Tab|Eq|Sec|Prop|Obs|Thm|al|Dr|Mr|Ms)\.", r"\1<DOT>", prose)
    cleaned = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", cleaned)
    sents = [s.replace("<DOT>", ".").strip() for s in re.split(r"(?<=[.!?])\s+|\n+", cleaned) if len(s.strip()) > 12]

    sent_lens = []
    words_all = []
    complex_words = 0
    syllables_total = 0
    passive_sents = 0
    nominal_count = 0

    for s in sents:
        ws = re.findall(r"[A-Za-z][A-Za-z'-]*", s)
        if len(ws) < 3:
            continue
        sent_lens.append(len(ws))
        words_all.extend([w.lower() for w in ws])
        if PASSIVE_RE.search(s):
            passive_sents += 1
        nominal_count += len(NOMINAL_RE.findall(s))
        for w in ws:
            syl = count_syllables(w)
            syllables_total += syl
            if syl >= 3 and w.lower() not in ("equation", "code"):
                complex_words += 1

    n_sent = max(1, len(sent_lens))
    n_words = max(1, len(words_all))
    mean_len = sum(sent_lens) / n_sent
    sd_len = math.sqrt(sum((x - mean_len) ** 2 for x in sent_lens) / n_sent)
    sorted_lens = sorted(sent_lens)
    p50 = sorted_lens[int(0.50 * (n_sent - 1))]
    p90 = sorted_lens[int(0.90 * (n_sent - 1))]
    max_len = max(sent_lens) if sent_lens else 0
    pct_over_35 = 100.0 * sum(1 for x in sent_lens if x > 35) / n_sent
    pct_over_45 = 100.0 * sum(1 for x in sent_lens if x > 45) / n_sent

    fre = 206.835 - 1.015 * (n_words / n_sent) - 84.6 * (syllables_total / n_words)
    fkgl = 0.39 * (n_words / n_sent) + 11.8 * (syllables_total / n_words) - 15.59
    fog = 0.4 * ((n_words / n_sent) + 100.0 * (complex_words / n_words))

    lower_md = raw_md.lower()
    cliche_hits = {c: lower_md.count(c) for c in AI_CLICHES if lower_md.count(c) > 0}
    leak_hits = {l: raw_md.count(l) for l in INTERNAL_LEAKS if raw_md.count(l) > 0}

    # Repeated 4-grams in prose
    ngrams = Counter(tuple(words_all[i : i + 4]) for i in range(max(0, len(words_all) - 3)))
    top_4grams = [(" ".join(k), v) for k, v in ngrams.most_common(20) if v >= 3 and "x" not in k and "code" not in k][:10]

    # Abbreviation consistency audit (e.g. FB ambiguity!)
    abbrevs = Counter(re.findall(r"\b[A-Z]{2,6}\b", raw_md))
    ambig_fb = {
        "FB_as_fallback_hits": len(re.findall(r"FB%|FB\s+\d", raw_md)),
        "FB_as_FusionBench_hits": len(re.findall(r"\bFB\s+(?:Ridge|HistGBR|HGB|shocks|LODO|mixed|pooled)", raw_md)),
    }

    # Figure and table reference audit
    figs_embedded = sorted(set(re.findall(r"fig(\d+)_", raw_md)))
    figs_mentioned = sorted(set(re.findall(r"Figure\s+(\d+)", raw_md)))
    tabs_mentioned = sorted(set(re.findall(r"Table\s+(\d+)", raw_md)))

    out = {
        "file": str(md_path.name),
        "raw_total_words": len(re.findall(r"\S+", raw_md)),
        "prose_words": n_words,
        "prose_sentences": n_sent,
        "sentence_length": {
            "mean": round(mean_len, 2),
            "sd": round(sd_len, 2),
            "median": p50,
            "p90": p90,
            "max": max_len,
            "pct_gt_35_words": round(pct_over_35, 1),
            "pct_gt_45_words": round(pct_over_45, 1),
        },
        "readability_diagnostics": {
            "flesch_reading_ease": round(fre, 1),
            "flesch_kincaid_grade": round(fkgl, 1),
            "gunning_fog": round(fog, 1),
            "passive_sentence_pct": round(100.0 * passive_sents / n_sent, 1),
            "nominalization_per_100_words": round(100.0 * nominal_count / n_words, 2),
        },
        "ai_cliche_total_hits": sum(cliche_hits.values()),
        "ai_cliche_breakdown": cliche_hits,
        "internal_project_jargon_leaks_total": sum(leak_hits.values()),
        "internal_project_jargon_leaks": leak_hits,
        "abbreviation_ambiguity_FB": ambig_fb,
        "top_abbreviations": abbrevs.most_common(15),
        "repeated_4grams_ge3": top_4grams,
        "figures_embedded": figs_embedded,
        "figures_mentioned": figs_mentioned,
        "tables_mentioned": tabs_mentioned,
    }

    if tex_path and tex_path.exists():
        tex = tex_path.read_text(encoding="utf-8")
        out["tex_checks"] = {
            "lines": len(tex.splitlines()),
            "backticks": tex.count("`"),
            "cliche_hits": sum(tex.lower().count(c) for c in AI_CLICHES),
            "internal_leaks": {l: tex.count(l) for l in INTERNAL_LEAKS if tex.count(l) > 0},
        }
    return out


if __name__ == "__main__":
    md = Path(sys.argv[1])
    tex = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    res = analyze_manuscript(md, tex)
    print(json.dumps(res, indent=2))
