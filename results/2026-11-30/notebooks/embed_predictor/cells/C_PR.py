# Cell PR: write preregistration.json and its sha256 BEFORE any fold is scored.
PROTOCOL = {
    "title": "BGE-small and E5-small quality-predictor challenger (concatenated with TF-IDF+lexical, ET100 head)",
    "mode": MODE,
    "quick_is_not_a_result": True,
    "encoders": {
        "BGE": {"model_id": "BAAI/bge-small-en-v1.5", "prefix": None},
        "E5":  {"model_id": "intfloat/e5-small-v2", "prefix": "query: "},
    },
    "primary_heads": list(PRIMARY_HEADS),
    "secondary_heads": list(SECONDARY_HEADS),
    "reference": "ET100_ref",
    "et100_cfg": dict(ET100_CFG),
    "primary_contrasts": [
        {"challenger": "BGE+TF+ET100", "reference": "ET100_ref", "policy": "None@tuned"},
        {"challenger": "E5+TF+ET100",  "reference": "ET100_ref", "policy": "None@tuned"},
    ],
    "pass_rule": (
        "Seed is the unit of replication. Interval: 5-seed Student-t 95% CI of matched-spend quality "
        "difference (challenger minus ET100_ref) in percentage points, same t-interval as the MiniLM notebook. "
        "A raw CI pass requires the lower bound to be strictly greater than 0. Multiplicity: Holm-Bonferroni "
        "on the two two-sided t-test p-values, alpha=0.05. A model PASSES only if the mean is positive AND "
        "the Holm-adjusted two-sided p-value is < 0.05. QUICK (one seed) is not a result. Secondary contrasts "
        "(embedding-only heads, other policies) use the MiniLM interval rule and are not Holm-corrected."
    ),
    "holm": "Holm-Bonferroni on the two two-sided t-test p-values, alpha=0.05",
    "train_seeds": list(TRAIN_SEEDS),
    "split_seed": SPLIT_SEED,
    "split_seed_rule": "707 + zlib.crc32(domain) % 1000",
    "policies": ["None@tuned", "None@0.08", "LogRatio@0.08"],
    "budget_fractions": [0.10, 0.20, 0.35, 0.50, 0.70],
    "scenarios": [
        "XRB_LODO_Stationary",
        "XRB_LODO_RealReplay_W1",
        "XRB_LODO_RealReplay_W2",
        "XRB_LODO_RealReplay_W3",
    ],
    "folds": "13-domain leave-one-domain-out on xRouteBench-Generic",
    "cost_predictor": (
        "Existing val-selected shrunk log-cost Ridge on MPNet+lexical+TF views; shared across every quality head; "
        "not a new cost model. Per-encoder Ridge val R^2 is diagnostic only and is not used for routing."
    ),
    "scoring": "matched-spend common_interval_dq; seed is the unit",
    "data": "xRouteBench-Generic, pinned revision ea4b6e1b29d9a734f55f0a637baf326bad6aa681",
}
_body = _json.dumps(PROTOCOL, sort_keys=True, indent=2) + "\n"
_pr = RESULTS_DIR / "preregistration.json"
if _pr.exists() and _pr.read_text(encoding="utf-8") != _body:
    raise RuntimeError("preregistration.json already exists and differs from the current protocol. "
                       "Do not change MODE or the pass rule mid-run. Delete results and start a fresh folder if you meant to.")
_pr.write_text(_body, encoding="utf-8")
PREREG_SHA = hashlib.sha256(_pr.read_bytes()).hexdigest()
(RESULTS_DIR / "preregistration.sha256").write_text(PREREG_SHA + "\n", encoding="utf-8")
print("preregistration written:", _pr)
print("preregistration sha256:", PREREG_SHA)
print("PRIMARY contrasts:", PROTOCOL["primary_contrasts"])
print("PASS rule:", PROTOCOL["pass_rule"])
print("MODE=", MODE, "— a QUICK run cannot pass and is not a result." if QUICK else "— MAIN, 5 seeds.")
