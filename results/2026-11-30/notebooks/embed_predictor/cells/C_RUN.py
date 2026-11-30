# Cell RUN: LODO runs. ET100_ref + BGE/E5 heads, three policies, resume-safe.
import pandas as pd, json as _json
BFS = [0.10, 0.20, 0.35, 0.50, 0.70]
ETA_GRID = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
CURVES = RESULTS_DIR / "bpr_embed_curves.csv"
DONE = RESULTS_DIR / "bpr_embed_done.jsonl"
FOLDDIAG = RESULTS_DIR / "bpr_embed_fold_diag.csv"
COLS = ["family", "scenario", "dataset", "seed", "bf", "policy", "eta", "predictor",
        "mean_quality_pp", "mean_cost", "budget_ratio", "overrun_gt_105", "budget", "split_seed", "n_eval"]
REF_PREDS = ("ET100_ref",)
CHALLENGER_PREDS = tuple(ALL_CHALLENGER_HEADS)
POLICIES_FOR = ("None@tuned", "None@0.08", "LogRatio@0.08")
SMOKE_DOMAINS = globals().get("SMOKE_DOMAINS", None)      # leave None; a local CPU smoke test may set a small list

def family_of(pred: str) -> str:
    if pred in REF_PREDS:
        return "reference"
    if pred.startswith("BGE"):
        return "bge"
    if pred.startswith("E5"):
        return "e5"
    return "other"

def safe_split(labels, test_size, seed):
    vc = pd.Series(labels).value_counts()
    if int(vc.min()) >= 2 and len(labels) * test_size >= len(vc):
        return next(StratifiedShuffleSplit(1, test_size=test_size, random_state=seed).split(np.zeros(len(labels)), labels))
    perm = np.random.default_rng(seed).permutation(len(labels))
    nv = max(1, int(round(test_size * len(labels))))
    return perm[nv:], perm[:nv]

def ex_ante_grid(ch_sz):
    cmin = float(np.mean(np.min(ch_sz, axis=1))); cmax = float(np.mean(np.max(ch_sz, axis=1)))
    return {bf: cmin + bf * (cmax - cmin) for bf in BFS}

def split_seed(dom: str) -> int:
    return 707 + zlib.crc32(dom.encode("utf-8")) % 1000

def tune_eta(cal, qv, chv, ctv, qtv, b_map, edges):
    """Same rule as the FINAL / combined notebooks: best mean quality among etas with mean budget ratio <= 1.05."""
    cands = []
    for eta in ETA_GRID:
        rs = [route_bpr(qv, chv, ctv, qtv, b, eta, cal, edges) for b in b_map.values()]
        cands.append((eta, float(np.mean([r["mean_quality"] for r in rs])), float(np.mean([r["budget_ratio"] for r in rs]))))
    feas = [c for c in cands if c[2] <= 1.05]
    return float(max(feas, key=lambda c: c[1])[0] if feas else min(cands, key=lambda c: c[2])[0])

def _fsync_append(path, text):
    with open(path, "a", encoding="utf-8") as f:
        f.write(text); f.flush(); os.fsync(f.fileno())

def load_done_and_repair():
    done = set()
    if DONE.exists():
        for line in DONE.read_text(encoding="utf-8").splitlines():
            try:
                s, d = _json.loads(line); done.add((int(s), str(d)))
            except Exception:
                pass
    if CURVES.exists():
        try:
            old = pd.read_csv(CURVES, on_bad_lines="skip", dtype={"dataset": str})
            for c_ in ("seed", "bf", "mean_quality_pp", "mean_cost", "budget_ratio"):
                old[c_] = pd.to_numeric(old[c_], errors="coerce")
            old = old.dropna(subset=["seed", "bf", "mean_quality_pp", "mean_cost", "budget_ratio"])
            keep = old[[(int(s), str(d)) in done for s, d in zip(old["seed"], old["dataset"])]]
        except Exception as e:
            print("curves file unreadable, starting over:", e); CURVES.rename(CURVES.with_suffix(".corrupt.csv"))
            DONE.unlink(missing_ok=True); return set()
        done = done & set(zip(keep["seed"].astype(int), keep["dataset"].astype(str)))
        tmp = CURVES.with_suffix(".tmp"); keep.to_csv(tmp, index=False); os.replace(tmp, CURVES)
        _tmpd = DONE.with_suffix(".tmp"); _tmpd.write_text("".join(_json.dumps([s, d]) + "\n" for s, d in sorted(done))); os.replace(_tmpd, DONE)
        print(f"resume check: kept {len(keep)} rows of {len(done)} finished folds")
    else:
        done = set(); DONE.unlink(missing_ok=True)
    return done

def write_fold(rows, seed, dom):
    df_ = pd.DataFrame(rows, columns=COLS)
    _fsync_append(CURVES, df_.to_csv(index=False, header=not CURVES.exists() or CURVES.stat().st_size == 0))
    _fsync_append(DONE, _json.dumps([int(seed), str(dom)]) + "\n")

Qx = xrb_df[[f"score__{m}" for m in xrb_models]].to_numpy(float)
Cx = xrb_df[[f"cost__{m}" for m in xrb_models]].to_numpy(float)
doms = xrb_df["domain"].to_numpy()
prompts_x = xrb_df["prompt"].tolist()
done = load_done_and_repair()
if done:
    print(f"resuming: {len(done)} (seed, domain) folds already complete in {CURVES.name}")
ALL_DOMS = sorted(pd.unique(doms)) if SMOKE_DOMAINS is None else list(SMOKE_DOMAINS)
FOLDS_RUN_THIS_SESSION = 0

for seed in TRAIN_SEEDS:
    for hold_dom in ALL_DOMS:
        if (seed, str(hold_dom)) in done:
            continue
        t0 = time.perf_counter()
        set_all_seeds(seed)
        te_dom = np.where(doms == hold_dom)[0]
        rest = np.where(doms != hold_dom)[0]
        tr_r, va_r = safe_split(doms[rest], 0.20, SPLIT_SEED)
        tr, va = rest[tr_r], rest[va_r]
        sseed = split_seed(str(hold_dom))
        te_perm = te_dom[np.random.default_rng(sseed).permutation(len(te_dom))]
        ksz = max(40, int(round(0.20 * len(te_perm))))
        sz, ev = te_perm[:ksz], te_perm[ksz:]
        vw = build_split_views(prompts_x, xrb_embs[BEST_BACKBONE], xrb_lex, tr, va, [ev, sz], svd_dim=32, pca_dim=32)
        c_va, [c_ev, c_sz], cdiag = fit_val_selected_cost(vw, Cx, tr, va, [ev, sz])
        et_ref = fit_et100_ref(vw["tf_tr"], Qx[tr], vw["tf_va"], vw["te_tf"][0], seed)
        _raw_et = _clip01(ExtraTreesRegressor(n_jobs=-1, random_state=seed, **ET100_CFG).fit(vw["tf_tr"], Qx[tr]).predict(vw["te_tf"][0]))
        et_parity = bool(np.allclose(et_ref[1], _raw_et, atol=1e-12))
        chal = fit_challenger_heads(xrb_challenger_embs, vw["tf_tr"], vw["tf_va"], vw["te_tf"][0], Qx[tr], tr, va, ev, seed)
        cost_r2 = {f"{tag}_cost_val_r2": emb_cost_val_r2(emb[tr], emb[va], Cx[tr], Cx[va])
                   for tag, emb in xrb_challenger_embs.items()}
        qhats = {"ET100_ref": et_ref, **chal}
        cm_tr = np.mean(Cx[tr], axis=0)
        edges = [(i, j) for i in range(len(xrb_models)) for j in range(len(xrb_models))
                 if i != j and 0.9 <= cm_tr[i] / max(cm_tr[j], 1e-12) <= 1.1]
        b_va, b_ev = ex_ante_grid(c_va), ex_ante_grid(c_sz)
        ct_va = Cx[va]
        eta_none = {p: tune_eta("none", qv, c_va, ct_va, Qx[va], b_va, edges) for p, (qv, _) in qhats.items()}
        rows = []
        scen = [("XRB_LODO_Stationary", Cx[ev])] + real_replay_scenarios("xrb", "XRB_LODO", hold_dom, xrb_df, xrb_models, ev, Cx[ev])
        for sc, ct_ev in scen:
            for bf, b in b_ev.items():
                for pred, (qv, qe) in qhats.items():
                    pols = (("None@tuned", "none", eta_none[pred]),
                            ("None@0.08", "none", ETA_FAST),
                            ("LogRatio@0.08", "logratio", ETA_FAST))
                    for label, cal, eta in pols:
                        r = route_bpr(qe, c_ev, ct_ev, Qx[ev], b, eta, cal, edges, bscale_c=c_ev)
                        rows.append([family_of(pred), sc, str(hold_dom), seed, bf, label, eta, pred,
                                     r["mean_quality"] * 100.0, r["mean_cost"], r["budget_ratio"],
                                     int(r["overrun_gt_105"]), b, sseed, len(ev)])
        _fsync_append(FOLDDIAG, pd.DataFrame([{
            "seed": seed, "dataset": str(hold_dom),
            **{f"eta_none_{p}": eta_none[p] for p in qhats},
            "et100_ref_matches_raw_TFIDF_ET": et_parity,
            **cost_r2, **cdiag
        }]).to_csv(index=False, header=not FOLDDIAG.exists()))
        write_fold(rows, seed, hold_dom)
        FOLDS_RUN_THIS_SESSION += 1
        print(f"seed {seed} {hold_dom:<14} eta ET/BGE+TF/E5+TF={eta_none['ET100_ref']}/{eta_none['BGE+TF+ET100']}/{eta_none['E5+TF+ET100']}  "
              f"ET100==raw TFIDF+ET: {et_parity}  BGE/E5 cost R2={cost_r2['BGE_cost_val_r2']:+.2f}/{cost_r2['E5_cost_val_r2']:+.2f}  "
              f"({time.perf_counter() - t0:.0f}s)")

if "REPLAY_STATS" in globals() and REPLAY_STATS:
    pd.DataFrame(REPLAY_STATS).drop_duplicates(["scenario", "dataset"]).to_csv(RESULTS_DIR / "bpr_embed_replay_shift_stats.csv", index=False)
print("done:", CURVES)
