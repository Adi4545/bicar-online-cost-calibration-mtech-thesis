# Footer (this notebook only). Functions above are verbatim. We encode only
# BEST_BACKBONE=MPNet, for the existing val-selected cost predictor, and never write a
# partial dict over the full 3-backbone cache file that the combined notebook uses.
# BGE-small and E5-small are encoded in the next cell, with E5's required prefix.
dars_lex = {ds: extract_lexical(df["prompt"].tolist()) for ds, (df, _) in dars_data.items()}
xrb_lex = extract_lexical(xrb_df["prompt"].tolist())

def load_or_encode_named(prompts, tag: str, names):
    """Load named backbones from the combined notebook's cache if present; otherwise encode only those names
    and write them to a *separate* file (never overwrite the full 3-backbone pickle)."""
    import pickle
    _cd = Path.cwd() / "omega_model_search" / "emb_cache"
    _cd.mkdir(parents=True, exist_ok=True)
    _full = _cd / (re.sub(r"[^A-Za-z0-9]+", "_", tag) + ".pkl")
    got = {}
    if _full.exists():
        try:
            cached = pickle.load(open(_full, "rb"))
            for n in names:
                if n in cached:
                    got[n] = cached[n]
            if got:
                print(f"Loaded cached {list(got)} from {_full.name}")
        except Exception as _e:
            print("full embedding cache unreadable, will encode:", _e)
    missing = [n for n in names if n not in got]
    if missing:
        t0 = time.perf_counter()
        for name in missing:
            mid = BACKBONES[name]
            _one = _cd / (re.sub(r"[^A-Za-z0-9]+", "_", f"{tag}_{name}") + ".pkl")
            if _one.exists():
                got[name] = pickle.load(open(_one, "rb")); print(f"Loaded cached {name} from {_one.name}"); continue
            enc = SentenceTransformer(mid, device=DEVICE, model_kwargs={"torch_dtype": torch.float16} if DEVICE == "cuda" else None)
            emb = np.asarray(enc.encode(prompts, batch_size=128, normalize_embeddings=True, show_progress_bar=True), dtype=np.float32)
            emb = normalize(emb).astype(np.float32)
            del enc
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            pickle.dump(emb, open(_one, "wb"))
            got[name] = emb
            print(f"Encoded {name} for {tag} ({len(prompts)} prompts) in {time.perf_counter() - t0:.1f}s")
    return got

xrb_embs = load_or_encode_named(xrb_df["prompt"].tolist(), "xRouteBench-Generic", [BEST_BACKBONE])
assert BEST_BACKBONE in xrb_embs and len(xrb_embs[BEST_BACKBONE]) == len(xrb_df), "MPNet embeddings missing or wrong length"
print("encoder ready:", {k: v.shape for k, v in xrb_embs.items()}, "lex", xrb_lex.shape)
