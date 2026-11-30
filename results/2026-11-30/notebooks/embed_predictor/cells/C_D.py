# Cell D: determinism settings (run before anything imports torch)
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# MODE: "MAIN" = 5 seeds (the result). "QUICK" = 1 seed, not a result (no t-interval).
MODE = os.environ.get("BICAR_EMBED_MODE", "MAIN")
if MODE in ("DEBUG", "SMOKE"):
    MODE = "QUICK"
assert MODE in ("QUICK", "MAIN"), f"MODE must be QUICK or MAIN, got {MODE}"
QUICK = MODE == "QUICK"
TRAIN_SEEDS = [707] if QUICK else [707, 808, 909, 1010, 1111]
SPLIT_SEED = 707                                # train/val split, fixed across training seeds
ETA_FAST = 0.08                                 # the "ADP-HT" alpha in omega85_colab_FINAL
BEST_BACKBONE = "MPNet"                         # used only for the existing val-selected cost predictor
print("=" * 78)
print("RUNTIME ESTIMATE (not a measurement)")
print("  MAIN: 5 seeds x 13 domains = 65 folds. About 30-60 min on a T4, 50-90 min on CPU.")
print("    Encodes (first time, then cached): MPNet (cost views) + bge-small + e5-small,")
print("    ~5-15 min GPU or ~20-45 min CPU, plus model download.")
print("    Then ~10-25 s/fold (five ExtraTrees-100 heads + routing; no ValStacked suite).")
print("  QUICK=1 seed, 13 folds: about 10-20 min on a T4, 20-40 min on CPU after encodes.")
print("  QUICK / one-seed output is NOT A RESULT.")
print("  MODE is", MODE, "| QUICK is", QUICK, "| TRAIN_SEEDS =", TRAIN_SEEDS)
print("=" * 78)
