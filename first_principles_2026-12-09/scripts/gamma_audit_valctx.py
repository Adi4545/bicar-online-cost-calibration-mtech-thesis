"""Rebuild the BiCaR context features for the id_val split (not stored in the fold cache).
Featurizer is refit on id_train exactly as fp_common.get_fold does; reproduction is verified by
checking that the re-derived id_test context equals the cached Xctx_id bit-for-bit (allclose)."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from fp_common import *
OUT = RES / "gamma_audit" / "val_ctx"
for ds_name, dom in ALL_FOLDS:
    f = OUT / f"{ds_name}__{dom}.npy"
    if f.exists():
        continue
    fold = get_fold(ds_name, dom)
    ds = dataset(ds_name)
    sp = make_lodo_splits(ds, ood_domain=dom, seed=101, train_frac=0.60, val_frac=0.20)
    feat = PromptFeaturizer(max_features=10000, svd_dim=48, ctx_svd_dim=8, ngram_range=(1, 2), random_state=101)
    feat.fit_transform_all(ds.prompts[sp["id_train"]])
    xid = feat.transform_all(ds.prompts[sp["id_test"]])["bicar_ctx"]
    xva = feat.transform_all(ds.prompts[sp["id_val"]])["bicar_ctx"]
    ok = np.allclose(xid, fold["Xctx_id"], atol=1e-9) and len(xva) == len(fold["C_va"])
    print(ds_name, dom, "id_test ctx reproduced:", ok, "max|diff|=%.2e" % np.abs(xid - fold["Xctx_id"]).max(), "n_val", len(xva), flush=True)
    assert ok
    np.save(f, xva)
