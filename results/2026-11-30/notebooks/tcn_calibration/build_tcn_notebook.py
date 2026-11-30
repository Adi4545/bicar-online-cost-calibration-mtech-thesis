# Builds tcn_calibration.ipynb by REUSING cells from the LSTM-vs-EWMA builders.
# Those files and their notebooks/results are only read; nothing in lstm_calibration/ is rewritten.
from pathlib import Path
import os
import nbformat as nbf

LSTM_DIR = Path(__file__).resolve().parent.parent / "lstm_calibration"
assert (LSTM_DIR / "build_notebook.py").is_file(), LSTM_DIR

def load_cells(path, outname):
    src = Path(path).read_text()
    tag = f'nbf.write(nb, "{outname}")'
    assert tag in src, tag
    src = src.replace(tag, "pass")
    real_write = nbf.write
    nbf.write = lambda *a, **k: None          # belt and suspenders: never rewrite sibling notebooks
    ns, old = {}, os.getcwd()
    try:
        os.chdir(Path(path).parent)
        exec(src, ns)
    finally:
        os.chdir(old)
        nbf.write = real_write
    return [c.source for c in ns["cells"]]

OLD = load_cells(LSTM_DIR / "build_notebook.py", "lstm_vs_ewma_calibration.ipynb")
UNS = load_cells(LSTM_DIR / "build_unseen_shock_notebook.py", "lstm_unseen_shock_test.ipynb")

def find(cells, prefix):
    h = [s for s in cells if s.startswith(prefix)]
    assert len(h) == 1, (prefix, len(h))
    return h[0]

cfg = find(OLD, "import os, sys, time, json")
cfg = cfg.replace('f"/content/lstm_results_{MODE}"', 'f"/content/tcn_results_{MODE}"')
assert "tcn_results" in cfg
cfg = cfg.replace(
    'MODE = os.environ.get("LSTM_MODE", "MAIN")          # DEBUG | PRELIM | MAIN | FULL\n'
    'SIZES = {"DEBUG": 10_000, "PRELIM": 100_000, "MAIN": 1_000_000, "FULL": None}',
    'MODE = os.environ.get("TCN_MODE", os.environ.get("LSTM_MODE", "MAIN"))  # QUICK | PRELIM | MAIN | FULL\n'
    'if MODE == "DEBUG":\n'
    '    MODE = "QUICK"   # alias used by the earlier LSTM notebooks\n'
    'SIZES = {"QUICK": 10_000, "PRELIM": 100_000, "MAIN": 1_000_000, "FULL": None}',
)
cfg = cfg.replace("DEBUG = MODE == \"DEBUG\"", "DEBUG = MODE in (\"QUICK\", \"DEBUG\")")
cfg = cfg.replace(
    'DATA_DIR = os.environ.get("LSTM_DATA_DIR", "/content/burstgpt")\n'
    'OUT_DIR  = os.environ.get("LSTM_OUT_DIR",  f"/content/tcn_results_{MODE}")',
    'DATA_DIR = os.environ.get("TCN_DATA_DIR", os.environ.get("LSTM_DATA_DIR", "/content/burstgpt"))\n'
    'OUT_DIR  = os.environ.get("TCN_OUT_DIR", os.environ.get("LSTM_OUT_DIR", f"/content/tcn_results_{MODE}"))',
)
assert "QUICK" in cfg and "tcn_results" in cfg and "TCN_OUT_DIR" in cfg

load_c = find(OLD, "import urllib.request")
arrays_c = find(OLD, "# ----- arrays, chronological split")
stat_c = find(OLD, "@njit(cache=True)\ndef run_last")
nn_defs = find(OLD, "def hist_features(logr):").split("GRID_LOG, MODELS_NN = [], {}")[0]
zip_c = find(OLD, "# Bundle results")
data_md = find(OLD, "## 2. Dataset Investigator")
math_md = find(OLD, "## 3. Mathematics Specialist")
aug_md = find(UNS, "## 1. The training augmentation")
aug_c = find(UNS, "AUG_SPEC = dict(")
uns_scen = find(UNS, "P_REV = max(1")
for frag in [
    "uniform_(math.log(0.25), math.log(10.0)) * hit",
    "j0 = torch.randint(0, L + 1, (B_,), device=DEV)",
    "hit = torch.rand(B_, device=DEV) < 0.5",
    "step = (torch.arange(L, device=DEV)[None, :] >= j0[:, None]).float()",
    "y = y + ls",
]:
    assert frag in nn_defs, frag

cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r'''
# TCN vs EWMA (and a fixed LSTM) for online LLM cost calibration (BurstGPT replay)

Follow-up to `lstm_vs_ewma_calibration.ipynb`. That run found a small LSTM beat simple calibrators when prices were stable, then failed on unseen price jumps. This notebook asks the same question of a **small temporal convolutional network (TCN)** — a causal dilated convolution over the same per-model history — and compares it to EWMA on the same data, splits and labelled shocks.

**Kept exactly as before:** BurstGPT token counts and timestamps (CC-BY-4.0); **ESTIMATED** costs = tokens × 2023 OpenAI public list prices (not invoices); ratio $r=$ actual/predicted; chronological 70/15/15 split; predict-then-reveal; synthetic test-period multipliers (B: 2×/4×/8×, C: 1→4× drift, U1–U9); the same shock-augmentation (prob 0.5, one step, multiplier log-uniform on [0.25×, 10×]). The LSTM baseline uses the previously chosen config, frozen: `hidden=16, L=50, lr=0.001, head=direct`. There is no tuning on test.

The roles are sections of this one notebook, run one after another. There are no paid API calls.

**Run:** Colab → Runtime → **T4 GPU** → set `MODE` (`QUICK` 10k rows, `PRELIM` 100k, `MAIN` 1M, `FULL` ≈5.19M) → Run all. Nothing to upload. A results zip is saved at the end.
''')

code(cfg + r'''

# ---- TCN-notebook config ----
FIXED_LSTM_CFG = dict(cell="LSTM", hidden=16, L=50, lr=0.001, head="direct")  # from the earlier MAIN run; not re-tuned
REVERT_CYCLES = 3
TCN_KERNEL = 3
TCN_HEAD = "direct"   # same head as the fixed LSTM; not part of the TCN grid
if DEBUG:             # tiny grid for QUICK / smoke tests only
    TCN_GRID_CHANNELS, TCN_GRID_SEQ, TCN_GRID_LR = [16], [20], [1e-3]
else:
    TCN_GRID_CHANNELS, TCN_GRID_SEQ, TCN_GRID_LR = [16, 32], [20, 50], [1e-3, 1e-4]
''')

md(r'''
## 1. Pre-registered question and pass rule (written before any test numbers)

**H1 (to be disproved if possible):** a small causal TCN, selected on stable validation only, predicts each request's ESTIMATED cost more accurately than EWMA when prices are stable, and is not significantly worse than EWMA after price shocks.

**Reference:** EWMA with $\alpha$ tuned on stable validation. The official learned method is **TCN** (the validation-selected config, trained without shock augmentation). `TCN-shockAug` is a labelled variant, reported but not used to decide the verdict.

**Pass rule** (also written to `preregistration.json` after validation selection and **before** the test loop):

- **(a) Stable.** On `S0_stable` (the whole test period), TCN cost-MAE is lower than EWMA **and** the 95% paired block-bootstrap CI of (TCN MAE − EWMA MAE) is entirely below 0.
- **(b) Shocks.** On every shock scenario (`B_shock_2x`, `B_shock_4x`, `B_shock_8x`, `C_drift`, `U1`–`U9`), TCN is **not significantly worse** than EWMA: the 95% CI of (TCN MAE − EWMA MAE) is not entirely above 0 (`ci_lo ≤ 0`). The metric window is `t0…end` for B and U, and the whole test period for C (the drift starts at the start of test).

**PASS** if (a) and (b) both hold, otherwise **FAIL**. If a CI cannot be computed (too few blocks), the comparison is treated as inconclusive and the rule fails. Recovery time is reported and flagged if TCN is more than 2× slower than EWMA on a stepped scenario; it does not decide the verdict.

All tuning (EWMA $\alpha$, moving-average $K$, adaptive-EWMA settings, the TCN grid, early stopping) uses **validation only**. The chosen TCN config is frozen before any test scenario is scored.
''')

md(aug_md.replace("## 1. The training augmentation", "## 1b. The training augmentation", 1))
code(aug_c)
md(data_md.replace("## 2. Dataset Investigator", "## 1c. Dataset Investigator", 1))
code(load_c)
code(arrays_c)

md(r'''
## 2. Test scenarios (test period only; train and validation stay at the list-price level)

`t0` is the middle of the test period, as before. Formulas for B and C are identical to `lstm_vs_ewma_calibration.ipynb`. U1–U9 are identical to `lstm_unseen_shock_test.ipynb`. `B_shock_8x` is the same multiplier path as the earlier `R_step8x_all` (the notebook asserts this).

| id | what happens | metric window |
|---|---|---|
| S0_stable | no change | whole test |
| B_shock_2x / 4x / 8x | step of 2×, 4× or 8× on both models at t0 | t0…end |
| C_drift | linear ramp 1× → 4× across the test period | whole test |
| U1_cut_0.5x, U2_cut_0.25x | step cuts, both models | t0…end |
| U3_jump_16x, U4_cut_0.1x | 16× step / 0.1× cut, both models | t0…end |
| U5_revert_4x | 4× for P requests, back to 1×, repeated `REVERT_CYCLES` times | t0…end |
| U6_gpt4only_4x, U7_chatgptonly_4x | 4× on one model only | t0…end |
| U8_ramp_up_8x, U9_ramp_down_0.25x | linear ramp from t0 to the end | t0…end |
''')

code(uns_scen + r'''

# B 2/4/8x and C drift, formulas identical to lstm_vs_ewma_calibration
_scen_unseen = scen_matrix
def scen_matrix(name):
    if name.startswith("B_shock_"):
        M = np.ones((N, NM)); M[t0:] = float(name.split("_")[-1].rstrip("x")); return M, [t0]
    if name == "C_drift":
        M = np.ones((N, NM)); M[n_va:] = np.linspace(1.0, DRIFT_TO, N - n_va)[:, None]; return M, []
    return _scen_unseen(name)
SCEN = ["S0_stable", "B_shock_2x", "B_shock_4x", "B_shock_8x", "C_drift"] + [s for s in SCEN if s.startswith("U")]
LABEL.update({"S0_stable": "reference", "B_shock_2x": "in-range", "B_shock_4x": "in-range",
              "B_shock_8x": "in-range (=R)", "C_drift": "OUT (ramp)"})
SHOCK_SCEN = [s for s in SCEN if s != "S0_stable"]
def post_slice(s):
    return TE if s in ("S0_stable", "C_drift") else slice(t0, N)
_a, _ = scen_matrix("B_shock_8x"); _b, _ = _scen_unseen("R_step8x_all"); assert np.array_equal(_a, _b)
print("scenarios:", SCEN)
''')

md(math_md.replace("## 3. Mathematics Specialist", "## 2b. Mathematics Specialist", 1) + r'''

- **TCN:** same inputs and heads as the LSTM. A short stack of *causal* 1-d convolutions (padding on the left only, so time $t$ cannot see $t+1,\ldots$) with kernel 3 and dilations $1,2,4,\ldots$ extended until the receptive field covers the history window $L$. The last time step is concatenated with the same pre-request features $x_t$ and passed through the same small MLP head. Causal + a history of strictly earlier rows is what stops future bills leaking into $f_t$.
''')

code(stat_c)

md(r'''
## 3. Models — fixed LSTM, validation-tuned TCN

The LSTM is not re-gridded. It is trained once at `FIXED_LSTM_CFG` and once with the same config plus the recorded shock augmentation. The TCN grid (channels × window × learning rate) is scored on **stable validation cost-MAE only**. The winning config is then trained once more with shock augmentation (same augmentation code as the LSTM). No online fine-tuning on test.
''')

code(nn_defs + r'''
def dilations_for(L, kernel=TCN_KERNEL):
    """Powers of two, at least (1, 2, 4), extended until the receptive field covers L.
    Receptive field of a stack of causal convs with kernel k is 1 + (k-1) * sum(dilations)."""
    dils, d = [], 1
    while True:
        dils.append(d)
        rf = 1 + (kernel - 1) * sum(dils)
        if rf >= L and len(dils) >= 3:
            return dils
        d *= 2
        if len(dils) >= 8:
            return dils

class CausalConv1d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel, dilation):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, dilation=dilation)
    def forward(self, x):
        return self.conv(nn.functional.pad(x, (self.pad, 0)))

class TCNCal(nn.Module):
    def __init__(self, channels, L, head=TCN_HEAD, kernel=TCN_KERNEL):
        super().__init__()
        self.head = head
        self.dilations = dilations_for(L, kernel)
        self.receptive_field = 1 + (kernel - 1) * sum(self.dilations)
        layers, in_ch = [], DH
        for d in self.dilations:
            layers.append(CausalConv1d(in_ch, channels, kernel, d))
            layers.append(nn.ReLU())
            in_ch = channels
        self.tcn = nn.Sequential(*layers)
        self.mlp = nn.Sequential(nn.Linear(channels + DC, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, H, C):
        h = self.tcn(H.transpose(1, 2))[:, :, -1]
        y = self.mlp(torch.cat([h, C], 1)).squeeze(1)
        return torch.exp(y.clamp(-10, 10)) if self.head == "log" else nn.functional.softplus(y) + 1e-4

def train_tcn(channels, L, lr, head=TCN_HEAD, aug=False, log_every=False):
    """Same training loop, loss, early stopping and augmentation as train_one; the model is a TCN."""
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    model = TCNCal(channels, L, head=head).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    tr_rows = np.arange(n_tr)[kpos[:n_tr] >= L]; va_rows = np.arange(n_tr, n_va)
    logr_t = torch.tensor(np.log(r_stable), dtype=torch.float32, device=DEV)
    if DEV.type == "cuda": torch.cuda.reset_peak_memory_stats()
    rss0 = psutil.Process().memory_info().rss if psutil else 0
    best, best_state, bad, t_start, ep_done = np.inf, None, 0, time.time(), 0
    for ep in range(MAX_EPOCHS):
        model.train()
        rows = rng.permutation(tr_rows)
        if TRAIN_CAP: rows = rows[:TRAIN_CAP]
        for i in range(0, len(rows), BATCH):
            b = rows[i:i + BATCH]; bt = torch.as_tensor(b, device=DEV)
            H = gather(HA_t, b, L); C = C_t[bt].clone(); y = logr_t[bt]
            if aug:   # labelled synthetic price-multiplier augmentation
                B_ = len(b); hit = torch.rand(B_, device=DEV) < 0.5
                ls = torch.empty(B_, device=DEV).uniform_(math.log(0.25), math.log(10.0)) * hit
                j0 = torch.randint(0, L + 1, (B_,), device=DEV)
                step = (torch.arange(L, device=DEV)[None, :] >= j0[:, None]).float()
                H = H.clone(); H[:, :, 0] += step * (ls[:, None] / float(H_sd[0])); y = y + ls
            f = model(H, C)
            if head == "log": loss = ((torch.log(f) - y) ** 2).mean()
            else: loss = ((pred0_t[bt] / cbar) * (f - torch.exp(y)).abs()).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        fv, _ = predict(model, HA_t, va_rows, L)
        v = float(np.mean(np.abs(pred0[va_rows] * fv - act0[va_rows]))); ep_done = ep + 1
        if log_every: print(f"   ep{ep} val cost-MAE {v*1e3:.5f}")
        if v < best - 1e-12: best, bad, best_state = v, 0, {k: x.detach().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE: break
    model.load_state_dict(best_state)
    info = dict(cell="TCN", channels=channels, hidden=channels, seq=L, lr=lr, head=head, aug=aug,
                dilations=list(model.dilations), receptive_field=int(model.receptive_field), kernel=TCN_KERNEL,
                val_cost_mae=best, epochs=ep_done, train_sec=round(time.time() - t_start, 1),
                params=sum(p.numel() for p in model.parameters()),
                peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1) if DEV.type == "cuda" else None,
                rss_delta_mb=round(((psutil.Process().memory_info().rss if psutil else 0) - rss0) / 2**20, 1))
    return model, info

GRID_LOG, MODELS_NN = [], {}
def fit(tag, **kw):
    m, info = train_one(**kw); info["tag"] = tag; GRID_LOG.append(info)
    print(f"{tag:14s} {kw}  val cost-MAE(mUSD)={info['val_cost_mae']*1e3:.5f}  ep={info['epochs']}  {info['train_sec']}s  params={info['params']}")
    return m, info
def fit_tcn(tag, channels, L, lr, aug=False):
    m, info = train_tcn(channels, L, lr, head=TCN_HEAD, aug=aug); info["tag"] = tag; GRID_LOG.append(info)
    print(f"{tag:14s} channels={channels} L={L} lr={lr} dilations={info['dilations']} RF={info['receptive_field']}"
          f"  val cost-MAE(mUSD)={info['val_cost_mae']*1e3:.5f}  ep={info['epochs']}  {info['train_sec']}s  params={info['params']}")
    return m, info

MODELS_NN["LSTM"] = fit("LSTM", **FIXED_LSTM_CFG)
MODELS_NN["LSTM-shockAug"] = fit("LSTM-aug", **FIXED_LSTM_CFG, aug=True)

best_t = None
for ch in TCN_GRID_CHANNELS:
    for L_ in TCN_GRID_SEQ:
        for lr in TCN_GRID_LR:
            m, info = fit_tcn("TCN-grid", ch, L_, lr, aug=False)
            if best_t is None or info["val_cost_mae"] < best_t[1]["val_cost_mae"]:
                best_t = (m, info)
MODELS_NN["TCN"] = best_t
c = best_t[1]
MODELS_NN["TCN-shockAug"] = fit_tcn("TCN-aug", c["channels"], c["seq"], c["lr"], aug=True)
for m_, _ in MODELS_NN.values():
    for p in m_.parameters(): p.requires_grad_(False)
pd.DataFrame(GRID_LOG).to_csv(f"{OUT_DIR}/nn_grid_validation.csv", index=False)
print("selected TCN:", {k: c[k] for k in ["channels", "seq", "lr", "head", "dilations", "receptive_field", "params"]})
''')

md(r'''
## 4. Freeze the chosen TCN config (written to disk before any test scenario)

This cell writes `preregistration.json` and `preregistration.txt`. It must run after validation selection and before the test loop. The test cell refuses to start unless this file is present and still matches the in-memory TCN config.
''')

code(r'''
c = MODELS_NN["TCN"][1]
PREREG = dict(
    written_before_test=True,
    official_method="TCN",
    reference="EWMA (alpha tuned on stable validation only)",
    pass_rule=dict(
        a_stable="On S0_stable (whole test period), TCN cost-MAE is lower than EWMA and the 95% paired block-bootstrap CI of (TCN MAE - EWMA MAE) is entirely below 0.",
        b_shocks="On every shock scenario (B_shock_2x/4x/8x, C_drift, U1-U9), TCN is not significantly worse than EWMA: the 95% CI of (TCN MAE - EWMA MAE) is not entirely above 0 (ci_lo <= 0). Metric window: t0..end for B/U, whole test period for C_drift.",
        official="The validation-selected TCN (no shock augmentation) decides the verdict. TCN-shockAug is reported only.",
        ci_missing="If a CI cannot be computed, that comparison is inconclusive and the rule fails.",
    ),
    fixed_lstm_cfg=dict(FIXED_LSTM_CFG),
    tcn_grid=dict(channels=list(TCN_GRID_CHANNELS), window=list(TCN_GRID_SEQ), lr=list(TCN_GRID_LR),
                  head=TCN_HEAD, kernel=TCN_KERNEL, selected_on="stable validation cost-MAE"),
    selected_tcn={k: (c[k] if not isinstance(c[k], (np.floating, np.integer)) else (float(c[k]) if isinstance(c[k], np.floating) else int(c[k])))
                  for k in ["channels", "seq", "lr", "head", "dilations", "receptive_field", "kernel", "val_cost_mae", "params", "epochs"]},
    selected_ewma=STAT_BEST["EWMA"],
    seed=SEED, split=list(SPLIT), mode=MODE, n_rows=int(N),
    price_note=PRICE_NOTE,
    scenarios=list(SCEN),
)
def _jsonable(x):
    if isinstance(x, dict): return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, (np.integer,)): return int(x)
    return x
PREREG = _jsonable(PREREG)
json.dump(PREREG, open(f"{OUT_DIR}/preregistration.json", "w"), indent=1)
lines = [
    "PRE-REGISTRATION (written after validation selection, before test)",
    f"MODE={MODE}  N={N}  seed={SEED}",
    PRICE_NOTE,
    f"Official method: TCN  selected={PREREG['selected_tcn']}",
    f"EWMA (reference) alpha={STAT_BEST['EWMA']}",
    f"LSTM (baseline, not re-tuned): {FIXED_LSTM_CFG}",
    "Pass rule:",
    "  (a) " + PREREG["pass_rule"]["a_stable"],
    "  (b) " + PREREG["pass_rule"]["b_shocks"],
    "  " + PREREG["pass_rule"]["official"],
    "Scenarios: " + ", ".join(SCEN),
]
txt = "\n".join(lines)
open(f"{OUT_DIR}/preregistration.txt", "w").write(txt + "\n")
print(txt)
assert os.path.isfile(f"{OUT_DIR}/preregistration.json")
''')

md(r'''
## 5. Online test replay, metrics, bootstrap CIs, recovery
''')

code(r'''
assert os.path.isfile(f"{OUT_DIR}/preregistration.json"), "run the pre-registration cell before test"
_pre = json.load(open(f"{OUT_DIR}/preregistration.json"))
_c = MODELS_NN["TCN"][1]
assert _pre["selected_tcn"]["channels"] == _c["channels"] and _pre["selected_tcn"]["seq"] == _c["seq"] and abs(_pre["selected_tcn"]["lr"] - _c["lr"]) < 1e-15
assert _pre["official_method"] == "TCN"

SIMPLE = ["EWMA", "LogEWMA", "AdaptiveEWMA", "MovingAvg"]
NN_METHODS = ["LSTM", "LSTM-shockAug", "TCN", "TCN-shockAug"]
METHODS = ["NoCalib"] + SIMPLE + NN_METHODS

def block_ci(diff, block=BLOCK, n_boot=N_BOOT, seed=SEED):
    nb = len(diff) // block
    if nb < 5: return float(np.mean(diff)), np.nan, np.nan
    d = diff[:nb * block].reshape(nb, block).mean(1)
    bs = d[np.random.default_rng(seed).integers(0, nb, (n_boot, nb))].mean(1)
    return float(np.mean(diff)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def recovery_from(ae, cp, nxt, a0, b0):
    pre = ae[a0:b0].mean(); W = max(20, REC_WIN // 10); seg = ae[cp:nxt]
    if len(seg) < W: return np.nan
    cs = np.concatenate([[0], np.cumsum(seg)]); roll = (cs[W:] - cs[:-W]) / W
    hit = np.where(roll <= 1.1 * pre + 0.01)[0]
    return float(hit[0]) if len(hit) else np.inf

rows_eval = np.arange(n_tr, N)
def factors(r):
    F = {m: run_stat(m, r, **STAT_BEST[m]) for m in ["NoCalib"] + SIMPLE}
    for meth in NN_METHODS:
        model, info = MODELS_NN[meth]
        f = np.full(N, np.nan)
        f[rows_eval], nfb = predict(model, Hcat_from(np.log(r)), rows_eval, info["seq"])
        assert nfb == 0 or DEBUG, f"{nfb} eval rows lacked history"
        F[meth] = f
    return F

MET, CIS, REC, PRED = [], [], [], {}
for scen in SCEN:
    Mx, cps = scen_matrix(scen); act = act0 * Mx[np.arange(N), mid]; r = act / pred0
    F = factors(r); PRED[scen] = F; sl = post_slice(scen)
    err = {m: np.abs(pred0[sl] * F[m][sl] - act[sl]) for m in METHODS}
    for m in METHODS:
        p = pred0[sl] * F[m][sl]
        MET.append(dict(scenario=scen, label=LABEL[scen], method=m, MAE_mUSD=err[m].mean() * 1e3,
                        MeanAbsLogErr=np.mean(np.abs(np.log(p / act[sl]))),
                        Bias_pct=(p.sum() / act[sl].sum() - 1) * 100))
    for who in ["TCN", "TCN-shockAug"]:
        for opp in SIMPLE + ["LSTM", "LSTM-shockAug"]:
            if opp == who: continue
            dm, lo, hi = block_ci(err[who] - err[opp])
            CIS.append(dict(scenario=scen, label=LABEL[scen], method=who, opponent=opp,
                            dMAE_mUSD=dm * 1e3, ci_lo=lo * 1e3, ci_hi=hi * 1e3,
                            rel_pct=dm / err[opp].mean() * 100))
    focus = {"U6_gpt4only_4x": "GPT-4", "U7_chatgptonly_4x": "ChatGPT"}.get(scen)
    for m in METHODS:
        ae = np.abs(np.log(pred0 * F[m] / act))
        if not cps: recs = []
        elif focus is None:
            a0 = max(n_va, t0 - REC_WIN)
            recs = [recovery_from(ae, cp, (cps[i + 1] if i + 1 < len(cps) else N), a0, t0) for i, cp in enumerate(cps)]
        else:
            ix = np.where(mid == MODELS.index(focus))[0]; j0 = np.searchsorted(ix, t0); jv = np.searchsorted(ix, n_va)
            recs = [recovery_from(ae[ix], j0, len(ix), max(jv, j0 - REC_WIN), j0)]
        REC.append(dict(scenario=scen, method=m, worst_recovery_requests=(max(recs) if recs else np.nan)))
    print(f"done {scen} ({time.time()-T_START:.0f}s)")

MET, CI, REC = pd.DataFrame(MET), pd.DataFrame(CIS), pd.DataFrame(REC)
for d_, n_ in [(MET, "metrics"), (CI, "bootstrap_vs_ewma"), (REC, "recovery")]:
    d_.to_csv(f"{OUT_DIR}/{n_}.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 40)
print(PRICE_NOTE)
print("\nPost-change cost-MAE (mUSD); S0_stable and C_drift use the whole test period")
print(MET.pivot(index="method", columns="scenario", values="MAE_mUSD")[SCEN].round(4).to_string())
print("\nTCN minus opponent (negative = TCN better), 95% block-bootstrap CI in mUSD")
print(CI[CI.method == "TCN"].round(4).to_string(index=False))
print("\nWorst recovery (requests); inf = not recovered before next change / end; NaN = not defined (ramps, stable)")
print(REC.pivot(index="method", columns="scenario", values="worst_recovery_requests")[SCEN].to_string())
''')

code(r'''
import matplotlib.pyplot as plt
show = SHOCK_SCEN; nc = 3; nr = math.ceil(len(show) / nc)
fig, axs = plt.subplots(nr, nc, figsize=(15, 3.1 * nr), squeeze=False); rw = max(20, REC_WIN // 10)
plot_m = ["NoCalib", "EWMA", "LogEWMA", "AdaptiveEWMA", "LSTM", "LSTM-shockAug", "TCN", "TCN-shockAug"]
for ax, scen in zip(axs.ravel(), show):
    Mx, cps = scen_matrix(scen); act = act0 * Mx[np.arange(N), mid]
    lo_ = n_va if scen == "C_drift" else max(n_va, t0 - 2 * REC_WIN)
    for m in plot_m:
        e = np.abs(np.log(pred0 * PRED[scen][m] / act))[lo_:N]
        ax.plot(np.arange(lo_, N) - t0, pd.Series(e).rolling(rw).mean(), label=m, lw=1)
    for cp in cps: ax.axvline(cp - t0, color="k", ls=":", lw=0.8)
    ax.set_yscale("log"); ax.set_title(f"{scen} [{LABEL[scen]}]", fontsize=9)
for ax in axs.ravel()[len(show):]: ax.axis("off")
axs[0, 0].legend(fontsize=6); fig.supxlabel("requests after t0"); fig.supylabel("rolling mean |log error|")
plt.tight_layout(); plt.savefig(f"{OUT_DIR}/tcn_plots.png", dpi=110); plt.show()
''')

md(r'''
## 6. Independent checks (leakage)
''')

code(r'''
CHK = {}
scen = "U5_revert_4x"; Mx, cps = scen_matrix(scen); r = act0 * Mx[np.arange(N), mid] / pred0
tp = cps[1] if len(cps) > 1 else t0; rb = r.copy(); rb[tp + 1:] *= 100.0
rows = np.arange(max(n_va, tp - 2000), tp + 1)
Fb = factors(rb)
for m in METHODS:
    CHK[f"perturb_{m}"] = float(np.max(np.abs(Fb[m][rows] - PRED[scen][m][rows])))
CHK["leakage_free"] = all(v < 1e-5 for k, v in CHK.items() if k.startswith("perturb_"))
# pure-Python re-implementation of EWMA and LogEWMA on this scenario
def py_ewma(a):
    s = [1.0] * NM; out = np.empty(N)
    for t in range(N):
        m = mid[t]; out[t] = s[m]; s[m] = (1 - a) * s[m] + a * r[t]
    return out
def py_logewma(a):
    z = [0.0] * NM; out = np.empty(N)
    for t in range(N):
        m = mid[t]; out[t] = math.exp(z[m]); z[m] = (1 - a) * z[m] + a * math.log(r[t])
    return out
CHK["ewma_reimpl_maxabs"] = float(np.max(np.abs(py_ewma(STAT_BEST["EWMA"]["a"]) - PRED[scen]["EWMA"])))
CHK["logewma_reimpl_maxabs"] = float(np.max(np.abs(py_logewma(STAT_BEST["LogEWMA"]["a"]) - PRED[scen]["LogEWMA"])))
# one-at-a-time TCN predictions on a few test rows must match the batched ones
model, info = MODELS_NN["TCN"]; Hc = Hcat_from(np.log(r))
few = np.arange(n_va, N)[:: max(1, (N - n_va) // 50)][:50]
one = np.array([predict(model, Hc, np.array([t]), info["seq"])[0][0] for t in few])
CHK["tcn_one_by_one_vs_batched_maxabs"] = float(np.max(np.abs(one - PRED[scen]["TCN"][few])))
CHK["models_frozen"] = all(not p.requires_grad for m_, _ in MODELS_NN.values() for p in m_.parameters())
CHK["preregistration_present"] = os.path.isfile(f"{OUT_DIR}/preregistration.json")
CHK["aug_spec"] = AUG_SPEC
print(json.dumps(CHK, indent=1, default=str))
json.dump(CHK, open(f"{OUT_DIR}/checks.json", "w"), indent=1, default=str)
assert CHK["leakage_free"], "LEAKAGE DETECTED - do not trust results"
assert CHK["models_frozen"] and CHK["preregistration_present"]
''')

md(r'''
## 7. Verdict against the pre-registered rule
''')

code(r'''
def ci_row(scen, method="TCN", opponent="EWMA"):
    q = CI[(CI.scenario == scen) & (CI.method == method) & (CI.opponent == opponent)]
    return None if q.empty else q.iloc[0]
def significantly_better(row):
    return row is not None and np.isfinite(row.ci_hi) and row.ci_hi < 0
def not_significantly_worse(row):
    return row is not None and np.isfinite(row.ci_lo) and row.ci_lo <= 0

lines = [f"MODE={MODE}, rows={N}. {PRICE_NOTE}.",
         f"Selected TCN (frozen before test): {json.dumps(_pre['selected_tcn'])}",
         f"EWMA (reference): {STAT_BEST['EWMA']}"]
r0 = ci_row("S0_stable")
mae = MET.pivot(index="method", columns="scenario", values="MAE_mUSD")
cond_a = significantly_better(r0)
if r0 is None or not np.isfinite(r0.ci_lo):
    lines.append(" (a) S0_stable vs EWMA: CI not computed — inconclusive, so (a) fails")
else:
    lines.append(f" (a) S0_stable TCN vs EWMA: {r0.rel_pct:+.1f}%  (CI {r0.ci_lo:+.4f}..{r0.ci_hi:+.4f} mUSD; "
                 f"MAE TCN {mae.loc['TCN','S0_stable']:.4f} vs EWMA {mae.loc['EWMA','S0_stable']:.4f})  "
                 + ("SIGNIFICANTLY BETTER" if cond_a else "not significantly better"))
worse = []
for s in SHOCK_SCEN:
    r = ci_row(s)
    ok = not_significantly_worse(r)
    if r is None or not np.isfinite(getattr(r, "ci_lo", np.nan)):
        worse.append(s); flag = "CI not computed — treated as fail"
    else:
        if not ok: worse.append(s)
        flag = ("SIGNIFICANTLY WORSE" if not ok else "not significantly worse")
        flag = f"{r.rel_pct:+.1f}% (CI {r.ci_lo:+.4f}..{r.ci_hi:+.4f} mUSD)  {flag}"
    lines.append(f" (b) {s:22s} [{LABEL[s]}]  {flag}")
cond_b = not worse
rec = REC.pivot(index="method", columns="scenario", values="worst_recovery_requests")
flags = [s for s in SHOCK_SCEN if s not in ("C_drift", "U8_ramp_up_8x", "U9_ramp_down_0.25x")
         and np.isfinite(rec.loc["EWMA", s]) and rec.loc["TCN", s] > 2 * max(rec.loc["EWMA", s], 1)]
lines.append("Recovery flag (TCN > 2x EWMA, not part of the verdict): " + (", ".join(flags) if flags else "none"))
# exploratory only — not the verdict
r_aug = ci_row("S0_stable", "TCN-shockAug", "EWMA")
if r_aug is not None and np.isfinite(r_aug.ci_hi):
    lines.append(f"Exploratory (not in the verdict): TCN-shockAug vs EWMA on S0_stable {r_aug.rel_pct:+.1f}% "
                 f"(CI {r_aug.ci_lo:+.4f}..{r_aug.ci_hi:+.4f} mUSD)")
verdict = "PASS" if (cond_a and cond_b) else "FAIL"
why = [] if verdict == "PASS" else (
    (["(a) TCN is not significantly better than EWMA under stable prices"] if not cond_a else []) +
    ([f"(b) significantly worse than EWMA, or CI missing, on {', '.join(worse)}"] if worse else [])
)
lines.append(f"VERDICT: {verdict}" + ("" if verdict == "PASS" else " - " + "; ".join(why)))
lines.append("Scope: one trace, 2 models, ESTIMATED costs (not invoices), synthetic multipliers. "
             "The TCN config was chosen on validation; the verdict uses that frozen config only.")
txt = "\n".join(lines); print(txt); open(f"{OUT_DIR}/VERDICT.txt", "w").write(txt)
''')

code(zip_c)

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "accelerator": "GPU",
                  "colab": {"provenance": [], "gpuType": "T4"}, "language_info": {"name": "python"}}
out = Path(__file__).resolve().parent / "tcn_calibration.ipynb"
nbf.write(nb, str(out))
print("wrote", out, len(cells), "cells")
