# Code Understanding & Verification Checklist (`omega_inf_v4`)

This technical checklist documents the architecture, mathematical invariants, data-flow boundaries, frozen dev hyperparameters, and verification tests of the `omega_inf_v4` codebase so any engineer or reviewer can trace every line from raw prompts to summary metrics.

---

## 1. Module Inventory & Responsibilities

| File | Purpose | Key Entry Points |
|---|---|---|
| `omega_inf_v4/src/consolidated_router.py` | Unified causal online router delegating controller pacing to `horizon_pacing.py`, quality predictors to `quality_tournament.py`, and probe adaptation to `probe_adapter.py`, with strict index firewalls | `run_consolidated_router`, `TrainOnlyQCPredictor`, `ShrunkProbeAdapter`, `resolve_controller_eta`, `step_controller_v4` |
| `omega_inf_v4/src/minimal_reference_v4.py` | Standalone clean educational reference (~208 lines) verifying core math bit-for-bit (`<= 1e-12`) against `consolidated_router.py` | `run_reference_v4`, `fit_train_only_qc_ridge`, `fit_probe_adapter_ref`, `fit_train_p99`, `matched_pareto_and_dollar_metrics` |
| `omega_inf_v4/src/controllers/horizon_pacing.py` | Controller pacing module (`ctrl-scientist`) with frozen dev constants (`pd_base=0.02`, `pd_damped=0.005`, `pd_fixed_tuned=0.002`, `horizon_sqrt c=0.08`, `anytime_decay c=0.12, t0=50`, `pathwise=0.02`), `TrainP99`, and ex-ante `TariffInformed` | `run_horizon_policy`, `compute_controller_step_size`, `step_horizon_dual`, `build_ex_ante_tariff_multiplier` |
| `omega_inf_v4/src/predictors/quality_tournament.py` | Strictly train-only quality predictor (`ExtraTreesRegressor`, `Pairwise-BTL-Logit`, etc.) and `id_val` calibration suite (`qual-scientist`) | `TournamentQualityPredictor`, `QualityCalibrator`, `compute_quality_ranking_metrics` |
| `omega_inf_v4/src/adaptation/probe_adapter.py` | Few-shot labelled domain probe adapter (`k*=5.0`, `clip_01=False` default), 7 sampling modes, `z_ood` trigger, and full probe USD cost accounting (`probe-scientist`) | `FewShotProbeAdapter`, `sample_probe_set`, `ZOODShiftTrigger`, `compute_probe_economics` |
| `omega_inf_v4/tests/test_omega_v4.py` | Automated pytest firewall, determinism, parity (`<= 1e-12`), and stability suite | `pytest -q omega_inf_v4/tests/test_omega_v4.py` |
| `omega_inf_v4/experiments/build_summary_figures_v4.py` | Summary visualization script reading realized `v4` CSVs to emit `<= 140` dpi PNG figures | `python3 omega_inf_v4/experiments/build_summary_figures_v4.py` |
| `omega_inf_v4/config/artifact_manifest_v4.json` | SHA-256 integrity manifest covering all files in `omega_inf_v4/` | Generated after final freeze |

---

## 2. Step-by-Step Online Causal Loop (`consolidated_router.py`)

At each query step `t = 0, ..., T - 1`:

1. **Ex-ante feature & quality score construction (zero online labels):**
   - `Q_hat[t]` comes strictly from models trained on `id_train` (`+ id_val` for calibration, though dev/eval showed calibration hurts Pareto via pairwise inversions).
   - If few-shot labelled domain probing is enabled (`ShrunkProbeAdapter`), `delta_q = w * mean(Q_probe_true - Q_probe_hat)` with `w = n / (n + k)` (`k* = 5.0` frozen on dev) is added unclipped (`clip_01=False` avoids `[0,1]` saturation collapse), or `Direct-Probe-Mean` replaces `Q_hat` per arm. `probe_indices` are checked for strict zero overlap with `eval_indices`.
2. **Ex-ante cost calibration (receipt-only):**
   - `delta_pred = cal.predict_log_corr(psi)` uses ONLY state updated through step `t - 1` (and prompt context `psi = [1, X_ctx[t]]`).
   - `c_eff = C_hat[t] * exp(delta_pred)`.
3. **Affordability & reserve guard:**
   - Remaining budget `rem_budget = T * target_b - cum_cost`.
   - If `rem_budget <= (rem_steps - 1) * c_fallback + 0.5 * c_fallback`, force `cheapest_idx`.
   - Otherwise filter arms by `(c_eff * guard_vec) <= max_aff * 1.15` (where `guard_vec` comes from `TrainP99` fitted strictly on training ratios `C_true_tr / C_hat_tr`).
4. **Lagrangian arm selection:**
   - Select `m_t = argmax_m (q_eff[m] - lam_eff * c_eff[m])`.
   - For `pathwise`, `lam_eff = clip(lam * (target_b / b_rem)^1.5, 0, lam_max)`; otherwise `lam_eff = lam`.
5. **Post-call observation (selected arm `m_t` ONLY):**
   - Observe realized billing cost `c_t = C_true[t, m_t]` and log-billing residual `y_r = clip(log(c_t / C_hat[t, m_t]), -3, 3)`.
   - **Firewall invariant:** `Q_true[t, m_t]` is recorded ONLY for offline evaluation metrics (`q_real[t]`) and NEVER enters `cal.update`, `guard.update`, or `step_horizon_dual`.
6. **Dual shadow-price update:**
   - Normalized cost excess `diff_norm = (c_t - target_b) / scale_b` (or `(c_t - b_rem_next) / scale_b` for `pathwise`).
   - Step size `eta_t` from `horizon_pacing.py`:
     - `pd_base`: `0.02`
     - `pd_damped`: `0.005`
     - `pd_fixed_tuned`: `0.002` (frozen dev constant)
     - `horizon_sqrt`: `0.08 / sqrt(T)` (frozen dev constant `c=0.08`)
     - `anytime_decay`: `0.12 / sqrt(t + 50.0)` (frozen dev constants `c=0.12, t0=50.0`)
     - `pathwise`: `0.02` (matching `bicar.py`)
   - Additive update: `lam <- clip(lam + (eta_t / scale_b) * diff_norm, 0, lam_max)`.

---

## 3. Five Hard Firewalls & How Each Is Tested

| Firewall | Invariant | Verification Test in `test_omega_v4.py` |
|---|---|---|
| **F1: 0%-Label Online Firewall** | Realized `Q_true` never influences arm choice, cost calibrator, or `lam_trace` | `test_zero_label_firewall` (permuting `Q_true` yields bit-identical `chosen`, `c_real`, `lam_trace`) |
| **F2: Counterfactual Cost Firewall** | Unselected arms' `C_true[t, m != m_t]` are never observed | `test_counterfactual_cost_firewall` (99x scaling of unselected `C_true` yields bit-identical output) |
| **F3: Temporal Causality Firewall** | Future steps `> t0` cannot affect choices `<= t0` | `test_temporal_causality_and_horizon_pacing_determinism` |
| **F4: Probe-Eval Disjointness Guard** | Probe prompts never overlap evaluation stream prompts; full USD probe cost tracked | `test_probe_eval_strict_zero_overlap_guard` (raises `ValueError` on overlap; checks `n/(n+5)`, `clip_01=False`, & cost) |
| **F5: Train-Only Predictor Firewall** | Target/eval `Q` and `X` never leak into predictor fit (`Ridge` or `ExtraTreesRegressor`) or calibration | `test_quality_predictor_train_only_firewall` (corrupting eval `Q` causes zero prediction change; overlap raises `ValueError`) |

---

## 4. Reference Parity & Line-Count Check

- `omega_inf_v4/src/minimal_reference_v4.py` is kept cleanly within 160–240 lines of standalone Python.
- `test_minimal_reference_bit_exact_parity` verifies `chosen` equality and `<= 1e-12` numerical parity across `consolidated_router.py`, `minimal_reference_v4.py`, and `horizon_pacing.py` over `None`, `EWMA-PM`, `SignRun-EWMA`, `BiCaR-Shared`, `pd_base`, `pd_damped`, `pd_fixed_tuned`, `horizon_sqrt`, `anytime_decay`, `pathwise`, `mirror_exp`, `TrainP99`, `shrunk_residual`, and `direct_probe_mean`.
