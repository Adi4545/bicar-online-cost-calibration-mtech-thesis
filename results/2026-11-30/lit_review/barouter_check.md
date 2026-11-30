# BARouter overlap check — FULL TEXT (updated 30 Nov 2026, 9:05 PM IST)

**Paper confirmed:** Lingkai Zu, Xiyue Peng, Xin Liu (ShanghaiTech). "BARouter: A Budget-adaptive Online Large Language Model Router Framework." WWW '26, Dubai, 13–17 Apr 2026, pp. ~7647–7656+appendix. DOI 10.1145/3774904.3792725. https://dl.acm.org/doi/10.1145/3774904.3792725
Source: the user's uploaded PDF, extracted with pdftotext. The whole main text and appendix were searched, and the key sections were read.

## What BARouter is
- Online bandit-feedback router. The utility is w_a = f̂(x,a) − (Q_t/V)·ĝ(x,a), the policy is an EXP3 softmax with η=20, and Q_{t+1} = max{Q_t + c_t − b, 0} with V = b·√(T/U) (Alg. 1, eqs 3–5, "Budget Pacing").
- Paper: "its Lagrange multiplier λ is dynamically estimated by Q_t/V ... resembles the primal-dual method" (§4).
- Cost ĝ comes from an "online regression oracle" (least squares) that learns per-query cost from observed c_t. The online predictors are KNN (k=100), K-Means, Gradient Boosting on BERT embeddings, plus an offline RoBERTa (§3, App. C.1).
- Datasets: RouterBench (35,712 prompts, 11 LLMs) and SPROUT (44,241 prompts, 13 LLMs). Budget is in USD, 5 seeds (§6).
- Shift test: easy/hard query mix only, 8:2 → 2:8 at t=12,500, using GPT-4 vs Llama-2-70B (§6.3). The paper calls this "shifting query distributions".
- Limitation stated: "performance is highly dependent on the precision of its predictors" (App. A).

## Overlap with BiCaR
1. **Online cost calibration under price drift/shocks: NO overlap.** Cost is a fixed function g(x,a) = E[C(x,a)] (Assumption 1, realizability). Prices are never changed. The words price, drift (except "Lyapunov drift"), shock and EWMA do not appear. Online cost learning per query via KNN/GBM is only loosely related, and it is not receipt-ratio calibration.
2. **EWMA vs LSTM/TCN calibrators: NO overlap.** It compares quality/cost predictors (KNN, K-Means, GB, RoBERTa) as router plug-ins, not cost calibrators.
3. **Budget controller: PARTIAL to strong overlap.** The virtual-queue dual multiplier λ_t = Q_t/V is an online primal-dual pacing controller of the same kind as BiCaR's λ/η update. It has a sublinear-regret proof. **There is no hard cap.** The interaction "terminates after the budget is depleted" (§3), and the stopping time τ is the first overrun (§5). Only the *Conservative Router* baseline restricts choices to ĉ ≤ remaining per-round budget, falling back to the cheapest model (App. C.2). That is close to a per-query cap, but it is a baseline, not their method.
4. **BurstGPT or real price histories: NO overlap.** It uses only RouterBench and SPROUT with static prices.

## Other overlaps with BiCaR
- Score q̂ − λĉ with fixed λ/μ is their "Fixed Cost-sensitivity Router" baseline (CARROT/RouterBench), so BiCaR's BPR score form is standard.
- Same 5-seed protocol style. Budget robustness across B levels is also a BARouter selling point.
- Predictor-strength theme: they note that results depend on the predictor and that U (the oracle error) enters the regret bound. This touches BiCaR's "predictor strength" axis, but BARouter has no systematic strength study.

## Impact on novelty
Novelty stays about **5/10, empirical only**. The full text makes points 1, 2 and 4 safer: price drift/shock calibration is not done here. The budget controller is not new. Cite BARouter (virtual-queue λ_t = Q_t/V, regret) and ParetoBandit as prior pacing work. BiCaR's pacing-plus-hard-cap result (C2) can be framed as an empirical finding, "a hard cap is needed under cost misprediction or price shocks", which BARouter does not test. Ideally BARouter would be added as a baseline controller, but that is a new experiment and needs approval.
