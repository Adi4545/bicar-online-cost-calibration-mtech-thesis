# BiCaR from first principles

## The minimal model

A sequence of \(T\) prompts arrives. Choose one model \(m_t\) for each prompt using the prompt, offline quality and cost estimates, public prices where available, and earlier chosen-model receipts. The benchmark evaluator can look up scores and costs for every model. The receipt-only policy sees only the chosen model’s bill after each action. Quality labels can train the quality predictor before the replay and measure its outcomes afterward.

The nominal per-request budget is \(b=B/T\). Aim to maximize average quality while controlling cumulative spending. A hindsight oracle can optimize using all realized costs and scores. A soft online pacer aims for a spending rate and can overshoot. A deployment guarantee for every realization requires a valid upper bound on the charge before commitment, enforced affordability, and the option to abstain when no bounded action fits.

1. **Choice.** Score each eligible model \(j\) using \(s_{tj}=\hat q_{tj}-\lambda_t\tilde c_{tj}\). \(\lambda_t\), in quality per monetary unit, makes spending less attractive when it rises. \(\tilde c=\hat c\) in the identity arm.
2. **Shared pacing.** After the bill arrives, use \(\lambda_{t+1}=\mathrm{clip}[\lambda_t+\eta(c_{t,m_t}-b)/\max(b,10^{-6})^2,\ 0,\ 100/\max(b,10^{-6})]\). Expensive bills raise the penalty, cheap bills lower it, and \(\eta\) sets the speed.
3. **Per-model receipt learning.** Compute the selected model’s clipped log residual \(r_t=\mathrm{clip}[\log(c_{t,m_t}/\hat c_{t,m_t}),-3,3]\). Update \(S_j\leftarrow .95S_j+r_t\) and \(N_j\leftarrow .95N_j+1\) for \(j=m_t\) only. Use \(\tilde c_j=\hat c_j\exp[\mathrm{clip}(S_j/(N_j+2),-3,3)]\) next time. The +2 shrinks early estimates toward no correction. Memory decays per model visit. Time passing without receipts leaves that model’s state unchanged. A central ratio in log space need not recover an arithmetic mean bill.

Teach the reserve after these three operations. It subtracts an estimated reserve for future prompts from currently unspent money. A model enters the eligible set if its estimated guarded cost fits. If none fits, Omega still sends the request to the model with the lowest estimated guarded cost, which can exceed the budget. An estimated quantile requires additional assumptions to characterize coverage and supplies no pathwise spending guarantee by itself.

The clean policy comparison fixes prompts, quality predictions, baseline cost predictions, initialization, pacing and guard code, then toggles EWMA. That intervention can alter both scores and estimated guard inputs. The measured effect is the total effect of toggling EWMA in that design. Attribution solely to score changes requires a controlled diagnostic with eligibility held fixed.

[Minimal Omega reference](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/f1a9e3e/PROJECT_OMEGA_INFINITY/07_FINAL_RESEARCH/minimal_final_router.py#L83-L112) · [Omega experiment backend](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/f1a9e3e/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/router_repaired.py#L135-L181) · [Separate fixed-quality replay](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/omega-validated-repairs/omega_inf_v4/experiments/validated_replay.py#L97-L115)

## Exact results and their scope

**Frozen-state score margin.** Hold the eligible set and \(\lambda>0\) fixed. If \(i\) uniquely wins the raw score, let \(g_{ij}=(\hat q_i-\hat q_j)-\lambda(\hat c_i-\hat c_j)>0\) be its raw margin over a competitor. Define the bill correction \(\delta_j=\tilde c_j-\hat c_j\). The adjusted margin is \(g_{ij}-\lambda(\delta_i-\delta_j)\). Thus \(i\) stays the unique score winner exactly when the adjusted margin is positive for every eligible competitor. Reversing the inequality strictly lets that competitor beat \(i\). A third competitor may win overall. For ties, Omega considers models within \(10^{-12}\) of the top score and picks the least costly among them, with array order resolving equal costs. At \(\lambda=0\) costs leave score rankings unchanged. Eligibility and the cost tie-break can still alter the action. Eligibility and fallback changes need the actual selection rule.

On **two actual aligned trajectories** with the same logged outcome matrix and scores in [0,1], the fraction of requests on which selected models differ bounds the absolute average quality difference. Every agreement contributes zero, and every disagreement contributes at most one. The recorded same-state diagnostic compares hypothetical choices at one trajectory’s state and does not measure this actual across-trajectory disagreement.

### New verified counterexample to the zero-switch rollout implication

The Omega diagnostic compares calibrated and raw choices using the calibrated trajectory’s current budget pressure and affordability. The reserve updates using the minimum calibrated forecast even when the selected arm is the same. Both the minimal reference and the experimental backend report zero tracked switches in this four-request fixture, yet their separately executed calibrated and identity trajectories have different quality. Use b=.20, pacing gain .02, the default estimate-based reserve, and the quality matrix for both estimates and evaluation in the fixture.

| Step | Quality A, B | Predicted bill A, B | Logged bill A, B |
|---:|---|---|---|
| 1 | .90, .10 | .50, 1.00 | .0625, 1.00 |
| 2 | .90, .10 | .10, 1.00 | .0625, 1.00 |
| 3 | .20, .90 | .10, .62 | .0625, .62 |
| 4 | .90, .10 | .05, 1.00 | .05, 1.00 |

After A’s first receipt the cost factor is \((.0625/.50)^{1/3}=.5\). At step 2, calibrated A predicts $.05, lowering the stored reserve. Both trajectories have spent $.125 entering step 3. From $.80 with one later request, calibrated affordability is $.625 and identity affordability is $.6125. On the calibrated state, both the calibrated and hypothetical raw selector admit and choose B at $.62. The separately run identity policy excludes B and chooses A. Measured mean quality is .900 and total spend .795 with EWMA, versus .725 and .2375 with identity, even though the EWMA diagnostic reports zero switches. Setting the initial cheap prior to .0625 eliminates the initial fallback and leaves this witness intact.

**Resolution.** Keep the frozen-state argmax identity and the 76 finite archived E06 checks with their observed scope. Rephrase any general rollout implication. A valid sufficient condition by induction is that the pacer and reserve state depend on calibration solely through the selected actions and receipts. Otherwise compare actual aligned selected-arm traces or quantify the reserve-mediated differences. The reported witness targets Omega’s running cheapest reserve. The other branch’s selected-fallback receipt reserve merits its own transition analysis.

[Diagnostic and reserve update in the experiment backend](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/f1a9e3e/PROJECT_OMEGA_INFINITY/02_SCIENTIFIC_REPAIRS/src/router_repaired.py#L135-L181) · [Recorded E06 comparison](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/f1a9e3e/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/scripts/run_e04_fresh_confirmation.py#L485-L491)

**Common scaling or offset.** For \(\tilde c_j=\kappa\hat c_j+a(x)\) with a positive common \(\kappa\), replace \(\lambda\) with \(\lambda/\kappa\) to preserve same-state score gaps. The offset contributes the same score adjustment to every eligible model. Eligibility, current absolute bills, fallback and future penalty can still change. An additive term alone makes individual actual-to-forecast ratios differ when the original costs differ. Heterogeneous ratios therefore do not establish a change in optimal decisions.

If every forecast, bill, budget and reserve is scaled by \(\kappa\), and the initial penalty by \(1/\kappa\), the normalized controller can preserve trajectory choices while rescaling money. This is a change of units under compatible bounds and inactive absolute numeric floors/tolerances. In a verified fixture with q=[.55,.90], forecasts [.20,1.00], two prompts, b=.50, eta=.25, zero initial price and no guard, matching bills lead to B then A. Multiplying realized bills and the target by ten while leaving forecasts unchanged gives B then B. Multiplying forecasts too restores B then A. This defeats a general absorption claim.

**Relative bias.** Suppose two contexts have true incremental costs of one and quality gains .8 and .6. With room for one upgrade, the first is optimal. Forecast incremental costs of four and one give raw upgrade thresholds .2 and .6. A fixed penalty makes an upgrade whenever the penalty is below its threshold. Every penalty that permits the first also permits the second, while actual increments permit a penalty between .6 and .8 to choose the first only. This shows the limitation of a common fixed penalty. Extending the result to history-dependent penalty selection requires independence or comparable restrictions on the upcoming context.

**Unseen price cut.** Consider two worlds with identical prompts, initial predictors and all selected-model bills, but different bills for an unselected model. Until that model is selected or independently observed, a receipt-only policy has the same history and action probabilities in both worlds. Public tariffs, structural models connecting arms, and exploration can change the information available. Their value is a separate empirical question.

## Five-request running example

Model A always scores .50 and bills one cent. B is forecast at two cents and actually bills 3.456 cents. Set a ten-cent nominal budget, b=2 cents, initial \(\lambda=.18\) in quality per cent and \(\eta=.08\). Turn off the guard to isolate the two feedback mechanisms. Logged quality equals estimated quality in this teaching example.

| Request | B quality | Identity penalty | Identity choice | EWMA penalty | EWMA B estimate, cents | EWMA choice |
|---:|---:|---:|---|---:|---:|---|
| 1 | .85 | .18000 | B | .18000 | 2.000 | B |
| 2 | .75 | .20912 | B | .20912 | 2.400 | A |
| 3 | .91 | .23824 | B | .18912 | 2.400 | B |
| 4 | .74 | .26736 | A | .21824 | 2.620 | A |
| 5 | .62 | .24736 | A | .19824 | 2.620 | A |

After request 1 both penalties increase by \(.08(3.456-2)/4=.02912\). B’s receipt ratio is \(1.728\). Shrinkage gives \(\exp(\log(1.728)/3)=1.2\), so the next corrected estimate is 2.4 cents. At request 2, B adds .25 quality. Identity compares .25 with \(.20912\times1=.20912\) and selects B. EWMA compares .25 with \(.20912\times1.4=.292768\) and selects A. The different selected bill changes each trajectory’s next budget penalty. At request 5's fixed EWMA state, B's quality advantage .12 lies below both the unadjusted penalty .19824 and the adjusted penalty .32115. The more accurate estimate leaves the choice unchanged.

Identity scores .702 at 12.368 cents and EWMA scores .652 at 9.912 cents. These are two different quality–cost points. Equal-spend evaluation would require a comparable common support. The example and counterexamples were rerun using the existing Omega router code. Run the companion Python file from an environment with NumPy and pass the checkout directory.

## Which evidence answers which question

- The archived factorial compares EWMA with identity across pacing settings and prediction families on previously exposed benchmarks. Its predictor-family contrast mixes cost and quality prediction, so use it to motivate the interaction hypothesis.
- The separate fixed-quality reconfirmation holds quality prediction common and tests whether the Ridge-versus-boosting direction travels. WinoGrande’s earlier sign reversal disappeared. The two tested designs also differ in the reserve and evaluation details, so that disappearance cannot be attributed solely to fixing quality.
- Omega X4 asks whether calibration under validation-tuned pacing improves both examined families in an imposed asymmetric price regime. The multiplier is applied to every request in each shifted evaluation stream. This tests transfer after a train-to-test price change, with no within-stream change point in X4. The two benchmark families disagreed and the positive gate failed. Failure to establish practical equivalence leaves the magnitude uncertain.
- The common empirical contribution is evidence of workload- and pacing-dependent incremental value from receipt correction, with failures and support limits documented. The score geometry and selected-feedback limit supply possible mechanisms. Identifying which mechanism caused a benchmark-specific outcome requires further controlled evidence.
- A tariff-informed replay applies an announced counterfactual rate to archived prompt-token counts and train-fitted output-token forecasts. Deployment requires matching the provider’s model-specific tokenizer and request framing. When tariff metadata are absent, the implementation estimates baseline rates on training data. The gap between this method and TrueC can include differences in forecasts, tariff assumptions and routing responses in addition to unpredictable output length.

[X4 price regime and policy matching](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/f1a9e3e/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/scripts/run_e04_fresh_confirmation.py#L179-L218) · [Separate fixed-quality decision](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/omega-validated-repairs/reconfirm/DECISION.md)
