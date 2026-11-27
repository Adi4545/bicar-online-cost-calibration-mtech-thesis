# The BiCaR scientific argument

## The root problem

A service has a finite inference budget and several language models to choose from. It can estimate the bill before dispatch. The finished answer may use more or fewer tokens than expected. A budget controller already responds to the amount it paid. The additional design decision is whether to use the name of the selected model and its past bills to improve later estimates for that model.

The simplest defensible question is **when, in these finite-budget replays, does selected-model billing feedback improve answer quality at comparable realized spending beyond a route policy that already reacts to spending?**

Support comes from routing benchmarks with per-request outcomes, then controlled cost distortions of those same traces. The natural-price results are benchmark replay. The modified prices and forecast errors are simulated. The experiments do not measure the prevalence of the failures in production or how fast a live router recovers after a midstream price event.

```mermaid
flowchart TD
    A["Finite budget and uncertain bills"] --> B["Choose using pre-call estimates"]
    B --> C["Receive one selected-model bill"]
    C --> D["Adjust global spending pressure"]
    C --> E["Optionally update that model's cost"]
    D --> F["Replay both policies on paired workloads"]
    E --> F
    F --> G["Compare quality on shared realized spend"]
    F --> H["Compare overruns at fixed targets"]
    G --> I["Scope results by workload and design"]
    H --> I
```

## Why each link is necessary

| Link | Reason | Assumption or failure boundary |
|---|---|---|
| Budget plus uncertain bill → a choice under uncertainty | The actual charge is revealed after making the routing decision. The router trades a predicted quality gain for an expected extra bill. | Known model tariffs help price tokens. The number of billed output tokens and applicable discounts may remain uncertain. |
| Selected bill → global spending pressure | When billed cost exceeds a per-request target, increasing the cost penalty tends to discourage expensive choices. | Pacing responds after dispatch. The policy may still exceed a total budget, particularly near the end of a run. |
| Selected bill → model-specific correction | A repeated signed billing error can shift the chosen model's future cost estimates. | The model must be selected to generate receipts. An unselected model's bill can change silently. Pooling contexts can smear or misread bias. |
| Updated model cost → changed decision | The change affects the comparison of cost gaps, and possibly eligibility. Larger cost errors can leave decisions unchanged. | At the same state, the score argument applies to the fixed eligible set. A reserve can change future states even when a local score comparison reports no switch. |
| Paired replay → estimation of policy contrast | Each policy encounters the same requests and has the same available pre-call information. Recorded outcomes let the evaluator score whichever arm it chose. | If controller tuning also changes, the contrast measures full policy recipes. Fixed quality predictions alone do not control controller settings. |
| Matched spending → allocation evidence | A quality improvement bought with more spending is a different question. Comparing curves over the full intersection compares the spending the policies actually reached. | Interpolation, support exclusions, and any running maximum convention shape the estimand. The same nominal budget comparison measures operational risk separately. |
| Constrained findings → empirical contribution | The observed contrasts vary across evaluated workloads and definitions, and the confirmation does not support a general benefit or practical equivalence. | Two benchmark families with shared folds and repeat seeds cannot characterize future workloads. Reservations, exact bills and the history of exposure matter. |

## Minimal method

There are three lines to remember. Let q̂ be predicted quality, ĉ predicted dollars, b = B/T the target average for total nominal target B and horizon T, and lambda the penalty in quality units per dollar.

1. A first-pass model score is **predicted quality − lambda × estimated dollars**. The implementation selects an eligible model when possible. Suppress the guard for the first mathematical lesson and restore it explicitly when explaining any experiment that used it.
2. After paying the chosen bill c, the fixed-gain controller increases lambda proportionally to **c − b**, normalizing by max(b, 10⁻⁶)² in the relevant Omega implementation. It clips lambda to its allowed range. Eta is the gain and lambda is the changing state.
3. With per-model EWMA, only the chosen model's stored log residual sum and effective observation count change. For that model use **S ← 0.95S + r** and **N ← 0.95N + 1**, where **r = log(bill/raw prediction)** with implementation clipping. Its next estimated bill is the raw estimate multiplied by **exp(S/(N + 2))**, also subject to implementation clipping. The offset makes early estimates conservative in their departure from a multiplier of one.

Inspect the configuration and controller for each artifact. Legacy, fixed-quality, and X4v2 runners are versioned experiments with different pacing/guard/tuning rules. The three-line model is the explanatory core. Historical results require the original entry points.

## What is derived and what is measured

- **Derived.** At a frozen state with a fixed eligible set and given penalty, an estimated bill correction changes model choice when it overturns the previous score gap or tie rule. A common additive dollar shift cancels in the score comparison. A common positive scale on the cost vector can be compensated by inverse rescaling of the penalty in that comparison. For an entire router, eligibility, reserve, normalization, initialization and clipping also need matching scale behavior.
- **Derived.** Receipts from selected arms cannot distinguish two worlds that produce the same observations on those arms. A silent price change on an unselected model is invisible until some new information arrives, such as selecting it or receiving its published tariff. This is an information constraint.
- **Observed.** The empirical effect at matched mean spending differs between the two tested benchmark families under the simulated between-regime tariff changes. Stationary point estimates sit close to zero, with intervals and equivalence tests inconclusive for the prespecified size. The fixed-controller study tests a separate question, namely whether the difference in EWMA's value between speeds carries across cost predictors.
- **Counterexample.** Identical choices in local comparisons at the calibrated router's states can coexist with different complete trajectories from two independently run policies. That invalidates a general implication from the local statistic to equal full-sequence outcomes.
- **Guard.** Neither a reserve estimate nor a training percentile gives a hard cap. A causal hard cap needs a known enforceable upper bound on each admitted call and admission control against remaining money, including fees and all billed token categories. A post-bill stop can prevent additional calls after an overrun.

Sources: [X4v2 pre-committed amendment](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/bf631dd040f3a167e6e5e8840e96372a729d2e18/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/prereg_v2_amendment.yaml), [X4v2 runner](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/234d3962b448505807f640ef05938154710f8e12/PROJECT_OMEGA_INFINITY/05_EXPERIMENTS/scripts/run_x4_v2_clean.py), [fixed-quality follow-up](https://github.com/Adi4545/bicar-online-cost-calibration-mtech-thesis/blob/d40d456f5774bafe9fbe867e8ad410fb97dc75fd/reconfirm/DECISION.md).
