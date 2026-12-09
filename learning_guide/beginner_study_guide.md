# BiCaR Beginner-to-Mastery Study Guide (Levels 0 to 8)

> **Post-review corrections (2026-12-09).** These corrections take precedence over the text below. Full details are in `thesis/mtech_thesis.md` §7.8, `CHANGES_2026-12-09.md` and `REPRODUCIBILITY.md`.
> - **`+1.64 pp` (BiCaR-Shared vs EWMA-PM) is one held-out-domain cell** (RouterBench Ridge, MBPP). Across all 4 matched-spend Pareto scenarios the mean is `−0.25 pp` and the median `−0.51 pp` (2/4 positive). Across 20 Suite-1 cells the mean is `+0.23 pp` and the median `+0.19 pp` (16/20 positive).
> - **Stationary "no difference" is inconclusive.** X4v2 EWMA-PM − None, n = 14 domains: held-out `+0.063 pp`, TOST p = `0.101` (±0.25) / `0.056` (±0.30); in-distribution `−0.070 pp`, TOST p = `0.260` / `0.206`. Equivalence is not shown.
> - **The held-out tariff-shift `+2.13 pp` is driven by `kandk`** (`+33.4 pp`). The median is `−0.11 pp`, and the mean without `kandk` is `−0.28 pp`. The in-distribution shift gain is robust (median `+0.84 pp`, 14/14 positive).
> - **Same-pipeline re-runs, not independent or blind.** Pinned-environment re-runs match the committed results exactly, while newer library versions drift. 4/8 dataset files are byte-identical on re-acquisition; the other 4/8 match on rows and content only. FusionBench and AutoBench were acquired later through the same pipeline, so they are not blind.
> - **The X5v2 "hard stop" is a hindsight-admission diagnostic** (it saw the bill before admitting a call). The deployable ex-ante cap (`src/routing/ex_ante_cap.py`, best variant max + EWMA) puts 0% (stationary) and 8.9% (5× hike) of traces over budget at bf = 0.30, with max spend/B of 1.031 (1.094 worst over all tested budgets). No tested ex-ante rule guarantees ≤ B.
> - **Offline LP oracle:** its quality matches the exact LP (900/900 feasible). Its printed B/b (1.000 / 0.822) was not measured; the measured minimum-cost optimal spend is 0.599 / 0.509.
> - **Citation:** arXiv:2604.08075 (Dual-Pool Token-Budget Routing) replaces an earlier arXiv listing that was withdrawn as its duplicate.



> **How to Use This Guide:** You need **zero** prior background in convex optimization, bandits, or LLM systems to read this guide. We build the entire **BiCaR** (*Hierarchical Bounded-Gram Online Label-Free Billing Calibration*) M.Tech thesis from absolute zero (**Level 0**) to full viva-ready mastery (**Level 8**) around **one unforgettable everyday analogy**, matching the exact symbols in [`concept_map.md`](concept_map.md), [`mathematics_guide.md`](mathematics_guide.md), and [`code_walkthrough.md`](code_walkthrough.md).
>
> **Strict Pedagogy-vs-Data Separation Rule:** Every fictional teaching calculation is explicitly tagged **`[Illustrative Teaching Example]`**, and every real experimental number from our locked thesis outputs is explicitly tagged **`[Actual Thesis Result]`**. You will never confuse a teaching number with a thesis result during your viva!

---

## Our One Master Analogy: The 24/7 Hospital & Tech-Support Triage Dispatcher

Imagine running the **Triage Dispatch Desk** for a high-volume hospital advisory and enterprise tech-support center. Every minute, a new ticket or patient case $x_t$ lands on your screen—sometimes a quick password reset, sometimes a 3,000-word medical chart, sometimes a tricky Python bug, and sometimes a riddle written in Mandarin Chinese.

You manage a **roster of agents** of vastly different skill and billing rates:

| Triage Roster Tier | Real-World LLM Equivalent | Typical Skill | Typical Cost per Call |
| :--- | :--- | :--- | :--- |
| **Junior Intern** ($m_0$) | Small fast LLM (`wxai-llama-3-2-3b-instruct`, `mistral-7b-chat`) | Fast & dirt cheap; handles routine cases, misses deep logic | Low (`$10` in analogy) |
| **Staff Engineer** ($m_{\text{mid}}$) | Mid-tier workhorse (`openai-gpt-4o-mini`, `gpt-3.5-turbo-1106`, `llama-3-3-70b`) | High value-for-money sweet spot on everyday tasks | Medium (`$40` in analogy) |
| **Senior Specialist** ($m_{\text{top}}$) | Frontier reasoning LLM (`openai-o3-mini`, `gpt-4-1106-preview`, `claude-3-5-sonnet`, `Gpt-5.6-sol`) | Best accuracy on hard reasoning/code—but very pricey | High (`$100+` in analogy) |

Three operational laws turn your desk into a deep research problem:

1. **Strict daily budget ($B = T \cdot b$):** Across a shift of $T = 1{,}500$ tickets with target average spend $b$ per ticket, sending everyone to the Senior Specialist drains the cash drawer by noon, forcing every afternoon customer onto the Junior Intern!
2. **Ex-ante routing (decide BEFORE calling):** You must pick one agent $m_t$ using only the incoming ticket text $x_t$ and your offline cheat-sheet predicting each agent's expected accuracy $\hat{q}_m(x_t)$ and expected bill $\hat{c}_m(x_t)$.
3. **No live satisfaction grades—only instant invoices (Label-Free Online Feedback!):** Customer satisfaction surveys arrive weeks later (or never!), so true quality $q_{t, m_t}$ is **unobserved online**. However, accounting hands you the **exact hourly dollar invoice $c_t = c_{t, m_t}$ immediately after every call**!

Every theorem, algorithm, and failure boundary in this thesis answers one crisp question: **How should this dispatcher use immediate invoices—with ZERO online satisfaction labels—when ticket types, languages, or contractor billing rates shift unexpectedly mid-shift?**

---

## Level 0: What Is an LLM, a Token, an API Bill, and an LLM Router?

- **Large Language Model (LLM):** A neural network that reads a text **prompt** $x_t$ and generates a reply. Production systems maintain a **portfolio** of $M$ models ($m \in \{1, ..., M\}$) spanning tiny cheap models to expensive frontier reasoning models.
- **Tokens:** LLMs bill by **tokens** (sub-word chunks; in English, 1 token is ~3–4 characters). Crucially, different models use different tokenizers—a short Chinese prompt can trigger UTF-8 byte fallback and explode into 2–3× more tokens on one LLM than on another!
- **Realized API Bill ($c_{t, m}$):** Providers charge per input token read *plus* per output token generated—including hidden internal chain-of-thought ("thinking") tokens on reasoning models like `openai-o3-mini`. Thus the true bill $c_{t, m} = c_m(x_t)$ is unknown until generation finishes and the invoice prints.
- **Ex-Ante LLM Router:** A lightweight dispatcher sitting in front of the $M$ models. Strictly before calling any LLM, it predicts $(\hat{q}_m(x_t), \hat{c}_m(x_t))$, selects $m_t$, sends the prompt, and logs the realized invoice $c_t$.

`[Actual Thesis Result]` Across our four SHA-256-verified public benchmarks (`8/8` raw artifacts verified, run at **`$0.00` API cost** using pre-logged authentic LLM scores and real dollar bills), model costs vary dramatically:

| Benchmark `[Actual Thesis Result]` | Clean Prompts ($N$) | Models ($M$) | Cheapest Model Mean Bill | Priciest Model Mean Bill | Max/Min Ratio | Prompt Text? |
| :--- | ---: | ---: | :--- | :--- | ---: | :---: |
| **`RouterBench-0shot`** | `36,481` | `11` | `mistral-7b-chat` (`$0.000046`) | `gpt-4-1106-preview` (`$0.003292`) | **`72.0x`** | Yes |
| **`SPROUT-o3mini`** | `43,012` | `14` | `wxai-llama-3-2-3b-instruct` (`$0.000064`) | `aws-claude-3-5-sonnet-v1` (`$0.007668`) | **`119.0x`** | Yes |
| **`FusionBench`** *(Blind Prospective)* | `6,286` (`100,576` rows) | `16` (of `20`) | Open-weight / small tier | `claude-3.7-sonnet` / `deepseek-r1` | Multi-domain (`14` tasks) | **Yes** |
| **`AutoBench-2026-10`** | `201` contextual (`203` retro / `252` total) | `20` Oct-2026 LLMs | `Gpt-oss-120b` (`$0.000220`) | `Gpt-5.6-sol` (`$0.077406`, max `$0.792`) | **`352.5x`** | **Yes** (Prosp. `questions.csv`; No retro) |

On `SPROUT-o3mini`, `openai-o3-mini` achieves the highest accuracy (`0.9060`), yet its 99th-percentile bill reaches `$0.031055` (`7,023` output tokens—`60.8x` Llama-3.2-3B's p99 bill!). Sending easy tickets to frontier models wastes `72x–352.5x` per call.

---

## Level 1: The Budget-Quality Trade-off & Offline Pareto Frontier

### 1.1 Ex-Ante Predictors & Why Log-Cost Needs Duan Smearing

Strictly on training data (`id_train`), our dispatcher fits a quality predictor $\hat{q}_m(x) \in [0, 1]$ and a cost predictor $\hat{c}_m(x) > 0$ using `10` fast surface prompt cues + `48` TF-IDF SVD coordinates. Rather than regressing directly on raw dollars (which can predict negative bills and lets rare outliers dominate squared error), we regress on $\ln(c + 10^{-7})$. Because $\exp(\cdot)$ is strictly convex, Jensen's inequality implies $\mathbb{E}[e^Z] > e^{\mathbb{E}[Z]}$, so plain exponentiation underpredicts mean dollar spend—multiplying by **Duan's clipped smearing factor** (`[0.5, 3.0]` on `id_train`) restores unbiased expected dollars.

### 1.2 The Concave Pareto Frontier $Q^*(b)$ and Shadow Price $\lambda$

As your average per-call budget $b$ increases from the Junior Intern's fee up to the Senior Specialist's fee, the maximum achievable expected quality traces the **Pareto frontier $Q^*(b)$**. It is **concave (diminishing returns)**: your first extra dollars buy huge accuracy jumps; later dollars buy smaller gains.

By **Proposition 1 (Strong LP Duality)**, maximizing shift-wide accuracy subject to $\frac{1}{T}\sum_{t=1}^T c_{t, m_t} \le b$ collapses to choosing **one exchange rate $\lambda \ge 0$** (units: **quality points per dollar**) and picking per ticket:

$$m_t = \arg\max_{m} (\hat{q}_m(x_t) - \lambda \hat{c}_m(x_t)).$$

`[Illustrative Teaching Example]` Suppose a ticket offers three roster options:
- **Junior Intern:** $\hat{q} = 0.55$, $\hat{c} = 10$ USD.
- **Staff Engineer:** $\hat{q} = 0.82$, $\hat{c} = 40$ USD $\to$ upgrade efficiency $r_{\text{Intern}\to\text{Staff}} = \frac{0.82 - 0.55}{40 - 10} = \mathbf{0.0090}$ qual/\$.
- **Senior Specialist:** $\hat{q} = 0.90$, $\hat{c} = 100$ USD $\to$ upgrade efficiency $r_{\text{Staff}\to\text{Spec}} = \frac{0.90 - 0.82}{100 - 40} = \mathbf{0.00133}$ qual/\$.

Watch how one dial $\lambda$ smoothly sweeps all three tiers:
- Generous budget ($\lambda = 0.0005$): Intern `0.545`, Staff `0.800`, **Specialist `0.850`** $\to$ picks **Specialist**.
- Moderate budget ($\lambda = 0.0050$): Intern `0.500`, **Staff `0.620`**, Specialist `0.400` $\to$ picks **Staff**.
- Tight budget ($\lambda = 0.0120$): **Intern `0.430`**, Staff `0.340`, Specialist `-0.300` $\to$ picks **Intern**.

### 1.3 Why `Static-Lambda` Breaks the Moment Real Bills Shift

The classic offline router **`Static-Lambda`** calibrates one fixed $\lambda_{\text{init}}$ on `id_val` via bisection and **freezes it permanently**.
- `[Actual Thesis Result]` On stationary **`Pure_ID_Control`** streams ($\pi_{\text{OOD}} = 0$), `Static-Lambda` shines (`0.8756` SPROUT, `0.7630` RouterBench—beating `PD-Base` by `+0.90 / +0.32 pp` because zero shift needs zero adaptation noise!).
- `[Actual Thesis Result]` Under real LODO domain shift, freezing $\lambda$ is catastrophic: when bills jump `3x–6x`, `Static-Lambda` drains its budget early and hits the **hard-cap fallback guard** (forced onto the cheapest model $m_0$) on **`27.2%`** of `SPROUT-o3mini` queries (`51.4%` on `GPQA`!) and **`31.0%`** of `RouterBench-0shot` queries (**`77.0%`** on `MBPP`, peaking at `92.3%`!), collapsing accuracy by **`-4.45 pp`** (SPROUT) and **`-9.62 pp`** (RouterBench) below `BiCaR-Hier+PD`!

---

## Level 2: Online Budget Pacing & the Shadow Price $\lambda_t$

Because satisfaction labels arrive weeks later, our dispatcher's entire legal online history before round $t$ contains **zero quality labels**—only prompts, chosen models, and realized invoices:

$$\mathcal{F}_{t-1} = \sigma(\{(x_s, m_s, c_{s, m_s})\}_{s < t}).$$

Instead of gluing $\lambda$ shut, **scalar online budget pacers** turn $\lambda_t$ into a real-time spending thermostat:

1. **`PD-Base` (Online Primal-Dual Pacer):** Overspent ($c_t > b$)? Raise $\lambda_t$. Underspent ($c_t < b$)? Lower $\lambda_t$:

$$\lambda_{t+1} = \mathrm{clip}\left(\lambda_t + \frac{\eta}{b_s}\cdot\frac{c_t - b}{b_s},\; 0,\; \lambda_{\max}\right), \quad b_s = \max(b, 10^{-6}).$$

   Dividing by $b_s^2$ converts dollars into `quality / dollar` units matching $\lambda$, making $\eta$ (`0.02` default) **100% scale-invariant** whether a call costs `$0.0005` (`RouterBench`) or `$40` (our Triage Center)!

   `[Illustrative Teaching Example]` At target budget $b = 40$ USD, $\eta = 0.02$, and $\lambda_t = 0.0050$:
   - Specialist bill $c_t = 100$ USD: $\Delta\lambda_t = \frac{0.02}{40}\cdot\frac{100 - 40}{40} = +0.00075 \Rightarrow \lambda_{t+1} = 0.00575$ (tighter!).
   - Intern bill $c_t = 10$ USD: $\Delta\lambda_t = \frac{0.02}{40}\cdot\frac{10 - 40}{40} = -0.000375 \Rightarrow \lambda_{t+1} = 0.004625$ (more generous!).

2. **`EMA-Pacer`:** Smooths noisy deviations via $e_t = (1-\beta)e_{t-1} + \beta\frac{c_t - b}{b_s}$ ($\beta=0.10, \eta=0.05$) before stepping $\lambda_t$—like averaging the last ~10 invoices before adjusting the dial.
3. **`Pathwise-Pacer`:** Tracks remaining budget per remaining call $b_{\text{rem}}$ and amplifies $\lambda_{\text{eff}} = \lambda_t (b / b_{\text{rem}})^{1.5}$ as cash tightens, paired with a hard reserve guard so the shift never runs out of cash for the final tickets.

`[Actual Thesis Result]` Scalar pacing completely eliminates `Static-Lambda`'s collapse: `PD-Base` slashes fallback from `27.2% / 31.0%` down to **`0.1%`**, holds spend tight (`B/b = 0.988–0.992`), and jumps accuracy by `+4.28 pp` (SPROUT) and `+9.52 pp` (RouterBench).

**The Cliffhanger:** `[Actual Thesis Result]` Yet compare `PD-Base` against **`TrueC-PD`**—an identical pacer handed true costs $c_{t, m}$ instead of stale $\hat{c}_{t, m}$ (still using the exact same imperfect $\hat{q}_{t, m}$!). Across true domain clusters ($n=10$), `TrueC-PD` beats `PD-Base` by **`+1.41 pp`** on `SPROUT` and **`+0.45 pp`** on `RouterBench` (`+0.930 pp` combined across `10/10` domains, exact clustered Wilcoxon $p_{\text{Holm}} = 0.0020$), and on `11/12` `FusionBench` shocks ($p = 0.0010$). Why is `PD-Base` still losing accuracy even with a balanced budget?

---

## Level 3: Uniform Shift vs. Heterogeneous Shift (`Observation 1` & `Theorem 1`)

Define the **multiplicative billing-ratio field** $\rho_m(x) := c_m(x) / \hat{c}_m(x)$. Rewrite the true KKT score in terms of the router's stale cost prediction $\hat{c}_m(x)$:

$$q_m(x) - \lambda^* c_m(x) = q_m(x) - (\lambda^* \rho_m(x))\,\hat{c}_m(x).$$

Optimal routing wants a **two-dimensional multiplier field $\lambda^* \rho_m(x)$** varying across prompts $x$ and models $m$, while every scalar pacer controls **one single number $\lambda_t$**. That creates a sharp geometric split:

```
UNIFORM SHIFT (Observation 1)                 HETEROGENEOUS SHIFT (Theorem 1)
rho_m(x) = kappa (same across all m, x)    rho_m(x) varies across tickets x OR models m
+-----------------------------------+      +----------------------------------------+
| Intern:     3.0x  (uniform shift) |      | Routine Ticket (ID):  rho = 1.0x       |
| Staff:      3.0x                  |      | MBPP Code Ticket:     rho = 4.1x-12.0x |
| Specialist: 3.0x                  |      | Price-Hiked Staff:    rho = 5.0x       |
+-----------------------------------+      +----------------------------------------+
                 |                                             |
                 v                                             v
   One scalar lam_tilde = 3 * lam*           NO single scalar lambda can equal both
   ZERO asymptotic KKT regret!               1.0 * lam* AND 5.0 * lam* at once!
```

### 3.1 Observation 1: Uniform Shift = Holiday Overtime (Scalar Pacing Already Wins!)

`[Illustrative Teaching Example]` Suppose every triage agent charges exactly `3x` holiday overtime ($\rho_m(x) \equiv 3.0$), turning true bills into `$30, $120, $300` while the cheat-sheet still reads `$10, $40, $100`. When `PD-Base` raises its single dial from $\lambda^* = 0.005$ to $\tilde{\lambda} = 3\lambda^* = 0.015$, every single score matches identically:
- Intern: `0.55 - 0.005(30) = 0.4000` = `0.55 - 0.015(10)`
- Staff: `0.82 - 0.005(120) = 0.2200` = `0.82 - 0.015(40)`
- Specialist: `0.90 - 0.005(300) = -0.6000` = `0.90 - 0.015(100)`

Because `PD-Base`'s realized-cost feedback points along the exact rescaled dual subgradient, $\lambda_t \to \kappa\lambda^*$ automatically with **zero KKT regret**!

`[Actual Thesis Result]` **`RouterBench 0-shot -> 5-shot`** (`26,802` deduplicated aligned queries across the 4 shifted tasks: `ARC-Challenge`, `HellaSwag`, `MMLU`, `Winogrande`) tests Observation 1 directly. Adding 5-shot examples scales all 11 LLMs by **`4.87x–4.94x`** (`4.90x–4.97x` on test split—only **`1.43%`** cross-model spread!). On `PromptVisible` (`Table 4`), `Static-Lambda` crashes to `0.6929` (`34.1%` fallback), whereas plain **`PD-Base` hits `0.8302`**, matching oracle-cost `TrueC-PD` (`0.8303`) to four decimals!

### 3.2 Theorem 1: Heterogeneous Shift = The Impossible Single-Dial Conflict

`[Illustrative Teaching Example]` Now interleave two ticket types at true optimal price $\lambda^* = 0.006$ qual/\$:
1. **Routine Ticket ($\mathcal{S}_{\text{low}}$, ID, $\rho = 1\times$):** Intern (`$10, q=0.50`) vs Staff (`$40, q=0.80`). Both true and perceived efficiency are $r^{\text{true}} = r^{\text{hat}} = \frac{0.30}{30} = \mathbf{0.010} > 0.006$ $\to$ **Staff is KKT-optimal** (margin `+0.12`).
2. **Legacy Code Ticket ($\mathcal{S}_{\text{high}}$, OOD, Staff takes `4x` longer!):** Intern (`$10, q=0.50`) vs Staff (stale `$40`, **true bill `$160`**, `q=0.86`). True efficiency is only $r^{\text{true}} = \frac{0.36}{150} = \mathbf{0.0024} < 0.006$ $\to$ **Intern is KKT-optimal** (margin `+0.54`). Yet on stale prices, perceived efficiency looks great: $r^{\text{hat}} = \frac{0.36}{30} = \mathbf{0.0120} > 0.010$!

Test **every** scalar dial $\lambda \in [0, \infty)$:
- If $\lambda > 0.010$: you starve every Routine Ticket down to Intern (losing `0.12` KKT margin!).
- If $\lambda \le 0.010 < 0.0120$: you over-assign every Legacy Code Ticket to the `$160` Staff Engineer (losing `0.54` KKT margin!).

Even better, Theorem 1 Part (2) proves via Fubini's theorem that on an i.i.d. interleaved stream ($\lambda_t \perp x_t$), *no* adaptive scalar pacer (`PD`, `EMA`, or `Pathwise`) can escape this strictly positive regret floor!

### 3.3 The Real-World Drivers of Heterogeneous Shift (`0.29x` to `12.03x`)

`[Actual Thesis Result]` Across our 10 LODO domains, per-model OOD $\rho_m$ spans **`0.29x` to `12.03x`**:
1. **Code Verbosity (`RouterBench: MBPP`):** Tiny `87`-char prompts generate long Python code, pushing $\rho_m$ to **`4.11x–12.03x`** (`median 5.99x`, `3.22x` OOD/ID cross-model spread).
2. **Multilingual Tokenizer Inflation (`RouterBench: Chinese-Eval`):** `40.4%` of prompts are native CJK; on one real riddle (`Chinese_character_riddles.dev.0`, `88.8%` non-ASCII), $\rho_m$ spans **`3.98x`** (`claude-instant-v1`) to **`28.22x`** (`gpt-4-1106-preview`)—a `7.08x` spread on ONE prompt! (Meanwhile overall domain medians span `0.48x–0.85x` because `52.2%` are pure-ASCII English trivia.)
3. **Long-Input / Short-Answer Inversion (`SPROUT: RAGBench`, `MMLU-Pro`):** Long `3,034`-char RAG passages yield brief factual replies, slashing `o3-mini` thinking tokens (`0.32x–0.74x` on `RAGBench`; `0.29x–1.12x` with `9.09x` raw OOD/ID dispersion on `MMLU-Pro`).
4. **Silent `3x/5x` Provider API Price Hikes (`Suite 3`):** One popular workhorse (`openai-gpt-4o-mini` or `gpt-3.5-turbo-1106`) jumps `5x` mid-stream while every other model stays at `1.0x`.

---

## Level 4: The ID Starvation Externality & Heavy-Tailed Bang-Bang Collapse (Propositions 2 & 3)

### 4.1 Proposition 2: Cross-Query ID Starvation Externality (and the $\rho < 1$ Mirror)

When `40%` of your shift's tickets are underpriced OOD calls ($\rho_{\text{OOD}} > 1$) sharing one daily cash drawer with `60%` calibrated ID tickets ($\rho_{\text{ID}} = 1$), OOD overspend forces `PD-Base` to raise its global dial to $\lambda_{\text{mix}} > \lambda_{\text{ID}}^*$. That kills upgrades on **perfectly calibrated ID tickets** whose efficiency lies in $[\lambda_{\text{ID}}^*, \lambda_{\text{mix}})$! By exact budget clearing:

$$\bar{c}_{\text{ID}}(\lambda_{\text{mix}}) = b - \frac{\pi_{\text{OOD}}}{1 - \pi_{\text{OOD}}}(\bar{c}_{\text{OOD}}(\lambda_{\text{mix}}) - b) < b, \quad L_{\text{starve}} \ge \lambda_{\text{ID}}^*(b - \bar{c}_{\text{ID}}(\lambda_{\text{mix}})) > 0.$$

**Every extra dollar leaked by unpriced OOD calls is stolen straight out of ID customers' budget!**

*(Symmetric $\rho < 1$ Corollary!)* Conversely, when OOD costs are **overestimated** ($\rho_{\text{OOD}} < 1$, occurring on 4/10 real domains: `RAGBench`, `MMLU-Pro`, `Chinese-Eval`, `MATH`), the inequality flips: $\lambda_{\text{mix}} < \lambda_{\text{ID}}^*$ **starves OOD queries** while over-serving ID! Calibrating $\rho < 1$ surges OOD accuracy (e.g., `+2.07 pp` OOD on `Chinese-Eval` `[Actual Thesis Result]`) while gently trimming excess ID spend (`-0.13 pp` ID, net **`+0.75 pp`** overall).

`[Actual Thesis Result]` On `MBPP mixed_uniform` (`bf = 0.20`), uncalibrated `PD-Base` spikes $\lambda$ to **`345.9`**, starving ID spend to **`0.328b`** (`ID-Q = 0.6931`) while dumping **`2.013b`** onto MBPP. `BiCaR-Hier+PD` calms $\lambda$, restores ID spend to **`0.809b`**, and recovers **`+3.38 pp` ID accuracy** (`+5.34 pp` at `bf=0.35`, and `+0.31 pp` pooled across all 450 RouterBench streams, $p_{\text{Holm}} = 0.0090$)! Our 40,000-query Monte Carlo verification confirms `+35.4%` $\lambda$ inflation, `-4.67 pp` ID starvation, and `+6.15 pp` recovery.

### 4.2 Proposition 3: Heavy-Tailed Bang-Bang Collapse (Why Big $\eta = 0.25$ Crashes `-5.4` to `-9.8 pp`!)

Why not just crank the pacer step size $\eta$ up to `0.25` to adapt faster? Because the optimal frontier $Q^*(b)$ is **concave**, **Proposition 3 (Jensen's Inequality)** proves spend variance $\mathrm{Var}(B_t)$ imposes a direct concavity loss $\ge \frac{\mu_Q}{2}\mathrm{Var}(B_t)$:

$$\mathbb{E}[Q(\lambda_t)] \le \mathbb{E}[Q^*(B_t)] \le Q^*(\mathbb{E}[B_t]) = Q^*(\bar{b}) \le Q^*(b).$$

`[Illustrative Teaching Example]` Suppose $Q^*(\$10) = 0.55$, $Q^*(\$40) = 0.82$, $Q^*(\$70) = 0.87$.
- **Steady `$40`/call:** Average spend = `$40`, accuracy = **`0.820`**.
- **Bang-bang 50/50 (`$10` / `$70`):** Identical `$40` average spend, yet accuracy = $0.5(0.55 + 0.87) = \mathbf{0.710}$ — an **`-11.0 pp` pure Jensen tax**!

`[Actual Thesis Result]` In retrospective **Suite B2**, raising $\eta$ from `0.005` to `0.25` explodes `PD_lambda_std` and crashes accuracy on heavy-tailed `SPROUT-o3mini` by **`-5.36 pp` on `RAGBench`** (`0.8749 -> 0.8213`, `lam_std: 30.4 -> 982.2`) and **`-9.77 pp` on `MMLU-Pro`** (`0.8390 -> 0.7413`, `lam_std: 26.3 -> 1,187.9`), and `-5.15 pp` on `MBPP` (`lam_std: 58.2 -> 2,020.1`). While `BiCaR-Hier` beats `PD-Base` across $\eta$ on SPROUT, on `MBPP` it wins big at conservative $\eta$ (`+3.32 pp` at `0.005`, `+1.27 pp` at `0.02`) yet reverses to `-1.27 / -2.43 pp` at $\eta \in \{0.08, 0.25\}$ (because multiplying wild $\lambda_t$ swings by MBPP's accurate `6x` cost ratio amplifies OOD downgrades). Lesson: **keep $\eta \le 0.02$ calm and fix cost shift directly from invoices!**

---

## Level 5: Meet `BiCaR-Hier` — Learning From Your Own API Bills

### 5.1 Two Notebooks Are Better Than One ($w_{\text{sh}} + w_m$)

Instead of discarding every invoice after one tiny $\lambda_t$ nudge, `BiCaR-Hier` computes the **100% label-free clipped log-billing surprise** after each call:

$$y_t^{\text{bill}} = \mathrm{clip}(\ln(c_t / \hat{c}_{m_t}(x_t)), -3.0, +3.0).$$

It updates **two hierarchical notebooks** via alternating Gauss-Seidel ridge steps:

1. **Shared Prompt-Context Notebook ($w_{\text{sh}} \in \mathbb{R}^{19}$, $\gamma_{\text{sh}} = 0.992$, $\mu_{\text{sh}} = 30.0$):** Uses $\psi_t = [1, \phi(x_t)^\top]^\top$ (`10` fast surface cues + top-`8` SVD, clipped to `[-5, 5]`). Learns cross-model ticket shifts (*"short Python code prompts cost `6x` across ALL models"*), so **one** invoice from `gpt-3.5-turbo` immediately recalibrates `gpt-4` and `claude-v2` on the very next ticket!
2. **Compact Per-Model Notebook ($w_m \in \mathbb{R}^2$ per model, $\gamma_m = 0.985$, $\mu_m = 15.0$):** Uses just two coordinates $\psi_{m, t} = [1, \phi_3(x_t)]^\top$, where column `3` is standardized `non_ascii_ratio`. Isolates **single-model `5x` API price hikes** (intercept) and **model-specific CJK tokenizer inflation** (`non_ascii_ratio` slope)—two shifts a shared vector can never separate!

Before routing ticket $t$, `BiCaR-Hier` computes calibrated ex-ante costs for all $M$ models:

$$\hat{\delta}_{t, m} = \mathrm{clip}(w_{\text{sh}}^\top \psi_t + w_m^\top \psi_{m, t}, -2.2, 2.5), \quad \tilde{c}_{t, m} = \hat{c}_m(x_t)\exp(\hat{\delta}_{t, m}),$$

and plugs $\tilde{c}_{t, m}$ straight into **any** pacer (`PD-Base`, `EMA`, or `Pathwise`)—unit-tested to exact `0.000000` bit-identity when `mode="none"`!

### 5.2 Why Bounded-Gram Ridge Prevents RLS's `5,791x` Covariance Explosion (Proposition 4)

Why not use standard textbook **Forgetting-Factor Recursive Least Squares (RLS)** to update weights online? Because RLS satisfies $P_t^{-1} = \gamma^t P_0^{-1} + A_t$: its initial regularizer decays exponentially to zero! Along any **unexcited feature direction** $v$—such as `non_ascii_ratio = 0.0` during 1,000 consecutive English tickets—$A_t v = 0$, so its variance multiplies by $1/\gamma$ on every single step!

`[Illustrative Teaching Example]` Starting from $P_0 = 0.25\,I_2$ at $\gamma = 0.99$ (`[Actual Thesis Result]` exact `src/routing/bicar.py` initialization verified to 15 digits in `hijacking_theory.py`):
- After `100` English tickets: $P_{100}[1,1] = 0.25 \cdot 0.99^{-100} = 0.683$.
- After `1,000` English tickets: $P_{1000}[1,1] = 0.25 \cdot 0.99^{-1000} = \mathbf{5{,}790.89}$ (**`23,164x`** inflation—a **`5,791x`** eigenvalue explosion!). On ticket `1,001`, the first noisy Chinese prompt gets **`99.98%` blind trust** (Kalman gain `0.999827`) with zero shrinkage! On real `MBPP`, RLS covariance hits **`42,700`** and weight norms inflate `5x–20x` (`1.50–8.99` `[Actual Thesis Result]`).

**Bounded-Gram Online Ridge (Proposition 4)** fixes this in one algebraic stroke: decay **only** the data Gram matrix $A_t$, keeping the ridge anchor $\mu I$ **permanently undecayed**:

$$A_t = \gamma A_{t-1} + \psi_t \psi_t^\top, \quad b_t = \gamma b_{t-1} + y_t \psi_t, \quad w_t = (A_t + \mu I_p)^{-1} b_t.$$

Because $A_t \succeq 0$, **Proposition 4** guarantees for all $t \ge 1$ forever:
1. **Spectral floor:** $\lambda_{\min}(A_t + \mu I_p) \ge \mu$ ($\|(A_t + \mu I_p)^{-1}\|_2 \le 1/\mu$; locked at `0.0667` for $\mu = 15$ instead of `5,791`!).
2. **Bounded condition number:** $\kappa_2(A_t + \mu I_p) < 1 + \frac{R^2}{\mu(1-\gamma)}$.
3. **Bounded weight norm (uncoupled block):** $\|w_t\|_2 < \frac{B_y R}{\mu(1-\gamma)}$ (in coupled Gauss-Seidel `BiCaR-Hier`, Parts 1–2 spectral floors hold unconditionally, while unclipped cross-residuals sit outside the single-block norm envelope and real observed norms stay tiny at **`0.26–0.44`** `[Actual Thesis Result]`).

Because $p = 19$ (`resolve_every = 5` after warmup `t < 20`) and $p_m = 2$ (closed-form `2x2` solve every step in `< 15` FLOPs), total overhead is `< 2,000` FLOPs/query and `~3.3 KB` RAM!

---

## Level 6: Reading the Real Experiments Honestly

Every experiment obeys frozen protocol `state/experimental_protocol.json` (`v1.0_FROZEN` + `rescue/prospective_protocol.json`) with **zero-leakage engineering** (`276` SPROUT duplicates removed after EDA exposed `53/51/10` upstream cross-split leaks; hard SHA-256 disjointness assertions across `id_train / id_val / id_test / ood_test`; `13/13` passing pytest tests).

### 6.1 Retrospective & Prospective Suites Summary (Clustered Holm Inference) `[Actual Thesis Result]`

| Suite | Benchmark & Scope | Scale | Headline Verified Result `[Actual Thesis Result]` |
| :--- | :--- | :--- | :--- |
| **Retro S1 & S2** (`Tables 1–2`) | `SPROUT-o3mini` (`14` LLMs) & `RouterBench-0shot` (`11` LLMs) LODO (`10` domains) | `900` streams | At cluster level (`n=10` domains), `TrueC-PD` beats `PD-Base` on `10/10` (`+0.930 pp`, $p_{\text{Holm}}=0.0020$) and `BiCaR-Shared+PD` beats `PD-Base` on `9/10` pooled (`+0.195 pp`, $p=0.0098$; **`10/10` mixed**, $p=0.0020$), whereas coupled `BiCaR-Hier+PD` (`6/10`, $p=0.3223$) is null pooled! `Chinese-Eval` gains `+0.75 pp`; `MBPP mixed_uniform` gains `+1.27/+2.39 pp` (`ID +3.38/+5.34 pp`) while bursts turn neutral. |
| **Retro S3 & S4** (`Tables 3–4`) | Mid-stream `3x/5x` Shocks (`3` benchmarks) & Obs. 1 `0->5-shot` / `Pure_ID` Controls | `460` streams | `BiCaR-Hier` beats uncalibrated `PD/EMA/PW` on `7/7` target models ($p_{\text{Holm}}=0.0469$), yet **trails simpler `EWMA-PM` in prospective shock comparisons (Level 9)**. Controls pass `H3` (`<= 0.28 pp` `< 0.50 pp`, beating `Static` `+13.7–15.7 pp`). |
| **Prospective Suites** (`Tables 11–12`) | `SPROUT`, `RouterBench`, **later-acquired `FusionBench` (not blind)** (`8` LODO + `4` shocks), contextual `AutoBench` | `24,025` runs (`3,395` streams) | **Simplification trigger fired:** `EWMA-PM` beats `BiCaR-Hier-Clip` on `5/5` S2B (`-0.193 pp`) and `8/9` pooled shock models ($p=0.0117$); `BiCaR-Shared` leads linear contextual shifts (`8/8` later-acquired `FB Ridge` pooled, $p_{\text{Holm}}=0.0469$; `RB_MBPP_mixed` Pareto `+1.64 pp` [single held-out-domain cell: RouterBench Ridge, MBPP; across all 4 matched-spend Pareto scenarios `BiCaR-Shared − EWMA-PM` is mean `−0.25 pp` / median `−0.51 pp` (2/4 positive); across 20 Suite-1 dataset×backbone×domain cells mean `+0.23 pp` / median `+0.19 pp` (16/20 positive)], `Hier-Clip +1.86 pp`); `HistGBR` collapses later-acquired `FB` quality to null ($p_{\text{Holm}}=1.0000$). |

### 6.2 Three Gold-Standard Verification Numbers `[Actual Thesis Result]`

1. **10-Domain Mechanism Proof (`Suite C`):** Across all 10 LODO domains, absolute log-cost MAE reduction predicts accuracy gain $\Delta Q$ with **`Spearman` $\rho = 0.9394$ ($p = 5.48 \times 10^{-5}$)** and **`Pearson` $r = 0.8741$ ($p = 0.00094$)**!
2. **Clean-Room Reproduction:** Rebuilt from scratch using only raw Parquet files and `src/`—matched **`6,945/6,945` prospective rows** and **`400/400` retrospective rows (`4,160/4,160` finite cells)** with **`max_abs_diff = 0.000e+00`**!
3. **Production Gateway Speed (`Apple M1 CPU`, `14` LLMs):** End-to-end `PromptFeaturizer + Ridge` + calibrator runs in **`1.68 ms/q`** (`EWMA-PM`), **`1.69 ms/q`** (`BiCaR-Shared`), or **`1.73 ms/q`** (`BiCaR-Hier-Clip`), which is **`11.5x–11.8x` faster** than `HistGBR + BiCaR-Hier-Clip` (`19.84 ms/q`); calibrator step alone is **`0.045–0.102 ms/q`**.

---

## Level 7: Mastering the Honest Negative Findings & Boundaries

Knowing **where methods stop working—and proving why**—is what turns a good thesis into a distinction-level defense:

1. **Why `OSPR` (Flat-Prior OOD Quality Shrinkage) Failed (`-5.28 pp` MBPP, `-12.09 pp` Chinese-Eval `[Actual Thesis Result]`):** Shrinking OOD quality predictions toward a flat training prior hurt `6/9` dev domains and crashed in Suite A because OOD predictors retain partial **rank ordering** even when level calibration ($R^2 < 0$) fails.
2. **Why Global `Hull` (Upper-Convex-Hull) Pruning Failed (`-7.59 pp` MBPP, `-13.55 pp` Chinese-Eval, `-4.06 pp` GPQA `[Actual Thesis Result]`):** Deleting models below the global training-mean convex hull permanently kills domain specialists that dominate Python code or Chinese prompts.
3. **Why `GPQA` (`-0.27 pp` pooled) & `MATH` (`0.00 pp`) Hit the `openai-o3-mini` Latent-CoT Boundary (`[Actual Thesis Result]`):** On short `600`-char `GPQA` prompts, `openai-o3-mini` averages **`2,573.2` hidden reasoning output tokens** (`$0.011578`/call), so prompt-only features cut log-cost MAE by just **`-1.4%`** (`-6.8%` on `MATH`). Removing `o3-mini` cuts `TrueC-PD`'s oracle gap by **`70%`** (`+2.00 -> +0.60 pp`).
4. **Why Contiguous `MBPP` Bursts Differ from Interleaved `mixed_uniform` (`[Actual Thesis Result]`):** On `mixed_uniform`, `MBPP` wins **`+1.27 / +2.39 pp`** (`ID +3.38 / +5.34 pp`). On 600-step contiguous bursts (`ood_front_burst` / `ood_mid_burst`), (i) `600 >> 1/\eta` breaks Theorem 1's $\lambda_t \perp x_t$, letting `PD-Base` temporally separate $\lambda_{\text{ID}} = 107$ from $\lambda_{\text{OOD}} = 416$, and (ii) **Theory of Second Best**—even oracle-cost `TrueC-PD` loses `-0.15` to `-1.85 pp` because frozen $\hat{q}$ overestimates weak low-$\rho$ models!
5. **Why `Naive-Greedy-Label-PD` (`No-Explor.`) Fails Without Exploration (`[Actual Thesis Result]`):** Updating per-model quality bias greedily without exploration scored **below `PD-Base`** (`0.7953 < 0.7960` SPROUT, `0.6618 < 0.6681` RouterBench) due to bandit selection bias.
6. **The `AutoBench-2026-10` Negative `corr(C,Q)` & Heavy-Tail Boundary (`[Actual Thesis Result]`):** `19/20` AutoBench models have negative within-model `corr(C,Q)` (`mean r = -0.2085`), while single-call `Gpt-5.6-sol` reasoning traces (`$0.523 = 79.4% B`) drive `1.686x` tail budget overruns (Proposition 5).
7. **Prospective Regime-Specialization Trade-Off (`[Actual Thesis Result]`):** Rather than one universal hierarchical winner, **simplification wins cleanly** (`EWMA-PM` for tariff drift, `BiCaR-Shared` for linear-backbone prompt drift, and strong `HistGBR` eliminating LODO quality headroom).

---

## Level 8: Self-Assessment Mastery Exam (12 Graded Synthesis Questions)

> **Interactive Lab Companion:** Open [`Interactive_Learning_Lab.html`](Interactive_Learning_Lab.html) offline in any browser to test these concepts hands-on:
> - **Tab 1 (`Live Routing & Price-Shock Simulator`):** Sweep **Shift Regime**, **$\rho$**, **$\eta$**, and **$\mu$** to watch `Observation 1`, `Theorem 1`, `Propositions 2–4`, and `EWMA-PM` vs `BiCaR-Shared` vs `BiCaR-Hier` live.
> - **Tab 2 (`Real 10-Domain & Mechanism Explorer`):** Explore all 10 verified LODO domains, Suite A ablations, and Apple M1 CPU latency.
> - **Tab 3 (`Proposition 4: Bounded-Gram vs Unbounded RLS`):** Watch RLS explode as $\gamma^{-t}$ while Bounded-Gram stays flat.
> - **Tab 4 (`M.Tech Viva Flashcard Drill`):** Drill 16 timed 45-second oral viva questions.

Write your answer to each question before checking the worked model answer (Target: **10/12** viva-ready, **12/12** distinction):

**Q1 (Level 0–1, Easy).** Why predict $\ln(c + 10^{-7})$ with **Duan smearing** instead of regressing directly on raw dollar cost $c$?
- **Model Answer:** LLM costs span `72x–352.5x` (`[Actual Thesis Result]`) and are strictly positive; raw-dollar regression can predict negative bills and lets rare outliers dominate squared error. Log-cost regression guarantees positivity and relative-error fitting, while clipped training-set Duan smearing (`[0.5, 3.0]`) corrects Jensen's downward bias ($\mathbb{E}[e^Z] > e^{\mathbb{E}[Z]}$) when exponentiating back to dollars.

**Q2 (Level 1–2, Easy).** What are the exact units of $\lambda_t$, and why does `PD-Base` divide its update step by $b_s^2$?
- **Model Answer:** In $q_m - \lambda c_m$, $q_m$ is dimensionless and $c_m$ is in USD, so $\lambda$ has units of **quality points per dollar ($\text{USD}^{-1}$)**. Since $(c_t - b)$ is in USD, dividing by $b_s^2$ ($\text{USD}^2$) matches $\lambda$'s units and makes $\eta$ completely **scale-invariant** across datasets with wildly different dollar budgets.

**Q3 (Level 2, Easy).** Why is `BiCaR` strictly **label-free**, and how can an auditor verify that in [`src/routing/bicar.py`](../src/routing/bicar.py)?
- **Model Answer:** Online, `BiCaR` observes only the realized dollar invoice $c_t$ strictly *after* selecting $m_t$, and never sees true correctness $q_t$. In `bicar.py`, `q_t = stream.Q_true[t, m_t]` is written solely to `q_real[t]` for offline scoring and never touches any parameter; only `y_r = np.clip(np.log(c_t / C_hat[t, m_t]), -3.0, 3.0)` drives updates.

**Q4 (Level 3, Medium — Try Tab 1 of [`BiCaR_Interactive_Lab.html`](BiCaR_Interactive_Lab.html)!).** Why did `PD-Base` match `TrueC-PD` (`0.8302` vs `0.8303`) under a `4.87x–4.97x` shift on `RouterBench 0-shot -> 5-shot`, yet lose `-1.41 pp` to `TrueC-PD` on `SPROUT` LODO?
- **Model Answer:** On `RouterBench 0-shot -> 5-shot` (`26,802` pairs), all 11 LLMs shift uniformly (`4.87x–4.94x`, only `1.43%` dispersion `[Actual Thesis Result]`). By **Observation 1**, $\tilde{\lambda} = \kappa\lambda^*$ preserves exact argmax optimality ($q_m - (\kappa\lambda^*)\hat{c}_m = q_m - \lambda^* c_m$) with zero KKT regret. On `SPROUT` LODO, $\rho_m(x)$ varies heterogeneously across prompts and models (`0.29x–2.03x`), triggering **Theorem 1**: no 1D scalar $\lambda_t$ can match the 2D KKT field $\lambda^*\rho_m(x)$.

**Q5 (Level 4, Medium).** In `Table 2`, `BiCaR-Hier` lifts ID accuracy **`+1.27 pp`** on `MBPP` (`+3.38 pp` `mixed_uniform`), yet trims ID accuracy **`-0.13 pp`** on `Chinese-Eval` while gaining **`+0.75 pp`** overall. Is that a contradiction of Proposition 2?
- **Model Answer:** No—it confirms Proposition 2's **symmetric $\rho < 1$ corollary**! On `MBPP`, OOD costs are underestimated ($\rho \in [4.11\times, 12.03\times] > 1$), inflating $\lambda_{\text{mix}} > \lambda_{\text{ID}}^*$ and starving ID queries. On `Chinese-Eval`, domain-median OOD costs are overestimated ($\rho \in [0.48\times, 0.85\times] < 1$), deflating $\lambda_{\text{mix}} < \lambda_{\text{ID}}^*$ and **starving OOD queries**. Calibration surges OOD accuracy `+2.07 pp` (`[Actual Thesis Result]`), trims excess ID spend `-0.13 pp`, and gains `+0.75 pp` net (under domain/model-clustered Holm inference, `Table 11`).

**Q6 (Level 4, Medium — Try $\eta = 0.25$ in Tab 1!).** Why does $\eta = 0.25$ crash `PD-Base` by `-5.36 pp` (`RAGBench`) and `-9.77 pp` (`MMLU-Pro`), and why does `BiCaR` reverse on `MBPP` at $\eta \ge 0.08$?
- **Model Answer:** Because $Q^*(b)$ is concave, **Proposition 3 (Jensen's Inequality)** proves spend variance incurs penalty $\ge \frac{\mu_Q}{2}\mathrm{Var}(B_t)$. On SPROUT's `119x` heavy-tailed costs, $\eta = 0.25$ blows up `PD_lambda_std` (`26–30 -> 982–1,188` `[Actual Thesis Result]`), causing bang-bang collapse. On `MBPP` at $\eta = 0.25$ (`lam_std = 2,020`), `BiCaR`'s accurate `6x` cost ratio amplifies those violent $\lambda_t$ spikes on OOD queries—proving `BiCaR` must be paired with conservative $\eta \le 0.02$.

**Q7 (Level 5, Medium — Visualize in Tab 3!).** Derive why standard RLS explodes on `non_ascii_ratio` during 1,000 English prompts ($\gamma = 0.99$, $P_0 = 0.25 I$), and how Bounded-Gram stops it.
- **Model Answer:** Standard RLS obeys $P_t^{-1} = \gamma^t P_0^{-1} + A_t$. Along any unexcited unit vector $v \perp \mathrm{span}\{\psi_{1..t}\}$, $A_t v = 0 \Rightarrow v^\top P_t v = 0.25 \cdot 0.99^{-1000} = \mathbf{5{,}790.89}$ (`23,164x` inflation `[Actual Thesis Result]`), giving `99.98%` Kalman gain on the first CJK prompt. **Bounded-Gram** decays only $A_t = \gamma A_{t-1} + \psi_t\psi_t^\top$ while keeping $\mu I$ undecayed: $w_t = (A_t + \mu I)^{-1} b_t \Rightarrow \lambda_{\min}(A_t + \mu I) \ge \mu$ permanently for all $t \ge 1$.

**Q8 (Level 5–6, Hard).** Should you deploy `BiCaR-Hier`, `BiCaR-Shared`, or `EWMA-PM` in production, and why did your Option 2 reframing retire `BiCaR-Hier-Clip` as a universal winner?
- **Model Answer:** On **single-model API price shocks**, `BiCaR-Shared` completely fails (`+0.03 pp` overall / `-0.09 pp` post-shock on `5x gpt-4o-mini` `[Actual Thesis Result]`) because it spreads the hike uniformly over all 14 models. Initially we promoted coupled `BiCaR-Hier` (`+1.81 pp` overall / `+2.61 pp` post-shock vs uncalibrated `PD-Base`), which beats `BiCaR-Shared` cleanly on tariff shocks. However, prospective head-to-head testing (`Level 9`) proved that much simpler 2-scalar **`EWMA-PM`** (`0.045 ms/q`; `1.68 ms/q` E2E Ridge) beats coupled `BiCaR-Hier-Clip` on **`5/5` `S2B` shock models (`-0.193 pp`), `3/4` later-acquired `FusionBench` (not blind) shock models (`-0.034 pp`), and `8/9` exploratory pooled shock models (`p = 0.0117`)** due to Gauss–Seidel intercept leakage ($w_{\mathrm{sh}}^* = \frac{75}{173}p_1\Delta$) and `3.74x` faster $k=1$ adaptation (`Diag 1`: `EWMA-PM 0.85211 > Hier-Clip 0.84726` post-Q). Meanwhile, **`BiCaR-Shared`** (`0.063 ms/q`; `1.69 ms/q` E2E Ridge) leads linear contextual domain shifts (`8/8` later-acquired `FusionBench Ridge` pooled $p_{\text{Holm}}=0.0469$; `RB_MBPP_mixed` Pareto `+1.64 pp` [single held-out-domain cell: RouterBench Ridge, MBPP; across all 4 matched-spend Pareto scenarios `BiCaR-Shared − EWMA-PM` is mean `−0.25 pp` / median `−0.51 pp` (2/4 positive); across 20 Suite-1 dataset×backbone×domain cells mean `+0.23 pp` / median `+0.19 pp` (16/20 positive)], `Hier-Clip +1.86 pp`). Thus Option 2 establishes a clean Two-Regime + Predictor-Capacity trade-off rather than a single complex winner!

**Q9 (Level 6–7, Hard).** In `Table 5`, `Unbounded-RLS` slightly beats `BiCaR-Hier` on 4/6 short-horizon ($T=1500$) scenarios. Doesn't that falsify Proposition 4 and H4?
- **Model Answer:** No—we report **H4 honestly as a split verdict**. Proposition 4 guarantees spectral/norm stability, which is strongly confirmed: `Unbounded-RLS` inflates weight norms **`5x–20x`** (`1.50–8.99` vs `Hier`'s `0.26–0.44` `[Actual Thesis Result]`), reaches `max_eig(P) = 42,700` on MBPP, increases seed variance, and hurts noisy domains (`RAGBench -0.20 pp`, `GPQA -0.26 pp`). Over short `T=1500` streams, RLS avoids accuracy collapse only because dormant eigenvectors go temporarily unexcited, `[-2.2, 2.5]` output clipping applies to all modes, and vanishing regularization confers lower short-horizon bias.

**Q10 (Level 7, Viva Boss #1).** Reconcile `MBPP`'s pooled `-0.29 pp` (`Table 2`) with showcasing `MBPP` as a `BiCaR` win!
- **Model Answer:** Stratifying by arrival schedule directly confirms Theorem 1's $\lambda_t \perp x_t$ boundary! On interleaved `mixed_uniform` streams, `BiCaR-Hier` beats `PD-Base` across every budget (**`+1.27 / +2.39 pp`**, **`+3.38 / +5.34 pp` ID recovery** `[Actual Thesis Result]`). On contiguous 600-step bursts (600 >> 1/$\eta$), `PD-Base` temporally segregates $\lambda_{\text{ID}} = 107$ vs $\lambda_{\text{OOD}} = 416$, eliminating ID starvation—while **even oracle `TrueC-PD` loses `-0.15` to `-1.85 pp`** due to Theory-of-Second-Best OOD quality bias ($\hat{q}$ overestimates `mistral-7b` by `+22 pp`). `BiCaR` accurately tracks `TrueC-PD` (`MAE 0.75 -> 0.22`) in both regimes.

**Q11 (Level 7, Viva Boss #2).** Why did `AutoBench-2026-10` yield null calibrator accuracy gains and `1.39x–1.69x` tail budget overruns in prospective contextual `Suite 4A`?
- **Model Answer:** After joining upstream `AutoBench-2026-10` `questions.csv` (`201` contextual prompts) and fixing the `lam0` validation split (`50/15/35`), all online calibrators still score near `PD-Base` (`Ridge: PD-Base 0.9335` vs calibrators `0.9327–0.9331`; `HistGBR: 0.9286` vs `0.9260–0.9272`) because **`19/20` AutoBench frontier reasoning models have negative within-model cost–quality correlation (`mean r = -0.2085`)**—harder prompts trigger longer, costlier yet lower-scoring traces (`TrueC-PD` itself gains nothing when cost rises as quality falls!). Simultaneously, single extreme Chain-of-Thought bills (up to `$0.523 = 79.4% B` on `Gpt-5.6-sol`) breach soft reserve guards (`max B/b = 1.391x–1.686x`, Proposition 5). In `Diag 5`, an exploratory `train_p99_guard` lowers `BiCaR-Hier-Clip`'s worst $B/b$ on `AutoBench` from `1.5317x -> 1.0330x` (`Ridge`) and `1.6860x -> 1.1323x` (`HistGBR`), while strict cumulative caps still require provider `max_tokens` limits.

**Q12 (Level 6–7, Viva Boss #3 — Check Tab 2 & Tab 4!).** In `Table 6`, `HistGBR` cuts `MBPP` raw `logC MAE` from `0.77` to `0.30` and shrinks `BiCaR`'s gain from `+1.27 pp` to `+0.34 pp`. Why not just train a stronger offline predictor and skip online calibration?
- **Model Answer:** Three reasons: (1) On linear `Ridge` (`1.68–1.73 ms/q` E2E—`EWMA-PM 1.68`, `BiCaR-Shared 1.69`, `BiCaR-Hier-Clip 1.73`, vs `19.84 ms/q` for `HistGBR`, i.e., **`11.5x–11.8x` faster!**), online calibration recovers strong accuracy/Pareto gains (`8/8` later-acquired `FusionBench Ridge` pooled $p_{\text{Holm}}=0.0469$; `Diag 2` confirms `HistGBR` alone STILL beats `Static-Lambda` only dynamically, while all calibrators attenuate to null atop `HistGBR` on later-acquired `FB`, $p_{\text{Holm}}=1.0000$); (2) **no offline predictor—linear, tree, or neural—can foresee an unannounced mid-stream `5x` API price hike (`S2B`/`S3B`)** where lightweight `EWMA-PM` excels; and (3) calibrator overhead alone is **`0.045–0.102 ms/q`** (`Table 10`: `EWMA-PM 0.045`, `BiCaR-Shared 0.063`, `BiCaR-Hier-Clip 0.102 ms/q`; early instrumented wrapper `0.171 ms/q` in `efficiency_benchmark.json`) and `~3.3 KB` RAM—an ultra-lightweight safety & drift-adaptation layer!


---

# LEVEL 9 — PLAIN-LANGUAGE MASTERY OF THE TWO-REGIME + PREDICTOR-CAPACITY TRADE-OFF

> **Why Level 9 Is Your Biggest Viva Superpower:** Real scientists do *not* hide when a simpler baseline beats their complex idea—they prove *why*, draw the exact map of where each tool wins, and follow their own rules honestly. Below are the **12 exact plain-language explanations** you need to master every question an examiner can ask!

### 1. Why Does Simple `EWMA-PM` Beat `BiCaR-Hier` on API Price Shocks?
Imagine you run a delivery service using 14 drivers (LLMs). Suddenly Driver #1 raises their fare **$5\times$**.
- **`EWMA-PM`** keeps ONE tiny notebook per driver with fast memory ($\gamma = 0.95$, forgetting half of old history in `13.5` trips, tiny anchor $\mu = 2$). After just **1 trip**, `EWMA-PM` already spots **$4.55\%$** of the $5\times$ price jump; after **10 trips**, it spots **$36.5\%$** (`0.587` nats) and immediately switches away from Driver #1.
- **`BiCaR-Hier`** uses a much heavier, slower notebook per driver ($\gamma_m = 0.985$, half-life `45.9` trips = **`3.40x` slower**, heavy anchor $\mu_m = 15$ = **`7.5x` heavier drag**) *plus* a shared office bulletin board ($w_{\text{sh}}$) that updates on **every trip** across all drivers. When Driver #1 charges $5\times$, the alternating update **leaks `$+43.35\% \times p_1 \Delta$`** onto the shared office bulletin board! That tricks the router into thinking *all 13 innocent drivers* also got ~24% more expensive—blurring the price gap!
- **Result:** Across all `9` unique shocked models (`5` S2B + `4` later-acquired FusionBench S3B), `EWMA-PM` beats `BiCaR-Hier-Clip` on **`8/9` models** (`exact Wilcoxon p = 0.0117`; `8/8` excluding `deepseek-r1`, `p = 0.0078`).

### 2. Why Does `BiCaR-Shared` Beat `BiCaR-Hier` on Retrospective LODO (`S1`)?
When the *prompts themselves* change (e.g., short coding prompts on `MBPP` or Chinese prompts on `Chinese-Eval`), **all LLMs become more expensive or cheaper together**. Our 2-way ANOVA variance check (`fig13b`) shows that on `RouterBench (Ridge)`, **`79.4%`** of the billing surprise is shared across all models (`%Q`) while only **`2.1%`** is model-specific (`%M`). Pooling every receipt into one shared prompt-context model (`BiCaR-Shared`) learns $14\times$ faster with lower estimation variance than splitting observations across $14$ noisy per-model vectors.

### 3. Why Does `BiCaR-Shared` Flip on Later-acquired `FusionBench:mbpp (HistGBR)`—and Why Does `HistGBR` Flatten Quality Gains?
Upgrading the offline cost predictor from linear `Ridge` (`1.68–1.73 ms/q` E2E) to non-linear `HistGBR` (`19.84 ms/q` E2E) already predicts most curved prompt-length cost patterns *before* deployment, cutting total residual variance in half (`0.39` $\to$ `0.177`) and raising unobservable CoT interaction variance (`%E`) to **`62.4%`**. On `FusionBench:mbpp (HistGBR)`, different LLMs shift in **opposite directions** (`0.46x` to `1.06x`): averaging positive and negative shifts cancels out in `BiCaR-Shared` (`-0.177 pp`), whereas `EWMA-PM` tracks each model separately (`+1.330 pp`). Across the other 7 domains, *all* calibrators—even oracle `TrueC-PD` (`+0.195 pp`, `p=0.25`)—have statistically indistinguishable quality gains under `HistGBR` (`p_Holm = 1.0000`), while `Ridge + BiCaR-Shared` runs **`11.5x–11.7x` faster end-to-end**!

### 4. What Was the Locked Simplification Trigger—and Why Did We Treat It as FIRED?
Before running the rescue suites, our protocol promised: *if simple `EWMA-PM` matches or beats complex `BiCaR-Hier-Clip` across shocks, `HistGBR`, and later-acquired `FusionBench` (not blind), simplify instead of clinging to hierarchy.*
- Literally, the hardcoded 4-part AND boolean printed `fired: false` ONLY because one retrospective cell (`S1 HistGBR mixed`) had a noisy mean of `+0.089 pp` (exact `p = 0.7695`, 95% CI `[-0.143, +0.363] pp`—pure statistical noise that flips to **`-0.020 pp`** without dev-tuned `Chinese-Eval`).
- On **every single prospective accuracy test** (`S2B 0/5`, `S2A 2/6`, `S3B 1/4`, `pooled shocks 1/9 p=0.0117`, `FB Ridge mixed 2/8`, `FB HGB mixed`), `BiCaR-Hier-Clip` lost to `EWMA-PM`.
- **Honest scientific verdict:** The trigger **SUBSTANTIVELY FIRED ON ACCURACY**. Reporting *both* the literal boolean (`false`) and our honest statistical judgment (`SUBSTANTIVELY FIRED`)—and retiring `BiCaR-Hier-Clip` as a universal winner—shows maturity that examiners deeply respect.

### 5. Why Is `BiCaR-Hier-Clip` vs `BiCaR-Hier` (`< 0.01 pp` Gap) Still Mentioned?
Across `3,255` paired runs, clipping cross-residuals (`BiCaR-Hier-Clip`) matches unclipped `BiCaR-Hier` identically (`0.00000 pp`) on `90%–100%` of streams. It is **NOT** an accuracy upgrade—it is strictly a **zero-cost mathematical soundness closure** that makes Proposition 4's parameter norm bound unconditionally airtight without circular assumptions.

### 6. Pseudoreplication (`DEFF = 5.0–15.6`) & Holm-Bonferroni in 12th-Grade Language
Imagine measuring the height of **10 students**, but repeating the measurement **90 times per student** (900 rows). Treating those 900 measurements as 900 independent students produces fake tiny p-values like $p = 10^{-43}$! That illusion is **pseudoreplication** (`Design Effect DEFF = 5.0–15.6`). Fixing it means averaging all runs inside each domain/model first (`n=10` domains, `n=8` later-acquired domains, `n=5/4/9` shock models). And **Holm-Bonferroni** adjusts p-values whenever you run multiple tests in the same family so you don't get fooled by lucky false positives—which is why we retracted all old stream-level p-values and wired `holm_bonferroni()` actively into our analyzer (`Table 11`).

### 7. Solving the `FusionBench deepseek-r1` `0.302x` Cost Mystery
In `FusionBench`, `deepseek-r1`'s `cost` column was `0.302x` of `prompt_tokens * input_price + completion_tokens * output_price`. Forensics proved to machine precision (**`8.67e-19` USD** across all `6,286` rows) that the upstream authors updated `cost` to DeepSeek's official **`$0.55` in / `$2.19` out** rates while leaving stale Together AI **`$3.00 / $7.00`** metadata columns behind. Suite 3A never used the stale columns (`100%` unaffected), and a leak-free train-only 2-parameter OLS sensitivity check on Suite 3B recovered exact `$0.55/$2.19` on all 3 splits—making `EWMA-PM` beat `BiCaR-Hier-Clip` by even *more* (`-0.042 pp` vs `-0.034 pp`).

### 8. Why "Strict Hard Budget Caps" Are Mathematically Impossible Ex-Ante (Proposition 5)
Think of sending a friend to a restaurant with a `$10` budget when menu prices aren't finalized until *after* eating. Even if you guess the meal costs `$3`, if the waiter brings a `$8` surprise bill (like a single `$0.523` `Gpt-5.6-sol` Chain-of-Thought call consuming **`79.4%`** of an entire 400-query budget!), total spend jumps to **`1.686x B`** before your guard can react. That is why we retracted our old `max 1.063` / "strict hard cap" wording, renamed the mechanism a **soft ex-ante reserve guard**, and proved Proposition 5: strict hard caps require provider-side `max_tokens` limits or prepaid account hard stops.

### 9. Why `AutoBench-2026-10` Shows Zero Calibrator Gain (`corr(C,Q) < 0`)
On modern reasoning benchmarks (`AutoBench-2026-10`, 20 Oct-2026 models), **`19 out of 20` LLMs have negative within-model correlation between cost and correctness** (`mean r = -0.2085`). Why? Because when a reasoning LLM gets confused on a hard question, it spirals into a huge Chain-of-Thought monologue, burns tons of tokens, and *still* gets the answer wrong! Fixing Suite 4A's in-sample `lam0` split bug with a clean 50/15/35 validation split confirms identical null calibrator gains and `1.39x–1.66x` tail overruns.

### 10. Passive Zero-Exploration Price-Cut Blindness (`S2A`)
Suppose an expensive 5-star restaurant cuts its prices by 70% today. If your router stopped sending anyone there last month because it was too expensive, **you will never receive a new receipt from it**—so you never discover the sale! That is why on `S2A token_multi_provider_revision` (where expensive arms get price cuts), ALL passive calibrators lose `-0.08` to `-0.71 pp` (`Receipt-Scalar -0.082 pp`) vs `PD-Base` while oracle `TrueC-PD` gains `+0.995 pp`. Passive calibration automatically catches price *hikes* on active arms, but needs explicit exploration or provider tariff push updates to catch price *cuts* on inactive arms.

### 11. Exact Novelty Boundary (What We Claim vs. What We Explicitly Credit)
- **Explicitly Credited Prior Art (NOT claimed as new):** Discounted forward-Gram ridge = `D-LinUCB` (Russac et al., NeurIPS 2019), `EFRA` (Salgado et al., 1988), Leaky RLS (Horita et al., 2004), `GF-RLS` (Lai & Bernstein, IEEE TAC 2024); per-model EWMA = standard smoothing & vLLM pool self-calibration (Chen et al., 2026); shared+per-arm additive updates = `Hybrid LinUCB` (Li et al., 2010) & additive backfitting (Buja et al., 1989). That is why discounted-Gram stability is stated cleanly as **Proposition 4** (plus **Corollary 4.1**).
- **Genuinely Original Thesis Contributions:** (1) **Theorem 1** (KKT Impossibility of heterogeneous cost shifts in 100% label-free budgeted routing + $L \ll 1/\eta$ burst boundary), (2) the **first-principles Gauss-Seidel leakage & 2-way ANOVA explanation** of why `EWMA-PM` and `BiCaR-Shared` specialize across regimes while coupled `BiCaR-Hier` underperforms (`Diag 1` seed-0 bleed `0.7931` vs `0.2005` nats), (3) **Proposition 5** (Ex-Ante Hard-Cap Impossibility + `Diag 5` exploratory `train_p99_guard` `1.686x -> 1.132x` + `Diag 6` `T=6,000` Joseph/UnbRLS collapse vs `Chol-Reg-RLS` `0.38347`), and (4) the **Holm-corrected 4-benchmark regime-boundary deployment map** across `24,025` prospective method-runs (`3,395` streams) + `Diag 3` unconfounded common-support MAE (`10/10` S1 Ridge, `p=0.00195`) + `Diag 7` unseen-5 `FB` (`5/5, p=0.0625`) vs global 42-test Holm (`0.3281`).

### 12. Your Golden One-Minute Viva Closing Pitch
> *"Sir/Ma'am, the central lesson of this dissertation is both geometric and practical. Geometrically, Theorem 1 proves why no scalar shadow price can cure heterogeneous cost shifts in 100% label-free online routing. Empirically, when we subjected our own hierarchical algorithm `BiCaR-Hier` to later-acquired `FusionBench` (not blind) validation and Holm-corrected testing against simpler baselines, our locked simplification trigger fired: 2-scalar `EWMA-PM` beats `BiCaR-Hier` on tariff shocks (`8/9` models, `p=0.0117`) because of `3.4x–3.74x` faster forgetting and Gauss-Seidel intercept leakage ($0.4335 p_1 \Delta$), while shared `BiCaR-Shared` beats `EWMA-PM` on linear-backbone shared prompt shifts at `1.69 ms/q` (`11.7x` faster than `HistGBR 19.84 ms/q`). Rather than forcing complexity to win, we proved the exact regime boundaries where simple specialists win and where online billing calibration hits fundamental limits."*
