# Lab 10.01 — Claim vs. evidence: Budget RSI (arXiv:2610.29121)

Sources: the paper's arXiv HTML (arxiv.org/html/2610.29121), the course summary
(`12_october_2026_papers/PAPER_SUMMARIES.md`), and the course demo, which I ran
and audited in `audit_original_demos.py` (output in `outputs/audit_original_demos.txt`).

## Claim 1: the readout returns a better agent than the parent-rate ablation

| | |
|---|---|
| **Supporting experiment** | Table 1, 12 runs per cell. GPT-4o on HumanEval+: 87.0 ± 2.70 (full readout) vs 84.2 ± 2.66 (parent-rate ablation). Paired gain +2.83 points, 95% interval [0.65, 5.01]. |
| **Conditions that limit it** | Claude Sonnet 4.5 on HumanEval+ gives +1.25 over the ablation, and that interval includes zero. Against HGM on GPT-4o HumanEval+ the gain is +1.92 [−0.87, 4.70], which also includes zero. So the claim holds for one generator × benchmark cell, not in general. Only two generators and two benchmarks were tested. |
| **What the course demo preserves / changes** | It preserves the linear form `w·(parent_rate, 8 features)`. It changes almost everything else. The label is generated as a noisy linear function of exactly the scorer's inputs, so the win is built in (+112.5% vs random averaged over 200 seeds). HGM is defined but never run. The comparison is a single pick, not a search. |
| **My adaptation** (`part1_budget_rsi/budget_rsi.py`) | Follows the full protocol on real, executed scaffold edits. Readout vs ablation: **+2.25 points, 95% CI [−0.25, +5.08]**. Same direction as the paper, and like the paper's weaker cells the CI includes zero. |

## Claim 2: a linear readout can rank edits before running them

| | |
|---|---|
| **Supporting experiment** | 4-fold cross-validation on the 96 calibration edits gives Spearman ρ of 0.18–0.34. |
| **Conditions that limit it** | This is a weak correlation by the paper's own numbers. The coefficients are frozen for all 24 keep steps, the fit uses only 96 edits labelled on 16 instances, and the eight coordinates are a random projection of a text embedding (not interpretable features). |
| **What the course demo preserves / changes** | Lab 10.04 lists "8 diff features: lines added, lines deleted, files changed…". The paper does **not** use named features. It embeds the diff (text-embedding-3-small) and projects it onto 8 random directions. |
| **My adaptation** | Same random-projection design on a hashed char-n-gram embedding of the real diff text. CV Spearman ranges from −0.23 to +0.35 (mean +0.08; 1 run undefined). It is weaker than the paper and unstable. Lab 10.05 shows ranking improves with more labels (ρ 0.15 at n=3 → 0.51 at n=50). |

## Claim 3: "on a budget": all methods spend the same checker evaluations

| | |
|---|---|
| **Supporting experiment** | Every method in every run uses 8,496 (HumanEval+) or 9,280 (Polyglot) checker evaluations. HGM spends its budget on 176/144 expansions instead of calibration. |
| **Conditions that limit it** | No wall-clock time, dollars or tokens are reported. The paper's budget claim is **matched cost, not reduced cost**. |
| **What the course demo preserves / changes** | The demo prints "Cost reduction: ~88%" and "~25 minutes" as constants. Neither is measured, and the paper makes no such claim. |
| **My adaptation** | Budgets matched at 3,888 evaluations per run. Here the calibration phase eats **70%** of the budget before the first keep step. HGM, which uses its budget on 80 expansions, reaches **51.2 ± 7.7** vs the readout's **23.5 ± 4.3**. With the same 24 expansions (not budget-matched), HGM gets 26.5 ± 11.0, so per-expansion selection quality is similar. The paper's advantage over HGM did **not** transfer to my domain. My domain's gains need many sequential edits, which rewards search depth over scoring. |

## Takeaway
The headline "87.0% on HumanEval+" is one cell (GPT-4o, HumanEval+). Its
advantage over the ablation is small and significant only in that cell. The
course demo cannot support any of the three claims because its result is built
into its data generator. My laptop adaptation tests the *mechanism* honestly and
gets a mixed answer: a small, uncertain gain over the ablation and a large loss
to HGM at matched budget.
