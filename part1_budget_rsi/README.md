# Part 1: Budget RSI, scoring edits before running them (labs 10.03–10.05) · Method 1 of 3

Paper: *Recursive Self-Improvement on a Budget: Scoring Code Edits Before They Run*, arXiv:2610.29121.

| Lab | File | Command |
|---|---|---|
| 10.03 Run the demo | course demo (audited in part 0) + my faithful re-implementation | `python part1_budget_rsi/budget_rsi.py` |
| 10.04 Analyse the scoring mechanism | coefficient ranking printed at the end of `budget_rsi.py` (named-feature readout) | same |
| 10.05 Extend to my own edits | `budget_rsi_extend.py` | `python part1_budget_rsi/budget_rsi_extend.py` |

## How the code maps to the paper
- `common/scaffold.py`: the scaffold is a real Python file (`render_source`). An edit changes it, `unified_diff` shows the diff, and `load_source`/`evaluate` actually execute it.
- `calibrate()`: 48 edits from the root, plus 2 from each of 24 first-generation children (96 labels on the 16-line fit split). The 24 parents are scored on the 48-line steering split.
- `Readout`: `full` = (R_par, 8 random-projection coordinates of a hashed diff embedding); `ablation` = R_par only; `named` = lab 10.04's eight interpretable counts.
- `run_readout()`: archive of 4, 24 keep steps, 8 proposals per step, expand the top score, return the earliest node with maximal steering count.
- `run_hgm()`: Thompson sampling on clade steering counts with the same evaluation budget (3,888).

## Results (12 runs, held-out 100 lines; `outputs/budget_rsi_run.txt`, `outputs/budget_rsi_results.png`)

| Method | Held-out % (mean ± SD) |
|---|---|
| Root | 13.0 ± 0.0 |
| Calibration best | 19.2 ± 2.7 |
| **HGM (budget-matched)** | **51.2 ± 7.7** |
| HGM, 24 expansions (diagnostic, not matched) | 26.5 ± 11.0 |
| Parent-rate ablation | 21.2 ± 3.6 |
| Full readout (diff embedding) | 23.5 ± 4.3 |
| Readout, 8 named features | 27.1 ± 6.6 |

- Readout − ablation = **+2.25 pts [−0.25, +5.08]**. Same direction as the paper (+2.83 on GPT-4o HumanEval+), but not significant here.
- Readout − HGM = **−27.67 pts [−32.17, −23.00]**. The paper's edge over HGM did **not** transfer. 70% of the readout's budget is spent before the first keep step, and this domain needs many sequential edits. At equal expansions (24) the two select about equally well.
- CV Spearman of the readout: −0.23 … +0.35 (paper: 0.18 … 0.34).
- **Lab 10.04 coefficient ranking (named features):** `parent_rate` dominates (+0.53); then rules reordered (−0.07), regex size added (+0.06), rules added/removed (≈ −0.05). Line counts, alias lines and flags are near zero. Interpretation: in my domain, *which* rule is added matters, and line counts can't see that. That is why the paper embeds the diff text instead.

## Lab 10.05: my own edits (`outputs/extend_run.txt`, `outputs/extend_training_size.png`)
- Lab recipe (10 edits, train on 3): all 3 training labels were 0, so the scorer is flat and its pick equals random. **Three labels are not enough.**
- Training-size curve (200 repeats): Spearman 0.15 (n=3) → 0.28 (n=10) → 0.51 (n=50). The selected edit's gain goes from −0.003 to +0.018, while the best available is ≈ +0.116. **Scoring helps, but only once it has dozens of labels, and it stays far from oracle.**
- Lab quiz Q1 (features uncorrelated with quality → no better than random) is exactly what happens at n ≤ 5.

## Video script, Part 1 (~10 min)
1. **0:00** Show the paper's idea in one sentence: predict an edit's value from its diff before paying to run it.
2. **0:45** `common/scaffold.py`: show `render_source`, then run the 3-edit diff demo (`propose_edit` + `unified_diff`). Point out the neutral rule names so the diff doesn't leak which rule is correct.
3. **2:30** Walk through `budget_rsi.py` top to bottom: splits, `calibrate`, `Readout.x` (random projection), `run_readout` keep steps, `run_hgm`. Point to the `Budget` counter that keeps budgets matched.
4. **5:00** Run `python part1_budget_rsi/budget_rsi.py`. Read the per-run lines, then the table and the paired CIs.
5. **6:30** Explain the surprise: HGM wins at matched budget. Point to the "70% spent before first keep step" line and the 24-expansion diagnostic row.
6. **7:30** Lab 10.04 coefficient table.
7. **8:15** Run `budget_rsi_extend.py`: step A (degenerate with 3 labels) and step B (curve). Show the PNG.
8. **9:30** Claim vs. my evidence, in one sentence each.
