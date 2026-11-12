# Part 5: Environments and metrics (labs 10.15–10.17)

| Lab | File | Command |
|---|---|---|
| 10.15 Calculate RSI-Index | `rsi_index.py` | `python part5_environments_metrics/rsi_index.py` |
| 10.16 Compare environments | this README (below) | read |
| 10.17 Analyse metrics | `metrics.py` | `python part5_environments_metrics/metrics.py` |

## Lab 10.15 (`outputs/rsi_index_run.txt`)
- **The lab's formula has a sign error.** `(initial − final)/(ideal − initial)` gives **−0.50** on the lab's own example. The "gap closed" definition, `(final − initial)/(ideal − initial)`, gives +0.50.
- 5-benchmark synthetic scenario (numbers I chose for illustration): RSI-Index **+0.242** vs a raw mean of +22.1 pts. A −2-point regression near the ceiling (92→90) costs −0.25 of index, more than its raw size suggests.
- My methods, per log format (8 benchmarks, seed-0 artifacts): **SO-RSI +1.000**, Naive RSI +0.433, Self-HPO +0.666. Self-HPO's seed 0 closes 6 formats completely and stays at 0 on logfmt/plain. One summary number hides that.

## Lab 10.16: Comparing environments
Sources: RSIGym verified (abstract + coverage); Terminal-RSI verified via coverage of arXiv 2610.22192 v3; R2Orch verified (abstract).

| Environment | Key feature | Appropriate when | My closest analogue |
|---|---|---|---|
| RSIGym | Everything-as-a-Service: training, inference, rollout, evaluation and sandbox as reusable services, with Data / Harness / Joint tracks and a shared budget | comparing *research agents* fairly across benchmarks under a fixed spend | my `Budget` counter + RSI-Index across formats |
| Terminal-RSI | terminal tasks with a protected verifier of the final state; alternating Recursive Self-Rewrite (verified trajectories) and Policy-Refine (critic inherited) over 5 stages | training a *single agent's weights* on long-horizon command-line work | the verifier-only reward in Self-HPO |
| R2Orch | self-play on self-chosen tasks; Recursive Learnability rewards tasks with diverse outcomes; Skill Withdrawal removes skills the orchestrator no longer needs | orchestrators/curricula without hand-made task sets | the p(1−p) learnability measure in 10.17 |

## Lab 10.17 (`outputs/metrics_run.txt`), measured on my runs
| Metric | Problem it solves | When useful | Limitation (observed) |
|---|---|---|---|
| Steering-split solve rate (Budget RSI) | rank/return nodes without touching held-out | selection inside a search | Spearman +0.98 with held-out on returned nodes, but **+4.0 pts optimistic** after max-selection |
| RSI-Index (RSIGym) | compare gains across benchmarks of different difficulty | system-level summary | undefined at ceiling; near-ceiling regressions dominate; hides per-benchmark zeros |
| Swarm diversity (SwarmRSI) | detect premature convergence | tuning recombination pressure | Spearman **−0.51** with best score: it drops exactly when recombination works |
| Recursive Learnability (R2Orch; my p(1−p) stand-in) | choose tasks that still produce learning signal | curricula / self-play | Self-HPO's hard tasks: p(1−p) **0.021** vs **0.108** for random tasks; what harness search wants is what RL can't use |

Quiz answer: no single number covers harness, policy, workflow and swarm changes. Each metric above failed in a different way on my own runs.

## Video script, Part 5 (~7 min)
1. **0:00** Run `rsi_index.py`. Show the sign-error line first, then the synthetic table, then the per-format table for my three methods.
2. **2:30** The 10.16 table.
3. **4:00** Run `metrics.py` and explain each of the four findings.
4. **6:00** Wrap the whole course section: what each method changed, what my evidence supports, what remains untested (see the top-level README).
