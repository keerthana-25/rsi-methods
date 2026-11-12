# Part 4: Adaptive workflows, RSIFlow and Self-HPO (labs 10.12–10.14) · Method 3 of 3

| Lab | File | Command |
|---|---|---|
| 10.12 Compare workflow adaptation | this README (below) | read |
| 10.13 RSIFlow meta-agent | `rsiflow.py` | `python part4_adaptive_workflows/rsiflow.py` |
| 10.14 Self-HPO alternation | `self_hpo.py` (**method 3**) | `python part4_adaptive_workflows/self_hpo.py` |

## Lab 10.12: RSIFlow vs Self-HPO
Source status: Self-HPO verified (arXiv:2610.22791). **RSIFlow (arXiv:2610.21791) could not be found online**; its column uses the course description.

| Aspect | RSIFlow (course description) | Self-HPO (paper) |
|---|---|---|
| What changes | the routing of improvement steps (workflow orchestration) | harness **and** policy weights |
| Signal | bottleneck profile + execution feedback | failed trajectories (H-step), binary verifier reward (P-step) |
| Iteration | continuous re-routing every cycle | strict alternation H, P, H, P |
| **Prefer when** | weights can't change; many improvement operators; bottleneck attribution is reliable | you can train the policy; failures shift as the policy learns |
| **Watch out** | attribution misleads when defects interact (seen in 10.13) | high variance; hard tasks starve RL of signal (seen in 10.17) |

## Lab 10.14 / Method 3: Self-HPO results (`outputs/self_hpo_run.txt`, `outputs/self_hpo_results.png`)
Policy: softmax-linear choice among 19 parsing templates. Harness: strip ANSI/whitespace, uppercase levels, alias table, validator, 0–2 retries. 5 seeds.

| Method | test % | shifted mix % | pass@4 test % |
|---|---|---|---|
| Base | 0.9 ± 1.0 | 1.7 ± 2.0 | 7.3 ± 1.5 |
| RLVR (policy-only, 100 updates) | 21.5 ± 2.0 | 28.7 ± 0.9 | 22.1 ± 1.4 |
| Self-Harness (harness-only, 2 H-steps) | 17.9 ± 6.3 | 21.3 ± 12.1 | 42.6 ± 12.6 |
| **Self-HPO (H,P,H,P)** | **63.7 ± 20.6** | **69.8 ± 16.6** | **65.9 ± 22.2** |

- **Synergy:** joint gain +62.8 vs policy-only +20.6 plus harness-only +17.0 = +37.6. Same *kind* of finding as the paper (8.5 vs 6.9 on SWE-Verified), at a very different scale.
- **Why the objects need each other (seed-0 log):** under the seed harness most rollouts score 0, so RLVR drops 1,361 zero-variance groups. Once the H-step adds uppercase + aliases (picked because the policy's own failures were "level-only wrong"), the P-step gets reward signal. Hard tasks then shrink the next search set from 300 to 52.
- **Variance is large** (SD 20.6). The final harness differs by seed (see the "Final harnesses" list), and one bad H-step choice persists.

## Lab 10.13 results (`outputs/rsiflow_run.txt`), 20 cycles × 3 evaluations
| Routing | held-out % | routing mix |
|---|---|---|
| Meta-agent (bottleneck profile × learned step success) | 19.8 ± 2.7 | rule 70% · alias 14% · flag 16% · order 0% |
| Fixed round-robin | 21.0 ± 8.9 | 25% each |
| Random | 25.2 ± 7.2 | ~25% each |

**The meta-agent did worse.** Its profiler attributes most failures to "no rule", so it pours 70% of the budget into `rule_step`. But a new rule rarely helps alone while levels are unmapped (learned success 0.05). This is the same lesson as part 2: attributing symptoms to the nearest step misleads when defects interact.

## Video script, Part 4 (~10 min)
1. **0:00** The 10.12 table.
2. **1:00** `self_hpo.py`: policy (`feats`, `probs`, `rollout` with retries), harness knobs, `p_step` (group-relative advantage, BAR loop, hard-task set), `diagnose`/`h_step` (the policy's failures become candidates), and the four methods.
3. **4:00** Run it. Read the table and synergy line, then the seed-0 alternation log: failure categories, 6 candidates with scores, kept harness, zero-variance groups, hard-task count.
4. **6:30** Discuss variance and the final harnesses per seed.
5. **7:15** `rsiflow.py`: `profile`, routing rule, Beta posteriors. Run it and explain the negative result.
6. **9:15** Takeaway: co-adapting two objects beat either alone; routing on a naive bottleneck signal did not.
