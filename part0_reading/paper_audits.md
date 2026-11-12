# Lab 10.02 — Paper audits for the three methods I implemented

The audit template from the lab is filled in for each paper. "Paper's setup" comes
from the paper's own text, checked online on 2026-11-12. "Laptop adaptation" is
what my code actually does.

---

## paper_audit_budget_rsi (arXiv:2610.29121, Darzi, Balija, He)

| Aspect | Paper's setup | Laptop adaptation (`part1_budget_rsi`) | What's preserved |
|---|---|---|---|
| Changed object | Coding agent's scaffold, edited by Claude Sonnet 4.5 / GPT-4o | LogSmith parser scaffold (a real Python file of rules and settings), edited by a random rule-based proposer | Edit → diff → score before running → expand |
| Feedback type | Checker solve counts on fit / steering / held-out splits | Exact-match checker on 16 / 48 / 100 log lines | Same three splits and their roles |
| Evaluation protocol | 96 calibration edits, frozen linear readout on (R_par, 8 random-projection coords), archive 4, 24 keep steps, 12 runs, paired tests vs ablation and HGM | Identical structure; 12 runs; bootstrap paired CI | Whole protocol, including HGM's Beta(1+n_s, 1+n_f) clade sampling |
| Compute budget | 8,496 / 9,280 checker evaluations per run, matched across methods | 3,888 per run, matched (one fit evaluation per label because my checker is deterministic) | Matched-budget comparison |
| Untested assumptions | Other generators and benchmarks; non-linear or refit readouts; larger archives | Real LLM edit distributions; real embedding model | — |

**Untested assumption I would test first:** that the calibration cost pays for
itself. In my domain it doesn't: HGM wins at equal budget. **To test it in the
paper's setting** I would run the readout with fewer calibration edits (e.g. 24, 48)
and give the saved budget to keep steps, to find the break-even point.

---

## paper_audit_so_rsi (arXiv:2610.05701, Jiang, Vempaty, Jagmohan)

| Aspect | Paper's setup | Laptop adaptation (`part2_so_rsi`) | What's preserved |
|---|---|---|---|
| Changed object | Workflow (generation, retrieval, verification, retry policies); weights fixed | LogSmith workflow: preprocess / extractor / timestamp / unit / level components | Second-order edits to workflow components only |
| Feedback type | Execution traces; anomaly check by a lightweight LLM; probes = scripts in an isolated workspace | Attempt log; rule-based anomaly checks; 6 executable probes on an isolated copy of the workflow | Recurrence / opposing / mismatch signals; probes; JSON inquiry memory with H/I/G/U/F labels |
| Evaluation protocol | 3 runs per method; held-out Lean (48) and VCG (46); ablations w/o probes, w/o memory | 10 runs per method; held-out 300 log lines; the same two ablations | Paired comparison + both ablations |
| Compute budget | 24 h outer loop per run; per-task inner limits | 40 units per run (a probe costs the same as a dev evaluation) | Matched budget, probes paid from it |
| Untested assumptions | Other domains, other outer models; comparisons are descriptive, not causal | My defects are **planted** so that symptoms appear away from causes; real-world defect mixes may be friendlier to first-order repair | — |

**Untested assumption I would test first:** that probes are worth their cost when
the hypothesis space is small. In my run the w/o-probes ablation reached 86.2 ± 14.6
(vs 100.0 with probes) because each symptom had only 3–4 hypotheses. **To test it:**
grow the hypothesis lists and measure where untested guessing falls behind.

---

## paper_audit_self_hpo (arXiv:2610.22791, Wei, Yao, Peng, Wang, Wu, Cheng, Meng, Gao)

*Note: the course summary lists "Mingda Zhang et al." as authors. The paper's
author list (verified) begins with Zhepei Wei.*

| Aspect | Paper's setup | Laptop adaptation (`part4_adaptive_workflows/self_hpo.py`) | What's preserved |
|---|---|---|---|
| Changed object | Both policy (Qwen3.5-35B-A3B, RL) and harness (mini-SWE-agent seed) | Both: a softmax-linear template-choice policy (RL) and a 6-knob harness | Two co-evolving objects |
| Feedback type | Binary executable-verifier rewards; failed trajectories feed the H-step | Binary exact-match reward; failed trajectories → failure categories → harness candidates | Failure-conditioned H-step; binary RL reward |
| Evaluation protocol | H-step: 6 candidates scored on the same search set (initially 300 random tasks); P-step: GRPO + BAR, 50 updates; hard tasks = never resolved in any rollout; 2 rounds; baselines Base / RLVR / Self-Harness | Same numbers (6 candidates, 300-task initial search set, 50 updates, 2 rounds, never-resolved → next search set); same three baselines; 5 seeds; in-distribution + shifted-mix test | Algorithm structure and baselines |
| Compute budget | GPU RL; not laptop scale | ~20 s total on CPU | — |
| Untested assumptions | That the policy is a good proposer of its own harness; synergy beyond SWE benchmarks | My "policy as proposer" is a rule that reads the policy's ranked outputs, not an LLM writing code | — |

**Untested assumption I would test first:** whether the *policy* is the right
proposer. Hard tasks are where harness search learns most, but in lab 10.17 they
carry almost no RL signal (mean p(1−p) 0.021 vs 0.108 for random tasks). **To test
it:** swap in an external proposer (the paper does this with Opus 4.8) and compare.

---

## Source verification for all nine section-10 papers

| Paper | Verified online? | Notes vs. the course summary |
|---|---|---|
| Budget RSI 2610.29121 | yes (arXiv HTML) | 8 coordinates are random projections of a diff embedding, not named counts; no cost-reduction claim |
| SO-RSI 2610.05701 | yes (arXiv HTML v2) | Numbers match (+21.8 Lean, +25.8 VCG) |
| Self-HPO 2610.22791 | yes | Course lists the wrong authors |
| SwarmRSI 2610.20431 | abstract only | Mechanism names match |
| RSIGym 2610.10310 | abstract + press | RSI-Index 0.4809 for Opus 5 matches; the lab formula's sign is reversed |
| Terminal-RSI 2610.22192 | press coverage of v3 | Course lists authors "TBD"; paper is Yang et al.; RSR/RPR alternation matches |
| R2Orch 2610.22740 | abstract | Recursive Learnability + Skill Withdrawal match |
| AReaL-RSI 2610.18083 | **not found** | Labs 10.09/10.10 rely only on the course's description |
| RSIFlow 2610.21791 | **not found** | Labs 10.12/10.13 rely only on the course's description |

The course summaries also point to demo files (`03_areal_rsi/mechanism_demo.py`,
`04_rsiflow/workflow_sim.py`, …) that **do not exist** in the repository; only the
two demos in `12_october_2026_papers/01_budget_rsi` and `02_second_order_rsi` exist.
