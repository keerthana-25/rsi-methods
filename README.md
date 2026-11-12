# RSI LogSmith: Section 10 (October 2026 Research Studio) codelabs

Assignment: progressively implement the codelabs of **section 10** of the
[RSI course map](https://github.com/dlmastery/simple-coding-harness/blob/main/rsi/COURSE-MAP.md)
(theme 10, *Read and Rebuild October 2026 Research*: 6 groups, 17 labs), on a
problem area of my choosing, demonstrating **three state-of-the-art RSI methods**,
with a code walkthrough and execution video for each part.

## My problem area: LogSmith, self-improving incident-log field extraction
On-call triage needs four fields from every log line: timestamp (UTC), level,
service and latency. Real fleets emit many formats (plain, JSON with tz offsets,
syslog, logfmt epochs, Java dd/mm, US mm/dd 12h, ANSI-coloured, klog
micro-seconds). LogSmith is a parser whose **scaffold, workflow and policy are
improved by RSI loops**. It works well for RSI experiments because:
- the checker is exact and cheap (all four fields must match the ground truth),
- edits are real code/config that actually executes (no simulated success rates),
- it runs on a laptop CPU with no API keys.

The data is **synthetic and seeded** (`common/logdata.py`): a generator draws the
true record, then renders it in one of 8 formats. Nothing is downloaded.

## The three RSI methods I demonstrate (all October 2026, all verified online)
| # | Method | What it changes | Where |
|---|---|---|---|
| 1 | **Budget RSI**, arXiv:2610.29121 | scores scaffold *edits* before running them (linear readout on a diff embedding) | `part1_budget_rsi/` |
| 2 | **SO-RSI**, arXiv:2610.05701 | the *workflow*, after diagnosing *why* failures recur (anomalies → probes → memory → evidence-guided edit) | `part2_so_rsi/` |
| 3 | **Self-HPO**, arXiv:2610.22791 | *harness and policy* together (H-step / P-step alternation, policy proposes harness) | `part4_adaptive_workflows/self_hpo.py` |

I picked these three from section 10's own papers. They are the latest
(Oct 2026), each changes a *different object*, and I could check each one's
protocol against the paper text.

## Section 10 → this repo (one part = one course group = one video)
| Part | Course group | Labs | Main files |
|---|---|---|---|
| [Part 0](part0_reading/README.md) | Read a frontier claim | 10.01, 10.02 | `claim_evidence_analysis.md`, `paper_audits.md`, `audit_original_demos.py` |
| [Part 1](part1_budget_rsi/README.md) | Budget RSI | 10.03, 10.04, 10.05 | `budget_rsi.py`, `budget_rsi_extend.py` |
| [Part 2](part2_so_rsi/README.md) | Second-order diagnostics | 10.06, 10.07, 10.08 | `workflow.py`, `so_rsi.py`, `analyze_probes.py`, `debugging_session.py` |
| [Part 3](part3_scaling_coordination/README.md) | Scaling & coordination | 10.09, 10.10, 10.11 | `leader_follower.py`, `swarm.py` |
| [Part 4](part4_adaptive_workflows/README.md) | Adaptive workflows | 10.12, 10.13, 10.14 | `rsiflow.py`, `self_hpo.py` |
| [Part 5](part5_environments_metrics/README.md) | Environments & metrics | 10.15, 10.16, 10.17 | `rsi_index.py`, `metrics.py` |

Each part's README has the lab mapping, the commands, the observed results, and a
timed **video walkthrough script**.

## Headline results (all produced by the code in this repo)
| Experiment | Result |
|---|---|
| Budget RSI, 12 runs, matched 3,888 evaluations | readout 23.5 ± 4.3 vs parent-rate ablation 21.2 ± 3.6 (+2.25, CI [−0.25, +5.08]); **HGM 51.2 ± 7.7 beats both** |
| SO-RSI, 10 runs, matched 40 units | **100.0 ± 0.0** vs Naive RSI 43.9 ± 17.0; w/o probes 86.2 ± 14.6; w/o memory 38.7 ± 13.9 |
| Self-HPO, 5 seeds | **63.7 ± 20.6** vs policy-only 21.5 ± 2.0, harness-only 17.9 ± 6.3; joint gain +62.8 > +37.6 sum of single gains |
| Leader-follower (10.10) | no gain over independent researchers (20.3 vs 21.2) |
| Swarm (10.11) | component recombination 35.8 ± 9.5 best; guided mutation alone worst (21.2) |
| RSIFlow-style meta-agent (10.13) | worse than random routing (19.8 vs 25.2) |

## What these results do and do not show
- They show each **mechanism** running end-to-end on real executed code, with matched budgets, multiple seeds and the papers' own baselines/ablations.
- They do **not** reproduce any paper's headline numbers. There is no LLM: edit proposers, hypothesis lists and the "policy-as-proposer" are rule-based stand-ins (stated in each file's docstring).
- SO-RSI's large gap comes from an environment where I **planted** defects whose symptoms appear away from their causes (the premise of the paper). It is a mechanism demonstration, not a benchmark.
- Three results went against the method (Budget RSI vs HGM, leader-follower, RSIFlow). I report them as-is.
- Development bugs I found in my own code and fixed are recorded in the part READMEs.

## Problems found in the course material (details in Part 0)
- The SO-RSI demo hard-codes its +20-point gain; its recurrence and opposing detectors compare a trace with itself.
- The Budget RSI demo prints "~88% cost reduction" as a constant, never runs HGM, and builds the label from the scorer's own features.
- Lab 10.04's "8 named diff features" don't match the paper (a random projection of an embedding).
- Lab 10.15's RSI-Index formula has the wrong sign.
- Course summaries cite demo files that don't exist and list the wrong authors for Self-HPO and Terminal-RSI. AReaL-RSI and RSIFlow could not be found online.

## Run everything
```bash
pip install -r requirements.txt        # numpy, scipy, scikit-learn, matplotlib
bash run_all.sh                          # ~1 minute on a laptop CPU; writes partN_*/outputs/
```
Or run any single lab with the command in its part README. All randomness is seeded.

## Videos
| Part | YouTube |
|---|---|
| Part 0: Reading frontier claims | _add link_ |
| Part 1: Budget RSI | _add link_ |
| Part 2: SO-RSI | _add link_ |
| Part 3: Scaling & coordination | _add link_ |
| Part 4: Adaptive workflows / Self-HPO | _add link_ |
| Part 5: Environments & metrics | _add link_ |

## Sources
- Course map: https://github.com/dlmastery/simple-coding-harness/blob/main/rsi/COURSE-MAP.md
- Budget RSI: https://arxiv.org/abs/2610.29121 · SO-RSI: https://arxiv.org/abs/2610.05701 · Self-HPO: https://www.emergentmind.com/papers/2610.22791
- SwarmRSI: arXiv:2610.20431 · RSIGym: arXiv:2610.10310 · Terminal-RSI: arXiv:2610.22192 · R2Orch: arXiv:2610.22740
