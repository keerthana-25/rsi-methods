# Part 2: SO-RSI, diagnose before patching (labs 10.06–10.08) · Method 2 of 3

Paper: *Second-Order Problem Solving for Recursive Self-Improvement in Formal Verification*, arXiv:2610.05701.

| Lab | File | Command |
|---|---|---|
| 10.06 Run the demo | course demo (audited in part 0) + my re-implementation | `python part2_so_rsi/so_rsi.py` |
| 10.07 Analyse diagnostic probes | `analyze_probes.py` (reads the saved results + inquiry memory) | `python part2_so_rsi/analyze_probes.py` |
| 10.08 Apply to a debugging task | `debugging_session.py` (5 real fix attempts + retrospective scan) | `python part2_so_rsi/debugging_session.py` |

## The workflow and its planted defects (`workflow.py`)
5 components: preprocess → extractor → timestamp → unit → level. The initial workflow scores 0% and contains four defects whose **symptoms show up somewhere other than their cause**:
- D1 `lowercase_line=True` appears as wrong *service* names, unparsed lines and wrong levels.
- D2 `tz_mode=fixed:-480`: every timestamp is off, and JSON lines carry their own offsets.
- D3 `date_order=mdy` (global): Java logs are dd/mm while US logs are mm/dd.
- D4 `unit_mode=fixed:ms`: "1.2s" and klog micro-seconds are misread.

Both methods use **the same edit space and the same 40-unit budget**. A probe costs as much as a dev evaluation.
The first-order editor proposes structural edits less often (prior 0.1 vs 1.0). This is my modelling assumption, based on the paper's observation that 64% of logged attempts were direct repairs.

## Results (10 runs, held-out 300 lines; `outputs/so_rsi_run.txt`, `outputs/so_rsi_results.png`)

| Method | Held-out % | recurrence | opposing | mismatch | label mix |
|---|---|---|---|---|---|
| Initial workflow | 0.0 | | | | |
| Naive RSI | 43.9 ± 17.0 | 12.4 | 11.6 | 29.5 | F 100% |
| **SO-RSI** | **100.0 ± 0.0** | 0.0 | 0.5 | 4.5 | F 32% · I 47% · G 21% |
| SO-RSI w/o executable probes | 86.2 ± 14.6 | 15.3 | 0.3 | 26.5 | F 59% · H 41% |
| SO-RSI w/o persistent memory | 38.7 ± 13.9 | 8.1 | 4.0 | 15.1 | F 61% · I 39% |

**How to read this honestly**
- The +56-point gap is a property of **my planted environment**: defects designed so that symptom patches miss. It shows the mechanism works when that premise holds. It is not evidence for the paper's +21.8 / +25.8.
- The w/o-probes ablation is close (86.2) because each symptom has only 3–4 hypotheses, so guessing is cheap. Probes pay off most when the hypothesis space is larger.
- The w/o-memory ablation is *worse* than naive. My version wipes memory every round and allows one investigation step per round, so a 2-step investigation never finishes and probes just consume budget. The paper's ablation still beat naive (60.9 vs 49.4), so mine is the harsher variant.
- SD is 0 for SO-RSI because, once investigations start, the probes are deterministic.

**Development history (kept for transparency).** My first version gave every method 0%: no single edit could raise the all-fields-correct count, so nothing was ever accepted. I changed dev-time acceptance to field-level correctness (counting passing assertions) for **all** methods; held-out stays strict. A second bug was in *my* exception-trace probe, which cut error messages at the first quote and hid "does not match format". SO-RSI plateaued at 88.9% until I fixed it. Both fixes are in the code comments.

## Lab 10.07: probes (`outputs/analyze_probes_run.txt`, `outputs/inquiry_memory_seed0.json`)
| Anomaly | Triggered by | Probe launched | Why the recommendation hits the root cause |
|---|---|---|---|
| recurrence | same symptom targeted twice, nothing fixed | stage_replay / residual / unit_ratio / alias_scan | the cause lives in another component (lowercasing in *preprocess* shows up as a wrong *service*) |
| opposing | a setting returns to a value already tried | residual_analysis → isolation_check | no single global value fits every line (per-line tz, dd/mm vs mm/dd), so a structural edit is needed |
| mismatch | predicted "≥1 fix, no regressions" was false | first probe for that symptom | the editor's model of the component is wrong; probing stops repeated bets |

From seed 0's memory: stage replay showed `lowercase_line=False` fixes 67 of the failing lines (the other preprocess flags fixed 0). Residual analysis found 108 lines off by exactly −330 min plus several other offsets, pointing to per-line offsets. Unit ratios of 1000 and 0.001 pointed to suffix parsing.

## Lab 10.08: my debugging session (`outputs/debugging_session_run.txt`)
A real failing test (Java timestamp → UTC). Attempts 1–4 were first-order timezone tweaks. The retrospective scan flags **recurrence** (the same 3 tests fail 1→2→3→4), **opposing** (attempt 4 returns the tz shift to 0h) and **mismatch** (each attempt expected 3/3 and got 0/3). One residual probe showed a 237-day error explained exactly by a day/month swap. Attempt 5 (dd/mm) passes 3/3.

## Video script, Part 2 (~10 min)
1. **0:00** First-order vs second-order in one line each. Recall from part 0 that the course demo hard-codes its result.
2. **1:00** `workflow.py`: show the 4 planted defects and why each symptom is misleading. Run the snippet showing initial 0% vs ideal 100%.
3. **2:30** `so_rsi.py`: show `first_order_edit`, the `Log.add` detectors, the probes, the inquiry-memory dict, and the round policy (probe → isolation_check → G).
4. **5:00** Run it. Read the table, then scroll the **seed-0 round-by-round trace** live: F rejected → I stage_replay → I isolation → G accepted, and so on.
5. **7:00** Honest-reading bullets: planted environment, the near-tie with w/o probes, the harsh memory ablation, and the two development bugs.
6. **8:00** Run `analyze_probes.py` and show one memory record.
7. **9:00** Run `debugging_session.py`: my own thrash, then the probe, then the fix.
