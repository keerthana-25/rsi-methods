# Part 0: Read a frontier claim (labs 10.01–10.02)

| Lab | What I made | Run / read |
|---|---|---|
| 10.01 Distinguish claim from evidence | `claim_evidence_analysis.md`: three Budget RSI claims × supporting experiment × limits × what the demo/adaptation preserves | read |
| 10.02 Audit an October 2026 paper | `paper_audits.md`: audit tables for Budget RSI, SO-RSI, Self-HPO, plus a source-verification table for all 9 papers | read |
| (supports 10.03 / 10.06) | `audit_original_demos.py` runs the two course demos under controlled conditions | `python part0_reading/audit_original_demos.py` |

`original_demos/` holds unmodified copies of the course demos.
`outputs/budget_demo_run{1,2,3}.txt` and `outputs/sorsi_demo_run{1,2,3}.txt` are three plain runs of each.

## What the audit found (all reproduced by executing the code)
1. **SO-RSI demo:** the +20-point gain is hard-coded (`random() < 0.5` vs `< 0.3`). With every diagnostic switched off, SO-RSI still scores 0.501 vs 0.499 over 5,000 attempts.
2. **SO-RSI demo:** the recurrence detector matches a trace against itself, so it fires on the very first failure. That is why 11–18 of 20 attempts trigger diagnostics instead of the expected 3–5.
3. **SO-RSI demo:** the opposing-edit detector compares the new trace with itself, so "add regularization" followed by "remove regularization" is missed.
4. **Budget RSI demo:** "Cost reduction: ~88%" is a printed constant. The paper reports matched budgets, not savings.
5. **Budget RSI demo:** the HGM selector is defined but never run.
6. **Budget RSI demo:** labels are a noisy linear function of the scorer's own inputs, so the linear scorer wins by construction (+112.5% vs random-average over 200 seeds).

These findings are why parts 1 and 2 re-implement the mechanisms instead of reusing the demos.

## Video script, Part 0 (~8 min)
1. **0:00** Problem framing: section 10 = 6 groups, 17 labs, 9 October-2026 RSI papers. Show `COURSE-MAP.md` theme 10.
2. **0:45** Introduce my problem area, LogSmith (show `python common/logdata.py`: eight log formats, one record each). Say why: a real executable checker, edits that really run, no API keys.
3. **2:00** Run the two course demos as-is; point out they are unseeded and the numbers jump between runs.
4. **3:00** Run `audit_original_demos.py` and walk through A1–A3 and B1–B3 on screen. For each one, show the exact line of code responsible.
5. **5:30** Open `claim_evidence_analysis.md`: claim → evidence → limit → what the adaptation keeps.
6. **7:00** Open the source-verification table in `paper_audits.md`: 7 of 9 papers verified, 2 not found, and the course's author/file errors. Close with: "the demos can't support the headlines, so I rebuilt the mechanisms".
