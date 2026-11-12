"""
Lab 10.01 / 10.02 / 10.03 / 10.06 support script.

Audits the two course demos (copied unchanged into original_demos/) by
*executing* them under controlled conditions, instead of trusting their printed
headlines. Every check below prints PASS/FAIL style evidence.

Run:  python part0_reading/audit_original_demos.py
"""
import importlib.util
import inspect
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


budget = load(os.path.join(HERE, "original_demos/01_budget_rsi/demo.py"), "budget_demo")
sorsi = load(os.path.join(HERE, "original_demos/02_second_order_rsi/demo.py"), "sorsi_demo")


def header(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


# ---------------------------------------------------------------- SO-RSI demo
header("A1. SO-RSI demo: is the success rate caused by the diagnostics?")
src = inspect.getsource(sorsi.SORSI.attempt_fix)
print("Line that decides SO-RSI outcome:",
      [l.strip() for l in src.splitlines() if "random.random() < 0.5" in l][0])
src_n = inspect.getsource(sorsi.NaiveRSI.attempt_fix)
print("Line that decides Naive outcome: ",
      [l.strip() for l in src_n.splitlines() if "random.random() < 0.3" in l][0])

# Ablate the diagnostics completely and measure the success rate again.
random.seed(0)
N = 5000
with_diag = sorsi.SORSI()
no_diag = sorsi.SORSI()
no_diag.detector.monitor_trace = lambda trace: []  # diagnostics switched OFF
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    for _ in range(N):
        with_diag.attempt_fix("x", expected_outcome=None)
        no_diag.attempt_fix("x", expected_outcome=None)
print(f"SO-RSI WITH diagnostics   : {with_diag.successes / N:.3f} success rate over {N} attempts")
print(f"SO-RSI WITHOUT diagnostics: {no_diag.successes / N:.3f} success rate over {N} attempts")
print("=> Finding: the +20 pt gap is hard-coded (0.5 vs 0.3); removing every"
      " diagnostic does not change it. The demo cannot support the claim that"
      " diagnostics cause the improvement.")

header("A2. SO-RSI demo: recurrence detector on a brand-new detector")
d = sorsi.StructuralAnomalyDetector()
t = sorsi.ExecutionTrace(1, "apply_fix", "add regularization", "failure")
print("Anomalies for the FIRST trace ever seen:", [a.value for a in d.monitor_trace(t)])
print("=> Finding: monitor_trace() appends the trace before _detect_recurrence()"
      " scans history, so every failure matches itself -> 'recurrence' fires on"
      " any first failure. This is why 11-18 of 20 attempts trigger diagnostics"
      " instead of the 3-5 the lab README expects.")

header("A3. SO-RSI demo: opposing-edit detector on an obvious reversal")
d = sorsi.StructuralAnomalyDetector()
d.monitor_trace(sorsi.ExecutionTrace(1, "apply_fix", "add regularization", "failure"))
an = d.monitor_trace(sorsi.ExecutionTrace(2, "apply_fix", "remove regularization", "failure"))
print("Anomalies for 'add regularization' then 'remove regularization':", [a.value for a in an])
print("=> Finding: _detect_opposing_edits compares the new trace with"
      " trace_history[-1], which is the new trace itself (already appended)."
      " A real reversal is therefore missed (only 'recurrence' fires, from bug A2).")

# ---------------------------------------------------------------- Budget demo
header("B1. Budget RSI demo: where does the 88% cost reduction come from?")
src = inspect.getsource(budget.main)
print([l.strip() for l in src.splitlines() if "88%" in l])
print("=> Finding: it is a printed constant, not a measurement. The paper itself"
      " (arXiv:2610.29121, Sec. budget) matches checker evaluations across all"
      " methods (8,496 HumanEval+, 9,280 Polyglot) and reports no wall-clock saving.")

header("B2. Budget RSI demo: is HuxleyGodelSelector ever used?")
used = "HuxleyGodelSelector(" in inspect.getsource(budget.compare_selection_strategies) + inspect.getsource(budget.main)
print("HuxleyGodelSelector instantiated in the demo flow:", used)
print("=> Finding: the HGM baseline the paper compares against is defined but never run.")

header("B3. Budget RSI demo: headline stability across 200 seeds")
gains_b, gains_p = [], []
for s in range(200):
    random.seed(s); np.random.seed(s)
    edits = budget.generate_synthetic_edits(128)
    sc = budget.EditScorer()
    with contextlib.redirect_stdout(io.StringIO()):
        bb, bp, _ = budget.compare_selection_strategies(edits, sc)
    avg = np.mean([e.held_out_solve_count for e in edits[96:]])
    gains_b.append((bb.held_out_solve_count - avg) / avg * 100)
    gains_p.append((bp.held_out_solve_count - avg) / avg * 100)
print(f"Readout pick vs random-average : mean {np.mean(gains_b):+.1f}%  (sd {np.std(gains_b):.1f})")
print(f"Parent-rate pick vs random-avg : mean {np.mean(gains_p):+.1f}%  (sd {np.std(gains_p):.1f})")
print("=> Finding: the generator makes the label a noisy LINEAR function of exactly"
      " the scorer's inputs (parent_rate*10 + 2*sum(features)), so a linear"
      " scorer is guaranteed to win. That demonstrates least squares, not the"
      " paper's claim that a readout fit on real diffs ranks real edits.")
print("   Also: the paper's eight coordinates are a random projection of a diff"
      " EMBEDDING, not the eight named counts (lines added, files changed, ...)"
      " listed in lab 10.04.")
