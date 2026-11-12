"""
Lab 10.07 — Analyse the diagnostic probes.

Counts how often each anomaly type fired (from so_rsi.py's saved results), which
probe it triggered, what the probe found and which intervention it supported
(from the persisted inquiry memory of seed 0).

Run after so_rsi.py:  python part2_so_rsi/analyze_probes.py
"""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
res = json.load(open(os.path.join(OUT, "so_rsi_results.json")))
mem = json.load(open(os.path.join(OUT, "inquiry_memory_seed0.json")))

print("=" * 72 + "\nLab 10.07 — anomaly counts per run (mean over 10 runs, edit attempts only)\n" + "=" * 72)
print(f"{'method':32s} {'recurrence':>11} {'opposing':>9} {'mismatch':>9}")
for k, bs in res["behaviour"].items():
    print(f"{k:32s} {np.mean([b['recurrence'] for b in bs]):11.1f} {np.mean([b['opposing'] for b in bs]):9.1f} "
          f"{np.mean([b['mismatch'] for b in bs]):9.1f}")

print("\nSO-RSI seed 0 — inquiry memory (persisted JSON records)")
for m in mem:
    print(f"\n{m['id']}  symptom={m['symptom']}  triggered_by={m['triggered_by']}  status={m['status']}")
    print(f"   question   : {m['question']}")
    print(f"   hypotheses : {m['hypotheses']}")
    for p in m["probes"]:
        detail = {k: v for k, v in p.items() if k not in ("round", "probe")}
        print(f"   probe r{p['round']:02d} {p['probe']:18s} {json.dumps(detail, default=str)[:150]}")
    print(f"   intervention (G): {m.get('candidate')}   refuted: {m['refuted']}")

TABLE = [
    ("recurrence", "same symptom targeted twice in a row, nothing fixed",
     "stage_replay / residual_analysis / unit_ratio / alias_scan",
     "cause sits in a different component than the symptom (e.g. lowercasing in preprocess shows up as a wrong *service*)"),
    ("opposing", "a setting is moved back to a value already tried for the same symptom",
     "residual_analysis -> isolation_check",
     "no single global value can satisfy every line (per-line tz offsets, dd/mm vs mm/dd) -> needs a structural edit"),
    ("mismatch", "the edit was predicted to fix >=1 targeted failure with no regressions, and did not",
     "first probe for that symptom",
     "the editor's model of the component is wrong; probing stops it from repeating the same bet"),
]
print("\n\nAnomaly type | what triggers it | probe launched | why the probe's recommendation addresses the root cause")
for row in TABLE:
    print(" | ".join(row))
