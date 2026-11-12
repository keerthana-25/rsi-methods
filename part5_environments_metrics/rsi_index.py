"""
Lab 10.15 — RSI-Index (RSIGym, arXiv:2610.10310: "mean fraction of the remaining
performance gap closed").

1. The lab README writes  RSI-Index = mean((initial - final) / (ideal - initial)).
   That sign is reversed relative to the README's own worked example; it is
   checked below. The definition that matches "gap closed" is
       gap_closed_b = (final_b - initial_b) / (ideal_b - initial_b)
       RSI-Index    = mean_b gap_closed_b
2. Lab example (2 benchmarks) and the requested 5-benchmark synthetic scenario.
3. The index applied to MY three RSI methods, using the 8 log formats as the
   benchmarks (seed-0 final artifacts, re-run here), plus per-method single
   benchmark values from the saved result files.

Run (after parts 1-4):  python part5_environments_metrics/rsi_index.py
"""
import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def gap_closed(initial, final, ideal=100.0):
    if ideal == initial:
        return float("nan")             # nothing left to close: undefined
    return (final - initial) / (ideal - initial)


def rsi_index(rows, ideal=100.0):
    return float(np.nanmean([gap_closed(i, f, ideal) for i, f in rows]))


def per_format_rates(run_fn, tasks):
    tot, ok = Counter(), Counter()
    for t in tasks:
        tot[t["format"]] += 1
        ok[t["format"]] += run_fn(t)
    return {f: 100 * ok[f] / tot[f] for f in sorted(tot)}


def main():
    print("=" * 72 + "\nLab 10.15 — RSI-Index\n" + "=" * 72)
    ex = [(50, 75), (20, 60)]
    readme = np.mean([(i - f) / (100 - i) for i, f in ex])
    print(f"README formula on README example : {readme:+.2f}   (README says 0.5 -> sign error)")
    print(f"gap-closed formula, same example : {rsi_index(ex):+.2f}")

    synth = {"SWE-style repair": (17.7, 50.3), "math (AIME-style)": (40.0, 56.7), "log parsing": (12.0, 70.0),
             "tool use": (61.0, 66.0), "near-ceiling QA": (92.0, 90.0)}
    print("\n5-benchmark synthetic scenario (illustrative numbers I chose; not from any paper)")
    for k, (i, f) in synth.items():
        print(f"  {k:20s} {i:5.1f} -> {f:5.1f}   raw +{f - i:5.1f} pts   gap closed {gap_closed(i, f):+.2f}")
    print(f"  RSI-Index = {rsi_index(synth.values()):+.3f}   (raw-point mean {np.mean([f - i for i, f in synth.values()]):+.1f})")
    print("  note: the near-ceiling regression (-2 pts) costs -0.25 of index, more than its raw size suggests")

    print("\nMy three methods, one benchmark each (means from saved results)")
    b = json.load(open(os.path.join(ROOT, "part1_budget_rsi/outputs/budget_rsi_results.json")))["rows"]
    s = json.load(open(os.path.join(ROOT, "part2_so_rsi/outputs/so_rsi_results.json")))
    h = json.load(open(os.path.join(ROOT, "part4_adaptive_workflows/outputs/self_hpo_results.json")))
    rows = [("Budget RSI: full readout", np.mean(b["Root"]), np.mean(b["Full readout (diff embedding)"])),
            ("Budget RSI: HGM", np.mean(b["Root"]), np.mean(b["HGM"])),
            ("SO-RSI", s["initial"], np.mean(s["results"]["SO-RSI"])),
            ("Naive RSI", s["initial"], np.mean(s["results"]["Naive RSI"])),
            ("Self-HPO (test)", np.mean(h["Base"]["test"]), np.mean(h["Self-HPO"]["test"])),
            ("Self-HPO (shifted mix)", np.mean(h["Base"]["shift"]), np.mean(h["Self-HPO"]["shift"]))]
    for k, i, f in rows:
        print(f"  {k:26s} {i:5.1f} -> {f:5.1f}   gap closed {gap_closed(i, f):+.3f}")

    print("\nPer-format RSI-Index (8 log formats as benchmarks, seed-0 artifacts re-run now)")
    from part2_so_rsi import so_rsi as S
    from part2_so_rsi.workflow import INITIAL_WORKFLOW, run as wf_run
    from common.logdata import solved
    wf, _, _ = S.so_rsi(0)
    init = per_format_rates(lambda t: solved(wf_run(INITIAL_WORKFLOW, t["line"]), t["truth"]), S.TEST)
    fin = per_format_rates(lambda t: solved(wf_run(wf, t["line"]), t["truth"]), S.TEST)
    nwf, _, _ = S.naive(0)
    nfin = per_format_rates(lambda t: solved(wf_run(nwf, t["line"]), t["truth"]), S.TEST)
    from part4_adaptive_workflows import self_hpo as H
    W0, h0, _ = H.method_base(0)
    W1, h1, _ = H.method_self_hpo(0)
    hi = per_format_rates(lambda t: H.rollout(W0, h0, t)[0], H.TEST)
    hf = per_format_rates(lambda t: H.rollout(W1, h1, t)[0], H.TEST)
    print(f"  {'format':8s} {'SO-RSI':>15} {'Naive RSI':>15} {'Self-HPO':>15}")
    for f in init:
        print(f"  {f:8s} {init[f]:5.0f}->{fin[f]:4.0f} ({gap_closed(init[f], fin[f]):+.2f}) "
              f"{init[f]:4.0f}->{nfin[f]:4.0f} ({gap_closed(init[f], nfin[f]):+.2f}) "
              f"{hi[f]:4.0f}->{hf[f]:4.0f} ({gap_closed(hi[f], hf[f]):+.2f})")
    print(f"  RSI-Index        SO-RSI {rsi_index([(init[f], fin[f]) for f in init]):+.3f}   "
          f"Naive {rsi_index([(init[f], nfin[f]) for f in init]):+.3f}   "
          f"Self-HPO {rsi_index([(hi[f], hf[f]) for f in hi]):+.3f}")
    json.dump({"synthetic": synth}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "rsi_index.json"), "w"))


if __name__ == "__main__":
    main()
