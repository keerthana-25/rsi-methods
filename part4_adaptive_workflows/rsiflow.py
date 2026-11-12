"""
Lab 10.13 — Adaptive workflow with a meta-agent (RSIFlow, arXiv:2610.21791 per the
course summary; NOTE: I could not locate this paper online, so this follows the
course's mechanism description: an evolving meta-agent that targets the current
bottleneck and learns from execution feedback).

Improvement workflow = graph of 4 improvement STEPS, each an operator on the
LogSmith scaffold:
  rule_step   : add/replace a parsing rule for a format        (fixes no_parse)
  alias_step  : add a level alias                              (fixes level)
  flag_step   : toggle a preprocessing/normalisation flag      (fixes ansi/ws/case)
  order_step  : move a rule earlier/later                      (fixes shadowing)
Meta-agent per cycle:
  1. PROFILE the bottleneck: attribute every dev failure to the step that owns it
     (no_parse -> rule/flag, level-only -> alias/flag, wrong rule fired -> order).
  2. ROUTE the cycle's budget (3 evaluations) to steps in proportion to
     bottleneck share x the step's learned success rate (Beta posterior).
  3. EVOLVE: update each step's success posterior from the outcome.
Baselines with the same budget: fixed round-robin workflow; random routing.

Run:  python part4_adaptive_workflows/rsiflow.py
"""
import copy
import os
import random
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.logdata import FORMATS, make_dataset  # noqa: E402
from common.scaffold import (LEVEL_ALIASES, RULE_LIBRARY, WRONG_ALIASES, evaluate, failures,  # noqa: E402
                             root_config)

DEV = make_dataset(200, seed=401)
HELD = make_dataset(300, seed=402)
CYCLES, PER_CYCLE = 20, 3
STEPS = ["rule_step", "alias_step", "flag_step", "order_step"]


def step_edit(cfg, step, rng, target_fmt=None):
    c = copy.deepcopy(cfg)
    names = [r["name"] for r in c["RULES"]]
    if step == "rule_step":
        pool = [n for n, r in RULE_LIBRARY.items() if n not in names and (target_fmt is None or r["fmt"] == target_fmt)] \
            or [n for n in RULE_LIBRARY if n not in names]
        if pool:
            n = rng.choice(pool)
            c["RULES"].insert(rng.randint(0, len(c["RULES"])), dict(name=n, **RULE_LIBRARY[n]))
    elif step == "alias_step":
        k, v = rng.choice(list(LEVEL_ALIASES.items()) + list(WRONG_ALIASES.items()))
        c["LEVEL_MAP"][k] = v
    elif step == "flag_step":
        f = rng.choice(["STRIP_ANSI", "STRIP_WS", "UPPERCASE_LEVELS"])
        c[f] = not c[f]
    elif step == "order_step" and len(c["RULES"]) > 1:
        r = c["RULES"].pop(rng.randrange(len(c["RULES"])))
        c["RULES"].insert(rng.randint(0, len(c["RULES"])), r)
    return c


def profile(cfg):
    """Bottleneck attribution of dev failures to workflow steps."""
    share, fmts = Counter(), Counter()
    for f in failures(cfg, DEV):
        fm = f["task"]["format"]
        if f["rule"] is None:
            share["rule_step"] += 1; fmts[fm] += 1
            if fm in ("ansi", "json"):
                share["flag_step"] += 0.5
        elif f["errors"] == ["level"]:
            share["alias_step"] += 1; share["flag_step"] += 0.5
        elif RULE_LIBRARY[f["rule"]]["fmt"] not in (fm,):
            share["order_step"] += 1
        else:
            share["rule_step"] += 0.5; fmts[fm] += 1
    return share, fmts


def run(seed, mode):
    rng = random.Random(seed)
    cfg = root_config()
    post = {s: [1.0, 1.0] for s in STEPS}           # Beta(success, failure) per step
    rr = 0
    routing = Counter()
    for cyc in range(CYCLES):
        share, fmts = profile(cfg)
        for _ in range(PER_CYCLE):
            if mode == "meta":
                w = np.array([(share[s] + 0.1) * rng.betavariate(*post[s]) for s in STEPS])
                step = STEPS[int(np.argmax(w))]
                tgt = fmts.most_common(1)[0][0] if fmts else None
            elif mode == "round_robin":
                step = STEPS[rr % 4]; rr += 1; tgt = None
            else:
                step = rng.choice(STEPS); tgt = None
            routing[step] += 1
            c = step_edit(cfg, step, rng, tgt)
            ok = evaluate(c, DEV) > evaluate(cfg, DEV)
            post[step][0 if ok else 1] += 1
            if ok:
                cfg = c
    return evaluate(cfg, HELD) / len(HELD) * 100, routing, post


def main(n=10):
    print("=" * 72 + "\nLab 10.13 — RSIFlow-style meta-agent routing improvement steps\n" + "=" * 72)
    names = {"meta": "meta-agent (bottleneck profile x learned step success)",
             "round_robin": "fixed round-robin workflow", "random": "random routing"}
    for m, d in names.items():
        res = [run(s, m) for s in range(n)]
        v = [r[0] for r in res]
        rt = sum((r[1] for r in res), Counter())
        mix = " ".join(f"{s.split('_')[0]}:{rt[s]/sum(rt.values()):.0%}" for s in STEPS)
        print(f"  {d:55s} {np.mean(v):5.1f} ± {np.std(v, ddof=1):4.1f}   routing {mix}")
    _, routing, post = run(0, "meta")
    print("\nseed 0 meta-agent learned step success posteriors (mean):")
    for s in STEPS:
        a, b = post[s]
        print(f"  {s:11s} {a/(a+b):.2f}  (from {int(a+b-2)} tries)")
    print(f"\nbudget: {CYCLES} cycles x {PER_CYCLE} evaluations = {CYCLES*PER_CYCLE} per run for every method")


if __name__ == "__main__":
    main()
