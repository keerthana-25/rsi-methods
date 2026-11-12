"""
Lab 10.11 — Swarm evolution with mutation and recombination
(SwarmRSI, arXiv:2610.20431: Feedback-Guided Swarm Mutation, Complementary Swarm
Recombination, Recursive Swarm Evolution — paper text itself was not reachable
from this sandbox; mechanism taken from its abstract).

5 agents. Each agent's research state = (hypothesis, implementation, evidence):
  hypothesis     : which log format it believes is the next bottleneck
  implementation : its own parser scaffold (rule list + aliases + flags)
  evidence       : per-format accuracy of its implementation on dev data
Per cycle:
  * Feedback-guided mutation — the agent reads its evidence AND the other agents'
    evidence for its hypothesis format:
       - its rule for that format MATCHES lines but extracts wrong fields
         -> revise the IMPLEMENTATION (swap in another variant / alias / flag)
       - no rule matches the format at all, or another agent already solves it
         -> revise the HYPOTHESIS (move to the swarm's weakest format)
  * Complementary recombination — per format, copy the rule *component* from
    whichever agent handles that format best, even if that agent's overall score
    is low (overall scores can hide useful components).
Ablations (same number of dev evaluations): mutation only; whole-program
crossover (pick parents by overall score); independent random search.
Also reports SWARM DIVERSITY (lab 10.17): mean pairwise Jaccard distance of the
agents' rule sets.

Run:  python part3_scaling_coordination/swarm.py
"""
import copy
import os
import random
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.logdata import FORMATS, make_dataset  # noqa: E402
from common.scaffold import (LEVEL_ALIASES, RULE_LIBRARY, WRONG_ALIASES, evaluate,  # noqa: E402
                             parse_line, root_config, solved)
from part3_scaling_coordination.leader_follower import apply, orientation_edits  # noqa: E402

DEV = make_dataset(200, seed=301)
HELD = make_dataset(300, seed=302)
N_AGENTS, CYCLES = 5, 10


def per_format(cfg, tasks):
    tot, ok, matched = Counter(), Counter(), Counter()
    for t in tasks:
        p, rule = parse_line(cfg, t["line"], return_rule=True)
        tot[t["format"]] += 1
        ok[t["format"]] += solved(p, t["truth"])
        matched[t["format"]] += rule is not None
    return {f: (ok[f] / tot[f], matched[f] / tot[f]) for f in tot}


def diversity(agents):
    sets = [frozenset(r["name"] for r in a["impl"]["RULES"]) | frozenset(a["impl"]["LEVEL_MAP"].items()) for a in agents]
    d = [1 - len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:]]
    return float(np.mean(d))


def mutate(agent, swarm_evidence, rng, guided=True):
    ev = agent["evidence"]
    fmt = agent["hyp"]
    acc, match = ev.get(fmt, (0, 0))
    others_best = max(a[fmt][0] for a in swarm_evidence)
    if guided and (acc >= 0.99 or (match < 0.05 and others_best > acc)):
        weakest = min(FORMATS, key=lambda f: max(a[f][0] for a in swarm_evidence) + rng.random() * 1e-3)
        agent["hyp"] = weakest                                   # hypothesis revision
        return "hypothesis", weakest
    pool = orientation_edits(agent["impl"], fmt if guided else rng.choice(FORMATS))
    e = rng.choice(pool)
    agent["impl"] = apply(agent["impl"], e)                     # implementation revision
    return "implementation", e


def recombine_components(agents, rng):
    """Complementary recombination: best component per format, from any agent."""
    child = copy.deepcopy(agents[0]["impl"])
    child["RULES"] = []
    for f in FORMATS:
        donor = max(agents, key=lambda a: (a["evidence"][f][0], rng.random()))
        if donor["evidence"][f][0] > 0:
            p, _ = None, None
            for r in donor["impl"]["RULES"]:
                if r["fmt"] == f and r["name"] not in [x["name"] for x in child["RULES"]]:
                    child["RULES"].append(copy.deepcopy(r))
                    break
    # aliases + flags: majority vote of agents weighted by overall score
    best = max(agents, key=lambda a: a["score"])
    for k in ["STRIP_ANSI", "STRIP_WS", "UPPERCASE_LEVELS"]:
        child[k] = best["impl"][k]
    for a in agents:
        for k, v in a["impl"]["LEVEL_MAP"].items():
            if k in LEVEL_ALIASES and LEVEL_ALIASES[k] == v:
                child["LEVEL_MAP"][k] = v
    if not child["RULES"]:
        child["RULES"] = copy.deepcopy(best["impl"]["RULES"])
    return child


def crossover_whole(agents, rng):
    a, b = sorted(agents, key=lambda x: -x["score"])[:2]
    child = copy.deepcopy(a["impl"])
    cut = rng.randint(0, len(b["impl"]["RULES"]))
    for r in b["impl"]["RULES"][:cut]:
        if r["name"] not in [x["name"] for x in child["RULES"]]:
            child["RULES"].append(copy.deepcopy(r))
    return child


def run(seed, mode):
    rng = random.Random(seed)
    agents = [{"hyp": rng.choice(FORMATS), "impl": root_config()} for _ in range(N_AGENTS)]
    evals, hist = 0, []
    for a in agents:
        a["evidence"] = per_format(a["impl"], DEV); a["score"] = evaluate(a["impl"], DEV); evals += 1
    for cyc in range(CYCLES):
        sw = [a["evidence"] for a in agents]
        for a in agents:
            old = copy.deepcopy(a)
            if mode == "random":
                e = rng.choice(orientation_edits(a["impl"], rng.choice(FORMATS))); a["impl"] = apply(a["impl"], e)
            else:
                mutate(a, sw, rng, guided=True)
            a["evidence"] = per_format(a["impl"], DEV); a["score"] = evaluate(a["impl"], DEV); evals += 1
            if a["score"] < old["score"]:                       # keep a mutation only if it does not hurt
                hyp = a["hyp"]; a.update(old); a["hyp"] = hyp
        if mode in ("mutation", "random"):                       # budget match: one extra mutation per cycle
            a = rng.choice(agents); old = copy.deepcopy(a)
            if mode == "random":
                a["impl"] = apply(a["impl"], rng.choice(orientation_edits(a["impl"], rng.choice(FORMATS))))
            else:
                mutate(a, [x["evidence"] for x in agents], rng)
            a["evidence"] = per_format(a["impl"], DEV); a["score"] = evaluate(a["impl"], DEV); evals += 1
            if a["score"] < old["score"]:
                hyp = a["hyp"]; a.update(old); a["hyp"] = hyp
        if mode in ("full", "crossover"):
            child = recombine_components(agents, rng) if mode == "full" else crossover_whole(agents, rng)
            cs = evaluate(child, DEV); evals += 1
            worst = min(agents, key=lambda x: x["score"])
            if cs > worst["score"]:
                worst["impl"] = child; worst["score"] = cs; worst["evidence"] = per_format(child, DEV)
        hist.append((max(a["score"] for a in agents) / len(DEV), diversity(agents)))
    best = max(agents, key=lambda a: a["score"])
    return evaluate(best["impl"], HELD) / len(HELD) * 100, hist, evals


def main(n=10):
    print("=" * 72 + "\nLab 10.11 — swarm evolution (mutation + complementary recombination)\n" + "=" * 72)
    modes = {"full": "SwarmRSI-style: guided mutation + component recombination",
             "mutation": "guided mutation only (no recombination)",
             "crossover": "guided mutation + whole-program crossover (by overall score)",
             "random": "independent random edits (no guidance, no sharing)"}
    out = {}
    for m in modes:
        res = [run(s, m) for s in range(n)]
        out[m] = res
    print(f"held-out solve rate over {n} seeds, {N_AGENTS} agents, {CYCLES} cycles (root 12.7%)")
    for m, d in modes.items():
        v = [r[0] for r in out[m]]
        div = np.mean([r[1][-1][1] for r in out[m]])
        print(f"  {d:62s} {np.mean(v):5.1f} ± {np.std(v, ddof=1):4.1f}   final diversity {div:.2f}   evals {out[m][0][2]}")
    print("\nseed 0, full swarm: best dev score / diversity per cycle")
    for i, (sc, dv) in enumerate(out["full"][0][1]):
        print(f"  cycle {i+1:2d}: best dev {sc:5.1%}  diversity {dv:.2f}")


if __name__ == "__main__":
    main()
