"""
Lab 10.17 — Analyse the new RSI metrics, measured on MY runs where possible.

  Steering-split solve rate (Budget RSI)  -> how well does it predict held-out?
                                              (and how optimistic is it after selection?)
  RSI-Index (RSIGym)                      -> see rsi_index.py
  Swarm diversity (SwarmRSI)              -> does diversity track progress?
  Recursive Learnability (R2Orch)         -> toy version: p(1-p) learnability of a
                                              task set under the current policy,
                                              comparing Self-HPO's random search set
                                              with its 'hard task' search set.
NOTE: R2Orch's exact definition was not available to me; p(1-p) is my stand-in
for "tasks with diverse outcomes" and is labelled as such.

Run (after parts 1-4):  python part5_environments_metrics/metrics.py
"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    print("=" * 72 + "\nLab 10.17 — metrics measured on my runs\n" + "=" * 72)
    b = json.load(open(os.path.join(ROOT, "part1_budget_rsi/outputs/budget_rsi_results.json")))["runs"]
    steer, held = [], []
    for r in b:
        for m in ["ablation", "full", "named", "hgm"]:
            steer.append(100 * r[m]["steer"] / 48); held.append(r[m]["held"])
    steer, held = np.array(steer), np.array(held)
    print("\n1) Steering-split solve rate of the RETURNED node vs its held-out rate (48 nodes)")
    print(f"   Spearman {spearmanr(steer, held).correlation:+.2f};  mean steering {steer.mean():.1f}% vs held-out "
          f"{held.mean():.1f}%  -> optimism after selection {steer.mean() - held.mean():+.1f} pts")

    from part3_scaling_coordination import swarm as SW
    print("\n2) Swarm diversity vs best dev score, full swarm, 10 seeds x 10 cycles")
    d, s = [], []
    for seed in range(10):
        _, hist, _ = SW.run(seed, "full")
        for sc, dv in hist:
            s.append(sc); d.append(dv)
    print(f"   Spearman(diversity, best dev score) = {spearmanr(d, s).correlation:+.2f} "
          f"(diversity first rises with exploration, then falls when recombination copies the winners)")

    from part4_adaptive_workflows import self_hpo as H
    rng = np.random.default_rng(0)
    W, h = H.init_policy(0), dict(H.SEED_HARNESS)
    search = [H.TRAIN[i] for i in rng.choice(len(H.TRAIN), 300, replace=False)]
    h, _ = H.h_step(W, h, search, rng)
    W, hard, _ = H.p_step(W, h, rng)
    def learnability(tasks):
        prs = []
        for t in tasks:
            p = np.mean([H.rollout(W, h, t, rng)[0] for _ in range(8)])
            prs.append(p * (1 - p))
        return np.mean(prs), np.mean([x > 0 for x in prs])
    rnd = [H.TRAIN[i] for i in rng.choice(len(H.TRAIN), len(hard), replace=False)]
    lr, fr = learnability(rnd)
    lh, fh = learnability([H.TRAIN[i] for i in hard])
    print("\n3) Learnability p(1-p) of a task set under the policy after Self-HPO round 1 (stand-in for R2Orch)")
    print(f"   random tasks (n={len(rnd)})        mean p(1-p) {lr:.3f}; share with mixed outcomes {fr:.0%}")
    print(f"   'hard' never-resolved tasks (n={len(hard)}) mean p(1-p) {lh:.3f}; share with mixed outcomes {fh:.0%}")
    print("   -> hard tasks are informative for HARNESS search (they expose failure modes) but give the")
    print("      policy almost no RL signal: the two loops want different task sets.")

    print("\nMetric | problem it solves | when useful | limitation (seen in my runs)")
    rows = [
        ("Steering-split solve rate", "cheap proxy to rank/return nodes without touching held-out",
         "selection inside a search loop", "optimistic after max-selection; 48 tasks is coarse"),
        ("RSI-Index", "compares gains across benchmarks of different difficulty",
         "summarising a system over many benchmarks", "undefined at ceiling; small regressions near ceiling dominate"),
        ("Swarm diversity", "detects premature convergence of a population",
         "tuning recombination pressure", "says nothing about quality; falls exactly when recombination works"),
        ("Recursive Learnability (p(1-p) stand-in)", "picks tasks that give learning signal",
         "curriculum for RL / self-play", "hard tasks for one loop are useless tasks for the other"),
    ]
    for r in rows:
        print(" | ".join(r))


if __name__ == "__main__":
    main()
