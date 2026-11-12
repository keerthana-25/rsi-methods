"""
Lab 10.05 — Extend the Budget RSI scorer to my own edits.

Task: from a fixed mid-way parser (root + JSON rule), choose which proposed
edit to keep for the goal "parse more incident logs correctly".
  Step A (the lab's literal recipe): 10 proposed edits, evaluate 3, train the
          scorer on those 3, score the other 7, pick the top, compare to random.
  Step B (does training-set size matter?): pool of 300 edits; train on n in
          {3, 5, 10, 20, 50, 100} labelled edits, 200 repeats each, measure
          Spearman(predicted, true) on unlabelled edits and the regret of the pick.
Ridge regression is used because n=3 with 9 features is under-determined.

Run:  python part1_budget_rsi/budget_rsi_extend.py
"""
import os
import random
import sys

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.logdata import make_dataset  # noqa: E402
from common.scaffold import RULE_LIBRARY, evaluate, propose_edit, root_config  # noqa: E402
from part1_budget_rsi.budget_rsi import named_features, NAMED  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
EVAL = make_dataset(200, seed=777)     # labels on 200 tasks -> low label noise


def ridge(X, y, lam=1e-1):
    Xc = np.c_[X, np.ones(len(X))]
    I = np.eye(Xc.shape[1]); I[-1, -1] = 0
    return np.linalg.solve(Xc.T @ Xc + lam * I, Xc.T @ y)


def predict(w, X):
    return np.c_[X, np.ones(len(X))] @ w


def main():
    parent = root_config()
    parent["RULES"].append(dict(name="json_b", **RULE_LIBRARY["json_b"]))
    base = evaluate(parent, EVAL) / len(EVAL)
    rng = random.Random(11)
    pool = []
    for _ in range(300):
        c, desc = propose_edit(parent, rng)
        pool.append((desc, named_features(parent, c), evaluate(c, EVAL) / len(EVAL) - base))
    X = np.array([p[1] for p in pool]); y = np.array([p[2] for p in pool])
    print(f"parent solves {base:.1%} of 200 eval tasks; 300 proposed edits; "
          f"{(y > 0).mean():.0%} help, {(y < 0).mean():.0%} hurt, {(y == 0).mean():.0%} neutral")

    print("\nStep A — lab recipe: 10 edits, evaluate 3, score 7")
    r = np.random.default_rng(0)
    idx = r.choice(len(pool), 10, replace=False)
    tr, te = idx[:3], idx[3:]
    w = ridge(X[tr], y[tr])
    s = predict(w, X[te])
    for i, sc in sorted(zip(te, s), key=lambda t: -t[1]):
        print(f"   score {sc:+.3f}   true gain {y[i]:+.3f}   {pool[i][0]}")
    pick = te[int(np.argmax(s))]
    print(f"   picked gain {y[pick]:+.3f} | random-pick expected {y[te].mean():+.3f} | best available {y[te].max():+.3f}")

    print("\nStep B — scorer quality vs number of labelled edits (200 repeats each)")
    print(f"   {'n':>4} {'Spearman':>9} {'pick gain':>10} {'random':>8} {'oracle':>8}")
    rows = []
    for n in [3, 5, 10, 20, 50, 100]:
        rh, pg, rg, og = [], [], [], []
        for rep in range(200):
            perm = r.permutation(len(pool))
            tr, te = perm[:n], perm[n:n + 32]          # score 32 unlabelled candidates
            w = ridge(X[tr], y[tr]); s = predict(w, X[te])
            if np.std(s) > 1e-12 and np.std(y[te]) > 0:
                rh.append(spearmanr(s, y[te]).correlation)
            pg.append(y[te][np.argmax(s)]); rg.append(y[te].mean()); og.append(y[te].max())
        rows.append((n, np.mean(rh), np.mean(pg), np.mean(rg), np.mean(og)))
        print(f"   {n:>4} {np.mean(rh):>9.2f} {np.mean(pg):>+10.3f} {np.mean(rg):>+8.3f} {np.mean(og):>+8.3f}")

    w = ridge(X, y)
    print("\nRidge coefficients on all 300 edits (features standardised by nothing; units differ):")
    for nm, c in sorted(zip(NAMED, w[:-1]), key=lambda t: -abs(t[1])):
        print(f"   {nm:24s} {c:+.4f}")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ns = [r_[0] for r_ in rows]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(ns, [r_[1] for r_ in rows], "o-"); ax[0].set_xscale("log")
    ax[0].set_xlabel("labelled edits"); ax[0].set_ylabel("Spearman on unlabelled"); ax[0].set_title("ranking quality")
    ax[1].plot(ns, [r_[2] for r_ in rows], "o-", label="scorer pick")
    ax[1].plot(ns, [r_[3] for r_ in rows], "s--", label="random pick")
    ax[1].plot(ns, [r_[4] for r_ in rows], "^:", label="best available")
    ax[1].set_xscale("log"); ax[1].set_xlabel("labelled edits"); ax[1].set_ylabel("solve-rate gain"); ax[1].legend(fontsize=8)
    ax[1].set_title("gain of selected edit")
    fig.tight_layout(); os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "extend_training_size.png"), dpi=130)


if __name__ == "__main__":
    main()
