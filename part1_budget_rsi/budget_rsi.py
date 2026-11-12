"""
Method 1 — Budget RSI (arXiv:2610.29121, Darzi, Balija, He): score scaffold edits
BEFORE running them, applied to LogSmith.

Protocol follows the paper's description (arxiv.org/html/2610.29121):
  * splits: 16-task fit split, 48-task steering split, 100-task held-out split
  * calibration: 96 edits = 48 from the root + 2 from each of 24 first-gen children;
    label R = child's solve rate on the fit split; the 24 parents are scored on steering
  * features X = (R_par, e) where e = 8 coordinates of a random projection
    (iid N(0,1), unit rows, new per run) of an embedding of the diff text
  * least-squares linear readout, coefficients frozen for all keep steps
  * archive = 4 evaluated nodes with best steering rate; H = 24 keep steps;
    8 proposals per step split across the archive; expand the top score
  * return the earliest evaluated node with maximal steering count; report held-out
  * baselines: parent-rate ablation (fit on R_par only) and Huxley-Godel Machine
    selection (Thompson sampling Beta(1+n_s, 1+n_f) on clade steering counts)
  * every method spends the same number of checker evaluations

Laptop substitutions (stated, not hidden):
  * the edit generator is a random rule-based proposer, not Claude/GPT-4o
  * the diff embedding is a 1536-d hashed char-n-gram vector, not text-embedding-3-small
  * the parser is deterministic, so a label needs ONE evaluation of the fit split
    instead of four; the budget accounting below uses 1x16 per label for all methods

Run:  python part1_budget_rsi/budget_rsi.py            (12 runs, ~1 min)
"""
import json
import os
import random
import sys
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import HashingVectorizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.logdata import make_dataset  # noqa: E402
from common.scaffold import (evaluate, propose_edit, render_source, root_config,  # noqa: E402
                             unified_diff)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
DATA_SEED = 2026
N_FIT, N_STEER, N_HELD = 16, 48, 100
N_CALIB_ROOT, N_FIRST_GEN, PER_CHILD = 48, 24, 2
ARCHIVE, KEEP_STEPS, PROPOSALS = 4, 24, 8
EMB = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=1536,
                        alternate_sign=True, norm="l2")


def splits():
    pool = make_dataset(N_FIT + N_STEER + N_HELD, seed=DATA_SEED)
    return pool[:N_FIT], pool[N_FIT:N_FIT + N_STEER], pool[N_FIT + N_STEER:]


FIT, STEER, HELD = splits()


class Budget:
    """Counts checker evaluations (one task run = one evaluation)."""
    def __init__(self):
        self.n = 0

    def run(self, cfg, tasks):
        self.n += len(tasks)
        return evaluate(cfg, tasks)


def diff_text(parent, child):
    d = unified_diff(render_source(parent), render_source(child))
    return "\n".join(l for l in d.splitlines() if l[:1] in "+-" and not l.startswith(("---", "+++")))


def named_features(parent, child):
    """Lab 10.04's eight interpretable diff counts, adapted to this scaffold."""
    d = diff_text(parent, child).splitlines()
    add = [l for l in d if l.startswith("+")]
    rem = [l for l in d if l.startswith("-")]
    pr = [r["name"] for r in parent["RULES"]]
    cr = [r["name"] for r in child["RULES"]]
    return np.array([
        len(add), len(rem),
        len(set(cr) - set(pr)), len(set(pr) - set(cr)),
        float(pr != cr and set(pr) == set(cr)),               # rules reordered
        sum("': '" in l for l in add),                       # level-alias lines added
        sum(l.lstrip("+-").startswith(("STRIP", "UPPER")) for l in add),  # flag changes
        sum(len(l) for l in add if "pattern=" in l) / 100.0,  # regex size added
    ], dtype=float)


NAMED = ["lines_added", "lines_deleted", "rules_added", "rules_removed",
         "rules_reordered", "alias_lines_added", "flag_changes", "regex_chars_added/100"]


class Node:
    _ids = 0

    def __init__(self, cfg, parent=None):
        self.cfg, self.parent = cfg, parent
        self.id = Node._ids; Node._ids += 1
        self.children = []
        self.steer = None          # steering solve count
        if parent:
            parent.children.append(self)

    @property
    def rate(self):
        return self.steer / N_STEER

    def clade(self):
        out, stack = [], [self]
        while stack:
            n = stack.pop()
            if n.steer is not None:
                out.append(n)
            stack.extend(n.children)
        return out


def earliest_best(nodes):
    best = max(n.steer for n in nodes)
    return min((n for n in nodes if n.steer == best), key=lambda n: n.id)


class Readout:
    def __init__(self, mode, proj=None):
        self.mode, self.proj = mode, proj   # mode: full | ablation | named

    def x(self, parent_node, child_cfg):
        if self.mode == "ablation":
            f = [parent_node.rate]
        elif self.mode == "named":
            f = [parent_node.rate, *named_features(parent_node.cfg, child_cfg)]
        else:
            emb = EMB.transform([diff_text(parent_node.cfg, child_cfg)]).toarray()[0]
            f = [parent_node.rate, *(self.proj @ emb)]
        return np.array(f + [1.0])            # intercept b

    def fit(self, X, y):
        self.w, *_ = np.linalg.lstsq(X, y, rcond=None)

    def score(self, x):
        return float(x @ self.w)


def calibrate(rng, budget):
    """Shared by readout + ablation: root, 24 first-gen parents on steering,
    96 labelled edits on the fit split. Returns (root, parents, records)."""
    root = Node(root_config())
    root.steer = budget.run(root.cfg, STEER)
    recs = []                                   # (parent_node, child_cfg, label)
    first = []
    for _ in range(N_CALIB_ROOT):
        c, _ = propose_edit(root.cfg, rng)
        recs.append((root, c, budget.run(c, FIT) / N_FIT))
        first.append(c)
    parents = []
    for c in first[:N_FIRST_GEN]:
        n = Node(c, root)
        n.steer = budget.run(c, STEER)
        parents.append(n)
        for _ in range(PER_CHILD):
            cc, _ = propose_edit(c, rng)
            recs.append((n, cc, budget.run(cc, FIT) / N_FIT))
    return root, parents, recs


def run_readout(seed, mode, calib):
    rng = random.Random(seed * 1000 + 7)
    root, parents, recs, budget = calib
    proj = None
    if mode == "full":
        prng = np.random.default_rng(seed)
        proj = prng.standard_normal((8, 1536))
        proj /= np.linalg.norm(proj, axis=1, keepdims=True)
    ro = Readout(mode, proj)
    X = np.array([ro.x(p, c) for p, c, _ in recs])
    y = np.array([lab for *_, lab in recs])
    ro.fit(X, y)
    # 4-fold CV Spearman on calibration edits (paper reports 0.18-0.34)
    idx = np.arange(len(y)); np.random.default_rng(seed).shuffle(idx)
    pred = np.zeros_like(y)
    for k in range(4):
        te = idx[k::4]; tr = np.setdiff1d(idx, te)
        w, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
        pred[te] = X[te] @ w
    rho = float(spearmanr(pred, y).correlation) if np.std(pred) > 1e-12 and np.std(y) > 0 else float("nan")
    evaluated = [root] + parents
    for _ in range(KEEP_STEPS):
        archive = sorted(evaluated, key=lambda n: (-n.steer, n.id))[:ARCHIVE]
        props = []
        for i in range(PROPOSALS):
            par = archive[i % len(archive)]
            c, _ = propose_edit(par.cfg, rng)
            props.append((ro.score(ro.x(par, c)), i, par, c))
        _, _, par, c = max(props, key=lambda t: (t[0], -t[1]))   # ties -> earliest
        n = Node(c, par)
        n.steer = budget.run(c, STEER)
        evaluated.append(n)
    best = earliest_best(evaluated)
    return dict(held=evaluate(best.cfg, HELD), steer=best.steer, cv_rho=rho,
                coef=ro.w.tolist(), evals=budget.n)


def run_hgm(seed, total_evals):
    rng = random.Random(seed * 1000 + 99)
    nrng = np.random.default_rng(seed + 555)
    b = Budget()
    root = Node(root_config()); root.steer = b.run(root.cfg, STEER)
    evaluated = [root]
    while b.n + N_STEER <= total_evals:
        draws = []
        for n in evaluated:
            cl = n.clade()
            s = sum(x.steer for x in cl); f = sum(N_STEER - x.steer for x in cl)
            draws.append(nrng.beta(1 + s, 1 + f))
        par = evaluated[int(np.argmax(draws))]
        c, _ = propose_edit(par.cfg, rng)
        ch = Node(c, par); ch.steer = b.run(c, STEER)
        evaluated.append(ch)
    best = earliest_best(evaluated)
    return dict(held=evaluate(best.cfg, HELD), steer=best.steer, evals=b.n,
                expansions=len(evaluated) - 1)


def one_run(seed):
    rng = random.Random(seed)
    b = Budget()
    Node._ids = 0
    root, parents, recs = calibrate(rng, b)
    calib_evals = b.n
    calib_best = earliest_best([root] + parents)
    res = {"root": evaluate(root.cfg, HELD), "calib_best": evaluate(calib_best.cfg, HELD)}
    for mode in ["ablation", "full", "named"]:
        # each method continues from an identical copy of the calibration state
        bb = Budget(); bb.n = calib_evals
        r_parents = []
        Node._ids = 1000
        r_root = Node(root.cfg); r_root.steer = root.steer; r_root.id = 0
        for i, p in enumerate(parents):
            q = Node(p.cfg, r_root); q.steer = p.steer; q.id = i + 1
            r_parents.append(q)
        res[mode] = run_readout(seed, mode, (r_root, r_parents, recs, bb))
    res["hgm"] = run_hgm(seed, res["full"]["evals"])
    # diagnostic (NOT budget-matched): HGM with the same 24 expansions as the keep steps
    res["hgm24"] = run_hgm(seed, N_STEER * (1 + KEEP_STEPS))
    return res


def paired_ci(a, b, n_boot=10000, seed=0):
    d = np.array(a) - np.array(b)
    rng = np.random.default_rng(seed)
    boots = [rng.choice(d, len(d)).mean() for _ in range(n_boot)]
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def main(n_runs=12):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    print("=" * 72)
    print("BUDGET RSI on LogSmith  (arXiv:2610.29121 protocol, laptop substitutions)")
    print("=" * 72)
    print(f"splits: fit={N_FIT} steering={N_STEER} held-out={N_HELD}  runs={n_runs}")
    runs = []
    for s in range(n_runs):
        r = one_run(s)
        runs.append(r)
        print(f"run {s:2d}: root={r['root']:3d} calib={r['calib_best']:3d} "
              f"ablation={r['ablation']['held']:3d} readout={r['full']['held']:3d} "
              f"named={r['named']['held']:3d} hgm={r['hgm']['held']:3d}   "
              f"(evals: readout {r['full']['evals']}, hgm {r['hgm']['evals']}, "
              f"hgm expansions {r['hgm']['expansions']}, cv rho {r['full']['cv_rho']:+.2f})")
    rows = {"Root": [r["root"] for r in runs],
            "Calibration best": [r["calib_best"] for r in runs],
            "HGM": [r["hgm"]["held"] for r in runs],
            "HGM, 24 expansions (diagnostic, NOT matched)": [r["hgm24"]["held"] for r in runs],
            "Parent-rate ablation": [r["ablation"]["held"] for r in runs],
            "Full readout (diff embedding)": [r["full"]["held"] for r in runs],
            "Readout (8 named features, lab 10.04)": [r["named"]["held"] for r in runs]}
    print("\nHeld-out solve rate (%), mean ± SD over runs  [paper Table 1 format]")
    for k, v in rows.items():
        print(f"  {k:40s} {np.mean(v):6.1f} ± {np.std(v, ddof=1):4.1f}")
    print("\nPaired differences (readout − baseline), bootstrap 95% CI:")
    for base in ["Parent-rate ablation", "HGM"]:
        m, lo, hi = paired_ci(rows["Full readout (diff embedding)"], rows[base])
        print(f"  vs {base:22s}: {m:+.2f} pts  [{lo:+.2f}, {hi:+.2f}]")
    rhos = [r["full"]["cv_rho"] for r in runs]
    print(f"\n4-fold CV Spearman of the full readout on calibration edits: "
          f"{np.nanmin(rhos):+.2f} … {np.nanmax(rhos):+.2f} (mean {np.nanmean(rhos):+.2f}, "
          f"{int(np.isnan(rhos).sum())} run(s) undefined); paper: 0.18 … 0.34")
    print(f"Share of the readout's budget spent before the first keep step: "
          f"{(N_STEER + N_CALIB_ROOT*N_FIT + N_FIRST_GEN*(N_STEER + PER_CHILD*N_FIT)) / runs[0]['full']['evals']:.0%}")
    print(f"Checker evaluations per run: readout/ablation {runs[0]['full']['evals']}, "
          f"HGM {runs[0]['hgm']['evals']} (matched)")
    # lab 10.04: coefficient ranking (named-feature readout, averaged over runs)
    W = np.array([r["named"]["coef"] for r in runs])
    names = ["parent_rate"] + NAMED + ["intercept"]
    print("\nLab 10.04 — named-feature readout coefficients (mean over runs, ranked by |w|):")
    order = np.argsort(-np.abs(W.mean(0)[:-1]))
    for i in order:
        print(f"  {names[i]:24s} {W.mean(0)[i]:+.3f}  (sd {W.std(0)[i]:.3f})")
    print(f"\nwall time {time.time() - t0:.1f}s")
    json.dump({"rows": rows, "runs": runs}, open(os.path.join(OUT, "budget_rsi_results.json"), "w"), indent=1)
    plot(rows)


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = list(rows)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    m = [np.mean(rows[k]) for k in ks]
    sd = [np.std(rows[k], ddof=1) for k in ks]
    cols = ["#9aa0a6", "#9aa0a6", "#e8710a", "#f6c19a", "#9aa0a6", "#1a73e8", "#7baaf7"]
    ax.barh(range(len(ks)), m, xerr=sd, color=cols[:len(ks)])
    ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks)
    ax.invert_yaxis(); ax.set_xlabel("held-out solve rate (%) — mean ± SD over runs")
    ax.set_title("Budget RSI on LogSmith (matched checker evaluations)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "budget_rsi_results.png"), dpi=130)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
