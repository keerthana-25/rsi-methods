"""
Method 3 — Self-HPO (arXiv:2610.22791, "Self-Evolving Coding Agents via
Harness-Policy Optimization", Wei et al.), applied to LogSmith.

Objects
  * POLICY  : a learnable softmax-linear model that reads a (harness-preprocessed)
              log line and chooses which parsing template to apply (19 templates,
              8 correct + 11 plausible-but-wrong). Trained by RL — it changes.
  * HARNESS : everything around the policy: preprocessing (strip ANSI, strip
              whitespace), level normalisation (uppercase, alias table), an output
              validator, and how many retries with the policy's next choice.
  * VERIFIER: binary reward — all four fields correct.

Loop (paper's Algorithm, laptop scale)
  H-step: freeze the policy; run it on the search set; the policy's own failed
          trajectories are analysed and turned into 6 harness candidates (each a
          modification of the current best harness); all 6 are scored on the same
          search set; the best is kept (only if it beats the current harness).
  P-step: freeze the harness; update the policy with a GRPO-style objective
          (group-relative advantages over 8 rollouts per task, binary rewards),
          with Balanced Adaptive Rollout (resample until the group has reward
          variance, up to a cap); 50 updates.
  Hard tasks: training tasks never resolved in ANY rollout during the P-step
          become the next H-step's search set. Search set starts as a random
          300-task subset. Two alternating rounds: H, P, H, P.

Baselines: Base (seed harness, initial policy) · RLVR policy-only (100 P-updates
under the seed harness) · Self-Harness harness-only (2 H-steps, fixed policy) ·
Self-HPO. Each reported over 5 seeds on an in-distribution test set and on a
shifted-mix test set (more ANSI/klog/JSON lines).

Laptop substitutions: the policy is a 513-parameter-per-action linear model, not
Qwen3.5-35B-A3B; the 'policy as harness proposer' is implemented as a rule that
converts the policy's own ranked choices on failed tasks into failure categories
and samples harness modifications in proportion to them — no LLM writes code.

Run:  python part4_adaptive_workflows/self_hpo.py          (~1-2 min)
"""
import copy
import json
import os
import random
import sys
import time
import zlib
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.logdata import FORMATS, make_dataset, solved  # noqa: E402
from common.scaffold import ANSI_RE, CANON, LEVEL_ALIASES, RULE_LIBRARY, _extract, _rx  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
TEMPLATES = list(RULE_LIBRARY)            # action space (19)
D = 512                                   # hashed char-3-gram features
TRAIN = make_dataset(600, seed=101)
TEST = make_dataset(300, seed=102)
SHIFT = make_dataset(300, seed=103, formats=FORMATS, weights=[1, 3, 1, 1, 1, 1, 3, 3])
SEED_HARNESS = {"strip_ansi": False, "strip_ws": False, "uppercase_levels": False,
                "aliases": False, "validator": False, "retries": 0}
OPTIONS = {"strip_ansi": [False, True], "strip_ws": [False, True], "uppercase_levels": [False, True],
           "aliases": [False, True], "validator": [False, True], "retries": [0, 1, 2]}
G_ROLLOUTS, BATCH, UPDATES, LR, BAR_CAP = 8, 16, 50, 0.5, 16


# ------------------------------------------------------------------ harness execution
def h_pre(h, line):
    if h["strip_ansi"]:
        line = ANSI_RE.sub("", line)
    if h["strip_ws"]:
        line = line.strip()
    return line


def h_cfg(h):
    lm = dict(CANON)
    if h["aliases"]:
        lm.update(LEVEL_ALIASES)
    return {"UPPERCASE_LEVELS": h["uppercase_levels"], "LEVEL_MAP": lm, "DEFAULT_YEAR": 2026}


def plausible(rec):
    return (rec is not None and rec["ts"].startswith("2026-") and rec["level"] in CANON
            and rec["service"] and 0 < rec["latency_ms"] < 100000)


def apply_template(h, cfg, line, a):
    r = RULE_LIBRARY[TEMPLATES[a]]
    m = _rx(r["pattern"]).match(line)
    if not m:
        return None, "no_match"
    try:
        rec = _extract(cfg, r, m)
    except Exception:
        return None, "crash"
    if h["validator"] and not plausible(rec):
        return None, "rejected"
    return rec, "ok"


_FEAT = {}


def feats(line):
    if line not in _FEAT:
        x = np.zeros(D + 1)
        s = f"^{line}$"
        for i in range(len(s) - 2):
            x[zlib.crc32(s[i:i + 3].encode()) % D] += 1.0
        x[:D] /= max(np.linalg.norm(x[:D]), 1e-9)
        x[D] = 1.0
        _FEAT[line] = x
    return _FEAT[line]


def probs(W, x):
    z = W @ x
    z -= z.max()
    p = np.exp(z)
    return p / p.sum()


def rollout(W, h, task, rng=None):
    """One trajectory. rng=None -> greedy (ranked) decoding.
    Returns (reward, actions, final_status)."""
    line = h_pre(h, task["line"])
    x = feats(line)
    p = probs(W, x)
    cfg = h_cfg(h)
    if rng is None:
        order = list(np.argsort(-p))
    else:
        order = list(rng.choice(len(p), size=len(p), replace=False, p=p))  # sequential sampling w/o replacement
    acts, status = [], None
    for a in order[: 1 + h["retries"]]:
        acts.append(int(a))
        rec, status = apply_template(h, cfg, line, int(a))
        if rec is not None:
            return float(solved(rec, task["truth"])), acts, ("ok" if solved(rec, task["truth"]) else "wrong_output")
    return 0.0, acts, status


def resolve_rate(W, h, tasks):
    return np.mean([rollout(W, h, t)[0] for t in tasks])


def pass_at_k(W, h, tasks, k=4, seed=0):
    rng = np.random.default_rng(seed)
    return np.mean([max(rollout(W, h, t, rng)[0] for _ in range(k)) for t in tasks])


# ------------------------------------------------------------------ P-step (GRPO + BAR)
def logp_grad(W, x, acts):
    """grad of sum_t log pi(a_t | remaining set) for sampling without replacement."""
    g = np.zeros_like(W)
    avail = np.ones(W.shape[0], bool)
    z = W @ x
    for a in acts:
        zz = np.where(avail, z, -np.inf)
        zz -= zz[avail].max()
        p = np.where(avail, np.exp(zz), 0.0); p /= p.sum()
        g -= np.outer(p, x)
        g[a] += x
        avail[a] = False
    return g


def p_step(W, h, rng, updates=UPDATES):
    W = W.copy()
    seen, resolved = set(), set()
    zero_var_dropped = 0
    for _ in range(updates):
        batch = rng.choice(len(TRAIN), BATCH, replace=False)
        grad = np.zeros_like(W)
        n_groups = 0
        for i in batch:
            t = TRAIN[i]; seen.add(i)
            outs = [rollout(W, h, t, rng) for _ in range(G_ROLLOUTS)]
            while len({o[0] for o in outs}) == 1 and len(outs) < BAR_CAP:   # BAR
                outs.append(rollout(W, h, t, rng))
            rs = np.array([o[0] for o in outs])
            if rs.max() > 0:
                resolved.add(i)
            if rs.std() == 0:
                zero_var_dropped += 1
                continue
            adv = (rs - rs.mean()) / (rs.std() + 1e-6)
            x = feats(h_pre(h, t["line"]))
            for a_, o in zip(adv, outs):
                grad += a_ * logp_grad(W, x, o[1])
            n_groups += 1
        if n_groups:
            W += LR * grad / (n_groups * G_ROLLOUTS)
    hard = sorted(seen - resolved)
    return W, hard, zero_var_dropped


# ------------------------------------------------------------------ H-step (policy as proposer)
def diagnose(W, h, tasks):
    """The frozen policy's failed trajectories -> failure categories."""
    cats = Counter()
    fails = []
    cfg = h_cfg(h)
    for t in tasks:
        r, acts, status = rollout(W, h, t)
        if r > 0:
            continue
        fails.append(t)
        raw = t["line"]
        if raw != raw.strip() and not h["strip_ws"]:
            cats["strip_ws"] += 1
        if "\x1b[" in raw and not h["strip_ansi"]:
            cats["strip_ansi"] += 1
        line = h_pre(h, raw)
        p = probs(W, feats(line))
        # what would the policy's top-3 choices have produced?
        level_only = False
        for a in np.argsort(-p)[:3]:
            rec, st = apply_template(dict(h, validator=False), cfg, line, int(a))
            if rec is not None:
                wrong = [k for k in t["truth"] if rec.get(k) != t["truth"][k]]
                if wrong == ["level"]:
                    level_only = True
                if solved(rec, t["truth"]) and a != np.argmax(p):
                    cats["retries"] += 1
                if not plausible(rec):
                    cats["validator"] += 1
        if level_only:
            cats["uppercase_levels"] += 1
            cats["aliases"] += 1
    return cats, fails


def h_step(W, h, search, rng, n_cand=6):
    cats, fails = diagnose(W, h, search)
    base = resolve_rate(W, h, search)
    cands = []
    keys = [k for k in OPTIONS if cats[k] > 0] or list(OPTIONS)
    wts = np.array([cats[k] + 0.5 for k in keys], float)
    for _ in range(n_cand):
        c = dict(h)
        n_mod = rng.choice([1, 2])
        for k in rng.choice(keys, size=min(n_mod, len(keys)), replace=False, p=wts / wts.sum()):
            opts = [v for v in OPTIONS[k] if v != c[k]]
            c[k] = opts[-1] if k != "retries" else int(rng.choice(opts))
        cands.append(c)
    scored = [(resolve_rate(W, c, search), i, c) for i, c in enumerate(cands)]
    best_s, _, best_c = max(scored, key=lambda t: (t[0], -t[1]))
    info = {"failure_categories": dict(cats), "search_size": len(search), "current": base,
            "candidates": [(round(s, 3), {k: v for k, v in c.items() if v != h[k]}) for s, _, c in scored]}
    return (best_c if best_s > base else h), info


# ------------------------------------------------------------------ methods
def init_policy(seed):
    return np.random.default_rng(seed).normal(0, 0.01, (len(TEMPLATES), D + 1))


def method_base(seed):
    return init_policy(seed), dict(SEED_HARNESS), []


def method_rlvr(seed):
    rng = np.random.default_rng(seed + 1)
    W, h = init_policy(seed), dict(SEED_HARNESS)
    W, _, z = p_step(W, h, rng, updates=2 * UPDATES)
    return W, h, [f"P-step 100 updates under seed harness (zero-variance groups dropped: {z})"]


def method_self_harness(seed):
    rng = np.random.default_rng(seed + 2)
    W, h = init_policy(seed), dict(SEED_HARNESS)
    log = []
    search = [TRAIN[i] for i in rng.choice(len(TRAIN), 300, replace=False)]
    for rnd in range(2):
        h, info = h_step(W, h, search, rng)
        log.append(f"H-step {rnd+1}: {info['failure_categories']} -> harness {h}")
        search = diagnose(W, h, TRAIN)[1] or search    # no P-step: failures under current harness
    return W, h, log


def method_self_hpo(seed):
    rng = np.random.default_rng(seed + 3)
    W, h = init_policy(seed), dict(SEED_HARNESS)
    log = []
    search = [TRAIN[i] for i in rng.choice(len(TRAIN), 300, replace=False)]
    for rnd in range(2):
        h, info = h_step(W, h, search, rng)
        log.append(f"round {rnd+1} H-step on {info['search_size']} tasks; policy failure categories "
                   f"{info['failure_categories']}")
        for s, diff in info["candidates"]:
            log.append(f"      candidate {diff}  search-set resolve {s:.3f}")
        log.append(f"      kept harness: {h}")
        W, hard, z = p_step(W, h, rng)
        log.append(f"round {rnd+1} P-step: 50 GRPO updates, zero-variance groups dropped {z}, "
                   f"never-resolved (hard) tasks -> next search set: {len(hard)}")
        search = [TRAIN[i] for i in hard] or search
    return W, h, log


METHODS = {"Base": method_base, "RLVR (policy-only)": method_rlvr,
           "Self-Harness (harness-only)": method_self_harness, "Self-HPO": method_self_hpo}


def main(n_seeds=5):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    print("=" * 72)
    print("SELF-HPO on LogSmith  (arXiv:2610.22791 loop, laptop substitutions)")
    print("=" * 72)
    print(f"train={len(TRAIN)} test={len(TEST)} shifted-test={len(SHIFT)} templates={len(TEMPLATES)} seeds={n_seeds}")
    res = {k: {"test": [], "shift": [], "pass4": []} for k in METHODS}
    logs, harnesses = {}, {}
    for name, fn in METHODS.items():
        for s in range(n_seeds):
            W, h, log = fn(s)
            res[name]["test"].append(100 * resolve_rate(W, h, TEST))
            res[name]["shift"].append(100 * resolve_rate(W, h, SHIFT))
            res[name]["pass4"].append(100 * pass_at_k(W, h, TEST, 4, s))
            if s == 0:
                logs[name] = log
            harnesses.setdefault(name, []).append(h)
        print(f"  done {name:28s} ({time.time() - t0:.0f}s)")
    print("\nResolve rate (%), greedy pass@1, mean ± SD over seeds   [paper Table format]")
    print(f"  {'method':28s} {'test':>13} {'shifted mix':>13} {'pass@4 test':>13}")
    for k, v in res.items():
        print(f"  {k:28s} " + " ".join(f"{np.mean(v[m]):6.1f} ± {np.std(v[m], ddof=1):4.1f}" for m in ["test", "shift", "pass4"]))
    b = np.mean(res["Base"]["test"])
    gp = np.mean(res["RLVR (policy-only)"]["test"]) - b
    gh = np.mean(res["Self-Harness (harness-only)"]["test"]) - b
    gj = np.mean(res["Self-HPO"]["test"]) - b
    print(f"\nSynergy check (test): joint gain {gj:+.1f} vs policy-only {gp:+.1f} + harness-only {gh:+.1f} = {gp + gh:+.1f}")
    print("\nSelf-HPO seed 0 — alternation log")
    for l in logs["Self-HPO"]:
        print("  " + l)
    print("\nSelf-Harness seed 0 log")
    for l in logs["Self-Harness (harness-only)"]:
        print("  " + l)
    print("\nRLVR seed 0 log\n  " + logs["RLVR (policy-only)"][0])
    print("\nFinal harnesses (Self-HPO, per seed):")
    for h in harnesses["Self-HPO"]:
        print("  ", {k: v for k, v in h.items() if v != SEED_HARNESS[k]})
    print(f"\nwall time {time.time() - t0:.0f}s")
    json.dump(res, open(os.path.join(OUT, "self_hpo_results.json"), "w"), indent=1)
    plot(res)


def plot(res):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ks = list(res)
    x = np.arange(len(ks)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(x - w / 2, [np.mean(res[k]["test"]) for k in ks], w, yerr=[np.std(res[k]["test"], ddof=1) for k in ks], label="test", color="#1a73e8")
    ax.bar(x + w / 2, [np.mean(res[k]["shift"]) for k in ks], w, yerr=[np.std(res[k]["shift"], ddof=1) for k in ks], label="shifted mix", color="#7baaf7")
    ax.set_xticks(x); ax.set_xticklabels(ks, fontsize=9); ax.set_ylabel("resolve rate (%)")
    ax.set_title("Self-HPO vs single-object baselines on LogSmith"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "self_hpo_results.png"), dpi=130)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
