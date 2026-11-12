"""
Lab 10.10 — Leader-follower coordination with conditional memory
(mechanism described for AReaL-RSI, arXiv:2610.18083 per the course summary;
NOTE: I could not locate this paper's text online, so this follows the course's
mechanism description only).

Task: grow the LogSmith parser scaffold from the root.
Agents: 1 leader + 2 researchers. Each campaign:
  1. Leader picks a research ORIENTATION (a log format) using conditional memory:
     it prefers formats with the most dev failures that are NOT already resolved
     and NOT marked 'unresolved after full search'.
  2. Each researcher tries candidate edits for that orientation on its own split
     of the budget, and reports findings.
  3. A finding is SUPPORTED only if the gain also holds on a verification split
     (a different researcher's data) -> written to memory as resolved and merged.
     Edits that failed are written as unresolved evidence so nobody retries them.
  4. Evidence-based review: an orientation whose campaign produced no supported
     finding has its priority halved (failures x 0.5^failed_campaigns).
Baseline: two independent researchers, no shared memory, random orientations,
same number of edit evaluations; the better of the two is reported.

Run:  python part3_scaling_coordination/leader_follower.py
"""
import copy
import os
import random
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.logdata import FORMATS, make_dataset  # noqa: E402
from common.scaffold import LEVEL_ALIASES, RULE_LIBRARY, WRONG_ALIASES, evaluate, failures, root_config  # noqa: E402

DEV_A, DEV_B = make_dataset(120, seed=201), make_dataset(120, seed=202)   # researcher splits
HELD = make_dataset(300, seed=203)
CAMPAIGNS, EDITS_PER_RESEARCHER = 6, 5


def orientation_edits(cfg, fmt):
    """Candidate edits for one format: its rule variants (at a random position),
    aliases, and the preprocessing flags."""
    out = []
    for n, r in RULE_LIBRARY.items():
        if r["fmt"] in (fmt, "any") and n not in [x["name"] for x in cfg["RULES"]]:
            for pos in (0, len(cfg["RULES"])):
                out.append(("rule", n, pos))
    for k, v in list(LEVEL_ALIASES.items()) + list(WRONG_ALIASES.items()):
        if cfg["LEVEL_MAP"].get(k) != v:
            out.append(("alias", k, v))
    for f in ["STRIP_ANSI", "STRIP_WS", "UPPERCASE_LEVELS"]:
        out.append(("flag", f, not cfg[f]))
    return out


def apply(cfg, e):
    c = copy.deepcopy(cfg)
    if e[0] == "rule":
        c["RULES"].insert(e[2], dict(name=e[1], **RULE_LIBRARY[e[1]]))
    elif e[0] == "alias":
        c["LEVEL_MAP"][e[1]] = e[2]
    else:
        c[e[1]] = e[2]
    return c


class ConditionalMemory:
    def __init__(self):
        self.resolved, self.unresolved = [], {}       # findings / fmt -> tried edits

    def store(self, fmt, edit, gain, verified):
        if verified:
            self.resolved.append({"orientation": fmt, "edit": edit, "gain": gain})
        else:
            self.unresolved.setdefault(fmt, set()).add(edit)

    def retrieve(self, fmt):
        return [f for f in self.resolved if f["orientation"] == fmt], self.unresolved.get(fmt, set())


def fails_by_format(cfg, tasks):
    return Counter(f["task"]["format"] for f in failures(cfg, tasks))


def leader_follower(seed):
    rng = random.Random(seed)
    cfg, mem = root_config(), ConditionalMemory()
    evals, log = 0, []
    blocked = set()
    failed_campaigns = Counter()                              # evidence-based review state
    for camp in range(CAMPAIGNS):
        fb = fails_by_format(cfg, DEV_A + DEV_B)
        cands = [(n * 0.5 ** failed_campaigns[f], f) for f, n in fb.items() if f not in blocked]
        if not cands:
            break
        fmt = max(cands)[1]                                   # leader: biggest unresolved bottleneck, discounted by review
        _, tried = mem.retrieve(fmt)
        pool = [e for e in orientation_edits(cfg, fmt) if e not in tried]
        rng.shuffle(pool)
        findings = []
        for r_id, (mine, other) in enumerate([(DEV_A, DEV_B), (DEV_B, DEV_A)]):
            base_m = evaluate(cfg, mine)
            for e in pool[r_id * EDITS_PER_RESEARCHER:(r_id + 1) * EDITS_PER_RESEARCHER]:
                g = evaluate(apply(cfg, e), mine) - base_m; evals += 1
                if g > 0:
                    gv = evaluate(apply(cfg, e), other) - evaluate(cfg, other); evals += 1   # verification role
                    findings.append((g + gv, e, gv > 0))
                    mem.store(fmt, e, g, gv > 0)
                else:
                    mem.store(fmt, e, g, False)
        sup = sorted([f for f in findings if f[2]], key=lambda t: -t[0])
        if sup:
            cfg = apply(cfg, sup[0][1])
            log.append(f"campaign {camp+1}: orientation={fmt:7s} merged {sup[0][1]}")
        else:
            failed_campaigns[fmt] += 1                        # review: lower this orientation's priority
            if len(mem.retrieve(fmt)[1]) >= len(orientation_edits(cfg, fmt)):
                blocked.add(fmt)
            log.append(f"campaign {camp+1}: orientation={fmt:7s} no supported finding "
                       f"({len(mem.retrieve(fmt)[1])} unresolved attempts recorded)")
    return cfg, evals, log


def independent(seed, budget):
    rng = random.Random(seed + 77)
    best = None
    for dev in (DEV_A, DEV_B):
        cfg = root_config()
        for _ in range(budget // 2):
            fmt = rng.choice(FORMATS)
            pool = orientation_edits(cfg, fmt)
            e = rng.choice(pool)
            c = apply(cfg, e)
            if evaluate(c, dev) > evaluate(cfg, dev):
                cfg = c
        s = evaluate(cfg, HELD)
        best = s if best is None else max(best, s)
    return best


def main(n=10):
    print("=" * 72 + "\nLab 10.10 — leader-follower coordination with conditional memory\n" + "=" * 72)
    lf, ind = [], []
    for s in range(n):
        cfg, evals, log = leader_follower(s)
        lf.append(evaluate(cfg, HELD) / len(HELD) * 100)
        ind.append(independent(s, evals) / len(HELD) * 100)
        if s == 0:
            print("seed 0 campaigns:")
            for l in log:
                print("  " + l)
            print(f"  edit evaluations used: {evals} (independent baseline gets the same number)")
    print(f"\nheld-out solve rate over {n} seeds (root = {evaluate(root_config(), HELD)/len(HELD)*100:.1f}%)")
    print(f"  leader + 2 researchers, shared conditional memory : {np.mean(lf):5.1f} ± {np.std(lf, ddof=1):4.1f}")
    print(f"  2 independent researchers, no sharing (best of 2) : {np.mean(ind):5.1f} ± {np.std(ind, ddof=1):4.1f}")
    print(f"  sharing − independent: {np.mean(np.array(lf) - np.array(ind)):+.1f} pts "
          f"(better in {sum(a > b for a, b in zip(lf, ind))}/{n} seeds)")


if __name__ == "__main__":
    main()
