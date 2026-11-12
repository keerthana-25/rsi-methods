"""
Method 2 — SO-RSI (arXiv:2610.05701, "Second-Order Problem Solving for Recursive
Self-Improvement in Formal Verification"), applied to the LogSmith workflow.

What is compared (same edit space, same budget, same dev/test split):
  * Naive RSI      : first-order editor. Reads the failing *symptom* (which field is
                     wrong), edits the component where the symptom appears, keeps
                     the edit only if the dev score improves.
  * SO-RSI         : the same editor, plus
                       - passive monitoring of the attempt log for RECURRENCE,
                         OPPOSING edits, and EXPECTATION MISMATCH
                       - executable diagnostic PROBES run in an isolated copy of the
                         workflow (stage replay, exception trace, residual analysis,
                         unit-ratio analysis, alias scan, isolation check)
                       - persistent INQUIRY MEMORY (JSON records with hypotheses,
                         probes, negative results, status)
                       - at most one investigation step per round; an
                         evidence-guided intervention (G) is applied only after a
                         probe supports it, and still must pass the dev check
  * SO-RSI w/o probes          : hypotheses formed, intervention chosen untested (H)
  * SO-RSI w/o persistent memory: memory wiped at the start of every round

Budget: every dev evaluation AND every probe costs 1 unit; each method gets 40.
Attempt labels follow the paper: F direct repair, H untested mechanism,
I investigation (probe), G evidence-guided intervention, U insufficient record.

Laptop substitutions: no LLM; the editor and hypothesis lists are rule-based; the
"lightweight LLM check" for anomalies is replaced by the explicit rules below;
probes may read expected values from the dev checker's assertion output.

Run:  python part2_so_rsi/so_rsi.py          (10 runs per method, a few seconds)
"""
import copy
import json
import os
import random
import sys
from collections import Counter
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.logdata import field_errors, make_dataset, solved  # noqa: E402
from part2_so_rsi.workflow import (INITIAL_WORKFLOW, all_edits, apply_edit, current_value,  # noqa: E402
                                   extract, failure_report, preprocess, run, score)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
DEV = make_dataset(160, seed=31)
TEST = make_dataset(300, seed=32)
BUDGET = 40
EXPLORE = 0.10            # chance the first-order editor edits a random component
PRIORITY = ["no_parse", "service", "ts", "latency_ms", "level"]
SYMPTOM_COMPONENT = {"no_parse": "extractor", "service": "extractor", "ts": "timestamp",
                     "latency_ms": "unit", "level": "level"}
EDITS = all_edits()
CANON = ["DEBUG", "INFO", "WARN", "ERROR"]


def field_score(wf, tasks):
    """Dev-time signal both methods use for acceptance: number of correct fields
    (4 per task, 0 if unparsed) — like counting passing assertions in a test suite.
    The held-out metric stays the strict all-four-fields pass rate."""
    n = 0
    for t in tasks:
        p = run(wf, t["line"])
        n += 0 if p is None else 4 - len(field_errors(p, t["truth"]))
    return n


def primary(fields):
    return next(f for f in PRIORITY if f in fields)


def symptom_counts(report):
    return Counter(primary(r["fields"]) for r in report)


def edit_name(e):
    if isinstance(e, list):
        return " + ".join(edit_name(x) for x in e)
    return f"{e[0]}.{e[1]}={e[2]}"


def apply_all(wf, e):
    for x in (e if isinstance(e, list) else [e]):
        wf = apply_edit(wf, x)
    return wf


# ===================================================================== editor
def first_order_edit(wf, report, rng, exclude=()):
    sym = symptom_counts(report).most_common(1)[0][0]
    comp = SYMPTOM_COMPONENT[sym]
    if rng.random() < EXPLORE:
        comp = rng.choice(["preprocess", "extractor", "timestamp", "unit", "level"])
    cands = [e for e in EDITS if e[0] == comp and current_value(wf, e) != e[2]
             and edit_name(e) not in exclude]
    if not cands:
        cands = [e for e in EDITS if current_value(wf, e) != e[2]]
    e = rng.choices(cands, weights=[c[4] for c in cands])[0]
    return sym, e


class Log:
    """Attempt log + anomaly detectors (used to *measure* both methods; only
    SO-RSI acts on the flags)."""
    def __init__(self):
        self.rows = []

    def add(self, row):
        prev = [r for r in self.rows if r["label"] in ("F", "G", "H")]
        flags = []
        # recurrence: same targeted symptom as the previous attempt and neither fixed any of it
        if prev and prev[-1]["symptom"] == row["symptom"] and prev[-1]["fixed"] == 0 and row["fixed"] == 0:
            flags.append("recurrence")
        # opposing: setting returned to a value an earlier attempt (last 8) moved away from
        for b in (row["edit"] if isinstance(row["edit"], list) else [row["edit"]]):
            if b[1] == "alias":
                continue
            same = [a for p in prev[-8:] if p["symptom"] == row["symptom"]
                    for a in (p["edit"] if isinstance(p["edit"], list) else [p["edit"]]) if a[:2] == b[:2]]
            held = [p["old_value"].get(edit_name(a)) for p in prev[-8:]
                    for a in (p["edit"] if isinstance(p["edit"], list) else [p["edit"]]) if a[:2] == b[:2]]
            if any(a[2] != b[2] for a in same) and (b[2] in held or any(a[2] == b[2] for a in same)):
                flags.append("opposing")
        # expectation mismatch: prediction was "fixes >=1 targeted failure, no regressions"
        if row["fixed"] == 0 or row["regressions"] > 0:
            flags.append("mismatch")
        row["flags"] = sorted(set(flags))
        self.rows.append(row)
        return row["flags"]


def attempt(wf, edit, sym, report, label, log, rnd):
    """Evaluate an edit on dev (1 unit). Returns (new_wf, accepted)."""
    cand = apply_all(wf, edit)
    old = field_score(wf, DEV)
    new_report = failure_report(cand, DEV)
    new = field_score(cand, DEV)
    old_ids = {id(r["task"]): r for r in report}
    new_ids = {id(r["task"]): r for r in new_report}
    fixed = sum(1 for k, r in old_ids.items() if primary(r["fields"]) == sym and
                (k not in new_ids or sym not in new_ids[k]["fields"]))
    regress = sum(1 for k in new_ids if k not in old_ids)
    acc = new > old
    olds = {edit_name(x): current_value(wf, x) for x in (edit if isinstance(edit, list) else [edit])}
    flags = log.add(dict(round=rnd, label=label, symptom=sym, edit=edit, old_value=olds,
                         fixed=fixed, regressions=regress, accepted=acc, dev=new if acc else old))
    return (cand if acc else wf), acc, flags


# ===================================================================== probes
def _cluster(report, sym):
    return [r for r in report if sym in r["fields"]]


def isolation_check(wf, edit, cluster, passing_sample):
    """Verifier check in an isolated copy: does `edit` fix the cluster without
    breaking a sample of currently-passing tasks?"""
    w = apply_all(wf, edit)
    tasks = [r["task"] for r in cluster] + list(passing_sample)
    return field_score(w, tasks) - field_score(wf, tasks), 0


def probe_stage_replay(wf, cluster):
    """Replay the failing lines with each preprocessing step changed in isolation."""
    out = {}
    for e in [x for x in EDITS if x[0] == "preprocess"]:
        if e[1] != "case_handling" and current_value(wf, e) == e[2]:
            continue
        if e[1] == "case_handling" and not wf["preprocess"]["lowercase_line"]:
            continue
        w = apply_edit(wf, e)
        sym = primary(cluster[0]["fields"])
        out[edit_name(e)] = (e, sum(sym not in field_errors(run(w, r["task"]["line"]), r["task"]["truth"]) for r in cluster))
    sup = [e for e, n in sorted(out.values(), key=lambda t: -t[1]) if n >= 0.5 * len(cluster)]
    return {"probe": "stage_replay", "fix_counts": {k: v[1] for k, v in out.items()}, "supports": sup}


def probe_exception_trace(wf, cluster):
    """Re-run normalisation and capture the exception each unparsed line raises."""
    from part2_so_rsi.workflow import BASE_RX, _normalise, _rx
    import re
    msgs = Counter()
    for r in cluster:
        line = preprocess(wf, r["task"]["line"])
        flags = re.I if wf["extractor"]["case_insensitive_regex"] else 0
        hit = False
        for fmt, base in BASE_RX.items():
            m = _rx(base.replace("SVC", wf["extractor"]["service_pattern"]), flags).match(line)
            if m:
                hit = True
                try:
                    _normalise(wf, fmt, m.groupdict())
                except Exception as ex:
                    msgs[(fmt, type(ex).__name__ + ": " + re.sub(r"'[^']*'", "<..>", str(ex))[:60])] += 1
                break
        if not hit:
            msgs[("no regex matched", "")] += 1
    top = msgs.most_common(1)[0][0] if msgs else None
    hyp = None
    if top and ("does not match" in top[1] or "unconverted" in top[1] or "month" in top[1]):
        hyp = [e for e in EDITS if e[1] == "date_order"]
    elif top and top[0] == "no regex matched":
        hyp = [e for e in EDITS if e[0] in ("extractor", "preprocess")]
    return {"probe": "exception_trace", "messages": {f"{k[0]} | {k[1]}": v for k, v in msgs.most_common(4)},
            "candidates": hyp}


def probe_residual(wf, cluster):
    """Timestamp residuals: constant offset? per-line offset? day/month swap?"""
    kinds = Counter()
    for r in cluster:
        p = r["pred"]
        if not p:
            continue
        a = datetime.strptime(p["ts"], "%Y-%m-%dT%H:%M:%SZ")
        b = datetime.strptime(r["task"]["truth"]["ts"], "%Y-%m-%dT%H:%M:%SZ")
        if a.day <= 12 and a.replace(month=a.day, day=a.month).date() == b.date():
            kinds["day_month_swap@" + r["format"]] += 1
        else:
            kinds[f"offset {int((a - b).total_seconds() // 60):+d}min"] += 1
    offsets = [k for k in kinds if k.startswith("offset")]
    cands = []
    if len(offsets) == 1:
        r_min = int(offsets[0].split()[1][:-3])
        cur = wf["timestamp"]["tz_mode"]
        if cur.startswith("fixed:"):
            want = f"fixed:{int(cur.split(':')[1]) + r_min}"
            cands += [e for e in EDITS if e[1] == "tz_mode" and e[2] == want]
    if len(offsets) > 1:
        cands += [e for e in EDITS if e[1] == "tz_mode" and e[2] == "per_line"]
    swaps = {k.split("@")[1] for k in kinds if k.startswith("day_month")}
    if swaps:
        cands += [e for e in EDITS if e[1] == "date_order" and e[2] in ("per_format", "dmy")]
    return {"probe": "residual_analysis", "residual_kinds": dict(kinds.most_common(6)), "candidates": cands}


def probe_unit_ratio(wf, cluster):
    ratios = Counter()
    for r in cluster:
        if r["pred"]:
            ratios[round(r["pred"]["latency_ms"] / max(r["task"]["truth"]["latency_ms"], 1), 3)] += 1
    cands = [e for e in EDITS if e[1] == "unit_mode" and (e[2] == "suffix" if len(ratios) > 1 else e[2] != wf["unit"]["unit_mode"])]
    return {"probe": "unit_ratio", "ratios": dict(ratios.most_common(4)), "candidates": cands}


def probe_alias_scan(wf, cluster):
    edits = []
    w = wf
    if not wf["level"]["uppercase_levels"]:
        e = ("level", "uppercase_levels", True, "param", 1.0)
        if sum("level" not in field_errors(run(apply_edit(w, e), r["task"]["line"]), r["task"]["truth"]) for r in cluster) > 0:
            edits.append(e); w = apply_edit(w, e)
    from part2_so_rsi.workflow import BASE_RX, _rx
    import re
    tokens = Counter()
    for r in cluster:
        line = preprocess(w, r["task"]["line"])
        for fmt, base in BASE_RX.items():
            m = _rx(base.replace("SVC", w["extractor"]["service_pattern"]),
                    re.I if w["extractor"]["case_insensitive_regex"] else 0).match(line)
            if m:
                tok = m.group("level").upper() if w["level"]["uppercase_levels"] else m.group("level")
                if w["level"]["level_map"].get(tok) != r["task"]["truth"]["level"]:
                    tokens[(tok, r["task"]["truth"]["level"])] += 1
                break
    # keep only token->level pairs that are consistent (a token always meaning one level)
    by_tok = {}
    for (tok, lvl), n in tokens.items():
        by_tok.setdefault(tok, Counter())[lvl] += n
    for tok, c in by_tok.items():
        lvl, n = c.most_common(1)[0]
        if n == sum(c.values()):
            edits.append(("level", "alias", (tok, lvl), "param", 0.4))
    return {"probe": "alias_scan", "unmapped_tokens": {f"{k[0]}->{k[1]}": v for k, v in tokens.most_common(6)},
            "candidates": [edits] if edits else []}


KIND_NAME = {"stage_replay": "stage_replay", "exception_trace": "exception_trace", "residual": "residual_analysis",
             "unit_ratio": "unit_ratio", "alias_scan": "alias_scan"}
FIRST_PROBE = {"service": "stage_replay", "no_parse": "stage_replay", "ts": "residual",
               "latency_ms": "unit_ratio", "level": "alias_scan"}
SECOND_PROBE = {"no_parse": "exception_trace"}   # used when stage replay refutes preprocessing
HYPOTHESES = {  # what an untested (w/o probes) inquiry would guess, per symptom
    "service": [("preprocess", "case_handling", "move_to_level_stage", "structural", .1),
                ("extractor", "service_pattern", r"[\w.-]+", "param", 1), ("extractor", "case_insensitive_regex", True, "param", 1)],
    "no_parse": [("preprocess", "case_handling", "move_to_level_stage", "structural", .1),
                 ("extractor", "case_insensitive_regex", True, "param", 1), ("timestamp", "date_order", "per_format", "structural", .1),
                 ("extractor", "service_pattern", r"\S+?", "param", 1)],
    "ts": [("timestamp", "tz_mode", "per_line", "structural", .1), ("timestamp", "tz_mode", "fixed:0", "param", 1),
           ("timestamp", "date_order", "per_format", "structural", .1), ("timestamp", "date_order", "dmy", "param", 1)],
    "latency_ms": [("unit", "unit_mode", "suffix", "structural", .1), ("unit", "unit_mode", "fixed:s", "param", 1),
                   ("unit", "unit_mode", "fixed:us", "param", 1)],
    "level": [("level", "uppercase_levels", True, "param", 1)] + [e for e in EDITS if e[1] == "alias"][:6],
}


# ===================================================================== methods
def naive(seed):
    rng = random.Random(seed)
    wf, log = copy.deepcopy(INITIAL_WORKFLOW), Log()
    for rnd in range(BUDGET):
        rep = failure_report(wf, DEV)
        if not rep:
            break
        sym, e = first_order_edit(wf, rep, rng)
        wf, *_ = attempt(wf, e, sym, rep, "F", log, rnd)
    return wf, log, []


def so_rsi(seed, probes=True, persistent=True):
    rng = random.Random(seed)
    wf, log = copy.deepcopy(INITIAL_WORKFLOW), Log()
    memory, trace = [], []          # memory = list of investigation records (JSON-able)
    last_flags, last_sym = [], None
    units = 0
    rnd = 0
    wf_version = 0
    while units < BUDGET:
        if not persistent:
            memory = []
        rep = failure_report(wf, DEV)
        if not rep:
            break
        passing = [t for t in DEV if solved(run(wf, t["line"]), t["truth"])][:40]
        active = next((m for m in memory if m["status"] in ("open", "ready_for_G")), None)
        refuted = {n for m in memory for n in m["refuted"]}
        if active is None and last_flags and last_sym and _cluster(rep, last_sym):
            seq = [FIRST_PROBE[last_sym]] + ([SECOND_PROBE[last_sym]] if last_sym in SECOND_PROBE else [])
            done = {(p_["probe"], m["wf_version"]) for m in memory if m["symptom"] == last_sym
                    and m["status"] == "deferred" for p_ in m["probes"]}
            seq = [k for k in seq if (KIND_NAME[k], wf_version) not in done]
            if probes and not seq:
                last_flags = []            # memory says: already investigated at this state
            else:
                pass
        if active is None and last_flags and last_sym and _cluster(rep, last_sym):
            active = {"wf_version": wf_version,"id": f"INV-{len(memory)+1:02d}", "symptom": last_sym,
                      "component": SYMPTOM_COMPONENT[last_sym], "triggered_by": last_flags,
                      "question": f"why does '{last_sym}' keep failing?",
                      "hypotheses": [edit_name(h) for h in HYPOTHESES[last_sym]],
                      "probes": [], "refuted": [], "next_check": (seq[0] if probes else None),
                      "candidate": None, "status": "open", "opened_round": rnd}
            memory.append(active)
            if not probes:      # untested mechanism hypothesis -> intervene directly (label H)
                hs = [h for h in HYPOTHESES[last_sym] if edit_name(h) not in refuted and current_value(wf, h) != h[2]]
                if hs:
                    h = rng.choice(hs)
                    wf, acc, flags = attempt(wf, h, last_sym, rep, "H", log, rnd); units += 1
                    wf_version += acc
                    active["status"] = "monitoring" if acc else "deferred"
                    if not acc:
                        active["refuted"].append(edit_name(h))
                    trace.append(f"r{rnd:02d} H  {edit_name(h)} -> {'accepted' if acc else 'rejected'}")
                    last_flags, last_sym = flags, last_sym
                    rnd += 1
                    continue
                active["status"] = "deferred"
        if active and active["status"] == "open" and probes:
            sym = active["symptom"]
            cl = _cluster(rep, sym)
            if not cl:
                active["status"] = "monitoring"
            else:
                kind = active["next_check"]
                if kind == "stage_replay":
                    res = probe_stage_replay(wf, cl)
                    cands = list(res["supports"])
                    if not cands and sym in SECOND_PROBE:
                        active["next_check"] = SECOND_PROBE[sym]
                    elif not cands:
                        active["next_check"] = None
                elif kind == "exception_trace":
                    res = probe_exception_trace(wf, cl); cands = res["candidates"] or []
                elif kind == "residual":
                    res = probe_residual(wf, cl); cands = res["candidates"]
                elif kind == "unit_ratio":
                    res = probe_unit_ratio(wf, cl); cands = res["candidates"]
                elif kind == "alias_scan":
                    res = probe_alias_scan(wf, cl); cands = res["candidates"]
                elif kind == "isolation_check":
                    best, bestv = None, None
                    for c in active["pending"]:
                        fx, br = isolation_check(wf, c, cl, passing)
                        v = fx - 2 * br
                        if best is None or v > bestv:
                            best, bestv = c, v
                    res = {"probe": "isolation_check", "best": edit_name(best) if best else None, "net": bestv}
                    cands = []
                    if best is not None and bestv > 0:
                        active["candidate"] = best; active["status"] = "ready_for_G"
                    else:
                        active["status"] = "deferred"; active["refuted"] += [edit_name(c) for c in active["pending"]]
                else:
                    res, cands = {"probe": "none"}, []
                    active["status"] = "deferred"
                cands = [c for c in cands if c and edit_name(c) not in refuted]
                if kind != "isolation_check":
                    if cands:
                        active["pending"] = cands; active["next_check"] = "isolation_check"
                    elif active["next_check"] == kind or active["next_check"] is None:
                        active["status"] = "deferred"
                active["probes"].append({"round": rnd, **{k: (edit_name(v) if isinstance(v, (tuple, list)) and v and isinstance(v[0], (str, tuple)) and k == "supports" else v)
                                                       for k, v in res.items() if k != "candidates"}})
                log.rows.append({"round": rnd, "label": "I", "symptom": sym, "probe": res["probe"], "flags": []})
                trace.append(f"r{rnd:02d} I  {active['id']} probe={res['probe']} -> "
                             f"{'next=' + str(active.get('next_check')) if active['status'] == 'open' else active['status']}")
                units += 1; rnd += 1; last_flags = []
                continue
        if active and active["status"] == "ready_for_G":
            g = active["candidate"]; sym = active["symptom"]
            wf, acc, flags = attempt(wf, g, sym, rep, "G", log, rnd); units += 1
            wf_version += acc
            active["status"] = "monitoring" if acc else "deferred"
            if not acc:
                active["refuted"].append(edit_name(g))
            trace.append(f"r{rnd:02d} G  {active['id']} {edit_name(g)} -> {'accepted' if acc else 'rejected'}")
            last_flags, last_sym = [], sym
            rnd += 1
            continue
        sym, e = first_order_edit(wf, rep, rng)
        wf, acc, flags = attempt(wf, e, sym, rep, "F", log, rnd); units += 1
        wf_version += acc
        trace.append(f"r{rnd:02d} F  {edit_name(e)} -> {'accepted' if acc else 'rejected'}  flags={flags}")
        last_flags, last_sym = flags, sym
        rnd += 1
    for m in memory:
        m.pop("pending", None)
        if m.get("candidate"):
            m["candidate"] = edit_name(m["candidate"])
    return wf, log, (memory, trace)


METHODS = {"Naive RSI": lambda s: naive(s),
           "SO-RSI": lambda s: so_rsi(s),
           "SO-RSI w/o executable probes": lambda s: so_rsi(s, probes=False),
           "SO-RSI w/o persistent memory": lambda s: so_rsi(s, persistent=False)}


def behaviour(log):
    att = [r for r in log.rows if r["label"] in "FGH"]
    lab = Counter(r["label"] for r in log.rows)
    return {"recurrence": sum("recurrence" in r["flags"] for r in att),
            "opposing": sum("opposing" in r["flags"] for r in att),
            "mismatch": sum("mismatch" in r["flags"] for r in att),
            "zero_progress": sum(not r["accepted"] for r in att),
            "labels": dict(lab)}


def main(n_runs=10):
    os.makedirs(OUT, exist_ok=True)
    print("=" * 72)
    print("SO-RSI on the LogSmith workflow  (arXiv:2610.05701 mechanism, laptop substitutions)")
    print("=" * 72)
    init = score(INITIAL_WORKFLOW, TEST) / len(TEST) * 100
    print(f"dev={len(DEV)} test={len(TEST)}  budget={BUDGET} units/run  runs={n_runs}")
    print(f"Initial workflow held-out pass rate: {init:.1f}%\n")
    res, beh, keep = {}, {}, {}
    for name, fn in METHODS.items():
        res[name], beh[name] = [], []
        for s in range(n_runs):
            wf, log, extra = fn(s)
            res[name].append(score(wf, TEST) / len(TEST) * 100)
            beh[name].append(behaviour(log))
            if s == 0:
                keep[name] = (wf, log, extra)
    print("Held-out pass rate (%), mean ± SD over runs   [paper Table format]")
    print(f"  {'Initial workflow':32s} {init:6.1f}")
    for k, v in res.items():
        print(f"  {k:32s} {np.mean(v):6.1f} ± {np.std(v, ddof=1):4.1f}   runs: {[round(x) for x in v]}")
    d = np.array(res["SO-RSI"]) - np.array(res["Naive RSI"])
    print(f"\nSO-RSI − Naive RSI: {d.mean():+.1f} pts (paired over {n_runs} seeds; "
          f"SO-RSI better in {int((d > 0).sum())}/{n_runs}, tie {int((d == 0).sum())})")
    print("\nBehaviour per run (means over runs; counted on edit attempts)")
    print(f"  {'method':32s} {'recur':>6} {'oppose':>7} {'mismatch':>9} {'rejected':>9}   label mix")
    for k, bs in beh.items():
        lab = Counter()
        for b in bs:
            lab.update(b["labels"])
        tot = sum(lab.values())
        mix = " ".join(f"{l}:{lab[l]/tot:.0%}" for l in "FHIG" if lab[l])
        print(f"  {k:32s} {np.mean([b['recurrence'] for b in bs]):6.1f} {np.mean([b['opposing'] for b in bs]):7.1f} "
              f"{np.mean([b['mismatch'] for b in bs]):9.1f} {np.mean([b['zero_progress'] for b in bs]):9.1f}   {mix}")
    # show the inquiry of seed 0
    wf, log, (memory, trace) = keep["SO-RSI"]
    print("\nSO-RSI seed 0 — round-by-round trace")
    for t in trace:
        print("  " + t)
    print("\nSO-RSI seed 0 — final workflow")
    print("  " + json.dumps({k: v for k, v in wf.items() if k != "level"}))
    print("  level:", wf["level"]["uppercase_levels"], sorted(wf["level"]["level_map"].items()))
    json.dump(memory, open(os.path.join(OUT, "inquiry_memory_seed0.json"), "w"), indent=1, default=str)
    nw, nlog, _ = keep["Naive RSI"]
    print("\nNaive RSI seed 0 — final workflow")
    print("  " + json.dumps({k: v for k, v in nw.items() if k != "level"}))
    print("\nNaive RSI seed 0 — first 15 attempts")
    for r in nlog.rows[:15]:
        print(f"  r{r['round']:02d} F  {edit_name(r['edit']):45s} target={r['symptom']:10s} "
              f"{'ACCEPT' if r['accepted'] else 'reject'}  flags={r['flags']}")
    json.dump({"results": res, "behaviour": beh, "initial": init},
              open(os.path.join(OUT, "so_rsi_results.json"), "w"), indent=1)
    plot(res, init)


def plot(res, init):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ks = list(res)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(range(len(ks) + 1), [init] + [np.mean(res[k]) for k in ks],
            xerr=[0] + [np.std(res[k], ddof=1) for k in ks],
            color=["#9aa0a6", "#9aa0a6", "#1a73e8", "#7baaf7", "#7baaf7"])
    ax.set_yticks(range(len(ks) + 1)); ax.set_yticklabels(["Initial workflow"] + ks); ax.invert_yaxis()
    ax.set_xlabel("held-out pass rate (%) — mean ± SD"); ax.set_title("SO-RSI vs Naive RSI on LogSmith (40-unit budget)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "so_rsi_results.png"), dpi=130)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
