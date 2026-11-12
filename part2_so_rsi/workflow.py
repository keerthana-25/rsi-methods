"""
The *workflow* that SO-RSI edits (arXiv:2610.05701 edits workflows: reusable
control components, never model weights).

LogSmith workflow = 5 components, each with settings:
  preprocess : lowercase_line, strip_ansi, strip_ws
  extractor  : case_insensitive_regex, service_pattern
  timestamp  : tz_mode ('fixed:<minutes>' | 'per_line'), date_order ('mdy'|'dmy'|'per_format')
  unit       : unit_mode ('fixed:<ms|s|us>' | 'suffix')
  level      : uppercase_levels, level_map

INITIAL_WORKFLOW contains four planted defects whose symptoms show up in a
different place from their cause (the situation SO-RSI is designed for):
  D1 lowercase_line=True   -> symptoms: wrong *service* (java), *no_parse* (ansi, klog), wrong *level*
  D2 tz_mode='fixed:-480'  -> every non-epoch timestamp off by 8h; JSON lines carry their own offsets
  D3 date_order='mdy'      -> java (dd/mm) timestamps swapped or unparseable; usdate needs mdy
  D4 unit_mode='fixed:ms'  -> '1.2s' and klog micro-seconds read as ms
plus missing level aliases (an ordinary first-order defect).
"""
import copy
import re
from datetime import datetime, timedelta, timezone

from common.logdata import solved, field_errors

BASE_RX = {
    "plain":  r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d{3} (?P<level>\w+) \[(?P<service>SVC)\] request done in (?P<lat>\d+)(?P<unit>ms)$",
    "json":   r'^\{"time":"(?P<ts>[\d\-t:T]+)\.\d+(?P<tz>[zZ]|[+-]\d{2}:\d{2})","lvl":"(?P<level>\w+)","svc":"(?P<service>SVC)","dur":"(?P<lat>[\d.]+)(?P<unit>ms|s)"\}$',
    "syslog": r"^(?P<ts>\w{3} +\d{1,2} \d{2}:\d{2}:\d{2}) \S+ (?P<service>SVC)\[\d+\]: <(?P<level>\w+)> latency=(?P<lat>\d+) (?P<unit>ms)$",
    "logfmt": r"^ts=(?P<ts>\d+) level=(?P<level>\w+) service=(?P<service>SVC) took=(?P<lat>[\d.]+)(?P<unit>ms|s)$",
    "java":   r"^\[(?P<ts>\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2})\.\d{3}\] (?P<level>\w+) c\.acme\.(?P<service>SVC) - slow call (?P<lat>\d+) (?P<unit>ms)$",
    "usdate": r"^(?P<ts>\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2} [AP]M) \| (?P<level>\w+) \| (?P<service>SVC) \| (?P<lat>\d+)(?P<unit>ms)$",
    "ansi":   r"^(?P<level>[A-Z]+) (?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})Z (?P<service>SVC): upstream latency (?P<lat>\d+)(?P<unit>ms)$",
    "klog":   r"^(?P<level>[IWEF])(?P<ts>\d{4} \d{2}:\d{2}:\d{2})\.\d+ +\d+ \S+\] latency_us=(?P<lat>\d+) svc=(?P<service>SVC)$",
}
TS_FMT = {"plain": "%Y-%m-%d %H:%M:%S", "json": "%Y-%m-%dT%H:%M:%S", "syslog": "%Y %b %d %H:%M:%S",
          "ansi": "%Y-%m-%dT%H:%M:%S", "klog": "%Y %m%d %H:%M:%S"}
NATIVE_DATE_ORDER = {"java": "dmy", "usdate": "mdy"}
FIELD_UNIT = {"klog": "us"}  # latency field name says micro-seconds
CANON = {"DEBUG": "DEBUG", "INFO": "INFO", "WARN": "WARN", "ERROR": "ERROR"}

INITIAL_WORKFLOW = {
    "preprocess": {"lowercase_line": True, "strip_ansi": True, "strip_ws": True},
    "extractor": {"case_insensitive_regex": False, "service_pattern": r"[\w-]+"},
    "timestamp": {"tz_mode": "fixed:-480", "date_order": "mdy"},
    "unit": {"unit_mode": "fixed:ms"},
    "level": {"uppercase_levels": False, "level_map": dict(CANON)},
}

_RXC = {}


def _rx(pat, flags):
    k = (pat, flags)
    if k not in _RXC:
        _RXC[k] = re.compile(pat, flags)
    return _RXC[k]


def preprocess(wf, line):
    p = wf["preprocess"]
    if p["strip_ansi"]:
        line = re.sub(r"\x1b\[\d+m", "", line)
    if p["strip_ws"]:
        line = line.strip()
    if p["lowercase_line"]:
        line = line.lower()
    return line


def extract(wf, line):
    """Run extractor+normalisers on an already-preprocessed line.
    Returns (record or None, format or None)."""
    flags = re.I if wf["extractor"]["case_insensitive_regex"] else 0
    for fmt, base in BASE_RX.items():
        m = _rx(base.replace("SVC", wf["extractor"]["service_pattern"]), flags).match(line)
        if not m:
            continue
        g = m.groupdict()
        try:
            return _normalise(wf, fmt, g), fmt
        except Exception:
            return None, fmt
    return None, None


def _normalise(wf, fmt, g):
    t = wf["timestamp"]
    raw = g["ts"]
    if fmt == "logfmt":
        dt = datetime.fromtimestamp(int(raw), tz=timezone.utc).replace(tzinfo=None)
    else:
        if fmt in ("java", "usdate"):
            order = NATIVE_DATE_ORDER[fmt] if t["date_order"] == "per_format" else t["date_order"]
            d = "%d/%m/%Y" if order == "dmy" else "%m/%d/%Y"
            dt = datetime.strptime(raw, d + (" %I:%M:%S %p" if fmt == "usdate" else " %H:%M:%S"))
        else:
            r = f"2026 {raw}" if fmt in ("syslog", "klog") else raw
            dt = datetime.strptime(r.upper() if fmt == "json" else r, TS_FMT[fmt])
        if t["tz_mode"] == "per_line":
            tz = g.get("tz")
            if tz and tz.upper() != "Z":
                s = 1 if tz[0] == "+" else -1
                hh, mm = tz[1:].split(":")
                dt -= s * timedelta(hours=int(hh), minutes=int(mm))
        else:
            dt -= timedelta(minutes=int(t["tz_mode"].split(":")[1]))
    um = wf["unit"]["unit_mode"]
    unit = (g.get("unit") or FIELD_UNIT.get(fmt, "ms")) if um == "suffix" else um.split(":")[1]
    ms = float(g["lat"]) * {"ms": 1, "s": 1000, "us": 0.001}[unit.lower()]
    lv = g["level"].upper() if wf["level"]["uppercase_levels"] else g["level"]
    return {"ts": dt.strftime("%Y-%m-%dT%H:%M:%SZ"), "level": wf["level"]["level_map"].get(lv),
            "service": g["service"], "latency_ms": int(round(ms))}


def run(wf, line):
    return extract(wf, preprocess(wf, line))[0]


def score(wf, tasks):
    return sum(solved(run(wf, t["line"]), t["truth"]) for t in tasks)


def failure_report(wf, tasks):
    """What a test runner shows: for each failing task, which fields differ
    (expected vs actual), and the format the line came from."""
    out = []
    for t in tasks:
        p = run(wf, t["line"])
        if not solved(p, t["truth"]):
            out.append({"task": t, "pred": p, "fields": field_errors(p, t["truth"]), "format": t["format"]})
    return out


# ------------------------------------------------------------------ edit space
def all_edits():
    """Every edit either method may make: (component, setting, value, kind, prior).
    kind='param' = surface tweak; kind='structural' = changes how a component works.
    prior = how often an undirected (first-order) editor proposes it; structural
    edits are rarer, mirroring the paper's finding that 64% of logged attempts
    were direct repairs."""
    E = []
    for v in ["fixed:0", "fixed:-480", "fixed:330", "fixed:60"]:
        E.append(("timestamp", "tz_mode", v, "param", 1.0))
    for v in ["mdy", "dmy"]:
        E.append(("timestamp", "date_order", v, "param", 1.0))
    E.append(("timestamp", "tz_mode", "per_line", "structural", 0.1))
    E.append(("timestamp", "date_order", "per_format", "structural", 0.1))
    for v in ["fixed:ms", "fixed:s", "fixed:us"]:
        E.append(("unit", "unit_mode", v, "param", 1.0))
    E.append(("unit", "unit_mode", "suffix", "structural", 0.1))
    for a, c in [("WARNING", "WARN"), ("WRN", "WARN"), ("W", "WARN"), ("ERR", "ERROR"), ("E", "ERROR"),
                 ("SEVERE", "ERROR"), ("INF", "INFO"), ("I", "INFO"), ("DBG", "DEBUG"), ("D", "DEBUG"),
                 ("FINE", "DEBUG"), ("FINE", "INFO"), ("SEVERE", "WARN"), ("W", "INFO")]:
        E.append(("level", "alias", (a, c), "param", 0.4))
    E.append(("level", "uppercase_levels", True, "param", 1.0))
    E.append(("level", "uppercase_levels", False, "param", 1.0))
    E.append(("extractor", "case_insensitive_regex", True, "param", 1.0))
    E.append(("extractor", "case_insensitive_regex", False, "param", 1.0))
    for v in [r"[\w-]+", r"[\w.-]+", r"\S+?"]:
        E.append(("extractor", "service_pattern", v, "param", 1.0))
    for s in ["lowercase_line", "strip_ansi", "strip_ws"]:
        for v in [True, False]:
            E.append(("preprocess", s, v, "param", 1.0))
    E.append(("preprocess", "case_handling", "move_to_level_stage", "structural", 0.1))
    return E


def apply_edit(wf, edit):
    comp, setting, value, *_ = edit
    w = copy.deepcopy(wf)
    if setting == "alias":
        w["level"]["level_map"][value[0]] = value[1]
    elif setting == "case_handling":       # structural: stop lowercasing text, normalise level case instead
        w["preprocess"]["lowercase_line"] = False
        w["level"]["uppercase_levels"] = True
    else:
        w[comp][setting] = value
    return w


def current_value(wf, edit):
    comp, setting, value, *_ = edit
    if setting == "alias":
        return wf["level"]["level_map"].get(value[0])
    if setting == "case_handling":
        return None
    return wf[comp][setting]
