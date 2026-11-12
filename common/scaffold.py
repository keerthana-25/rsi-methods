"""
The *scaffold* that the RSI methods edit: a small Python file of parsing rules
and settings (rendered as real source text), plus a fixed engine that executes it.

  render_source(config) -> str   the scaffold file an edit changes (diffable text)
  load_source(src)      -> config by exec()-ing that text (edits really run)
  parse_line(config, line) -> record or None
  evaluate(config, tasks)  -> number of solved tasks (the binary checker)

RULE_LIBRARY holds candidate rules an edit proposer can insert: one correct rule
per format and several plausible-but-wrong variants (wrong date order, ignored
timezone, wrong unit, greedy pattern). The proposer does not know which is which.
"""
import copy
import difflib
import re
from datetime import datetime, timedelta, timezone

from common.logdata import solved, field_errors

CANON = {"DEBUG": "DEBUG", "INFO": "INFO", "WARN": "WARN", "ERROR": "ERROR"}

TS = r"\d{4}-\d{2}-\d{2}"
RULE_LIBRARY = {
    # ---------------- plain
    "plain_a": dict(fmt="plain", pattern=r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d{3} (?P<level>\w+) \[(?P<service>[\w-]+)\] request done in (?P<lat>\d+)ms$",
                     ts_kind="strptime", ts_format="%Y-%m-%d %H:%M:%S", tz="utc", year=False, lat_unit="ms"),
    "plain_b": dict(fmt="plain", pattern=r"^(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d{3} (?P<level>\w+) \[(?P<service>\w+)\] request done in (?P<lat>\d+)ms$",
                     ts_kind="strptime", ts_format="%Y-%m-%d %H:%M:%S", tz="utc", year=False, lat_unit="ms"),
    # ---------------- json
    "json_b": dict(fmt="json", pattern=r'^\{"time":"(?P<ts>[\d\-T:]+)\.\d+(?P<tz>Z|[+-]\d{2}:\d{2})","lvl":"(?P<level>\w+)","svc":"(?P<service>[\w-]+)","dur":"(?P<lat>[\d.]+)(?P<unit>ms|s)"\}$',
                    ts_kind="strptime", ts_format="%Y-%m-%dT%H:%M:%S", tz="group", year=False, lat_unit="auto"),
    "json_c": dict(fmt="json", pattern=r'^\s*\{"time":"(?P<ts>[\d\-T:]+)\.\d+(?P<tz>Z|[+-]\d{2}:\d{2})","lvl":"(?P<level>\w+)","svc":"(?P<service>[\w-]+)","dur":"(?P<lat>[\d.]+)(?P<unit>ms|s)"\}$',
                    ts_kind="strptime", ts_format="%Y-%m-%dT%H:%M:%S", tz="group", year=False, lat_unit="auto"),
    "json_a": dict(fmt="json", pattern=r'^\{"time":"(?P<ts>[\d\-T:]+)\.\d+(?:Z|[+-]\d{2}:\d{2})","lvl":"(?P<level>\w+)","svc":"(?P<service>[\w-]+)","dur":"(?P<lat>[\d.]+)(?P<unit>ms|s)"\}$',
                    ts_kind="strptime", ts_format="%Y-%m-%dT%H:%M:%S", tz="utc", year=False, lat_unit="auto"),
    "json_d": dict(fmt="json", pattern=r'^\{"time":"(?P<ts>[\d\-T:]+)\.\d+(?P<tz>Z|[+-]\d{2}:\d{2})","lvl":"(?P<level>\w+)","svc":"(?P<service>[\w-]+)","dur":"(?P<lat>[\d.]+)\w*"\}$',
                    ts_kind="strptime", ts_format="%Y-%m-%dT%H:%M:%S", tz="group", year=False, lat_unit="ms"),
    # ---------------- syslog
    "syslog_b": dict(fmt="syslog", pattern=r"^(?P<ts>\w{3} +\d{1,2} \d{2}:\d{2}:\d{2}) \S+ (?P<service>[\w-]+)\[\d+\]: <(?P<level>\w+)> latency=(?P<lat>\d+) ms$",
                      ts_kind="strptime", ts_format="%b %d %H:%M:%S", tz="utc", year=True, lat_unit="ms"),
    "syslog_a": dict(fmt="syslog", pattern=r"^(?P<ts>\w{3} +\d{1,2} \d{2}:\d{2}:\d{2}) (?P<service>\S+) [\w-]+\[\d+\]: <(?P<level>\w+)> latency=(?P<lat>\d+) ms$",
                      ts_kind="strptime", ts_format="%b %d %H:%M:%S", tz="utc", year=True, lat_unit="ms"),
    # ---------------- logfmt
    "logfmt_a": dict(fmt="logfmt", pattern=r"^ts=(?P<ts>\d+) level=(?P<level>\w+) service=(?P<service>[\w-]+) took=(?P<lat>[\d.]+)(?P<unit>ms|s)$",
                      ts_kind="epoch", ts_format="", tz="utc", year=False, lat_unit="auto"),
    "logfmt_b": dict(fmt="logfmt", pattern=r"^ts=(?P<ts>\d+) level=(?P<level>\w+) service=(?P<service>[\w-]+) took=(?P<lat>[\d.]+)\w*$",
                      ts_kind="epoch", ts_format="", tz="utc", year=False, lat_unit="ms"),
    # ---------------- java (DD/MM/YYYY)
    "java_b": dict(fmt="java", pattern=r"^\[(?P<ts>\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2})\.\d{3}\] (?P<level>\w+) c\.acme\.(?P<service>\w+) - slow call (?P<lat>\d+) ms$",
                    ts_kind="strptime", ts_format="%d/%m/%Y %H:%M:%S", tz="utc", year=False, lat_unit="ms"),
    "java_a": dict(fmt="java", pattern=r"^\[(?P<ts>\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2})\.\d{3}\] (?P<level>\w+) c\.acme\.(?P<service>\w+) - slow call (?P<lat>\d+) ms$",
                    ts_kind="strptime", ts_format="%m/%d/%Y %H:%M:%S", tz="utc", year=False, lat_unit="ms"),
    # ---------------- usdate (MM/DD/YYYY 12h)
    "usdate_b": dict(fmt="usdate", pattern=r"^(?P<ts>\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2} [AP]M) \| (?P<level>\w+) \| (?P<service>[\w-]+) \| (?P<lat>\d+)ms$",
                      ts_kind="strptime", ts_format="%m/%d/%Y %I:%M:%S %p", tz="utc", year=False, lat_unit="ms"),
    "usdate_a": dict(fmt="usdate", pattern=r"^(?P<ts>\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}) [AP]M \| (?P<level>\w+) \| (?P<service>[\w-]+) \| (?P<lat>\d+)ms$",
                      ts_kind="strptime", ts_format="%m/%d/%Y %H:%M:%S", tz="utc", year=False, lat_unit="ms"),
    # ---------------- ansi (needs STRIP_ANSI, or the raw-escape rule)
    "ansi_a": dict(fmt="ansi", pattern=r"^(?P<level>[A-Z]+) (?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})Z (?P<service>[\w-]+): upstream latency (?P<lat>\d+)ms$",
                    ts_kind="strptime", ts_format="%Y-%m-%dT%H:%M:%S", tz="utc", year=False, lat_unit="ms"),
    "ansi_b": dict(fmt="ansi", pattern=r"^\x1b\[\d+m(?P<level>[A-Z]+)\x1b\[0m (?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})Z (?P<service>[\w-]+): upstream latency (?P<lat>\d+)ms$",
                    ts_kind="strptime", ts_format="%Y-%m-%dT%H:%M:%S", tz="utc", year=False, lat_unit="ms"),
    # ---------------- klog (micro-seconds latency, MMDD, no year)
    "klog_b": dict(fmt="klog", pattern=r"^(?P<level>[IWEF])(?P<ts>\d{4} \d{2}:\d{2}:\d{2})\.\d+ +\d+ \S+\] latency_us=(?P<lat>\d+) svc=(?P<service>[\w-]+)$",
                    ts_kind="strptime", ts_format="%m%d %H:%M:%S", tz="utc", year=True, lat_unit="us"),
    "klog_a": dict(fmt="klog", pattern=r"^(?P<level>[IWEF])(?P<ts>\d{4} \d{2}:\d{2}:\d{2})\.\d+ +\d+ \S+\] latency_us=(?P<lat>\d+) svc=(?P<service>[\w-]+)$",
                    ts_kind="strptime", ts_format="%m%d %H:%M:%S", tz="utc", year=True, lat_unit="ms"),
    # ---------------- greedy distractor: matches many formats, extracts junk
    "greedy_a": dict(fmt="any", pattern=r".*?(?P<ts>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}).*?(?P<level>[A-Z]{4,5}).*?(?P<lat>\d+) ?ms",
                       ts_kind="strptime", ts_format="%Y-%m-%d %H:%M:%S", tz="utc", year=False, lat_unit="ms"),
}

LEVEL_ALIASES = {  # alias -> canonical; some proposals will be wrong on purpose
    "WARNING": "WARN", "WRN": "WARN", "W": "WARN", "ERR": "ERROR", "E": "ERROR",
    "SEVERE": "ERROR", "INF": "INFO", "I": "INFO", "DBG": "DEBUG", "D": "DEBUG", "FINE": "DEBUG",
}
WRONG_ALIASES = {"FINE": "INFO", "W": "WARNING", "SEVERE": "WARN", "E": "WARN"}


def root_config():
    return {
        "STRIP_ANSI": False,
        "STRIP_WS": False,
        "UPPERCASE_LEVELS": False,
        "DEFAULT_YEAR": 2026,
        "LEVEL_MAP": dict(CANON),
        "RULES": [dict(name="plain_a", **RULE_LIBRARY["plain_a"])],
    }


# ------------------------------------------------------------- source <-> config
def render_source(cfg):
    out = ["# LogSmith parser scaffold (edited by the RSI loop)",
           f"STRIP_ANSI = {cfg['STRIP_ANSI']!r}",
           f"STRIP_WS = {cfg['STRIP_WS']!r}",
           f"UPPERCASE_LEVELS = {cfg['UPPERCASE_LEVELS']!r}",
           f"DEFAULT_YEAR = {cfg['DEFAULT_YEAR']!r}",
           "LEVEL_MAP = {"]
    for k in sorted(cfg["LEVEL_MAP"]):
        out.append(f"    {k!r}: {cfg['LEVEL_MAP'][k]!r},")
    out.append("}")
    out.append("RULES = [")
    for r in cfg["RULES"]:
        out.append("    dict(")
        for k in ["name", "fmt", "pattern", "ts_kind", "ts_format", "tz", "year", "lat_unit"]:
            out.append(f"        {k}={r[k]!r},")
        out.append("    ),")
    out.append("]")
    return "\n".join(out) + "\n"


def load_source(src):
    ns = {}
    exec(compile(src, "<scaffold>", "exec"), {}, ns)
    return {k: ns[k] for k in ["STRIP_ANSI", "STRIP_WS", "UPPERCASE_LEVELS", "DEFAULT_YEAR", "LEVEL_MAP", "RULES"]}


def unified_diff(src_a, src_b):
    return "".join(difflib.unified_diff(src_a.splitlines(True), src_b.splitlines(True), "parent.py", "child.py", n=0))


# ------------------------------------------------------------- engine
ANSI_RE = re.compile(r"\x1b\[\d+m")
_RX = {}


def _rx(p):
    if p not in _RX:
        _RX[p] = re.compile(p)
    return _RX[p]


def _extract(cfg, rule, m):
    g = m.groupdict()
    raw_ts = g["ts"]
    if rule["ts_kind"] == "epoch":
        dt = datetime.fromtimestamp(int(raw_ts), tz=timezone.utc).replace(tzinfo=None)
    else:
        if rule["year"]:
            dt = datetime.strptime(f"{cfg['DEFAULT_YEAR']} {raw_ts}", "%Y " + rule["ts_format"])
        else:
            dt = datetime.strptime(raw_ts, rule["ts_format"])
        if rule["tz"] == "group" and g.get("tz") and g["tz"] != "Z":
            sign = 1 if g["tz"][0] == "+" else -1
            hh, mm = g["tz"][1:].split(":")
            dt = dt - sign * timedelta(hours=int(hh), minutes=int(mm))
    lvl = g["level"].upper() if cfg["UPPERCASE_LEVELS"] else g["level"]
    level = cfg["LEVEL_MAP"].get(lvl)
    unit = g.get("unit") if rule["lat_unit"] == "auto" else rule["lat_unit"]
    val = float(g["lat"])
    ms = {"ms": val, "s": val * 1000, "us": val / 1000}.get(unit, val)
    return {"ts": dt.strftime("%Y-%m-%dT%H:%M:%SZ"), "level": level,
            "service": g.get("service"), "latency_ms": int(round(ms))}


def preprocess(cfg, line):
    if cfg["STRIP_ANSI"]:
        line = ANSI_RE.sub("", line)
    if cfg["STRIP_WS"]:
        line = line.strip()
    return line


def parse_line(cfg, line, return_rule=False):
    line = preprocess(cfg, line)
    for rule in cfg["RULES"]:
        m = _rx(rule["pattern"]).match(line)
        if m:
            try:
                rec = _extract(cfg, rule, m)
            except Exception:
                rec = None   # first matching rule owns the line, even if it crashes
            return (rec, rule["name"]) if return_rule else rec
    return (None, None) if return_rule else None


def evaluate(cfg, tasks):
    return sum(solved(parse_line(cfg, t["line"]), t["truth"]) for t in tasks)


def failures(cfg, tasks):
    out = []
    for t in tasks:
        p, rn = parse_line(cfg, t["line"], return_rule=True)
        if not solved(p, t["truth"]):
            out.append({"task": t, "pred": p, "rule": rn, "errors": field_errors(p, t["truth"])})
    return out


# ------------------------------------------------------------- edit proposer
def propose_edit(cfg, rng):
    """Stand-in for the paper's LLM edit generator: one random, plausible edit.
    Returns (child_config, description). Some edits help, many do not."""
    c = copy.deepcopy(cfg)
    names = [r["name"] for r in c["RULES"]]
    ops = ["add_rule", "add_rule", "add_rule", "remove_rule", "move_rule",
           "add_alias", "flag", "flag", "year"]
    op = rng.choice(ops)
    if op == "add_rule":
        cand = [n for n in RULE_LIBRARY if n not in names]
        if cand:
            n = rng.choice(cand)
            pos = rng.randint(0, len(c["RULES"]))
            c["RULES"].insert(pos, dict(name=n, **RULE_LIBRARY[n]))
            return c, f"add rule {n} at {pos}"
    if op == "remove_rule" and len(c["RULES"]) > 1:
        i = rng.randrange(len(c["RULES"]))
        n = c["RULES"].pop(i)["name"]
        return c, f"remove rule {n}"
    if op == "move_rule" and len(c["RULES"]) > 1:
        i = rng.randrange(len(c["RULES"]))
        r = c["RULES"].pop(i)
        j = rng.randint(0, len(c["RULES"]))
        c["RULES"].insert(j, r)
        return c, f"move rule {r['name']} {i}->{j}"
    if op == "add_alias":
        pool = list(LEVEL_ALIASES.items()) + list(WRONG_ALIASES.items())
        k, v = rng.choice(pool)
        c["LEVEL_MAP"][k] = v
        return c, f"alias {k}->{v}"
    if op == "flag":
        f = rng.choice(["STRIP_ANSI", "STRIP_WS", "UPPERCASE_LEVELS"])
        c[f] = not c[f]
        return c, f"set {f}={c[f]}"
    if op == "year":
        c["DEFAULT_YEAR"] = rng.choice([2025, 2026, 2027])
        return c, f"DEFAULT_YEAR={c['DEFAULT_YEAR']}"
    # fallback when the chosen op was impossible
    k, v = rng.choice(list(LEVEL_ALIASES.items()))
    c["LEVEL_MAP"][k] = v
    return c, f"alias {k}->{v}"


def oracle_config():
    """A hand-written config that should solve everything (used only to check
    the generator/engine, never given to any RSI method)."""
    c = root_config()
    c["STRIP_ANSI"] = True
    c["UPPERCASE_LEVELS"] = True
    c["LEVEL_MAP"].update(LEVEL_ALIASES)
    c["RULES"] = [dict(name=n, **RULE_LIBRARY[n]) for n in
                  ["plain_a", "json_c", "syslog_b", "logfmt_a", "java_b", "usdate_b", "ansi_a", "klog_b"]]
    return c
