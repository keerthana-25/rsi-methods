"""
Shared problem area for every codelab: LogSmith — extracting incident-triage
fields from heterogeneous server log lines.

Each task is ONE raw log line. The correct answer is a record
    {"ts": "YYYY-MM-DDTHH:MM:SSZ" (UTC), "level": DEBUG|INFO|WARN|ERROR,
     "service": str, "latency_ms": int}
A task is solved only if all four fields match exactly (binary verifier).

The data is SYNTHETIC and seeded: a generator draws the true record first and
then renders it in one of eight real-world-style formats, so the ground truth is
known exactly. Nothing here is downloaded.
"""
import random
from datetime import datetime, timedelta, timezone

FORMATS = ["plain", "json", "syslog", "logfmt", "java", "usdate", "ansi", "klog"]
SERVICES = ["orders-api", "payments", "billing", "auth-svc", "search", "gateway", "cart", "inventory"]
JAVA_CLASSES = ["InventoryService", "OrderService", "PaymentGateway", "UserCache"]
LEVELS = ["DEBUG", "INFO", "WARN", "ERROR"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# how each format spells a level (canonical -> list of spellings)
LEVEL_SPELLINGS = {
    "plain":  {"DEBUG": ["DEBUG"], "INFO": ["INFO"], "WARN": ["WARN", "WARNING"], "ERROR": ["ERROR"]},
    "json":   {"DEBUG": ["debug"], "INFO": ["info"], "WARN": ["warn"], "ERROR": ["error"]},
    "syslog": {"DEBUG": ["DBG"], "INFO": ["INF"], "WARN": ["WRN"], "ERROR": ["ERR"]},
    "logfmt": {"DEBUG": ["debug"], "INFO": ["info"], "WARN": ["warning"], "ERROR": ["error"]},
    "java":   {"DEBUG": ["FINE"], "INFO": ["INFO"], "WARN": ["WARNING"], "ERROR": ["SEVERE"]},
    "usdate": {"DEBUG": ["D"], "INFO": ["I"], "WARN": ["W"], "ERROR": ["E"]},
    "ansi":   {"DEBUG": ["DEBUG"], "INFO": ["INFO"], "WARN": ["WARN"], "ERROR": ["ERROR"]},
    "klog":   {"DEBUG": ["I"], "INFO": ["I"], "WARN": ["W"], "ERROR": ["E"]},
}
ANSI_COLOR = {"DEBUG": 36, "INFO": 32, "WARN": 33, "ERROR": 31}
TZ_CHOICES = [0, 330, -480, 60, -300]  # minutes; json lines carry explicit offsets


def _iso(dt_utc):
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def _render(fmt, rec, rng):
    """Render a ground-truth record as a raw log line in format `fmt`.
    May adjust rec (e.g. klog cannot express DEBUG) so truth stays exact."""
    t = rec["_dt"]  # UTC datetime
    lvl = rng.choice(LEVEL_SPELLINGS[fmt][rec["level"]])
    lat = rec["latency_ms"]
    svc = rec["service"]
    if fmt == "plain":
        return f"{t:%Y-%m-%d %H:%M:%S},{rng.randint(0,999):03d} {lvl} [{svc}] request done in {lat}ms"
    if fmt == "json":
        off = rng.choice(TZ_CHOICES)
        local = t + timedelta(minutes=off)
        tz = "Z" if off == 0 else f"{'+' if off > 0 else '-'}{abs(off)//60:02d}:{abs(off)%60:02d}"
        dur = f"{lat/1000:g}s" if (lat % 10 == 0 and rng.random() < 0.5) else f"{lat}ms"
        pad = " " * rng.choice([0, 0, 0, 2])   # some shippers indent JSON lines
        return pad + f'{{"time":"{local:%Y-%m-%dT%H:%M:%S}.{rng.randint(0,999):03d}{tz}","lvl":"{lvl}","svc":"{svc}","dur":"{dur}"}}'
    if fmt == "syslog":
        return f"{MONTHS[t.month-1]} {t.day:>2} {t:%H:%M:%S} host{rng.randint(1,9):02d} {svc}[{rng.randint(100,9999)}]: <{lvl}> latency={lat} ms"
    if fmt == "logfmt":
        epoch = int(t.replace(tzinfo=timezone.utc).timestamp())
        took = f"{lat/1000:g}s" if (lat % 10 == 0 and rng.random() < 0.5) else f"{lat}ms"
        return f"ts={epoch} level={lvl} service={svc} took={took}"
    if fmt == "java":
        return f"[{t:%d/%m/%Y %H:%M:%S}.{rng.randint(0,999):03d}] {lvl} c.acme.{svc} - slow call {lat} ms"
    if fmt == "usdate":
        return f"{t:%m/%d/%Y %I:%M:%S %p} | {lvl} | {svc} | {lat}ms"
    if fmt == "ansi":
        c = ANSI_COLOR[rec["level"]]
        return f"\x1b[{c}m{lvl}\x1b[0m {t:%Y-%m-%dT%H:%M:%S}Z {svc}: upstream latency {lat}ms"
    if fmt == "klog":
        return f"{lvl}{t:%m%d %H:%M:%S}.{rng.randint(0,999999):06d} {rng.randint(1,99):>6} {svc}.go:{rng.randint(10,300)}] latency_us={lat*1000} svc={svc}"
    raise ValueError(fmt)


def make_task(rng, fmt=None):
    fmt = fmt or rng.choice(FORMATS)
    dt = datetime(2026, 1, 1) + timedelta(seconds=rng.randint(0, 364 * 86400))
    level = rng.choice(LEVELS)
    if fmt == "klog" and level == "DEBUG":   # klog has no debug letter; keep truth exact
        level = "INFO"
    service = rng.choice(JAVA_CLASSES) if fmt == "java" else rng.choice(SERVICES)
    latency = rng.choice([rng.randint(1, 999), rng.randint(1, 300) * 10])
    rec = {"_dt": dt, "level": level, "service": service, "latency_ms": latency}
    line = _render(fmt, rec, rng)
    truth = {"ts": _iso(dt), "level": level, "service": service, "latency_ms": latency}
    return {"line": line, "truth": truth, "format": fmt}


def make_dataset(n, seed, formats=None, weights=None):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        fmt = rng.choices(formats or FORMATS, weights=weights)[0]
        out.append(make_task(rng, fmt))
    return out


def solved(pred, truth):
    return pred is not None and all(pred.get(k) == truth[k] for k in truth)


def field_errors(pred, truth):
    """Which fields are wrong (all four if nothing was parsed)."""
    if pred is None:
        return ["no_parse"]
    return [k for k in truth if pred.get(k) != truth[k]]


if __name__ == "__main__":
    for t in make_dataset(8, seed=1, formats=FORMATS, weights=None)[:8]:
        print(repr(t["line"]))
        print("   ->", t["truth"])
    print()
    for f in FORMATS:
        t = make_task(random.Random(f), f)
        print(f"{f:7s} {t['line']!r}")
