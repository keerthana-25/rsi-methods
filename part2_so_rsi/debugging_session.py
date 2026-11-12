"""
Lab 10.08 — Apply SO-RSI to a debugging task.

A real failing test from LogSmith: `java_ts_to_utc()` must turn the Java log's
"[03/11/2026 09:15:00.123]" into "2026-11-03T09:15:00Z" (dd/mm/yyyy, UTC).
Below are FIVE fix attempts, recorded the way I actually tried them first-order
(change code, rerun the test). Each attempt is executed for real against the
test cases. Afterwards the SO-RSI detectors from so_rsi.py are run over the
attempt log retrospectively, and one diagnostic probe explains the root cause.

Run:  python part2_so_rsi/debugging_session.py
"""
from datetime import datetime, timedelta

TESTS = [  # (raw java timestamp, expected UTC)
    ("[03/11/2026 09:15:00.123]", "2026-11-03T09:15:00Z"),
    ("[25/12/2026 23:59:59.001]", "2026-12-25T23:59:59Z"),
    ("[11/03/2026 00:00:01.500]", "2026-03-11T00:00:01Z"),
]

ATTEMPTS = [  # (what I changed, expectation, code)
    ("original: month/day/year, subtract server tz 8h", "passes",
     lambda s: (datetime.strptime(s[1:20], "%m/%d/%Y %H:%M:%S") + timedelta(hours=8)).strftime("%Y-%m-%dT%H:%M:%SZ")),
    ("drop the 8h tz shift", "passes",
     lambda s: datetime.strptime(s[1:20], "%m/%d/%Y %H:%M:%S").strftime("%Y-%m-%dT%H:%M:%SZ")),
    ("put the 8h shift back but subtract instead", "passes",
     lambda s: (datetime.strptime(s[1:20], "%m/%d/%Y %H:%M:%S") - timedelta(hours=8)).strftime("%Y-%m-%dT%H:%M:%SZ")),
    ("drop the tz shift again, strip the millis differently", "passes",
     lambda s: datetime.strptime(s.strip("[]").split(".")[0], "%m/%d/%Y %H:%M:%S").strftime("%Y-%m-%dT%H:%M:%SZ")),
    ("evidence-guided: day/month order (after the probe below)", "passes",
     lambda s: datetime.strptime(s.strip("[]").split(".")[0], "%d/%m/%Y %H:%M:%S").strftime("%Y-%m-%dT%H:%M:%SZ")),
]


def run_tests(fn):
    out = []
    for raw, want in TESTS:
        try:
            got = fn(raw)
        except Exception as e:
            got = f"{type(e).__name__}"
        out.append((raw, want, got, got == want))
    return out


def main():
    print("=" * 72 + "\nLab 10.08 — SO-RSI applied to my own debugging session\n" + "=" * 72)
    log = []
    for i, (change, expect, fn) in enumerate(ATTEMPTS, 1):
        r = run_tests(fn)
        passed = sum(x[3] for x in r)
        print(f"\nAttempt {i}: {change}\n   expected: {expect}   observed: {passed}/{len(r)} pass")
        for raw, want, got, ok in r:
            print(f"     {'ok ' if ok else 'BAD'} {raw:26s} want {want}  got {got}")
        tz = "+8h" if "+ timedelta" in change or "original" in change else ("-8h" if "subtract" in change else "0h")
        log.append({"n": i, "change": change, "tz": tz, "passed": passed,
                    "failing": tuple(x[0] for x in r if not x[3])})

    print("\n" + "-" * 72 + "\nRetrospective anomaly scan over attempts 1-4 (the first-order phase)\n" + "-" * 72)
    first = log[:4]
    for a, b in zip(first, first[1:]):
        if a["failing"] and a["failing"] == b["failing"]:
            print(f"RECURRENCE  attempts {a['n']}->{b['n']}: the same tests keep failing {list(b['failing'])}")
    tz_seq = [a["tz"] for a in first]
    for i in range(2, len(tz_seq)):
        if tz_seq[i] in tz_seq[:i - 1] and tz_seq[i] != tz_seq[i - 1]:
            print(f"OPPOSING    attempt {first[i]['n']} returns the tz shift to {tz_seq[i]} (already tried)")
    for a in first:
        if a["passed"] < len(TESTS):
            print(f"MISMATCH    attempt {a['n']}: expected all tests to pass, observed {a['passed']}/{len(TESTS)}")

    print("\nDiagnostic probe (residual analysis on attempt 2's outputs, no new code):")
    for raw, want, got, ok in run_tests(ATTEMPTS[1][2]):
        if ok:
            continue
        if got.startswith("2026"):
            g, w = datetime.strptime(got, "%Y-%m-%dT%H:%M:%SZ"), datetime.strptime(want, "%Y-%m-%dT%H:%M:%SZ")
            swapped = g.replace(month=g.day, day=g.month) == w if g.day <= 12 else False
            print(f"   {raw}: residual {g - w}; day/month swap explains it: {swapped}")
        else:
            print(f"   {raw}: crashed ({got}) -> the parser rejects day=25 as a month")
    print("Root cause: the timezone was never the problem (tests are UTC); the date ORDER is dd/mm.\n"
          "Attempts 1-4 thrashed on the tz symptom; attempt 5 is the evidence-guided fix and passes 3/3.")


if __name__ == "__main__":
    main()
