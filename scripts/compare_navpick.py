"""Compare two Nav&Pick per-episode CSVs (scripted vs teacher) episode by episode.

    python scripts/compare_navpick.py results/habitat/navpick_scripted_episodes.csv \
        results/habitat/navpick_teacher_episodes.csv --log logs/habitat-navpick-12373170.out

Joins the rows on episode_id and lists every episode present in only one file and every per-episode
difference in start distance (same spawn), fault flag, success, steps and return. With --log it also reads
how each episode ended (the "end t=" line printed before each "episode i:" line, per mode section of the
log), compares those, and tabulates the end reasons. Standard library only (any Python >= 3.6).
"""

import argparse
import csv
import re
from collections import Counter

FIELDS = ("start_dist_m", "sim_fault", "success", "steps", "return")
SECTIONS = (("scripted options", "scripted"), ("teacher acting alone", "teacher"), ("check:", None))
END = re.compile(r"end t=(\d+): pick_success=(\w+) force_terminate=(\w+) .*"
                 r"did_violate_hold_constraint=(\w+) holding=(\w+)")
EPISODE_ID = re.compile(r"^episode +\d+: .*'episode_id': '([^']+)'")


def load(path):
    with open(path, newline="") as f:
        return {r["episode_id"]: r for r in csv.DictReader(f)}


def same(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-9
    except ValueError:
        return a == b


def reason(steps, success, force, hold_violated, holding, max_steps):
    if success == "True":
        return "success"
    if force == "True":
        return "force_terminate"
    if hold_violated == "True":
        return "hold constraint violated"
    if int(steps) >= max_steps:  # holding is only known at the final step
        return "timed out holding the object" if holding == "True" else "timed out empty-handed"
    return "ended early, other"


def end_reasons(log_path, max_steps):
    """{mode: {episode_id: end reason}} from one job log."""
    out, mode, pending = {}, None, None
    with open(log_path) as f:
        for line in f:
            if line.startswith("== "):
                mode = next((m for key, m in SECTIONS if key in line), None)
                pending = None
                continue
            m = END.search(line)
            if m:
                pending = reason(*m.groups(), max_steps)
                continue
            m = EPISODE_ID.match(line)
            if m and mode and pending:
                out.setdefault(mode, {})[m.group(1)] = pending
                pending = None
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a", help="first per-episode CSV (e.g. scripted)")
    p.add_argument("b", help="second per-episode CSV (e.g. teacher)")
    p.add_argument("--log", help="job log with both modes, for end reasons")
    p.add_argument("--max-steps", type=int, default=300)
    args = p.parse_args()

    a, b = load(args.a), load(args.b)
    common = sorted(set(a) & set(b), key=lambda e: int(a[e]["episode"]))
    only = sorted(set(a) ^ set(b))
    print(f"episodes: {len(a)} in {args.a}, {len(b)} in {args.b}, {len(common)} in both;"
          f" only in one file: {only or 'none'}")
    diffs = [(e, f, a[e].get(f), b[e].get(f)) for e in common for f in FIELDS if not same(a[e].get(f), b[e].get(f))]
    print(f"per-episode differences in {', '.join(FIELDS)}: {len(diffs)}")
    for e, f, x, y in diffs:
        print(f"  {e}: {f} {x} vs {y}")

    reason_diffs = None
    if args.log:
        ends = end_reasons(args.log, args.max_steps)
        ra, rb = ends.get("scripted", {}), ends.get("teacher", {})
        print(f"end reasons read from the log: scripted {len(ra)}, teacher {len(rb)}")
        reason_diffs = [(e, ra.get(e), rb.get(e)) for e in common if ra.get(e) != rb.get(e)]
        print(f"per-episode differences in end reason: {len(reason_diffs)}")
        for e, x, y in reason_diffs:
            print(f"  {e}: {x} vs {y}")
        for mode, reasons in (("scripted", ra), ("teacher", rb)):
            print(f"end reasons, {mode}: {dict(Counter(reasons.values()).most_common())}")

    identical = not only and not diffs and (reason_diffs is None or not reason_diffs)
    print(f"VERDICT: {'IDENTICAL' if identical else 'DIFFERENT'} per-episode results on {len(common)} episodes"
          + ("" if args.log else " (end reasons not compared: no --log)"))


if __name__ == "__main__":
    main()
