"""Checks the speeds in the database: run it after any change in measuring, the model, tracking or the gate.

    python -m tools.check_speeds                       # data/speedcam.db, last 24 h
    python -m tools.check_speeds sample/speedcam.db --hours 0   # the whole database
    python -m tools.check_speeds --hours 1             # last hour

For each vehicle class it prints: the number of passes, the share without a speed
(should be about 0 %), the median and the maximum. Bad signs: many passes without
a speed, trucks faster than cars, a maximum clearly higher than usual.
"""
from __future__ import annotations

import argparse
import sqlite3
import statistics
import time


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("db", nargs="?", default="data/speedcam.db")
    ap.add_argument("--hours", type=float, default=24.0,
                    help="how many of the last hours (counted from the newest row); 0 = the whole database")
    args = ap.parse_args()

    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    last = con.execute("SELECT MAX(ts) FROM vehicles").fetchone()[0]
    if last is None:
        print("the database is empty")
        return
    since = last - args.hours * 3600 if args.hours > 0 else 0
    rows = con.execute("SELECT vclass, speed_kmh FROM vehicles WHERE ts >= ?", (since,)).fetchall()

    by_class: dict[str, list] = {}
    for vclass, speed in rows:
        by_class.setdefault(vclass or "?", []).append(speed)
    span = "whole database" if since == 0 else f"last {args.hours:g} h before the newest row"
    print(f"{args.db}: {len(rows)} passes, {span}")
    print(f"{'class':<12}{'passes':>8}{'no speed':>10}{'median':>9}{'max':>8}")
    for vclass, speeds in sorted(by_class.items(), key=lambda kv: -len(kv[1])):
        known = [s for s in speeds if s is not None]
        missing = 100 * (len(speeds) - len(known)) / len(speeds)
        med = f"{statistics.median(known):.1f}" if known else "-"
        mx = f"{max(known):.1f}" if known else "-"
        print(f"{vclass:<12}{len(speeds):>8}{missing:>9.1f}%{med:>9}{mx:>8}")
    print(f"(km/h; newest row {time.strftime('%Y-%m-%d %H:%M', time.gmtime(last))} UTC)")


if __name__ == "__main__":
    main()
