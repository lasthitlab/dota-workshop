"""trace_diff.py A_CONSOLE B_CONSOLE: the bots' decision traces (LHL_ACT lines, -lhl_dev_log 1) of two runs of the
same settings and seed, per team: the number of orders, the first order where they differ (with the orders around it
and the last heartbeat before it). The game itself is not deterministic, so two runs drift apart sooner or later; the
first difference shows where."""
import re
import sys

LINE = re.compile(r"^(?:.*\[VScript\] )?(LHL_ACT|LHL_HB)\t(\d)\t([-\d.]+)\t(.*)$")


def trace(path: str) -> dict:
    out = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = LINE.match(line.rstrip("\n"))
        if m:
            kind, team, t, rest = m.groups()
            out.setdefault((kind, int(team)), []).append((float(t), rest))
    return out


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    a, b = trace(sys.argv[1]), trace(sys.argv[2])
    for team in (2, 3):
        x, y = a.get(("LHL_ACT", team), []), b.get(("LHL_ACT", team), [])
        n = min(len(x), len(y))
        first = next((i for i in range(n) if x[i] != y[i]), None)
        print(f"team {team}: orders A {len(x)} B {len(y)}; ", end="")
        if first is None:
            print(f"the first {n} identical" + ("" if len(x) == len(y) else " (one run is longer)"))
            continue
        print(f"first difference at order #{first}")
        for i in range(max(0, first - 2), min(n, first + 3)):
            print(f"  #{i} A {x[i][0]:.3f} {x[i][1]}\n  #{i} B {y[i][0]:.3f} {y[i][1]}")
        t = min(x[first][0], y[first][0])
        for name, tr in (("A", a), ("B", b)):
            hb = [h for h in tr.get(("LHL_HB", team), []) if h[0] <= t][-1:]
            print(f"  last heartbeat before it, {name}: {hb}")


if __name__ == "__main__":
    main()
