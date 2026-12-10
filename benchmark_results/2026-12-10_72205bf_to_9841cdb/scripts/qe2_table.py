"""QE2 per-cell table. usage: qe2_table.py cells.jsonl [more.jsonl ...] > table.md
One row per cell: baseline us, target us (median over rounds), % change in time (+ = target slower), rounds, and
whether the target was >= 3 % slower in every round."""
import json, statistics as st, sys
from collections import defaultdict
BASE, NEW = "72205bf", "9841cdb"
cells = defaultdict(lambda: defaultdict(dict))
for f in sys.argv[1:]:
    for line in open(f):
        r = json.loads(line)
        if "us" in r:
            cells[(r["kind"], r["n"], r["k"], r["m"])][r["arm"].split("@")[0]][r["round"]] = r["us"]
print(f"| kind | N | K | M | {BASE} us | {NEW} us | change | rounds | slower in every round |")
print("|---|---|---|---|---|---|---|---|---|")
for (kind, n, k, m), arms in sorted(cells.items(), key=lambda kv: ("host" in kv[0][0], kv[0])):
    if BASE not in arms or NEW not in arms:
        continue
    o, t = st.median(arms[BASE].values()), st.median(arms[NEW].values())
    common = sorted(set(arms[BASE]) & set(arms[NEW]))
    flag = "yes" if common and all(arms[NEW][r] / arms[BASE][r] >= 1.03 for r in common) else ""
    print(f"| {kind} | {n} | {k} | {m} | {o:.2f} | {t:.2f} | {100 * (t / o - 1):+.1f} % | {len(common)} | {flag} |")
