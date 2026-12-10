"""QE2 12-10 summary. usage: qe_summ.py cells.jsonl [more.jsonl ...] [--md OUT.md] [--skip-rounds 1,...]

Per kind: geomean speedup (old us / new us; > 1 = 9841cdb faster) of 9841cdb vs 72205bf, over cells
present in both arms, using the median over rounds per cell. Flags cells where 9841cdb is >= 3 % slower in every round.
"""
import json, math, statistics as st, sys
from collections import defaultdict

def _opt(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None
md_out, skip = _opt("--md"), {int(r) for r in (_opt("--skip-rounds") or "").split(",") if r}
args = [a for a in sys.argv[1:] if not a.startswith("--") and a not in (md_out, _opt("--skip-rounds"))]
cells = defaultdict(lambda: defaultdict(dict))  # (kind,m,n,k) -> arm -> round -> us
errs, maxerr, sm = defaultdict(list), defaultdict(float), set()
for f in args:
    for line in open(f):
        r = json.loads(line)
        if r.get("round") in skip:
            continue
        sm.add(r.get("sm"))
        key = (r["kind"], r["m"], r["n"], r["k"])
        if "error" in r:
            errs[(r["kind"], r["arm"])].append((r["m"], r["n"], r["k"], r["error"][:80]))
        elif "us" in r:
            cells[key][r["arm"]][r["round"]] = r["us"]
            if r.get("rel_err") is not None:
                maxerr[(r["kind"], r["arm"])] = max(maxerr[(r["kind"], r["arm"])], r["rel_err"])

NEW, OLDS = "9841cdb", ("72205bf",)
kinds = sorted({k[0] for k in cells}, key=lambda s: ("host" in s, s))
L = [f"SM {','.join(sorted(s for s in sm if s))}", "",
     "| kind | cells | 9841cdb vs 72205bf: geomean [min–max] | max rel err (9841cdb) |",
     "|---|---|---|---|"]
flags = []
for kind in kinds:
    row = [kind]
    ncell = None
    for old in OLDS:
        sp = []
        for key, arms in cells.items():
            if key[0] != kind or old not in arms or NEW not in arms:
                continue
            o, n = st.median(arms[old].values()), st.median(arms[NEW].values())
            sp.append(o / n)
            common = sorted(set(arms[old]) & set(arms[NEW]))
            per = [arms[old][r] / arms[NEW][r] for r in common]
            if per and all(p <= 1 / 1.03 for p in per):
                flags.append((kind, key[1], key[2], key[3], old, o, n, min(per), max(per), len(per)))
        if sp:
            g = math.exp(sum(map(math.log, sp)) / len(sp))
            row.append(f"{g:.3f} [{min(sp):.2f}–{max(sp):.2f}]")
            ncell = len(sp)
        else:
            row.append("—")
    row.insert(1, str(ncell or 0))
    row.append(f"{maxerr.get((kind, NEW), float('nan')):.1e}")
    L.append("| " + " | ".join(row) + " |")
L += ["", "Cells where 9841cdb is >= 3 % slower in every round (speedup = old / new):", "",
      "| kind | M | N | K | vs | old us | new us | speedup min–max | rounds |", "|---|---|---|---|---|---|---|---|---|"]
for f in sorted(flags):
    L.append(f"| {f[0]} | {f[1]} | {f[2]} | {f[3]} | {f[4]} | {f[5]:.2f} | {f[6]:.2f} | {f[7]:.3f}–{f[8]:.3f} | {f[9]} |")
if not flags:
    L.append("| none | | | | | | | | |")
if errs:
    L += ["", "Errors (kind, arm: count, first):"]
    for (kind, arm), v in sorted(errs.items()):
        L.append(f"- {kind} {arm}: {len(v)} cells, e.g. M={v[0][0]} N={v[0][1]} K={v[0][2]}: {v[0][3]}")
text = "\n".join(L)
print(text)
if md_out:
    open(md_out, "w").write(text + "\n")
