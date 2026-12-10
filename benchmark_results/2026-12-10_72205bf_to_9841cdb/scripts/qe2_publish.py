"""Assemble the public benchmark folder from the raw run folders, without machine-specific fields.
usage: qe2_publish.py DEST NAME=RAWDIR [NAME=RAWDIR ...]     (NAME: b200 / b300 / h100; RAWDIR holds */cells.jsonl)
Copies cells (dropping the local `quack` path field), writes summary.md and cells.md per machine."""
import glob, json, os, subprocess, sys
S = os.path.dirname(os.path.abspath(__file__))
dest = sys.argv[1]
for spec in sys.argv[2:]:
    name, raw = spec.split("=", 1)
    out = os.path.join(dest, name); os.makedirs(out, exist_ok=True)
    files = []
    for f in sorted(glob.glob(os.path.join(raw, "**", "*.jsonl"), recursive=True)):
        rel = os.path.relpath(f, raw).replace(os.sep, "_")
        with open(f) as fi, open(os.path.join(out, rel), "w") as fo:
            for line in fi:
                r = json.loads(line); r.pop("quack", None); fo.write(json.dumps(r) + "\n")
        if "retime" not in rel and "locked" not in rel and "cfg_ab" not in rel:
            files.append(os.path.join(out, rel))
    if files:
        open(os.path.join(out, "summary.md"), "w").write(subprocess.run([sys.executable, os.path.join(S, "qe2_summ.py"), *files], capture_output=True, text=True).stdout)
        open(os.path.join(out, "cells.md"), "w").write(subprocess.run([sys.executable, os.path.join(S, "qe2_table.py"), *files], capture_output=True, text=True).stdout)
    print(name, len(files), "sweep files")
