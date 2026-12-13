#!/bin/sh
# Collects the numbers for the open to-do markers in the thesis.
# Reads only existing logs and files; costs nothing.
# Run from socbench-d/code/ (with the venv active):
#   sh src/collect_todos.sh > data/logs/todo_answers.txt 2>&1
# then send data/logs/todo_answers.txt.

echo "=== 1. query/hint pairs (example for Section 4.2)"
python3 - <<'PY'
import json
d = json.load(open("data/logs/hint_prefixes_socbenchd_1.json"))
items = list(d.items()) if isinstance(d, dict) else d
print("type:", type(d).__name__, "entries:", len(items))
for item in items[:6]:
    print(json.dumps(item, ensure_ascii=False)[:600])
PY

echo
echo "=== 2. pruning time with anchor token vs. without (instance 1, k=40)"
for f in data/logs/e2e/socbenchd_1/prepare_k40_anchor.txt \
         data/logs/e2e/socbenchd_1/prepare_k40_fixhint_anchor.txt \
         data/logs/e2e/socbenchd_*/prepare_k40_attention.txt \
         data/logs/e2e/socbenchd_*/prepare_k40_fixhint.txt; do
  [ -f "$f" ] && echo "$f: $(grep -h 'total time\|already complete' "$f" | tail -1)"
done

echo
echo "=== 3. queries that exhaust their source (depth = source k), per instance"
python3 - <<'PY'
import json, os
SOURCE_K = {"attention40": 40, "attention40-fixhint": 40, "identity": 50, "reqschema": 50, "raw20": 20}
for n in range(1, 6):
    row = []
    for label, k in SOURCE_K.items():
        p = f"data/contexts/socbenchd_{n}_k10_budget-{label}_n110.json"
        if not os.path.exists(p):
            row.append(f"{label}: missing")
            continue
        r = json.load(open(p))
        capped = sum(1 for x in r if x["budget"]["depth"] >= k)
        row.append(f"{label}: {capped}/{len(r)}")
    print(f"instance {n}: " + ", ".join(row))
PY

echo
echo "=== 4. which specs define GET /alerts"
grep -rl --include='*.json' --include='*.yaml' --include='*.yml' '"/alerts"' .. 2>/dev/null | grep -v '/data/\|/venv/' | head -20

echo
echo "=== 5. tokenizer used for the token budget"
python3 -c "import sys; sys.path.insert(0, 'src'); import benchmark; e = benchmark.get_encoding(); print(getattr(e, 'name', e))"

echo
echo "=== 6. blind spots of the checker"
python3 src/audit_checker.py 2>&1 | grep -v Warning | grep -v warnings.warn

echo
echo "=== 7. early runs with recall 0.633 / 0.733 (number of queries)"
grep -rn "WITHOUT compression.*recall 0\.\(633\|733\)" data 2>/dev/null | head

echo
echo "=== 8. precision and F1 at equal budget (mean over the runs of each instance)"
python3 - <<'PY'
import glob, re, os
from collections import defaultdict
LINE = re.compile(r"^WITH compression\s+recall ([\d.]+)\s+precision ([\d.]+)\s+f1 ([\d.]+)", re.M)
BASE = re.compile(r"^WITHOUT compression\s+recall ([\d.]+)\s+precision ([\d.]+)\s+f1 ([\d.]+)", re.M)
LABELS = ["reqschema", "raw20", "attention40", "attention40-fixhint", "identity", "noctx"]
table = defaultdict(dict)
for n in range(1, 6):
    for label in LABELS:
        files = sorted(glob.glob(f"data/logs/e2e/socbenchd_{n}/codegen_{label}_r*.txt"))
        if n == 1 and not files:
            files = [f for f in [f"data/logs/codegen_budget_{label}.txt",
                                 f"data/logs/codegen_budget_{label}_r2.txt",
                                 f"data/logs/codegen_budget_{label}_r3.txt"] if os.path.exists(f)]
        vals, base = [], []
        for f in files:
            t = open(f).read()
            m = LINE.findall(t)
            b = BASE.findall(t)
            if m:
                vals.append(tuple(map(float, m[-1])))
            if b:
                base.append(tuple(map(float, b[-1])))
        if vals:
            table[label][n] = tuple(sum(v[i] for v in vals) / len(vals) for i in range(3)) + (len(vals),)
        # the uncompressed arm is cached, so every label of an instance reports the same reference
        if base and n not in table["raw k=10"]:
            table["raw k=10"][n] = tuple(sum(v[i] for v in base) / len(base) for i in range(3)) + (len(base),)
print(f"{'condition':<22}" + "".join(f"{'inst ' + str(n):>22}" for n in range(1, 6)))
print(f"{'':<22}" + "".join(f"{'R / P / F1 (runs)':>22}" for n in range(1, 6)))
for label in ["raw k=10"] + LABELS:
    cells = []
    for n in range(1, 6):
        v = table[label].get(n)
        cells.append(f"{v[0]:.3f}/{v[1]:.3f}/{v[2]:.3f} ({v[3]})" if v else "--")
    print(f"{label:<22}" + "".join(f"{c:>22}" for c in cells))
PY
