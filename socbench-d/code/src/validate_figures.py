"""
Validation of the numbers in structure_and_figures.pdf and of what the
benchmarks actually measure. Reads only existing files; costs nothing.

Checks, per SOCBench-D instance and equal-budget condition:

  A. Budget construction -- are the conditions really comparable?
     - every condition has the same 110 queries and the SAME uncompressed
       reference chunks (so "raw k=10" is one fixed baseline)
     - the budget of a query is the token count of its reference chunks, and
       no condition exceeds it
     - the stored token counts agree with a recount (tiktoken o200k_base),
       also for the full context string as the prompt joins it ("\n\n")
     - the kept chunks are the first chunks of the retrieval, in rank order
     - depth and retrieval recall recomputed from the chunks
  B. Content -- does each condition keep what we claim it keeps?
     - rule: request parts kept, responses removed
     - identity: no parameters, request bodies or responses
     - no context: empty context
  C. Generated code -- does the code belong to the contexts and the logs?
     - the uncompressed arm is identical across all conditions and runs
     - recall recomputed from the stored code agrees with the codegen log
     - hallucinated endpoints (calls to paths that exist in no spec of the
       sector), which the template scorer leaves out of precision
     - prompt tokens reported by the API per condition
  D. The figure values, recomputed from A and from the codegen logs.

Run from socbench-d/code/ with the venv active:
    python src/validate_figures.py > data/logs/validate_figures.txt 2>&1
"""
import json
import os
import re
import statistics as st
import sys
import warnings
from collections import defaultdict

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tiktoken

from e2e_stats import generated_paths, log_paths, parse_log, SUITES

ENC = tiktoken.get_encoding("o200k_base")
LABELS = ["reqschema", "raw20", "attention40", "attention40-fixhint", "identity", "noctx"]
NAMES = {"reqschema": "rule", "raw20": "raw k=20", "attention40": "AttentionRAG",
         "attention40-fixhint": "fixed hint", "identity": "identity", "noctx": "no context"}
PARTS = SUITES["SOCBench-D"]

# values drawn in structure_and_figures.pdf
FIGURE = {
    "depth (fig. eval-depth / eval-variance)": {
        "rule": 16.6, "raw k=20": 20.0, "AttentionRAG": 25.3, "fixed hint": 33.8, "identity": 40.6},
    "recall (fig. eval-depth / eval-tradeoff)": {
        "raw k=10": 0.610, "rule": 0.735, "raw k=20": 0.750, "AttentionRAG": 0.756,
        "fixed hint": 0.808, "identity": 0.818, "no context": 0.180},
    "instance 1 depth (fig. design-budget, rounded)": {
        "rule": 16, "AttentionRAG": 26, "identity": 42},
    "instance 1 retrieval recall (fig. design-budget)": {
        "raw k=10": 0.632, "rule": 0.751, "AttentionRAG": 0.878, "identity": 0.976},
}

ntok = lambda text: len(ENC.encode(text))
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def has_key(text, key):
    return f"'{key}'" in text or f'"{key}"' in text


def section(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


# ---------------------------------------------------------------- A + B
section("A/B. Budget construction and content, per instance")
depth_all = defaultdict(list)        # name -> per-query depths over all instances
rr_inst1 = {}
problems = []

for part in PARTS:
    inst, logdir, prefix, n, _ = part
    files = {lab: load(f"data/contexts/{prefix}{lab}_n{n}.json") for lab in LABELS}
    present = {lab: r for lab, r in files.items() if r is not None}
    if not present:
        print(f"\ninstance {inst}: no budget files found")
        continue
    first = next(iter(present.values()))
    ref_keys = [(r["queryset"], r["query"]) for r in first]
    ref_raw = {(r["queryset"], r["query"]): r["raw_chunks"] for r in first}

    raw_tok = [r["raw_tokens"] for r in first]
    recount_raw = [sum(ntok(c) for c in r["raw_chunks"]) for r in first]
    joined_raw = [ntok("\n\n".join(r["raw_chunks"])) for r in first]
    print(f"\ninstance {inst}: {len(first)} queries, mean budget {mean(raw_tok):.0f} tokens "
          f"(recount {mean(recount_raw):.0f}, as joined in the prompt {mean(joined_raw):.0f})")
    rr_ref = mean([r.get("retrieval_recall", float("nan")) for r in first])

    print(f"  {'condition':<14}{'n':>4}{'same ref':>9}{'over':>6}{'tok/B':>7}{'joined/B':>9}"
          f"{'recount':>9}{'prefix':>8}{'depth':>7}{'retr.rec':>9}{'recomp':>8}  content")
    for lab, recs in present.items():
        name = NAMES[lab]
        same_ref = all(ref_raw.get((r["queryset"], r["query"])) == r["raw_chunks"] for r in recs) \
            and [(r["queryset"], r["query"]) for r in recs] == ref_keys
        over = sum(1 for r in recs if r["budget"].get("tokens") and r.get("compressed_tokens", 0) > r["budget"]["tokens"])
        ratio = mean([r.get("compressed_tokens", 0) / r["raw_tokens"] for r in recs])
        joined = mean([ntok("\n\n".join(r["compressed_chunks"])) / ntok("\n\n".join(r["raw_chunks"]))
                       for r in recs if r["compressed_chunks"]] or [0])
        recount_diff = max((abs(sum(ntok(c) for c in r["compressed_chunks"]) - r.get("compressed_tokens", 0))
                            for r in recs), default=0)
        # ranks 0, 1, 2, ... without gaps: the kept chunks are the first ones of the retrieval
        prefix_ok = sum(1 for r in recs
                        if [c["rank"] for c in r.get("retrieval", [])] == list(range(len(r.get("retrieval", [])))))
        depths = [r["budget"].get("depth", 0) for r in recs]
        rr = mean([r["budget"].get("retrieval_recall", 0.0) for r in recs])
        recomputed = mean([len(set(r["solution"]) & {e for c in r.get("retrieval", []) for e in c["endpoints"]})
                           / len(set(r["solution"])) for r in recs])
        chunks = [c for r in recs for c in r["compressed_chunks"]]
        raws = [c for r in recs for c in r["raw_chunks"]]
        if lab == "reqschema":
            for c in chunks:
                if has_key(c, "responses"):
                    j = max(c.find("'responses'"), c.find('"responses"'))
                    print(f"    rule chunk with 'responses': ...{c[max(0, j - 150):j + 80]!r}...")
            content = (f"responses kept in {sum(has_key(c, 'responses') for c in chunks)}/{len(chunks)}, "
                       f"requestBody {sum(has_key(c, 'requestBody') for c in chunks)} "
                       f"(raw: {sum(has_key(c, 'requestBody') for c in raws)}/{len(raws)})")
        elif lab == "identity":
            bad = sum(has_key(c, k) for c in chunks for k in ("parameters", "requestBody", "responses"))
            content = f"parameters/requestBody/responses found {bad}x in {len(chunks)} chunks"
        elif lab == "noctx":
            content = f"non-empty contexts: {sum(1 for r in recs if r['compressed_chunks'])}"
        elif lab == "raw20":
            content = f"raw chunks identical to retrieval: {sum(1 for r in recs if r['compressed_chunks'][:10] == r['raw_chunks'])}/{len(recs)} start with the reference"
        else:
            content = ""
        print(f"  {name:<14}{len(recs):>4}{str(same_ref):>9}{over:>6}{ratio:>7.3f}{joined:>9.3f}"
              f"{recount_diff:>9}{prefix_ok:>8}{mean(depths):>7.1f}{rr:>9.3f}{recomputed:>8.3f}  {content}")
        if not same_ref or over or recount_diff > 2:
            problems.append(f"instance {inst} {name}: same_ref={same_ref}, over={over}, recount_diff={recount_diff}")
        depth_all[name] += depths
        if inst == "1":
            rr_inst1[name] = (mean(depths), rr)
    if inst == "1":
        import glob
        ref_files = [f for f in glob.glob("data/contexts/socbenchd_1_k10_*n110.json") if "budget" not in f]
        for f in ref_files:
            ref = load(f)
            if ref and "retrieval" in ref[0]:
                rr_ref = mean([len(set(r["solution"]) & {e for c in r["retrieval"][:10] for e in c["endpoints"]})
                               / len(set(r["solution"])) for r in ref])
                print(f"  raw k=10 retrieval recall from {os.path.basename(f)}: {rr_ref:.3f}")
                break
        rr_inst1["raw k=10"] = (10, rr_ref)

# ---------------------------------------------------------------- C
section("C. Generated code against contexts and logs")
recall_pooled = defaultdict(list)    # name -> per-query mean over runs, all instances
halluc = defaultdict(lambda: [0, 0])
usage = defaultdict(list)
baseline_code = {}
exact = defaultdict(lambda: defaultdict(list))   # name -> query -> exact recall per run
baseline_conflicts = 0

try:
    from benchmark_loader import load_benchmark
    from scoring import build_templates, extract_endpoints_from_code, score
    import logging
    logging.disable(logging.WARNING)
    can_score = True
except Exception as e:                      # noqa: BLE001
    print(f"cannot import the scorer ({e}); skipping the rescoring")
    can_score = False

for part in PARTS:
    inst, logdir, prefix, n, base = part
    templates = {}
    if can_score:
        bench = load_benchmark(logdir)
        templates = {qs.name: build_templates(qs.openapis) for qs in bench.queries}
    for lab in ["raw k=10"] + LABELS:
        label = lab if lab != "raw k=10" else "reqschema"
        name = NAMES.get(lab, lab)
        runs = []
        for path in log_paths(part, label):
            if os.path.exists(path):
                with_, without = parse_log(path)
                runs.append(without if lab == "raw k=10" else with_)
                text = open(path).read()
                if lab != "raw k=10":
                    m = re.findall(r"^WITH compression.*?halluc (\d+)", text, re.M)
                    if m:
                        halluc[name][0] += int(m[-1])
                        halluc[name][1] += 1
                    # API usage per arm; the cached arm reports the usage stored with the cache
                    for arm, tokens in re.findall(r"^(WITHOUT|WITH) compression\s+input\s+(\d+)", text, re.M):
                        usage[(name, arm)].append(int(tokens) / n)
        if runs:
            for i in sorted(runs[0]):
                recall_pooled[name].append(mean([r[i] for r in runs if i in r]))
        if lab == "raw k=10" or not can_score:
            continue
        # rescoring: the stored code of each run against its log
        mism, stored_mism, checked = 0, 0, 0
        for r_idx, gpath in enumerate(generated_paths(part, label)):
            gen = load(gpath)
            if gen is None:
                continue
            logs = log_paths(part, label)
            log_path = logs[min(r_idx, len(logs) - 1)] if len(generated_paths(part, label)) > 1 else logs[-1]
            if not os.path.exists(log_path):
                continue
            with_, _ = parse_log(log_path)
            for i, g in enumerate(gen, start=1):
                key = (inst, g["queryset"], g["query"])
                if key in baseline_code and baseline_code[key] != g["code_without"]:
                    baseline_conflicts += 1
                baseline_code.setdefault(key, g["code_without"])
                s = score(extract_endpoints_from_code(g["code_with"]), g["solution"],
                          templates[g["queryset"]], base)
                exact[name][(inst, g["queryset"], g["query"])].append(s["recall"])
                exact["raw k=10"][(inst, g["queryset"], g["query"])] = [g.get("recall_without", float("nan"))]
                stored_mism += abs(s["recall"] - g.get("recall_with", s["recall"])) > 1e-9
                if i in with_:
                    checked += 1
                    # the log prints recall with two decimals (2/3 -> 0.67)
                    mism += abs(s["recall"] - with_[i]) > 0.005 + 1e-9
        if checked:
            print(f"instance {inst} {name:<14} rescored {checked:>4} queries, "
                  f"differ from log (beyond rounding): {mism}, from the stored recall: {stored_mism}")
            if mism or stored_mism:
                problems.append(f"instance {inst} {name}: {mism} rescored recalls differ from the log, "
                                f"{stored_mism} from the stored recall")

print(f"\nuncompressed arm: {len(baseline_code)} (instance, query) pairs, "
      f"{baseline_conflicts} conflicting codes across conditions/runs")
if baseline_conflicts:
    problems.append(f"{baseline_conflicts} baseline codes differ across conditions")

print(f"\n{'condition':<14}{'halluc/run':>11}{'API input tokens/query':>24}{'reference arm':>15}")
for name in ["rule", "raw k=20", "AttentionRAG", "fixed hint", "identity", "no context"]:
    h = halluc.get(name)
    print(f"{name:<14}{(h[0] / h[1]) if h and h[1] else float('nan'):>11.1f}"
          f"{mean(usage.get((name, 'WITH'), [])):>24.0f}{mean(usage.get((name, 'WITHOUT'), [])):>15.0f}")
print("(input tokens include the prompt template and the task; reference arm = the cached raw k=10 composition)")

print("\nrecall from the logs (two decimals per query) vs. exact recall from the stored code")
print("(same queries and runs; instance 1 has only its last run stored)")
for name, per_q in exact.items():
    vals = [mean(v) for v in per_q.values()]
    print(f"  {name:<14} exact {mean(vals):.4f}  over {len(vals)} queries")

# ---------------------------------------------------------------- D
section("D. Figure values: drawn vs. recomputed")
computed = {
    "depth (fig. eval-depth / eval-variance)": {k: mean(v) for k, v in depth_all.items()},
    "recall (fig. eval-depth / eval-tradeoff)": {k: mean(v) for k, v in recall_pooled.items()},
    "instance 1 depth (fig. design-budget, rounded)": {k: round(v[0]) for k, v in rr_inst1.items()},
    "instance 1 retrieval recall (fig. design-budget)": {k: v[1] for k, v in rr_inst1.items()},
}
for title, drawn in FIGURE.items():
    print(f"\n{title}")
    for k, v in drawn.items():
        c = computed[title].get(k)
        tol = 0.0 if "rounded" in title else (0.05 if "depth" in title else 0.0015)
        flag = "" if c is not None and abs(c - v) <= tol else "   <-- CHECK"
        cs = "missing" if c is None else (f"{c:.3f}" if isinstance(c, float) else str(c))
        print(f"  {k:<14} drawn {v:<8} computed {cs}{flag}")
        if flag:
            problems.append(f"{title}: {k} drawn {v}, computed {cs}")

section("Summary")
print("\n".join(problems) if problems else "no problems found")