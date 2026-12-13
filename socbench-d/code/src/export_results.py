"""
Exports every measurement of the thesis into tidy CSV files, so that the
analysis notebook (src/analysis/thesis_figures.ipynb) can load the results
directly instead of copying numbers by hand.

Reads only existing files (logs, contexts, generated code); calls no model and
costs nothing. Run from socbench-d/code/:

    python src/export_results.py

Output in data/results/ (one row per ...):

  queries.csv         query x condition x run: recall, precision and
                      hallucinated endpoints of the generated code, from the
                      codegen logs. Exact values, recomputed from the logged
                      endpoint lists; recall_log is the rounded value the log
                      prints. Equal budget on SOCBench-D and RestBench, both
                      anchor variants, no context, and the cached reference
                      (raw k=10, run 1 only: it is identical in every run).
  contexts.csv        query x condition: depth, retrieval recall and tokens of
                      the equal-budget contexts, plus the k=10 reference.
  code.csv            query x condition x stored run: invocation correctness
                      from the stored code (required fields, unknown keys,
                      response reads, correct recall), API token usage.
                      Equal budget and equal depth. For SOCBench-D instance 1,
                      only the code of one run is stored; its run number is
                      recovered by matching the recall against the logs.
  depth_contexts.csv  query x condition: tokens before and after pruning at
                      equal depth (k = 10, instance 1), for compression ratios.
  hints.csv           query: generated hint prefix and its length.
  prepare.csv         pruning run: duration, compression ratio, retrieval
                      recall, model calls.
  anchors.csv         anchor token x run: how often the anchor model produced it.
  usage.csv           codegen run x arm: API tokens and cost.
  body_selection.csv  condition: share of request and response text in the
                      kept body (from data/logs/body_selection_fixhint.txt).
"""
import ast
import csv
import glob
import json
import os
import re
import sys
import warnings
from collections import defaultdict

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import logging

logging.disable(logging.WARNING)

import check_schema as cs
from benchmark_loader import load_benchmark
from correct_recall import score_query
from e2e_stats import SUITES, generated_paths, load_indices, log_paths

OUT = "data/results"

# display name -> label in the file names
BUDGET = {
    "rule": "reqschema",
    "raw k=20": "raw20",
    "AttentionRAG": "attention40",
    "fixed hint": "attention40-fixhint",
    "identity": "identity",
    "no context": "noctx",
    "AttentionRAG + anchor": "attention40-anchor",
    "fixed hint + anchor": "attention40-fixhint-anchor",
}
# equal depth, SOCBench-D instance 1: label -> display name
DEPTH = {
    "k10": "AttentionRAG",
    "k10-noid": "AttentionRAG without identity",
    "random": "random + identity",
    "random-k5-noid": "random without identity",
    "identity": "identity",
    "pathverb": "path and verb",
    "reqschema": "rule",
    "k10-fixhint": "fixed hint",
    "t33-noid": "threshold (ratio) without identity",
    "abs0p016-noid": "threshold (absolute) without identity",
}
MODELS = {"gpt-4o-2024-11-20": "gpt-4o", "gpt-6-luna": "gpt-6-luna (reasoning)",
          "gpt-6-luna-none": "gpt-6-luna (no reasoning)"}

QUERY_LINE = re.compile(r"\[(\d+)/(\d+)\] \((.*?)\) ")
ARM_LINE = re.compile(r"\s+(without|with):\s+recall ([\d.]+)\s+prec ([\d.]+)\s+halluc (\d+)\s+found (\[.*\])\s*$")


def write(name, rows, fields):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  {path}: {len(rows)} rows")


def parse_codegen_log(path):
    """{query index: {"queryset", "solution", "without": {...}, "with": {...}}}"""
    out, cur = {}, None
    for line in open(path, errors="replace"):
        m = QUERY_LINE.match(line)
        if m:
            cur = {"queryset": m.group(3)}
            out[int(m.group(1))] = cur
            continue
        if cur is None:
            continue
        s = line.strip()
        if s.startswith("solution:"):
            cur["solution"] = ast.literal_eval(s[len("solution:"):].strip())
            continue
        m = ARM_LINE.match(line)
        if m:
            cur[m.group(1)] = {"recall_log": float(m.group(2)), "precision_log": float(m.group(3)),
                               "halluc": int(m.group(4)), "found": ast.literal_eval(m.group(5))}
    return {i: q for i, q in out.items() if "solution" in q}


def exact(found, solution):
    sol, fnd = set(solution), set(found)
    hit = len(sol & fnd)
    return (hit / len(sol) if sol else 0.0, hit / len(fnd) if fnd else 0.0)


def parts():
    for suite, ps in SUITES.items():
        for p in ps:
            yield suite, p


# ---------------------------------------------------------------- queries.csv
def export_queries():
    rows = []
    for suite, part in parts():
        name, logdir = part[0], part[1]
        for cond, label in BUDGET.items():
            for run, path in enumerate(log_paths(part, label), start=1):
                if not os.path.exists(path):
                    continue
                log = parse_codegen_log(path)
                arms = [("with", cond)]
                if label == "reqschema" and run == 1:
                    arms.append(("without", "raw k=10"))
                for arm, display in arms:
                    for i, q in sorted(log.items()):
                        if arm not in q:
                            continue
                        r, p = exact(q[arm]["found"], q["solution"])
                        rows.append({"suite": suite, "part": name, "condition": display, "label": label,
                                     "run": run, "query": i, "queryset": q["queryset"],
                                     "n_solution": len(set(q["solution"])), "recall": r, "precision": p,
                                     "recall_log": q[arm]["recall_log"], "halluc": q[arm]["halluc"],
                                     "n_found": len(set(q[arm]["found"])), "log": path})
    write("queries.csv", rows, ["suite", "part", "condition", "label", "run", "query", "queryset",
                                "n_solution", "recall", "precision", "recall_log", "halluc", "n_found", "log"])
    return rows


# ---------------------------------------------------------------- contexts.csv
def endpoints_of(rec, depth=None):
    chunks = rec.get("retrieval", [])
    if depth is not None:
        chunks = chunks[:depth]
    return {e for c in chunks for e in c.get("endpoints", [])}


def export_contexts():
    rows = []
    for suite, part in parts():
        name, logdir, prefix, n = part[0], part[1], part[2], part[3]
        ref_path = f"data/contexts/{logdir}_k10_all_noanchor_reqschema_n{n}.json"
        if os.path.exists(ref_path):
            for i, rec in enumerate(json.load(open(ref_path)), start=1):
                sol = set(rec["solution"])
                rows.append({"suite": suite, "part": name, "condition": "raw k=10", "query": i,
                             "queryset": rec["queryset"], "depth": len(rec.get("retrieval", [])),
                             "retrieval_recall": len(sol & endpoints_of(rec)) / len(sol) if sol else 0.0,
                             "tokens": rec["raw_tokens"], "budget": rec["raw_tokens"]})
        for cond, label in BUDGET.items():
            path = f"data/contexts/{prefix}{label}_n{n}.json"
            if not os.path.exists(path):
                continue
            for i, rec in enumerate(json.load(open(path)), start=1):
                b = rec.get("budget", {})
                rows.append({"suite": suite, "part": name, "condition": cond, "query": i,
                             "queryset": rec["queryset"], "depth": b.get("depth", 0),
                             "retrieval_recall": b.get("retrieval_recall", 0.0),
                             "tokens": rec.get("compressed_tokens", 0),
                             "budget": b.get("tokens") or rec.get("raw_tokens")})
    write("contexts.csv", rows, ["suite", "part", "condition", "query", "queryset", "depth",
                                 "retrieval_recall", "tokens", "budget"])


# ---------------------------------------------------------------- code.csv
CODE_FIELDS = ["setting", "suite", "part", "model", "condition", "run", "query", "queryset",
               "n_solution", "recall", "correct_strict", "correct_lenient", "calls", "unresolved",
               "unknown_endpoint", "unparseable", "body_required", "body_required_set",
               "query_required", "query_required_set", "keys_sent", "keys_unknown", "body_ref_calls",
               "body_untraceable", "query_untraceable", "reads", "reads_unknown", "resp_none", "resp_ref",
               "prompt_tokens", "completion_tokens", "cost_usd", "file"]


def code_row(code, solution, index, base_path):
    stats = cs.new_stats()
    cs.check(code, solution, index, stats, base_path=base_path)
    s = stats["solution"]
    r, strict, lenient = score_query(code, solution, index, base_path)
    row = {"recall_checker": r, "correct_strict": strict, "correct_lenient": lenient}
    for k in ("calls", "unresolved", "unknown_endpoint", "unparseable"):
        row[k] = stats[k]
    for k in ("body_required", "body_required_set", "query_required", "query_required_set",
              "keys_sent", "keys_unknown", "body_ref_calls", "body_untraceable", "query_untraceable",
              "reads", "reads_unknown", "resp_none", "resp_ref"):
        row[k] = s[k]
    return row


def usage_of(rec, arm):
    u = rec.get(f"usage_{arm}") or {}
    return {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
            "cost_usd": u.get("cost_usd")}


def match_run(records, part, label):
    """Run number of a single stored file: the run whose logged recalls match."""
    best, best_hits = None, -1
    for run, path in enumerate(log_paths(part, label), start=1):
        if not os.path.exists(path):
            continue
        log = parse_codegen_log(path)
        hits = sum(1 for i, rec in enumerate(records, start=1)
                   if i in log and "with" in log[i]
                   and abs(exact(log[i]["with"]["found"], rec["solution"])[0] - rec["recall_with"]) < 1e-9)
        if hits > best_hits:
            best, best_hits = run, hits
    return best


def export_code():
    rows = []
    indices = {}
    for suite, part in parts():
        name, base = part[0], part[4]
        if name not in indices:
            indices[name] = load_indices(part, cs, load_benchmark)
        index = indices[name]
        if index is None:
            continue
        for cond, label in BUDGET.items():
            paths = [p for p in generated_paths(part, label) if os.path.exists(p)]
            for k, path in enumerate(paths, start=1):
                records = json.load(open(path))
                run = k if len(paths) > 1 or path.endswith(f"_r{k}.json") else match_run(records, part, label)
                arms = [("with", cond)]
                if label == "reqschema" and k == 1:
                    arms.append(("without", "raw k=10"))
                for arm, display in arms:
                    for i, rec in enumerate(records, start=1):
                        row = {"setting": "equal budget", "suite": suite, "part": name, "model": "gpt-6-luna (no reasoning)",
                               "condition": display, "run": run if arm == "with" else 1, "query": i,
                               "queryset": rec["queryset"], "n_solution": len(set(rec["solution"])),
                               "recall": rec.get(f"recall_{arm}"), "file": path,
                               "precision": exact(rec.get(f"found_{arm}", []), rec["solution"])[1]}
                        row.update(code_row(rec[f"code_{arm}"], rec["solution"], index[rec["queryset"]], base))
                        row.update(usage_of(rec, arm))
                        rows.append(row)
        print(f"  code: {suite} {name} done")

    # equal depth, SOCBench-D instance 1
    part = SUITES["SOCBench-D"][0]
    index = indices.get(part[0]) or load_indices(part, cs, load_benchmark)
    seen_reference = set()
    for path in sorted(glob.glob("data/generated/socbenchd_1_k10_all_noanchor_*_n110_*.json")):
        m = re.match(r".*_noanchor_(.+)_n110_(.+)\.json$", path)
        label, model = m.group(1), m.group(2)
        if label not in DEPTH or model not in MODELS:
            continue
        records = json.load(open(path))
        arms = [("with", DEPTH[label])]
        if model not in seen_reference:
            arms.append(("without", "raw k=10"))
            seen_reference.add(model)
        for arm, display in arms:
            for i, rec in enumerate(records, start=1):
                row = {"setting": "equal depth", "suite": "SOCBench-D", "part": "1", "model": MODELS[model],
                       "condition": display, "run": 1, "query": i, "queryset": rec["queryset"],
                       "n_solution": len(set(rec["solution"])), "recall": rec.get(f"recall_{arm}"), "file": path,
                       "precision": exact(rec.get(f"found_{arm}", []), rec["solution"])[1]}
                row.update(code_row(rec[f"code_{arm}"], rec["solution"], index[rec["queryset"]], ""))
                row.update(usage_of(rec, arm))
                rows.append(row)
    write("code.csv", rows, CODE_FIELDS + ["recall_checker", "precision"])


# ---------------------------------------------------------------- depth_contexts.csv
def export_depth_contexts():
    rows = []
    for label, display in DEPTH.items():
        path = f"data/contexts/socbenchd_1_k10_all_noanchor_{label}_n110.json"
        if not os.path.exists(path):
            continue
        for i, rec in enumerate(json.load(open(path)), start=1):
            rows.append({"condition": display, "label": label, "query": i, "queryset": rec["queryset"],
                         "raw_tokens": rec.get("raw_tokens"), "compressed_tokens": rec.get("compressed_tokens"),
                         "chunks_in": len(rec.get("raw_chunks", [])),
                         "chunks_out": len(rec.get("compressed_chunks", []))})
    write("depth_contexts.csv", rows, ["condition", "label", "query", "queryset", "raw_tokens",
                                       "compressed_tokens", "chunks_in", "chunks_out"])


# ---------------------------------------------------------------- hints.csv
def export_hints():
    path = "data/logs/hint_prefixes_socbenchd_1.json"
    if not os.path.exists(path):
        return
    rows = [dict(r, query_index=i) for i, r in enumerate(json.load(open(path)), start=1)]
    write("hints.csv", rows, ["query_index", "queryset", "query", "hint", "query_words", "hint_words", "ratio"])


# ---------------------------------------------------------------- prepare.csv, anchors.csv
def export_prepare():
    rows, anchors = [], []
    for path in sorted(glob.glob("data/logs/e2e/*/prepare_*.txt") + glob.glob("data/logs/prepare_*.txt")):
        text = open(path, errors="replace").read()
        row = {"log": path, "scope": path.split("/")[-2], "name": os.path.basename(path)[:-4]}
        for key, pattern in (("minutes", r"total time: ([\d.]+) min"), ("cr", r"overall CR: ([\d.]+)x"),
                             ("retrieval_recall", r"^retrieval recall: ([\d.]+)"),
                             ("records", r"wrote (\d+) records")):
            m = re.findall(pattern, text, re.M)
            row[key] = m[-1] if m else ""
        m = re.findall(r"^qwen: (\{.*\})\s*$", text, re.M)
        counters = ast.literal_eval(m[-1]) if m else {}
        for k in ("hint_calls", "anchor_calls", "anchor_none", "attention_passes", "attention_input_tokens"):
            row[k] = counters.get(k, "")
        rows.append(row)
        for k, v in counters.items():
            if k.startswith("anchor:"):
                anchors.append({"log": path, "scope": row["scope"], "name": row["name"],
                                "token": k[len("anchor:"):], "count": v})
    write("prepare.csv", rows, ["log", "scope", "name", "minutes", "cr", "retrieval_recall", "records",
                                "hint_calls", "anchor_calls", "anchor_none", "attention_passes",
                                "attention_input_tokens"])
    write("anchors.csv", anchors, ["log", "scope", "name", "token", "count"])


# ---------------------------------------------------------------- usage.csv
def export_usage():
    rows = []
    for path in sorted(glob.glob("data/logs/e2e/*/codegen_*.txt") + glob.glob("data/logs/codegen_*.txt")):
        text = open(path, errors="replace").read()
        for arm, inp, out, cost in re.findall(
                r"^(WITHOUT|WITH) compression\s+input\s+(\d+)\s+output\s+(\d+).*?cost \$([\d.]+)", text, re.M):
            rows.append({"log": path, "scope": path.split("/")[-2], "name": os.path.basename(path)[:-4],
                         "arm": "reference" if arm == "WITHOUT" else "condition",
                         "input_tokens": inp, "output_tokens": out, "cost_usd": cost})
    write("usage.csv", rows, ["log", "scope", "name", "arm", "input_tokens", "output_tokens", "cost_usd"])


# ---------------------------------------------------------------- body_selection.csv
def export_body_selection():
    path = "data/logs/body_selection_fixhint.txt"
    if not os.path.exists(path):
        return
    rows = []
    for line in open(path):
        m = re.match(r"^(\S.*?)\s{2,}([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%(?:\s+([\d.]+)%)?\s*$", line)
        if m:
            rows.append({"condition": m.group(1), "request": float(m.group(2)), "response": float(m.group(3)),
                         "other": float(m.group(4)), "kept": float(m.group(5)) if m.group(5) else ""})
    write("body_selection.csv", rows, ["condition", "request", "response", "other", "kept"])


if __name__ == "__main__":
    print(f"writing to {OUT}/")
    export_queries()
    export_contexts()
    export_depth_contexts()
    export_hints()
    export_prepare()
    export_usage()
    export_body_selection()
    export_code()          # slowest: runs the static checker over all stored code
    print("done")
