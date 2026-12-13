"""
Correct recall: one number for "found AND called correctly".

Recall counts a solution endpoint as soon as the code invokes it; the schema
check measures separately how completely the invocations set their required
fields. This joins both per query:

    correct recall = share of the solution endpoints that the code invokes
                     at least once with ALL required query parameters and
                     ALL required request-body fields set

An endpoint whose invocations cannot be judged statically (the keys of
params/json come from a variable the checker cannot trace) is neither clearly
correct nor clearly wrong. It is reported as a bound:

    strict   untraceable counts as not correct (lower bound)
    lenient  untraceable counts as correct     (upper bound)

Bodies whose schema is only a $ref have no visible required fields (see
check_schema.py); their body counts as satisfied, their query parameters are
still checked. Unknown (invented) keys do not make an invocation incorrect
here; they are reported by check_schema.py.

Recall in the first column is recomputed with the checker's own URL
resolution, so that both numbers rest on the same invocations; it can differ
slightly from the SOCBench-SC-based recall of the thesis.

Per condition and instance: per-query values averaged over the runs whose
code is stored (instance 1: only its last run). Pooled over all instances:
paired Wilcoxon tests on the per-query strict values, Holm over the listed
comparisons. These comparisons were added after the main analysis, so they
are exploratory.

Run from socbench-d/code/:
    python src/correct_recall.py > data/logs/correct_recall.txt 2>&1
"""
import json
import os
import sys
import warnings
from collections import defaultdict

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scipy.stats import wilcoxon

from benchmark_loader import load_benchmark
from check_schema import BODY_KWARGS, _http_calls, build_index, match_template, requirements, to_path
from e2e_stats import SUITES, generated_paths, holm

LABELS = [("raw k=10", "reqschema", "code_without"),
          ("rule", "reqschema", "code_with"),
          ("raw k=20", "raw20", "code_with"),
          ("AttentionRAG", "attention40", "code_with"),
          ("fixed hint", "attention40-fixhint", "code_with"),
          ("identity", "identity", "code_with"),
          ("no context", "noctx", "code_with")]
COMPARISONS = [("rule", "raw k=10"), ("raw k=20", "raw k=10"), ("AttentionRAG", "raw k=10"),
               ("fixed hint", "raw k=10"), ("identity", "raw k=10"),
               ("AttentionRAG", "rule"), ("fixed hint", "rule"), ("identity", "rule"),
               ("raw k=20", "rule")]
OK, UNTRACEABLE, MISSING = 2, 1, 0
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")


def call_status(method, url, kw, resolver, index, base_path=""):
    """(endpoint key, status) of one HTTP call, or (None, None) if it does not
    resolve to an endpoint of the specs."""
    path = to_path(url) if url else None
    if path is None:
        return None, None
    prefix = base_path.rstrip("/")
    if prefix and path.startswith(prefix + "/"):
        path = path[len(prefix):]
    key = match_template(method, path, index)
    if key is None and path.startswith("/v1/"):
        key = match_template(method, path[3:], index)
    if key is None:
        return None, None
    req = requirements(index[key])
    status = OK

    # query parameters
    if req["query_required"]:
        if "params" in kw:
            keys = resolver.keys(kw["params"])
            if keys is None:
                status = min(status, UNTRACEABLE)
            elif not req["query_required"] <= keys:
                status = MISSING
        else:
            status = MISSING

    # request body ($ref bodies have no visible required fields)
    if not req["body_ref"] and req["body_required"]:
        body_node = next((kw[k] for k in BODY_KWARGS if k in kw), None)
        if body_node is None:
            if req["body_mandatory"]:
                status = MISSING
        else:
            keys = resolver.keys(body_node)
            if keys is None:
                status = min(status, UNTRACEABLE)
            elif not req["body_required"] <= keys:
                status = MISSING
    return key, status


def score_query(code, solution, index, base_path=""):
    """(recall, strict correct recall, lenient correct recall) of one program."""
    solution = set(solution)
    if not solution:
        return 0.0, 0.0, 0.0
    parsed = _http_calls(code)
    best = {}
    if parsed is not None:
        for _, method, url, kw, resolver in parsed[1]:
            key, status = call_status(method, url, kw, resolver, index, base_path)
            if key in solution:
                best[key] = max(best.get(key, MISSING), status)
    n = len(solution)
    return (len(best) / n,
            sum(1 for s in best.values() if s == OK) / n,
            sum(1 for s in best.values() if s >= UNTRACEABLE) / n)


def main():
    parts = SUITES["SOCBench-D"]
    per_query = defaultdict(dict)       # condition -> {(instance, query): (r, strict, lenient)}
    per_instance = defaultdict(dict)    # condition -> {instance: (r, strict, lenient, runs)}
    for part in parts:
        inst, logdir, _, _, base = part
        bench = load_benchmark(logdir)
        indices = {qs.name: build_index(qs.openapis) for qs in bench.queries}
        for name, label, arm in LABELS:
            runs = [json.load(open(p)) for p in generated_paths(part, label) if os.path.exists(p)]
            if not runs:
                continue
            if arm == "code_without":
                runs = runs[:1]             # cached: identical in every run
            scores = defaultdict(list)
            for records in runs:
                for rec in records:
                    scores[(inst, rec["queryset"], rec["query"])].append(
                        score_query(rec[arm], rec["solution"], indices[rec["queryset"]], base))
            for key, vals in scores.items():
                per_query[name][key] = tuple(mean([v[i] for v in vals]) for i in range(3))
            qs = [per_query[name][k] for k in scores]
            per_instance[name][inst] = tuple(mean([q[i] for q in qs]) for i in range(3)) + (len(runs),)

    insts = [p[0] for p in parts]
    print("SOCBench-D: correct recall at equal budget")
    print("cell: recall / correct recall strict / lenient   (runs with stored code)\n")
    print(f"{'condition':<14}" + "".join(f"{'instance ' + i:>24}" for i in insts) + f"{'all':>24}")
    for name, _, _ in LABELS:
        cells = []
        for i in insts:
            v = per_instance[name].get(i)
            cells.append(f"{v[0]:.3f}/{v[1]:.3f}/{v[2]:.3f} ({v[3]})" if v else "--")
        allv = list(per_query[name].values())
        cells.append(f"{mean([v[0] for v in allv]):.3f}/{mean([v[1] for v in allv]):.3f}/"
                     f"{mean([v[2] for v in allv]):.3f}" if allv else "--")
        print(f"{name:<14}" + "".join(f"{c:>24}" for c in cells))

    print("\nshare of found endpoints that are called correctly (strict / lenient)")
    for name, _, _ in LABELS:
        allv = list(per_query[name].values())
        r = mean([v[0] for v in allv])
        if allv and r:
            print(f"  {name:<14}{mean([v[1] for v in allv]) / r:.3f} / {mean([v[2] for v in allv]) / r:.3f}")

    print("\nPaired comparisons of strict correct recall (all queries; exploratory, Holm over these)")
    print(f"{'comparison':<30}{'mean A':>8}{'mean B':>8}{'better':>8}{'worse':>8}{'p (Holm)':>11}{'higher in':>11}")
    rows, pvals = [], []
    for a, b in COMPARISONS:
        keys = sorted(set(per_query[a]) & set(per_query[b]))
        if not keys:
            continue
        xa = [per_query[a][k][1] for k in keys]
        xb = [per_query[b][k][1] for k in keys]
        d = [x - y for x, y in zip(xa, xb)]
        p = wilcoxon(xa, xb).pvalue if any(d) else 1.0
        higher = sum(1 for i in insts
                     if per_instance[a].get(i) and per_instance[b].get(i)
                     and per_instance[a][i][1] > per_instance[b][i][1])
        rows.append((a, b, mean(xa), mean(xb), sum(v > 0 for v in d), sum(v < 0 for v in d), higher))
        pvals.append(p)
    for (a, b, ma, mb, better, worse, higher), p in zip(rows, holm(pvals)):
        star = "  *" if p < 0.05 else ""
        print(f"{a + ' vs ' + b:<30}{ma:>8.3f}{mb:>8.3f}{better:>8}{worse:>8}{p:>11.2e}{str(higher) + '/' + str(len(insts)):>11}{star}")
    print("* significant after Holm (alpha = 0.05) | higher in: instances where A's mean exceeds B's")


if __name__ == "__main__":
    main()
