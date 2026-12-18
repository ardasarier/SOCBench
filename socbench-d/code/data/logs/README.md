# Logs

Plain-text output of the scripts in `src/` (stdout redirected). Every number in
Chapter 6 of the thesis can be traced to a file here or to
`data/results/*.csv`, which `src/export_results.py` builds from these logs.

## Naming

```
prepare_<benchmark>_k<k>_<variant>.txt   stage 1: retrieval + pruning (prepare_contexts.py)
codegen_<...>[_r2|_r3].txt               stage 2: composition + scoring (run_codegen.py),
                                         _r2/_r3 = repeated runs of the same condition
```

| variant | candidate (Table 4.1 of the thesis) |
|---|---|
| `k10`, `n110` | AttentionRAG (top-10 tokens, generated hint) |
| `k10-fixhint`, `fixhint` | fixed hint |
| `noid` | AttentionRAG without identity retention |
| `random`, `random_k3` | random + identity (the k=3 run overwrote the earlier k=10 contexts) |
| `random_noid_k5`, `random-k5-noid` | random without identity |
| `t33-noid`, `abs-noid` | threshold selection (relative / absolute) |
| `identity`, `pathverb`, `reqschema` | identity, path and verb, request-schema rule |
| `budget_*`, `budget-*` | equal-budget contexts; `attention40` = AttentionRAG source with k=40, `attention` = k=30 |

Equal-depth files without a model name use gpt-4o; `luna` = gpt-6-luna with
reasoning, `luna-none` = gpt-6-luna without reasoning. All equal-budget runs
(`codegen_budget_*` here and everything in `e2e/`) use gpt-6-luna without
reasoning.

## Where the results of the thesis come from

| Thesis | Log |
|---|---|
| 6.5 preliminary study (RestBench) | `../archive/restbench/` (own README) |
| Table 6.2, 6.3 recall and precision at equal depth | `rescore_regex_budget_fixhint.txt` |
| Table 6.2 invocation correctness, output side | `check_schema_output_side.txt` |
| Figure 6.3 body selection | `body_selection.txt`, `body_selection_fixhint.txt` |
| blind spots of the checker (5.6) | `audit_checker.txt` |
| 6.8 anchor token | `e2e/socbenchd_1/*anchor*`, `e2e/anchor_pilot.txt`, tests in `e2e/e2e_stats_all.txt` |
| Tables 6.4–6.7, 6.11 equal budget | `e2e/e2e_stats_all.txt`, `e2e/e2e_stats_restbench.txt` |
| correct recall (Table 6.8) | `correct_recall.txt` |
| validation of the two checkers | `compare_checkers_budget.txt` |
| stability (Tables 6.9, 6.10) | `e2e/variance_stats.txt` |
| no-context condition | `e2e/*/codegen_noctx_r*.txt`, `e2e/driver_noctx.txt` |
| run times, unattended runs | `e2e/driver.txt`, `e2e/driver_restbench.txt` |
| cross-check of all figure values | `validate_figures.txt` |

`check_schema*` and `rescore_regex*` were re-run whenever new generations
existed; each run covers all files in `data/generated/` at that time. The
latest run (`check_schema_output_side.txt`, `rescore_regex_budget_fixhint.txt`)
contains all conditions; the earlier ones are kept for traceability.
`todo_answers.txt` holds the values collected for the to-do markers of the
thesis draft.
