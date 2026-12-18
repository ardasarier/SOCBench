# src/

Adapting AttentionRAG (Fang et al., arXiv:2503.10720) to the SOCBench OpenAPI
RAG pipeline. Bachelor's thesis, IAAS, University of Stuttgart.

Installation, provenance (what is upstream and what is new) and how to
reproduce the results: see `README-thesis.md` in the repository root.

## Running scripts

```bash
cd socbench-d/code
source venv/bin/activate
python src/prepare_contexts.py
```

Two things have to hold at once, and they pull in opposite directions:

- `get_restbench()` resolves data paths relative to `code/`, so the working
  directory must be `code/`.
- Python puts the *script's own directory* on the import path, which is what
  makes `import benchmark` and `import socrag` resolve.

## Pipeline

```
reproduce_baseline.py     retrieval recall + distinct endpoints per query
                          no LLM, no API, runs in seconds

prepare_contexts.py       STAGE 1: retrieval + AttentionRAG compression
                          local models only, free, writes data/contexts/*.json

run_codegen.py            STAGE 2: composition + scoring
                          reads the JSON, calls the API, writes data/logs/*.txt
  ├── composition.py      the OpenAI call and the composition prompt
  └── scoring.py          SOCBench-SC analysis + template matching

check_setup.py            verifies interpreter, packages, env vars, data
                          loads no models, makes no API calls
```

The two stages are split because running the compression models and a codegen
model in one process caused MPS OOM. The split also means compressed contexts
are cached, so stage 2 can be rerun with different settings for free.

`run_codegen.py` caches the uncompressed baseline per k under
`data/baselines/`, so every condition is measured against the same fixed
reference. Without it the reference drifts: identical input once gave recall
0.633 and 0.733, because gpt-4o is not deterministic even at temperature 0.

## attentionrag/

From-scratch implementation of Algorithm 1. No public code exists for the
paper.

```
models.py              loads both Qwen models once, picks mps/cuda/cpu
                       1.5B for hint generation, 0.5B for attention
hint_prefix.py         step 3.1 -- Appendix B.1 prompt
anchor_token.py        step 3.2a -- Appendix B.3 prompt (optional, see below)
attention_features.py  step 3.2b -- Eq. 2, heads averaged then summed over layers
compression.py         step 3.3 -- Eq. 3, JSON-structure segmentation
postprocessor.py       wraps all of it as a LlamaIndex BaseNodePostprocessor
```

Module demos run as `python -m attentionrag.<module>` from `src/` — relative
imports fail under direct script execution.

Two deviations from the paper, both documented in the modules:

- **Eq. 3 retains sentences**, which assumes prose. On minified OpenAPI JSON the
  sentence splitter cannot reach the endpoint's own identity at any k, so this
  implementation segments on JSON structure and always retains the identity
  (identity line, first `summary`, `description`, `operationId`), found by key.
- **Eq. 2 sums over layers but never states how heads are combined.** This
  implementation averages heads within a layer first.

## Evaluation (thesis, Chapter 6)

All scripts run from `socbench-d/code/` with the venv active. Except for
`run_codegen.py`, `run_e2e.py` and the two `.sh` drivers, none of them calls an
API; they only read contexts, generated code and logs.

```
equal budget
  make_budget_contexts.py   builds equal-budget contexts from a k=10 reference
                            and a deeper pruned source (--raw-k 20: raw k=20)
  make_noctx_contexts.py    condition without any retrieved context
  run_e2e.py                unattended driver: contexts, budget files and three
                            runs per condition for further benchmarks
  run_anchor.sh             anchor-token variants at equal budget (instance 1)
  run_noctx.sh              no-context condition on SOCBench-D and RestBench

scoring and correctness
  rescore_regex.py          rescores stored code with SOCBench-SC's endpoint regex
  check_schema.py           static schema check: required fields, unknown keys,
                            response reads
  audit_checker.py          frequency of the checker's known blind spots
  compare_checkers.py       check_schema.py vs. the SOCBench-SC extension
  correct_recall.py         endpoints invoked with all required fields

statistics
  e2e_stats.py              recall per instance, Wilcoxon + Holm, correctness
  variance_stats.py         run-to-run variance, stability across sectors
  budget_stats.py           equal-budget statistics of instance 1
  schema_significance.py    paired tests on the schema measures
  compare_precision.py      precision of path+verb vs. identity / reference
  body_selection.py         which part of the body a selection keeps
  calibrate_threshold.py    scale of the raw attention for the threshold

results and figures
  export_results.py         all measurements -> data/results/*.csv
  analysis/thesis_figures.ipynb
                            every data figure of Chapter 6 from those CSVs
                            -> data/results/figures/
  validate_figures.py       cross-checks figure values against the logs
  collect_todos.sh          collected log values for open thesis markers
```

Logs of every run are in `data/logs/` (equal-budget runs in `data/logs/e2e/`),
contexts in `data/contexts/`, generated code in `data/generated/`.

## Upstream code

`evaluate.py`, `stats.py`, `benchmark/`, `socrag/` and `analysis/` (except
`thesis_figures.ipynb`) are SOCBench's originals, unmodified. The complete
list is in `README-thesis.md`.

`socbenchsc` is installed editable (`pip install -e ../../socbenchsc --no-deps`) rather
than copied — the `--no-deps` keeps its hard `pydantic == 2.11.7` pin
from conflicting with the environment (pip cannot resolve both in one step).