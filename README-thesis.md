# Bachelor's thesis: code and data

Arda Sarier, *What to Keep: Attention-Guided and Structure-Aware Pruning of
Retrieved OpenAPI Specifications for LLM-Based Service Composition*.
Bachelor's thesis, Institute of Architecture of Application Systems (IAAS),
University of Stuttgart, 2026/27. Examiner: Prof. Dr. Marco Aiello,
advisor: Robin D. Pesl, M.Sc.

This repository extends SOCBench by Pesl et al. (OpenAPI RAG pipeline,
SOCBench-D benchmark, SOCBench-SC). This file is the entry point for the
thesis: what was added and where, how to install it, and how to reproduce
the results. Details of the scripts are in `socbench-d/code/src/README.md`,
the mapping from thesis results to log files in
`socbench-d/code/data/logs/README.md`.

## Provenance

The repository started from the SOCBench repository at commit `88ad5a9`
(1 December 2025, Robin D. Pesl). Everything below that is not listed as
upstream was written for this thesis.

**Upstream, unchanged** (Pesl et al.)

```
README.md, LICENSE                       repository root
socbench-d/benchmark/                    SOCBench-D instances 1-5
socbench-d/code/README.md, LICENSE, pyproject.toml, tests/
socbench-d/code/src/benchmark/           benchmark loading and generation, RestBench data
socbench-d/code/src/socrag/              OpenAPI RAG pipeline (chunking, index, agent)
socbench-d/code/src/analysis/            notebooks and diagrams of the SOCBench-D paper,
                                         except thesis_figures.ipynb
socbench-d/code/src/evaluate.py, stats.py
socbenchsc/                              SOCBench-SC, except the files listed below
```

**Upstream, extended for the thesis**

```
.gitignore, socbench-d/code/.gitignore   ignore rules for local indices and IDE files
socbenchsc/src/socbenchsc/analysis.py    new entry point perform_invocation_analysis(),
                                         which keeps every argument of a call; the
                                         existing entry point perform_analysis() is
                                         unchanged and shares the same analysis run
socbenchsc/src/socbenchsc/models.py      new class Invocation (method, path, arguments)
```

**New for the thesis**

```
README-thesis.md, make_submission.sh     this file, packaging of the submission
socbench-d/code/check_setup.py           environment check
socbench-d/code/requirements-thesis.txt  pinned environment (pip freeze)
socbench-d/code/src/README.md            overview of the scripts
socbench-d/code/src/attentionrag/        reimplementation and adaptation of AttentionRAG
                                         (Fang et al., arXiv:2503.10720); the prompts in
                                         hint_prefix.py and anchor_token.py are quoted
                                         from Appendix B of that paper
socbench-d/code/src/*.py, *.sh           all other scripts in src/ (pipeline, scoring,
                                         schema checker, statistics, export)
socbench-d/code/src/analysis/thesis_figures.ipynb
socbenchsc/src/socbenchsc/compliance.py  schema compliance on top of SOCBench-SC
socbenchsc/tests/test_compliance.py, test_invocations.py
socbench-d/code/data/                    all experiment data (contexts, generated code,
                                         logs, results); see "Data" below
```

`git diff 88ad5a9 HEAD` shows the same split in a clone with history.

## Installation

Tested on 18 December 2026 in a fresh Python 3.12 environment from this
repository without its git history; the experiments themselves ran on macOS
(Apple M1 Pro, 16 GB).

```bash
cd socbench-d/code
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements-thesis.txt
pip install -e ../../socbenchsc --no-deps
python check_setup.py
```

SOCBench-SC is installed in a second step without its dependencies, because
it pins `pydantic==2.11.7` and the pipeline needs a newer version; pip
therefore cannot resolve both in one step. `pip check` reports this pin; it
does not affect SOCBench-SC (its 72 tests pass with the newer version).

Environment variables: `OPENAI_API_KEY` for the composition step (and, from
the upstream code, for importing `benchmark`), optionally `HF_TOKEN`.
The first run downloads the models from Hugging Face (Qwen2.5-0.5B/1.5B-Instruct,
BGE-small-en-v1.5) and the tiktoken encoding `o200k_base`; the FAISS indices
under `data/socbenchd_*/` and `data/restbench/` are built on the first
retrieval and are not part of the repository.

## Reproducing the results

All scripts run from `socbench-d/code/` with the venv active.

**From the stored data, without any model or API** (minutes). These
recompute every number and figure of Chapter 6 from the logs, contexts and
generated code in `data/`:

```bash
python src/export_results.py        # data/results/*.csv
python src/e2e_stats.py             # data/logs/e2e/e2e_stats_all.txt
python src/variance_stats.py        # data/logs/e2e/variance_stats.txt
python src/correct_recall.py        # data/logs/correct_recall.txt
python src/validate_figures.py      # data/logs/validate_figures.txt
jupyter nbconvert --to notebook --execute src/analysis/thesis_figures.ipynb
```

In the clean installation above, `export_results.py` reproduced all CSV files
byte for byte, `e2e_stats.py`, `variance_stats.py` and `correct_recall.py`
reproduced the stored logs, and the notebook ran through.

**The full pipeline** retrieves, prunes and composes again: `prepare_contexts.py`
(local models; per instance of 110 queries under a minute for the rules and
up to about 40 minutes for AttentionRAG on an M1 Pro),
`make_budget_contexts.py`, then `run_codegen.py` (OpenAI API; a run of 110
queries costs about USD 0.03 to 0.05 with gpt-6-luna). `run_e2e.py` runs all
steps of the equal-budget comparison for further instances unattended. The
composition model is not deterministic, so new runs reproduce the results
statistically, not exactly.

## Data

```
data/results/       CSV exports and the data figures of the thesis      (in the code archive)
data/contexts/      retrieved and pruned contexts per condition         (in the data archive)
data/generated/     generated code per condition and run                (in the data archive)
data/logs/          output of every run and analysis, README inside     (in the data archive)
data/baselines/     cached uncompressed reference generations           (in the data archive)
data/schema_check/  per-file results of the schema checker              (in the data archive)
data/archive/       preliminary study on RestBench, README inside       (in the data archive)
```

## Submission archives

`sh make_submission.sh [output-dir]`, run from the repository root, writes two
ZIP files without the git history: the code with `data/results/`, and the
experiment data. Both use paths relative to the repository root; unpacking
both into the same empty folder restores the complete working tree.
