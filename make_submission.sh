#!/bin/sh
# Builds the two archives for the submission of the thesis, without the git
# history:
#   SOCBench-thesis-code_<date>.zip   all files of the repository except the
#                                     experiment data (data/results/ is included)
#   SOCBench-thesis-data_<date>.zip   the experiment data: contexts, generated
#                                     code, logs, baselines, schema checks, archive
# Both contain paths relative to the repository root; unpacking both into the
# same empty folder restores the working tree. Files ignored by git (venv,
# local FAISS indices, caches) are left out.
#
# Run from the repository root:
#   sh make_submission.sh [output-dir]      (default: the parent folder)
set -e

OUT=${1:-..}
STAMP=$(date +%Y-%m-%d)
EXPERIMENT_DATA='^socbench-d/code/data/(contexts|generated|logs|baselines|schema_check|archive)/'
CODE_ZIP="$OUT/SOCBench-thesis-code_$STAMP.zip"
DATA_ZIP="$OUT/SOCBench-thesis-data_$STAMP.zip"

if [ ! -f README-thesis.md ]; then
  echo "run from the repository root" >&2
  exit 1
fi
if [ -n "$(git status --porcelain)" ]; then
  echo "warning: uncommitted changes, the archives contain the working tree" >&2
fi
rm -f "$CODE_ZIP" "$DATA_ZIP"

# tracked files and new files that are not ignored
git ls-files -co --exclude-standard | grep -v -E "$EXPERIMENT_DATA" | zip -q "$CODE_ZIP" -@
git ls-files -co --exclude-standard | grep -E "$EXPERIMENT_DATA" | zip -q "$DATA_ZIP" -@

ls -l "$CODE_ZIP" "$DATA_ZIP"
