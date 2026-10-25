#!/bin/bash
# REALISE - run steps 3-12 of the pipeline (see README). Steps 0-2 (download, stage-1/2 preprocessing) must exist.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-venv/bin/python}
export REALISE_FEATSET=11
mkdir -p logs
[ -f data/processed_11/awid3_mgmt_15feat.parquet ] || $PY preprocessing/03_drop_tsf_11.py
for s in experiments/run_experiments.py experiments/e10/run_e10.py experiments/e5/run_repcv.py \
         experiments/e9/run_e9prime.py experiments/e11/run_e11.py experiments/e11/run_e11_robust.py \
         experiments/e11/run_e11_frames.py experiments/multiclf/run_multiclf.py; do
  echo "=== $s"; $PY -u "$s" 2>&1 | tee "logs/$(basename "$s" .py).log"
done
$PY figures/v3/gen_fig2_cm.py
$PY figures/paper2/gen_fig_coverage.py
(cd figures/v3 && pdflatex -interaction=nonstopmode figure1_pipeline.tex >/dev/null)
echo DONE
