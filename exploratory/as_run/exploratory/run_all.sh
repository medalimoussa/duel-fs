#!/bin/bash
# Exploratory additions of Paper B (PLAN.md): development check, the one development choice, the held-back run of the
# added selectors, then the analyses on the saved rankings. Every stage skips what is already done.
# The user's rule: these runs wait for a free GPU ("wait till GPU is free for the runs instead of cpu").
set -u
cd "$(dirname "$0")"
mkdir -p logs results
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
PY="/usr/bin/python3 -B"
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a logs/pipeline.log; }

# Heat: on 2026-11-19 the processor reached 100 C with this job on its fast cores; the job is kept on the efficiency
# cores (CPUs 12-19 of this machine), where it stayed near 77 C.
taskset -a -cp 12-19 $$ > /dev/null 2>&1
gpu_ok() { $PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" > /dev/null 2>&1; }
need_gpu() { gpu_ok || { say "GPU computing is not available (after a suspend it needs a restart): stopping at $1; rerun ./run_all.sh later, finished results are kept"; exit 2; }; }
say "waiting for a free GPU"
while [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')" != "0" ]; do sleep 60; done

need_gpu "stage 1"
say "stage 1: development check of the added selectors"
$PY run_added.py dev ols,lassonet,stg_l002,stg_l01,stg_l05,stg_p002,stg_p01,stg_p05 >> logs/dev.log 2>&1
say "stage 1 ended with code $?"
need_gpu "the end of stage 1"

say "stage 2: the development choice of STG's lambda"
CUDA_VISIBLE_DEVICES="" $PY choose_stg.py > logs/choose_stg.log 2>&1 || { say "stage 2 FAILED (see logs/choose_stg.log): stopping before the held-back data"; exit 1; }
STG=$($PY -c "import json; print(json.load(open('results/stg_choice.json'))['choice'])")
say "kept: $STG"

BUNDLES=$(CUDA_VISIBLE_DEVICES="" $PY -c "
import sys; sys.path.insert(0, '../competitors')
import run_heldback as R; print(' '.join(R.NUMERICAL + R.TEXTURE))")
say "stage 3: the held-back run of ols, lassonet, $STG"
for b in $BUNDLES; do
  need_gpu "stage 3, bundle $b"
  $PY run_added.py heldback "ols,lassonet,$STG" "$b" >> logs/heldback.log 2>&1 || say "bundle $b: the process ended with code $?"
done
need_gpu "the end of stage 3"
if grep -ls "out of memory\|OutOfMemory" results/heldback/*/r*/*.failed.json > /dev/null 2>&1; then
  say "stage 3b: selectors that ran out of GPU memory, again on the CPU (the registered rule)"
  for b in $BUNDLES; do
    CUDA_VISIBLE_DEVICES="" $PY run_added.py heldback "ols,lassonet,$STG" "$b" >> logs/heldback_cpu.log 2>&1
  done
fi

say "stage 4: analyses on the saved rankings"
for b in $BUNDLES; do
  need_gpu "stage 4, bundle $b"
  $PY readouts.py "$b" >> logs/readouts.log 2>&1 || say "readouts $b: the process ended with code $?"
done
need_gpu "the end of stage 4"
N=$(ls results/readouts/*/r*.npz 2>/dev/null | wc -l)
[ "$N" = "62" ] || { say "stage 4 incomplete: $N of 62 readout files; rerun ./run_all.sh"; exit 4; }
say "all stages finished"
date '+%Y-%m-%d %H:%M:%S' > RUNS_FINISHED.txt
