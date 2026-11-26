#!/bin/bash
# The user, 2026-11-19: "can u apply the SFS and CSFS on this data". Our registered SFS (trace criterion), CSFS and
# Soft-CSFS on the thesis bundles, through the frozen child of competitors/run_heldback.py (registered treatment).
# The child is called directly, so that it does not disturb the DUEL run that may still be working on a bundle.
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
PY="/usr/bin/python3 -B"
HBX="$PWD/thesis_hb"
NAMES="trace,csfs,soft"
for b in PARQUET_thesis NB2_thesis TC13_thesis NB_thesis USP_thesis STEX_thesis; do
  mkdir -p "$HBX/results/$b/r0"
  (cd ../competitors && $PY run_heldback.py --child "$HBX" "$b" 0 "$NAMES") >> logs/thesis_sfs_csfs.log 2>&1
  for f in "$HBX/results/$b/r0"/{trace,csfs,soft}.failed.json; do     # out of GPU memory -> the CPU (the registered rule)
    if [ -f "$f" ] && grep -qi "out of memory\|OutOfMemory" "$f"; then
      rm "$f"; echo "[$(date '+%F %T')] $b $(basename "$f" .failed.json): out of GPU memory; run again on the CPU" >> logs/thesis_sfs_csfs.log
      (cd ../competitors && CUDA_VISIBLE_DEVICES="" $PY run_heldback.py --child "$HBX" "$b" 0 "$NAMES") >> logs/thesis_sfs_csfs.log 2>&1
    fi
  done
done
echo "[$(date '+%F %T')] SFS / CSFS / Soft-CSFS on the thesis bundles: finished" >> logs/thesis_sfs_csfs.log
