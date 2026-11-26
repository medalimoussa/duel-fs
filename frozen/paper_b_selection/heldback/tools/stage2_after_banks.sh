#!/bin/bash
# Memo 22, stage 2: after the STex and ALOT banks, (1) their bundles, (2) the development check of the competitors on
# the three classical banks (13,011 features), on the GPU, once it is free for 3 minutes in a row.
PB="/home-local/malimoussa/Code/LBP storm idea/paper_b_selection"
LOG="$PB/heldback/stage2.log"
echo "[$(date '+%F %T')] waiting for the held-back banks" >> "$LOG"
until grep -q 'held-back banks finished' "$PB/heldback/banks.log" 2>/dev/null; do sleep 60; done
cd "$PB/heldback/tools" && nice -n 10 /usr/bin/python3 -B -E make_bundles.py STEX ALOT >> "$LOG" 2>&1
echo "[$(date '+%F %T')] bundles done; waiting for a free GPU" >> "$LOG"
free=0
while [ $free -lt 3 ]; do
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')
  if [ "$n" -eq 0 ]; then free=$((free + 1)); else free=0; fi
  sleep 60
done
echo "[$(date '+%F %T')] GPU free: development check on the classical banks" >> "$LOG"
cd "$PB/competitors" && nice -n 10 env TOURNEY_GPU_CAP=3e9 OMP_NUM_THREADS=6 /usr/bin/python3 -B dev_board.py KTH:classical KATHER:classical USP:classical >> "$PB/tournament/out/run_dev_board_classical.log" 2>&1
echo "[$(date '+%F %T')] stage 2 finished, exit code $?" >> "$LOG"
