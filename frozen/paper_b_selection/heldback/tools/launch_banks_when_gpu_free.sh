#!/bin/bash
# Memo 22: compute the held-back colour-texture banks (STex, then ALOT) as soon as the GPU is free.
# "Free" = no compute process on the GPU at 3 checks in a row, one minute apart.
LOG="/home-local/malimoussa/Code/LBP storm idea/paper_b_selection/heldback/banks.log"
cd "/home-local/malimoussa/Code/LBP storm idea/paper_b_selection/code" || exit 1
echo "[$(date '+%F %T')] waiting for a free GPU" >> "$LOG"
free=0
while [ $free -lt 3 ]; do
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')
  if [ "$n" -eq 0 ]; then free=$((free + 1)); else free=0; fi
  sleep 60
done
echo "[$(date '+%F %T')] GPU free for 3 minutes: starting STEX and ALOT" >> "$LOG"
nice -n 10 env OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 /usr/bin/python3 -B bank_heldback.py --datasets STEX ALOT >> "$LOG" 2>&1
echo "[$(date '+%F %T')] held-back banks finished, exit code $?" >> "$LOG"
