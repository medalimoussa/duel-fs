#!/bin/bash
# PROTOCOL.md, section 9: the held-back run starts once (1) the STex and ALOT bundles exist and (2) the development check
# is complete on all 15 configurations (every selector of the protocol on every replicate; the class-covariance JM only
# where it fits). If either is missing when nothing else is left to run, the run is NOT started and the gaps are logged.
# At the user's request (2026-11-17, "wait till GPU is free for the runs instead of cpu"; PROTOCOL.md section 11), the
# run waits for the GPU to be free for 3 minutes in a row, then one GPU runner takes every bundle, numerical datasets
# first (3 GB cap). The CPU is used only for a selector that does not fit in that GPU slice: in the held-back run by
# run_heldback.py itself (protocol, section 10, item 10), and here, once, for a development selector that failed on
# the GPU. Finally the board (competitors/heldback_board.py).
PB="/home-local/malimoussa/Code/LBP storm idea/paper_b_selection"
LOG="$PB/heldback/stage3.log"
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
say "waiting for the STex and ALOT bundles and for the complete development check"
until grep -q 'bundles done' "$PB/heldback/stage2.log" 2>/dev/null; do sleep 300; done
for b in STEX_classical STEX_lbp STEX_resnet ALOT_classical ALOT_lbp ALOT_resnet; do
  if [ ! -f "$PB/heldback/data/$b.npz" ]; then say "bundle $b is missing: the held-back run is NOT started"; exit 1; fi
done
cd "$PB" && sha256sum heldback/data/STEX_*.npz heldback/data/ALOT_*.npz heldback/data/MANIFEST.json \
  > heldback/FINAL_MANIFEST_ADDITIONS.sha256
say "STex and ALOT bundles present; checksums in heldback/FINAL_MANIFEST_ADDITIONS.sha256"
cd "$PB/competitors" || exit 1
check() {
  CUDA_VISIBLE_DEVICES="" /usr/bin/python3 -B -c '
import sys
import harness as H
import tourney as T
D = T.DATA
miss = []
for cfg in D.ALL_CONFIGS:
    ds = cfg.split(":")[0]
    for rep in range(D.N_REPS[ds]):
        d = T.OUT / cfg.replace(":", "_") / f"r{rep}"
        R = None
        for nm in H.ALL_NAMES:
            if (d / f"comp_{nm}.npz").exists():
                continue
            if nm == "jm_class":
                R = R or T.RR.Rep(cfg, rep)
                if not H.jm_class_fits(R.C, R.d):
                    continue
            miss.append(f"{cfg} r{rep} {nm}")
print("\n".join(miss[:50]))
sys.exit(1 if miss else 0)' 2>/dev/null
}
retried=0
while true; do
  if check > "$PB/heldback/stage3_missing.txt"; then break; fi
  if grep -q 'stage 2 finished' "$PB/heldback/stage2.log" && ! pgrep -f '^/usr/bin/python3 -B dev_board.py' > /dev/null; then
    if [ $retried -eq 0 ]; then
      retried=1
      say "development check incomplete after the GPU run: the missing selectors run once more, on the CPU (out of GPU memory?)"
      cat "$PB/heldback/stage3_missing.txt" >> "$LOG"
      while read -r cfg rep name; do
        [ -n "$name" ] || continue
        nice -n 10 env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 \
          /usr/bin/python3 -B dev_board.py --reps "${rep#r}" --only "$name" "$cfg" \
          >> "$PB/tournament/out/run_dev_board_classical.log" 2>&1
      done < "$PB/heldback/stage3_missing.txt"
      continue
    fi
    say "development check incomplete after every run: the held-back run is NOT started. Missing (first 50):"
    cat "$PB/heldback/stage3_missing.txt" >> "$LOG"
    exit 1
  fi
  sleep 600
done
say "development check complete: waiting for the GPU to be free for 3 minutes"
free=0
while [ $free -lt 3 ]; do
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')
  if [ "$n" -eq 0 ]; then free=$((free + 1)); else free=0; fi
  sleep 60
done
say "GPU free: the held-back run starts (every bundle, numerical datasets first)"
nice -n 10 env TOURNEY_GPU_CAP=3e9 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 \
  /usr/bin/python3 -B run_heldback.py >> "$PB/heldback/run_gpu.log" 2>&1
say "held-back run finished, exit code $?"
CUDA_VISIBLE_DEVICES="" /usr/bin/python3 -B heldback_board.py > /dev/null 2>> "$LOG"
say "board written: heldback/results/BOARD.txt and VALUES.csv"
