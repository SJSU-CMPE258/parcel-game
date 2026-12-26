#!/bin/bash
# Everything, start to finish, on one GPU. Safe to run again: finished parts are skipped, training resumes.
#   bash run_gpu.sh            quick look: 1 seed
#   SEEDS="0 1 2" bash run_gpu.sh
set -euo pipefail
cd "$(dirname "$0")"
MODEL=${MODEL:-micro-350m} SEEDS=${SEEDS:-0} UPDATES=${UPDATES:-128} PAIRS=${PAIRS:-128} LR=${LR:-1e-5} MICRO=${MICRO:-8}
OUT=${OUT:-out-$MODEL-lr$LR}; mkdir -p "$OUT/results"; exec > >(tee -a "$OUT/output.txt") 2>&1
[ -d .venv ] || { python3 -m venv .venv; .venv/bin/pip install -q -r requirements.txt; }
PY=.venv/bin/python
$PY -c "import torch; assert torch.cuda.is_available(), 'no GPU visible here'; print('GPU:', torch.cuda.get_device_name(0))"
echo "=== STEP 1: is the game correct?";              $PY check_game.py
echo "=== STEP 2: the model before any training (F)"
[ -f "$OUT/results/F.json" ] || $PY evaluate.py --model $MODEL --pairs $PAIRS --show 1 --out "$OUT/results/F.json"
for s in $SEEDS; do for arm in S M; do
  echo "=== STEP 3: training $arm, seed $s"
  $PY train.py --model $MODEL --arm $arm --seed $s --updates $UPDATES --lr $LR --micro $MICRO --out "$OUT/$arm$s"
  echo "=== STEP 4: testing $arm, seed $s"
  [ -f "$OUT/results/$arm$s.json" ] || $PY evaluate.py --model $MODEL --adapter "$OUT/$arm$s/adapter" --pairs $PAIRS --show 1 --out "$OUT/results/$arm$s.json"
done; done
echo "=== STEP 5: before and after"; $PY report.py "$OUT/results" | tee "$OUT/report.txt"
