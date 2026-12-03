#!/usr/bin/env bash
set -euo pipefail
cd /data/autodl-tmp/zero_shot2_rev
mkdir -p logs/stage2

echo "=== Launching Stage 2 (Exp 2, 3, 4, 5, 6, 7) across 7 parallel A100 workers ==="
date

python3 -u scripts/revision/rev_exp2_constraint_and_lsp.py --datasets AID > logs/stage2/exp2_aid.log 2>&1 &
python3 -u scripts/revision/rev_exp2_constraint_and_lsp.py --datasets NWPU-RESISC45 > logs/stage2/exp2_nwpu.log 2>&1 &
python3 -u scripts/revision/rev_exp3_key_ablation_10seed.py > logs/stage2/exp3.log 2>&1 &
python3 -u scripts/revision/rev_exp4_calibration_diagnostics.py > logs/stage2/exp4.log 2>&1 &
python3 -u scripts/revision/rev_exp5_hyperparam_sensitivity.py > logs/stage2/exp5.log 2>&1 &
python3 -u scripts/revision/rev_exp6_prompt_ablation.py > logs/stage2/exp6.log 2>&1 &
python3 -u scripts/revision/rev_exp7_diagnostics_10seed.py > logs/stage2/exp7.log 2>&1 &

wait
echo "=== All 7 Stage 2 workers finished! ==="
date
echo "STAGE2_DONE"
