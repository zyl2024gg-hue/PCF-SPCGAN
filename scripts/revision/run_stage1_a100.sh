#!/usr/bin/env bash
set -euo pipefail
cd /data/autodl-tmp/zero_shot2_rev
mkdir -p logs/stage1 outputs/revision/exp1

echo "=== Launching Stage 1 (Exp 1) across 11 parallel A100 workers ==="
date

# 6 dedicated workers for NWPU CLIP (heaviest splits: 1 split per worker!)
python3 -u scripts/revision/rev_exp1_main_multisplit.py --datasets NWPU-RESISC45 --backbones clip_vitb16 --splits v1_lex_35_10 > logs/stage1/nwpu_clip_v1.log 2>&1 &
python3 -u scripts/revision/rev_exp1_main_multisplit.py --datasets NWPU-RESISC45 --backbones clip_vitb16 --splits rand_35_10_s101 > logs/stage1/nwpu_clip_s101.log 2>&1 &
python3 -u scripts/revision/rev_exp1_main_multisplit.py --datasets NWPU-RESISC45 --backbones clip_vitb16 --splits rand_35_10_s202 > logs/stage1/nwpu_clip_s202.log 2>&1 &
python3 -u scripts/revision/rev_exp1_main_multisplit.py --datasets NWPU-RESISC45 --backbones clip_vitb16 --splits rand_35_10_s303 > logs/stage1/nwpu_clip_s303.log 2>&1 &
python3 -u scripts/revision/rev_exp1_main_multisplit.py --datasets NWPU-RESISC45 --backbones clip_vitb16 --splits rand_35_10_s404 > logs/stage1/nwpu_clip_s404.log 2>&1 &
python3 -u scripts/revision/rev_exp1_main_multisplit.py --datasets NWPU-RESISC45 --backbones clip_vitb16 --splits rand_35_10_s505 > logs/stage1/nwpu_clip_s505.log 2>&1 &

# 3 workers for AID CLIP (11 splits -> 3-4 splits each, AID is 3x faster than NWPU)
python3 -u scripts/revision/rev_exp1_main_multisplit.py --datasets AID --backbones clip_vitb16 --splits v1_lex_24_6,rand_24_6_s101,rand_24_6_s202 > logs/stage1/aid_clip_g1.log 2>&1 &
python3 -u scripts/revision/rev_exp1_main_multisplit.py --datasets AID --backbones clip_vitb16 --splits rand_24_6_s303,rand_24_6_s404,rand_24_6_s505,rand_25_5_s101 > logs/stage1/aid_clip_g2.log 2>&1 &
python3 -u scripts/revision/rev_exp1_main_multisplit.py --datasets AID --backbones clip_vitb16 --splits rand_25_5_s202,rand_25_5_s303,rand_25_5_s404,rand_25_5_s505 > logs/stage1/aid_clip_g3.log 2>&1 &

# 2 workers for RemoteCLIP (AID all 11 splits + NWPU all 6 splits)
python3 -u scripts/revision/rev_exp1_main_multisplit.py --datasets AID --backbones remoteclip_vitb32 > logs/stage1/aid_rclip.log 2>&1 &
python3 -u scripts/revision/rev_exp1_main_multisplit.py --datasets NWPU-RESISC45 --backbones remoteclip_vitb32 > logs/stage1/nwpu_rclip.log 2>&1 &

wait
echo "=== All 11 Stage 1 workers finished! Merging Exp 1 outputs ==="
python3 -u scripts/revision/rev_exp1_main_multisplit.py --merge-only
date
echo "STAGE1_DONE"
