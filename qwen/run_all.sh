#!/bin/bash
# Full Qwen3-VL-8B pipeline with plain commands. Run from qwen/ on a machine with a GPU (~20 GB+, e.g. A100).
#   bash run_all.sh /path/to/bg_challenge [/path/to/ExDark.zip]
# Every step resumes if interrupted: just run the same command again.
set -euo pipefail
DATA_ROOT="${1:?usage: bash run_all.sh /path/to/bg_challenge [/path/to/ExDark.zip]}"
EX=""; [ -n "${2:-}" ] && EX="--exdark_zip $2"     # without it, ExDark.zip is downloaded once from Hugging Face

python run_in9.py --data_root "$DATA_ROOT"                     # ImageNet-9, 3 x 4,050 images
python run_exdark.py $EX                                       # ExDark, 2,531 images
python context_ablation.py $EX                                 # ExDark, 5 views per image
python run_rq2.py --data_root "$DATA_ROOT"                     # 1,008 images x 7 degradations
python deletion_test.py --dataset exdark $EX --sample 300      # picks the heatmap method
python deletion_test.py --dataset in9 --data_root "$DATA_ROOT" --sample 300
python analyze.py all                                          # all stats + figures (CPU)
python ../common/run_cross_model.py                            # cross-model tables
