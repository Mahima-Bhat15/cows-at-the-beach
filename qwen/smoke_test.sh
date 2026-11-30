#!/bin/bash
# ~15 min: a few images through every script into ../results/qwen3vl_smoke/. Run this first.
#   bash smoke_test.sh /path/to/bg_challenge [/path/to/ExDark.zip]
set -euo pipefail
DATA_ROOT="${1:?usage: bash smoke_test.sh /path/to/bg_challenge [/path/to/ExDark.zip]}"
EX=""; [ -n "${2:-}" ] && EX="--exdark_zip $2"
S=../results/qwen3vl_smoke
python run_in9.py --data_root "$DATA_ROOT" --limit_per_class 3 --out_dir $S/in9
python run_rq2.py --data_root "$DATA_ROOT" --limit_per_class 2 --out_dir $S/rq2
python run_exdark.py $EX --limit 24 --out_dir $S/exdark
python context_ablation.py $EX --limit 12 --out_dir $S/exdark_context
python deletion_test.py --dataset exdark $EX --sample 6 --out_dir $S/exdark_deletion --prev_csv $S/exdark/exdark_test_per_image.csv
python analyze.py all --results $S
