# Qwen3-VL-8B (Aditi)

Qwen3-VL-8B-Instruct, end to end, on the same data, prompt and analyses as the other models.
The prompt wording is identical to LLaVA's (letters A–I for ImageNet-9, A–L for ExDark);
the answer is the arg-max over the option letters' logits at the first answer position.

| Script | RQ | GPU | What it does | Output (`results/qwen3vl/…`) |
|---|---|---|---|---|
| `run_in9.py` | RQ1, RQ3 | yes | All 3 × 4,050 ImageNet-9 images: classification + heatmaps + OAL | `in9/qwen_in9_full.csv` |
| `run_rq2.py` | RQ2 | yes | 1,008 originals × {clean, dark 1–3, blur 1–3} (`common/degrade.py`) | `rq2/rq2_qwen.csv` |
| `run_exdark.py` | RQ1 | yes | ExDark test split (2,531), maps for predicted and target letter | `exdark/exdark_test_per_image.csv` |
| `context_ablation.py` | RQ1/RQ3 | yes | ExDark: full / object only / crop / no target / no objects | `exdark_context/context_raw.csv` |
| `deletion_test.py` | – | yes | Faithfulness: which heatmap method finds real evidence | `*_deletion/deletion_long_raw.csv` |
| `analyze.py` | all | no | All statistics + figures (tests from `common/stats.py`) | same folders |
| `qwen_common.py` | – | – | Model, prompt, attribution, OAL, data loading | – |
| `pilot/` | – | – | The first 256-px scripts (results in `results/qwen3vl/pilot_256px/`) | – |

All run scripts are resumable (rows already in the CSV are skipped) and take `--limit…` flags for smoke tests.

## Heatmaps: what changed from the pilot, and how the method is chosen

The pilot's maps were **not object-selective**: median OAL 0.92 on correct Original answers,
only 42% above 1. There were two reasons:

1. **It missed part of the evidence.** Qwen3-VL feeds features from intermediate vision layers
   straight into the first language-model layers ("DeepStack"). The pilot only took gradients at
   the language model's input embeddings, which skips those paths.
2. **The grid was too coarse.** The default 256 × 256 input gives an 8 × 8 token grid on ImageNet-9.

Now every image is resized (aspect kept) to about 448 × 448 pixels, giving a 14 × 14 token grid on
ImageNet-9, the same as ViT-B/16's patch grid. One forward pass records the main merger, every
DeepStack merger and two vision blocks. One backward pass per explained letter then gives six maps:

| method | where | notes |
|---|---|---|
| `gi_main` | main merger output, grad × activation | = pilot method |
| `gi_all` | main + all DeepStack mergers, grad × activation summed | every visual path |
| `gradcam_main` | main merger output, Grad-CAM | proposal's method |
| `gradnorm_main` | main merger output, ‖grad‖ | Kacy's LLaVA method, for comparison |
| `gradcam_vitL{k}` | vision block k (first DeepStack layer, last block), Grad-CAM | 2× finer grid |

**Pick the reported method with the deletion test**, as Sahana's README says, not by which overlay
looks best. `analyze.py deletion` writes `chosen_method.txt`: the largest mean gain over random
deletion. Every other analysis reads that file, or you can pass `--method` to override it.
All methods' OAL is in the CSVs, so changing the choice later only means rerunning the analysis.

Token geometry was checked two ways (`tests/test_geometry.py`). The HF image processor's patch
order was checked directly. Then, inside a random-weight Qwen3-VL, blanking one image cell moves
the biggest change to that cell in both grids (20/20 trials each).

## Running it

```bash
pip install -r requirements.txt          # once (transformers >= 4.57 for Qwen3-VL)

bash smoke_test.sh /path/to/bg_challenge  # ~15 min on a few images -> results/qwen3vl_smoke/
# check it looks sane (accuracy high, on_letters ~1, in9/method_selectivity.csv), then:
bash run_all.sh /path/to/bg_challenge     # everything, then the analysis and cross-model tables
```

`run_all.sh` is just the commands below in order; you can also run them one at a time:

```bash
python run_in9.py --data_root /path/to/bg_challenge
python run_exdark.py                          # add --exdark_zip /path/ExDark.zip if you have it locally
python context_ablation.py
python run_rq2.py --data_root /path/to/bg_challenge
python deletion_test.py --dataset exdark --sample 300
python deletion_test.py --dataset in9 --data_root /path/to/bg_challenge --sample 300
python analyze.py all
python ../common/run_cross_model.py
```

You need a GPU with about 20 GB or more (e.g. an A100), because each pass runs forward and
backward through the 8B model in bf16. If a run stops, rerun the same command: finished rows are skipped.
ExDark comes from the same Hugging Face zip LLaVA uses (`SatwikKambham/ex-dark`), and the test list
is LLaVA's `llava/results/exdark_test_per_image.csv`. So all models see identical images and boxes.

**RQ2 images:** `run_rq2.py` writes `rq2_image_list.csv` (112 per class, seed 0, same procedure as
LLaVA's `rq2_run.py`). If Kacy's list exists first, pass it with `--image_list` (or send him ours)
so both models use the same 1,008 images.

## Testing without a GPU

```bash
QWEN_TINY_TEST=1 python -m tests.test_geometry         # token geometry
QWEN_TINY_TEST=1 python run_in9.py --data_root <tiny fake bg_challenge> --out_dir /tmp/x
```
`QWEN_TINY_TEST=1` swaps in a tiny random-weight Qwen3-VL (`tests/tiny_model.py`). Every script
above has been run end to end this way, so the plumbing works. It says nothing about real accuracy.

## Results so far

* **Pilot, 256 px** (`results/qwen3vl/pilot_256px/`): accuracy 98.4 / 94.8 / 91.8% (Original /
  Mixed-Same / Mixed-Rand). BG-Gap 3.0 points [2.2, 3.8], the smallest of the four models.
  Attribution on 300 objects was not object-selective (see above), so its RQ1/RQ2 numbers should not be reported.
* **Full runs:** pending on Sol (scripts above).
