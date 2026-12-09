# Attention U-Net segmentation of LC25000 trained on automatically generated masks

The study segments **automatically selected stained regions** in the LC25000 lung and colon histopathology
images. Reference masks are produced by a deterministic image-processing pipeline (not by pathologists), the
25,000 images are grouped back into their source tiles so that the training, validation, and test partitions are
approximately source-disjoint (test images with a verified copy in training are excluded from all metrics), and a U-Net with attention gates and deep supervision is trained and compared with four
ablated configurations, with the mask generator itself, and with a two-stage baseline (image classifier followed by
the mask generator). The scores measure agreement with the mask pipeline,
not with a pathologist.

All numbers and result figures of the manuscript are produced by this code:
running [`notebooks/run_experiments_kaggle.ipynb`](notebooks/run_experiments_kaggle.ipynb) writes every value of
Tables 5 to 11 to `outputs/report/results.md` (and `results.json`).

## Running on Kaggle (recommended)

1. Create a new notebook, upload `notebooks/run_experiments_kaggle.ipynb` (*File → Import notebook*).
2. Settings: **Accelerator: GPU T4 ×2**, **Internet: on**.
3. *Add Input* → dataset `andrewmvd/lung-and-colon-cancer-histopathological-images` (LC25000).
4. `REPO_URL` in the first code cell already points to this repository.
5. *Run all*. Training runs are distributed over both GPUs. If a 12-hour session ends before all runs finish,
   *Save Version*, add the saved output as an input of a new session, set `PREV` to its `outputs` folder, and run
   all cells again; finished stages and runs are skipped.

The default runs (in `lcseg/config.py`, `RUNS`) are the complete model and U-Net with seeds 0, 1, 2, and Attention
U-Net, BCE + Dice (0.3, 0.4) and normalized BCE + Dice (0.3/0.7, 0.4/0.7) with seed 0: 9 training runs. The two-stage
baseline trains one MobileNetV3Small classifier (seed 0).

## Filling the manuscript from the results

Word documents (manuscript, response letter, supplement) can contain placeholders such as
`{{table5.cancer.dice:.2f}}` (highlighted in cyan) that name values of `outputs/report/results.json`.
After the notebook has finished, fill them with

```bash
python scripts/fill_manuscript.py manuscript.docx outputs/report/results.json manuscript_filled.docx \
    --figures outputs/report
python scripts/fill_manuscript.py response.docx outputs/report/results.json response_filled.docx --plain
python scripts/fill_manuscript.py supplement.docx outputs/report/results.json supplement_filled.docx \
    --plain --figures outputs/report
```

Filled values in the manuscript get the yellow revision highlight. Figures tagged `lcseg:<file>` in the
document (Figures 1, 3, 4, 5 and Supplementary Figure S1) are replaced by the files of the same run. The script
lists every placeholder it could not fill and then exits with an error, so nothing is filled silently.

## Running locally

```bash
pip install -r requirements.txt
python -m lcseg prepare   --lc-root /path/to/lung_colon_image_set --out outputs
python -m lcseg group     --out outputs
python -m lcseg audit     --out outputs          # leakage audit of all three partition pairs
python -m lcseg generator --out outputs
python -m lcseg baseline  --out outputs          # two-stage baseline
python -m lcseg launch    --out outputs          # or: python -m lcseg train --variant full --seed 0 --out outputs
python -m lcseg bench     --out outputs
python -m lcseg report    --out outputs          # -> outputs/report/results.md
python scripts/draw_static_figures.py --out outputs/report   # Figures 1 and 3
```

Checks: `pytest -q tests` (seconds) and `bash scripts/smoke_test.sh` (complete pipeline on a tiny synthetic
dataset with a tiny model, a few minutes on CPU; its numbers are meaningless).

## Outputs

```
outputs/
  cache/        X.npy (256x256 images), Y.npy (bit-packed masks), meta.csv, prepare.json (coverage-rule counts)
  groups/       groups.csv (image -> source group -> partition), group_stats.json, pairs.npy, audit.json
  generator/    mask generator applied to the test images without class labels, timing
  baseline/     classifier.keras, baseline.json, baseline.npz (two-stage baseline)
  runs/<variant>_s<seed>/  model.keras (main output), run.json (history, epochs, time), eval.npz,
                per_image.csv (per-image TP/FP/FN/TN, Dice, predicted area, leaked flag),
                pred_masks_packed.npy (predicted test masks, np.packbits per image, 256x256)
  bench/        bench.json (Tables 9 and 10, with the timing protocol and hardware names)
  report/       results.md, results.json, fig2_masks.png, fig4_curves.png, fig5_examples.png,
                fig7_failure_cases.png, fig_per_image_dice.png, fig_ablation.png
```

## Conventions and implementation details

These choices are fixed in the code and recorded in every `run.json`.

- Empty reference (benign images): Dice, IoU and precision are 0/0 when the prediction is also empty and 0 when
  the prediction has any foreground pixel, and recall is always 0/0. These scores are therefore not reported for
  benign images. An empty prediction on a benign image counts as a correct negative image.
- Leaked test images (a verified ORB/RANSAC match to a training image in `audit.json`) are excluded from every
  metric. Table 5 is also given on all test images for reference.
- Paired tests are reported per image and per source group (group-mean Wilcoxon test and a cluster bootstrap that
  resamples source groups).
- Benchmark protocol (`BENCH` in `lcseg/config.py`): GPU batch 1, 20 warm-up and 200 timed calls; GPU batch 32,
  5 warm-up and 50 timed calls; CPU batch 1, 5 warm-up and 50 timed calls with all logical CPU cores as
  intra-op threads. The median time is reported. Each call runs a compiled forward pass (`tf.function`) on a
  256x256 float32 batch that is already in host memory, so JPEG decoding and resizing are excluded, while the
  host-to-device copy of the input and the copy of the output back to the host are included. The CPU and GPU
  names, thread counts and TensorFlow version are written to `bench.json`.

- Augmentation probabilities and magnitudes: `AUG_PARAMS` in [`lcseg/augment.py`](lcseg/augment.py).
- `full_nofocal` ablation: the focal term is removed and the other weights are kept (0.3 BCE + 0.4 Dice, total
  weight 0.7). `full_norm` rescales them to sum to one (0.43 BCE + 0.57 Dice).
- The learning-rate schedule monitors the total validation loss (main + weighted auxiliary losses); Figure 4 plots
  the Combo loss of the main output.
- Mixed precision (float16 compute, float32 outputs and losses) is used on GPU for speed (`TRAIN.mixed_precision`).
- Figure 5 shows, for each class, the test image with the median per-image Dice (cancer) or median false-positive
  area (benign). Figure 7 (failure gallery) uses a fixed rule: the `EVAL.n_fig_worst` = 2 images with the lowest
  per-image Dice in each cancer class and the image with the largest false-positive area in each benign class.
  Leaked images are never shown.
- The source grouping reads the original JPEG files with area interpolation; the network inputs and masks use
  bilinear interpolation (Table 3).

## Data

LC25000: A. A. Borkowski et al., "LC25000 lung and colon histopathological image dataset," 2019,
<https://github.com/tampapath/lung_colon_image_set>. The dataset is not redistributed here. The notebook's last
cell writes `release_bundle.zip` (generated masks, group assignments, audit, checkpoints, training logs,
per-image predictions and counts, benchmark protocol, report, and the commit hash). It is attached to the
version-specific release `v1.1` of this repository: <https://github.com/greensandag/lc25000-attention-unet/releases/tag/v1.1>.

## License

MIT (see [LICENSE](LICENSE)).
