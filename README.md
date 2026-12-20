# Pavement crack segmentation on CRACK500

Pixel-level binary segmentation of cracks in asphalt photos (crack vs. background)
with U-Net-style models from `segmentation_models_pytorch`.

## Data

CRACK500 (Yang et al., 2019) is not included in this repository. Download it from
<https://github.com/fyangneil/pavement-crack-detection> and extract it.

We use the standard cropped split listed in `train.txt` / `val.txt` / `test.txt`:
1896 / 348 / 1124 image–mask pairs, mostly 640×360 pixels. About 6 % of pixels are cracks.

```bash
python scripts/prepare_data.py <path/to/extracted/CRACK500>   # -> data/CRACK500 + data/crack500_crops.zip
python scripts/check_alignment.py                              # -> figures/alignment_check.png
```

**EXIF note.** About 70 % of the full-size photos carry an EXIF orientation tag,
but the masks match the raw (unrotated) pixels. Loaders that apply the tag
(e.g. `cv2.imread`, most image viewers) rotate the image but not the mask.
The crops used here have no EXIF tags, and all images are read with PIL.

## Training

```bash
pip install -r requirements.txt
python -m src.train --config configs/baseline.yaml
python -m src.train --config configs/baseline.yaml --set loss=dice seed=1
```

On Google Colab, use `notebooks/colab_train.ipynb`.

Each run writes `runs/<name>/config.yaml`, `history.csv` (per epoch) and `best.pt`,
and appends one row to `results/results.csv`.

## Evaluation and figures

```bash
python scripts/evaluate.py runs/<name>          # test metrics + figures/<name>_predictions.png
python scripts/plot_history.py runs/*/          # figures/training_curves.png
```

**Data leakage note.** Six CRACK500 photos occur in both the test split and the
train or val split. They are stored as rotated copies under the same file name, so 37 of the 1124 test
crops are not truly unseen. `evaluate.py` reports metrics on the official test
split and on the split without those crops.

## Method summary

- **Training input:** random 320×320 patches with 90° rotations, flips and brightness/contrast jitter.
- **Evaluation input:** full crops, reflect-padded to a multiple of 32.
- **Optimisation:** AdamW (lr 3e-4, weight decay 1e-4), cosine schedule, 40 epochs, batch size 8, mixed precision on GPU.
- **Model selection:** the epoch with the best validation ODS F1 is kept. Its threshold is then reused on the test set.
- **Metrics (crack class, pixel level, no distance tolerance):** precision, recall, F1, IoU, ODS and OIS.

## Layout

```
configs/    experiment configs (YAML)
src/        dataset, model, losses, metrics, training loop
scripts/    data preparation and visual checks
notebooks/  Colab notebook
results/    results.csv (one row per run)
figures/    figures for the report
```
