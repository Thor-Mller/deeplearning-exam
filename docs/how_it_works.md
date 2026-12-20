# How the code works

This guide walks through the pipeline from raw download to results table, one
file at a time. It is a companion to the [README](../README.md).

```
prepare_data.py ──> data/CRACK500 ──> dataset.py ──> model.py ──> losses.py
                                                          │
                                   results.csv <── train.py <── metrics.py
```

## 1. Data preparation: `scripts/prepare_data.py`

The original CRACK500 download (about 1.6 GB) contains full-size photos, cropped
patches and FPHBN's predictions. We use only the **cropped split** listed in
`train.txt`, `val.txt` and `test.txt`, because that is the split most papers report on.

| Split | Image/mask pairs | Typical size |
|---|---|---|
| train | 1896 | 640×360 |
| val   | 348  | 640×360 |
| test  | 1124 | 640×360 |

Mostly 640×360. A few crops are 360×640 or 648×484.

The script copies these files to `data/CRACK500/` and zips them to
`data/crack500_crops.zip`, which is about 200 MB and small enough to upload to Google Drive.
It also removes a quirk of the download, where every folder is nested twice
(`traincrop/traincrop/...`) while the list files expect one level.

```bash
python scripts/prepare_data.py <path/to/extracted/CRACK500>
```

### Checking alignment: `scripts/check_alignment.py`

This script draws the mask in red on top of 4 random images per split and saves
the result to `figures/alignment_check.png`. Its purpose is to confirm by eye that the masks line up
with the cracks. The figure can double as the dataset figure in the report.

**Why this matters:** about 70% of the *full-size* photos carry an EXIF
orientation tag from the phone camera, while the masks match the raw,
unrotated pixels. Loaders that obey the tag, such as `cv2.imread` and most image
viewers, rotate the image but not the mask. The crops have no EXIF tags. All code
reads images with PIL, so image and mask are always loaded the same way.

Inspecting the figure also shows that the annotations are **coarse**: many masks
are wider than the visible crack. This puts an upper limit on achievable IoU
and is worth discussing in the report.

## 2. Loading data: `src/dataset.py`

`Crack500(root, split, train=...)` is a PyTorch `Dataset`. For each index it
returns `(image, mask, name)`.

1. **`read_pairs`** reads `<split>.txt` and returns a list of
   `(image_path, mask_path)` pairs.
2. **`load_pair`** opens the image as RGB and the mask as grayscale. The mask is
   turned into 0/1 with `mask > 127`, because mask pixels are 0 or 255.
3. **Training mode** (`train=True`) calls `augment`:
   - a random **320×320 patch**. The model sees a different part of each image every epoch, which
     acts as extra data with only 1896 images and fits more patches in GPU memory.
   - a random **90° rotation** and a random **horizontal flip**. Cracks have no
     preferred direction, so a rotated crack is still a realistic crack.
   - **brightness/contrast jitter** to mimic shadows and different lighting.

   Image and mask always get the *same* crop, rotation and flip. Only the image
   gets the colour change.
4. **Evaluation mode** (`train=False`) uses the whole crop. U-Net halves the
   resolution 5 times, so height and width must be divisible by 32 (2⁵).
   `pad_to_multiple` mirrors the image at the bottom and right edges (360 → 384).
   The mask is *not* padded. The training script cuts the prediction back to the
   mask's size, so padded pixels are never scored.
5. **Normalisation:** pixel values are scaled to 0–1, then normalised with the
   ImageNet mean and standard deviation, because the encoder was pretrained on ImageNet.
   The image is returned as a `(3, H, W)` tensor and the mask as `(1, H, W)`.

## 3. Model: `src/model.py`

`build_model(cfg)` creates a network from `segmentation_models_pytorch`:

- **Architecture** (`arch`): `unet` (default), `unetplusplus`, `fpn` or `deeplabv3plus`.
- **Encoder** (`encoder`): the backbone that extracts features, for example `resnet34` or
  `efficientnet-b0`.
- **Pretrained weights** (`encoder_weights`): `imagenet` uses an encoder already trained
  on ImageNet. `null` starts from random weights.

A U-Net has an *encoder* that shrinks the image step by step while learning
what is in it. Its *decoder* enlarges the result back to full resolution.
*Skip connections* copy fine details from the encoder to the decoder at each level,
which is important for structures only a few pixels wide, such as cracks.

The model has **one output channel**: a logit per pixel. Applying `sigmoid` to it
gives the probability that the pixel is a crack.

## 4. Loss functions: `src/losses.py`

Only about **6%** of pixels are cracks. A model that predicts "background"
everywhere is 94% accurate on a per-pixel basis while being useless. The loss
function decides how much the rare crack pixels count.

| Name | What it does | Expected effect |
|---|---|---|
| `bce` | Binary cross-entropy: the average error over all pixels. | Dominated by background pixels. Tends toward high precision and low recall. This is the baseline. |
| `dice` | `1 − Dice`, where Dice measures the overlap between predicted and true crack area. | Background pixels barely count, so it targets the F1 metric directly. |
| `bce_dice` | `bce + dice` | Stable gradients from BCE plus the overlap focus of Dice. A common practical choice. |
| `focal` | BCE multiplied by `(1 − p_t)^γ`, with γ = 2. | Pixels the model already gets right (mostly easy background) are down-weighted. |

Dice is computed over the whole batch rather than per patch. Some random patches
contain no crack at all, and a per-patch Dice would be unstable for those.

## 5. Metrics: `src/metrics.py`

`CrackMetrics` collects counts over the whole dataset. For each image it compares
the predicted probabilities with the mask at **19 thresholds** (0.05, 0.10, …, 0.95)
and counts, per threshold:

- **TP:** crack pixels predicted as crack
- **FP:** background pixels predicted as crack
- **FN:** crack pixels predicted as background

From these counts, `compute(threshold)` returns:

| Metric | Formula / meaning |
|---|---|
| precision | TP / (TP + FP): of the predicted crack pixels, the share that are real |
| recall | TP / (TP + FN): of the real crack pixels, the share that were found |
| F1 (= Dice) | 2TP / (2TP + FP + FN): the balance of precision and recall |
| IoU | TP / (TP + FP + FN): overlap divided by union |
| ODS | the best F1 when **one** threshold is used for the whole dataset |
| OIS | the average of each image's best F1, with each image using its own threshold |

ODS and OIS are the standard metrics in crack-detection papers.

**Caveat for comparisons:** many papers count a predicted pixel as correct if it lies within
about 2 pixels of a true crack pixel. These metrics use **0 px tolerance**, so they are
stricter and will be lower than published numbers. State this in the report.

## 6. Training: `src/train.py`

```bash
python -m src.train --config configs/baseline.yaml
python -m src.train --config configs/baseline.yaml --set loss=dice seed=1
```

Step by step:

1. **Config:** `load_config` reads the YAML file and applies `--set key=value`
   overrides. If `name` is `null`, a run name is generated, for example
   `unet_resnet34_pre_bce_s0`.
2. **Seeds:** `set_seed` fixes the random seeds of Python, NumPy and PyTorch.
   `seed_worker` gives each data-loading worker its own reproducible seed. Results on a GPU can
   still differ very slightly between runs, so use several seeds and report the mean ± std.
3. **Data loaders:**
   - training: shuffled batches of 8 patches
   - validation and test: one image at a time, because 640×360 and 360×640 images can't be
     stacked into one batch
4. **Optimiser:** AdamW with learning rate 3e-4, lowered smoothly towards 0 by a cosine
   schedule over the 40 epochs. On a GPU, mixed precision (`autocast` and `GradScaler`)
   roughly halves memory use and speeds up training.
5. **Each epoch:**
   1. `train_one_epoch` runs forward pass → loss → backward pass → optimiser step.
   2. `evaluate` predicts the full validation crops, removes the padding and updates `CrackMetrics`.
   3. One row is appended to `runs/<name>/history.csv`. These rows give the training curves for the report.
   4. If validation ODS improved, the weights are saved to `runs/<name>/best.pt`.
6. **Test (once, at the end):** the best weights are loaded and the test set is scored at the
   **threshold that was best on validation**. No choice is made on the test set, which
   keeps the test result honest. Test ODS and OIS are also reported, for comparison with
   papers that report them.
7. **Results:** one row is appended to `results/results.csv`, holding the config, best epoch,
   all test metrics and training time. Each run is one row, so this file becomes
   the results table.

### Output of one run

```
runs/<name>/config.yaml   exact settings used (reproducibility)
runs/<name>/history.csv   per-epoch loss and validation metrics (training curves)
runs/<name>/best.pt       best weights (not committed to git)
results/results.csv       one summary row per run
```

## 7. Configuration: `configs/baseline.yaml`

| Key | Default | Meaning |
|---|---|---|
| `data_root` | `data/CRACK500` | output of `prepare_data.py` |
| `arch` / `encoder` / `encoder_weights` | `unet` / `resnet34` / `imagenet` | the model |
| `loss` | `bce` | `bce`, `dice`, `bce_dice` or `focal` |
| `epochs` | 40 | number of passes over the training set |
| `batch_size` | 8 | patches per training step |
| `crop_size` | 320 | training patch size |
| `lr` / `weight_decay` | 3e-4 / 1e-4 | AdamW settings |
| `seed` | 0 | random seed |

New experiments don't need new code. Either change a value with `--set`, or copy the
YAML file and edit it.

## 8. Running on Google Colab: `notebooks/colab_train.ipynb`

1. Upload `data/crack500_crops.zip` to `MyDrive/crack500/` in Google Drive.
2. Open the notebook in Colab and choose *Runtime → Change runtime type → T4 GPU*.
3. Set `REPO_URL` to the GitHub repository's URL.
4. Run the cells. They mount Drive, clone the repo, unzip the data, train the
   baseline and then loop over the other losses.

Checkpoints and `results.csv` are written to Drive, so they survive if Colab
disconnects. One run is expected to take roughly 20–30 minutes on a T4. This is
an estimate; check `train_minutes` in `results.csv` for the actual time.

## 9. Planned experiments

| Experiment | Command |
|---|---|
| Loss comparison | `--set loss=dice`, `bce_dice`, `focal` |
| Pretrained vs. from scratch | `--set encoder_weights=null` |
| Encoder comparison | `--set encoder=efficientnet-b0` |
| Variance across seeds | `--set seed=1`, `seed=2` |
