# MultiResUNet CVC-ClinicDB Reproduction

Standalone PyTorch reproduction project for binary polyp segmentation on CVC-ClinicDB, aligned with paper `1902.04049v1`. A local checked copy exists at `1902.04049v1.docx`; if that file is absent, the project still refers to the canonical paper identifier `1902.04049v1`.

This project treats the task as binary semantic segmentation:
- `0 = background`
- `1 = polyp`

It is not disease classification.

Detailed alignment note:
- see [IMPLEMENTATION_ALIGNMENT.md](/home/khoa/KLTN/IMPLEMENTATION_ALIGNMENT.md) for a direct summary of what is close to the paper/reference and what is intentionally adapted in this repo

## Current Status

The current repo is organized around a train-first reproduction workflow:
- the training core under `src/` has been reimplemented to follow `references/original_multiresunet/pytorch/MultiResUNet.py` as closely as practical while remaining standalone
- reproduction currently prioritizes fresh training logs and checkpoints
- evaluation, prediction, and the Streamlit app remain available, but they are secondary to the training reproduction pass
- existing old artifacts under `outputs/` should be treated as stale unless they were generated after the latest reimplementation pass

## Reproduction Scope

This implementation now follows the paper protocol more closely:
- uses persisted `5-fold cross validation`
- defaults to `150` epochs
- keeps notebook-first workflow and shared utilities as engineering conveniences

The original paper used:
- `5-fold cross validation`
- `150 epochs`
- resize to `256x192`
- pixel normalization by division with `255`
- sigmoid threshold `0.5`
- binary cross-entropy training objective
- Jaccard/IoU as the main metric

For numerical stability, this PyTorch implementation uses `BCEWithLogitsLoss` with raw logits during training. This is equivalent to sigmoid + BCE for the binary objective, and sigmoid is only applied explicitly for metrics, evaluation, prediction, and visualization.

## Dataset

Recommended dataset paths:
- `/home/khoa/KLTN/Dataset/PNG/Original`
- `/home/khoa/KLTN/Dataset/PNG/Ground Truth`

The current PNG masks are RGB images with equivalent channels. Preprocessing converts them to single-channel masks, resizes with nearest interpolation, and binarizes them with `mask > 0`.

`TIF` support is not the default v1 path.

## Project Structure

```text
src/
  datasets/
  models/
outputs/
  checkpoints/
  logs/
  predictions/
references/
  original_multiresunet/
scripts/
app.py
multiresunet_workflow.ipynb
requirements.txt
README.md
```

## Reference Repository

Official architecture reference:
- `https://github.com/nibtehaz/MultiResUNet`

If cloned locally, it lives under:
- `references/original_multiresunet/`

Rules followed here:
- the reference repository is not modified
- the main project does not import or depend on its files
- it is used only to verify `MultiResBlock`, `ResPath`, and `MultiResUNet` architecture details
- the main training code remains under `src/`

If the reference repo differs from this implementation spec, this spec takes precedence. No major architecture mismatch is intentionally introduced, except:
- U-Net baseline here intentionally omits BatchNorm to stay close to the original U-Net baseline
- MultiResUNet uses BatchNorm in its blocks as described in the paper

## Install

```bash
pip install -r requirements.txt
```

Installed notebook dependencies:
- `jupyter`
- `ipykernel`

## Source vs Notebook

- `src/` contains the reusable project code: dataset loading, preprocessing, metrics, model definitions, training, evaluation, and prediction entrypoints
- `multiresunet_workflow.ipynb` is the user-facing workflow notebook; it imports code from `src/` and calls `run_training(args)`, `run_evaluation(args)`, and `run_prediction(args)` instead of duplicating logic
- opening the notebook does not automatically start training
- training starts only when you manually run the training cells

## Prepare Manifest

```bash
python src/prepare_dataset.py \
  --image_dir /home/khoa/KLTN/Dataset/PNG/Original \
  --mask_dir /home/khoa/KLTN/Dataset/PNG/Ground\ Truth \
  --output_csv outputs/logs/manifest.csv
```

This verifies one-to-one filename matching and writes:
- `outputs/logs/manifest.csv`

## Train

Recommended default batch sizes:
- U-Net: `8`
- MultiResUNet: `4`

If CUDA OOM occurs:
- retry U-Net with `--batch_size 4`
- retry MultiResUNet with `--batch_size 2`

The persisted fold behavior is:
- default fold file: `outputs/logs/folds.csv`
- uses `5` folds by default
- reuse existing fold assignments by default
- only regenerate when `--overwrite_folds` is passed
- do not silently reshuffle an existing fold assignment

U-Net:

```bash
python src/train.py \
  --model unet \
  --image_dir /home/khoa/KLTN/Dataset/PNG/Original \
  --mask_dir /home/khoa/KLTN/Dataset/PNG/Ground\ Truth \
  --folds_csv outputs/logs/folds.csv \
  --num_folds 5 \
  --epochs 150 \
  --batch_size 8 \
  --lr 1e-4 \
  --height 192 \
  --width 256 \
  --device cuda
```

MultiResUNet:

```bash
python src/train.py \
  --model multiresunet \
  --image_dir /home/khoa/KLTN/Dataset/PNG/Original \
  --mask_dir /home/khoa/KLTN/Dataset/PNG/Ground\ Truth \
  --folds_csv outputs/logs/folds.csv \
  --num_folds 5 \
  --epochs 150 \
  --batch_size 4 \
  --lr 1e-4 \
  --height 192 \
  --width 256 \
  --device cuda
```

To explicitly regenerate the persisted fold assignment:

```bash
python src/train.py \
  --model unet \
  --image_dir /home/khoa/KLTN/Dataset/PNG/Original \
  --mask_dir /home/khoa/KLTN/Dataset/PNG/Ground\ Truth \
  --folds_csv outputs/logs/folds.csv \
  --overwrite_folds
```

Notebook-first workflow:

```bash
jupyter notebook multiresunet_workflow.ipynb
```

The notebook:
- adds `PROJECT_ROOT` to `sys.path`
- shows dataset summary and sample visualizations
- prints parameter counts and output shapes for both models
- lets you run training manually
- prints fold and metrics artifact paths after each run
- uses `150` epochs for training runs from the notebook
- uses `5` folds by default

## Evaluate

```bash
python src/evaluate.py \
  --model multiresunet \
  --image_dir /home/khoa/KLTN/Dataset/PNG/Original \
  --mask_dir /home/khoa/KLTN/Dataset/PNG/Ground\ Truth \
  --folds_csv outputs/logs/folds.csv \
  --num_folds 5 \
  --checkpoint_dir outputs/checkpoints \
  --height 192 \
  --width 256 \
  --device cpu
```

Outputs:
- `outputs/logs/unet_cv_metrics.csv`
- `outputs/logs/multiresunet_cv_metrics.csv`
- `outputs/logs/unet_cv_fold_metrics.csv`
- `outputs/logs/multiresunet_cv_fold_metrics.csv`
- `outputs/predictions/unet/`
- `outputs/predictions/multiresunet/`

## Predict

Predict only:

```bash
python src/predict.py \
  --model multiresunet \
  --checkpoint outputs/checkpoints/multiresunet_fold1_best.pth \
  --image_path /home/khoa/KLTN/Dataset/PNG/Original/1.png \
  --output_dir outputs/predictions/single
```

Predict and evaluate:

```bash
python src/predict.py \
  --model multiresunet \
  --checkpoint outputs/checkpoints/multiresunet_fold1_best.pth \
  --image_path /home/khoa/KLTN/Dataset/PNG/Original/1.png \
  --mask_path /home/khoa/KLTN/Dataset/PNG/Ground\ Truth/1.png \
  --output_dir outputs/predictions/single_eval
```

## Streamlit App

```bash
streamlit run app.py
```

Modes:
- Predict only: upload image, show original image, predicted mask, and overlay
- Evaluate single image: upload image and ground-truth mask, then show IoU, Dice, and Pixel Accuracy

## Implementation Notes

- All resize calls use `(width, height) = (256, 192)`
- All tensors use `[C, height, width] = [C, 192, 256]`
- Images are resized with bilinear interpolation and normalized by division with `255`
- Masks are converted to grayscale, resized with nearest interpolation, and binarized to foreground/background with `mask > 0`
- U-Net baseline uses `Conv2d + ReLU` without BatchNorm
- MultiResUNet uses MultiRes blocks and ResPaths with BatchNorm
- `MultiResBlock` output channels follow `51, 105, 212, 426, 853`
- Decoder channel assertions are enforced in `src/models/multiresunet.py`
- If CUDA is requested but unavailable, the scripts and app fall back to CPU with a warning
- Metric helpers require explicit `from_logits=True/False`
- Trainable parameter counts are saved in checkpoints and logged in CSV outputs

## Training Artifacts

Main training artifacts:
- `outputs/logs/folds.csv`
- `outputs/checkpoints/unet_fold1_best.pth` ... `outputs/checkpoints/unet_fold5_best.pth`
- `outputs/checkpoints/multiresunet_fold1_best.pth` ... `outputs/checkpoints/multiresunet_fold5_best.pth`
- `outputs/logs/unet_fold1_train_log.csv` ... `outputs/logs/unet_fold5_train_log.csv`
- `outputs/logs/multiresunet_fold1_train_log.csv` ... `outputs/logs/multiresunet_fold5_train_log.csv`
- `outputs/logs/unet_cv_folds.csv`
- `outputs/logs/multiresunet_cv_folds.csv`
- `outputs/logs/unet_cv_summary.csv`
- `outputs/logs/multiresunet_cv_summary.csv`

Optional run logs:
- `outputs/logs/unet_train_full.out`
- `outputs/logs/multiresunet_train_full.out`

How to read the metrics:
- `train_loss`: optimization signal on the training subset of a fold
- `val_loss`: loss on the held-out fold
- `val_iou`: main selection metric; best checkpoint is chosen by this value within each fold
- `val_dice`: overlap metric complementary to IoU
- `val_pixel_accuracy`: can look artificially high when background dominates, so it should not be treated as the main metric for this dataset

## Final Comparison Table

Fill this after training and evaluation:

```text
Model         | IoU/Jaccard | Dice | Pixel Accuracy | Params | Inference time
U-Net         | ...         | ...  | ...            | ...    | ...
MultiResUNet  | ...         | ...  | ...            | ...    | ...
```
