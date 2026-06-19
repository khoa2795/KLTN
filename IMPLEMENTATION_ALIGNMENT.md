# Implementation Alignment With Paper and Reference

This note summarizes what the current project implements in a way that is close to the MultiResUNet paper `1902.04049v1` and the official reference repository under `references/original_multiresunet/`, and what has been intentionally changed or tuned for this standalone PyTorch reproduction.

## Reference Sources

Primary paper:
- `1902.04049v1`

Architecture reference used in this repo:
- `references/original_multiresunet/pytorch/MultiResUNet.py`

Scope of this note:
- focus on architecture, preprocessing, training setup, and reproduction decisions
- not a claim of exact metric parity with the paper

## What Is Implemented Similar to the Paper / Reference

### 1. MultiResUNet block structure

The current implementation in [src/models/blocks.py](/home/khoa/KLTN/src/models/blocks.py) follows the reference design closely:
- `alpha = 1.67`
- `W = alpha * U`
- channel split uses:
  - `f1 = floor(W * 0.167)`
  - `f2 = floor(W * 0.333)`
  - `f3 = floor(W * 0.5)`
- shortcut uses `1x1 conv + BatchNorm`
- main path uses chained `3x3` convolutions
- outputs of the three stages are concatenated
- residual add is applied
- BatchNorm and ReLU are applied after the residual merge

Expected output channels are preserved:
- `U=32 -> 51`
- `U=64 -> 105`
- `U=128 -> 212`
- `U=256 -> 426`
- `U=512 -> 853`

### 2. ResPath structure

The current `Respath` implementation also mirrors the reference shape:
- each step has a `1x1` shortcut branch
- each step has a `3x3` main branch
- first step uses incoming channels
- later steps use `out_channels`
- path lengths are:
  - `4` for stage 1
  - `3` for stage 2
  - `2` for stage 3
  - `1` for stage 4

### 3. Encoder / decoder wiring

The current [src/models/multiresunet.py](/home/khoa/KLTN/src/models/multiresunet.py) keeps the same high-level flow as the reference:
- 5 encoder stages
- 4 ResPaths on skip connections
- `ConvTranspose2d` decoder upsampling
- concatenation with corresponding skip features
- MultiRes block after each decoder concat

The decoder channel flow is explicitly checked:
- `853 -> upsample to 256 -> concat with 256 -> MultiResBlock(U=256) -> 426`
- `426 -> upsample to 128 -> concat with 128 -> MultiResBlock(U=128) -> 212`
- `212 -> upsample to 64 -> concat with 64 -> MultiResBlock(U=64) -> 105`
- `105 -> upsample to 32 -> concat with 32 -> MultiResBlock(U=32) -> 51`

### 4. Input preprocessing

The current preprocessing in [src/utils.py](/home/khoa/KLTN/src/utils.py) is aligned with the intended reproduction setup:
- input resize is fixed to `(width, height) = (256, 192)`
- image is converted to RGB
- image is normalized by division with `255`
- mask is converted to grayscale
- mask uses nearest-neighbor resize
- mask is binarized using `mask > 0`

The dataset loader in [src/datasets/cvc_dataset.py](/home/khoa/KLTN/src/datasets/cvc_dataset.py) consistently returns:
- image shape `[3, 192, 256]`
- mask shape `[1, 192, 256]`

### 5. Training metric emphasis

Training and checkpoint selection follow the project reproduction target:
- binary segmentation task
- main validation selection metric is IoU / Jaccard
- Dice and Pixel Accuracy are also logged
- best checkpoint is selected by `val_iou`

### 6. Epoch budget

The repo keeps `150` epochs as the default training budget, which matches the paper's training horizon.

## Intentional Project Adaptations

These are not mistakes. They are deliberate project decisions to make the reproduction practical and consistent in this PyTorch repo.

### 1. Binary output channel is adapted for this project

The reference PyTorch file ends with:
- `num_classes + 1` output channels

This repo adapts the final layer for binary segmentation and returns:
- `1` output channel of logits

Reason:
- this project is binary foreground/background segmentation
- downstream loss, thresholding, evaluation, prediction, and Streamlit are all designed around a single binary mask

### 2. `BCEWithLogitsLoss` instead of explicit sigmoid in training

Training uses:
- `torch.nn.BCEWithLogitsLoss`

This is numerically more stable than applying sigmoid manually before BCE, while remaining equivalent in training logic.

Sigmoid is applied explicitly only when converting logits to probabilities for:
- validation metrics
- evaluation
- prediction
- Streamlit display

### 3. Persisted 5-fold assignment

The paper used:
- `5-fold cross validation`

This repo now also uses:
- persisted `5-fold` assignment
- saved at [outputs/logs/folds.csv](/home/khoa/KLTN/outputs/logs/folds.csv)
- training on 4 folds and validating on the held-out fold in each run

This removes the biggest earlier protocol difference from the paper.

### 4. U-Net baseline is intentionally simpler

The baseline in [src/models/unet.py](/home/khoa/KLTN/src/models/unet.py) uses:
- `Conv2d + ReLU`
- no BatchNorm

Reason:
- keep the U-Net baseline closer to a plain original-style U-Net
- make the comparison against MultiResUNet easier to interpret

### 5. Standalone PyTorch implementation

The repo does not import code from the reference repository.

Instead, it:
- reimplements the architecture under `src/`
- uses the reference only to verify architecture details

Reason:
- keep the project self-contained
- allow notebook, app, train, evaluate, and predict to share one clean internal codebase

### 6. Shared preprocessing and model factory

This repo centralizes reusable logic:
- preprocessing helpers in [src/utils.py](/home/khoa/KLTN/src/utils.py)
- model construction in [src/models/__init__.py](/home/khoa/KLTN/src/models/__init__.py)

Reason:
- avoid drift between train, evaluate, predict, notebook, and app
- make the pipeline easier to maintain

This is an engineering improvement, not something described by the paper.

### 7. Notebook-first workflow

The repo includes:
- [multiresunet_workflow.ipynb](/home/khoa/KLTN/multiresunet_workflow.ipynb)

Reason:
- easier inspection of samples, logs, metrics, and outputs
- simpler user workflow than raw CLI only

This is also a project usability decision, not a paper requirement.

## Remaining Differences From the Original Paper Protocol

The following differences still matter when comparing final numbers against the paper:

### 1. Training controls are more practical than paper-pure

This repo includes practical controls such as:
- persisted fold reuse
- `--overwrite_folds`
- notebook workflow
- device fallback
- parameter counting

These improve reproducibility and usability, but they are not part of a strict paper reproduction protocol.

### 2. Dataset path and file format decisions are environment-driven

The current project prioritizes the existing local PNG dataset:
- `/home/khoa/KLTN/Dataset/PNG/Original`
- `/home/khoa/KLTN/Dataset/PNG/Ground Truth`

This is a practical local-data decision rather than a paper-specific requirement.

### 3. Current repo is still a partial reproduction

At this stage, the strongest claim supported by the implementation is:
- the core architecture and training pipeline have been reimplemented in a reference-aligned way

It is not yet a strict end-to-end paper reproduction in the methodological sense because:
- engineering conveniences have been added
- final metric parity with the paper is not guaranteed

## Summary

What is close to the paper / reference:
- MultiResBlock channel math
- ResPath structure
- encoder / decoder wiring
- transpose-conv upsampling
- BatchNorm usage inside MultiResUNet blocks
- image and mask preprocessing shape rules
- 150-epoch default training budget

What is intentionally adapted or tuned:
- binary single-logit output
- `BCEWithLogitsLoss`
- notebook-first workflow
- shared preprocessing and model factory
- standalone PyTorch reimplementation under `src/`

Use this project as:
- a practical, inspectable, reference-aligned PyTorch reproduction

Do not describe it as:
- an exact protocol-level reproduction of every detail from the paper
