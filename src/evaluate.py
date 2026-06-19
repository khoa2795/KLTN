import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.datasets.cvc_dataset import CVCClinicDBDataset
from src.metrics import binary_iou, dice_score, pixel_accuracy
from src.models import build_model
from src.utils import (
    count_trainable_parameters,
    create_overlay,
    ensure_directory,
    filter_fold_rows,
    load_or_create_folds,
    logits_to_probabilities,
    pil_to_image_array,
    probabilities_to_binary_mask,
    resolve_device,
    save_image_array,
    validate_image_size,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate cross-validation checkpoints on held-out folds.")
    parser.add_argument("--model", choices=["unet", "multiresunet"], required=True)
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--mask_dir", required=True)
    parser.add_argument("--folds_csv", default="outputs/logs/folds.csv")
    parser.add_argument("--overwrite_folds", action="store_true")
    parser.add_argument("--num_folds", type=int, default=5)
    parser.add_argument("--checkpoint_dir", default="outputs/checkpoints")
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


@torch.no_grad()
def run_evaluation(args):
    validate_image_size(args.height, args.width)
    folds_df = load_or_create_folds(
        args.image_dir,
        args.mask_dir,
        args.folds_csv,
        overwrite=args.overwrite_folds,
        num_folds=args.num_folds,
    )
    device, device_warning = resolve_device(args.device)
    if device_warning:
        print(device_warning)

    checkpoint_dir = Path(args.checkpoint_dir)
    prediction_root = ensure_directory(Path(f"outputs/predictions/{args.model}"))

    per_image_rows = []
    per_fold_rows = []
    unique_folds = sorted(int(fold) for fold in folds_df["fold"].unique())

    for fold in unique_folds:
        checkpoint_path = checkpoint_dir / f"{args.model}_fold{fold}_best.pth"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        dataset = CVCClinicDBDataset(
            args.image_dir,
            args.mask_dir,
            records_df=filter_fold_rows(folds_df, fold=fold, role="val"),
        )
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

        model = build_model(args.model)
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(device)
        model.eval()
        num_params = checkpoint.get("num_trainable_params", count_trainable_parameters(model))

        fold_metrics = []
        for batch in tqdm(loader, desc=f"fold {fold}"):
            image = batch["image"].to(device)
            mask = batch["mask"].to(device)
            filename = batch["filename"][0]

            start = time.perf_counter()
            logits = model(image)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

            probs = logits_to_probabilities(logits, from_logits=True)
            pred_mask = probabilities_to_binary_mask(probs, threshold=0.5)
            iou = binary_iou(probs, mask, from_logits=False).item()
            dice = dice_score(probs, mask, from_logits=False).item()
            acc = pixel_accuracy(probs, mask, from_logits=False).item()
            row = {
                "fold": fold,
                "filename": filename,
                "iou": iou,
                "dice": dice,
                "pixel_accuracy": acc,
                "inference_time_sec": elapsed,
            }
            per_image_rows.append(row)
            fold_metrics.append(row)

            sample_dir = ensure_directory(prediction_root / f"fold_{fold}" / Path(filename).stem)
            image_array = pil_to_image_array(batch["image_path"][0])
            gt_mask_array = batch["mask"][0, 0].cpu().numpy().astype("uint8")
            pred_mask_array = pred_mask[0, 0].cpu().numpy().astype("uint8")
            overlay_array = create_overlay(image_array, pred_mask_array)

            save_image_array(sample_dir / "original.png", image_array)
            save_image_array(sample_dir / "ground_truth.png", gt_mask_array * 255)
            save_image_array(sample_dir / "prediction.png", pred_mask_array * 255)
            save_image_array(sample_dir / "overlay.png", overlay_array)

        fold_df = pd.DataFrame(fold_metrics)
        per_fold_rows.append(
            {
                "fold": fold,
                "checkpoint_path": str(checkpoint_path),
                "mean_iou": fold_df["iou"].mean(),
                "mean_dice": fold_df["dice"].mean(),
                "mean_pixel_accuracy": fold_df["pixel_accuracy"].mean(),
                "mean_inference_time_sec": fold_df["inference_time_sec"].mean(),
                "num_trainable_params": num_params,
                "num_samples": len(fold_df),
            }
        )

    per_image_df = pd.DataFrame(per_image_rows)
    per_fold_df = pd.DataFrame(per_fold_rows).sort_values("fold").reset_index(drop=True)
    metrics_csv_path = Path(f"outputs/logs/{args.model}_cv_metrics.csv")
    predictions_csv_path = Path(f"outputs/logs/{args.model}_cv_predictions.csv")
    fold_metrics_csv_path = Path(f"outputs/logs/{args.model}_cv_fold_metrics.csv")

    summary = {
        "model": args.model,
        "num_folds": args.num_folds,
        "mean_iou": per_image_df["iou"].mean(),
        "mean_dice": per_image_df["dice"].mean(),
        "mean_pixel_accuracy": per_image_df["pixel_accuracy"].mean(),
        "mean_inference_time_sec": per_image_df["inference_time_sec"].mean(),
        "num_trainable_params": int(per_fold_df["num_trainable_params"].iloc[0]),
        "num_samples": len(per_image_df),
    }
    pd.DataFrame([summary]).to_csv(metrics_csv_path, index=False)
    per_image_df.to_csv(predictions_csv_path, index=False)
    per_fold_df.to_csv(fold_metrics_csv_path, index=False)
    print(pd.DataFrame([summary]).to_string(index=False))
    result = {
        **summary,
        "device": str(device),
        "device_warning": device_warning,
        "metrics_csv_path": str(metrics_csv_path),
        "predictions_csv_path": str(predictions_csv_path),
        "fold_metrics_csv_path": str(fold_metrics_csv_path),
        "prediction_root": str(prediction_root),
        "folds_csv_path": str(Path(args.folds_csv)),
    }
    print(f"folds_csv_path={result['folds_csv_path']}")
    print(f"metrics_csv_path={result['metrics_csv_path']}")
    print(f"predictions_csv_path={result['predictions_csv_path']}")
    print(f"fold_metrics_csv_path={result['fold_metrics_csv_path']}")
    return result


@torch.no_grad()
def main():
    args = parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
