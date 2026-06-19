import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
from torch import nn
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
    ensure_directory,
    filter_fold_rows,
    load_or_create_folds,
    resolve_device,
    validate_image_size,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train U-Net or MultiResUNet on CVC-ClinicDB with 5-fold CV.")
    parser.add_argument("--model", choices=["unet", "multiresunet"], required=True)
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--mask_dir", required=True)
    parser.add_argument("--folds_csv", default="outputs/logs/folds.csv")
    parser.add_argument("--overwrite_folds", action="store_true")
    parser.add_argument("--num_folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def run_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="train", leave=False):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
    return total_loss / max(len(loader.dataset), 1)


@torch.no_grad()
def evaluate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    total_dice = 0.0
    total_acc = 0.0
    for batch in tqdm(loader, desc="val", leave=False):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        logits = model(images)
        loss = criterion(logits, masks)
        total_loss += loss.item() * images.size(0)
        total_iou += binary_iou(logits, masks, from_logits=True).item() * images.size(0)
        total_dice += dice_score(logits, masks, from_logits=True).item() * images.size(0)
        total_acc += pixel_accuracy(logits, masks, from_logits=True).item() * images.size(0)

    size = max(len(loader.dataset), 1)
    return {
        "loss": total_loss / size,
        "iou": total_iou / size,
        "dice": total_dice / size,
        "pixel_accuracy": total_acc / size,
    }


def _make_loader_args(args):
    return {
        "batch_size": args.batch_size,
        "num_workers": 0,
    }


def run_training(args):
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

    unique_folds = sorted(int(fold) for fold in folds_df["fold"].unique())
    if len(unique_folds) != args.num_folds:
        raise ValueError(f"Expected {args.num_folds} folds, found {unique_folds}.")

    fold_summaries = []
    checkpoint_paths = []
    train_log_paths = []

    for fold in unique_folds:
        train_rows = filter_fold_rows(folds_df, fold=fold, role="train")
        val_rows = filter_fold_rows(folds_df, fold=fold, role="val")

        train_dataset = CVCClinicDBDataset(
            args.image_dir,
            args.mask_dir,
            records_df=train_rows,
        )
        val_dataset = CVCClinicDBDataset(
            args.image_dir,
            args.mask_dir,
            records_df=val_rows,
        )

        loader_args = _make_loader_args(args)
        train_loader = DataLoader(train_dataset, shuffle=True, **loader_args)
        val_loader = DataLoader(val_dataset, shuffle=False, **loader_args)

        model = build_model(args.model).to(device)
        num_params = count_trainable_parameters(model)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        train_log_path = Path(f"outputs/logs/{args.model}_fold{fold}_train_log.csv")
        checkpoint_path = Path(f"outputs/checkpoints/{args.model}_fold{fold}_best.pth")
        ensure_directory(train_log_path.parent)
        ensure_directory(checkpoint_path.parent)
        train_log_paths.append(str(train_log_path))
        checkpoint_paths.append(str(checkpoint_path))

        best_val_iou = -1.0
        best_epoch = 0
        best_row = None
        log_rows = []

        print(f"=== fold {fold}/{args.num_folds} ===")
        for epoch in range(1, args.epochs + 1):
            train_loss = run_epoch(model, train_loader, criterion, optimizer, device)
            val_metrics = evaluate_epoch(model, val_loader, criterion, device)
            row = {
                "fold": fold,
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "val_iou": val_metrics["iou"],
                "val_dice": val_metrics["dice"],
                "val_pixel_accuracy": val_metrics["pixel_accuracy"],
                "num_trainable_params": num_params,
                "num_train_samples": len(train_dataset),
                "num_val_samples": len(val_dataset),
            }
            log_rows.append(row)
            pd.DataFrame(log_rows).to_csv(train_log_path, index=False)

            if val_metrics["iou"] > best_val_iou:
                best_val_iou = val_metrics["iou"]
                best_epoch = epoch
                best_row = row.copy()
                torch.save(
                    {
                        "model_name": args.model,
                        "fold": fold,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "epoch": epoch,
                        "best_epoch": best_epoch,
                        "best_val_iou": best_val_iou,
                        "config": vars(args),
                        "num_trainable_params": num_params,
                    },
                    checkpoint_path,
                )

            print(
                f"fold={fold} epoch={epoch} train_loss={train_loss:.4f} "
                f"val_iou={val_metrics['iou']:.4f} val_dice={val_metrics['dice']:.4f} "
                f"best_val_iou={best_val_iou:.4f}"
            )

        if best_row is None:
            raise RuntimeError(f"No best row recorded for fold {fold}.")

        fold_summaries.append(
            {
                "fold": fold,
                "best_epoch": best_epoch,
                "best_val_iou": best_row["val_iou"],
                "best_val_dice": best_row["val_dice"],
                "best_val_pixel_accuracy": best_row["val_pixel_accuracy"],
                "best_val_loss": best_row["val_loss"],
                "num_trainable_params": num_params,
                "checkpoint_path": str(checkpoint_path),
                "train_log_path": str(train_log_path),
            }
        )

    fold_summary_df = pd.DataFrame(fold_summaries).sort_values("fold").reset_index(drop=True)
    fold_summary_path = Path(f"outputs/logs/{args.model}_cv_folds.csv")
    fold_summary_df.to_csv(fold_summary_path, index=False)

    aggregate_summary = {
        "model": args.model,
        "num_folds": args.num_folds,
        "mean_best_val_iou": fold_summary_df["best_val_iou"].mean(),
        "mean_best_val_dice": fold_summary_df["best_val_dice"].mean(),
        "mean_best_val_pixel_accuracy": fold_summary_df["best_val_pixel_accuracy"].mean(),
        "mean_best_val_loss": fold_summary_df["best_val_loss"].mean(),
        "num_trainable_params": int(fold_summary_df["num_trainable_params"].iloc[0]),
    }
    aggregate_summary_path = Path(f"outputs/logs/{args.model}_cv_summary.csv")
    pd.DataFrame([aggregate_summary]).to_csv(aggregate_summary_path, index=False)

    result = {
        **aggregate_summary,
        "device": str(device),
        "device_warning": device_warning,
        "folds_csv_path": str(Path(args.folds_csv)),
        "fold_summary_csv_path": str(fold_summary_path),
        "cv_summary_csv_path": str(aggregate_summary_path),
        "checkpoint_paths": checkpoint_paths,
        "train_log_paths": train_log_paths,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
    }
    print(f"folds_csv_path={result['folds_csv_path']}")
    print(f"fold_summary_csv_path={result['fold_summary_csv_path']}")
    print(f"cv_summary_csv_path={result['cv_summary_csv_path']}")
    return result


def main():
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
