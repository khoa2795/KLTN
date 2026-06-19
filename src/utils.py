import csv
import random
import warnings
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image


IMAGE_WIDTH = 256
IMAGE_HEIGHT = 192
DEFAULT_SEED = 42


def ensure_directory(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def validate_image_size(height: int, width: int) -> None:
    if (width, height) != (IMAGE_WIDTH, IMAGE_HEIGHT):
        raise ValueError(
            f"This project fixes resize to (width, height)=({IMAGE_WIDTH}, {IMAGE_HEIGHT}). "
            f"Received width={width}, height={height}."
        )


def load_pil_image(image_source) -> Image.Image:
    if isinstance(image_source, Image.Image):
        return image_source.copy()
    if hasattr(image_source, "read"):
        return Image.open(image_source)
    return Image.open(str(image_source))


def load_rgb_image(image_source) -> Image.Image:
    return load_pil_image(image_source).convert("RGB")


def load_grayscale_mask(mask_source) -> Image.Image:
    return load_pil_image(mask_source).convert("L")


def resize_rgb_image(image: Image.Image) -> Image.Image:
    return image.resize((IMAGE_WIDTH, IMAGE_HEIGHT), Image.BILINEAR)


def resize_mask_image(mask: Image.Image) -> Image.Image:
    return mask.resize((IMAGE_WIDTH, IMAGE_HEIGHT), Image.NEAREST)


def pil_to_image_array(image_source) -> np.ndarray:
    image = resize_rgb_image(load_rgb_image(image_source))
    return np.asarray(image, dtype=np.uint8)


def preprocess_image(image_source) -> torch.Tensor:
    image = pil_to_image_array(image_source).astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.transpose(image, (2, 0, 1)))
    return tensor


def mask_to_binary_array(mask_source) -> np.ndarray:
    mask = resize_mask_image(load_grayscale_mask(mask_source))
    mask_array = np.asarray(mask, dtype=np.uint8)
    return (mask_array > 0).astype(np.uint8)


def preprocess_mask(mask_source) -> torch.Tensor:
    mask = mask_to_binary_array(mask_source).astype(np.float32)
    return torch.from_numpy(mask[None, :, :])


def logits_to_probabilities(prediction: torch.Tensor, from_logits: bool = True) -> torch.Tensor:
    return torch.sigmoid(prediction) if from_logits else prediction


def probabilities_to_binary_mask(probabilities: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    return (probabilities > threshold).to(torch.uint8)


def tensor_to_binary_mask(
    prediction: torch.Tensor, threshold: float = 0.5, from_logits: bool = True
) -> torch.Tensor:
    probabilities = logits_to_probabilities(prediction, from_logits=from_logits)
    return probabilities_to_binary_mask(probabilities, threshold=threshold)


def create_overlay(image_array: np.ndarray, mask_array: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    if image_array.shape[:2] != mask_array.shape[:2]:
        raise ValueError("Image and mask spatial sizes must match for overlay creation.")
    overlay = image_array.astype(np.float32).copy()
    red = np.zeros_like(overlay)
    red[..., 0] = 255
    mask_bool = mask_array.astype(bool)
    overlay[mask_bool] = (1.0 - alpha) * overlay[mask_bool] + alpha * red[mask_bool]
    return overlay.clip(0, 255).astype(np.uint8)


def save_image_array(path: str | Path, array: np.ndarray) -> None:
    Image.fromarray(array).save(path)


def resolve_device(requested_device: str) -> tuple[torch.device, Optional[str]]:
    request = (requested_device or "cpu").lower()
    if request.startswith("cuda") and not torch.cuda.is_available():
        warning = f"CUDA was requested ({requested_device}) but is unavailable. Falling back to CPU."
        warnings.warn(warning)
        return torch.device("cpu"), warning
    return torch.device(requested_device), None


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def list_matching_files(image_dir: str | Path, mask_dir: str | Path) -> list[dict[str, str]]:
    image_dir = Path(image_dir).resolve()
    mask_dir = Path(mask_dir).resolve()
    image_paths = {path.name: path for path in image_dir.iterdir() if path.is_file()}
    mask_paths = {path.name: path for path in mask_dir.iterdir() if path.is_file()}

    missing_masks = sorted(set(image_paths) - set(mask_paths))
    missing_images = sorted(set(mask_paths) - set(image_paths))
    if missing_masks or missing_images:
        problems = []
        if missing_masks:
            problems.append(f"Missing masks for: {missing_masks[:10]}")
        if missing_images:
            problems.append(f"Missing images for: {missing_images[:10]}")
        raise FileNotFoundError(" ; ".join(problems))

    records = []
    for filename in sorted(image_paths):
        records.append(
            {
                "filename": filename,
                "image_path": str(image_paths[filename]),
                "mask_path": str(mask_paths[filename]),
            }
        )
    return records


def save_manifest(records: Iterable[dict[str, str]], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    ensure_directory(output_path.parent)
    pd.DataFrame(list(records)).to_csv(output_path, index=False)
    return output_path


def _make_split_rows(records: list[dict[str, str]], seed: int) -> list[dict[str, str]]:
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    total = len(shuffled)
    train_end = int(total * 0.8)
    val_end = int(total * 0.9)

    rows: list[dict[str, str]] = []
    for index, record in enumerate(shuffled):
        if index < train_end:
            split = "train"
        elif index < val_end:
            split = "val"
        else:
            split = "test"
        rows.append({**record, "split": split})
    return rows


def _validate_split_rows(
    split_rows: list[dict[str, str]], expected_records: list[dict[str, str]], split_csv: str | Path
) -> None:
    expected = {
        (
            record["filename"],
            str(Path(record["image_path"]).resolve()),
            str(Path(record["mask_path"]).resolve()),
        )
        for record in expected_records
    }
    observed = set()
    for row in split_rows:
        image_path = Path(row["image_path"]).resolve()
        mask_path = Path(row["mask_path"]).resolve()
        if not image_path.exists() or not mask_path.exists():
            raise FileNotFoundError(f"Split file {split_csv} references a missing file: {row}")
        observed.add((row["filename"], str(image_path), str(mask_path)))

    if observed != expected:
        raise ValueError(
            f"Split file {split_csv} does not match the current dataset. "
            "Use --overwrite_split to regenerate it explicitly."
        )


def load_or_create_split(
    image_dir: str | Path,
    mask_dir: str | Path,
    split_csv: str | Path,
    overwrite: bool = False,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    records = list_matching_files(image_dir, mask_dir)
    split_csv = Path(split_csv)
    ensure_directory(split_csv.parent)

    if split_csv.exists() and not overwrite:
        split_df = pd.read_csv(split_csv)
        required_columns = {"filename", "image_path", "mask_path", "split"}
        if set(split_df.columns) != required_columns:
            raise ValueError(
                f"Split file {split_csv} has unexpected columns {list(split_df.columns)}. "
                "Use --overwrite_split to regenerate it explicitly."
            )
        split_rows = split_df.to_dict("records")
        _validate_split_rows(split_rows, records, split_csv)
        return split_df

    split_rows = _make_split_rows(records, seed=seed)
    split_df = pd.DataFrame(split_rows)
    split_df.to_csv(split_csv, index=False)
    return split_df


def filter_split_rows(split_df: pd.DataFrame, split: str) -> pd.DataFrame:
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split: {split}")
    filtered = split_df[split_df["split"] == split].copy()
    filtered = filtered.sort_values("filename").reset_index(drop=True)
    return filtered


def _make_fold_rows(records: list[dict[str, str]], num_folds: int, seed: int) -> list[dict[str, str]]:
    if num_folds < 2:
        raise ValueError("num_folds must be at least 2.")
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)

    rows: list[dict[str, str]] = []
    for index, record in enumerate(shuffled):
        fold = (index % num_folds) + 1
        rows.append({**record, "fold": fold})
    return rows


def _validate_fold_rows(
    fold_rows: list[dict[str, str]],
    expected_records: list[dict[str, str]],
    folds_csv: str | Path,
    num_folds: int,
) -> None:
    required_folds = set(range(1, num_folds + 1))
    observed_folds = {int(row["fold"]) for row in fold_rows}
    if observed_folds != required_folds:
        raise ValueError(
            f"Fold file {folds_csv} must contain folds {sorted(required_folds)}, "
            f"found {sorted(observed_folds)}."
        )
    expected = {
        (
            record["filename"],
            str(Path(record["image_path"]).resolve()),
            str(Path(record["mask_path"]).resolve()),
        )
        for record in expected_records
    }
    observed = set()
    for row in fold_rows:
        image_path = Path(row["image_path"]).resolve()
        mask_path = Path(row["mask_path"]).resolve()
        if not image_path.exists() or not mask_path.exists():
            raise FileNotFoundError(f"Fold file {folds_csv} references a missing file: {row}")
        observed.add((row["filename"], str(image_path), str(mask_path)))

    if observed != expected:
        raise ValueError(
            f"Fold file {folds_csv} does not match the current dataset. "
            "Use --overwrite_folds to regenerate it explicitly."
        )


def load_or_create_folds(
    image_dir: str | Path,
    mask_dir: str | Path,
    folds_csv: str | Path,
    overwrite: bool = False,
    seed: int = DEFAULT_SEED,
    num_folds: int = 5,
) -> pd.DataFrame:
    records = list_matching_files(image_dir, mask_dir)
    folds_csv = Path(folds_csv)
    ensure_directory(folds_csv.parent)

    if folds_csv.exists() and not overwrite:
        folds_df = pd.read_csv(folds_csv)
        required_columns = {"filename", "image_path", "mask_path", "fold"}
        if set(folds_df.columns) != required_columns:
            raise ValueError(
                f"Fold file {folds_csv} has unexpected columns {list(folds_df.columns)}. "
                "Use --overwrite_folds to regenerate it explicitly."
            )
        fold_rows = folds_df.to_dict("records")
        _validate_fold_rows(fold_rows, records, folds_csv, num_folds=num_folds)
        return folds_df.sort_values(["fold", "filename"]).reset_index(drop=True)

    fold_rows = _make_fold_rows(records, num_folds=num_folds, seed=seed)
    folds_df = pd.DataFrame(fold_rows).sort_values(["fold", "filename"]).reset_index(drop=True)
    folds_df.to_csv(folds_csv, index=False)
    return folds_df


def filter_fold_rows(folds_df: pd.DataFrame, fold: int, role: str) -> pd.DataFrame:
    if role not in {"train", "val"}:
        raise ValueError(f"Unsupported role: {role}")
    if "fold" not in folds_df.columns:
        raise ValueError("folds_df must contain a 'fold' column.")
    if role == "train":
        filtered = folds_df[folds_df["fold"] != fold].copy()
    else:
        filtered = folds_df[folds_df["fold"] == fold].copy()
    return filtered.sort_values("filename").reset_index(drop=True)


def write_json(path: str | Path, payload: dict) -> None:
    import json

    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def append_csv_row(path: str | Path, row: dict) -> None:
    path = Path(path)
    ensure_directory(path.parent)
    file_exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
