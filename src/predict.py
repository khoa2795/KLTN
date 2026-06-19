import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import binary_iou, dice_score, pixel_accuracy
from src.models import build_model
from src.utils import (
    create_overlay,
    ensure_directory,
    logits_to_probabilities,
    mask_to_binary_array,
    pil_to_image_array,
    preprocess_image,
    probabilities_to_binary_mask,
    resolve_device,
    save_image_array,
    validate_image_size,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Predict a mask for a single image.")
    parser.add_argument("--model", choices=["unet", "multiresunet"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--mask_path")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


@torch.no_grad()
def run_prediction(args):
    validate_image_size(args.height, args.width)
    output_dir = ensure_directory(args.output_dir)
    device, device_warning = resolve_device(args.device)
    if device_warning:
        print(device_warning)

    model = build_model(args.model)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    image_tensor = preprocess_image(args.image_path).unsqueeze(0).to(device)
    logits = model(image_tensor)
    probabilities = logits_to_probabilities(logits, from_logits=True)
    pred_mask = probabilities_to_binary_mask(probabilities, threshold=0.5)[0, 0].cpu().numpy().astype("uint8")

    image_array = pil_to_image_array(args.image_path)
    overlay_array = create_overlay(image_array, pred_mask)
    save_image_array(Path(output_dir) / "original.png", image_array)
    save_image_array(Path(output_dir) / "predicted_mask.png", pred_mask * 255)
    save_image_array(Path(output_dir) / "overlay.png", overlay_array)
    result = {
        "model": args.model,
        "device": str(device),
        "device_warning": device_warning,
        "checkpoint_path": str(Path(args.checkpoint)),
        "output_dir": str(Path(output_dir)),
        "original_path": str(Path(output_dir) / "original.png"),
        "predicted_mask_path": str(Path(output_dir) / "predicted_mask.png"),
        "overlay_path": str(Path(output_dir) / "overlay.png"),
    }

    if args.mask_path:
        gt_mask = mask_to_binary_array(args.mask_path)
        save_image_array(Path(output_dir) / "ground_truth.png", gt_mask * 255)
        gt_tensor = torch.from_numpy(gt_mask[None, None, :, :].astype("float32"))
        pred_tensor = torch.from_numpy(probabilities[0:1].cpu().numpy())
        metrics = {
            "iou": float(binary_iou(pred_tensor, gt_tensor, from_logits=False).item()),
            "dice": float(dice_score(pred_tensor, gt_tensor, from_logits=False).item()),
            "pixel_accuracy": float(pixel_accuracy(pred_tensor, gt_tensor, from_logits=False).item()),
        }
        write_json(Path(output_dir) / "metrics.json", metrics)
        print(metrics)
        result.update(
            {
                "ground_truth_path": str(Path(output_dir) / "ground_truth.png"),
                "metrics_json_path": str(Path(output_dir) / "metrics.json"),
                "metrics": metrics,
            }
        )
    print(f"checkpoint_path={result['checkpoint_path']}")
    print(f"output_dir={result['output_dir']}")
    if "metrics_json_path" in result:
        print(f"metrics_json_path={result['metrics_json_path']}")
    return result


@torch.no_grad()
def main():
    args = parse_args()
    run_prediction(args)


if __name__ == "__main__":
    main()
