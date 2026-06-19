from pathlib import Path

import numpy as np
import torch

try:
    import streamlit as st
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "streamlit is not installed. Install dependencies from requirements.txt before running app.py"
    ) from exc

from src.metrics import binary_iou, dice_score, pixel_accuracy
from src.models import build_model
from src.utils import (
    create_overlay,
    logits_to_probabilities,
    mask_to_binary_array,
    pil_to_image_array,
    preprocess_image,
    probabilities_to_binary_mask,
    resolve_device,
)


@st.cache_resource
def load_model(model_name: str, checkpoint_path: str, device_name: str):
    device, warning = resolve_device(device_name)
    model = build_model(model_name)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, device, warning


def main():
    st.title("MultiResUNet Polyp Segmentation")
    st.write("The model predicts a binary segmentation mask for the polyp region.")

    st.sidebar.header("Configuration")
    model_name = st.sidebar.selectbox("Select model", ["unet", "multiresunet"])
    fold = st.sidebar.selectbox("Fold checkpoint", [1, 2, 3, 4, 5], index=0)
    checkpoint_default = f"outputs/checkpoints/{model_name}_fold{fold}_best.pth"
    checkpoint_path = st.sidebar.text_input("Checkpoint path", checkpoint_default)
    requested_device = st.sidebar.selectbox("Device", ["cpu", "cuda"])
    threshold = st.sidebar.slider("Threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.05)
    image_file = st.sidebar.file_uploader("Upload image", type=["png", "jpg", "jpeg", "tif", "tiff"])
    mask_file = st.sidebar.file_uploader("Upload ground-truth mask", type=["png", "jpg", "jpeg", "tif", "tiff"])

    if not image_file:
        st.info("Upload an image to start.")
        return

    checkpoint = Path(checkpoint_path)
    if not checkpoint.exists():
        st.error(f"Checkpoint not found: {checkpoint_path}")
        return

    model, device, device_warning = load_model(model_name, checkpoint_path, requested_device)
    if device_warning:
        st.warning(device_warning)

    image_tensor = preprocess_image(image_file).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(image_tensor)
        probs = logits_to_probabilities(logits, from_logits=True)
        pred_mask = probabilities_to_binary_mask(probs, threshold=threshold)[0, 0].cpu().numpy().astype(np.uint8)

    image_array = pil_to_image_array(image_file)
    overlay_array = create_overlay(image_array, pred_mask)

    if mask_file:
        mode = "Evaluate single image"
        gt_mask = mask_to_binary_array(mask_file)
    else:
        mode = "Predict only"
        gt_mask = None

    st.subheader(mode)
    col1, col2 = st.columns(2)
    col1.image(image_array, caption="Original image")
    col2.image(pred_mask * 255, caption="Predicted mask")
    st.image(overlay_array, caption="Overlay")

    if gt_mask is None:
        st.info("Ground-truth mask is not provided, so quantitative metrics cannot be computed.")
        return

    st.image(gt_mask * 255, caption="Ground-truth mask")
    gt_tensor = torch.from_numpy(gt_mask[None, None, :, :].astype(np.float32))
    pred_tensor = torch.from_numpy(probs[0:1].cpu().numpy())
    st.metric("IoU / Jaccard", f"{binary_iou(pred_tensor, gt_tensor, threshold=threshold, from_logits=False).item():.4f}")
    st.metric("Dice Score", f"{dice_score(pred_tensor, gt_tensor, threshold=threshold, from_logits=False).item():.4f}")
    st.metric(
        "Pixel Accuracy",
        f"{pixel_accuracy(pred_tensor, gt_tensor, threshold=threshold, from_logits=False).item():.4f}",
    )


if __name__ == "__main__":
    main()
