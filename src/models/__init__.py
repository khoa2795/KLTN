from src.models.multiresunet import MultiResUNet
from src.models.unet import UNet


def build_model(model_name: str):
    name = model_name.lower()
    if name == "unet":
        return UNet(in_channels=3, out_channels=1)
    if name == "multiresunet":
        return MultiResUNet(in_channels=3, out_channels=1, alpha=1.67)
    raise ValueError(f"Unsupported model_name: {model_name}")


__all__ = ["UNet", "MultiResUNet", "build_model"]
