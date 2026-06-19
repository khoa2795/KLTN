import torch

from src.utils import logits_to_probabilities


def _prepare_prediction(
    pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, from_logits: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    probabilities = logits_to_probabilities(pred, from_logits=from_logits)
    binary_pred = (probabilities > threshold).float()
    binary_target = (target > 0.5).float()
    return binary_pred, binary_target


def binary_iou(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    from_logits: bool = True,
    eps: float = 1e-7,
) -> torch.Tensor:
    binary_pred, binary_target = _prepare_prediction(pred, target, threshold, from_logits)
    dims = tuple(range(1, binary_pred.ndim))
    intersection = (binary_pred * binary_target).sum(dim=dims)
    union = binary_pred.sum(dim=dims) + binary_target.sum(dim=dims) - intersection
    return ((intersection + eps) / (union + eps)).mean()


def dice_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    from_logits: bool = True,
    eps: float = 1e-7,
) -> torch.Tensor:
    binary_pred, binary_target = _prepare_prediction(pred, target, threshold, from_logits)
    dims = tuple(range(1, binary_pred.ndim))
    intersection = (binary_pred * binary_target).sum(dim=dims)
    total = binary_pred.sum(dim=dims) + binary_target.sum(dim=dims)
    return ((2 * intersection + eps) / (total + eps)).mean()


def pixel_accuracy(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    from_logits: bool = True,
) -> torch.Tensor:
    binary_pred, binary_target = _prepare_prediction(pred, target, threshold, from_logits)
    correct = (binary_pred == binary_target).float().mean(dim=tuple(range(1, binary_pred.ndim)))
    return correct.mean()
