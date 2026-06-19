import math

import torch
from torch import nn


def multires_channels(U: int, alpha: float = 1.67) -> tuple[int, int, int, int]:
    W = alpha * U
    # Keep channel counts aligned with the paper table / official implementation:
    # U=32 -> 51, U=64 -> 105, U=128 -> 212, U=256 -> 426, U=512 -> 853.
    f1 = math.floor(W * 0.167)
    f2 = math.floor(W * 0.333)
    f3 = math.floor(W * 0.5)
    return f1, f2, f3, f1 + f2 + f3


class ConvBNReLU(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Conv2dBatchNorm(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int] = (3, 3),
        activation: str = "relu",
    ):
        super().__init__()
        padding = (kernel_size[0] // 2, kernel_size[1] // 2)
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        )
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.activation = activation
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.batch_norm(x)
        if self.activation.lower() != "none":
            x = self.relu(x)
        return x


class Multiresblock(nn.Module):
    def __init__(self, in_channels: int, U: int, alpha: float = 1.67):
        super().__init__()
        self.in_channels = in_channels
        self.U = U
        self.alpha = alpha
        self.f1, self.f2, self.f3, self.out_channels = multires_channels(U, alpha=alpha)

        self.shortcut = Conv2dBatchNorm(
            in_channels,
            self.out_channels,
            kernel_size=(1, 1),
            activation="None",
        )
        self.conv_3x3 = Conv2dBatchNorm(in_channels, self.f1, kernel_size=(3, 3), activation="relu")
        self.conv_5x5 = Conv2dBatchNorm(self.f1, self.f2, kernel_size=(3, 3), activation="relu")
        self.conv_7x7 = Conv2dBatchNorm(self.f2, self.f3, kernel_size=(3, 3), activation="relu")
        self.batch_norm1 = nn.BatchNorm2d(self.out_channels)
        self.batch_norm2 = nn.BatchNorm2d(self.out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.shortcut(x)
        conv1 = self.conv_3x3(x)
        conv2 = self.conv_5x5(conv1)
        conv3 = self.conv_7x7(conv2)
        out = torch.cat([conv1, conv2, conv3], dim=1)
        out = self.batch_norm1(out)
        out = out + shortcut
        out = self.batch_norm2(out)
        out = self.relu(out)
        return out


class Respath(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, length: int):
        super().__init__()
        self.out_channels = out_channels
        self.length = length
        self.shortcuts = nn.ModuleList()
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.relu = nn.ReLU(inplace=True)

        for index in range(length):
            current_in_channels = in_channels if index == 0 else out_channels
            self.shortcuts.append(
                Conv2dBatchNorm(
                    current_in_channels,
                    out_channels,
                    kernel_size=(1, 1),
                    activation="None",
                )
            )
            self.convs.append(
                Conv2dBatchNorm(
                    current_in_channels,
                    out_channels,
                    kernel_size=(3, 3),
                    activation="relu",
                )
            )
            self.batch_norms.append(nn.BatchNorm2d(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for shortcut_layer, conv_layer, batch_norm in zip(self.shortcuts, self.convs, self.batch_norms):
            shortcut = shortcut_layer(x)
            x = conv_layer(x)
            x = batch_norm(x)
            x = self.relu(x)
            x = x + shortcut
            x = batch_norm(x)
            x = self.relu(x)
        return x


class MultiResBlock(Multiresblock):
    pass


class ResPath(Respath):
    pass
