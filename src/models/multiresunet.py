import torch
from torch import nn

from src.models.blocks import Multiresblock, Respath, multires_channels


class MultiResUNet(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 1, alpha: float = 1.67):
        super().__init__()
        self.alpha = alpha

        self.multiresblock1 = Multiresblock(in_channels, 32, alpha=alpha)
        self.pool1 = nn.MaxPool2d(2)
        self.multiresblock2 = Multiresblock(self.multiresblock1.out_channels, 64, alpha=alpha)
        self.pool2 = nn.MaxPool2d(2)
        self.multiresblock3 = Multiresblock(self.multiresblock2.out_channels, 128, alpha=alpha)
        self.pool3 = nn.MaxPool2d(2)
        self.multiresblock4 = Multiresblock(self.multiresblock3.out_channels, 256, alpha=alpha)
        self.pool4 = nn.MaxPool2d(2)
        self.multiresblock5 = Multiresblock(self.multiresblock4.out_channels, 512, alpha=alpha)

        self.respath1 = Respath(self.multiresblock1.out_channels, 32, length=4)
        self.respath2 = Respath(self.multiresblock2.out_channels, 64, length=3)
        self.respath3 = Respath(self.multiresblock3.out_channels, 128, length=2)
        self.respath4 = Respath(self.multiresblock4.out_channels, 256, length=1)

        self.up1 = nn.ConvTranspose2d(self.multiresblock5.out_channels, 256, kernel_size=2, stride=2)
        self.multiresblock6 = Multiresblock(256 + 256, 256, alpha=alpha)
        self.up2 = nn.ConvTranspose2d(self.multiresblock6.out_channels, 128, kernel_size=2, stride=2)
        self.multiresblock7 = Multiresblock(128 + 128, 128, alpha=alpha)
        self.up3 = nn.ConvTranspose2d(self.multiresblock7.out_channels, 64, kernel_size=2, stride=2)
        self.multiresblock8 = Multiresblock(64 + 64, 64, alpha=alpha)
        self.up4 = nn.ConvTranspose2d(self.multiresblock8.out_channels, 32, kernel_size=2, stride=2)
        self.multiresblock9 = Multiresblock(32 + 32, 32, alpha=alpha)
        self.output_conv = nn.Conv2d(self.multiresblock9.out_channels, out_channels, kernel_size=1)

        self._assert_architecture()

    def _assert_architecture(self) -> None:
        expected = {
            32: 51,
            64: 105,
            128: 212,
            256: 426,
            512: 853,
        }
        for U, out_channels in expected.items():
            _, _, _, observed = multires_channels(U, alpha=self.alpha)
            assert observed == out_channels, f"Unexpected MultiResBlock channels for U={U}: {observed}"

        assert self.up1.in_channels == 853 and self.up1.out_channels == 256
        assert self.multiresblock6.in_channels == 512 and self.multiresblock6.out_channels == 426
        assert self.up2.in_channels == 426 and self.up2.out_channels == 128
        assert self.multiresblock7.in_channels == 256 and self.multiresblock7.out_channels == 212
        assert self.up3.in_channels == 212 and self.up3.out_channels == 64
        assert self.multiresblock8.in_channels == 128 and self.multiresblock8.out_channels == 105
        assert self.up4.in_channels == 105 and self.up4.out_channels == 32
        assert self.multiresblock9.in_channels == 64 and self.multiresblock9.out_channels == 51
        assert self.output_conv.in_channels == 51 and self.output_conv.out_channels == 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.multiresblock1(x)
        p1 = self.pool1(x1)

        x2 = self.multiresblock2(p1)
        p2 = self.pool2(x2)

        x3 = self.multiresblock3(p2)
        p3 = self.pool3(x3)

        x4 = self.multiresblock4(p3)
        p4 = self.pool4(x4)

        x5 = self.multiresblock5(p4)

        r1 = self.respath1(x1)
        r2 = self.respath2(x2)
        r3 = self.respath3(x3)
        r4 = self.respath4(x4)

        up1 = self.up1(x5)
        assert up1.shape[1] == 256 and r4.shape[1] == 256
        d1 = self.multiresblock6(torch.cat([up1, r4], dim=1))

        up2 = self.up2(d1)
        assert up2.shape[1] == 128 and r3.shape[1] == 128
        d2 = self.multiresblock7(torch.cat([up2, r3], dim=1))

        up3 = self.up3(d2)
        assert up3.shape[1] == 64 and r2.shape[1] == 64
        d3 = self.multiresblock8(torch.cat([up3, r2], dim=1))

        up4 = self.up4(d3)
        assert up4.shape[1] == 32 and r1.shape[1] == 32
        d4 = self.multiresblock9(torch.cat([up4, r1], dim=1))
        return self.output_conv(d4)
