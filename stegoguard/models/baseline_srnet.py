"""SRNet baseline spatial steganalysis architecture (PyTorch 2.x compatible)."""

from torch import Tensor, nn


class ConvBn(nn.Module):
    """Convolution followed by 2D Batch Normalization."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.bn(self.conv(x))


class Type1(nn.Module):
    """SRNet Type 1 block: Conv-BN-ReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.convbn = ConvBn(in_channels, out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.relu(self.convbn(x))


class Type2(nn.Module):
    """SRNet Type 2 block: Residual with identity shortcut."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.type1 = Type1(in_channels, out_channels)
        self.convbn = ConvBn(out_channels, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.convbn(self.type1(x))


class Type3(nn.Module):
    """SRNet Type 3 block: Downsampling residual with 1x1 conv + avg pool."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.type1 = Type1(in_channels, out_channels)
        self.convbn = ConvBn(out_channels, out_channels)
        self.pool = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.shortcut(x) + self.pool(self.convbn(self.type1(x)))


class Type4(nn.Module):
    """SRNet Type 4 block: Global average pooling block."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.type1 = Type1(in_channels, out_channels)
        self.convbn = ConvBn(out_channels, out_channels)
        self.gap = nn.AdaptiveAvgPool2d(output_size=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.gap(self.convbn(self.type1(x)))


class SRNet(nn.Module):
    """Full SRNet deep steganalysis detector."""

    def __init__(self, in_channels: int = 3, num_classes: int = 2) -> None:
        super().__init__()
        self.type1s = nn.Sequential(
            Type1(in_channels, 64),
            Type1(64, 16),
        )
        self.type2s = nn.Sequential(
            Type2(16, 16),
            Type2(16, 16),
            Type2(16, 16),
            Type2(16, 16),
            Type2(16, 16),
        )
        self.type3s = nn.Sequential(
            Type3(16, 16),
            Type3(16, 64),
            Type3(64, 128),
            Type3(128, 256),
        )
        self.type4 = Type4(256, 512)
        self.dense = nn.Linear(512, num_classes)

    def forward_features(self, x: Tensor) -> Tensor:
        """Extracts 512-dim pooled spatial feature embedding."""
        out = self.type1s(x)
        out = self.type2s(out)
        out = self.type3s(out)
        out = self.type4(out)
        return out.flatten(1)

    def forward(self, x: Tensor) -> Tensor:
        return self.dense(self.forward_features(x))
