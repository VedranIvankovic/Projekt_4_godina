import torch
import torch.nn as nn


def make_activation(name: str = "silu") -> nn.Module:
    key = name.lower()
    if key == "relu":
        return nn.ReLU(inplace=True)
    if key in ("silu", "swish"):
        return nn.SiLU(inplace=True)
    if key == "leaky_relu":
        return nn.LeakyReLU(0.01, inplace=True)
    raise ValueError(f"Nepoznata aktivacija: {name!r}. Koristi: relu, silu, leaky_relu.")


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_p: float = 0.0, activation: str = "silu"):
        super().__init__()
        act = make_activation(activation)
        dropout = nn.Dropout2d(p=dropout_p) if dropout_p and dropout_p > 0 else nn.Identity()
        self.conv_op = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            act,
            dropout,
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            make_activation(activation),
            dropout,
        )

    def forward(self, x):
        return self.conv_op(x)


class DownSample(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_p: float = 0.0, activation: str = "silu"):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels, dropout_p=dropout_p, activation=activation)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        down = self.conv(x)
        p = self.pool(down)

        return down, p


class UpSample(nn.Module):
    def __init__(self, in_channels, out_channels, dropout_p: float = 0.0, activation: str = "silu"):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels, dropout_p=dropout_p, activation=activation)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        x = torch.cat([x1, x2], 1)
        return self.conv(x)
