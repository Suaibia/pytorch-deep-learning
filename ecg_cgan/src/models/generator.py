import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 15, stride: int = 1, padding: int | None = None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=padding, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 4, stride: int = 2, padding: int = 1):
        super().__init__()
        self.up = nn.ConvTranspose1d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.up(x)))


class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 4, stride: int = 2, padding: int = 1):
        super().__init__()
        self.down = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.down(x)))


class UNet1DGenerator(nn.Module):
    """U-Net-like 1D generator for ECG denoising, conditioned on noisy input.

    Input: noisy signal (B, 1, L)
    Output: denoised signal estimate (B, 1, L)
    """

    def __init__(self, in_channels: int = 1, base_channels: int = 32):
        super().__init__()
        c = base_channels

        # Encoder
        self.enc1 = ConvBlock(in_channels, c)
        self.down1 = DownBlock(c, c * 2)
        self.enc2 = ConvBlock(c * 2, c * 2)
        self.down2 = DownBlock(c * 2, c * 4)
        self.enc3 = ConvBlock(c * 4, c * 4)
        self.down3 = DownBlock(c * 4, c * 8)
        self.bottleneck = ConvBlock(c * 8, c * 8)

        # Decoder
        self.up3 = UpBlock(c * 8, c * 4)
        self.dec3 = ConvBlock(c * 8, c * 4)
        self.up2 = UpBlock(c * 4, c * 2)
        self.dec2 = ConvBlock(c * 4, c * 2)
        self.up1 = UpBlock(c * 2, c)
        self.dec1 = ConvBlock(c * 2, c)

        self.out = nn.Conv1d(c, 1, kernel_size=1)
        self.tanh = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b = self.bottleneck(self.down3(e3))

        # Decoder with skip connections
        d3 = self.up3(b)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        y = self.out(d1)
        return self.tanh(y)