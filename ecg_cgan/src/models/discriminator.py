import torch
import torch.nn as nn


class PatchDiscriminator1D(nn.Module):
    """PatchGAN-like discriminator for 1D signals.

    Condition is provided by concatenating noisy input and either clean or generated output along channel dimension.
    Input shape: (B, 2, L)
    Output: (B, 1, L/p) patch-wise logits
    """

    def __init__(self, in_channels: int = 2, base_channels: int = 32):
        super().__init__()
        c = base_channels
        layers = []

        def block(ic, oc, k=15, s=2, p=None, norm=True):
            if p is None:
                p = k // 2
            layers = [
                nn.Conv1d(ic, oc, kernel_size=k, stride=s, padding=p, bias=not norm),
            ]
            if norm:
                layers += [nn.BatchNorm1d(oc)]
            layers += [nn.LeakyReLU(0.2, inplace=True)]
            return layers

        model_layers = []
        model_layers += block(in_channels, c, s=2, norm=False)
        model_layers += block(c, c * 2, s=2)
        model_layers += block(c * 2, c * 4, s=2)
        model_layers += block(c * 4, c * 8, s=1)
        model_layers += [nn.Conv1d(c * 8, 1, kernel_size=3, stride=1, padding=1)]

        self.net = nn.Sequential(*model_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)