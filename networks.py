"""The conventional U-Net and approximately parameter-matched residual stacks."""

from math import isqrt

import torch
from torch import nn


STAGES = (1, 2, 3, 5, 7)


def width_for_budget(in_channels, stages, parameters):
    """Integer width whose trainable parameter count is closest to the target.

    Counting the layers below gives P(w) = a*w**2 + b*w + 1.
    Normalization statistics are buffers and do not enter this count.
    Compare both sides of the target; ties prefer the smaller network.
    """
    if in_channels < 1 or stages < 1:
        raise ValueError("Input channels and stages must be positive")
    if stages == 1:
        a, b = 1878, 9 * in_channels + 52
    else:
        a, b = 249 * stages - 9, 14 * stages + 9 * in_channels + 1
    if parameters < a + b + 1:
        raise ValueError("Parameter target is too small for width 1")
    width = (isqrt(b * b + 4 * a * (parameters - 1)) - b) // (2 * a)
    return min((width, width + 1), key=lambda w: abs(a * w * w + b * w + 1 - parameters))


class UNet(nn.Module):
    """Single conventional U-Net used as the paper's baseline."""

    def __init__(self, in_channels, width):
        super().__init__()

        def block(inputs, outputs):
            return nn.Sequential(
                nn.Conv2d(inputs, outputs, 3, padding=1), nn.GELU(),
                nn.Conv2d(outputs, outputs, 3, padding=1), nn.GELU(),
            )

        self.enc1 = block(in_channels, width)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = block(width, 2 * width)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = block(2 * width, 4 * width)
        self.pool3 = nn.MaxPool2d(2)
        self.bottom = block(4 * width, 8 * width)
        self.up3 = nn.ConvTranspose2d(8 * width, 4 * width, 2, stride=2)
        self.dec3 = block(8 * width, 4 * width)
        self.up2 = nn.ConvTranspose2d(4 * width, 2 * width, 2, stride=2)
        self.dec2 = block(4 * width, 2 * width)
        self.up1 = nn.ConvTranspose2d(2 * width, width, 2, stride=2)
        self.dec1 = block(2 * width, width)
        self.out = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        fine = self.enc1(x)
        middle = self.enc2(self.pool1(fine))
        coarse = self.enc3(self.pool2(middle))
        x = self.bottom(self.pool3(coarse))
        x = self.dec3(torch.cat((self.up3(x), coarse), dim=1))
        x = self.dec2(torch.cat((self.up2(x), middle), dim=1))
        return self.out(self.dec1(torch.cat((self.up1(x), fine), dim=1)))


class VCycle(nn.Module):
    """Constant-width U-Net; each recursive level halves the resolution.

    This is the feature-space architecture of Schütte et al. (2024), without
    any multilevel decomposition of the data. A depth of 3 uses three strided
    convolutions. Transpose convolutions crop their bottom/right surplus.
    """

    def __init__(self, in_channels, width, depth=3):
        super().__init__()
        self.pre = nn.Sequential(nn.Conv2d(in_channels, width, 3, padding=1), nn.ReLU())
        if depth == 0:
            self.pre.extend((nn.Conv2d(width, width, 3, padding=1), nn.ReLU()))
        else:
            self.down = nn.Sequential(nn.Conv2d(width, width, 5, stride=2, padding=2), nn.ReLU())
            self.coarse = VCycle(width, width, depth - 1)
            self.up = nn.Sequential(nn.ConvTranspose2d(width, width, 5, stride=2, padding=1), nn.ReLU())
            self.post = nn.Sequential(nn.Conv2d(2 * width, width, 3, padding=1), nn.ReLU())
        self.depth = depth

    def forward(self, x):
        fine = self.pre(x)
        if self.depth == 0:
            return fine
        restored = self.up(self.coarse(self.down(fine)))[..., :fine.shape[-2], :fine.shape[-1]]
        return self.post(torch.cat((fine, restored), dim=1))


class ResidualStack(nn.Module):
    """The first U-Net lifts inputs; subsequent U-Nets add feature corrections."""

    def __init__(self, in_channels, stages, width):
        super().__init__()
        self.blocks = nn.ModuleList([VCycle(in_channels, width)])
        self.blocks.extend(VCycle(width, width) for _ in range(stages - 1))
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        x = self.blocks[0](x)
        for block in self.blocks[1:]:
            x = x + block(x)
        return self.head(x)


class AdjointNet(nn.Module):
    """Inputs are physical fields; outputs are standardized terminal adjoints."""

    def __init__(self, in_channels, stages, parameters):
        super().__init__()
        self.parameter_budget = parameters
        self.width = width_for_budget(in_channels, stages, parameters)
        self.network = (UNet(in_channels, self.width) if stages == 1 else
                        ResidualStack(in_channels, stages, self.width))
        self.register_buffer("input_mean", torch.zeros(1, in_channels, 1, 1))
        self.register_buffer("input_std", torch.ones(1, in_channels, 1, 1))
        self.register_buffer("output_mean", torch.tensor(0.))
        self.register_buffer("output_std", torch.tensor(1.))

    @torch.no_grad()
    def fit_normalization(self, inputs, targets):
        """One scalar per input channel and one scalar for all adjoint pixels."""
        mean = inputs.mean(dim=(0, 2, 3), keepdim=True)
        input_std = (inputs - mean).square().mean(dim=(0, 2, 3), keepdim=True).sqrt()
        output_std = (targets - targets.mean()).square().mean().sqrt()
        if not (torch.isfinite(input_std) & (input_std > 0)).all() or not (torch.isfinite(output_std) & (output_std > 0)):
            raise ValueError("Training fields must have finite, positive standard deviations")
        self.input_mean.copy_(mean)
        self.input_std.copy_(input_std)
        self.output_mean.copy_(targets.mean())
        self.output_std.copy_(output_std)

    def forward(self, inputs):
        return self.network((inputs - self.input_mean) / self.input_std)

    def physical(self, standardized):
        return self.output_mean + self.output_std * standardized
