"""3D ResNet-18 for binary patch classification and pooled embeddings."""

from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


class _BasicBlock3D(nn.Module):
    """Two 3x3x3 convolutions and a shape-matched residual connection."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        """Downsample both paths at the start of a new stage."""
        super().__init__()
        self.conv1 = nn.Conv3d(
            in_ch, out_ch, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm3d(out_ch),
            )

    def forward(self, img):
        """Add the shortcut before the final activation."""
        out = self.relu(self.bn1(self.conv1(img)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(img))


class ResNet3D18(nn.Module):
    """3D ResNet-18 with a binary head or global-average-pooled features.

    The input shape is (channels, depth, height, width). Set include_head
    to False for a (batch, feature_dim) encoder instead of (batch, 1) logits.
    """

    def __init__(
        self,
        input_shape: Sequence[int] = (2, 96, 96, 96),
        channels: Sequence[int] = (64, 128, 256, 512),
        layers: Sequence[int] = (2, 2, 2, 2),
        dropout: float = 0.1,
        include_head: bool = True,
    ):
        """Build one residual stage per channel width and block count."""
        super().__init__()
        if not channels or len(channels) != len(layers) or min(layers) < 1:
            raise ValueError("Each channel width needs a positive block count")
        self.feature_dim = channels[-1]
        self.config = {
            "model_type": "resnet3d",
            "input_shape": list(input_shape),
            "channels": list(channels),
            "layers": list(layers),
            "dropout": dropout,
        }

        # Reduce spatial resolution before the residual stages.
        self.stem = nn.Sequential(
            nn.Conv3d(input_shape[0], channels[0], 7, 2, 3, bias=False),
            nn.BatchNorm3d(channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1),
        )
        stages = []
        in_ch = channels[0]
        for i, (out_ch, count) in enumerate(zip(channels, layers)):
            first = _BasicBlock3D(in_ch, out_ch, stride=1 if i == 0 else 2)
            rest = [_BasicBlock3D(out_ch, out_ch) for _ in range(count - 1)]
            stages.append(nn.Sequential(first, *rest))
            in_ch = out_ch
        self.stages = nn.Sequential(*stages)

        # Keep the classifier keys compatible with trained ResNet checkpoints.
        if include_head:
            self.head = nn.Sequential(
                nn.AdaptiveAvgPool3d(1),
                nn.Flatten(1),
                nn.Dropout(dropout),
                nn.Linear(self.feature_dim, 1),
            )
        else:
            self.config["include_head"] = False
            self.head = None
        self._init_weights()

    def _init_weights(self):
        """Initialize convolutions, batch normalization and binary readout."""
        for layer in self.modules():
            if isinstance(layer, nn.Conv3d):
                nn.init.kaiming_normal_(
                    layer.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(layer, nn.BatchNorm3d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, std=0.01)
                nn.init.zeros_(layer.bias)

    @classmethod
    def from_config(cls, config):
        """Reconstruct a classifier or encoder from its checkpoint config."""
        kwargs = dict(config)
        if kwargs.pop("model_type") != "resnet3d":
            raise ValueError("Expected a resnet3d checkpoint")
        return cls(**kwargs)

    def load_classifier_weights(self, state_dict, readout: nn.Linear):
        """Warm-start a headless encoder and separate binary readout."""
        if self.head is not None:
            raise ValueError("Separate readout requires include_head=False")
        backbone = {
            k: v for k, v in state_dict.items() if not k.startswith("head.")
        }
        self.load_state_dict(backbone)
        readout.load_state_dict(
            {
                "weight": state_dict["head.3.weight"],
                "bias": state_dict["head.3.bias"],
            }
        )

    def encode(self, img: torch.Tensor) -> torch.Tensor:
        """Return global features before classifier dropout."""
        return F.adaptive_avg_pool3d(self.stages(self.stem(img)), 1).flatten(1)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """Return one logit per patch or its pooled embedding."""
        if self.head is None:
            return self.encode(img)
        return self.head(self.stages(self.stem(img)))
