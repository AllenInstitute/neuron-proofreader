"""
Created on Thu July 2 13:00:00 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Convolutional classifiers and image encoders for 3D proofreading patches.
"""

from functools import partial
import json
from pathlib import Path
from typing import Optional, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from neuron_proofreader.utils.ml_util import FeedForwardNet

BLOCK_REGISTRY = {}


class VisionModel(nn.Module):
    """Checkpoint I/O shared by CNN3D and ResNet3D18."""

    def save(self, path):
        """Save model configuration and weights together."""
        torch.save(
            {"config": self.config, "state_dict": self.state_dict()}, path
        )

    @classmethod
    def load(cls, path, map_location=None, config=None):
        """Restore a checkpoint or a raw state dict with a separate config.

        For raw weights, pass a dict or JSON path. By default, look for
        model_config.json one directory above the checkpoint directory.
        """
        weights = torch.load(
            path, map_location=map_location, weights_only=True
        )
        if "config" in weights:
            config = weights["config"]
            weights = weights["state_dict"]
        else:
            if config is None:
                config = Path(path).parent.parent / "model_config.json"
            if isinstance(config, (str, Path)):
                config = json.loads(Path(config).read_text())

        model = cls.from_config(config)
        model.load_state_dict(weights)
        return model


# --- CNN3D: multi-scale center and max pooling ---
class CNN3D(VisionModel):
    """Group-normalized 3D CNN with optional residual blocks and readout."""

    ARCH_VERSION = 2

    def __init__(
        self,
        input_shape,
        arch_version=ARCH_VERSION,
        base_channels=16,
        block_type=None,
        center_pool_sigma=0.4,
        channel_multiplier=2,
        depth=5,
        dropout=0.1,
        learnable_center_sigma=True,
        max_channels=128,
        num_single_blocks=0,
        output_dim=1,
        output_hidden_dim=None,
        pool_stage_idxs=(2, -1),
        use_double=True,
        use_output_head=True,
    ):
        """Build the convolutional stages, spatial pools and output head."""
        super().__init__()

        # Resolve the block constructor and its serializable name.
        if isinstance(block_type, str):
            block_name = block_type
            block_type = BLOCK_REGISTRY[block_name]
        else:
            block_type = block_type or ConvBlock3D
            block_name = self._block_name(block_type)

        self.config = {
            "input_shape": tuple(input_shape),
            "arch_version": self.ARCH_VERSION,
            "base_channels": base_channels,
            "block_type": block_name,
            "center_pool_sigma": center_pool_sigma,
            "channel_multiplier": channel_multiplier,
            "depth": depth,
            "dropout": dropout,
            "learnable_center_sigma": learnable_center_sigma,
            "max_channels": max_channels,
            "num_single_blocks": num_single_blocks,
            "output_dim": output_dim,
            "output_hidden_dim": output_hidden_dim,
            "pool_stage_idxs": tuple(pool_stage_idxs),
            "use_double": use_double,
            "use_output_head": use_output_head,
        }

        # Collect the intermediate maps used by the multi-scale readout.
        self.drop = nn.Dropout(dropout)
        self.encode = Encoder3D(
            input_shape[0],
            base_channels,
            depth,
            block_type=block_type,
            channel_multiplier=channel_multiplier,
            max_channels=max_channels,
            num_single_blocks=num_single_blocks,
        )

        self.pool_stage_idxs = pool_stage_idxs
        stage_channels = [
            self.encode.blocks[i].out_channels for i in pool_stage_idxs
        ]
        self.center_pools = nn.ModuleList(
            [
                CenterWeightedPool3D(
                    sigma=center_pool_sigma, learnable=learnable_center_sigma
                )
                for _ in stage_channels
            ]
        )

        # Each stage contributes both center-weighted and max features.
        self.feature_dim = 2 * sum(stage_channels)
        if not use_output_head:
            # Return raw pooled features; the caller owns the projection
            self.output = nn.Identity()
        elif output_hidden_dim is None:
            self.output = FeedForwardNet(self.feature_dim, output_dim, 3)
        else:
            self.output = nn.Sequential(
                nn.Linear(self.feature_dim, output_hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(output_hidden_dim, output_dim),
            )
        self.apply(self.init_weights)

    @staticmethod
    def _block_name(block_type):
        """
        Reverse-lookup a block class/partial against BLOCK_REGISTRY.
        """
        target = (
            block_type.func if isinstance(block_type, partial) else block_type
        )
        for name, cls in BLOCK_REGISTRY.items():
            if cls is target:
                return name
        raise ValueError(
            f"block_type {target} isn't in BLOCK_REGISTRY, so it can't be "
            f"saved/reloaded from config. Add it to BLOCK_REGISTRY first."
        )

    @classmethod
    def from_config(cls, config):
        """Reconstruct a CNN from its current or version-1 settings."""
        return cls(**cls.upgrade_config(config))

    @classmethod
    def upgrade_config(cls, config):
        """Account for the extra single block and wider cap in version 1."""
        config = dict(config)
        if config.get("arch_version", 1) < 2:
            config["num_single_blocks"] = (
                config.get("num_single_blocks", 2) + 1
            )
            config.setdefault("max_channels", 256)
            config["arch_version"] = 2
        return config

    @staticmethod
    def init_weights(m):
        """Use Xavier weights for both convolutions and linear layers."""
        if isinstance(m, (nn.Conv3d, nn.Linear)):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.GroupNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def pool_features(self, stages):
        """Pool a single encoder pass for classification or task fusion."""
        features = [
            pool.with_max(stages[idx])
            for idx, pool in zip(self.pool_stage_idxs, self.center_pools)
        ]
        return self.drop(torch.cat(features, dim=1))

    def forward(self, x):
        """Return logits, or pooled features when the head is disabled."""
        return self.output(self.pool_features(self.encode(x)))


# --- ResNet-18: strided residual stages and global average pooling ---
class ResNet3D18(VisionModel):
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
            _conv3d(input_shape[0], channels[0], kernel_size=7, stride=2),
            nn.BatchNorm3d(channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1),
        )

        # Downsample at the first block of each subsequent stage.
        stages = []
        in_ch = channels[0]
        for i, (out_ch, count) in enumerate(zip(channels, layers)):
            first = _BasicBlock3D(in_ch, out_ch, stride=1 if i == 0 else 2)
            rest = [_BasicBlock3D(out_ch, out_ch) for _ in range(count - 1)]
            stages.append(nn.Sequential(first, *rest))
            in_ch = out_ch
        self.stages = nn.Sequential(*stages)

        # Pool features with or without a binary readout.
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

    def load_classifier_weights(
        self, state_dict, readout: Optional[nn.Linear]
    ):
        """Restore the backbone and, if requested, its binary readout."""
        if self.head is not None:
            raise ValueError("Separate readout requires include_head=False")
        backbone = {
            k: v for k, v in state_dict.items() if not k.startswith("head.")
        }
        self.load_state_dict(backbone)
        if readout is None:
            return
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


# --- Shared convolution and residual paths ---
def _conv3d(in_channels, out_channels, kernel_size=3, stride=1):
    """Use centered padding and leave the bias to normalization."""
    return nn.Conv3d(
        in_channels,
        out_channels,
        kernel_size,
        stride=stride,
        padding=kernel_size // 2,
        bias=False,
    )


def _shortcut(in_channels, out_channels, stride=1, *, batch_norm=False):
    """Project a residual only when channel count or resolution changes."""
    if stride == 1 and in_channels == out_channels:
        return nn.Identity()
    projection = _conv3d(
        in_channels, out_channels, kernel_size=1, stride=stride
    )
    if batch_norm:
        return nn.Sequential(projection, nn.BatchNorm3d(out_channels))
    return projection


class _BasicBlock3D(nn.Module):
    """Two 3x3x3 convolutions and a shape-matched residual connection."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        """Downsample both paths at the start of a new stage."""
        super().__init__()
        self.conv1 = _conv3d(in_ch, out_ch, stride=stride)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = _conv3d(out_ch, out_ch)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = _shortcut(in_ch, out_ch, stride, batch_norm=True)

    def forward(self, img):
        """Add the shortcut before the final activation."""
        out = self.relu(self.bn1(self.conv1(img)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(img))


# --- CNN3D stages ---
class Encoder3D(nn.Module):
    """Return every CNN stage for multi-scale pooling."""

    def __init__(
        self,
        in_channels,
        out_channels,
        depth,
        block_type=None,
        channel_multiplier=2,
        max_channels=128,
        num_single_blocks=2,
    ):
        """Grow channel width up to the cap after each pooling step."""
        super().__init__()
        block_type = block_type or ConvBlock3D
        self.blocks = nn.ModuleList()
        for i in range(depth):
            block = block_type(
                in_channels, out_channels, use_double=i >= num_single_blocks
            )
            self.blocks.append(block)
            in_channels = block.out_channels
            out_channels = int(
                min(out_channels * channel_multiplier, max_channels)
            )
        self.out_channels = self.blocks[-1].out_channels

    def forward(self, x):
        """Return stage outputs in increasing depth order."""
        stages = []
        for block in self.blocks:
            x = block(x)
            stages.append(x)
        return stages


class ConvUnit3D(nn.Sequential):
    """
    Conv -> GroupNorm -> (optional) GELU
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        activation=True,
        max_groups=8,
    ):
        """Construct one normalized convolution with optional activation."""
        n_groups = self.get_num_groups(out_channels, max_groups)
        layers = [
            _conv3d(in_channels, out_channels, kernel_size),
            nn.GroupNorm(n_groups, out_channels),
        ]
        if activation:
            layers.append(nn.GELU())

        super().__init__(*layers)

    @staticmethod
    def get_num_groups(num_channels, max_groups=8):
        """Find the largest allowed group count dividing the channels."""
        for g in reversed(range(1, max_groups + 1)):
            if num_channels % g == 0:
                return g
        return 1


def _conv_units(
    in_channels, out_channels, kernel_size, use_double, *, residual
):
    """Build the main CNN path, delaying the last GELU for a residual add."""
    layers = [ConvUnit3D(in_channels, out_channels, kernel_size)]
    if use_double:
        layers.append(
            ConvUnit3D(
                out_channels,
                out_channels,
                kernel_size,
                activation=not residual,
            )
        )
    return nn.Sequential(*layers)


def register_block(name):
    """Register a CNN block under the name used in checkpoints."""

    def wrap(cls):
        """Record the constructor without wrapping the class."""
        BLOCK_REGISTRY[name] = cls
        return cls

    return wrap


@register_block("conv")
class ConvBlock3D(nn.Module):
    """Plain CNN block with 2x downsampling."""

    def __init__(
        self, in_channels, out_channels, kernel_size=3, use_double=True
    ):
        """Build one or two convolution units followed by max pooling."""
        super().__init__()
        self.out_channels = out_channels
        self.conv = _conv_units(
            in_channels, out_channels, kernel_size, use_double, residual=False
        )
        self.pool = nn.MaxPool3d(2)

    def forward(self, x):
        """Pool the convolutional response."""
        return self.pool(self.conv(x))


@register_block("res")
class ResConvBlock3D(nn.Module):
    """Group-normalized CNN block with a residual before max pooling."""

    def __init__(
        self, in_channels, out_channels, kernel_size=3, use_double=True
    ):
        """Match shortcut channels to the main CNN path."""
        super().__init__()
        self.out_channels = out_channels
        self.main = _conv_units(
            in_channels, out_channels, kernel_size, use_double, residual=True
        )
        self.skip = _shortcut(in_channels, out_channels)
        self.act = nn.GELU()
        self.pool = nn.MaxPool3d(2)

    def forward(self, x):
        """Add the skip connection before activation and downsampling."""
        return self.pool(self.act(self.main(x) + self.skip(x)))


class CenterWeightedPool3D(nn.Module):
    """
    Global pooling with a Gaussian weight centered on the patch, so voxels
    near the center (e.g. the candidate merge/split point) contribute more
    than voxels near the border. Weights are per-spatial-position only
    (shared across channels) and normalize to sum to 1.
    """

    def __init__(self, sigma=0.4, learnable=True):
        """
        Parameters
        ----------
        sigma : float, optional
            Gaussian std, as a fraction of the half-extent along each axis
            (coords run -1..1, so 0.4 means weight falls to ~1/e at 40% of
            the way to the edge). Smaller = tighter focus on center.
            Default is 0.4.
        learnable : bool, optional
            If True, sigma is a learned scalar so the model can widen or
            narrow the focus during training. Default is True.
        """
        super().__init__()
        self._dist_cache = {}
        init = torch.log(torch.tensor(float(sigma)))
        if learnable:
            self.log_sigma = nn.Parameter(init)
        else:
            self.register_buffer("log_sigma", init, persistent=False)

    def _dist_sq(self, shape, device):
        """Returns cached float32 squared radial distances for a 3D grid."""
        key = (shape, device)
        if key not in self._dist_cache:
            coords = [
                torch.linspace(-1, 1, s, device=device, dtype=torch.float32)
                for s in shape
            ]
            grid = torch.stack(torch.meshgrid(*coords, indexing="ij"), dim=0)
            self._dist_cache[key] = (grid**2).sum(0)
        return self._dist_cache[key]

    def forward(self, x):
        """Applies center-weighted global pooling in float32 for AMP safety."""
        b, c, d, h, w = x.shape
        dist_sq = self._dist_sq((d, h, w), x.device)
        sigma = self.log_sigma.float().exp().clamp(min=1e-3)
        weights = torch.exp(-dist_sq / (2 * sigma**2))
        weights = (weights / weights.sum()).view(1, 1, d, h, w)
        return (x.float() * weights).sum(dim=(2, 3, 4)).to(x.dtype)

    def with_max(self, x):
        """Concatenate center-weighted and global max features per channel."""
        center = self(x)
        maximum = F.adaptive_max_pool3d(x, 1).flatten(1)
        return torch.cat([center, maximum], dim=1)
