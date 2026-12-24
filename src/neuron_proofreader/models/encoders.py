"""
Created on Tue Nov 24 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Projected image features and the concatenation encoder used by earlier
proofreading checkpoints. New task heads use MultimodalArborist.
"""

import torch
import torch.nn as nn

from arborist.models.arborist import ArboristEncoder
from neuron_proofreader.models.vision_models import (
    CNN3D,
    CenterWeightedPool3D,
    ResNet3D18,
)


class VisionEncoder(nn.Module):
    """
    Project pooled CNN3D or ResNet-3D features to an image embedding.

    Parameters
    ----------
    input_shape : Tuple[int]
        Image patch shape (C, D, H, W).
    embed_dim : int, optional
        Image embedding dimension. Default is 96.
    dropout : float, optional
        Dropout after the projection. Default is 0.1.
    vision_backbone : str, optional
        "cnn3d" (default) uses multi-scale and task-specific pooling.
        "resnet3d" uses ResNet-18 with global average pooling.
    **backbone_kwargs
        Options for the selected architecture, e.g. channels and layers
        for ResNet or base_channels and depth for CNN3D.
    """

    def __init__(
        self,
        input_shape,
        embed_dim=96,
        dropout=0.1,
        vision_backbone="cnn3d",
        **backbone_kwargs,
    ):
        """Instantiates a VisionEncoder object."""
        super().__init__()
        self.config = {
            "input_shape": tuple(input_shape),
            "embed_dim": embed_dim,
            "dropout": dropout,
            **backbone_kwargs,
        }
        self.embed_dim = embed_dim
        self.feature_dim = embed_dim

        # Preserve the original CNN configuration and parameter names.
        if vision_backbone == "cnn3d":
            self.backbone = CNN3D(
                input_shape, use_output_head=False, **backbone_kwargs
            )
            feature_dim = self._init_task_pool()
        elif vision_backbone == "resnet3d":
            self.config["vision_backbone"] = vision_backbone
            self.backbone = ResNet3D18(
                input_shape, include_head=False, **backbone_kwargs
            )
            feature_dim = self.backbone.feature_dim
        else:
            raise ValueError(f"Unknown vision backbone: {vision_backbone!r}")

        self.proj = nn.Sequential(
            nn.Linear(feature_dim, embed_dim), nn.GELU(), nn.Dropout(dropout)
        )

    def _init_task_pool(self):
        """Append a task-specific pooled feature map to the CNN features."""
        final_idx = self.backbone.pool_stage_idxs[-1]
        final_channels = self.backbone.encode.blocks[final_idx].out_channels
        sigma = self.backbone.config["center_pool_sigma"]
        learnable_sigma = self.backbone.config["learnable_center_sigma"]
        self.task_conv = nn.Conv3d(final_channels, final_channels, 1)
        self.task_pool = CenterWeightedPool3D(sigma, learnable_sigma)
        return self.backbone.feature_dim + 2 * final_channels

    def forward(self, img):
        """
        Parameters
        ----------
        img : torch.Tensor
            Shape (B, C, D, H, W).

        Returns
        -------
        torch.Tensor
            Shape (B, embed_dim), always float32.
        """
        # Run the backbone once; under CUDA autocast, let Conv3d cast natively
        # instead of allocating an intermediate fp32 copy of the 3D volume.
        if not torch.is_autocast_enabled():
            img = img.to(next(self.backbone.parameters()).dtype)
        if isinstance(self.backbone, CNN3D):
            features = self._cnn_features(img)
        else:
            features = self.backbone(img)
        return self.proj(features).float()

    def _cnn_features(self, img):
        """Pool shared and task-specific features from one CNN pass."""
        stages = self.backbone.encode(img)

        shared = self.backbone.pool_features(stages)
        task = self.task_conv(stages[self.backbone.pool_stage_idxs[-1]])
        return torch.cat([shared, self.task_pool.with_max(task)], dim=1)


class MultimodalEncoder(nn.Module):
    """
    Embeds a site from its image patch and skeleton subgraph by
    concatenating the VisionEncoder and ArboristEncoder embeddings.

    Parameters
    ----------
    patch_shape : Tuple[int]
        Image patch shape (C, D, H, W).
    img_embed_dim : int, optional
        Image embedding dimension. Default is 96.
    arborist_latent_dim : int, optional
        Arborist latent dimension. Default is 64.
    arborist_kwargs : dict, optional
        Forwarded to Arborist. Default is None.
    dropout : float, optional
        Dropout in the vision projection. Default is 0.1.
    vision_backbone : str, optional
        Image backbone: "cnn3d" (default) or "resnet3d".
    **vision_backbone_kwargs
        Forwarded to the selected vision backbone.
    """

    def __init__(
        self,
        patch_shape,
        img_embed_dim=96,
        arborist_latent_dim=64,
        arborist_kwargs=None,
        dropout=0.1,
        vision_backbone="cnn3d",
        **vision_backbone_kwargs,
    ):
        """Rebuild the concatenation encoder for older checkpoints."""
        super().__init__()
        self.config = {
            "patch_shape": tuple(patch_shape),
            "img_embed_dim": img_embed_dim,
            "arborist_latent_dim": arborist_latent_dim,
            "arborist_kwargs": arborist_kwargs,
            "dropout": dropout,
            "vision_backbone": vision_backbone,
            **vision_backbone_kwargs,
        }
        self.vision = VisionEncoder(
            patch_shape,
            img_embed_dim,
            dropout,
            vision_backbone=vision_backbone,
            **vision_backbone_kwargs,
        )
        self.arborist = ArboristEncoder(
            curve_latent_dim=arborist_latent_dim, **(arborist_kwargs or {})
        )
        self.embed_dim = self.vision.embed_dim + self.arborist.embed_dim

    def forward(self, img, tree_samples):
        """
        Parameters
        ----------
        img : torch.Tensor
            Shape (B, C, D, H, W).
        tree_samples : List[TreeSample]
            Rooted subgraphs, one per site.

        Returns
        -------
        torch.Tensor
            Shape (B, embed_dim), on the image's device.
        """
        z_img = self.vision(img)
        z_tree = self.arborist(tree_samples).to(z_img.device)
        return torch.cat([z_img, z_tree], dim=1)
