"""Task-independent image and graph features for proofreading."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from arborist.data.datasets import TreeSample
from arborist.models.arborist import ArboristEncoder
from arborist.models.transformer import BaseModel
import torch
from torch import nn

from neuron_proofreader.models.encoders import VisionEncoder
from neuron_proofreader.models.vision_models import CNN3D, ResNet3D18


class MultimodalFeatures(NamedTuple):
    """Unimodal embeddings and their interaction from one encoder pass."""

    img: torch.Tensor
    graph: torch.Tensor
    fused: torch.Tensor


class MultimodalArborist(BaseModel):
    """Encode images and rooted graphs without a task-specific head."""

    DEFAULT_ARBORIST_KWARGS = {
        "curve_latent_dim": 64,
        "curve_nodes_per_token": 5,
        "curve_d_token": 64,
        "curve_d_ff": 128,
        "curve_n_layers": 4,
        "graph_d_ff": 128,
        "graph_n_local_layers": 2,
        "graph_pooling": "flat",
        "graph_n_layers": 5,
    }

    def __init__(
        self,
        vision: nn.Module,
        dropout: float = 0.1,
        modality_dropout: float = 0.2,
        arborist_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        """Pair a headless image backbone with an Arborist encoder."""
        super().__init__()
        if isinstance(vision, ResNet3D18) and vision.head is not None:
            raise ValueError("Use ResNet3D18(include_head=False) for fusion")
        if isinstance(vision, CNN3D) and vision.config["use_output_head"]:
            raise ValueError("Use CNN3D(use_output_head=False) for fusion")
        self.vision = vision
        self.arborist = ArboristEncoder(
            **(arborist_kwargs or self.DEFAULT_ARBORIST_KWARGS)
        )

        # Match embedding dimensions for the elementwise interaction.
        embed_dim = self.arborist.embed_dim
        self.feature_dim = 3 * embed_dim
        self.vision_proj = nn.Sequential(
            nn.LayerNorm(vision.feature_dim),
            nn.Linear(vision.feature_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.img_norm = nn.LayerNorm(embed_dim)
        self.graph_norm = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)
        self.modality_dropout = float(modality_dropout)

        # Store only the settings needed to rebuild the encoder.
        self.config = {
            "model_type": "multimodal_arborist",
            "vision": dict(vision.config),
            "dropout": float(dropout),
            "modality_dropout": self.modality_dropout,
            "arborist_kwargs": dict(self.arborist.config),
        }
        if isinstance(vision, VisionEncoder):
            self.config["vision"]["model_type"] = "vision_encoder"

    @classmethod
    def from_patch_shape(
        cls,
        patch_shape,
        img_embed_dim=96,
        arborist_latent_dim=64,
        arborist_kwargs=None,
        dropout=0.1,
        modality_dropout=0.2,
        **vision_kwargs,
    ):
        """Build either task's encoder from the training script settings."""
        vision = VisionEncoder(
            patch_shape, img_embed_dim, dropout, **vision_kwargs
        )
        graph_config = {
            **cls.DEFAULT_ARBORIST_KWARGS,
            "curve_latent_dim": arborist_latent_dim,
            **(arborist_kwargs or {}),
        }
        return cls(
            vision, dropout, modality_dropout, arborist_kwargs=graph_config
        )

    def forward(
        self, img: torch.Tensor, graph: Sequence[TreeSample]
    ) -> MultimodalFeatures:
        """Encode both inputs once; only the image path uses AMP."""
        if not torch.is_autocast_enabled() and img.dtype == torch.float16:
            img = img.float()
        h_img = self.vision(img).float()
        with torch.amp.autocast("cuda", enabled=False):
            h_graph = self.arborist(graph).float()
            z_img = self.img_norm(self.vision_proj(h_img))
            z_graph = self.graph_norm(h_graph)
            z_img, z_graph = self._apply_modality_dropout(z_img, z_graph)
            fused = torch.cat([z_img, z_graph, z_img * z_graph], dim=1)
            return MultimodalFeatures(h_img, h_graph, self.drop(fused))

    def _apply_modality_dropout(self, z_img, z_graph):
        """Drop at most one modality per example during training."""
        if not self.training or self.modality_dropout <= 0.0:
            return z_img, z_graph
        draw = torch.rand((z_img.shape[0], 1), device=z_img.device)
        half = 0.5 * self.modality_dropout
        keep_img = draw >= half
        keep_graph = (draw < half) | (draw >= self.modality_dropout)
        return z_img * keep_img, z_graph * keep_graph

    # --- Checkpoints ---
    @staticmethod
    def _build_vision(config):
        """Reconstruct a built-in headless vision encoder."""
        if config.get("model_type") == "resnet3d":
            return ResNet3D18.from_config(config)
        if config.get("model_type") == "vision_encoder":
            kwargs = dict(config)
            del kwargs["model_type"]
            return VisionEncoder(**kwargs)
        if "use_output_head" in config:
            return CNN3D.from_config(config)
        raise ValueError("Provide vision_factory for this encoder")

    @classmethod
    def from_config(cls, config, *, vision_factory=None):
        """Rebuild the backbone and projection from an encoder config."""
        cfg = dict(config)
        if cfg.pop("model_type", None) != "multimodal_arborist":
            raise ValueError("Expected a MultimodalArborist encoder config")
        cfg.pop("include_head", None)  # Older headless encoder configs.
        build_vision = vision_factory or cls._build_vision
        return cls(build_vision(cfg.pop("vision")), **cfg)

    @classmethod
    def load(cls, path, map_location="cpu", *, vision_factory=None):
        """Load independent encoder weights from an encoder or task file."""
        state = torch.load(path, map_location=map_location, weights_only=True)
        cfg, weights = unpack_checkpoint(state)
        if "encoder" in cfg:
            cfg = cfg["encoder"]
            weights = {
                k.removeprefix("encoder."): v
                for k, v in weights.items()
                if k.startswith("encoder.")
            }
        encoder = cls.from_config(cfg, vision_factory=vision_factory)
        encoder.load_state_dict(weights)
        return encoder


def unpack_checkpoint(state):
    """Read current checkpoints and separate older flat benchmark weights."""
    cfg = dict(state["config"])
    weights = dict(state["state_dict"])

    # Map only the renamed layers, never keys inside a custom backbone.
    for old, new in (
        ("tree_norm", "graph_norm"),
        ("encoder.tree_norm", "encoder.graph_norm"),
        ("tree_head", "graph_head"),
        ("head.tree_head", "head.graph_head"),
    ):
        for param in ("weight", "bias"):
            key = f"{old}.{param}"
            if key in weights:
                weights[f"{new}.{param}"] = weights.pop(key)

    if "fusion_weights" not in weights:
        return cfg, weights

    # Early benchmarks stored the ResNet settings inline.
    if cfg["model_type"] == "multimodal_resnet3d_arborist_v2":
        cfg["model_type"] = "multimodal_arborist"
        cfg["vision"] = {
            "model_type": "resnet3d",
            "input_shape": cfg.pop("input_shape"),
            "channels": cfg.pop("resnet_channels"),
            "layers": cfg.pop("resnet_layers"),
            "dropout": cfg["dropout"],
            "include_head": False,
        }
        cfg.pop("detector_type", None)

    # Put each weight under the module that now owns it.
    readouts = ("img_head.", "graph_head.", "fusion_head.", "fusion_weights")
    config = {"model_type": "multimodal_arborist_merge", "encoder": cfg}
    return config, {
        ("head." if k.startswith(readouts) else "encoder.") + k: v
        for k, v in weights.items()
    }
