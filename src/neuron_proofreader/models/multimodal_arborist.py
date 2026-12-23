"""Merge detection by residual fusion of microscopy and morphology."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from arborist.data.datasets import TreeSample
from arborist.models.arborist import ArboristEncoder
from arborist.models.transformer import BaseModel
import torch
from torch import nn

from neuron_proofreader.models.vision_models import CNN3D, ResNet3D18


class MultimodalArborist(BaseModel):
    """Combine image and skeleton logits with a learned residual correction.

    The headless vision module must return one embedding per patch and
    expose feature_dim and a serializable config. The two linear readouts
    can be initialized from pretrained unimodal classifiers. The residual
    starts at zero, so the initial prediction is the mean of their logits.
    """

    modality = "image_graph"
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
        """Build both unimodal readouts and the residual fusion layers."""
        super().__init__()
        if isinstance(vision, ResNet3D18) and vision.head is not None:
            raise ValueError("Use ResNet3D18(include_head=False) for fusion")
        if isinstance(vision, CNN3D) and vision.config["use_output_head"]:
            raise ValueError("Use CNN3D(use_output_head=False) for fusion")

        # Preserve the pretrained logit of each modality.
        self.vision = vision
        self.img_head = nn.Linear(vision.feature_dim, 1)
        self.arborist = ArboristEncoder(
            **(arborist_kwargs or self.DEFAULT_ARBORIST_KWARGS)
        )
        self.tree_head = nn.Linear(self.arborist.embed_dim, 1)

        # Match embedding dimensions for the elementwise interaction.
        embed_dim = self.arborist.embed_dim
        self.vision_proj = nn.Sequential(
            nn.LayerNorm(vision.feature_dim),
            nn.Linear(vision.feature_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.img_norm = nn.LayerNorm(embed_dim)
        self.tree_norm = nn.LayerNorm(embed_dim)
        self.drop = nn.Dropout(dropout)

        # Learn a correction to an initially equal blend of the logits.
        self.fusion_weights = nn.Parameter(torch.tensor([0.5, 0.5]))
        self.fusion_head = nn.Sequential(
            nn.Linear(3 * embed_dim, 2 * embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * embed_dim, 1),
        )
        nn.init.zeros_(self.fusion_head[-1].weight)
        nn.init.zeros_(self.fusion_head[-1].bias)

        self.modality_dropout = float(modality_dropout)
        self._backbones_frozen = False
        self.config = {
            "model_type": "multimodal_arborist",
            "vision": dict(vision.config),
            "dropout": float(dropout),
            "modality_dropout": self.modality_dropout,
            "arborist_kwargs": dict(self.arborist.config),
        }

    def forward(self, x, tree_samples=None) -> torch.Tensor:
        """Accept (img, trees) or a proofreader batch with img/tree_sample."""
        if isinstance(x, Mapping):
            return self.forward_with_aux(x["img"], x["tree_sample"])[0]
        if tree_samples is None:
            raise ValueError("tree_samples is required with an image tensor")
        return self.forward_with_aux(x, tree_samples)[0]

    def forward_with_aux(
        self, img: torch.Tensor, tree_samples: Sequence[TreeSample]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return fused, image and tree logits, each of shape (batch, 1)."""
        # Only the image encoder uses mixed precision.
        h_img = self.vision(img).float()
        with torch.amp.autocast("cuda", enabled=False):
            h_tree = self.arborist(tree_samples).float()
            img_in = h_img if self._backbones_frozen else self.drop(h_img)
            logit_img = self.img_head(img_in)
            logit_tree = self.tree_head(h_tree)

            # Mask only the interaction features, not the unimodal readouts.
            z_img = self.img_norm(self.vision_proj(h_img))
            z_tree = self.tree_norm(h_tree)
            z_img, z_tree = self._apply_modality_dropout(z_img, z_tree)
            features = torch.cat([z_img, z_tree, z_img * z_tree], dim=1)
            delta = self.fusion_head(self.drop(features))
            fused = (
                self.fusion_weights[0] * logit_img
                + self.fusion_weights[1] * logit_tree
                + delta
            )
            return fused, logit_img, logit_tree

    def _apply_modality_dropout(self, z_img, z_tree):
        """Drop at most one modality per example during training."""
        if not self.training or self.modality_dropout <= 0.0:
            return z_img, z_tree
        draw = torch.rand((z_img.shape[0], 1), device=z_img.device)
        half = 0.5 * self.modality_dropout
        keep_img = draw >= half
        keep_tree = (draw < half) | (draw >= self.modality_dropout)
        return z_img * keep_img, z_tree * keep_tree

    # --- Fine-tuning ---
    def _backbone_modules(self):
        """Group the encoders with their respective linear readouts."""
        return self.vision, self.arborist, self.img_head, self.tree_head

    def backbone_parameters(self) -> Iterator[nn.Parameter]:
        """Yield the pretrained encoders and readout parameters."""
        for module in self._backbone_modules():
            yield from module.parameters()

    def fusion_parameters(self) -> Iterator[nn.Parameter]:
        """Yield only the trainable cross-modal layers and mixing weights."""
        backbone_ids = {id(p) for p in self.backbone_parameters()}
        for param in self.parameters():
            if id(param) not in backbone_ids:
                yield param

    def set_backbones_frozen(self, frozen: bool) -> None:
        """Freeze or unfreeze both encoders and their linear readouts."""
        self._backbones_frozen = frozen
        for module in self._backbone_modules():
            module.requires_grad_(not frozen)
            module.train(self.training and not frozen)

    def train(self, mode: bool = True):
        """Keep frozen batch normalization and dropout in evaluation mode."""
        super().train(mode)
        if self._backbones_frozen:
            for module in self._backbone_modules():
                module.eval()
        return self

    # --- Checkpoints ---
    @staticmethod
    def _build_vision(config):
        """Reconstruct a built-in headless vision encoder."""
        if config.get("model_type") == "resnet3d":
            return ResNet3D18.from_config(config)
        if "use_output_head" in config:
            return CNN3D.from_config(config)
        raise ValueError("Provide vision_factory for this encoder")

    @classmethod
    def from_config(cls, config, *, vision_factory=None):
        """Reconstruct a detector, including older inline ResNet configs."""
        cfg = dict(config)
        kind = cfg.pop("model_type")
        if kind == "multimodal_resnet3d_arborist_v2":
            vision = ResNet3D18(
                input_shape=cfg.pop("input_shape"),
                channels=cfg.pop("resnet_channels"),
                layers=cfg.pop("resnet_layers"),
                dropout=cfg["dropout"],
                include_head=False,
            )
            cfg.pop("detector_type", None)
        elif kind == "multimodal_arborist":
            build_vision = vision_factory or cls._build_vision
            vision = build_vision(cfg.pop("vision"))
        else:
            raise ValueError(f"Expected a MultimodalArborist, got {kind!r}")
        return cls(vision, **cfg)

    @classmethod
    def load(cls, path, map_location="cpu", *, vision_factory=None):
        """Restore both encoders and the fusion head from one checkpoint."""
        state = torch.load(path, map_location=map_location, weights_only=True)
        model = cls.from_config(state["config"], vision_factory=vision_factory)
        model.load_state_dict(state["state_dict"])
        return model
