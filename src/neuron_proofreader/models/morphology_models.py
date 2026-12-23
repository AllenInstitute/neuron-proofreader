"""Morphology-only classification and pretrained Arborist weights."""

from __future__ import annotations

from collections.abc import Mapping

from arborist.models.arborist import ArboristEncoder
from arborist.models.transformer import BaseModel
import torch
from torch import nn


class ArboristClassifier(BaseModel):
    """Morphology-only control with the same linear readout used for fusion."""

    def __init__(self, arborist: dict):
        """Attach one linear classifier to the root embedding."""
        super().__init__()
        self.encoder = ArboristEncoder(**arborist)
        self.head = nn.Linear(self.encoder.embed_dim, 1)
        self.config = {
            "model_type": "GraphOnly",
            "arborist": self.encoder.config,
        }

    def forward(self, graph):
        """Return a logit for each graph."""
        return self.head(self.encoder(graph))

    @classmethod
    def load(cls, path, map_location="cpu"):
        """Restore a morphology-only classifier."""
        state = torch.load(path, map_location=map_location, weights_only=True)
        return cls.from_checkpoint(state)

    @classmethod
    def from_checkpoint(cls, state):
        """Restore both the encoder and its classifier from one read."""
        model = cls(state["config"]["arborist"])
        cls.load_classifier_weights(
            model.encoder, model.head, state["state_dict"]
        )
        return model

    @staticmethod
    def load_classifier_weights(
        encoder: ArboristEncoder,
        head: nn.Linear | None,
        state: Mapping[str, torch.Tensor],
    ) -> None:
        """Restore the encoder and, if requested, its binary readout."""
        encoder_state, head_state = {}, {}
        for key, value in state.items():
            if key.startswith("head."):
                head_state[key.removeprefix("head.")] = value
            else:
                key = _encoder_key(key)
                # Root-only readout skips the old broadcast layers.
                if not key.startswith("arborist.graph_transformer.broadcast."):
                    encoder_state[key] = value
        encoder.load_state_dict(encoder_state)
        if head is not None:
            head.load_state_dict(head_state)


def _encoder_key(key: str) -> str:
    """Map older TransformerEncoder names to packed Arborist layers."""
    key = key.removeprefix("encoder.")
    if key.startswith("arborist.curve_encoder.transformer.layers."):
        key = key.replace(".transformer.layers.", ".layers.")
        key = key.replace(".self_attn.", ".attn.")
        key = key.replace(".linear1.", ".ff.0.").replace(".linear2.", ".ff.3.")
    return key.replace(".attn.in_proj_", ".attn.qkv.")
