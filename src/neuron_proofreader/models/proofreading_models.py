"""
Created on Fri Aug 15 12:00:00 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Split correction with MultimodalArborist and the proposal graph head.
MergeModel is retained for earlier concatenation-based merge checkpoints.
"""

from arborist.models.transformer import BaseModel
from torch_geometric import nn as nn_geometric

import torch
import torch.nn as nn

from neuron_proofreader.models.encoders import MultimodalEncoder, VisionEncoder
from neuron_proofreader.models.multimodal_arborist import MultimodalArborist
from neuron_proofreader.utils.ml_util import FeedForwardNet

# GATv2Conv layers are lazy, so checkpoints may hold uninitialized parameters
torch.serialization.add_safe_globals(
    [torch.nn.parameter.UninitializedParameter]
)


class MergeModel(BaseModel):
    """Concatenation-based merge classifier for legacy runs and builders."""

    def __init__(self, patch_shape, dropout=0.1, **encoder_kwargs):
        """Reconstruct the original image/graph encoder and MLP readout."""
        super().__init__()
        self.config = {
            "patch_shape": tuple(patch_shape),
            "dropout": dropout,
            **encoder_kwargs,
        }
        self.encoder = MultimodalEncoder(**self.config)
        self.drop = nn.Dropout(dropout)
        self.head = FeedForwardNet(self.encoder.embed_dim, 1, 3)

    def forward(self, x):
        """Score a batch of merge sites."""
        features = self.encoder(x["img"], x["tree_sample"])
        return self.head(self.drop(features))


class SplitModel(BaseModel):
    """Apply a proposal graph head to MultimodalArborist features.

    Supply a headless encoder directly, use from_merge to initialize from a
    trained detector, or pass patch_shape and the usual encoder settings to
    train from scratch. The split-specific inputs stay out of the backbone.
    """

    def __init__(
        self,
        patch_shape=None,
        gnn_hidden_dim=96,
        gnn_n_layers=3,
        split_heads=4,
        *,
        encoder=None,
        **encoder_kwargs,
    ):
        """Build the encoder once and attach only the split readout."""
        super().__init__()
        if encoder is None:
            if patch_shape is None:
                raise ValueError("Provide patch_shape or a headless encoder")
            encoder = self._build_encoder(patch_shape, **encoder_kwargs)
        elif patch_shape is not None or encoder_kwargs:
            raise ValueError("An encoder already defines its input settings")

        # Older checkpoints use concatenated embeddings, not interactions.
        self.encoder = encoder
        if isinstance(encoder, MultimodalEncoder):
            self.config = dict(encoder.config)
            feature_dim = encoder.embed_dim
        else:
            if encoder.include_head:
                raise ValueError(
                    "Use include_head=False or SplitModel.from_merge"
                )
            self.config = {
                "model_type": "multimodal_arborist_split",
                "encoder": encoder.config,
            }
            feature_dim = encoder.feature_dim

        # One extra scalar encodes the proposed gap length.
        self.config.update(
            gnn_hidden_dim=gnn_hidden_dim,
            gnn_n_layers=gnn_n_layers,
            split_heads=split_heads,
        )
        self.head = SplitHead(
            feature_dim + 1,
            hidden_dim=gnn_hidden_dim,
            heads=split_heads,
            n_layers=gnn_n_layers,
        )

    @staticmethod
    def _build_encoder(
        patch_shape,
        img_embed_dim=96,
        arborist_latent_dim=64,
        arborist_kwargs=None,
        dropout=0.1,
        modality_dropout=0.2,
        **vision_kwargs,
    ):
        """Build the shared encoder from a training script's settings."""
        vision = VisionEncoder(
            patch_shape, img_embed_dim, dropout, **vision_kwargs
        )
        tree = {
            **MultimodalArborist.DEFAULT_ARBORIST_KWARGS,
            "curve_latent_dim": arborist_latent_dim,
            **(arborist_kwargs or {}),
        }
        return MultimodalArborist(
            vision,
            arborist_kwargs=tree,
            dropout=dropout,
            modality_dropout=modality_dropout,
            include_head=False,
        )

    @classmethod
    def from_merge(
        cls,
        merge,
        gnn_hidden_dim=96,
        gnn_n_layers=3,
        split_heads=4,
        *,
        vision_factory=None,
    ):
        """Copy trained features without modifying the merge detector."""
        config = {**merge.config, "include_head": False}
        encoder = MultimodalArborist.from_config(
            config, vision_factory=vision_factory
        )
        state = merge.state_dict()
        encoder.load_state_dict({k: state[k] for k in encoder.state_dict()})
        return cls(
            encoder=encoder,
            gnn_hidden_dim=gnn_hidden_dim,
            gnn_n_layers=gnn_n_layers,
            split_heads=split_heads,
        )

    @classmethod
    def load(cls, path, map_location="cpu", *, vision_factory=None):
        """Load a split checkpoint without requiring the original merge run."""
        state = torch.load(path, map_location=map_location, weights_only=True)
        cfg = dict(state["config"])
        kind = cfg.pop("model_type", None)
        if kind == "multimodal_arborist_split":
            encoder = MultimodalArborist.from_config(
                cfg.pop("encoder"), vision_factory=vision_factory
            )
        elif kind is None and "patch_shape" in cfg:
            # Legacy split checkpoints stored the encoder settings inline.
            head = {
                k: cfg.pop(k)
                for k in ("gnn_hidden_dim", "gnn_n_layers", "split_heads")
            }
            encoder = MultimodalEncoder(**cfg)
            cfg = head
        else:
            raise ValueError("Expected a split model checkpoint")
        model = cls(encoder=encoder, **cfg)
        model.load_state_dict(state["state_dict"])
        return model

    def forward(self, x):
        """Return one connection logit per proposal in the graph batch."""
        trees = x["tree_samples"]
        features = self.encoder(x["img"], trees)
        length = proposal_length_feature(
            trees, features.device, features.dtype
        )
        proposals = torch.cat([features, length], dim=1)
        return self.head(proposals, x["edge_index_dict"], x["n_branches"])


# --- Split head
def proposal_length_feature(tree_samples, device, dtype=torch.float32):
    """
    Log-scaled proposal length, one scalar per sample.

    Parameters
    ----------
    tree_samples : List[TreeSample]
        Samples produced by ProposalTreeFeatureExtractor.

    Returns
    -------
    torch.Tensor
        Shape (n_samples, 1), values log1p(length_in_microns).
    """
    lengths = torch.tensor(
        [s.proposal_length for s in tree_samples], device=device, dtype=dtype
    )
    return torch.log1p(lengths).unsqueeze(1)


RELATIONS = [
    ("branch", "to", "branch"),
    ("proposal", "to", "proposal"),
    ("branch", "to", "proposal"),
    ("proposal", "to", "branch"),
]


def _build_hetero_gat(out_dim, heads):
    """
    Builds a HeteroConv with GATv2Conv for every proposal/branch relation.
    Same-type relations use a single input-dim spec; cross-type relations use
    a pair so GATv2Conv can handle bipartite input.
    """
    gat_dict = {}
    for rel in RELATIONS:
        src, _, dst = rel
        if src == dst:
            conv = nn_geometric.GATv2Conv(
                -1, out_dim, dropout=0.1, heads=heads
            )
        else:
            conv = nn_geometric.GATv2Conv(
                (-1, -1),
                out_dim,
                add_self_loops=False,
                dropout=0.1,
                heads=heads,
            )
        gat_dict[rel] = conv
    return nn_geometric.HeteroConv(gat_dict)


class SplitHead(nn.Module):
    """
    Classifies proposals with GAT message passing over proposal and branch
    nodes.

    Parameters
    ----------
    in_dim : int
        Proposal embedding dimension.
    hidden_dim : int, optional
        Node embedding dimension entering the GAT. Default is 96.
    heads : int, optional
        GAT attention heads. Default is 4.
    n_layers : int, optional
        Message passing layers. Default is 3.
    """

    def __init__(self, in_dim, hidden_dim=96, heads=4, n_layers=3):
        """Instantiates a SplitHead object."""
        super().__init__()
        self.fusion = FeedForwardNet(in_dim, hidden_dim, 2)
        self.branch_relay = nn.Parameter(torch.zeros(hidden_dim))
        nn.init.normal_(self.branch_relay, std=0.02)
        self.gats = nn.ModuleList(
            [
                _build_hetero_gat(hidden_dim * heads**i, heads)
                for i in range(n_layers)
            ]
        )
        self.output = nn.Linear(hidden_dim * heads**n_layers, 1)

    def forward(self, z, edge_index_dict, n_branches):
        """
        Parameters
        ----------
        z : torch.Tensor
            Proposal embeddings, shape (N, in_dim).
        edge_index_dict : dict
            Edge indices per (src, "to", dst) relation in RELATIONS.
        n_branches : int
            Number of branch nodes.

        Returns
        -------
        torch.Tensor
            Logits of shape (N, 1).
        """
        with torch.amp.autocast("cuda", enabled=False):
            z = z.float()
            x_dict = {
                "proposal": self.fusion(z),
                "branch": self.branch_relay.to(z.dtype).expand(n_branches, -1),
            }
            for gat in self.gats:
                x_dict = gat(x_dict, edge_index_dict)
            return self.output(x_dict["proposal"])
