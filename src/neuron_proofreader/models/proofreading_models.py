"""
Created on Fri Aug 15 12:00:00 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Merge detection and split correction heads for MultimodalArborist.
"""

from collections.abc import Mapping

from arborist.models.transformer import BaseModel
import torch
import torch.nn as nn
from torch_geometric import nn as nn_geometric

from neuron_proofreader.models.encoders import MultimodalEncoder
from neuron_proofreader.models.multimodal_arborist import (
    MultimodalArborist,
    MultimodalFeatures,
    unpack_checkpoint,
)
from neuron_proofreader.utils.ml_util import FeedForwardNet

# GATv2Conv layers are lazy, so checkpoints may hold uninitialized parameters.
torch.serialization.add_safe_globals(
    [torch.nn.parameter.UninitializedParameter]
)


class ProofreadingModel(BaseModel):
    """Common encoder construction, fine-tuning and task checkpoint I/O."""

    modality = "image_graph"

    def __init__(self, patch_shape, encoder, **encoder_kwargs):
        """Use the supplied encoder or build one from patch settings."""
        super().__init__()
        if encoder is None:
            if patch_shape is None:
                raise ValueError("Provide an encoder or patch_shape")
            encoder = MultimodalArborist.from_patch_shape(
                patch_shape, **encoder_kwargs
            )
        elif patch_shape is not None or encoder_kwargs:
            raise ValueError("An encoder already defines its input settings")

        self.encoder = encoder
        self._backbones_frozen = False
        if isinstance(encoder, MultimodalEncoder):
            self.config = dict(encoder.config)
        else:
            self.config = {
                "model_type": self.model_type,
                "encoder": encoder.config,
            }

    # --- Fine-tuning ---
    def _backbone_modules(self):
        """Modules initialized from unimodal pretraining."""
        return self.encoder.vision, self.encoder.arborist

    def backbone_parameters(self):
        """Yield pretrained parameters for the lower learning rate."""
        for module in self._backbone_modules():
            yield from module.parameters()

    def fusion_parameters(self):
        """Yield interaction layers and newly initialized task parameters."""
        backbone_ids = {id(p) for p in self.backbone_parameters()}
        for param in self.parameters():
            if id(param) not in backbone_ids:
                yield param

    def set_backbones_frozen(self, frozen: bool) -> None:
        """Freeze pretrained weights and their batch statistics together."""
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
    @classmethod
    def load(cls, path, map_location="cpu", *, vision_factory=None):
        """Restore this task's encoder and head from one checkpoint."""
        state = torch.load(path, map_location=map_location, weights_only=True)
        return cls.from_checkpoint(state, vision_factory=vision_factory)

    @classmethod
    def from_checkpoint(cls, state, *, vision_factory=None):
        """Restore a task without reading its checkpoint twice."""
        cfg, weights = unpack_checkpoint(state)
        kind = cfg.pop("model_type", None)
        if kind == cls.model_type:
            encoder = MultimodalArborist.from_config(
                cfg.pop("encoder"), vision_factory=vision_factory
            )
            model = cls(encoder=encoder, **cfg)
        elif kind is None and "patch_shape" in cfg:
            # Older concatenation models stored encoder settings inline.
            head = {
                k: cfg.pop(k)
                for k in ("gnn_hidden_dim", "gnn_n_layers", "split_heads")
                if k in cfg
            }
            model = cls(encoder=MultimodalEncoder(**cfg), **head)
        else:
            raise ValueError(f"Expected {cls.model_type}, got {kind!r}")
        model.load_state_dict(weights)
        return model


class MergeHead(nn.Module):
    """Learn a residual correction to two pretrained classifier logits."""

    def __init__(self, img_dim, tree_dim, feature_dim, dropout):
        """Start at the mean of the image and tree logits."""
        super().__init__()
        self.img_drop = nn.Dropout(dropout)
        self.img_head = nn.Linear(img_dim, 1)
        self.tree_head = nn.Linear(tree_dim, 1)
        self.fusion_weights = nn.Parameter(torch.tensor([0.5, 0.5]))
        self.fusion_head = nn.Sequential(
            nn.Linear(feature_dim, 2 * tree_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * tree_dim, 1),
        )
        nn.init.zeros_(self.fusion_head[-1].weight)
        nn.init.zeros_(self.fusion_head[-1].bias)

    def forward(self, features: MultimodalFeatures):
        """Return the combined logit and the two auxiliary logits."""
        with torch.amp.autocast("cuda", enabled=False):
            img = self.img_head(self.img_drop(features.img))
            tree = self.tree_head(features.tree)
            fused = (
                self.fusion_weights[0] * img
                + self.fusion_weights[1] * tree
                + self.fusion_head(features.fused)
            )
            return fused, img, tree


class MergeModel(ProofreadingModel):
    """Score merge sites with a residual classification head."""

    model_type = "multimodal_arborist_merge"

    def __init__(
        self, patch_shape=None, dropout=None, *, encoder=None, **encoder_kwargs
    ):
        """Attach only the merge readouts to the encoder."""
        if dropout is not None:
            encoder_kwargs["dropout"] = dropout
        super().__init__(patch_shape, encoder, **encoder_kwargs)
        encoder = self.encoder
        if isinstance(encoder, MultimodalEncoder):
            self.drop = nn.Dropout(encoder.config["dropout"])
            self.head = FeedForwardNet(encoder.embed_dim, 1, 3)
        else:
            self.head = MergeHead(
                encoder.vision.feature_dim,
                encoder.arborist.embed_dim,
                encoder.feature_dim,
                encoder.config["dropout"],
            )

    def _backbone_modules(self):
        """Freeze the pretrained classifiers with their encoders."""
        modules = super()._backbone_modules()
        if isinstance(self.head, MergeHead):
            return (
                *modules,
                self.head.img_drop,
                self.head.img_head,
                self.head.tree_head,
            )
        return modules

    def forward(self, x, tree_samples=None):
        """Accept a proofreader batch or an image tensor and trees."""
        if isinstance(x, Mapping):
            x, tree_samples = x["img"], x["tree_sample"]
        if isinstance(self.encoder, MultimodalEncoder):
            return self.head(self.drop(self.encoder(x, tree_samples)))
        return self.forward_with_aux(x, tree_samples)[0]

    def forward_with_aux(self, img, tree_samples):
        """Expose the auxiliary logits for unimodal training losses."""
        return self.head(self.encoder(img, tree_samples))


class SplitModel(ProofreadingModel):
    """Score proposed connections with a proposal graph attention head."""

    model_type = "multimodal_arborist_split"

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
        """Attach only the split head, with one extra gap-length input."""
        super().__init__(patch_shape, encoder, **encoder_kwargs)
        self.config.update(
            gnn_hidden_dim=gnn_hidden_dim,
            gnn_n_layers=gnn_n_layers,
            split_heads=split_heads,
        )
        dim = (
            self.encoder.embed_dim
            if isinstance(self.encoder, MultimodalEncoder)
            else self.encoder.feature_dim
        )
        self.head = SplitHead(
            dim + 1,
            hidden_dim=gnn_hidden_dim,
            heads=split_heads,
            n_layers=gnn_n_layers,
        )

    def forward(self, x):
        """Return one connection logit per proposal in the graph batch."""
        trees = x["tree_samples"]
        features = self.encoder(x["img"], trees)
        if isinstance(features, MultimodalFeatures):
            features = features.fused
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
