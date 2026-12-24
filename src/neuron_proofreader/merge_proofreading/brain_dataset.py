"""Load one brain's fragments and prepare fixed sites for merge staging."""

from __future__ import annotations

import os
import random

from arborist.utils.swc_loading import Reader
import numpy as np
import pandas as pd
from scipy.spatial import KDTree

from neuron_proofreader.configs import GraphConfig
from neuron_proofreader.fragments_graph import FragmentsGraph


class BrainDataset:
    """A fragment graph with merge and nonmerge sites snapped to its nodes."""

    max_snap_dist = 10

    def __init__(
        self,
        brain_id: str,
        sites_prefix: str,
        swcs_path: str,
        *,
        graph_config: GraphConfig,
        annotated_only: bool = False,
    ):
        """Load fragments and annotations without reading image data."""
        self.brain_id = brain_id
        self.annotated_only = annotated_only
        self.graph = FragmentsGraph(
            anisotropy=graph_config.anisotropy,
            min_cable_length=graph_config.min_cable_length,
            node_spacing=graph_config.node_spacing,
            prune_depth=graph_config.prune_depth,
            use_anisotropy=graph_config.use_anisotropy,
            verbose=graph_config.verbose,
        )
        self.graph.load(swcs_path)

        # Both annotation sets use the same fragment coordinates.
        self.merge_sites = self._load_sites(
            os.path.join(sites_prefix, "merge_sites")
        )
        self.nonmerge_sites = self._load_sites(
            os.path.join(sites_prefix, "nonmerge_sites")
        )

    def _load_sites(self, path: str) -> pd.DataFrame:
        """Snap the first point of each SWC to its nearest fragment node."""
        swcs = Reader(verbose=False)(path)
        xyz = [swc["xyz"][0] for swc in swcs]
        dists, nodes = self.graph.kdtree.query(np.asarray(xyz).reshape(-1, 3))

        # Retain the annotation coordinates and the reader's site order.
        sites = pd.DataFrame(
            {
                "xyz": xyz,
                "node": nodes,
                "filename": [swc["swc_name"] for swc in swcs],
            }
        )
        keep = dists <= self.max_snap_dist
        if not keep.all():
            print(
                f"{self.brain_id}: dropped {(~keep).sum()} sites farther than "
                f"{self.max_snap_dist} µm from any fragment node"
            )
        return sites.loc[keep].reset_index(drop=True)

    def freeze_nonmerge_sites(
        self, neg_multiplier: int, seed: int | None = None
    ) -> None:
        """Keep all annotations and fill any shortfall with fixed negatives."""
        target = neg_multiplier * len(self.merge_sites)
        n_add = target - len(self.nonmerge_sites)
        if self.annotated_only or n_add <= 0:
            return

        # Build sampling indexes only for brains needing extra negatives.
        sampler = _NonmergeSampler(self.graph, self.merge_sites, seed)
        nodes = [sampler.sample_node() for _ in range(n_add)]
        generated = pd.DataFrame(
            {
                "node": nodes,
                "xyz": list(self.graph.node_xyz[nodes]),
                "filename": "random",
            }
        )

        # Generated negatives precede annotated ones in staged packs.
        if not self.nonmerge_sites.empty:
            generated = pd.concat(
                [generated, self.nonmerge_sites], ignore_index=True
            )
        self.nonmerge_sites = generated


class _NonmergeSampler:
    """Sample branch-biased negatives away from known or likely merges."""

    max_cable_length_um = 30_000
    min_merge_dist_um = 100
    min_fork_dist_um = 30
    branch_probability = 0.7

    def __init__(
        self,
        graph: FragmentsGraph,
        merge_sites: pd.DataFrame,
        seed: int | None,
    ):
        self.graph = graph
        self.nodes = list(graph.node_indices())
        self.branches = graph.branching_nodes() or self.nodes
        self.merge_kdtree = KDTree(np.stack(merge_sites["xyz"]))
        self.on_giant_fragment = (
            graph.node_cable_lengths() > self.max_cable_length_um
        )

        # Preserve the two sampling streams without reseeding training code.
        self.branch_rng = np.random.RandomState(seed)
        self.node_rng = random.Random(seed)

    def sample_node(self) -> int:
        """Favor branch points, with bounded retries on sparse graphs."""
        use_branch = self.branch_rng.random() < self.branch_probability
        nodes = self.branches if use_branch else self.nodes
        for _ in range(101):
            node = self.node_rng.choice(nodes)
            if self._is_valid(node):
                return node
        return self.node_rng.choice(self.nodes)

    def _is_valid(self, node: int) -> bool:
        """Exclude giant fragments, nearby merges and neighboring forks."""
        graph = self.graph
        if self.on_giant_fragment[node] or graph.degree(node) > 3:
            return False
        dist, _ = self.merge_kdtree.query(graph.node_xyz[node])
        if dist < self.min_merge_dist_um:
            return False
        return not any(
            i != node and graph.degree(i) >= 3
            for i in graph.nodes_within_distance(node, self.min_fork_dist_um)
        )
