"""Load one brain's fragments, annotated sites and model inputs."""

import os
import random

from arborist.data.augmentation import TreeSampleTransforms
from arborist.utils.swc_loading import Reader
import numpy as np
import pandas as pd
import rustworkx as rx
from scipy.spatial import KDTree

from neuron_proofreader.fragments_graph import FragmentsGraph
from neuron_proofreader.machine_learning.image_dataloader import (
    DetectionPatchLoader,
)
from neuron_proofreader.merge_proofreading import merge_sites
from neuron_proofreader.utils import util
from neuron_proofreader.utils.graph_util import subgraph_to_tree_sample


class BrainDataset:
    """
    All data and retrieval logic for a single whole-brain dataset.

    Parameters
    ----------
    brain_id : str
        Unique identifier for this brain.
    annotated_only : bool
        If True, negatives come only from the annotated nonmerge sites and
        no random nonmerge sites are ever sampled for this brain.
    subgraph_depth : float
        Radius (in microns) used when extracting rooted subgraphs.
    cache : PatchCache, optional
        On-disk cache of image windows around sites. If it holds a site
        manifest, the merge and nonmerge sites are restored from it (so the
        nonmerge pool is fixed) instead of being loaded from "sites_prefix".
    """

    giant_component_cable_length = 30000
    random_branching_site_probability = 0.7
    max_snap_dist = 10

    def __init__(
        self,
        brain_id,
        sites_prefix,
        swcs_path,
        annotated_only=False,
        class_ratios=(0.5, 0.5),
        graph_config=None,
        img_config=None,
        max_brain_examples=None,
        random_nonmerge_site_prob=0.5,
        rebalance_classes=True,
        subgraph_depth=100,
        cache=None,
    ):
        """Initialize sampling settings and load this brain's site tables."""
        self.annotated_only = annotated_only
        self.brain_id = brain_id
        self.cache = cache
        self.class_ratios = class_ratios
        self.max_brain_examples = max_brain_examples
        self.random_nonmerge_site_prob = (
            0 if annotated_only else random_nonmerge_site_prob
        )
        self.rebalance_classes = rebalance_classes
        self.subgraph_depth = subgraph_depth

        # Load the graph and initialize lazy feature caches.
        self.graph = self.load_fragments(graph_config, swcs_path)
        self.ignore_fragments = set()
        self._branching_nodes = None
        self._all_nodes = None
        self._graph_cache = {}

        # Restore a frozen site pool or snap the original annotations.
        if cache is not None and cache.has_sites():
            sites = cache.load_sites()
            self.merge_sites = self.sites_frame(sites["merge_sites"])
            self.nonmerge_sites = self.sites_frame(sites["nonmerge_sites"])
            self.random_nonmerge_site_prob = 0
        else:
            self.merge_sites = self.load_sites(
                os.path.join(sites_prefix, "merge_sites")
            )
            self.nonmerge_sites = self.load_sites(
                os.path.join(sites_prefix, "nonmerge_sites")
            )

        # Open image data only for models that use it.
        self.patch_loader = (
            DetectionPatchLoader(self.graph, img_config, cache=cache)
            if img_config
            else None
        )

        self.set_merge_site_info()
        self.set_giant_components()

    def load_fragments(self, config, swcs_path):
        """Build the fragment graph using this brain's spatial settings."""
        graph = FragmentsGraph(
            anisotropy=config.anisotropy,
            min_cable_length=config.min_cable_length,
            node_spacing=config.node_spacing,
            prune_depth=config.prune_depth,
            use_anisotropy=config.use_anisotropy,
            verbose=config.verbose,
        )
        graph.load(swcs_path)
        return graph

    def load_sites(self, sites_prefix):
        """Read one annotation per SWC and match it to the graph."""
        swc_reader = Reader(verbose=False)
        records = [
            {"xyz": swc_dict["xyz"][0], "filename": swc_dict["swc_name"]}
            for swc_dict in swc_reader(sites_prefix)
        ]
        return self.sites_frame(records)

    def sites_frame(self, records):
        """
        Builds a site table, snapping each site to its nearest node and
        dropping sites farther than "max_snap_dist".
        """
        sites = list()
        n_far = 0
        for record in records:
            xyz = np.asarray(record["xyz"])
            dd, ii = self.kdtree.query(xyz)
            if dd > self.max_snap_dist:
                n_far += 1
                continue
            sites.append(
                {"xyz": xyz, "node": ii, "filename": record["filename"]}
            )
        if n_far:
            print(
                f"   Dropped {n_far} sites farther than "
                f"{self.max_snap_dist} from any fragment node"
            )
        return pd.DataFrame(sites, columns=["xyz", "node", "filename"])

    def set_merge_site_info(self):
        """Index known merges to exclude nearby negative candidates."""
        if len(self.merge_sites) > 0:
            xyz_arr = np.vstack(self.merge_sites["xyz"])
            self.merge_sites_kdtree = KDTree(xyz_arr)
        else:
            self.merge_sites_kdtree = None

    def set_giant_components(self):
        """
        Marks fragments with more cable than "giant_component_cable_length"
        so that random nonmerge sites are not drawn from them. A fragment
        that large is usually several neurons merged together, so a random
        site on it is likely to be an unlabeled merge. Training an
        image-only merge model on such negatives does not converge.
        """
        max_cable = self.giant_component_cable_length
        for nodes in map(list, rx.connected_components(self.graph)):
            root = util.sample_once(nodes)
            if self.cable_length(max_depth=max_cable, root=root) > max_cable:
                self.ignore_fragments.add(self.node_component_id[root])

    # --- Site Retrieval ---
    def __getitem__(self, idx):
        node, label = self.get_site(idx)
        subgraph = self.rooted_subgraph(node, self.subgraph_depth)
        _, patches = self.patch_loader(node)
        return patches, subgraph, label

    def get_example(self, idx, modality="image_graph", graph_transform=None):
        """Loads only inputs needed for modality, building TreeSample here."""
        node, label = self.get_site(idx)

        # Image only
        if modality == "image":
            _, patches = self.patch_loader(node)
            return patches, None, label

        # Graph only
        if modality == "graph":
            return None, self._load_graph_sample(node, graph_transform), label

        # Multimodal (image + graph)
        patches, graph_sample = self._load_multimodal(node, graph_transform)
        return patches, graph_sample, label

    def _can_cache_graph(self, graph_transform):
        """Returns True when fixed sites allow reusing unaugmented graphs."""
        return self.random_nonmerge_site_prob == 0 and (
            graph_transform is None
            or isinstance(graph_transform, TreeSampleTransforms)
        )

    def _load_graph_sample(self, node, graph_transform):
        """Extracts a TreeSample for node, caching fixed sites when safe."""
        # Fast path: reuse cached TreeSample
        if self._can_cache_graph(graph_transform):
            sample = self._graph_cache.get(node)
            if sample is None:
                subgraph = self.rooted_subgraph(node, self.subgraph_depth)
                sample = subgraph_to_tree_sample(subgraph, 0)
                self._graph_cache[node] = sample
            return graph_transform(sample) if graph_transform else sample

        # Extract and augment subgraph on the fly
        subgraph = self.rooted_subgraph(node, self.subgraph_depth)
        if graph_transform is not None:
            subgraph.node_xyz = graph_transform(subgraph.node_xyz)
        return subgraph_to_tree_sample(subgraph, 0)

    def _load_multimodal(self, node, graph_transform):
        """Loads image patch and TreeSample without redundant graph BFS."""
        # Fast path: reuse cached TreeSample when fixed
        if self._can_cache_graph(graph_transform):
            if node in self._graph_cache:
                _, patches = self.patch_loader(node)
                sample = self._graph_cache[node]
            else:
                _, patches, sample = self.patch_loader(
                    node, subgraph_radius=self.subgraph_depth
                )
                self._graph_cache[node] = sample
            return patches, (
                graph_transform(sample) if graph_transform else sample
            )

        # Single subgraph pass shared between mask and TreeSample
        _, patches, graph_sample = self.patch_loader(
            node,
            subgraph_radius=self.subgraph_depth,
            graph_transform=graph_transform,
        )
        return patches, graph_sample

    def get_site(self, idx):
        """Resolve a signed epoch index to a graph node and binary label."""
        if idx >= 0:
            return self.merge_sites["node"][idx], 1
        if np.random.random() < self.random_nonmerge_site_prob:
            return self.get_random_nonmerge_site()
        row = -idx - 1
        if row < len(self.nonmerge_sites):
            return self.nonmerge_sites["node"][row], 0
        return self.get_random_nonmerge_site()

    def get_random_nonmerge_site(self):
        """Favor branch points but allow uniform sampling across the graph."""
        if self._all_nodes is None:
            self._all_nodes = list(self.node_indices())
            self._branching_nodes = list(self.branching_nodes())
        use_branch = (
            np.random.random() < self.random_branching_site_probability
        )
        nodes = self._branching_nodes if use_branch else self._all_nodes

        # Bound rejection sampling on graphs with few valid negatives.
        for _ in range(101):
            node = util.sample_once(nodes or self._all_nodes)
            if self.is_valid_nonmerge_site(node):
                return node, 0
        return util.sample_once(self._all_nodes), 0

    # --- Fixed site pools ---
    def add_nonmerge_sites(self, num_sites):
        """Prepend generated negatives to the existing site table."""
        records = []
        for _ in range(num_sites):
            node, _ = self.get_random_nonmerge_site()
            records.append(
                {
                    "node": node,
                    "xyz": self.node_xyz[node],
                    "filename": "random",
                }
            )
        generated = pd.DataFrame(records)
        if len(self.nonmerge_sites):
            generated = pd.concat(
                [generated, self.nonmerge_sites], ignore_index=True
            )
        self.nonmerge_sites = generated

    def prepare_nonmerge_sites(self, mode, val_multiplier, cache_multiplier):
        """Use cached sites or freeze the appropriate pool for this split."""
        if self.cache is not None and self.cache.has_sites():
            if mode == "Val":
                self.trim_nonmerge_sites(val_multiplier)
            return

        # Validation must sample the same sites on every run.
        if mode == "Val":
            self.freeze_nonmerge_sites(val_multiplier, seed=int(self.brain_id))
        elif self.cache is not None:
            self.freeze_nonmerge_sites(cache_multiplier)
        if self.cache is not None:
            self.cache.save_sites(self.merge_sites, self.nonmerge_sites)

    def freeze_nonmerge_sites(self, neg_multiplier, seed=None):
        """
        Replaces per-epoch random negative sampling with a fixed pool of
        "neg_multiplier" nonmerge sites per merge site, so every example
        maps to a site that can be cached.
        """
        self.random_nonmerge_site_prob = 0
        target = neg_multiplier * len(self.merge_sites)
        n_add = target - len(self.nonmerge_sites)
        if self.annotated_only or n_add <= 0:
            return
        if seed is None:
            self.add_nonmerge_sites(n_add)
            return

        # Keep the fixed pool independent of the training RNG streams.
        py_state = random.getstate()
        np_state = np.random.get_state()
        try:
            random.seed(seed)
            np.random.seed(seed)
            self.add_nonmerge_sites(n_add)
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)

    def trim_nonmerge_sites(self, neg_multiplier):
        """
        Reduces a nonmerge pool restored from a cache built with a larger
        multiplier to "neg_multiplier" sites per merge site. Annotated sites
        are kept; random sites are dropped from the end so the pool stays
        fixed across runs.
        """
        n_keep = neg_multiplier * len(self.merge_sites)
        n_drop = len(self.nonmerge_sites) - n_keep
        if n_drop > 0:
            is_random = self.nonmerge_sites["filename"] == "random"
            drop = self.nonmerge_sites.index[is_random][-n_drop:]
            self.nonmerge_sites = self.nonmerge_sites.drop(drop).reset_index(
                drop=True
            )

    def is_valid_nonmerge_site(self, node):
        """Avoid likely unlabeled merges and sites near known errors."""
        if self.degree(node) > 3:
            return False
        if self.node_component_id[node] in self.ignore_fragments:
            return False
        if self._has_nearby_branching(node):
            return False
        if self.merge_sites_kdtree is None:
            return True
        dist, _ = self.merge_sites_kdtree.query(self.node_xyz[node])
        return dist >= 100

    def _has_nearby_branching(self, root, max_depth=30):
        queue = [(root, 0)]
        visited = {root}
        while queue:
            # Visit node
            i, d_i = queue.pop()
            if self.degree(i) >= 3 and i != root:
                return True

            # Update queue
            for j in self.neighbors(i):
                d_j = d_i + self.dist(i, j)
                if j not in visited and d_j < max_depth:
                    queue.append((j, d_j))
                    visited.add(j)
        return False

    # --- Epoch sampling ---
    def _epoch_sizes(self):
        """Return selected class counts and the negative candidate count."""
        n_pos = len(self.merge_sites)
        available = len(self.nonmerge_sites)
        pos_ratio, neg_ratio = self.class_ratios
        target = int(n_pos * neg_ratio / pos_ratio)

        # Reserve slots for negatives generated on demand.
        if not self.annotated_only:
            if self.random_nonmerge_site_prob > 0:
                available = max(available, target)
            elif not available:
                available = n_pos

        # Use the same capped counts for __len__ and sample_indices.
        n_neg = min(target, available) if self.rebalance_classes else available
        n_pos, n_neg = merge_sites.cap_class_counts(
            n_pos, n_neg, self.max_brain_examples
        )
        return n_pos, n_neg, available

    def sample_indices(self):
        """Draw signed row indices for get_site, negatives before positives."""
        n_pos, n_neg, available = self._epoch_sizes()
        return merge_sites.sample_live_sites(
            self.merge_sites, self.nonmerge_sites, n_pos, n_neg, available
        )

    def __getattr__(self, name):
        return getattr(self.graph, name)

    def __len__(self):
        n_pos, n_neg, _ = self._epoch_sizes()
        return n_pos + n_neg

    def __repr__(self):
        return (
            "BrainDataset("
            f"brain_id={self.brain_id}, "
            f"annotated_only={self.annotated_only}, "
            f"n_examples={len(self)}, "
            f"n_pos_examples={len(self.merge_sites)}, "
            f"n_neg_examples={len(self.nonmerge_sites)})"
        )
