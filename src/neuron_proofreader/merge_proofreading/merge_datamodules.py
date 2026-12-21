"""
Created on Tue June 26 12:00:00 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Dataset and dataloader utilities for processing merge site data to train a
model to detect merge errors.

Architecture
------------
BrainDataset
    Owns all data for a single brain: fragment graph, GT graph, image/
    segmentation readers, merge-site KD-tree, and the slice of
    merge_sites_df that belongs to this brain. Handles all per-brain
    positive/negative site retrieval.

BrainDatasetCollection
    Holds an ordered list of BrainDataset objects. Routes global indices to
    the correct brain and is the object handed to ThreadedDataLoader.

ThreadedDataLoader
    Custom DataLoader that uses multithreading to fetch image patches from
    cloud storage and assemble batches.
"""

from collections import deque
from scipy.spatial import KDTree
from concurrent.futures import ThreadPoolExecutor
from torch.utils.data import Dataset, DataLoader

import numpy as np
import os
import random
import pandas as pd
import rustworkx as rx
import torch

from neuron_proofreader.machine_learning.image_dataloader import (
    DetectionPatchLoader as PatchLoader,
)
from neuron_proofreader.machine_learning.patch_cache import PatchCache
from neuron_proofreader.fragments_graph import FragmentsGraph
from arborist.data.augmentation import TreeSampleTransforms
from arborist.utils.swc_loading import Reader
from neuron_proofreader.utils import io_util, ml_util, util
from neuron_proofreader.utils.graph_util import subgraph_to_tree_sample


# -- Datasets ---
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
        # Instance attributes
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

        # Core data structures
        self.graph = self.load_fragments(graph_config, swcs_path)
        self.ignore_fragments = set()
        self._branching_nodes = None
        self._all_nodes = None
        self._tree_cache = {}
        self.merge_sites_kdtree = None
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
        self.patch_loader = (
            PatchLoader(self.graph, img_config, cache=cache)
            if img_config
            else None
        )

        self.set_merge_site_info()
        self.set_giant_components()

    def load_fragments(self, config, swcs_path):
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
            return None, self._load_tree(node, graph_transform), label

        # Multimodal (image + graph)
        patches, tree = self._load_multimodal(node, graph_transform)
        return patches, tree, label

    def _can_cache_tree(self, graph_transform):
        """Returns True when fixed sites allow reusing unaugmented trees."""
        return self.random_nonmerge_site_prob == 0 and (
            graph_transform is None
            or isinstance(graph_transform, TreeSampleTransforms)
        )

    def _load_tree(self, node, graph_transform):
        """Extracts a TreeSample for node, caching fixed sites when safe."""
        # Fast path: reuse cached TreeSample
        if self._can_cache_tree(graph_transform):
            tree = self._tree_cache.get(node)
            if tree is None:
                subgraph = self.rooted_subgraph(node, self.subgraph_depth)
                tree = subgraph_to_tree_sample(subgraph, 0)
                self._tree_cache[node] = tree
            return graph_transform(tree) if graph_transform else tree

        # Extract and augment subgraph on the fly
        subgraph = self.rooted_subgraph(node, self.subgraph_depth)
        if graph_transform is not None:
            subgraph.node_xyz = graph_transform(subgraph.node_xyz)
        return subgraph_to_tree_sample(subgraph, 0)

    def _load_multimodal(self, node, graph_transform):
        """Loads image patch and TreeSample without redundant graph BFS."""
        # Fast path: reuse cached TreeSample when fixed
        if self._can_cache_tree(graph_transform):
            if node in self._tree_cache:
                _, patches = self.patch_loader(node)
                tree = self._tree_cache[node]
            else:
                _, patches, tree = self.patch_loader(
                    node, subgraph_radius=self.subgraph_depth
                )
                self._tree_cache[node] = tree
            return patches, graph_transform(tree) if graph_transform else tree

        # Single subgraph pass shared between mask and TreeSample
        _, patches, tree = self.patch_loader(
            node,
            subgraph_radius=self.subgraph_depth,
            graph_transform=graph_transform,
        )
        return patches, tree

    def get_site(self, idx):
        if idx >= 0:
            return self.merge_sites["node"][idx], 1
        elif np.random.random() < self.random_nonmerge_site_prob:
            return self.get_random_nonmerge_site()
        elif -idx - 1 < len(self.nonmerge_sites):
            return self.nonmerge_sites["node"][-idx - 1], 0
        else:
            return self.get_random_nonmerge_site()

    def get_random_nonmerge_site(self):
        # Set sample space
        use_br = np.random.random() < self.random_branching_site_probability
        if self._all_nodes is None:
            self._all_nodes = list(self.node_indices())
            self._branching_nodes = list(self.branching_nodes())
        nodes = self._branching_nodes if use_br else self._all_nodes
        nodes = nodes or self._all_nodes

        # Sample node
        n_attempts = 0
        while True:
            # Sample node
            node = util.sample_once(nodes)
            if self.is_valid_nonmerge_site(node):
                return node, 0

            # Try again
            n_attempts += 1
            if n_attempts > 100:
                return util.sample_once(self._all_nodes), 0

    # --- Helpers ---
    def add_nonmerge_sites(self, num_sites):
        # Generate sites
        new_sites = list()
        for _ in range(num_sites):
            node, _ = self.get_random_nonmerge_site()
            site = {
                "node": node,
                "xyz": self.node_xyz[node],
                "filename": "random",
            }
            new_sites.append(site)

        # Add sites to existing
        if len(self.nonmerge_sites) > 0:
            df = pd.DataFrame(new_sites)
            self.nonmerge_sites = pd.concat(
                [df, self.nonmerge_sites], ignore_index=True
            )
        else:
            self.nonmerge_sites = pd.DataFrame(new_sites)

    def freeze_nonmerge_sites(self, neg_multiplier, seed=None):
        """
        Replaces per-epoch random negative sampling with a fixed pool of
        "neg_multiplier" nonmerge sites per merge site, so every example
        maps to a site that can be cached.
        """
        if not self.annotated_only:
            n_target = neg_multiplier * len(self.merge_sites)
            n_add = n_target - len(self.nonmerge_sites)
            if n_add > 0:
                if seed is None:
                    self.add_nonmerge_sites(n_add)
                else:
                    py_state, np_state = random.getstate(), np.random.get_state()
                    random.seed(seed)
                    np.random.seed(seed)
                    try:
                        self.add_nonmerge_sites(n_add)
                    finally:
                        random.setstate(py_state)
                        np.random.set_state(np_state)
        self.random_nonmerge_site_prob = 0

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
        # Reject if high-degree
        if self.degree(node) > 3:
            return False

        # Reject if node belongs to a giant fragment
        if self.node_component_id[node] in self.ignore_fragments:
            return False

        # Reject if branching and near another branching node
        if self._has_nearby_branching(node):
            return False

        # Reject if near merge site
        if self.merge_sites_kdtree is not None:
            dd, _ = self.merge_sites_kdtree.query(self.node_xyz[node])
            if dd < 100:
                return False

        # Site is valid
        return True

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

    def _num_neg_candidates(self):
        n_neg = len(self.nonmerge_sites)
        if self.annotated_only:
            return n_neg
        if self.random_nonmerge_site_prob > 0:
            pos_ratio, neg_ratio = self.class_ratios
            n_target = int(len(self.merge_sites) * neg_ratio / pos_ratio)
            return max(n_neg, n_target)
        return n_neg or len(self.merge_sites)

    def _class_sizes(self):
        """
        Number of positive and negative examples per epoch (before the
        per-brain cap), plus the size of the negative candidate pool.
        """
        n_pos = len(self.merge_sites)
        n_neg = self._num_neg_candidates()
        pos_ratio, neg_ratio = self.class_ratios
        n_target_neg = min(int(n_pos * neg_ratio / pos_ratio), n_neg)
        n_neg_used = n_target_neg if self.rebalance_classes else n_neg
        return n_pos, n_neg_used, n_neg

    def _list_indices(self):
        n_pos, n_neg_used, n_neg = self._class_sizes()

        # Apply per-brain cap: subsample both classes proportionally each epoch
        n_pos_used = n_pos
        if self.max_brain_examples is not None and n_pos + n_neg_used > self.max_brain_examples:
            scale = self.max_brain_examples / (n_pos + n_neg_used)
            n_pos_used = max(1, int(n_pos * scale))
            n_neg_used = self.max_brain_examples - n_pos_used

        pos_idxs = np.random.choice(n_pos, size=n_pos_used, replace=False)
        neg_idxs = self._sample_neg_indices(n_neg_used, n_neg)
        return np.concatenate((-neg_idxs - 1, pos_idxs))

    def _sample_neg_indices(self, n_neg_used, n_neg, annotated_frac=0.7):
        """Draws ~70% annotated and ~30% random negatives, filling shortfalls from the other pool."""
        if len(self.nonmerge_sites) == 0 or n_neg_used >= n_neg:
            return np.random.choice(n_neg, size=n_neg_used, replace=False)

        is_annotated = (self.nonmerge_sites["filename"] != "random").to_numpy()
        annotated = np.flatnonzero(is_annotated)
        random_pool = np.concatenate([
            np.flatnonzero(~is_annotated),
            np.arange(len(self.nonmerge_sites), n_neg),
        ])

        n_ann = min(len(annotated), int(round(annotated_frac * n_neg_used)))
        n_rand = min(len(random_pool), n_neg_used - n_ann)
        n_ann = min(len(annotated), n_neg_used - n_rand)

        chosen = []
        if n_ann > 0:
            chosen.append(np.random.choice(annotated, size=n_ann, replace=False))
        if n_rand > 0:
            chosen.append(np.random.choice(random_pool, size=n_rand, replace=False))
        return np.concatenate(chosen) if chosen else np.empty(0, dtype=np.int64)

    def __getattr__(self, name):
        return getattr(self.graph, name)

    def __len__(self):
        n_pos, n_neg_used, _ = self._class_sizes()
        total = n_pos + n_neg_used
        if self.max_brain_examples is not None:
            total = min(total, self.max_brain_examples)
        return total

    def __repr__(self):
        return (
            f"BrainDataset("
            f"brain_id={self.brain_id}, "
            f"annotated_only={self.annotated_only}, "
            f"n_examples={len(self)}, "
            f"n_pos_examples={len(self.merge_sites)}, "
            f"n_neg_examples={len(self.nonmerge_sites)})"
        )


class BrainDatasetCollection(Dataset):
    """
    An ordered collection of BrainDataset objects that presents a unified
    Dataset interface to MergeSiteDataLoader.

    Global indices are mapped to (brain_idx, local_idx) pairs via a flat
    index table built from each brain's _list_indices(). The BrainDataset
    handles all site dispatch and retrieval internally.

    Parameters
    ----------
    datasets : List[BrainDataset]
        One BrainDataset per brain.
    """

    def __init__(self, datasets):
        self.datasets = datasets
        self._index_table = self._build_index_table()

    def _build_index_table(self):
        """
        Builds a flat list of (brain_idx, local_idx) pairs by concatenating
        each brain's _list_indices(). Rebuilt whenever the collection changes.

        Returns
        -------
        table : List[Tuple[int, int]]
        """
        table = []
        for b_idx, bd in enumerate(self.datasets):
            for local_idx in bd._list_indices():
                table.append((b_idx, int(local_idx)))
        return table

    def save_val_summary(self, output_dir):
        """
        Saves a summary of the validation dataset to a CSV file.

        Parameters
        ----------
        output_dir : str
            Directory to save the CSV file in.
        """
        rows = list()
        for bd in self.datasets:
            for label, sites in [("merge", bd.merge_sites), ("nonmerge", bd.nonmerge_sites)]:
                for _, row in sites.iterrows():
                    rows.append(
                        {
                            "brain_id": bd.brain_id,
                            "swc_name": row["filename"],
                            "xyz": row["xyz"],
                            "label": label,
                        }
                    )
        pd.DataFrame(rows).to_csv(
            os.path.join(output_dir, "val_summary.csv"), index=False
        )

    def save_config(self, path):
        """
        Saves per-brain dataset parameters to a JSON file.

        Parameters
        ----------
        path : str
            Destination file path.
        """
        config = [
            {
                "brain_id": bd.brain_id,
                "annotated_only": bd.annotated_only,
                "class_ratios": list(bd.class_ratios),
                "rebalance_classes": bd.rebalance_classes,
                "random_nonmerge_site_prob": bd.random_nonmerge_site_prob,
                "subgraph_depth": bd.subgraph_depth,
                "n_merge_sites": len(bd.merge_sites),
                "n_nonmerge_sites": len(bd.nonmerge_sites),
                "n_examples": len(bd),
            }
            for bd in self.datasets
        ]
        io_util.write_json(path, config)

    # --- Dataset Interface ---
    def __len__(self):
        """
        Gets the number of examples in the dataset.

        Returns
        -------
        int
            Number of examples in the dataset.
        """
        return len(self._index_table)

    def __getitem__(self, idx):
        """
        Gets one example: (patches, subgraph, label).

        Parameters
        ----------
        idx : int
            Index into the flat index table.

        Returns
        -------
        ...
        """
        b_idx, local_idx = self._index_table[idx]
        return self.datasets[b_idx][local_idx]

    def get_example(self, idx, modality="image_graph", graph_transform=None):
        """Routes an index to the owning brain's get_example."""
        b_idx, local_idx = self._index_table[idx]
        return self.datasets[b_idx].get_example(
            local_idx, modality=modality, graph_transform=graph_transform
        )

    def __repr__(self):
        return (
            f"BrainDatasetCollection("
            f"n_brains={len(self.datasets)}, "
            f"n_examples={len(self)})"
        )

    def get_idxs(self):
        """
        Returns shuffleable indices over the full index table.

        Returns
        -------
        numpy.ndarray
            Indices over the full index table.
        """
        return np.arange(len(self._index_table))


# --- DataLoader ---
class ThreadedDataLoader(DataLoader):

    max_workers = 6
    _VALID_MODALITIES = {"image", "graph", "image_graph"}

    def __init__(
        self,
        dataset,
        batch_size=32,
        graph_transform=None,
        modality="image",
        sampler=None,
        shuffle=True,
        prefetch=32,
    ):
        # Check that modality is valid
        if modality not in self._VALID_MODALITIES:
            raise ValueError(
                f"modality must be one of {self._VALID_MODALITIES}, "
                f"got {modality!r}."
            )

        # Call parent class
        super().__init__(dataset, batch_size=batch_size, sampler=sampler)

        # Instance attributes
        self.graph_transform = graph_transform
        self.modality = modality
        self.shuffle = shuffle
        self.prefetch = prefetch

        # Cap intra-op torch threads so worker threads doing F.interpolate
        # resizing do not oversubscribe CPU cores.
        torch.set_num_threads(1)

        # Pre-allocated buffers (reused each batch to avoid repeated malloc)
        if modality != "graph":
            patch_shape = dataset.datasets[0].patch_loader.patch_shape
            self.img_shape = (2,) + patch_shape
            self._x_buf = np.empty(
                (batch_size,) + self.img_shape, dtype=np.float32
            )
        else:
            self.img_shape = None
            self._x_buf = None
        self._y_buf = np.empty((batch_size, 1), dtype=np.float32)

    def __iter__(self):
        # Subroutines
        def submit_batch(executor, batch_idxs):
            return [
                executor.submit(
                    self.dataset.get_example,
                    idx,
                    self.modality,
                    self.graph_transform,
                )
                for idx in batch_idxs
            ]

        # Main
        n_workers = min(self.max_workers, max(1, self.prefetch))
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            # Start prefetching
            batch_iter = self.create_batch_iter()
            pending_batches = deque()
            for _ in range(self.prefetch):
                try:
                    batch_idxs = next(batch_iter)
                    pending_batches.append(submit_batch(executor, batch_idxs))
                except StopIteration:
                    break

            # Process batches and submit new jobs
            while pending_batches:
                # Get ready batch
                futures = pending_batches.popleft()

                # Submit new batch
                try:
                    batch_idxs = next(batch_iter)
                    pending_batches.append(submit_batch(executor, batch_idxs))
                except StopIteration:
                    pass

                yield self.assemble_batch(futures)

    def assemble_batch(self, futures):
        # Collect worker outputs into pre-allocated buffers
        n = len(futures)
        y = self._y_buf[:n]
        imgs = None if self._x_buf is None else self._x_buf[:n]
        tree_samples = []
        for i, future in enumerate(futures):
            patch, tree, y[i] = future.result()
            if imgs is not None:
                imgs[i] = patch
            if tree is not None:
                tree_samples.append(tree)

        # Convert labels and pin on CUDA for async host-to-device transfer
        y = self._to_tensor(y)
        if self.modality == "graph":
            return tree_samples, y

        # Convert image batch and pack multimodal output
        imgs = self._to_tensor(imgs)
        if self.modality == "image":
            return imgs, y
        batch = ml_util.TensorDict({"img": imgs, "tree_sample": tree_samples})
        return batch, y

    @staticmethod
    def _to_tensor(arr):
        """Converts a NumPy batch buffer to a tensor, pinned on CUDA."""
        tensor = torch.from_numpy(arr)
        return tensor.pin_memory() if torch.cuda.is_available() else tensor

    # --- Helpers ---
    def create_batch_iter(self):
        # Set indices
        self.dataset._index_table = self.dataset._build_index_table()
        idxs = self.dataset.get_idxs()
        if self.shuffle:
            np.random.shuffle(idxs)

        # Form groups
        batch_idx_groups = [
            idxs[start : min(start + self.batch_size, len(idxs))]
            for start in range(0, len(idxs), self.batch_size)
        ]
        return iter(batch_idx_groups)


# --- Sites Loading ---
def create_dataset_collection(
    brain_ids,
    dataset_mode,
    img_prefixes_path,
    sites_root_path,
    swcs_root_path,
    annotated_only_ids=(),
    class_ratios=(0.5, 0.5),
    graph_config=None,
    img_config=None,
    max_brain_examples=None,
    random_nonmerge_site_prob=0.5,
    subgraph_depth=100,
    val_neg_multiplier=5,
    cache_dir=None,
    cache_neg_multiplier=5,
):
    """
    cache_dir : str, optional
        Root of an on-disk image patch cache (see PatchCache). When set, the
        nonmerge pool of each training brain is frozen to
        "cache_neg_multiplier" sites per merge site and recorded in the
        cache, so every example is cacheable and later runs see the same
        sites. Default is None.
    """
    # Set parameters based on mode
    print(f"\nLoading {dataset_mode} Dataset...")
    assert dataset_mode in ["Train", "Val"]
    if dataset_mode == "Train":
        rebalance_classes = True
    else:
        random_nonmerge_site_prob = 0
        rebalance_classes = False

    # img_config is None for graph-only datasets
    if img_config is not None:
        if dataset_mode == "Train":
            img_config.set_train_mode()
        else:
            img_config.set_val_mode()

    # Load image prefixes
    bucket, root_prefix = io_util.parse_cloud_path(sites_root_path)
    img_prefixes = io_util.read_json(img_prefixes_path)

    # Iterate over brains
    datasets = list()
    for i, brain_id in enumerate(brain_ids, start=1):
        # Extract dataset info
        if img_config is not None:
            img_config.set_img_path(os.path.join(img_prefixes[brain_id], "0"))
        segmentation_id = get_segmentation_id(sites_root_path, brain_id)
        sites_path = os.path.join(sites_root_path, brain_id, segmentation_id)
        swcs_path = os.path.join(
            swcs_root_path, brain_id, segmentation_id, "fragments", "world"
        )

        # Add dataset
        print(f"   \nBrain ID [{i}/{len(brain_ids)}]: {brain_id}")
        cache = None
        if cache_dir is not None:
            cache = PatchCache(cache_dir, brain_id, PatchLoader.max_voxel_shift)
        dataset = BrainDataset(
            brain_id,
            sites_path,
            swcs_path,
            annotated_only=brain_id in annotated_only_ids,
            class_ratios=class_ratios,
            graph_config=graph_config,
            img_config=img_config,
            max_brain_examples=max_brain_examples if rebalance_classes else None,
            subgraph_depth=subgraph_depth,
            random_nonmerge_site_prob=random_nonmerge_site_prob,
            rebalance_classes=rebalance_classes,
            cache=cache,
        )

        # Fix the nonmerge pool unless it was restored from the cache
        if cache is None or not cache.has_sites():
            if dataset_mode == "Val":
                dataset.freeze_nonmerge_sites(val_neg_multiplier, seed=int(brain_id))
            elif cache is not None:
                dataset.freeze_nonmerge_sites(cache_neg_multiplier)
            if cache is not None:
                cache.save_sites(dataset.merge_sites, dataset.nonmerge_sites)
        elif dataset_mode == "Val":
            dataset.trim_nonmerge_sites(val_neg_multiplier)
        print(dataset)

        # Add dataset to collection
        datasets.append(dataset)
    return BrainDatasetCollection(datasets)


def get_segmentation_id(sites_path, brain_id):
    brain_sites_path = os.path.join(sites_path, brain_id)
    subprefixes = io_util.list_gcs_subprefixes(brain_sites_path)
    assert len(subprefixes) == 1
    return subprefixes[0].split("/")[-2]
