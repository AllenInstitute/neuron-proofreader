"""Combine brain datasets and stream minibatches for merge detection.

BrainDataset remains importable here for existing training scripts. Site
selection lives in merge_sites, and individual examples in brain_dataset.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from neuron_proofreader.machine_learning.image_dataloader import (
    DetectionPatchLoader,
)
from neuron_proofreader.machine_learning.patch_cache import PatchCache
from neuron_proofreader.merge_proofreading.brain_dataset import BrainDataset
from neuron_proofreader.utils import io_util, ml_util


class BrainDatasetCollection(Dataset):
    """Route global indices to one brain and its signed local site index."""

    def __init__(self, datasets):
        """Build the initial index table across all brains."""
        self.datasets = datasets
        self.resample()

    def resample(self):
        """Draw the next epoch's sites independently for each brain."""
        self._index_table = [
            (brain_idx, int(site_idx))
            for brain_idx, brain in enumerate(self.datasets)
            for site_idx in brain.sample_indices()
        ]

    def save_val_summary(self, output_dir):
        """Save validation coordinates and labels in brain and site order."""
        rows = []
        for brain in self.datasets:
            for label, sites in [
                ("merge", brain.merge_sites),
                ("nonmerge", brain.nonmerge_sites),
            ]:
                rows.extend(
                    {
                        "brain_id": brain.brain_id,
                        "swc_name": site.filename,
                        "xyz": site.xyz,
                        "label": label,
                    }
                    for site in sites.itertuples(index=False)
                )
        pd.DataFrame(rows).to_csv(
            os.path.join(output_dir, "val_summary.csv"), index=False
        )

    def save_config(self, path):
        """Save the site counts and sampling settings for each brain."""
        config = [
            {
                "brain_id": brain.brain_id,
                "annotated_only": brain.annotated_only,
                "class_ratios": list(brain.class_ratios),
                "rebalance_classes": brain.rebalance_classes,
                "random_nonmerge_site_prob": brain.random_nonmerge_site_prob,
                "subgraph_depth": brain.subgraph_depth,
                "n_merge_sites": len(brain.merge_sites),
                "n_nonmerge_sites": len(brain.nonmerge_sites),
                "n_examples": len(brain),
            }
            for brain in self.datasets
        ]
        io_util.write_json(path, config)

    def __len__(self):
        return len(self._index_table)

    def __getitem__(self, idx):
        brain_idx, local_idx = self._index_table[idx]
        return self.datasets[brain_idx][local_idx]

    def get_example(self, idx, modality="image_graph", graph_transform=None):
        """Load the requested modalities from the brain owning this site."""
        brain_idx, local_idx = self._index_table[idx]
        return self.datasets[brain_idx].get_example(
            local_idx, modality=modality, graph_transform=graph_transform
        )

    def __repr__(self):
        return (
            "BrainDatasetCollection("
            f"n_brains={len(self.datasets)}, "
            f"n_examples={len(self)})"
        )

    def get_idxs(self):
        """Return shuffleable indices over the current epoch."""
        return np.arange(len(self))


class ThreadedDataLoader(DataLoader):
    """Prefetch image, graph or paired examples in minibatch order."""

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
        """Configure modality, prefetch depth and reusable batch buffers."""
        if modality not in self._VALID_MODALITIES:
            raise ValueError(
                f"modality must be one of {self._VALID_MODALITIES}, "
                f"got {modality!r}."
            )

        super().__init__(dataset, batch_size=batch_size, sampler=sampler)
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
        """Keep a bounded queue of batches, refilling before assembly."""
        n_workers = min(self.max_workers, max(1, self.prefetch))
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            batches = (
                self._submit_batch(executor, idxs)
                for idxs in self.create_batch_iter()
            )
            pending = deque(islice(batches, self.prefetch))
            while pending:
                futures = pending.popleft()
                next_batch = next(batches, None)
                if next_batch is not None:
                    pending.append(next_batch)
                yield self.assemble_batch(futures)

    def _submit_batch(self, executor, idxs):
        """Load and transform examples concurrently, retaining input order."""
        return [
            executor.submit(
                self.dataset.get_example,
                idx,
                self.modality,
                self.graph_transform,
            )
            for idx in idxs
        ]

    def assemble_batch(self, futures):
        """Collect the requested modalities and labels for one minibatch."""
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
        """Resample once per epoch, then optionally shuffle across brains."""
        self.dataset.resample()
        idxs = self.dataset.get_idxs()
        if self.shuffle:
            np.random.shuffle(idxs)

        # Yield the final partial batch without materializing every slice.
        for start in range(0, len(idxs), self.batch_size):
            stop = start + self.batch_size
            yield idxs[start:stop]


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
    """Build training or validation datasets from each brain's SWCs.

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
    rebalance_classes = dataset_mode == "Train"
    if not rebalance_classes:
        random_nonmerge_site_prob = 0
        max_brain_examples = None

    # Graph-only training needs neither image locations nor transforms.
    if img_config is not None:
        img_prefixes = io_util.read_json(img_prefixes_path)
        if rebalance_classes:
            img_config.set_train_mode()
        else:
            img_config.set_val_mode()

    # Resolve each brain's image, annotation and skeleton paths.
    datasets = []
    for i, brain_id in enumerate(brain_ids, start=1):
        if img_config is not None:
            img_config.set_img_path(os.path.join(img_prefixes[brain_id], "0"))
        segmentation_id = get_segmentation_id(sites_root_path, brain_id)
        sites_path = os.path.join(sites_root_path, brain_id, segmentation_id)
        swcs_path = os.path.join(
            swcs_root_path, brain_id, segmentation_id, "fragments", "world"
        )

        # Build the per-brain dataset and prepare its negative pool.
        print(f"\nBrain ID [{i}/{len(brain_ids)}]: {brain_id}")
        cache = None
        if cache_dir is not None:
            cache = PatchCache(
                cache_dir, brain_id, DetectionPatchLoader.max_voxel_shift
            )
        dataset = BrainDataset(
            brain_id,
            sites_path,
            swcs_path,
            annotated_only=brain_id in annotated_only_ids,
            class_ratios=class_ratios,
            graph_config=graph_config,
            img_config=img_config,
            max_brain_examples=max_brain_examples,
            subgraph_depth=subgraph_depth,
            random_nonmerge_site_prob=random_nonmerge_site_prob,
            rebalance_classes=rebalance_classes,
            cache=cache,
        )

        dataset.prepare_nonmerge_sites(
            dataset_mode, val_neg_multiplier, cache_neg_multiplier
        )
        print(dataset)
        datasets.append(dataset)
    return BrainDatasetCollection(datasets)


def get_segmentation_id(sites_path, brain_id):
    """Resolve the single segmentation directory for one brain."""
    brain_sites_path = os.path.join(sites_path, brain_id)
    subprefixes = io_util.list_gcs_subprefixes(brain_sites_path)
    assert len(subprefixes) == 1
    return subprefixes[0].split("/")[-2]
