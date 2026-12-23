"""Memory-mapped images and masks paired with Arborist graphs."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from arborist.data.augmentation import TreeSampleTransforms
from arborist.data.datasets import TreeSample, build_tree_sample
import numpy as np
import torch

from neuron_proofreader.machine_learning.patch_transforms import PatchTransform
from neuron_proofreader.merge_proofreading.merge_sites import (
    sample_packed_sites,
)
from neuron_proofreader.utils.ml_util import TensorDict


def _patch_dtype(window):
    """Store an uncompressed image and binary mask together at each site."""
    return np.dtype([("img", np.uint16, window), ("mask", np.bool_, window)])


def write_patch_pack(
    root: Path,
    name: str,
    window_shape: tuple[int, int, int],
    patch_shape: tuple[int, int, int],
    sites: Sequence[dict],
    patches: Iterable[tuple[Sequence[int], np.ndarray, np.ndarray]],
    metadata: dict | None = None,
) -> list[list[int]]:
    """Stream paired patches to disk and return their graph centers."""
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    with TemporaryDirectory(dir=root) as tmp:
        # Allocate on disk and fill each row once, in site order.
        path = Path(tmp) / f"{name}.npy"
        data = np.lib.format.open_memmap(
            path,
            mode="w+",
            dtype=_patch_dtype(window_shape),
            shape=(len(sites),),
        )
        for i, (site, patch) in enumerate(zip(sites, patches, strict=True)):
            voxel, img, mask = patch
            if img.shape != window_shape or mask.shape != window_shape:
                raise ValueError(f"{name}: wrong window shape at site {i}")
            data[i] = img, mask > 0
            rows.append({**site, "voxel_zyx": list(map(int, voxel))})
        data.flush()
        del data

        # Don't publish a partially staged brain if a cloud read fails.
        index = dict(
            name=name,
            window_shape=window_shape,
            patch_shape=patch_shape,
            sites=rows,
            metadata=metadata or {},
        )
        manifest = path.with_suffix(".json")
        manifest.write_text(json.dumps(index))
        path.replace(root / path.name)
        manifest.replace(root / manifest.name)
    return [row["voxel_zyx"] for row in rows]


def graph_pack_path(patch_root: Path, pack_name: str, depth: int) -> Path:
    """Keep the existing on-disk name so staged data stays reusable."""
    return patch_root / f"{pack_name}_trees_d{depth}.pt"


def save_graph_pack(
    path: Path, graphs: Sequence[TreeSample], voxels: Sequence
) -> None:
    """Store graphs as a tensor-only dictionary for safe loading."""
    curves = [curve for graph in graphs for curve in graph.curves]
    points = np.concatenate(curves) if curves else np.empty((0, 3))
    parents = np.concatenate([g.parents[1:] for g in graphs]) if graphs else []
    payload = {
        "voxel_zyx": torch.tensor(voxels, dtype=torch.int64),
        "curves_flat": torch.as_tensor(points, dtype=torch.float32),
        "curve_lens": torch.tensor(
            [len(c) for c in curves], dtype=torch.int32
        ),
        "tree_num_curves": torch.tensor(
            [len(g.curves) for g in graphs], dtype=torch.int32
        ),
        "parents_flat": torch.as_tensor(parents, dtype=torch.int32),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_graph_pack(path: Path, sites: list[dict]) -> list[TreeSample]:
    """Rebuild graphs in site order, checking alignment before training."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    counts = data["tree_num_curves"].tolist()
    lengths = data["curve_lens"].numpy()
    points = data["curves_flat"].numpy()
    parents = data["parents_flat"].tolist()

    # Validate row correspondence and variable-length boundaries.
    if len(counts) != len(sites):
        raise ValueError(f"{path}: graph and patch counts differ")
    if "voxel_zyx" in data and data["voxel_zyx"].tolist() != [
        s["voxel_zyx"] for s in sites
    ]:
        raise ValueError(f"{path}: graph and patch coordinates differ")
    if not (
        sum(counts) == len(lengths) == len(parents)
    ) or lengths.sum() != len(points):
        raise ValueError(f"{path}: corrupt curve or topology offsets")

    # Split into views of the original points, then group curves by graph.
    curves = np.split(points, np.cumsum(lengths)[:-1]) if len(lengths) else []
    graphs, start = [], 0
    for count in counts:
        stop = start + count
        edges = [(p, i) for i, p in enumerate(parents[start:stop], 1)]
        graphs.append(build_tree_sample(curves[start:stop], edges))
        start = stop
    return graphs


@dataclass
class MergePack:
    """One aligned site index, with only the requested modalities opened."""

    sites: list[dict]
    patch_shape: tuple[int, int, int]
    patches: np.memmap | None
    graphs: list[TreeSample] | None

    @classmethod
    def open(
        cls,
        root: Path,
        name: str,
        modality: str,
        depth: int,
        *,
        split: str | None = None,
    ) -> MergePack:
        """Load one modality or both and check known dataset boundaries."""
        if modality not in ("image", "graph", "image_graph"):
            raise ValueError(f"Unknown modality: {modality}")
        index = json.loads((root / f"{name}.json").read_text())
        if split is not None:
            _check_split(index, split)
        sites = index["sites"]
        if index["name"] != name or not sites:
            raise ValueError(f"{name}: empty or inconsistent site index")
        window = tuple(index["window_shape"])
        shape = tuple(index["patch_shape"])
        if (
            len(window) != 3
            or len(shape) != 3
            or any(a < b for a, b in zip(window, shape))
        ):
            raise ValueError(f"{name}: invalid window or crop")

        # Graph-only runs never open or page in the image file.
        patches = graphs = None
        if modality != "graph":
            patches = np.load(root / f"{name}.npy", mmap_mode="r")
            dtype = _patch_dtype(window)
            if patches.shape != (len(sites),) or patches.dtype != dtype:
                raise ValueError(f"{name}: patch array does not match index")
        if modality != "image":
            graphs = load_graph_pack(graph_pack_path(root, name, depth), sites)
        return cls(sites, shape, patches, graphs)


def _check_split(index, split):
    """Reject mislabeled packs and unlabeled benchmark rows before fitting."""
    name = index["name"]
    metadata = index.get("metadata", {})
    if (
        split not in ("train", "val")
        or metadata.get("split", split) != split
        or "neurons" in metadata
    ):
        raise ValueError(f"{name}: not a {split} pack")
    if {site.get("label") for site in index["sites"]} != {0, 1}:
        raise ValueError(f"{name}: expected merge and non-merge labels")


# --- Packed minibatches ---
@dataclass
class PackedMergeLoader:
    """Yield the same (inputs, labels) as live merge loaders.

    A training seed enables balanced sampling and augmentation. Without it,
    every pass uses all sites in pack order, also for unlabeled inference.
    """

    packs: list[MergePack]
    batch_size: int
    seed: int | None = None

    def __post_init__(self):
        """Check that the requested inputs can be stacked together."""
        if self.batch_size < 1 or not self.packs:
            raise ValueError("Provide packs and a positive batch size")
        layouts = {
            (p.patch_shape, p.patches is None, p.graphs is None)
            for p in self.packs
        }
        if len(layouts) != 1:
            raise ValueError("All packs must share the crop and modalities")

    def _order(self, rng):
        """Keep evaluation ordered and bucket graph training by length."""
        if rng is None:
            return [(p, i) for p in self.packs for i in range(len(p.sites))]
        rows = [
            (pack, i)
            for pack in self.packs
            for i in sample_packed_sites(pack.sites, rng, max_examples=1000)
        ]
        if self.packs[0].patches is not None:
            return [rows[i] for i in rng.permutation(len(rows))]

        # Add jitter so graphs are not paired the same way every epoch.
        rows.sort(
            key=lambda row: len(row[0].graphs[row[1]].curves)
            + random.uniform(0, 4)
        )

        # Flatten after shuffling so only the last batch can be short.
        size = self.batch_size
        buckets = [slice(i, i + size) for i in range(0, len(rows), size)]
        random.shuffle(buckets)
        return [row for bucket in buckets for row in rows[bucket]]

    def __iter__(self):
        """Resample once per epoch and prepare each modality in row order."""
        rng = None
        if self.seed is not None:
            rng = np.random.default_rng(self.seed)
            self.seed += 1009
        rows = self._order(rng)
        size = self.batch_size

        # Augment only the training split. Inference may have no labels.
        patch = PatchTransform(self.packs[0].patch_shape)
        augment = TreeSampleTransforms() if rng is not None else None
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(rows), size):
                stop = start + size
                batch = rows[start:stop]
                inputs = _inputs(batch, patch, augment, rng, pool)
                labels = None
                if "label" in self.packs[0].sites[0]:
                    labels = torch.tensor(
                        [[p.sites[i]["label"]] for p, i in batch],
                        dtype=torch.float32,
                    )
                yield inputs, labels


def _inputs(rows, patch, augment, rng, pool):
    """Use worker-local image seeds and the process RNG for graphs."""
    pack = rows[0][0]
    if pack.patches is not None:
        seeds = (
            [None] * len(rows)
            if rng is None
            else rng.integers(2**31 - 1, size=len(rows))
        )

        def prepare(row, seed):
            p, i = row
            img, mask = p.patches[i]
            worker_rng = None if seed is None else np.random.default_rng(seed)
            return patch(img, mask, worker_rng)

        img = torch.from_numpy(np.stack(list(pool.map(prepare, rows, seeds))))
        if pack.graphs is None:
            return img

    # TreeSampleTransforms uses process RNGs, so apply it serially.
    graphs = [p.graphs[i] for p, i in rows]
    if augment is not None:
        graphs = [augment(graph) for graph in graphs]
    if pack.patches is None:
        return graphs
    return TensorDict(img=img, graph=graphs)
