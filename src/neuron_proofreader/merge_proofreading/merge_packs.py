"""On-disk paired uint16 microscopy, bit-packed masks and Arborist trees."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any
import zlib

from arborist.data.augmentation import TreeSampleTransforms
from arborist.data.datasets import TreeSample, build_tree_sample
import numpy as np
import torch

from neuron_proofreader.machine_learning.patch_transforms import PatchTransform
from neuron_proofreader.merge_proofreading.merge_sites import (
    sample_packed_sites,
)
from neuron_proofreader.utils.ml_util import TensorDict


def encode_patch(raw: np.ndarray, mask: np.ndarray) -> bytes:
    """Compress a uint16 ZYX image and boolean mask into one blob."""
    if raw.ndim != 3 or raw.shape != mask.shape:
        raise ValueError("Raw image and mask must share one ZYX window")
    raw_u16 = np.ascontiguousarray(raw, dtype=np.uint16)
    mask_packed = np.packbits(
        np.ascontiguousarray(mask > 0, dtype=np.uint8).ravel()
    )
    return zlib.compress(raw_u16.tobytes() + mask_packed.tobytes(), level=1)


def decode_patch(
    blob: bytes, window_shape: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Restore a raw uint16 image and its uint8 skeleton mask."""
    payload = zlib.decompress(blob)
    n_vox = int(np.prod(window_shape))
    raw_nbytes = n_vox * 2
    if len(payload) != raw_nbytes + (n_vox + 7) // 8:
        raise ValueError("Patch bytes do not match the indexed window shape")
    raw = (
        np.frombuffer(payload, dtype=np.uint16, count=n_vox)
        .reshape(window_shape)
        .copy()
    )
    packed = np.frombuffer(payload, dtype=np.uint8, offset=raw_nbytes)
    mask = np.unpackbits(packed, count=n_vox).reshape(window_shape)
    return raw, mask


def write_patch_pack(
    root: Path,
    name: str,
    window_shape: tuple[int, int, int],
    patch_shape: tuple[int, int, int],
    records: Iterable[tuple[Mapping[str, Any], bytes]],
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Streams ``<name>.bin`` chunk-by-chunk, then writes ``<name>.json``."""
    root.mkdir(parents=True, exist_ok=True)
    sites: list[dict[str, Any]] = []
    offset = 0
    with (root / f"{name}.bin").open("wb") as f:
        for meta, blob in records:
            nbytes = len(blob)
            f.write(blob)
            sites.append({**meta, "offset": offset, "nbytes": nbytes})
            offset += nbytes

    index = {
        "name": name,
        "window_shape": list(window_shape),
        "patch_shape": list(patch_shape),
        "num_sites": len(sites),
        "total_bytes": offset,
        "metadata": dict(metadata or {}),
        "sites": sites,
    }
    (root / f"{name}.json").write_text(json.dumps(index, indent=2))


def tree_pack_path(patch_root: Path, pack_name: str, depth: int) -> Path:
    """Returns ``<patch_root>/<pack_name>_trees_d<depth>.pt``."""
    return patch_root / f"{pack_name}_trees_d{depth}.pt"


def save_tree_pack(
    path: Path, trees: Sequence[TreeSample], voxels: Sequence
) -> None:
    """Store trees as a tensor-only dictionary for safe loading."""
    # Pack variable-length curves and tree boundaries into flat arrays.
    curves_all: list[np.ndarray] = []
    curve_lens: list[int] = []
    tree_num_curves: list[int] = []
    parents_all: list[np.ndarray] = []

    for tree in trees:
        n_curves = len(tree.curves)
        tree_num_curves.append(n_curves)
        if n_curves > 0:
            for curve in tree.curves:
                arr = np.asarray(curve, dtype=np.float32)
                curves_all.append(arr)
                curve_lens.append(len(arr))
            parents_all.append(np.asarray(tree.parents[1:], dtype=np.int32))

    curves_flat = (
        np.concatenate(curves_all, axis=0)
        if curves_all
        else np.zeros((0, 3), dtype=np.float32)
    )
    parents_flat = (
        np.concatenate(parents_all, axis=0)
        if parents_all
        else np.zeros((0,), dtype=np.int32)
    )
    payload = {
        "voxel_zyx": torch.tensor(voxels, dtype=torch.int64),
        "curves_flat": torch.from_numpy(np.ascontiguousarray(curves_flat)),
        "curve_lens": torch.tensor(curve_lens, dtype=torch.int32),
        "tree_num_curves": torch.tensor(tree_num_curves, dtype=torch.int32),
        "parents_flat": torch.from_numpy(np.ascontiguousarray(parents_flat)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_tree_pack(path: Path, sites: list[dict]) -> list[TreeSample]:
    """Loads a tensor-only tree pack written by ``save_tree_pack``."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    curves_flat = payload["curves_flat"].numpy()
    curve_lens = payload["curve_lens"].numpy().tolist()
    tree_num_curves = payload["tree_num_curves"].numpy().tolist()
    parents_flat = payload["parents_flat"].numpy().tolist()

    # Validate row correspondence before rebuilding topology.
    if len(tree_num_curves) != len(sites):
        raise ValueError(f"{path}: tree and patch counts differ")
    if "voxel_zyx" in payload and payload["voxel_zyx"].tolist() != [
        s["voxel_zyx"] for s in sites
    ]:
        raise ValueError(f"{path}: tree and patch coordinates differ")
    if not (
        sum(tree_num_curves) == len(curve_lens) == len(parents_flat)
    ) or sum(curve_lens) != len(curves_flat):
        raise ValueError(f"{path}: corrupt curve or topology offsets")

    # Reconstruct each parent-first tree in the original patch order.
    trees: list[TreeSample] = []
    curve_cursor = 0
    row_cursor = 0
    for n_curves in tree_num_curves:
        curves: list[np.ndarray] = []
        topo_edges: list[tuple[int, int]] = []
        for k in range(n_curves):
            length = curve_lens[curve_cursor]
            end = row_cursor + length
            curves.append(curves_flat[row_cursor:end])
            topo_edges.append((int(parents_flat[curve_cursor]), k + 1))
            row_cursor += length
            curve_cursor += 1
        trees.append(build_tree_sample(curves, topo_edges))
    return trees


@dataclass
class MergePack:
    """One aligned site index, with only the requested modalities opened."""

    sites: list[dict]
    window_shape: tuple[int, int, int]
    patch_shape: tuple[int, int, int]
    data: np.memmap | None
    trees: list[TreeSample] | None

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
        if (
            index["name"] != name
            or not sites
            or len(sites) != index["num_sites"]
        ):
            raise ValueError(f"{name}: empty or inconsistent site index")
        window = tuple(index["window_shape"])
        shape = tuple(index["patch_shape"])
        if (
            len(window) != 3
            or len(shape) != 3
            or any(a < b for a, b in zip(window, shape))
        ):
            raise ValueError(f"{name}: invalid window or crop")

        # Keep compressed bytes on disk, not in GPU memory.
        data = None
        if modality != "graph":
            data = np.memmap(root / f"{name}.bin", mode="r", dtype=np.uint8)
            if len(data) != index["total_bytes"]:
                raise ValueError(f"{name}: truncated or stale patch file")
        trees = None
        if modality != "image":
            trees = load_tree_pack(tree_pack_path(root, name, depth), sites)
        return cls(sites, window, shape, data, trees)

    def raw_patch(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Decode the raw image and mask without choosing a training policy."""
        site = self.sites[i]
        offset = site["offset"]
        end = offset + site["nbytes"]
        blob = self.data[offset:end]
        return decode_patch(blob, self.window_shape)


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
            (p.patch_shape, p.data is None, p.trees is None)
            for p in self.packs
        }
        if len(layouts) != 1:
            raise ValueError("All packs must share the crop and modalities")

    def _order(self, rng):
        """Keep evaluation ordered and bucket tree training by length."""
        if rng is None:
            return [(p, i) for p in self.packs for i in range(len(p.sites))]
        rows = [
            (pack, i)
            for pack in self.packs
            for i in sample_packed_sites(pack.sites, rng, max_examples=1000)
        ]
        if self.packs[0].data is not None:
            return [rows[i] for i in rng.permutation(len(rows))]

        # Add jitter so trees are not paired the same way every epoch.
        rows.sort(
            key=lambda row: len(row[0].trees[row[1]].curves)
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
    """Use worker-local image seeds and the process RNG for trees."""
    pack = rows[0][0]
    if pack.data is not None:
        seeds = (
            [None] * len(rows)
            if rng is None
            else rng.integers(2**31 - 1, size=len(rows))
        )
        jobs = [
            pool.submit(_prepare_patch, p, i, patch, seed)
            for (p, i), seed in zip(rows, seeds)
        ]
        img = torch.from_numpy(np.stack([job.result() for job in jobs]))
        if pack.trees is None:
            return img

    # TreeSampleTransforms uses process RNGs, so apply it serially.
    trees = [p.trees[i] for p, i in rows]
    if augment is not None:
        trees = [augment(tree) for tree in trees]
    if pack.data is None:
        return trees
    return TensorDict(img=img, tree_sample=trees)


def _prepare_patch(pack, i, transform, seed):
    """Decode and transform independently of worker scheduling."""
    raw, mask = pack.raw_patch(i)
    rng = None if seed is None else np.random.default_rng(seed)
    return transform(raw, mask, rng)
