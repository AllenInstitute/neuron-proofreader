"""
Created on Tue Jan 13 15:00:00 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Code for parallelizing reading image patches from the cloud.

"""

from abc import ABC, abstractmethod

import numpy as np
import tensorstore as ts

from neuron_proofreader.configs import ImageConfig
from neuron_proofreader.utils import geometry_util, img_util, io_util
from neuron_proofreader.utils.graph_util import subgraph_to_tree_sample


class TensorStoreImage:
    """
    Class that reads images with the TensorStore library.

    Attributes
    ----------
    cache_bytes : int
        Size of the decoded-chunk cache shared by all images.
    """

    cache_bytes = 8_000_000_000

    # One context for every image so the cache pool and request concurrency
    # limits are global; ts.open otherwise gives each image its own pool.
    #
    # Chunks are 128x256x256 uint16, so a 128^3 patch decodes up to 8 of
    # them; with 8 decode threads that capped reads at ~37/s, 16 gives ~51/s
    # and beyond that the GCS link saturates.
    context = ts.Context(
        {
            "cache_pool": {"total_bytes_limit": cache_bytes},
            "data_copy_concurrency": {"limit": 16},
            "gcs_request_concurrency": {"limit": 64},
            "s3_request_concurrency": {"limit": 64},
        }
    )

    def __init__(self, img_path):
        """
        Instantiates a TensorStoreImage object.

        Parameters
        ----------
        img_path : str
            Path to image.
        """
        # Load image
        bucket_name, inner_path = io_util.parse_cloud_path(img_path)
        self.img_path = img_path
        self.img = ts.open(
            {
                "driver": img_util.get_driver(img_path),
                "kvstore": {
                    "driver": img_util.get_storage_driver(img_path),
                    "bucket": bucket_name,
                    "path": inner_path,
                },
                "recheck_cached_data": "open",
            },
            context=self.context,
        ).result()

        # Check for Google segmentation
        if "from_google" in img_path:
            self.img = self.img[ts.d[:].transpose[3, 2, 1, 0]]

        # Check dimensions
        while self.img.ndim < 5:
            self.img = self.img[ts.newaxis, ...]

    def read(self, voxel, shape):
        """
        Reads a patch from an image given a voxel coordinate and patch shape.

        Parameters
        ----------
        voxel : Tuple[int]
            Center of image patch to be read.
        shape : Tuple[int]
            Shape of image patch to be read.

        Returns
        -------
        numpy.ndarray
            Image patch.
        """
        return self.wait(self.read_async(voxel, shape), voxel, shape)

    def read_async(self, voxel, shape):
        """
        Starts reading a patch without blocking. TensorStore fetches and
        decodes the chunks on its own thread pool, so many reads can be in
        flight without holding a Python thread each.

        Parameters
        ----------
        voxel : Tuple[int]
            Center of image patch to be read.
        shape : Tuple[int]
            Shape of image patch to be read.

        Returns
        -------
        tensorstore.Future
            Future that resolves to the image patch; pass it to "wait".
        """
        s = img_util.get_slices(voxel, shape, self.img.shape[2:])
        return self.img[(0, 0, *s)].read()

    def pad_clipped(self, patch, voxel, shape):
        """
        Zero-pads a patch clipped at an image border so it stays centered
        on "voxel".
        """
        spatial = patch.shape[-3:]
        if tuple(spatial) == tuple(shape):
            return patch
        pads = [(0, 0)] * (patch.ndim - 3)
        for c, d, n in zip(voxel, shape, spatial):
            lo = max(0, int(c - d // 2)) - int(c - d // 2)
            pads.append((lo, d - n - lo))
        return np.pad(patch, pads, mode="constant")

    def wait(self, future, voxel, shape):
        """
        Waits for a read started by "read_async" and returns the patch.
        """
        try:
            patch = future.result()
            return self.pad_clipped(patch, voxel, shape)
        except ValueError as e:
            if "OUT_OF_RANGE" in str(e):
                raise ValueError(
                    f"Out-of-bounds read from image: {self.img_path}\n"
                    f"  Requested center voxel: {tuple(voxel)}\n"
                    f"  Requested patch shape:  {tuple(shape)}\n"
                    f"  Image shape:            {tuple(self.img.shape)}\n"
                    f"  Original error: {e}"
                ) from e
            raise

    def shape(self):
        """
        Gets the shape of image.

        Returns
        -------
        Tuple[int]
            Shape of image.
        """
        return self.img.shape


class PatchLoader(ABC):
    """
    A class for reading image patches and generating segment masks.
    """

    def __init__(self, graph, img_config):
        """
        Instantiates a PatchLoader object.

        Parameters
        ----------
        graph : SkeletonGraph
            Graph used to compute patch voxel coordinates.
        img_config : ImageConfig or None
            Config object with image processing parameters.
        """
        self.config = img_config or ImageConfig()
        self.graph = graph
        self.img = TensorStoreImage(img_config.img_path)

    # --- Abstract Interface ---
    @abstractmethod
    def __call__(self):
        """
        Abstract method to be implemented by subclasses
        """
        pass

    @abstractmethod
    def compute_patch_specs(self):
        """
        Abstract method to be implemented by subclasses.
        """
        pass

    # --- Core Routines ---
    def create_mask(self, center, shape, node):
        """Draw only the part of the fragment connected to this patch root."""
        mask = np.zeros(shape, dtype=np.float32)
        self.annotate_fragment(mask, node, img_util.get_offset(center, shape))
        return mask

    def annotate_fragment(self, mask, node, offset):
        """Follow each branch from node until it first exits the patch."""
        root = self.graph.node_local_voxel(node, offset)
        if not img_util.is_contained(root, mask.shape):
            return

        # Draw the exit edge, but never follow it to a later re-entry.
        stack = [(node, root)]
        visited = {node}
        starts, ends = [], []
        while stack:
            i, start = stack.pop()
            for j in self.graph.neighbors(i):
                if j in visited:
                    continue
                end = self.graph.node_local_voxel(j, offset)
                starts.append(start)
                ends.append(end)
                if img_util.is_contained(end, mask.shape):
                    visited.add(j)
                    stack.append((j, end))

        # Every line starts inside and advances one voxel per dominant step.
        if starts:
            voxels = geometry_util.make_digital_lines(
                starts, ends, max_voxels=max(mask.shape)
            )
            img_util.annotate_voxels(mask, voxels, self.mask_kernel_size)

    def finish_read(self, future, center, shape):
        """Wait for a pending image read and preprocess the patch."""
        return self.preprocess(self.img.wait(future, center, shape))

    def preprocess(self, patch):
        """
        Clips and percentile-normalizes a raw patch.
        """
        if patch.dtype.kind == "u" and patch.itemsize <= 2:
            return img_util.normalize_lut(
                patch, self.brightness_clip, percentiles=self.percentiles
            )
        patch = np.minimum(patch, self.brightness_clip)
        return img_util.normalize(patch, percentiles=self.percentiles).astype(
            np.float32
        )

    # --- Helpers ---
    def __getattr__(self, name):
        return getattr(self.config, name)

    @staticmethod
    def stack(img, mask):
        try:
            patches = np.stack([img, mask], axis=0)
        except ValueError:
            img = img_util.pad_to_shape(img, mask.shape)
            patches = np.stack([img, mask], axis=0)
        return patches


class DetectionPatchLoader(PatchLoader):

    def read_raw_patch(self, node, shape):
        """Return the ZYX center, raw window and mask before preprocessing."""
        center = self.graph.node_voxel(node)
        raw = self.img.read(center, shape)
        mask = self.create_mask(center, shape, node)
        return center, raw, mask

    # --- Implementation of Abstract Interface ---
    def __call__(self, node, read=None, subgraph_radius=None):
        """Bound the mask by the image crop and the tree by path length."""
        future, center, shape = read or self.read_async(node)
        img = self.finish_read(future, center, shape)
        mask = self.create_mask(center, shape, node)

        if self.fov_merge is not None:
            img = img_util.resize(img, self.patch_shape)
            mask = img_util.resize_nearest(mask, self.patch_shape)
        patches = self.stack(img, mask)
        if subgraph_radius is None:
            return node, patches
        subgraph = self.graph.rooted_subgraph(node, subgraph_radius)
        return node, patches, subgraph_to_tree_sample(subgraph, 0)

    def read_async(self, node):
        """Starts an asynchronous image read for the patch around node."""
        center, shape = self.compute_patch_specs(node)
        return self.img.read_async(center, shape), center, shape

    def compute_patch_specs(self, node):
        return self.graph.node_voxel(node), self.fov_merge or self.patch_shape


class DetectionBatchLoader(PatchLoader):

    def __call__(self, nodes, read=None):
        """Share the image read but trace a separate mask for each crop."""
        future, center, shape = read or self.read_async(nodes)
        img = self.finish_read(future, center, shape)

        # A branch can exit a single crop without leaving the batch window.
        offset = center - shape // 2
        for node in nodes:
            voxel = self.graph.node_voxel(node)
            slices = img_util.get_slices(voxel - offset, self.patch_shape)
            mask = self.create_mask(voxel, self.patch_shape, node)
            yield node, self.stack(img[slices], mask)

    def read_async(self, nodes):
        """Starts an asynchronous image read for the batch bounding box."""
        center, shape = self.compute_patch_specs(nodes)
        return self.img.read_async(center, shape), center, shape

    def compute_patch_specs(self, nodes):
        """Cover the full extent of every crop, including odd sizes."""
        centers = self.graph.nodes_local_voxels(nodes, offset=(0, 0, 0))
        first = centers.min(axis=0)
        start = first - np.asarray(self.patch_shape) // 2
        shape = centers.max(axis=0) - first + self.patch_shape
        return start + shape // 2, shape


class ProposalPatchLoader(PatchLoader):
    """
    Reads image patches centered on proposals. Each patch is a cube sized to
    contain both proposal endpoints plus padding.
    """

    def __init__(self, graph, img_config, padding=40):
        super().__init__(graph, img_config)
        self.padding = padding

    def __call__(self, proposal, read=None):
        """
        Loads the preprocessed image patch of a proposal.

        Parameters
        ----------
        proposal : Frozenset[int]
            Proposal that the patch is centered on.
        read : Tuple[tensorstore.Future, Tuple[int], Tuple[int]], optional
            Pending read for this proposal from "read_async". Default is
            None, in which case the read is issued here.

        Returns
        -------
        Tuple[numpy.ndarray, Tuple[int]]
            Image patch and its offset in the image.
        """
        future, center, shape = read or self.read_async(proposal)
        offset = img_util.get_offset(center, shape)
        img = self.finish_read(future, center, shape)
        return img, offset

    def read_async(self, proposal):
        """
        Starts reading the image patch of a proposal without blocking.

        Returns
        -------
        Tuple[tensorstore.Future, Tuple[int], Tuple[int]]
            Pending read with the patch center and shape, to be passed to
            "__call__".
        """
        center, shape = self.compute_patch_specs(proposal)
        return self.img.read_async(center, shape), center, shape

    def compute_patch_specs(self, proposal):
        node1, node2 = tuple(proposal)
        voxel1 = np.array(self.graph.node_voxel(node1))
        voxel2 = np.array(self.graph.node_voxel(node2))
        center = tuple(((voxel1 + voxel2) / 2).astype(int))
        length = int(np.max(np.abs(voxel2 - voxel1))) + 2 * self.padding
        return center, (length, length, length)
