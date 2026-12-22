"""
Created on Tue Jan 13 15:00:00 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Parallel reads of local and cloud image patches.

"""

from abc import ABC, abstractmethod

import numpy as np
import tensorstore as ts

from neuron_proofreader.configs import ImageConfig
from neuron_proofreader.machine_learning.image_augmentation import (
    ImageTransforms,
)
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
        # Open a local Zarr array or the configured cloud volume.
        self.img_path = img_path
        cloud = io_util.is_s3_path(img_path) or io_util.is_gcs_path(img_path)
        if cloud:
            bucket, path = io_util.parse_cloud_path(img_path)
            spec = {
                "driver": img_util.get_driver(img_path),
                "kvstore": {
                    "driver": img_util.get_storage_driver(img_path),
                    "bucket": bucket,
                    "path": path,
                },
                "recheck_cached_data": "open",
            }
        else:
            spec = {
                "driver": "zarr",
                "kvstore": {"driver": "file", "path": img_path},
            }
        self.img = ts.open(spec, context=self.context, read=True).result()

        # Check for Google segmentation
        if cloud and "from_google" in img_path:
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

    max_voxel_shift = 5

    def __init__(self, graph, img_config, cache=None):
        """
        Instantiates a PatchLoader object.

        Parameters
        ----------
        graph : SkeletonGraph
            Graph used to compute patch voxel coordinates.
        img_config : ImageConfig or None
            Config object with image processing parameters.
        cache : PatchCache, optional
            On-disk cache of raw windows around sites. Reads are served from
            the cache when possible and fall back to the image on a miss.
            Default is None, in which case every patch is read from the
            image.
        """
        self.cache = cache
        self.config = img_config or ImageConfig()
        self.graph = graph
        self.img = TensorStoreImage(img_config.img_path)
        self.transform = ImageTransforms() if self.config.transform else None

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
    def annotate_foreground(self, mask, nodes, offset, fill_val=1):
        visited = set()
        for i in nodes:
            # Check whether to visit voxel
            voxel_i = self.graph.node_local_voxel(i, offset)
            if not img_util.is_contained(voxel_i, mask.shape):
                continue

            # Visit neighbors
            for j in self.graph.neighbors(i):
                if frozenset({i, j}) not in visited and j in nodes:
                    voxel_j = self.graph.node_local_voxel(j, offset)
                    voxels = geometry_util.make_digital_line(voxel_i, voxel_j)
                    img_util.annotate_voxels(
                        mask, voxels, self.mask_kernel_size, fill_val=fill_val
                    )
                    visited.add(frozenset({i, j}))

    def annotate_fragment(self, mask, subgraph, offset, fill_val=1):
        """Draws all subgraph edges onto mask in one vectorized pass."""
        edges = subgraph.edge_list()
        if not edges:
            return

        # Convert subgraph nodes to local patch voxels once
        voxels = subgraph.nodes_local_voxels(
            np.arange(subgraph.num_nodes()), offset
        )
        edge_arr = np.asarray(edges, dtype=int)
        p1s, p2s = voxels[edge_arr[:, 0]], voxels[edge_arr[:, 1]]

        # Keep only edges whose bounding box intersects the patch
        shape = np.asarray(mask.shape)
        in_box = np.all(
            (np.maximum(p1s, p2s) >= 0) & (np.minimum(p1s, p2s) < shape),
            axis=1,
        )
        if not np.any(in_box):
            return

        # Rasterize visible edges in one vectorized call
        line_voxels = geometry_util.make_digital_lines(
            p1s[in_box], p2s[in_box]
        )
        img_util.annotate_voxels(
            mask, line_voxels, self.mask_kernel_size, fill_val=fill_val
        )

    def mask_depth(self, shape):
        """Returns the BFS radius (in microns) needed to cover a patch."""
        return np.sqrt(2) * np.max(shape) / (2 * self.graph.anisotropy.min())

    def create_mask(self, center, shape, node, subgraph=None):
        offset = img_util.get_offset(center, shape)
        if subgraph is None:
            subgraph = self.graph.rooted_subgraph(node, self.mask_depth(shape))
        mask = np.zeros(shape, dtype=np.float32)
        self.annotate_fragment(mask, subgraph, offset, fill_val=1)
        return mask

    def read_image(self, center, shape):
        """
        Reads the image patch specified by the given center and shape.

        Parameters
        ----------
        center : Tuple[int]
            Center of image patch to be read.
        shape : Tuple[int]
            Center of image patch to be read.

        Returns
        -------
        patch : numpy.ndarray
            Preprocessed image patch.
        """
        future = self.img.read_async(center, shape)
        return self.finish_read(future, center, shape)

    def finish_read(self, future, center, shape):
        """
        Waits for a patch read started with "self.img.read_async" and
        preprocesses it exactly as "read_image" does.
        """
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

    def adjust_voxel(self, voxel):
        if self.transform:
            voxel += np.random.randint(
                -self.max_voxel_shift, self.max_voxel_shift + 1, size=3
            )
        return voxel

    def get_foreground_nodes(self, node, radius):
        xyz = self.graph.node_xyz[node]
        nodes = self.graph.kdtree.query_ball_point(xyz, radius)
        return nodes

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
    def __call__(
        self, node, read=None, subgraph_radius=None, graph_transform=None
    ):
        """Loads image+mask patch, optionally reusing subgraph for tree."""
        if read is not None:
            future, center, shape = read
            img = self.finish_read(future, center, shape)
        elif self.cache is None:
            center, shape = self.compute_patch_specs(node)
            img = self.read_image(center, shape)
        else:
            center, shape, img = self.read_cached_image(node)

        subgraph = None
        if subgraph_radius is not None:
            depth = self.mask_depth(shape)
            subgraph = self.graph.rooted_subgraph(
                node, max(depth, subgraph_radius)
            )
        mask = self.create_mask(center, shape, node, subgraph=subgraph)

        if self.fov_merge is not None:
            img = img_util.resize(img, self.patch_shape)
            mask = img_util.resize_nearest(mask, self.patch_shape)
        patches = self.stack(img, mask)
        if self.transform:
            patches = self.transform(patches)
        if subgraph_radius is None:
            return node, patches
        if subgraph_radius < depth:
            subgraph = subgraph.rooted_subgraph(0, subgraph_radius)
        if graph_transform is not None:
            subgraph.node_xyz = graph_transform(subgraph.node_xyz)
        return node, patches, subgraph_to_tree_sample(subgraph, 0)

    def read_async(self, node):
        """Starts an asynchronous image read for the patch around node."""
        center, shape = self.compute_patch_specs(node)
        return self.img.read_async(center, shape), center, shape

    def compute_patch_specs(self, node):
        voxel = self.graph.node_voxel(node)
        voxel = self.adjust_voxel(voxel)
        return voxel, self.fov_merge or self.patch_shape

    # --- Cache ---
    def read_cached_image(self, node):
        """
        Reads the preprocessed patch around "node" from the cached window,
        cropping out the same random shift "compute_patch_specs" applies.

        Returns
        -------
        Tuple[numpy.ndarray, Tuple[int], numpy.ndarray]
            Patch center, patch shape, and preprocessed image patch.
        """
        voxel = self.graph.node_voxel(node)
        shape = self.fov_merge or self.patch_shape
        window = self.cached_window(voxel, shape)

        center = self.adjust_voxel(voxel)
        starts = np.subtract(center, voxel) + self.cache.margin
        img = window[tuple(slice(s, s + n) for s, n in zip(starts, shape))]
        return center, shape, self.preprocess(img)

    def cached_window(self, voxel, shape):
        """
        Gets the raw window of "shape" plus the cache margin around "voxel",
        reading it from the image and storing it on a cache miss.
        """
        window = self.cache.get(voxel, shape)
        if window is None:
            window = self.img.read(voxel, self.cache.window_shape(shape))
            self.cache.put(voxel, shape, window)
        return window

    def cache_patch(self, node):
        """
        Stores the window around "node" if it is not cached yet.

        Returns
        -------
        bool
            True if the window was read from the image, False if cached.
        """
        voxel = self.graph.node_voxel(node)
        shape = self.fov_merge or self.patch_shape
        if self.cache.contains(voxel, shape):
            return False
        self.cached_window(voxel, shape)
        return True


class DetectionBatchLoader(PatchLoader):

    def __call__(self, nodes, read=None):
        """Loads the image+mask crop covering a spatial batch of nodes."""
        if read is not None:
            future, center, shape = read
            img = self.finish_read(future, center, shape)
        else:
            center, shape = self.compute_patch_specs(nodes)
            img = self.read_image(center, shape)
        offset = center - shape // 2
        mask = self.create_mask(center, shape, nodes[len(nodes) // 2])
        return nodes, self.stack(img, mask), offset

    def read_async(self, nodes):
        """Starts an asynchronous image read for the batch bounding box."""
        center, shape = self.compute_patch_specs(nodes)
        return self.img.read_async(center, shape), center, shape

    def compute_patch_specs(self, nodes):
        # Compute bounding box
        centers = np.array([self.graph.node_voxel(i) for i in nodes])
        buffer = np.array(self.patch_shape) // 2
        start = centers.min(axis=0) - buffer
        end = centers.max(axis=0) + buffer

        # Image patch location
        shape = (end - start).astype(int)
        center = (start + shape // 2).astype(int)
        return center, shape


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
