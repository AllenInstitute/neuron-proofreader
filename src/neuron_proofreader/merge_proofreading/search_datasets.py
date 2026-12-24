"""
Created on Wed August 4 16:00:00 2025

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Code for detecting merge mistakes on skeletons generated from an automated
image segmentation.

"""

from abc import ABC, abstractmethod
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
from threading import Event, Thread
from torch.utils.data import IterableDataset

import numpy as np
import rustworkx as rx
import torch

from neuron_proofreader.configs import DEFAULT_SUBGRAPH_RADIUS
from neuron_proofreader.machine_learning.image_dataloader import (
    DetectionBatchLoader,
    DetectionPatchLoader,
)
from neuron_proofreader.utils import img_util
from neuron_proofreader.utils.graph_util import subgraph_to_tree_sample
from neuron_proofreader.utils.ml_util import TensorDict


def _morton_codes(voxels):
    """Computes 3D Morton (Z-order) codes for integer (N, 3) voxel coords."""
    c = np.asarray(voxels, dtype=np.int64).reshape(-1, 3)
    if c.min() < 0:
        c = c - c.min(axis=0)
    c = np.clip(c, 0, 0x1FFFFF).astype(np.uint64)
    for shift, mask in (
        (32, 0x1F00000000FFFF),
        (16, 0x1F0000FF0000FF),
        (8, 0x100F00F00F00F00F),
        (4, 0x10C30C30C30C30C3),
        (2, 0x1249249249249249),
    ):
        c = (c | (c << np.uint64(shift))) & np.uint64(mask)
    return (c[:, 0] << np.uint64(2)) | (c[:, 1] << np.uint64(1)) | c[:, 2]


def multimodal_collate(batch):
    """
    Collate a batch of (node, img_patch, tree_sample) tuples produced by
    SearchDataset.

    Returns
    -------
    tuple
        (nodes_tensor, TensorDict with "img" and "tree_sample" keys)
    """
    nodes = torch.tensor([b[0] for b in batch])
    imgs = torch.stack([b[1] for b in batch])
    tree_samples = [b[2] for b in batch]
    return nodes, TensorDict({"img": imgs, "tree_sample": tree_samples})


# --- Datasets ---
class SearchDataset(IterableDataset, ABC):

    max_workers = 6
    search_mode = None
    patch_loader_cls = None
    default_step_size = None

    def __init__(
        self,
        graph,
        img_config,
        modality="image",
        min_search_size=0,
        prefetch=64,
        step_size=None,
        subgraph_radius=DEFAULT_SUBGRAPH_RADIUS,
    ):
        # Call parent class
        super().__init__()

        # Instance attributes
        self.graph = graph
        self.modality = modality
        self.min_size = min_search_size
        self.patch_loader = self.patch_loader_cls(graph, img_config)
        self.patch_shape = img_config.patch_shape
        self.prefetch = max(1, prefetch)
        self.step_size = step_size or self.default_step_size
        self.subgraph_radius = subgraph_radius
        self.collate_fn = multimodal_collate if modality != "image" else None

        # Same as ProposalPatchExtractor: cap intra-op torch threads to 1
        # so "max_workers" Python threads do not oversubscribe CPU cores.
        torch.set_num_threads(1)

    # --- Core routines ---
    def __iter__(self):
        """Streams Morton-ordered sites with async reads and CPU workers."""
        out_queue = Queue(maxsize=self.prefetch)
        events = Queue()
        stop = Event()
        sentinel = object()
        Thread(
            target=self._run_producer,
            args=(out_queue, events, stop, sentinel),
            daemon=True,
        ).start()
        try:
            while (item := out_queue.get()) is not sentinel:
                if isinstance(item, Exception):
                    raise item
                yield from item
        finally:
            stop.set()
            events.put(("stop",))
            try:
                out_queue.get_nowait()
            except Empty:
                pass

    def _issue_reads(self, sites, events, in_flight):
        """Issues non-blocking TensorStore reads up to self.prefetch."""
        while in_flight < self.prefetch:
            site = next(sites, None)
            if site is None:
                break
            read = self.patch_loader.read_async(site)
            in_flight += 1
            read[0].add_done_callback(
                lambda _f, s=site, r=read: events.put(("read", s, r))
            )
        return in_flight

    def _run_producer(self, out_queue, events, stop, sentinel):
        """Overlaps async cloud reads with a bounded CPU worker pool."""
        try:
            sites = iter(self._ordered_sites())
            n_workers = min(self.max_workers, self.prefetch)
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                in_flight = self._issue_reads(sites, events, 0)
                while in_flight > 0 and not stop.is_set():
                    kind, *payload = events.get()
                    if kind == "stop":
                        break
                    if kind == "read":
                        fut = executor.submit(self.extract_site, *payload)
                        fut.add_done_callback(
                            lambda f: events.put(("done", f))
                        )
                    else:
                        out_queue.put(payload[0].result())
                        in_flight -= 1
                        if not stop.is_set():
                            in_flight = self._issue_reads(
                                sites, events, in_flight
                            )
        except Exception as e:
            if not stop.is_set():
                out_queue.put(e)
        finally:
            if not stop.is_set():
                out_queue.put(sentinel)

    def _site_node(self, site):
        """Returns the representative node ID used to locate a site."""
        return site

    def _ordered_sites(self):
        """Collects sites and sorts them in 3D Morton voxel order."""
        sites = list(self._all_sites())
        if len(sites) <= 1:
            return sites
        rep = [self._site_node(s) for s in sites]
        voxels = (self.graph.node_xyz[rep] / self.graph.anisotropy).astype(
            np.int64
        )[:, ::-1]
        order = np.argsort(_morton_codes(voxels), kind="stable")
        return [sites[i] for i in order]

    def _all_sites(self):
        visited_ids = set()
        valid_ids = self.find_fragments_to_search()
        for u in self.graph.leaf_nodes():
            component_id = self.node_component_id[u]
            if component_id not in visited_ids and component_id in valid_ids:
                visited_ids.add(component_id)
                yield from self.generate_component_sites(u)

    @abstractmethod
    def generate_component_sites(self, root):
        """
        Abstract method to be implemented by subclasses.
        """
        pass

    @abstractmethod
    def extract_site(self, site, read):
        """Extracts model inputs for a site on a background worker thread."""
        pass

    # --- Helpers ---
    def __getattr__(self, name):
        return getattr(self.graph, name)

    def node_segment_id(self, node):
        return self.graph.node_component_id[node]

    @abstractmethod
    def estimate_iterations(self):
        pass

    def _compute_fragment_stats(self):
        if not hasattr(self, "_fragment_stats_cache"):
            stats = {}
            components, lengths = self.graph.component_cable_lengths()
            for nodes, cable_length in zip(components, lengths):
                if cable_length > self.min_size:
                    node = next(iter(nodes))
                    stats[self.node_component_id[node]] = cable_length
            self._fragment_stats_cache = stats
        return self._fragment_stats_cache

    def find_fragments_to_search(self):
        return set(self._compute_fragment_stats().keys())

    def is_contained(self, node):
        voxel = self.node_voxel(node)
        shape = self.patch_loader.img.shape()[2::]
        buffer = np.max(self.patch_shape) + 1
        return img_util.is_contained(voxel, shape, buffer=buffer)

    def compute_near_leaf_nodes(self, root, threshold=32):
        # Only the component containing root is needed; computing every
        # component here made each fragment cost a full-graph pass.
        component = rx.node_connected_component(self.graph, root)
        leaves = [n for n in component if self.degree(n) == 1]
        near_leaf = set()
        visited = set(leaves)
        queue = deque((leaf, 0) for leaf in leaves)
        while queue:
            i, dist_i = queue.popleft()
            if self.degree(i) <= 2:
                near_leaf.add(i)
            for j in self.neighbors(i):
                dist_j = dist_i + self.dist(i, j)
                if j not in visited and dist_j < threshold:
                    visited.add(j)
                    queue.append((j, dist_j))
        return near_leaf

    def is_node_valid(self, node, near_leaf_nodes=None):
        is_contained = self.is_contained(node)
        if near_leaf_nodes is not None:
            is_nonleaf = node not in near_leaf_nodes
        else:
            is_nonleaf = self.degree(node) > 2 or not self._is_near_leaf_slow(
                node
            )
        return is_contained and is_nonleaf

    def _is_near_leaf_slow(self, node, threshold=32):
        queue = [(node, 0)]
        visited = {node}
        while queue:
            i, dist_i = queue.pop()
            if self.degree(i) == 1:
                return True
            for j in self.neighbors(i):
                dist_j = dist_i + self.dist(i, j)
                if j not in visited and dist_j < threshold:
                    queue.append((j, dist_j))
                    visited.add(j)
        return False


class DenseSearchDataset(SearchDataset):

    max_batch_span = 512
    search_mode = "dense"
    patch_loader_cls = DetectionBatchLoader
    default_step_size = 40

    def generate_component_sites(self, root):
        """
        Generates batches of nodes from the connected component that contains
        the given root node.

        Returns
        -------
        Iterator[numpy.ndarray]
            Generator that yields batches of nodes from the connected
            component containing the given root node.
        """
        near_leaf_nodes = self.compute_near_leaf_nodes(root)
        nodes = list()
        for i, j in rx.dfs_edges(self.graph, root):
            # Check if starting new batch
            if len(nodes) == 0:
                if self.is_node_valid(i, near_leaf_nodes):
                    root = i
                    last_node = i
                    nodes.append(i)
                else:
                    continue

            # Check whether to yield batch
            if self.dist(root, j) > self.max_batch_span:
                yield np.array(nodes, dtype=int)
                nodes = list()

            # Visit j
            is_branching = self.degree(j) >= 3
            is_next = self.dist(last_node, j) >= self.step_size - 2
            is_valid = self.is_node_valid(j, near_leaf_nodes)
            if (is_next or is_branching) and is_valid:
                last_node = j
                nodes.append(j)
                if len(nodes) == 1:
                    root = j

        # Yield any remaining nodes after the loop
        if nodes:
            yield np.array(nodes, dtype=int)

    def _site_node(self, site):
        """Returns the center node of a dense node batch."""
        return int(site[len(site) // 2])

    def extract_site(self, nodes, read):
        """Crops patches (and TreeSamples if multimodal) for a node batch."""
        nodes, img, offset = self.patch_loader(nodes, read=read)
        img = torch.from_numpy(img).float()
        voxels = np.array([self.node_voxel(i) for i in nodes], dtype=int)
        items = []
        for node, center in zip(nodes, voxels - offset):
            s = img_util.get_slices(center, self.patch_shape)
            patch = img[(slice(0, 2), *s)].clone()
            if self.modality != "image":
                sub = self.graph.rooted_subgraph(node, self.subgraph_radius)
                items.append((node, patch, subgraph_to_tree_sample(sub, 0)))
            else:
                items.append((node, patch))
        return items

    # --- Helpers ---
    def estimate_iterations(self):
        """
        Estimates the number of iterations required to search graph.

        Returns
        -------
        int
            Estimated number of iterations required to search graph.
        """
        stats = self._compute_fragment_stats()
        n_fragments = len(stats)
        total_cable_length = sum(stats.values())
        print("# Fragments:", n_fragments)
        print(f"Total Cable Length: {total_cable_length / 10**5:.2f}cm")
        return int(total_cable_length / self.step_size)


class SparseSearchDataset(SearchDataset):

    search_mode = "sparse"
    patch_loader_cls = DetectionPatchLoader
    default_step_size = 10

    def estimate_iterations(self):
        # Only fragments above min_search_size are searched
        valid_ids = list(self.find_fragments_to_search())
        nodes = np.array(self.branching_nodes(), dtype=int)
        return int(np.isin(self.node_component_id[nodes], valid_ids).sum())

    def generate_component_sites(self, root):
        visited = set()
        for i, j in rx.dfs_edges(self.graph, root):
            if self.degree(i) >= 3 and i not in visited:
                visited.add(i)
                yield i

    def extract_site(self, node, read):
        """Loads patch (and TreeSample if multimodal) for a single node."""
        if self.modality != "image":
            node, img, tree = self.patch_loader(
                node, read=read, subgraph_radius=self.subgraph_radius
            )
            return [(node, torch.from_numpy(img).float(), tree)]
        node, img = self.patch_loader(node, read=read)
        return [(node, torch.from_numpy(img).float())]
