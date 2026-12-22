"""
Created on Wed July 2 14:00:00 2025

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Implementation of FragmentsGraph, a subclass of SkeletonGraph that represents
a collection of neuron fragments and provides proofreading-specific operations.

"""

import numpy as np

from arborist.skeleton_graph import SkeletonGraph
from arborist.utils.graph_loading import GraphLoader
from neuron_proofreader.utils import geometry_util, img_util, io_util


class FragmentsGraph(SkeletonGraph):
    """
    Subclass of SkeletonGraph for neuron fragment graphs. Extends the base
    class with SWC loading, soma handling, and proofreading-specific
    operations.
    """

    def __init__(
        self,
        anisotropy=(1.0, 1.0, 1.0),
        min_cable_length=0,
        node_spacing=1,
        prune_depth=20,
        use_anisotropy=True,
        verbose=False,
    ):
        """
        Instantiates a FragmentsGraph object.

        Parameters
        ----------
        anisotropy : Tuple[float], optional
            Image to physical coordinates scaling factors. Default is
            (1.0, 1.0, 1.0).
        min_cable_length : float, optional
            Minimum path length of fragments loaded into graph. Default is 0.
        node_spacing : float, optional
            Distance (in microns) between neighboring nodes. Default is 1μm.
        prune_depth : float, optional
            Branches shorter than this (in microns) are removed. Default is
            20μm.
        use_anisotropy : bool, optional
            Whether to apply anisotropy to SWC coordinates. Default is True.
        verbose : bool, optional
            Whether to display progress bars. Default is False.
        """
        super().__init__(
            anisotropy=anisotropy,
            node_spacing=node_spacing,
            verbose=verbose,
        )
        self.merged_ids = set()
        self._soma_nodes = np.empty(0, dtype=int)
        self.soma_component_ids = set()

        # Note: when use_anisotropy is False, the loader reads SWCs without
        # scaling while self.anisotropy keeps the true factors for image
        # coordinate conversion (e.g. node_voxel).
        anisotropy_actual = anisotropy if use_anisotropy else (1.0, 1.0, 1.0)
        self.graph_loader = GraphLoader(
            anisotropy=anisotropy_actual,
            min_cable_length=min_cable_length,
            node_spacing=node_spacing,
            prune_depth=prune_depth,
            verbose=verbose,
        )

    def load(self, swc_pointer):
        """Load fragments and index their SWC soma annotations."""
        super().load(swc_pointer)
        self._index_somas()

    def reassign_component_ids(self):
        """Rebuild membership from surviving markers after cuts or relabels."""
        super().reassign_component_ids()
        self._index_somas()

    # --- Node Attribute Helpers ---
    def resize_node_attr(self, new_shape, attr_name):
        node_attr = getattr(self, attr_name)
        new_node_attr = np.empty(new_shape, dtype=node_attr.dtype)
        new_node_attr[: len(node_attr)] = node_attr
        setattr(self, attr_name, new_node_attr)

    def resize_node_feats(self, num_nodes):
        """
        Resizes every array in "node_feats" to hold "num_nodes" entries.
        """
        for key, values in self.node_feats.items():
            resized = np.empty((num_nodes,), dtype=values.dtype)
            resized[: len(values)] = values
            self.node_feats[key] = resized

    # --- Soma Operations ---
    def _index_somas(self):
        """Index type-1 nodes from either source for constant-time checks."""
        types = self.node_feats.get("type", np.empty(0, dtype=np.int8))
        self._soma_nodes = np.flatnonzero(types == 1)
        self.soma_component_ids = set(self.node_component_id[self._soma_nodes])

    def soma_nodes(self):
        """Return the current soma node IDs, not all nodes on their trees."""
        return self._soma_nodes.tolist()

    @property
    def soma_centroids(self):
        """Return the positions of the surviving soma markers."""
        return [tuple(self.node_xyz[i]) for i in self._soma_nodes]

    def is_soma(self, i):
        """Check whether the component containing node i has a soma."""
        return self.node_component_id[i] in self.soma_component_ids

    def _new_somas(self, soma_centroids):
        """Match new centroids against the graph before adding any nodes."""
        if len(soma_centroids) == 0 or not self.num_nodes():
            return []

        # Compare at the graph's coordinate precision, preserving input order.
        points = np.asarray(soma_centroids, dtype=self.node_xyz.dtype)
        unique = dict.fromkeys(map(tuple, points))
        for xyz in self.soma_centroids:
            unique.pop(xyz, None)
        if not unique:
            return []

        # Attach below 25 microns, keep standalone below 50, skip the rest.
        distances, nearest = self.kdtree.query(list(unique))
        return [
            (xyz, int(i) if dist < 25 else None)
            for xyz, dist, i in zip(unique, distances, nearest)
            if dist < 50
        ]

    def load_somas(self, soma_centroids):
        """Add external somas alongside the existing SWC annotations."""
        somas = self._new_somas(soma_centroids)
        if not somas:
            return

        # Allocate only for retained markers.
        size = self.num_nodes() + len(somas)
        self.resize_node_attr(size, "node_component_id")
        self.resize_node_attr((size, 3), "node_xyz")
        self.resize_node_feats(size)
        if "type" not in self.node_feats:
            # Match the SWC writer's default for unlabeled neurites.
            self.node_feats["type"] = np.full(size, 2, dtype=np.int8)

        # Append without renumbering existing nodes or components.
        last_id = max(self.component_id_to_swc_id)
        for xyz, parent in somas:
            node = self.add_node(None)
            if parent is None:
                last_id += 1
                self.node_component_id[node] = last_id
                self.component_id_to_swc_id[last_id] = (
                    f"soma-component-{node}.0"
                )
            else:
                self.node_component_id[node] = self.node_component_id[parent]
                self.add_edge(parent, node, None)
            self.node_xyz[node] = xyz
            self.node_feats["type"][node] = 1
            if "radius" in self.node_feats:
                self.node_feats["radius"][node] = 20

        self._index_somas()
        self.set_kdtree()

    def connect_soma_fragments(self, max_dist=30):
        """Join nearby soma-free fragments to their closest point per soma."""
        merge_cnt, somas_connected = 0, set()
        for soma_node in self.soma_nodes():
            soma_xyz = self.node_xyz[soma_node]
            soma_id = self.node_component_id[soma_node]
            nodes = self.kdtree.query_ball_point(soma_xyz, max_dist)
            nodes = np.asarray(nodes, dtype=int)
            ids = self.node_component_id[nodes]
            for cid in np.unique(ids):
                if cid in self.soma_component_ids:
                    continue
                candidates = nodes[ids == cid]
                offsets = self.node_xyz[candidates] - soma_xyz
                node = int(candidates[np.argmin(np.sum(offsets**2, axis=1))])
                self.merged_ids.add(
                    (self.node_swc_id(soma_node), self.node_swc_id(node))
                )
                self.update_component_ids(soma_id, node)
                self.add_edge(node, soma_node, None)
                merge_cnt += 1
                somas_connected.add(soma_id)

        results = [
            f"# Somas Connected: {len(somas_connected)}",
            f"# Connections Added: {merge_cnt}",
        ]
        return "\n".join(results)

    def update_component_ids(self, component_id, root):
        """Assign the fragment at root to the surviving component."""
        self.node_component_id[list(self.connected_nodes(root))] = component_id

    def remove_merge_sites(
        self, merge_site_nodes, max_depth=15, relabel_nodes=True
    ):
        """
        Removes detected merge sites and their local neighborhoods from the
        graph.

        Parameters
        ----------
        merge_site_nodes : list[int]
            Node IDs identified as merge sites.
        max_depth : float, optional
            Radius (in microns) around each merge site to remove. Default
            is 15.
        relabel_nodes : bool, optional
            Whether to relabel nodes after removal. Pass False when another
            removal step follows immediately, so the graph is relabeled once.
            Default is True.
        """
        rm_nodes = set()
        for root in merge_site_nodes:
            nbhd = set(self.nodes_within_distance(root, max_depth))
            for i in list(nbhd):
                if i != root and self.degree(i) >= 3:
                    nbhd.update(self.nodes_within_distance(i, max_depth))
            rm_nodes |= nbhd
        self.remove_nodes(rm_nodes, relabel_nodes=relabel_nodes)

    # --- Image Coordinate Helpers ---
    def node_voxel(self, i):
        """Gets the voxel coordinate of the given node."""
        return img_util.to_voxels(self.node_xyz[i], self.anisotropy)

    def node_local_voxel(self, node, offset):
        """Return the node's voxel coordinate within the patch."""
        return tuple([v - o for v, o in zip(self.node_voxel(node), offset)])

    def nodes_local_voxels(self, nodes, offset):
        """
        Vectorized "node_local_voxel" for many nodes; identical arithmetic
        (float64 division, truncation toward zero, xyz -> zyx).

        Parameters
        ----------
        nodes : ArrayLike
            Node IDs.
        offset : Tuple[int]
            Offset of the patch in voxel coordinates.

        Returns
        -------
        numpy.ndarray
            Local voxel coordinates with shape (len(nodes), 3).
        """
        xyz = self.node_xyz[np.asarray(nodes, dtype=int)].astype(np.float64)
        voxels = np.trunc(xyz / self.anisotropy).astype(int)[:, ::-1]
        return voxels - np.asarray(offset, dtype=int)

    def clip_to_bbox(self, metadata_path):
        """
        Clips skeletons to the bounding box defined in a metadata JSON file.
        """
        if io_util.check_gcs_file_exists(metadata_path):
            metadata = io_util.read_json(metadata_path)
            origin = metadata["chunk_origin"][::-1]
            shape = metadata["chunk_shape"][::-1]
            nodes = list()
            for i in self.node_indices():
                voxel = np.array(self.node_voxel(i))
                if not img_util.is_contained(voxel - origin, shape):
                    nodes.append(i)
            self.remove_nodes_from(nodes)
            self.relabel_nodes()

    def tangent_from_leaf(self, leaf, max_depth=np.inf):
        """
        Computes the tangent vector of the path emanating from a leaf.
        """
        path = self.path_from_leaf(leaf, max_depth=max_depth)
        return geometry_util.tangent(self.node_xyz[np.array(path)])

    def __repr__(self):
        n_components = format(self.num_connected_components(), ",")
        n_nodes = format(self.num_nodes(), ",")
        n_edges = format(self.num_edges(), ",")
        return (
            f"FragmentsGraph(\n"
            f"   num_connected_components={n_components},\n"
            f"   num_nodes={n_nodes},\n"
            f"   num_edges={n_edges},\n"
            f")"
        )
