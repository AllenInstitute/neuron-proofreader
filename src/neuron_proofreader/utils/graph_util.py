"""
Created on Fri Aug 15 12:00:00 2026

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Graph utility routines for converting Arborist skeleton subgraphs into
data structures consumed by graph-based models.

"""

from collections import defaultdict

import numpy as np

from arborist.data.datasets import build_tree_sample
from arborist.utils.geometry import to_finite_diffs
from arborist.utils.graph_utils import topological_decomposition


def subgraph_to_tree_sample(subgraph, root, min_curve_len=0):
    """Encode rooted paths as finite differences, optionally zero-padded."""
    _, paths, edges = topological_decomposition(subgraph, root=root)
    curves = []
    for path in paths:
        curve = to_finite_diffs(subgraph.node_xyz[path])
        n = len(curve)
        if n < min_curve_len:
            padded = np.zeros((min_curve_len, 3), dtype=curve.dtype)
            padded[:n] = curve
            curve = padded
        curves.append(curve)
    return build_tree_sample(curves, edges)


def build_line_graph_edge_index(topo_edge_index):
    """Return a (2, E) array linking curves that share a topological node."""
    topo_to_curves = defaultdict(list)
    for curve_idx, (u, v) in enumerate(topo_edge_index):
        topo_to_curves[u].append(curve_idx)
        topo_to_curves[v].append(curve_idx)

    src, dst = [], []
    for neighbors in topo_to_curves.values():
        for i in neighbors:
            for j in neighbors:
                if i != j:
                    src.append(i)
                    dst.append(j)

    return np.array([src, dst], dtype=np.int64)
