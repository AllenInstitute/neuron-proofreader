"""Regression tests for geometry and tree features."""

from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial import KDTree

from neuron_proofreader.utils import geometry_util, graph_util


class TestGeometryUtils(unittest.TestCase):
    """Check cross-component lookup and split/merge feature parity."""

    def test_other_component_search(self):
        """Check misses, the inclusive radius and the exact fallback."""
        xyz = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [8, 0, 0]])
        graph = SimpleNamespace(
            node_xyz=xyz,
            node_component_id=np.array([0, 0, 1, 2]),
            kdtree=KDTree(xyz),
            verbose=False,
        )
        for k in (1, 2, 4):
            nodes, hits, distances = geometry_util.nearest_other_component(
                graph, np.array([0, 3]), 2, k=k, chunk_size=1
            )
            np.testing.assert_array_equal(nodes, [0])
            np.testing.assert_array_equal(hits, [2])
            np.testing.assert_array_equal(distances, [2])

    def test_tree_sample_padding(self):
        """Split padding must not change the unpadded merge features."""
        graph = SimpleNamespace(
            node_xyz=np.array([[1, 3, 4], [3, 3, 5]], dtype=np.float32),
            num_nodes=lambda: 2,
            degree=lambda node: 1,
            neighbors=lambda node: [1 - node],
        )
        merge = graph_util.subgraph_to_tree_sample(graph, root=0)
        split = graph_util.subgraph_to_tree_sample(
            graph, root=0, min_curve_len=4
        )
        np.testing.assert_array_equal(merge.curves[0], [[0, 0, 0], [2, 0, 1]])
        np.testing.assert_array_equal(split.curves[0][:2], merge.curves[0])
        np.testing.assert_array_equal(split.curves[0][2:], np.zeros((2, 3)))
        np.testing.assert_array_equal(
            split.positions.cable, merge.positions.cable
        )
