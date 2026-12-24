"""
Created on Sat Nov 15 9:00:00 2023

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Code for processing geometric data.

"""

from itertools import chain
from scipy.linalg import svd
from scipy.spatial.distance import euclidean
from tqdm import tqdm

import numpy as np
import rustworkx as rx

from arborist.utils import geometry

# Keep the public spline helpers shared with Arborist.
fit_spline_1d = geometry.fit_spline_1d
fit_spline_3d = geometry.fit_spline_3d
path_length = geometry.path_length


def resample_curve_1d(pts, n_pts=None, s=None):
    """Resample a scalar curve, preserving explicit singleton repeat counts."""
    if len(pts) == 1 and n_pts is not None:
        return np.repeat(pts, n_pts, axis=0)
    return geometry.resample_curve_1d(pts, n_pts=n_pts, s=s)


def resample_curve_3d(pts, n_pts=None, s=None):
    """Resample an XYZ curve, preserving explicit singleton repeat counts."""
    if len(pts) == 1 and n_pts is not None:
        return np.repeat(pts, n_pts, axis=0)
    return geometry.resample_curve_3d(pts, n_pts=n_pts, s=s)


# --- Fragment Filtering ---
def remove_doubles(graph, max_cable_length, search_radius=15):
    """Remove short, unbranched fragments that look like imaging ghosts.

    Both the cable-length limit and the neighbor search radius are in µm.
    """
    # Label nodes by connected component
    nodes, labels, sizes = component_labels(graph)
    if len(sizes) == 0:
        return

    # Find candidate components (unbranched and short)
    is_candidate = find_candidate_components(graph, labels, max_cable_length)
    candidate_nodes = nodes[is_candidate[labels[nodes]]]
    if len(candidate_nodes) == 0:
        return

    # Project each candidate node onto the nearest other component
    query_nodes, hit_nodes, hit_dists = nearest_other_component(
        graph, candidate_nodes, search_radius
    )

    # Check doubles criteria
    is_dbl = is_double(graph, labels, sizes, query_nodes, hit_nodes, hit_dists)
    nodes_to_remove = nodes[is_dbl[labels[nodes]]]
    if graph.verbose:
        print(
            f"Filter Doubles: removed {is_dbl.sum()} of "
            f"{is_candidate.sum()} candidate components"
        )

    # Removing nodes rebuilds all component labels and the KD-tree.
    if nodes_to_remove.size:
        graph.remove_nodes(nodes_to_remove)


def component_labels(graph):
    """Return node IDs, dense component labels and component sizes.

    Labels are indexed by node ID, with -1 for removed nodes.
    """
    components = rx.connected_components(graph)
    n_components = len(components)
    sizes = np.fromiter(map(len, components), np.int64, n_components)
    nodes = np.fromiter(chain.from_iterable(components), np.int64, sizes.sum())

    n_ids = int(nodes.max(initial=-1)) + 1
    labels = np.full(n_ids, -1, dtype=np.int64)
    labels[nodes] = np.repeat(np.arange(n_components), sizes)
    return nodes, labels, sizes


def find_candidate_components(graph, labels, max_cable_length):
    """Flag unbranched components within the cable-length limit."""
    n_components = labels.max() + 1
    edges, edge_lengths = graph.edge_lengths()

    # Components containing a branching node (degree > 2)
    degree = np.bincount(edges.ravel(), minlength=len(labels))
    has_branch = np.zeros(n_components, dtype=bool)
    has_branch[labels[degree > 2]] = True

    # Cable length of each component (sum of its edge lengths)
    cable_lengths = np.bincount(
        labels[edges[:, 0]], weights=edge_lengths, minlength=n_components
    )

    return ~has_branch & (cable_lengths <= max_cable_length)


def nearest_other_component(
    graph, query_nodes, radius, k=32, chunk_size=500000
):
    """Find the nearest other component within an inclusive radius.

    Return aligned query IDs, neighbor IDs and distances, omitting misses.
    Bound memory by querying at most chunk_size nodes and k neighbors at a
    time. If all k belong to the query component, check the full ball.
    """
    if not len(query_nodes):
        return np.empty(0, int), np.empty(0, int), np.empty(0, float)

    # Bound memory by discarding each neighbor matrix before the next query.
    k = min(k, len(graph.node_xyz))
    chunks = range(0, len(query_nodes), chunk_size)
    if graph.verbose and len(chunks) > 1:
        chunks = tqdm(chunks, desc="Filter Doubles")

    hits = []
    for start in chunks:
        stop = start + chunk_size
        nodes = query_nodes[start:stop]
        matches, unresolved = _query_other_components(graph, nodes, radius, k)
        hits.append(matches)

        # A full row of same-component neighbors can hide a valid match.
        for node in unresolved:
            result = _nearest_other_component_exact(graph, node, radius)
            if result is not None:
                hits.append(([node], *result))

    return tuple(np.concatenate(column) for column in zip(*hits))


def _query_other_components(graph, nodes, radius, k):
    """Return nearest cross-component hits and IDs needing a wider query."""
    dists, idxs = graph.kdtree.query(
        graph.node_xyz[nodes],
        k=k,
        distance_upper_bound=np.nextafter(radius, np.inf),
        workers=-1,
    )
    dists = dists.reshape(len(nodes), k)
    idxs = idxs.reshape(len(nodes), k)

    # Replace the KD-tree's out-of-bounds sentinel in place before indexing.
    cid = graph.node_component_id
    found = idxs < len(cid)
    idxs[~found] = 0
    other = found & (cid[idxs] != cid[nodes, None])

    # Each row is sorted by distance, so the first match is the closest.
    matched = other.any(axis=1)
    rows = np.flatnonzero(matched)
    cols = other.argmax(axis=1)[rows]
    unresolved = nodes[~matched & found[:, -1]] if k < len(cid) else ()
    return (nodes[rows], idxs[rows, cols], dists[rows, cols]), unresolved


def _nearest_other_component_exact(graph, node, radius):
    """Return singleton neighbor and distance arrays, or None on a miss."""
    xyz = graph.node_xyz
    idxs = np.array(graph.kdtree.query_ball_point(xyz[node], radius), int)
    idxs = idxs[graph.node_component_id[idxs] != graph.node_component_id[node]]
    if len(idxs) == 0:
        return None

    dists = np.linalg.norm(xyz[idxs].astype(np.float64) - xyz[node], axis=1)
    j = np.argmin(dists)
    return idxs[[j]], dists[[j]]


def is_double(graph, labels, sizes, query_nodes, hit_nodes, hit_dists):
    """Flag fragments with >10 nodes projecting onto one other component.

    Require either >60% coverage with distance std <2 µm, or >80% coverage
    with distance std <2.5 µm. The result is indexed by component label.
    """
    # Nothing projected onto another component
    if len(query_nodes) == 0:
        return np.zeros(len(sizes), dtype=bool)

    # Group projections by (component, hit component) pairs
    cid = graph.node_component_id
    keys = labels[query_nodes] * (cid.max() + 1) + cid[hit_nodes]
    order = np.argsort(keys, kind="stable")
    keys, dists = keys[order], hit_dists[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    counts = np.diff(np.r_[starts, len(keys)])

    # Standard deviation of projection distances within each group
    means = np.add.reduceat(dists, starts) / counts
    sq_devs = (dists - np.repeat(means, counts)) ** 2
    stds = np.sqrt(np.add.reduceat(sq_devs, starts) / counts)

    # Check doubles criteria per group
    component = labels[query_nodes[order[starts]]]
    percent_hit = counts / sizes[component]
    is_tight = (percent_hit > 0.6) & (stds < 2)
    is_loose = (percent_hit > 0.8) & (stds < 2.5)
    is_dbl_group = (counts > 10) & (is_tight | is_loose)

    # A component is a double if any of its groups is
    is_dbl = np.zeros(len(sizes), dtype=bool)
    is_dbl[component[is_dbl_group]] = True
    return is_dbl


# --- Miscellaneous ---
def closest_pair(pts1, pts2):
    """Return indices of the closest points in two (N, D) point arrays."""
    diff = pts1[:, None, :] - pts2[None, :, :]
    dists_sq = np.sum(diff**2, axis=2)
    return np.unravel_index(np.argmin(dists_sq), dists_sq.shape)


def compute_svd(pts, full_matrices=True):
    """Return the SVD of the column-centered point coordinates."""
    return svd(pts - np.mean(pts, axis=0), full_matrices=full_matrices)


def make_digital_line(pt1, pt2):
    """Return integer voxels along the segment, including both endpoints."""
    start = np.asarray(pt1, dtype=int)
    delta = np.asarray(pt2, dtype=int) - start
    t = np.linspace(0, 1, np.abs(delta).max() + 1)
    return np.rint(start + t[:, None] * delta).astype(int)


def make_digital_lines(pt1, pt2, *, max_voxels=None):
    """Rasterize pairs of (N, 3) endpoints into one array of voxels.

    Each segment uses the same rounding as make_digital_line, including
    both endpoints and one voxel for a zero-length segment. Limit the
    samples per segment with max_voxels without changing the slope.
    """
    pt1 = np.asarray(pt1, dtype=int).reshape(-1, 3)
    pt2 = np.asarray(pt2, dtype=int).reshape(-1, 3)

    # Index each voxel by segment and position along that segment.
    diffs = pt2 - pt1
    n = np.max(np.abs(diffs), axis=1)
    counts = n + 1
    if max_voxels is not None:
        counts = np.minimum(counts, max_voxels)
    seg = np.repeat(np.arange(len(pt1)), counts)
    k = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)

    # Match linspace rounding and include the exact endpoint.
    t = k * (1.0 / np.maximum(n, 1))[seg]
    t[k == n[seg]] = 1.0
    return np.round(pt1[seg] + t[:, None] * diffs[seg]).astype(int)


def make_line(pt1, pt2, n_steps):
    """Sample n_steps points between the endpoints and truncate to integers."""
    t = np.linspace(0, 1, n_steps)[:, None]
    return ((1 - t) * pt1 + t * pt2).astype(int)


def make_voxels_connected(voxels):
    """Fill gaps in a voxel path without repeating shared endpoints."""
    voxels = np.asarray(voxels, dtype=int)
    voxels_out = []
    for a, b in zip(voxels[:-1], voxels[1:]):
        line = make_digital_line(a, b)
        if voxels_out:
            line = line[1:]
        voxels_out.extend(line)
    return np.array(voxels_out, dtype=int)


def midpoint(pt1, pt2):
    """Return the midpoint of two coordinates."""
    return np.mean([pt1, pt2], axis=0)


def nearest_neighbor(pts, query_pt, return_index=False):
    """Return the closest point to query_pt, or its index."""
    pts = np.asarray(pts)
    dists = np.linalg.norm(pts - query_pt, axis=1)
    idx = np.argmin(dists)
    return idx if return_index else pts[idx]


def tangent(pts):
    """Orient the principal tangent from the first point to the last."""
    if len(pts) == 1:
        return np.zeros(3)
    if len(pts) == 2:
        tangent_vec = (pts[1] - pts[0]) / (euclidean(pts[1], pts[0]) + 1e-5)
    else:
        _, _, vh = compute_svd(pts, full_matrices=False)
        tangent_vec = vh[0]
        if np.dot(tangent_vec, tangent([pts[0], pts[-1]])) < 0:
            tangent_vec *= -1
    return tangent_vec / (np.linalg.norm(tangent_vec) + 1e-5)
