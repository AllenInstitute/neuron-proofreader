"""
Created on Sat July 15 9:00:00 2023

@author: Anna Grim
@email: anna.grim@alleninstitute.org

Implementation of a custom subclass of Networkx.Graph called "ProposalGraph".
After initializing an instance of this subclass, the graph is built by reading
and processing SWC files (i.e. neuron fragments). It then stores the relevant
information into the graph structure.

"""

from collections import defaultdict
from itertools import chain

import numpy as np
import rustworkx as rx

from neuron_proofreader.fragments_graph import FragmentsGraph
from neuron_proofreader.split_proofreading import groundtruth_generation
from neuron_proofreader.split_proofreading.proposal_generation import (
    ConeProposalGenerator,
    ProposalGenerator,
    trim_proposal_endpoints,
)


class ProposalGraph(FragmentsGraph):
    """
    Custom subclass of FragmentsGraph constructed from neuron fragments. This
    graph has an attribute called "proposals", which is a set of potential
    connections between pairs of neuron fragments. This class has subroutines
    for generating, processing, and operating on proposals.
    """

    def __init__(
        self,
        anisotropy=(1.0, 1.0, 1.0),
        gt_path=None,
        min_cable_length=0,
        node_spacing=1,
        prune_depth=20.0,
        use_anisotropy=True,
        verbose=True,
        **kwargs,
    ):
        """
        Instantiates a ProposalGraph object.

        Parameters
        ----------
        anisotropy : Tuple[int], optional
            Image to physical coordinates scaling factors to account for the
            anisotropy of the microscope. Default is (1.0, 1.0, 1.0).
        min_cable_length : float, optional
            Minimum cable length of fragments loaded into graph. Default is 0.
        node_spacing : float, optional
            Distance (in microns) between nodes. Default is 1.
        prune_depth : float, optional
            Branches with length less than "prune_depth" microns are removed.
            Default is 20um.
        use_anisotropy : bool, optional
            Whether to apply anisotropy to SWC coordinates. Default is True.
        verbose : bool, optional
            Indication of whether to display a progress bar while building
            graph. Default is True.
        """
        # Call parent class
        super().__init__(
            anisotropy=anisotropy,
            min_cable_length=min_cable_length,
            node_spacing=node_spacing,
            prune_depth=prune_depth,
            use_anisotropy=use_anisotropy,
            verbose=verbose,
        )

        # Instance attributes - Proposals
        self.accepts = set()
        self.gt_accepts = set()
        self.gt_path = gt_path
        self.n_merges_blocked = 0
        self.n_proposals_blocked = 0
        self.rejected = set()
        self.reset_proposals()

    # --- Update Structure ---
    def relabel_nodes(self):
        """
        Reassigns contiguous node IDs and update all dependent structures.
        """
        # Call parent class
        old_proposals = self.list_proposals()
        old_rejected = list(self.rejected)
        old_to_new = super().relabel_nodes()

        # Update proposals, dropping any whose endpoint was removed
        self.reset_proposals()
        for i, j in old_proposals:
            if i in old_to_new and j in old_to_new:
                self.add_proposal(int(old_to_new[i]), int(old_to_new[j]))
        self.rejected = {
            frozenset({int(old_to_new[i]), int(old_to_new[j])})
            for i, j in old_rejected
            if i in old_to_new and j in old_to_new
        }
        return old_to_new

    # --- Proposal Operations ---
    def add_proposal(self, i, j):
        """
        Adds proposal between nodes "i" and "j".

        Parameters
        ----------
        i : int
            Node ID.
        j : int
            Node ID
        """
        assert self.has_node(i) and self.has_node(j)
        self.node_proposals[i].add(j)
        self.node_proposals[j].add(i)
        self.proposals.add(frozenset({i, j}))

    def generate_proposals(self, search_radius, **kwargs):
        """
        Generates proposals from leaf nodes. Existing proposals are kept and
        previously rejected pairs are not regenerated, so this can be called
        repeatedly with increasing radii.

        Parameters
        ----------
        search_radius : float
            Search radius used to generate proposals.
        **kwargs
            Forwarded to ProposalGenerator.

        Returns
        -------
        old_to_new : dict or None
            Node ID remapping if trimming relabeled nodes, otherwise None.
        """
        generator = ProposalGenerator(self, **kwargs)
        return self.run_proposal_generator(generator, search_radius)

    def generate_long_range_proposals(
        self, search_radius, max_angle, **kwargs
    ):
        """
        Generates long-range proposals from straight leaves to candidates
        within a tangent cone, see ConeProposalGenerator.

        Parameters
        ----------
        search_radius : float
            Search radius used to generate proposals.
        max_angle : float
            Half-angle (in degrees) of the tangent cone.
        **kwargs
            Forwarded to ProposalGenerator.

        Returns
        -------
        old_to_new : dict or None
            Node ID remapping if trimming relabeled nodes, otherwise None.
        """
        generator = ConeProposalGenerator(self, max_angle, **kwargs)
        return self.run_proposal_generator(generator, search_radius)

    def run_proposal_generator(self, generator, search_radius):
        if self.num_nodes() == 0:
            return None
        assert len(self.kdtree.data) == self.num_nodes()
        proposals = generator(search_radius, proposals=self.proposals)
        new_proposals = proposals - self.proposals
        self.store_proposals(proposals)
        old_to_new = self.trim_proposals(new_proposals)

        # Set groundtruth (if applicable)
        if self.gt_path:
            gt_graph = FragmentsGraph(anisotropy=self.anisotropy)
            gt_graph.load(self.gt_path)
            self.gt_accepts, on_gt_ids = groundtruth_generation.run(
                gt_graph, self
            )
            unlabeled = set()
            for p in self.proposals:
                i, j = tuple(p)
                if (
                    self.node_component_id[i] not in on_gt_ids
                    or self.node_component_id[j] not in on_gt_ids
                ):
                    unlabeled.add(p)
            for p in unlabeled:
                i, j = tuple(p)
                self.proposals.discard(p)
                self.node_proposals[i].discard(j)
                self.node_proposals[j].discard(i)
            self.n_proposals_blocked += len(unlabeled)
        return old_to_new

    def is_mergeable(self, i, j):
        """Check live degrees before committing a single merge."""
        if self.is_soma(i) and self.is_soma(j):
            return False
        return self._valid_endpoints(self.degree(i), self.degree(j))

    @staticmethod
    def _valid_endpoints(degree_i, degree_j):
        """Require a leaf and no branch point, for one pair or a batch."""
        has_leaf = (degree_i == 1) | (degree_j == 1)
        return has_leaf & (degree_i <= 2) & (degree_j <= 2)

    def proposal_status(self, proposals):
        """Return mergeable and permanently blocked masks in proposal order."""
        # Rustworkx exposes scalar degrees. Read each active endpoint once.
        endpoints = np.fromiter(chain.from_iterable(proposals), dtype=int)
        nodes, idxs = np.unique(endpoints, return_inverse=True)
        degrees = np.fromiter(map(self.degree, nodes.tolist()), dtype=int)
        degree_i, degree_j = degrees[idxs].reshape(-1, 2).T

        # Unscored proposals can still be discarded after a nearby merge.
        components = self.node_component_id[endpoints].reshape(-1, 2)
        somas = np.isin(components, list(self.soma_component_ids))
        valid = self._valid_endpoints(degree_i, degree_j)
        mergeable = valid & ~somas.all(axis=1)
        same_component = components[:, 0] == components[:, 1]
        blocked = same_component | (degree_i > 2) | (degree_j > 2)
        return mergeable, blocked

    def is_single_proposal(self, proposal):
        """
        Checks if "proposal" is the only proposal generated for the
        corresponding nodes.

        Parameters
        ----------
        proposal : Frozenset[int]
            Pair of node IDs corresponding to a proposal.

        Returns
        -------
        bool
            True if "proposal" is the only proposal generated for the
            corresponding nodes; otherwise, False
        """
        i, j = proposal
        is_single_i = len(self.node_proposals.get(i, ())) == 1
        is_single_j = len(self.node_proposals.get(j, ())) == 1
        return is_single_i and is_single_j

    def is_leaf2leaf(self, proposal):
        """
        Checks if both proposal nodes are leafs.

        Parameters
        ----------
        proposal : Frozenset[int]
            Pair of nodes that form a proposal.

        Returns
        -------
        bool
            True if both nodes in a proposal are leafs; otherwise, False.
        """
        i, j = proposal
        return self.degree(i) == 1 and self.degree(j) == 1

    def list_proposals(self):
        """
        Lists proposals in self.

        Returns
        -------
        List[Frozenset[int]]
            Proposals.
        """
        return list(self.proposals)

    def merge_proposal(self, proposal):
        i, j = proposal
        if self.is_mergeable(i, j):
            # Update component_ids
            self.merged_ids.add((self.node_swc_id(i), self.node_swc_id(j)))
            if self.is_soma(i):
                component_id = self.node_component_id[i]
                self.update_component_ids(component_id, j)
            else:
                component_id = self.node_component_id[j]
                self.update_component_ids(component_id, i)

            # Update graph
            self.add_edge(i, j, None)
            self.accepts.add(proposal)
            self.remove_proposal(proposal)
        else:
            self.n_merges_blocked += 1

    def n_proposals(self):
        """
        Counts the number of proposals in the graph.

        Returns
        -------
        int
            Number of proposals in the graph.
        """
        return len(self.proposals)

    def remove_proposal(self, proposal):
        """
        Removes an existing proposal between two nodes.

        Parameters
        ----------
        proposal : Frozenset[int]
            Pair of node IDs corresponding to a proposal.
        """
        i, j = proposal
        self.node_proposals[i].remove(j)
        self.node_proposals[j].remove(i)
        self.proposals.remove(proposal)

    def reset_proposals(self):
        self.node_proposals = defaultdict(set)
        self.proposals = set()

    def sorted_proposals(self):
        """
        Returns proposals sorted by physical length.

        Returns
        -------
        List[Frozenset[int]]
            Proposals sorted by physical length.
        """
        proposals = self.list_proposals()
        lengths = [self.proposal_length(p) for p in proposals]
        return [proposals[i] for i in np.argsort(lengths)]

    def store_proposals(self, proposals):
        self.reset_proposals()
        for proposal in proposals:
            i, j = proposal
            self.add_proposal(i, j)

    def trim_proposals(self, proposals=None):
        """
        Trims the endpoints of isolated leaf-to-leaf proposals.

        Parameters
        ----------
        proposals : Iterable[Frozenset[int]], optional
            Proposals to consider. Default is all proposals.
        """
        if proposals is None:
            proposals = self.list_proposals()
        for proposal in list(proposals):
            is_leaf2leaf = self.is_leaf2leaf(proposal)
            is_single = self.is_single_proposal(proposal)
            if is_leaf2leaf and is_single:
                trim_proposal_endpoints(self, proposal)

        # Relabeling rebuilds the whole graph, only needed if nodes were cut
        if self.num_nodes() < len(self.node_xyz):
            return self.relabel_nodes()
        return None

    # --- Proposal Feature Generation ---
    def proposal_length(self, proposal):
        """
        Length of proposed edge.
        """
        return self.dist(*tuple(proposal))

    def proposal_midpoint(self, proposal):
        return self.midpoint(*proposal)


# --- Computation Graph ---
class ProposalComputationGraph(rx.PyGraph):

    def __new__(cls, *args, **kwargs):
        return super().__new__(cls, multigraph=False)

    def __init__(self, max_proposals=64):
        # Call parent class
        super().__init__()

        # Instance attributes
        self._pg_to_comp = {}  # ProposalGraph node ID → comp graph index
        self.gt_accepts = set()
        self.max_proposals = max_proposals
        self.proposals = set()

    # --- ProposalGraph-ID-aware helpers ---
    def pg_add_node(self, pg_id):
        """Add a node keyed by its ProposalGraph ID (no-op if present)."""
        if pg_id not in self._pg_to_comp:
            comp_idx = self.add_node(pg_id)
            self._pg_to_comp[pg_id] = comp_idx

    def pg_add_edge(self, pg_i, pg_j, weight=None):
        """Add an edge between ProposalGraph nodes, creating them if needed."""
        self.pg_add_node(pg_i)
        self.pg_add_node(pg_j)
        self.add_edge(self._pg_to_comp[pg_i], self._pg_to_comp[pg_j], weight)

    def pg_neighbors(self, pg_id):
        """Return ProposalGraph IDs of the neighbors of node pg_id."""
        comp_idx = self._pg_to_comp[pg_id]
        return [self[n] for n in self.neighbors(comp_idx)]

    @property
    def pg_edges(self):
        """Return edges as frozensets of ProposalGraph node IDs."""
        return [frozenset({self[i], self[j]}) for i, j in self.edge_list()]

    def is_full(self):
        return self.n_proposals() >= self.max_proposals

    def n_proposals(self):
        return len(self.proposals)

    def proposal_margin(self):
        return self.max_proposals - self.n_proposals()
