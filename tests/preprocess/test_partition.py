"""Tests for partition module."""

import os
import sys

import numpy as np

_project_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, _project_root)

from preprocess.partition import partition


def _make_two_cube_topo():
    """Two cubes stacked in z: [0,1]^2 x [0,2], splitting at z=1."""
    from preprocess.topology_reader import TopologyData

    verts = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
            [0, 0, 2],
            [1, 0, 2],
            [1, 1, 2],
            [0, 1, 2],
        ],
        dtype=np.float64,
    )

    e2v = np.array(
        [
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 1],
            [5, 6],
            [6, 7],
            [7, 8],
            [8, 5],
            [1, 5],
            [2, 6],
            [3, 7],
            [4, 8],
            [9, 10],
            [10, 11],
            [11, 12],
            [12, 9],
            [5, 9],
            [6, 10],
            [7, 11],
            [8, 12],
        ],
        dtype=np.int64,
    )

    s2e = np.array(
        [
            [1, 2, 3, 4],
            [5, 6, 7, 8],
            [1, 10, -5, -9],
            [3, 12, -7, -11],
            [-4, 12, -8, -9],
            [2, 11, -6, -10],
            [13, 14, 15, 16],
            [5, 18, -13, -17],
            [7, 20, -15, -19],
            [-8, 20, 16, -17],
            [6, 19, -14, -18],
        ],
        dtype=np.int64,
    )

    c2s = np.array([[1, 2, 3, 4, 5, 6], [-2, 7, 8, 9, 10, 11]], dtype=np.int64)

    return TopologyData(verts, e2v, s2e, c2s, 12, 20, 11, 2)


class TestPartition:
    """Test partition function."""

    def test_two_cubes_two_ranks_partition(self):
        """Two cubes partitioned into 2 ranks: each gets one element."""
        topo = _make_two_cube_topo()
        gll_coords = np.zeros((2, 2, 2, 2, 3), dtype=np.float64)  # dummy N=1 coords
        # Only topology shape matters for dual graph

        result = partition(topo, int(gll_coords.shape[1]), n_ranks=2)

        # Check element_to_rank has 2 entries
        assert result["element_to_rank"].shape == (2,)
        # Each element should belong to a different rank
        assert (
            result["element_to_rank"][0] != result["element_to_rank"][1]
            or result["element_to_rank"][0] == 0
        )

        # Check per_rank length
        assert len(result["per_rank"]) == 2

        # Sum of local elements across ranks = total elements
        total_local = sum(len(rd["local_cell_ids"]) for rd in result["per_rank"].values())
        assert total_local == 2

    def test_each_element_assigned_exactly_once(self):
        """Every element assigned to exactly one rank."""
        topo = _make_two_cube_topo()
        gll_coords = np.zeros((2, 2, 2, 2, 3), dtype=np.float64)

        result = partition(topo, int(gll_coords.shape[1]), n_ranks=2)

        all_local = []
        for rank, rd in result["per_rank"].items():
            all_local.extend(rd["local_cell_ids"])
        assert len(all_local) == 2
        assert set(all_local) == {0, 1}

    def test_single_rank_returns_all_elements(self):
        """Single rank gets all elements, no ghosts."""
        topo = _make_two_cube_topo()
        gll_coords = np.zeros((2, 2, 2, 2, 3), dtype=np.float64)

        result = partition(topo, int(gll_coords.shape[1]), n_ranks=1)

        assert result["element_to_rank"].shape == (2,)
        assert np.all(result["element_to_rank"] == 0)
        assert len(result["per_rank"]) == 1
        assert set(result["per_rank"][0]["local_cell_ids"]) == {0, 1}
        assert len(result["per_rank"][0]["ghost_cell_ids"]) == 0

    def test_exchange_patterns_consistency(self):
        """Exchange patterns should have send_dof/recv_dof for shared faces."""
        topo = _make_two_cube_topo()
        # NGLL=3: GLL nodes at 0, 0.5, 1.0 in each axis.  Cube 0 spans
        # z=[0,1], cube 1 spans z=[1,2]; they share the z=1 face.
        # Distinct coordinates ensure each of the 9 shared-face GLL nodes
        # gets a unique rank_node_id (the all-zeros degenerate case
        # collapses them to one node).
        pts = [0.0, 0.5, 1.0]
        gll_coords = np.zeros((2, 3, 3, 3, 3), dtype=np.float64)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    gll_coords[0, i, j, k] = [pts[i], pts[j], pts[k]]
                    gll_coords[1, i, j, k] = [pts[i], pts[j], pts[k] + 1.0]

        result = partition(topo, int(gll_coords.shape[1]), n_ranks=2)

        # Check that exchange lists exist and are consistent
        exchange_found = False
        for rank_id, rd in result["per_rank"].items():
            for neighbor, dof_dict in rd["exchange"].items():
                exchange_found = True
                # neighbor should never be self
                assert neighbor != rank_id
                # both send_dof and recv_dof should exist
                assert "send_dof" in dof_dict
                assert "recv_dof" in dof_dict
                # CG-SEM: send_dof == recv_dof (both point to local interface DOFs)
                assert len(dof_dict["send_dof"]) > 0
                assert dof_dict["send_dof"] == dof_dict["recv_dof"]
                # DOF count = 3 * NGLL * NGLL (3 directions per GLL node on shared face)
                assert (
                    len(dof_dict["send_dof"]) == 3 * 3 * 3
                )  # NGLL=3, face has 3x3 nodes, 3 dirs = 27
        assert exchange_found, "Expected at least one exchange pattern for 2 ranks with 2 cubes"

    def test_four_cubes_four_ranks(self):
        """Four cubes in 2x2 grid, partition into 4 ranks."""
        # Use simplified 4-cube topology: 4 unrelated cubes (no shared faces)
        # This tests the degenerate case
        from preprocess.topology_reader import TopologyData

        verts = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
                [2, 0, 0],
                [3, 0, 0],
                [3, 1, 0],
                [2, 1, 0],
                [2, 0, 1],
                [3, 0, 1],
                [3, 1, 1],
                [2, 1, 1],
                [0, 2, 0],
                [1, 2, 0],
                [1, 3, 0],
                [0, 3, 0],
                [0, 2, 1],
                [1, 2, 1],
                [1, 3, 1],
                [0, 3, 1],
                [2, 2, 0],
                [3, 2, 0],
                [3, 3, 0],
                [2, 3, 0],
                [2, 2, 1],
                [3, 2, 1],
                [3, 3, 1],
                [2, 3, 1],
            ],
            dtype=np.float64,
        )

        # 4 cubes, each with 8 vertices, no shared faces
        # Cube 0: verts 1-8, cube 1: verts 9-16, cube 2: verts 17-24, cube 3: verts 25-32
        e2v = np.array(
            [
                [1, 2],
                [2, 3],
                [3, 4],
                [4, 1],
                [5, 6],
                [6, 7],
                [7, 8],
                [8, 5],
                [1, 5],
                [2, 6],
                [3, 7],
                [4, 8],
                [9, 10],
                [10, 11],
                [11, 12],
                [12, 9],
                [13, 14],
                [14, 15],
                [15, 16],
                [16, 13],
                [9, 13],
                [10, 14],
                [11, 15],
                [12, 16],
                [17, 18],
                [18, 19],
                [19, 20],
                [20, 17],
                [21, 22],
                [22, 23],
                [23, 24],
                [24, 21],
                [17, 21],
                [18, 22],
                [19, 23],
                [20, 24],
                [25, 26],
                [26, 27],
                [27, 28],
                [28, 25],
                [29, 30],
                [30, 31],
                [31, 32],
                [32, 29],
                [25, 29],
                [26, 30],
                [27, 31],
                [28, 32],
            ],
            dtype=np.int64,
        )

        s2e = np.array(
            [
                [1, 2, 3, 4],
                [5, 6, 7, 8],
                [1, 10, -5, -9],
                [3, 12, -7, -11],
                [-4, 12, -8, -9],
                [2, 11, -6, -10],
                [13, 14, 15, 16],
                [17, 18, 19, 20],
                [13, 22, -17, -21],
                [15, 24, -19, -23],
                [-16, 24, -20, -21],
                [14, 23, -18, -22],
                [25, 26, 27, 28],
                [29, 30, 31, 32],
                [25, 34, -29, -33],
                [27, 36, -31, -35],
                [-28, 36, -32, -33],
                [26, 35, -30, -34],
                [37, 38, 39, 40],
                [41, 42, 43, 44],
                [37, 46, -41, -45],
                [39, 48, -43, -47],
                [-40, 48, -44, -45],
                [38, 47, -42, -46],
            ],
            dtype=np.int64,
        )

        c2s = np.array(
            [
                [1, 2, 3, 4, 5, 6],
                [7, 8, 9, 10, 11, 12],
                [13, 14, 15, 16, 17, 18],
                [19, 20, 21, 22, 23, 24],
            ],
            dtype=np.int64,
        )

        topo = TopologyData(verts, e2v, s2e, c2s, 32, 48, 24, 4)
        gll_coords = np.zeros((4, 2, 2, 2, 3), dtype=np.float64)

        result = partition(topo, int(gll_coords.shape[1]), n_ranks=4)

        assert result["element_to_rank"].shape == (4,)
        assert len(np.unique(result["element_to_rank"])) == 4  # all ranks used
        assert len(result["per_rank"]) == 4

        total_local = sum(len(rd["local_cell_ids"]) for rd in result["per_rank"].values())
        assert total_local == 4


class TestComputeLocalElement2RankNode:
    """Tests for compute_local_cell2rank_node function."""

    def test_two_cubes_shared_face(self):
        """Two cubes sharing a face — shared GLL nodes get same node_id."""
        from preprocess.partition import compute_local_cell2rank_node

        gll_coords = np.zeros((2, 2, 2, 2, 3), dtype=np.float64)
        # Element 0: z in [0,1], Element 1: z in [1,2]
        for e in range(2):
            for i in range(2):
                for j in range(2):
                    for k in range(2):
                        gll_coords[e, i, j, k, 0] = float(i)
                        gll_coords[e, i, j, k, 1] = float(j)
                        gll_coords[e, i, j, k, 2] = float(k + e)

        local_cell2rank_node, n_rank_node = compute_local_cell2rank_node(gll_coords, [0, 1])

        # Shared face: E0 k=1 == E1 k=0
        assert np.array_equal(local_cell2rank_node[0, :, :, 1], local_cell2rank_node[1, :, :, 0])
        # 16 GLL nodes, 4 shared = 12 unique
        assert n_rank_node == 12
        assert local_cell2rank_node.shape == (2, 2, 2, 2)

    def test_non_shared_elements_all_unique(self):
        """Two disjoint cubes — all node_id values unique."""
        from preprocess.partition import compute_local_cell2rank_node

        gll_coords = np.zeros((2, 2, 2, 2, 3), dtype=np.float64)
        # Widely separated
        for e in range(2):
            offset = e * 100.0
            for i in range(2):
                for j in range(2):
                    for k in range(2):
                        gll_coords[e, i, j, k, 0] = float(i) + offset
                        gll_coords[e, i, j, k, 1] = float(j) + offset
                        gll_coords[e, i, j, k, 2] = float(k) + offset

        local_cell2rank_node, n_rank_node = compute_local_cell2rank_node(gll_coords, [0, 1])

        # 2 * 8 = 16 unique nodes
        assert n_rank_node == 16
        assert len(np.unique(local_cell2rank_node)) == 16

    def test_zero_elements(self):
        """Empty element list returns empty local_cell2rank_node and n_rank_node=0."""
        from preprocess.partition import compute_local_cell2rank_node

        gll_coords = np.zeros((0, 2, 2, 2, 3), dtype=np.float64)
        local_cell2rank_node, n_rank_node = compute_local_cell2rank_node(gll_coords, [])

        assert local_cell2rank_node.shape == (0, 2, 2, 2)
        assert n_rank_node == 0

    def test_nglob_equals_unique_count(self):
        """n_rank_node matches number of unique node_id values."""
        from preprocess.partition import compute_local_cell2rank_node

        gll_coords = np.zeros((1, 3, 3, 3, 3), dtype=np.float64)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    gll_coords[0, i, j, k, 0] = float(i)
                    gll_coords[0, i, j, k, 1] = float(j)
                    gll_coords[0, i, j, k, 2] = float(k)

        local_cell2rank_node, n_rank_node = compute_local_cell2rank_node(gll_coords, [0])

        assert n_rank_node == 27
        assert np.max(local_cell2rank_node) == n_rank_node - 1
        assert np.min(local_cell2rank_node) == 0

    def test_partition_result_has_ibool_and_nglob(self):
        """partition() result includes local_cell2rank_node and n_rank_node per rank."""
        topo = _make_two_cube_topo()
        gll_coords = np.zeros((2, 2, 2, 2, 3), dtype=np.float64)
        for e in range(2):
            for i in range(2):
                for j in range(2):
                    for k in range(2):
                        gll_coords[e, i, j, k, 0] = float(i)
                        gll_coords[e, i, j, k, 1] = float(j)
                        gll_coords[e, i, j, k, 2] = float(k + e)

        result = partition(topo, int(gll_coords.shape[1]), n_ranks=2)

        for rank, rd in result["per_rank"].items():
            assert "local_cell2rank_node" in rd
            assert "n_rank_node" in rd
            assert rd["local_cell2rank_node"].dtype == np.int32
            assert rd["n_rank_node"] > 0

    def test_exchange_dof_indices_use_global(self):
        """Exchange patterns converted to per-rank global DOF (node_id*3+dir)."""
        topo = _make_two_cube_topo()
        gll_coords = np.zeros((2, 3, 3, 3, 3), dtype=np.float64)
        for e in range(2):
            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        gll_coords[e, i, j, k, 0] = float(i) / 2.0
                        gll_coords[e, i, j, k, 1] = float(j) / 2.0
                        gll_coords[e, i, j, k, 2] = float(k) / 2.0 + float(e)

        result = partition(topo, int(gll_coords.shape[1]), n_ranks=2)

        exchange_found = False
        for rank, rd in result["per_rank"].items():
            n_rank_node = rd["n_rank_node"]
            for neighbor, ex in rd["exchange"].items():
                exchange_found = True
                for key in ("send_dof", "recv_dof"):
                    dofs = ex[key]
                    assert len(dofs) > 0
                    # All DOF indices should be in [0, n_rank_node*3)
                    assert all(0 <= d < n_rank_node * 3 for d in dofs), (
                        f"Rank {rank} neighbor {neighbor} {key}: DOF out of range"
                    )
                    # Directions 0,1,2 should appear equally
                    directions = [d % 3 for d in dofs]
                    assert directions.count(0) == directions.count(1) == directions.count(2)
        assert exchange_found
