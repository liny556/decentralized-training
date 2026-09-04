from __future__ import annotations

import unittest

import torch

from dsgd_research.topology import generate_topology_matrix, topology_signal_statistics


def _same_type_matrix(assignments: list[str]) -> torch.Tensor:
    return torch.tensor(
        [[left == right for right in assignments] for left in assignments],
        dtype=torch.float32,
    )


class TopologySignalTests(unittest.TestCase):
    def test_clustered_ring_has_larger_finite_horizon_factor(self) -> None:
        matrix = generate_topology_matrix("ring", 8)
        clustered = _same_type_matrix(["A"] * 4 + ["B"] * 4)
        alternating = _same_type_matrix(["A", "B"] * 4)

        clustered_s, clustered_q, clustered_g = topology_signal_statistics(
            matrix, clustered, horizon=2
        )
        alternating_s, alternating_q, alternating_g = topology_signal_statistics(
            matrix, alternating, horizon=2
        )

        self.assertTrue(torch.allclose(clustered_q, alternating_q))
        self.assertGreater(clustered_s.mean().item(), alternating_s.mean().item())
        self.assertGreater(clustered_g.mean().item(), alternating_g.mean().item())

    def test_placement_is_indistinguishable_before_first_mix(self) -> None:
        matrix = generate_topology_matrix("ring", 8)
        clustered = _same_type_matrix(["A"] * 4 + ["B"] * 4)
        alternating = _same_type_matrix(["A", "B"] * 4)

        clustered_s, clustered_q, clustered_g = topology_signal_statistics(
            matrix, clustered, horizon=1
        )
        alternating_s, alternating_q, alternating_g = topology_signal_statistics(
            matrix, alternating, horizon=1
        )

        self.assertTrue(torch.allclose(clustered_s, alternating_s))
        self.assertTrue(torch.allclose(clustered_q, alternating_q))
        self.assertTrue(torch.allclose(clustered_g, alternating_g))


if __name__ == "__main__":
    unittest.main()
