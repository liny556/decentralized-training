from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from dsgd_research.runner import _theory_gossip_mix
from dsgd_research.topology import build_topology
from dsgd_research.utils import clone_state_dict


class TheoryGossipTests(unittest.TestCase):
    def _assert_matches_reference(self, topology_name: str) -> None:
        trainers = []
        for client_id in range(4):
            model = nn.Sequential(nn.Linear(3, 2), nn.BatchNorm1d(2))
            with torch.no_grad():
                for tensor in model.state_dict().values():
                    if torch.is_floating_point(tensor):
                        tensor.fill_(client_id + 1.0)
                    else:
                        tensor.fill_(client_id)
            trainers.append(SimpleNamespace(model=model))

        pre_states = [clone_state_dict(trainer.model) for trainer in trainers]
        with torch.no_grad():
            for client_id, trainer in enumerate(trainers):
                for tensor in trainer.model.state_dict().values():
                    if torch.is_floating_point(tensor):
                        tensor.add_(0.125 * (client_id + 1))
                    else:
                        tensor.add_(7 + client_id)
        post_states = [clone_state_dict(trainer.model) for trainer in trainers]
        topology = build_topology(topology_name, len(trainers))

        expected = []
        for client_id in range(len(trainers)):
            state = {}
            for key, post_value in post_states[client_id].items():
                if not torch.is_floating_point(post_value):
                    state[key] = post_value
                    continue
                mixed = torch.zeros_like(post_value)
                for neighbor_id, weight in enumerate(topology.matrix[client_id]):
                    mixed.add_(pre_states[neighbor_id][key], alpha=float(weight))
                state[key] = mixed + post_value - pre_states[client_id][key]
            expected.append(state)

        _theory_gossip_mix(trainers, topology, pre_states)

        for trainer, expected_state in zip(trainers, expected):
            for key, actual in trainer.model.state_dict().items():
                if torch.is_floating_point(actual):
                    self.assertTrue(torch.allclose(actual, expected_state[key], atol=1e-6))
                else:
                    self.assertTrue(torch.equal(actual, expected_state[key]))

    def test_batched_ring_mix_matches_neighbor_reference(self) -> None:
        self._assert_matches_reference("ring")

    def test_all_mix_matches_neighbor_reference(self) -> None:
        self._assert_matches_reference("all")


if __name__ == "__main__":
    unittest.main()
