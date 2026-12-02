"""Generator controls for late-bound relational parity queries."""

from collections import deque
import unittest

import torch

from memory_gym.tasks.relational_routing import generate_relational_routing


class RelationalRoutingTaskTests(unittest.TestCase):
    def test_query_distance_and_label_follow_observed_edges(self):
        episode = generate_relational_routing(
            8201, 3, chain_nodes=12, chains=4, distances=(3, 1, 8), queries_per_distance=10,
        )
        self.assertEqual(episode.distances, (3, 1, 8))
        for batch, records in enumerate(episode.edges.tolist()):
            adjacency = [[] for _ in range(episode.num_nodes)]
            for start, end, parity in records:
                adjacency[start].append((end, parity))
                adjacency[end].append((start, parity))
            targets = episode.target[batch].tolist()
            for k, anchor in enumerate(episode.anchor[batch].tolist()):
                queue = deque([(anchor, 0, int(episode.anchor_value[batch, k]))])
                visited = {anchor}
                while queue:
                    node, steps, bit = queue.popleft()
                    if node == targets[k]:
                        self.assertEqual(steps, episode.distances[k // episode.queries_per_distance])
                        self.assertEqual(bit, int(episode.target_value[batch, k]))
                        break
                    for child, parity in adjacency[node]:
                        if child not in visited:
                            visited.add(child)
                            queue.append((child, steps + 1, bit ^ parity))
                else:
                    self.fail("Query endpoints are disconnected.")

    def test_edge_records_are_compact_and_use_the_full_byte_id_range(self):
        episode = generate_relational_routing(8202, 2, chain_nodes=16, chains=16)
        self.assertEqual(episode.edges.dtype, torch.uint8)
        self.assertEqual(episode.edges.shape, (2, 240, 3))
        self.assertEqual(episode.edges.untyped_storage().nbytes(), 2 * 240 * 3)
        self.assertEqual(sorted(episode.edges[0, :, :2].unique().tolist()), list(range(256)))
        self.assertFalse(torch.equal(episode.edges[0], episode.edges[1]))

    def test_seed_and_query_configuration_preserve_observations(self):
        first = generate_relational_routing(8203, 2, distances=(1, 4))
        second = generate_relational_routing(8203, 2, distances=(1, 4))
        latest_query = generate_relational_routing(8203, 2, distances=(2, 8), queries_per_distance=5)
        self.assertTrue(torch.equal(first.edges, second.edges))
        self.assertTrue(torch.equal(first.anchor, second.anchor))
        self.assertTrue(torch.equal(first.target_value, second.target_value))
        self.assertTrue(torch.equal(first.edges, latest_query.edges))
        self.assertTrue(torch.equal(first.total_edge_parity, latest_query.total_edge_parity))
        with self.assertRaises(ValueError):
            generate_relational_routing(8203, 2, chains=17)


if __name__ == "__main__":
    unittest.main()
