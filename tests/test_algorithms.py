"""小图和数值验证，不依赖现成图算法的结果作为真值。"""

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from algorithms import (cosine_topk, node2vec, pagerank, sgns_update,
                        transition_probabilities, _negative_draws)


class PageRankTests(unittest.TestCase):
    def test_triangle(self):
        scores, metrics = pagerank([[1, 2], [0, 2], [0, 1]])
        np.testing.assert_allclose(scores, [1 / 3] * 3, atol=1e-7)
        self.assertEqual(scores.dtype, np.float32)
        self.assertTrue(metrics["converged"])

    def test_chain_and_isolated(self):
        scores, metrics = pagerank([[1], [0, 2], [1], []], max_iter=300)
        self.assertGreater(scores[1], scores[0])
        self.assertAlmostEqual(float(scores[0]), float(scores[2]), places=7)
        self.assertGreater(float(scores[3]), 0)
        self.assertAlmostEqual(float(scores.sum()), 1.0, places=6)
        self.assertEqual(metrics["dangling_nodes"], 1)
        self.assertTrue(np.isfinite(scores).all())

    def test_dangling_and_limit(self):
        scores, metrics = pagerank([[], []])
        np.testing.assert_allclose(scores, [.5, .5])
        _, limited = pagerank([[1], [0, 2], [1]], max_iter=1)
        self.assertFalse(limited["converged"])
        self.assertEqual(limited["stopping_reason"], "max_iter")
        empty, info = pagerank([])
        self.assertEqual(empty.shape, (0,))
        self.assertEqual(info["iterations"], 0)

    def test_parameters(self):
        for kwargs in [{"damping": 0}, {"damping": 1}, {"damping": float("nan")},
                       {"tol": 0}, {"tol": float("inf")}, {"max_iter": 0},
                       {"max_iter": True}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                pagerank([[1], [0]], **kwargs)
        with self.assertRaises(ValueError):
            pagerank([[2], []])


class Node2VecTests(unittest.TestCase):
    def test_transition_probabilities(self):
        graph = [[1, 2], [0, 2, 3], [0, 1], [1]]
        nodes, probabilities = transition_probabilities(graph, 0, 1, p=2, q=.5)
        np.testing.assert_array_equal(nodes, [0, 2, 3])
        np.testing.assert_allclose(probabilities, [1 / 7, 2 / 7, 4 / 7])
        _, uniform = transition_probabilities(graph, 0, 1)
        np.testing.assert_allclose(uniform, [1 / 3] * 3)
        _, first = transition_probabilities(graph, None, 1, p=2, q=.5)
        np.testing.assert_allclose(first, [1 / 3] * 3)

    def test_sgns_gradient_with_duplicate_negative(self):
        # 有限差分校验同时涵盖中心梯度、正梯度与重复负节点的累加。
        inputs = np.array([[.2, -.1], [.1, .3], [-.2, .4]], dtype=np.float64)
        outputs = np.array([[.1, .2], [.3, -.2], [-.4, .1]], dtype=np.float64)
        contexts = np.array([1, 2, 2])

        def loss(a, b):
            scores = b[contexts] @ a[0]
            return float(np.logaddexp(0, scores).sum() - scores[0])

        epsilon = 1e-6
        gradients = []
        for matrix_index, matrix in enumerate((inputs, outputs)):
            gradient = np.zeros_like(matrix)
            for index in np.ndindex(matrix.shape):
                plus = [inputs.copy(), outputs.copy()]
                minus = [inputs.copy(), outputs.copy()]
                plus[matrix_index][index] += epsilon
                minus[matrix_index][index] -= epsilon
                gradient[index] = (loss(*plus) - loss(*minus)) / (2 * epsilon)
            gradients.append(gradient)
        expected_loss = loss(inputs, outputs)
        before_in, before_out = inputs.copy(), outputs.copy()
        actual_loss = sgns_update(inputs, outputs, 0, 1, [2, 2], .03)
        self.assertAlmostEqual(actual_loss, expected_loss, places=12)
        np.testing.assert_allclose(inputs, before_in - .03 * gradients[0], atol=1e-10)
        np.testing.assert_allclose(outputs, before_out - .03 * gradients[1], atol=1e-10)

    def test_negative_sampling_conditional_distribution(self):
        # 基础概率 .2/.3/.5；排除节点1后，节点0/2应为2/7与5/7。
        probabilities = np.array([.2, .3, .5])
        samples = _negative_draws(np.random.default_rng(1), probabilities.cumsum(),
                                  probabilities, 1, 30000)
        self.assertFalse(np.any(samples == 1))
        self.assertAlmostEqual(float(np.mean(samples == 0)), 2 / 7, delta=.015)
        single = _negative_draws(np.random.default_rng(1), np.array([1.]),
                                 np.array([1.]), 0, 5)
        self.assertEqual(len(single), 0)

    def test_training_coverage_reproducibility_and_callbacks(self):
        graph = [[1, 2], [0, 2], [0, 1], [], [5], [4]]
        updates = []
        kwargs = dict(dimensions=8, walk_length=5, num_walks=2, window=2,
                      negative_samples=2, epochs=2, p=2, q=.5, seed=9)
        vectors, metrics = node2vec(graph, progress_callback=updates.append, **kwargs)
        repeated, again = node2vec(graph, **kwargs)
        np.testing.assert_array_equal(vectors, repeated)
        np.testing.assert_array_equal(vectors[3], np.zeros(8))
        self.assertEqual(vectors.shape, (6, 8))
        self.assertEqual(vectors.dtype, np.float32)
        self.assertTrue(np.isfinite(vectors).all())
        self.assertEqual(metrics["coverage"]["visited_nodes"], 6)
        self.assertEqual(metrics["coverage"]["positive_trained_nodes"], 5)
        self.assertEqual(metrics["coverage"]["untrained_indices"], [3])
        self.assertEqual(metrics["walk_count"], 12)
        self.assertEqual(len(metrics["history"]), 2)
        self.assertGreater(metrics["history"][0]["positive_pairs"], 0)
        self.assertEqual(metrics["history"][0]["mean_loss"], again["history"][0]["mean_loss"])
        self.assertEqual({u["stage"] for u in updates}, {"sampling", "training", "complete"})
        # 客户端可直接 JSON 编码指标；只有向量需要显式转 .tolist() 或保存 .npy。
        json.dumps(metrics, allow_nan=False)

    def test_no_false_training_for_no_context(self):
        for graph, length in [([[], []], 5), ([[1], [0]], 1), ([], 5)]:
            vectors, metrics = node2vec(graph, dimensions=4, walk_length=length)
            self.assertEqual(vectors.shape, (len(graph), 4))
            self.assertEqual(metrics["coverage"]["positive_trained_nodes"], 0)
            self.assertFalse(np.any(vectors))
            self.assertEqual(metrics["history"], [])

    def test_parameters_and_asymmetric_input(self):
        for kwargs in [{"p": 0}, {"q": -1}, {"q": float("inf")}, {"dimensions": 0},
                       {"window": 0}, {"walk_length": 0}, {"num_walks": 0},
                       {"negative_samples": -1}, {"epochs": 0}, {"seed": -1},
                       {"learning_rate": float("nan")}, {"dimensions": 2.5}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                node2vec([[1], [0]], **kwargs)
        with self.assertRaises(ValueError):
            node2vec([[1], []])
        with self.assertRaises(ValueError):
            node2vec([[0]])

    def test_zero_negatives(self):
        vectors, metrics = node2vec([[1], [0]], dimensions=4, walk_length=3,
                                    negative_samples=0, epochs=1)
        self.assertTrue(np.isfinite(vectors).all())
        self.assertEqual(metrics["history"][0]["negative_samples"], 0)


class SimilarityTests(unittest.TestCase):
    def test_matches_scalar_cosine_without_blas(self):
        vectors = np.random.default_rng(123).uniform(-.1, .1, (200, 32)).astype(np.float32)
        vectors[17] = 0
        query = 3
        excluded = {query, 17, 24}
        source = [float(value) for value in vectors[query]]
        source_norm = math.sqrt(sum(value * value for value in source))
        expected = []
        for index, row in enumerate(vectors):
            if index in excluded:
                continue
            target = [float(value) for value in row]
            numerator = sum(a * b for a, b in zip(source, target))
            denominator = source_norm * math.sqrt(sum(value * value for value in target))
            expected.append((index, numerator / denominator))
        expected.sort(key=lambda pair: (-pair[1], pair[0]))
        with np.errstate(divide="raise", over="raise", invalid="raise"):
            actual = cosine_topk(vectors, query, k=20, exclude_indices=[24])
        self.assertEqual([pair[0] for pair in actual], [pair[0] for pair in expected[:20]])
        np.testing.assert_allclose([pair[1] for pair in actual],
                                   [pair[1] for pair in expected[:20]], atol=1e-14)

    def test_exclusions_zero_and_tie_order(self):
        vectors = np.array([[1, 0], [1, 0], [0, 1], [0, 0], [1, 0]], dtype=np.float32)
        self.assertEqual(cosine_topk(vectors, 0, k=10), [(1, 1.), (4, 1.), (2, 0.)])
        self.assertEqual(cosine_topk(vectors, 0, exclude_indices=[1]), [(4, 1.), (2, 0.)])
        self.assertEqual(cosine_topk(vectors, 3), [])
        self.assertEqual(cosine_topk(vectors, 0, k=0), [])
        with self.assertRaises(ValueError):
            cosine_topk(np.array([[np.nan]]), 0)
        with self.assertRaises(ValueError):
            cosine_topk(vectors, 99)


if __name__ == "__main__":
    unittest.main(verbosity=2)
