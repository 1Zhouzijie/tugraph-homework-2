"""REST 数据链的离线契约测试；不创建登录会话或访问数据库。"""

import json
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_pipeline import TuGraphREST, graph_hash


class GraphIntegrityTests(unittest.TestCase):
    def test_hash_ignores_order_but_preserves_duplicate_edges(self):
        nodes = [10, 20, 30]
        arcs = [(10, 20), (20, 10), (20, 30), (30, 20)]
        expected = graph_hash(nodes, arcs)
        self.assertEqual(expected, graph_hash(nodes[::-1], arcs[::-1]))
        self.assertNotEqual(expected, graph_hash(nodes, arcs + [(10, 20)]))


class WritebackTests(unittest.TestCase):
    def setUp(self):
        # 故意使本地 ID 顺序不同于数据库排序，并涵盖同分时按作者 ID 排名。
        self.ids = [30, 10, 20]
        self.scores = np.array([.25, .5, .25], dtype=np.float32)
        self.vectors = np.array([[.1, -.2], [.3, .4], [-.5, .6]], dtype=np.float32)
        self.rows = [
            [10, .5, 1, json.dumps(self.vectors[1].tolist())],
            [20, .25, 2, json.dumps(self.vectors[2].tolist())],
            [30, .25, 3, json.dumps(self.vectors[0].tolist())],
        ]

    def client_with_rows(self, rows, graph="condmat_hw2"):
        # 绕过 __init__，因此没有 requests.Session，也不会发送登录请求。
        client = object.__new__(TuGraphREST)
        client.graph = graph
        client.audit = []

        def query(script, **kwargs):
            if script.startswith("CALL db.upsertVertex("):
                return []
            if "a.author_id,a.pagerank,a.pr_rank,a.embedding" in script:
                offset = int(re.search(r"SKIP (\d+)", script).group(1))
                return rows[offset:offset + 1000]
            if "embedding IS NOT NULL" in script:
                return [[len(rows)]]
            if "ORDER BY a.pr_rank LIMIT 20" in script:
                return [row[:3] for row in rows[:20]]
            raise AssertionError("测试未预期的查询：" + script)

        client.query = Mock(side_effect=query)
        return client

    def test_rejects_foreign_graph_before_schema_or_result_write(self):
        for graph in ["default", "homework1", "condmat_hw1", "condmat_hw2other"]:
            for operation in ["schema", "results"]:
                with self.subTest(graph=graph, operation=operation):
                    client = self.client_with_rows(self.rows, graph=graph)
                    with self.assertRaises(ValueError):
                        if operation == "schema":
                            client.ensure_schema()
                        else:
                            client.write_results(self.ids, self.scores, self.vectors)
                    client.query.assert_not_called()

    def test_complete_readback_matches_by_id_and_rank(self):
        client = self.client_with_rows(self.rows, graph="condmat_hw2_offline_test")
        result = client.write_results(self.ids, self.scores, self.vectors, batch_size=2)
        self.assertTrue(result["verified"])
        self.assertEqual(result["nodes"], 3)
        self.assertEqual(result["embedding_dimensions"], 2)
        self.assertEqual(result["graph"], "condmat_hw2_offline_test")

    def test_complete_readback_includes_second_page(self):
        ids = list(range(2001, 1000, -1))
        scores = np.asarray([1. / (i + 2) for i in range(len(ids))], dtype=np.float32)
        vectors = np.arange(len(ids) * 2, dtype=np.float32).reshape(-1, 2)
        # 分数严格随本地下标下降，因此第 i 个作者的正确名次就是 i+1。
        rows = sorted([[author, float(scores[i]), i + 1, json.dumps(vectors[i].tolist())]
                       for i, author in enumerate(ids)])
        client = self.client_with_rows(rows)
        result = client.write_results(ids, scores, vectors)
        self.assertEqual(result["nodes"], 1001)
        self.assertTrue(result["verified"])
        self.assertTrue(any("SKIP 1000 LIMIT 1000" in call.args[0]
                            for call in client.query.call_args_list))

    def test_missing_author_prevents_verified_result(self):
        client = self.client_with_rows(self.rows[:-1])
        with self.assertRaisesRegex(ValueError, "缺少作者"):
            client.write_results(self.ids, self.scores, self.vectors)

    def test_changed_vector_prevents_verified_result(self):
        self.rows[1][3] = json.dumps([-.5, .7])
        client = self.client_with_rows(self.rows)
        with self.assertRaisesRegex(ValueError, "数值与本地不一致"):
            client.write_results(self.ids, self.scores, self.vectors)

    def test_nonfinite_readback_score_prevents_verified_result(self):
        for score in [float("nan"), float("inf"), -float("inf")]:
            with self.subTest(score=score):
                self.rows[0][1] = score
                client = self.client_with_rows(self.rows)
                with self.assertRaises(ValueError):
                    client.write_results(self.ids, self.scores, self.vectors)


if __name__ == "__main__":
    unittest.main(verbosity=2)
