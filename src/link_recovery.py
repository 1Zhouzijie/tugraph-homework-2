"""Train Node2Vec on a graph with hidden collaborations, then score matched candidates."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from algorithms import node2vec
from data_pipeline import graph_hash, save_json


def split_edges(adjacency, seed):
    edges = [(u, v) for u, row in enumerate(adjacency) for v in sorted(row) if u < v]
    target = len(edges) // 10
    random.Random(seed).shuffle(edges)
    train = [set(row) for row in adjacency]
    hidden = []
    for u, v in edges:
        if len(hidden) == target:
            break
        if len(train[u]) > 1 and len(train[v]) > 1:
            train[u].remove(v)
            train[v].remove(u)
            hidden.append((u, v))
    if not hidden:
        raise ValueError("训练图中没有可以留出的合作边")
    return train, hidden


def connected_components(train):
    labels = [-1] * len(train)
    groups = []
    for start in range(len(train)):
        if labels[start] >= 0:
            continue
        group_id = len(groups)
        group = []
        stack = [start]
        labels[start] = group_id
        while stack:
            u = stack.pop()
            group.append(u)
            for v in train[u]:
                if labels[v] == -1:
                    labels[v] = group_id
                    stack.append(v)
        groups.append(sorted(group))
    return labels, groups


def nonneighbors(group, excluded, rng, count):
    # Rejection sampling on large components avoids scanning thousands of nodes per edge.
    if len(group) < 4 * (len(excluded) + count):
        pool = [v for v in group if v not in excluded]
        return rng.sample(pool, count) if len(pool) >= count else []
    seen = set()
    result = []
    while len(result) < count:
        candidate = rng.choice(group)
        if candidate not in excluded and candidate not in seen:
            seen.add(candidate)
            result.append(candidate)
    return result


def compare(scores):
    return float(np.mean((scores[0] > scores[1:]) + 0.5 * (scores[0] == scores[1:])))


def evaluate(train, full, hidden, embeddings, seed, negative_count):
    norms = np.linalg.norm(embeddings.astype(np.float64), axis=1)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("留出实验的作者向量包含零向量或无效值")
    unit = embeddings / norms[:, None]
    labels, groups = connected_components(train)
    rng = random.Random(seed)
    skipped = {"different_component": 0, "insufficient_nonneighbors": 0}
    totals = {name: [0, 0., 0.] for name in ("all", "shared_collaborator", "no_shared_collaborator")}
    for u, v in hidden:
        if rng.randrange(2):
            u, v = v, u
        if labels[u] != labels[v]:
            skipped["different_component"] += 1
            continue
        negatives = nonneighbors(groups[labels[u]], full[u] | {u}, rng, negative_count)
        if not negatives:
            skipped["insufficient_nonneighbors"] += 1
            continue
        candidates = [v, *negatives]
        counts = np.array([len(train[u] & train[w]) for w in candidates])
        cosine = np.einsum("ij,j->i", unit[candidates], unit[u])
        if not np.isfinite(cosine).all() or np.max(np.abs(cosine)) > 1 + 1e-12:
            raise FloatingPointError("候选作者的余弦相似度超出有效范围")
        node2vec_rate = compare(cosine)
        common_rate = compare(counts)
        group = "shared_collaborator" if counts[0] else "no_shared_collaborator"
        for name in ("all", group):
            row = totals[name]
            row[0] += 1
            row[1] += node2vec_rate
            row[2] += common_rate
    if totals["all"][0] == 0:
        raise ValueError("没有满足同分量候选条件的测试边")
    results = {}
    for name, (edges, vector_sum, common_sum) in totals.items():
        results[name] = {
            "test_edges": edges, "comparisons": edges * negative_count,
            "node2vec_win_rate": vector_sum / edges if edges else None,
            "common_neighbors_win_rate": common_sum / edges if edges else None,
            "random_expected_win_rate": 0.5 if edges else None,
        }
    return results, skipped


def run_link_recovery(root):
    root = Path(root)
    folder = root / "results"
    snapshot = json.loads((folder / "tugraph_snapshot.json").read_text())
    ids, arcs = snapshot["author_ids"], snapshot["arcs"]
    original_hash = graph_hash(ids, arcs)
    baseline = json.loads((folder / "node2vec_q_1_0.json").read_text())
    if (not snapshot["metadata"]["integrity_verified"]
            or original_hash != snapshot["metadata"]["graph_sha256"]
            or original_hash != baseline["graph_sha256"]):
        raise ValueError("TuGraph 快照和基线模型的图指纹不一致")
    index = {value: i for i, value in enumerate(ids)}
    full = [set() for _ in ids]
    for u, v in arcs:
        full[index[u]].add(index[v])
    if any(u == v or u not in full[v] for u, row in enumerate(full) for v in row):
        raise ValueError("快照必须是不含自环的无向图")
    split_seed, evaluation_seed, negative_count = 20261205, 1242, 99
    train, hidden = split_edges(full, split_seed)
    train_hash = graph_hash(ids, [(ids[u], ids[v]) for u, row in enumerate(train) for v in row])
    print(f"隐藏 {len(hidden)} 对合作关系，在剩余的关系上重新训练 Node2Vec。", flush=True)

    def progress(event):
        if event["stage"] == "training" and event["completed_walks"] == event["total_walks"]:
            print(f"已训练 {event['epoch']}/{event['epochs']} 轮", flush=True)

    vectors, metrics = node2vec(train, **baseline["params"], progress_callback=progress)
    scores, skipped = evaluate(train, full, hidden, vectors, evaluation_seed, negative_count)
    result = {
        "graph_sha256": original_hash, "train_graph_sha256": train_hash,
        "algorithms_sha256": hashlib.sha256((root/"src/algorithms.py").read_bytes()).hexdigest(),
        "split_seed": split_seed, "evaluation_seed": evaluation_seed,
        "params": baseline["params"], "authors": len(ids), "original_edges": len(arcs) // 2,
        "train_edges": sum(map(len, train)) // 2, "hidden_edges": len(hidden),
        "training_walks": metrics["walk_count"], "training_seconds": metrics["elapsed_seconds"],
        "positive_trained_nodes": metrics["coverage"]["positive_trained_nodes"],
        "negative_candidates_per_edge": negative_count,
        "negative_pool": "同一训练连通分量内，原图中未与查询作者合作过的其他作者；不重复抽样",
        "scoring": "每条测试边与 99 个候选非边逐一比较，胜计 1 分，同分计 0.5 分；均匀随机的期望为 0.5",
        "skipped": skipped, "scores": scores,
    }
    save_json(folder / "link_recovery.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(run_link_recovery(args.root), ensure_ascii=False, indent=2))
