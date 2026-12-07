"""Analyze the measured PageRank distribution and incoming coauthor contributions."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from data_pipeline import graph_hash, save_json


def load_pagerank_data(root):
    """Return adjacency and scores keyed by original author ID, graph hash and damping."""
    folder = Path(root) / "results"
    snapshot = json.loads((folder / "tugraph_snapshot.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    ids, arcs = snapshot["author_ids"], snapshot["arcs"]
    graph_sha256 = graph_hash(ids, arcs)
    if (not snapshot["metadata"]["integrity_verified"]
            or graph_sha256 != snapshot["metadata"]["graph_sha256"]
            or graph_sha256 != summary["graph"]["graph_sha256"]):
        raise ValueError("PageRank 实验记录与 TuGraph 快照的图指纹不符")
    if ids != sorted(set(ids)) or not np.array_equal(np.load(folder / "author_ids.npy"), ids):
        raise ValueError("PageRank 作者编号映射与快照不符")
    adjacency = {author: set() for author in ids}
    for u, v in arcs:
        if u not in adjacency or v not in adjacency or u == v or v in adjacency[u]:
            raise ValueError("合作边有缺失端点、自环或重复记录")
        adjacency[u].add(v)
    if any(u not in adjacency[v] for u, v in arcs):
        raise ValueError("合作边缺少反向记录")

    values = np.load(folder / "pagerank.npy")
    if (values.shape != (len(ids),) or not np.isfinite(values).all()
            or np.any(values <= 0) or not math.isclose(math.fsum(values), 1.0, abs_tol=1e-6)):
        raise ValueError("PageRank 分数维度、数值或分数总和有误")
    scores = dict(zip(ids, map(float, values)))
    order = sorted(ids, key=lambda author: (-scores[author], author))
    with (folder / "pagerank.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(order):
        raise ValueError("PageRank 排名表作者数与快照不符")
    for rank, (author, row) in enumerate(zip(order, rows), 1):
        if (int(row["author_id"]) != author or int(row["rank"]) != rank
                or int(row["degree"]) != len(adjacency[author])
                or float(row["pagerank"]) != scores[author]):
            raise ValueError(f"PageRank 排名表与作者 {author} 的图或分数不符")
    return adjacency, scores, graph_sha256, summary["pagerank"]["params"]["damping"]


def run_pagerank_analysis(root):
    root = Path(root)
    adjacency, scores, digest, damping = load_pagerank_data(root)
    n = len(scores)
    order = sorted(scores, key=lambda author: (-scores[author], author))
    degrees = {author: len(neighbors) for author, neighbors in adjacency.items()}
    degree_order = sorted(degrees, key=lambda author: (-degrees[author], author))
    ranks = {author: i for i, author in enumerate(order, 1)}
    score_sum = math.fsum(scores.values())
    degree_sum = sum(degrees.values())

    concentration = []
    for label, count in [("前 20 名", 20), ("前 100 名", 100),
                         ("前 1%", math.ceil(n / 100)), ("前 10%", math.ceil(n / 10))]:
        selected = order[:count]
        mass = math.fsum(scores[u] for u in selected)
        total_degree = sum(degrees[u] for u in selected)
        concentration.append({
            "label": label, "authors": len(selected), "author_share": len(selected) / n,
            "score_sum": mass, "score_share": mass / score_sum,
            "degree_sum": total_degree, "degree_share": total_degree / degree_sum,
        })

    overlaps = []
    for k in (20, 100):
        selected = degree_order[:k]
        cutoff = degrees[selected[-1]]
        tied_total = sum(value == cutoff for value in degrees.values())
        tied_selected = sum(degrees[u] == cutoff for u in selected)
        overlaps.append({
            "k": k, "overlap": len(set(order[:k]) & set(selected)), "degree_cutoff": cutoff,
            "boundary_tie": tied_total > tied_selected,
            "degree_tied_total": tied_total, "degree_tied_selected": tied_selected,
        })

    teleport = (1.0 - damping) / n
    dangling = damping * math.fsum(scores[u] for u in scores if not degrees[u]) / n
    per_edge = {u: damping * scores[u] / degrees[u] for u in scores if degrees[u]}
    incoming = {u: math.fsum(per_edge[v] for v in neighbors) for u, neighbors in adjacency.items()}
    residual = {u: abs(scores[u] - (teleport + dangling + incoming[u])) for u in scores}
    residual_l1 = math.fsum(residual.values())
    if residual_l1 > 1e-6:
        raise ValueError("邻居分数重建与已保存 PageRank 不符")
    degree = 124
    examples = []
    for author in order:
        if degrees[author] != degree:
            continue
        strongest = min(adjacency[author], key=lambda other: (-per_edge[other], other))
        examples.append({
            "author_id": author, "rank": ranks[author], "pagerank": scores[author],
            "neighbor_contribution": incoming[author], "mean_contribution": incoming[author] / degree,
            "reconstructed": teleport + dangling + incoming[author],
            "top_contributor": {"author_id": strongest, "rank": ranks[strongest],
                                "degree": degrees[strongest], "pagerank": scores[strongest],
                                "contribution": per_edge[strongest]},
        })

    result = {
        "graph_sha256": digest, "authors": n, "damping": damping, "score_sum": score_sum,
        "concentration": concentration, "rank_overlap": overlaps,
        "same_degree": {"degree": degree, "group_size": len(examples),
                        "teleport_per_author": teleport, "dangling_share_per_author": dangling,
                        "authors": examples},
        "reconstruction_l1_error": residual_l1, "reconstruction_max_error": max(residual.values()),
    }
    save_json(root / "results/pagerank_analysis.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    run_pagerank_analysis(parser.parse_args().root)
