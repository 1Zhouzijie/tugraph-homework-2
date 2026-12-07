"""Compare every author's Node2Vec neighbors with the observed collaboration graph."""

import hashlib
import json
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import numpy as np

from data_pipeline import graph_hash, save_json


def top_neighbors(vectors, k):
    """Yield the exact top-k index sets. Equal scores favor the lower author ID."""
    values = np.asarray(vectors, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all() or not 0 < k < len(values):
        raise ValueError("向量须为有限数值矩阵，且作者数须大于 k")
    norms = np.linalg.norm(values, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("全图分析要求每位作者都有非零且可归一化的向量")
    unit = values / norms[:, None]
    for start in range(0, len(unit), 64):
        block = unit[start:start + 64]
        scores = np.einsum("id,jd->ij", block, unit)
        np.clip(scores, -1.0, 1.0, out=scores)
        for offset, row in enumerate(scores):
            row[start + offset] = -np.inf
            threshold = np.partition(row, -k)[-k]
            above = np.flatnonzero(row > threshold)
            tied = np.flatnonzero(row == threshold)[:k - len(above)]
            yield set(above.tolist() + tied.tolist())


def summarize_neighborhoods(adjacency, vectors, k=10):
    """Count ordered selections; random_* counts all distinct-source/target possibilities."""
    if len(adjacency) != len(vectors):
        raise ValueError("作者邻接表与向量行数不一致")
    component = [-1] * len(adjacency)
    component_sizes = {}
    for start in range(len(adjacency)):
        if component[start] != -1:
            continue
        component[start] = start
        stack = [start]
        size = 0
        while stack:
            vertex = stack.pop()
            size += 1
            for neighbor in adjacency[vertex]:
                if component[neighbor] == -1:
                    component[neighbor] = start
                    stack.append(neighbor)
        component_sizes[start] = size
    labels = ("0", "1–2", "3–5", "6–10", "11+")
    degree_groups = {label: Counter() for label in labels}
    pair_groups = {label: dict.fromkeys(("pairs", "direct", "two_hop", "other"), 0)
                   for label in ("mutual", "one_sided")}
    alternatives = len(adjacency) - 1
    neighbors = list(top_neighbors(vectors, k))
    for source, nearest in enumerate(neighbors):
        direct = adjacency[source]
        two_hop = set()
        for collaborator in direct:
            two_hop.update(adjacency[collaborator])
        two_hop.difference_update(direct)
        two_hop.discard(source)
        degree = len(direct)
        group = labels[bisect_left((0, 2, 5, 10), degree)]
        direct_hits = len(nearest & direct)
        two_hop_hits = len(nearest & two_hop)
        other_hits = k - direct_hits - two_hop_hits
        disconnected_hits = sum(component[j] != component[source] for j in nearest)
        outside_component = len(adjacency) - component_sizes[component[source]]
        degree_groups[group].update({
            "authors": 1, "slots": k, "direct": direct_hits, "two_hop": two_hop_hits,
            "other": other_hits, "different_component": disconnected_hits,
            "same_component_other": other_hits - disconnected_hits, "random_denominator": alternatives,
            "random_direct": degree, "random_two_hop": len(two_hop),
            "random_other": alternatives - degree - len(two_hop),
            "random_different_component": outside_component,
            "random_same_component_other": alternatives - degree - len(two_hop) - outside_component,
        })
        for target in nearest:
            mutual = source in neighbors[target]
            if mutual and target < source:
                continue
            counts = pair_groups["mutual" if mutual else "one_sided"]
            counts["pairs"] += 1
            if target in direct:
                counts["direct"] += 1
            elif target in two_hop:
                counts["two_hop"] += 1
            else:
                counts["other"] += 1
    overall = Counter()
    for counts in degree_groups.values():
        overall.update(counts)
    for field, total in (("pairs", overall["slots"]), ("direct", overall["direct"]),
                         ("two_hop", overall["two_hop"]), ("other", overall["other"])):
        if 2 * pair_groups["mutual"][field] + pair_groups["one_sided"][field] != total:
            raise ValueError("无向作者对与向量近邻席位数不一致")
    return {"k": k, "overall": dict(overall), "pair_groups": pair_groups, "degree_groups": [
        {"degree_group": label, **counts} for label, counts in degree_groups.items() if counts
    ]}


def plot_degree_groups(analysis, path):
    from matplotlib import font_manager, rc_context
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    groups = [g for g in analysis["degree_groups"] if g["random_direct"]]
    positions = np.arange(len(groups))
    authors_in_list = [100 * g["direct"] / g["slots"] for g in groups]
    collaborators_recovered = [100 * g["direct"] / g["random_direct"] for g in groups]
    installed = {font.name for font in font_manager.fontManager.ttflist}
    chinese = next((name for name in ("Arial Unicode MS", "PingFang SC", "Noto Sans CJK SC",
                                      "Microsoft YaHei", "SimHei") if name in installed), None)
    with rc_context({"font.family": chinese or "DejaVu Sans", "font.size": 10}):
        fig = Figure(figsize=(7.5, 3.9), dpi=120)
        ax = fig.subplots()
        width = 0.32
        bars_a = ax.bar(positions - width / 2, authors_in_list, width, color="#245B7D",
                        label="前十位近邻中，直接合作者所占比例" if chinese else "Share of top 10 who are coauthors")
        bars_b = ax.bar(positions + width / 2, collaborators_recovered, width, color="#C4703C",
                        label="已有合作者中，进入前十位近邻的比例" if chinese else "Share of coauthors in the top 10")
        for bars in (bars_a, bars_b):
            ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
        ax.set_xticks(positions, [g["degree_group"] for g in groups])
        ax.set_xlabel("作者的合作者人数" if chinese else "Number of coauthors")
        ax.set_title("合作人数与向量近邻的构成" if chinese else "Embedding neighborhoods by coauthor count", pad=10)
        ax.set_ylim(0, 100)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3e7ea", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False)
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.24, top=0.89)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)


def run_neighborhood_analysis(root):
    """Analyze saved q=1 vectors and the validated REST snapshot, then write the results."""
    results = Path(root) / "results"
    snapshot = json.loads((results / "tugraph_snapshot.json").read_text(encoding="utf-8"))
    baseline = json.loads((results / "node2vec_q_1_0.json").read_text(encoding="utf-8"))
    ids = snapshot["author_ids"]
    arcs = snapshot["arcs"]
    digest = graph_hash(ids, arcs)
    metadata = snapshot["metadata"]
    if (not metadata["integrity_verified"] or digest != metadata["graph_sha256"]
            or digest != baseline["graph_sha256"] or baseline["params"]["q"] != 1):
        raise ValueError("基线模型与已验证的 TuGraph 快照不匹配")
    if ids != sorted(set(ids)) or not np.array_equal(np.load(results / "author_ids.npy"), ids):
        raise ValueError("作者编号必须唯一、升序排列并与基线向量顺序一致")
    index = {author: i for i, author in enumerate(ids)}
    adjacency = [set() for _ in ids]
    for source, target in arcs:
        adjacency[index[source]].add(index[target])
    if any(u == v or u not in adjacency[v] for u, row in enumerate(adjacency) for v in row):
        raise ValueError("合作图应无自环且每条关系按两个方向存储")
    path = results / "embeddings_q_1_0.npy"
    vectors = np.load(path)
    if vectors.shape != (len(ids), baseline["params"]["dimensions"]):
        raise ValueError("基线向量形状与模型记录不符")
    analysis = summarize_neighborhoods(adjacency, vectors)
    analysis.update(q=1, graph_sha256=digest, embeddings_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    plot_degree_groups(analysis, Path(root) / "figures/neighborhood_by_degree.png")
    save_json(results / "neighborhood_analysis.json", analysis)
    return analysis


if __name__ == "__main__":
    run_neighborhood_analysis(Path(__file__).resolve().parents[1])
