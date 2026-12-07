"""Compare how ranked authors cover or connect the observed coauthor network."""

import argparse
import math
import random
from pathlib import Path

from data_pipeline import save_json
from link_recovery import connected_components
from pagerank_analysis import load_pagerank_data


def measure_selection(adjacency, selected, in_original_largest, original_size):
    visited = bytearray(len(adjacency))
    contacts = set()
    for author in selected:
        visited[author] = 1
    internal_arcs = 0
    external_edges = 0
    for author in selected:
        for other in adjacency[author]:
            if visited[other]:
                internal_arcs += 1
            else:
                external_edges += 1
                contacts.add(other)

    largest = 0
    largest_fragment = 0
    for start in range(len(adjacency)):
        if visited[start]:
            continue
        size = 0
        visited[start] = 1
        stack = [start]
        while stack:
            vertex = stack.pop()
            size += 1
            for neighbor in adjacency[vertex]:
                if not visited[neighbor]:
                    visited[neighbor] = 1
                    stack.append(neighbor)
        largest = max(largest, size)
        if in_original_largest[start]:
            largest_fragment = max(largest_fragment, size)
    removed_from_original = sum(in_original_largest[author] for author in selected)
    return {
        "one_hop_reach": len(contacts),
        "internal_edges": internal_arcs // 2,
        "external_edges": external_edges,
        "largest_remaining": largest,
        "removed_from_original_largest": removed_from_original,
        "separated_survivors": original_size - removed_from_original - largest_fragment,
    }


def compare_selections(adjacency, pagerank_order, degree_order, sizes, trials, seed):
    _, groups = connected_components(adjacency)
    original_largest = max(groups, key=len)
    in_largest = bytearray(len(adjacency))
    for author in original_largest:
        in_largest[author] = 1
    original_size = len(original_largest)
    rng = random.Random(seed)
    samples = [rng.sample(range(len(adjacency)), max(sizes)) for _ in range(trials)]
    comparisons = []
    for size in sizes:
        random_runs = [
            measure_selection(adjacency, sample[:size], in_largest, original_size)
            for sample in samples
        ]
        comparisons.append({
            "removed": size,
            "pagerank": measure_selection(adjacency, pagerank_order[:size], in_largest, original_size),
            "degree": measure_selection(adjacency, degree_order[:size], in_largest, original_size),
            "random_mean": {
                key: sum(run[key] for run in random_runs) / trials for key in random_runs[0]
            },
            "random_range": {
                key: [min(run[key] for run in random_runs), max(run[key] for run in random_runs)]
                for key in random_runs[0]
            },
        })
    return {
        "authors": len(adjacency),
        "original_components": len(groups),
        "original_largest": original_size,
        "random_trials": trials,
        "seed": seed,
        "scenarios": comparisons,
    }


def run_pagerank_connectivity(root):
    root = Path(root)
    graph, scores, graph_sha256, _ = load_pagerank_data(root)
    authors = sorted(graph)
    index = {author: i for i, author in enumerate(authors)}
    adjacency = [[index[other] for other in graph[author]] for author in authors]
    indices = range(len(authors))
    pagerank_order = sorted(indices, key=lambda i: (-scores[authors[i]], authors[i]))
    degree_order = sorted(indices, key=lambda i: (-len(adjacency[i]), authors[i]))
    sizes = sorted({min(20, len(authors)), min(100, len(authors)), math.ceil(len(authors) / 100)})
    result = compare_selections(adjacency, pagerank_order, degree_order, sizes, trials=100, seed=20261205)
    result["graph_sha256"] = graph_sha256
    save_json(root / "results/pagerank_connectivity.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    run_pagerank_connectivity(parser.parse_args().root)
