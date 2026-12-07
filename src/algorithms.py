"""作业2的图算法核心：只用 NumPy 做数值运算，算法和梯度均自行实现。

输入节点使用连续下标 0..N-1。数据库原始作者编号与下标的映射由调用方维护。
Node2Vec 的输入是已去自环的无向邻接表；双向存储时只读取出邻居即可。
"""

import math
import time

import numpy as np


def _positive_int(value, name, allow_zero=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError("{} 必须是整数".format(name))
    minimum = 0 if allow_zero else 1
    if value < minimum:
        raise ValueError("{} 必须 >= {}".format(name, minimum))
    return int(value)


def _positive_float(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("{} 必须是有限正数".format(name))
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError("{} 必须是有限正数".format(name))
    if not math.isfinite(value) or value <= 0:
        raise ValueError("{} 必须是有限正数".format(name))
    return value


def _adjacency(adj):
    """检查下标并排序去重；不隐式补反向边，避免掩盖导入错误。"""
    n = len(adj)
    result = []
    for neighbors in adj:
        values = []
        for vertex in neighbors:
            if isinstance(vertex, (bool, np.bool_)) or not isinstance(vertex, (int, np.integer)):
                raise ValueError("邻居下标必须是整数")
            if vertex < 0 or vertex >= n:
                raise ValueError("邻居下标超出 0..N-1")
            values.append(int(vertex))
        result.append(sorted(set(values)))
    return result


def pagerank(adj, damping=0.85, max_iter=100, tol=1e-8):
    """自行实现推送式 PageRank；返回 float32 分数和逐轮 L1 误差。"""
    started = time.perf_counter()
    damping = _positive_float(damping, "damping")
    if damping >= 1:
        raise ValueError("damping 必须小于 1")
    max_iter = _positive_int(max_iter, "max_iter")
    tol = _positive_float(tol, "tol")
    adj = _adjacency(adj)
    n = len(adj)
    if n == 0:
        return np.zeros(0, dtype=np.float32), {
            "iterations": 0, "converged": True, "history": [],
            "elapsed_seconds": time.perf_counter() - started,
            "score_sum": 0.0, "dangling_nodes": 0,
        }

    degrees = np.array([len(row) for row in adj], dtype=np.int64)
    source = np.repeat(np.arange(n, dtype=np.int64), degrees)
    target = np.array([v for row in adj for v in row], dtype=np.int64)
    dangling = degrees == 0
    scores = np.full(n, 1.0 / n, dtype=np.float32)
    history = []
    converged = False
    for iteration in range(1, max_iter + 1):
        # 聚合使用 float64，存储仍是 float32，减轻多条入边累加的舍入误差。
        contributions = scores[source].astype(np.float64) / degrees[source]
        incoming = np.bincount(target, weights=contributions, minlength=n)
        dangling_mass = float(scores[dangling].sum(dtype=np.float64))
        updated = ((1.0 - damping) / n + damping * dangling_mass / n
                   + damping * incoming).astype(np.float32)
        error = float(np.abs(updated.astype(np.float64) - scores).sum())
        history.append({"iteration": iteration, "l1_error": error})
        scores = updated
        if error < tol:
            converged = True
            break
    return scores, {
        "iterations": len(history), "converged": converged, "history": history,
        "elapsed_seconds": time.perf_counter() - started,
        "score_sum": float(scores.sum(dtype=np.float64)),
        "dangling_nodes": int(dangling.sum()),
        "stopping_reason": "tolerance" if converged else "max_iter",
    }


def transition_probabilities(adj, previous, current, p=1.0, q=1.0):
    """便于小图检查的二阶转移规则，返回候选下标数组及归一化概率。"""
    p, q = _positive_float(p, "p"), _positive_float(q, "q")
    adj = _adjacency(adj)
    n = len(adj)
    current = _positive_int(current, "current", allow_zero=True)
    if current >= n:
        raise ValueError("current 超出图范围")
    if previous is not None:
        previous = _positive_int(previous, "previous", allow_zero=True)
        if previous >= n:
            raise ValueError("previous 超出图范围")
    neighbors = np.asarray(adj[current], dtype=np.int64)
    if not len(neighbors):
        return neighbors, np.zeros(0, dtype=np.float64)
    if previous is None:
        return neighbors, np.full(len(neighbors), 1.0 / len(neighbors))
    previous_neighbors = set(adj[previous])
    weights = np.array([
        1.0 / p if x == previous else (1.0 if x in previous_neighbors else 1.0 / q)
        for x in neighbors
    ], dtype=np.float64)
    # 除以最大值再归一化，防止很多极大权重的求和溢出。
    weights /= weights.max()
    return neighbors, weights / weights.sum()


def sgns_update(W_in, W_out, center, positive, negative_indices, learning_rate):
    """手写一组 SGNS 更新，返回更新前的二分类损失总和。

    同一个正样本及其 K 个负样本构成一组；全部梯度使用本组更新前的参数。
    同一负节点可以被重复抽到，np.add.at 保证这些梯度不会被高级索引覆盖。
    此辅助函数也接受 float64 数组，以便用有限差分检验梯度。
    """
    negatives = np.asarray(negative_indices, dtype=np.int64)
    contexts = np.empty(len(negatives) + 1, dtype=np.int64)
    contexts[0], contexts[1:] = positive, negatives
    old_input = W_in[center].copy()
    old_output = W_out[contexts].copy()
    scores = old_output @ old_input
    probabilities = np.empty_like(scores)
    nonnegative = scores >= 0
    probabilities[nonnegative] = 1.0 / (1.0 + np.exp(-scores[nonnegative]))
    exp_score = np.exp(scores[~nonnegative])
    probabilities[~nonnegative] = exp_score / (1.0 + exp_score)
    gradient = -learning_rate * probabilities
    gradient[0] += learning_rate  # 正标签为 1，负标签为 0。
    W_in[center] += gradient @ old_output
    np.add.at(W_out, contexts, gradient[:, None] * old_input[None, :])
    return float(np.logaddexp(0.0, scores).sum(dtype=np.float64) - float(scores[0]))


def _negative_draws(rng, cdf, probabilities, positive, count):
    """从 count(v)^0.75 分布中抽样，并条件化排除正上下文。

    在累计分布中跳过正上下文的区间，不使用可能无限循环的拒绝采样。
    """
    available_mass = 1.0 - probabilities[positive]
    if count == 0 or available_mass <= np.finfo(np.float64).eps:
        return np.empty(0, dtype=np.int64)
    left = cdf[positive] - probabilities[positive]
    samples = rng.random(count) * available_mass
    samples[samples >= left] += probabilities[positive]
    samples = np.minimum(samples, np.nextafter(1.0, 0.0))
    return np.searchsorted(cdf, samples, side="right")


def node2vec(adj, dimensions=32, walk_length=10, num_walks=1, window=2,
             negative_samples=2, epochs=2, p=1.0, q=1.0,
             learning_rate=0.025, seed=42, progress_callback=None):
    """完整手写 Node2Vec：二阶游走 + 频率负采样 + NumPy SGNS。

    每个节点作 num_walks 次起点，使用固定窗口。游走以 int32 保存，不生成
    全量训练样本对矩阵。孤立节点最终返回零向量，覆盖率中不算作已训练。
    progress_callback 接收一个字典，阶段为 sampling/training/complete。
    """
    started = time.perf_counter()
    dimensions = _positive_int(dimensions, "dimensions")
    walk_length = _positive_int(walk_length, "walk_length")
    num_walks = _positive_int(num_walks, "num_walks")
    window = _positive_int(window, "window")
    negative_samples = _positive_int(negative_samples, "negative_samples", allow_zero=True)
    epochs = _positive_int(epochs, "epochs")
    seed = _positive_int(seed, "seed", allow_zero=True)
    p, q = _positive_float(p, "p"), _positive_float(q, "q")
    learning_rate = _positive_float(learning_rate, "learning_rate")
    if progress_callback is not None and not callable(progress_callback):
        raise ValueError("progress_callback 必须可调用")
    adj = _adjacency(adj)
    n = len(adj)
    if n > np.iinfo(np.int32).max:
        raise ValueError("节点数超出 int32 游走下标范围")
    neighbors = [np.asarray(row, dtype=np.int32) for row in adj]
    neighbor_sets = [set(row) for row in adj]
    # 不让漏导反向边的错误静默改变科研合作网络的语义。
    for u, row in enumerate(adj):
        for v in row:
            if u == v or u not in neighbor_sets[v]:
                raise ValueError("Node2Vec 输入必须为去自环的对称无向邻接表")

    streams = np.random.SeedSequence(seed).spawn(3)
    walk_rng, init_rng, train_rng = [np.random.default_rng(s) for s in streams]
    W_in = init_rng.uniform(-0.5 / dimensions, 0.5 / dimensions,
                            size=(n, dimensions)).astype(np.float32)
    W_out = np.zeros((n, dimensions), dtype=np.float32)
    # 不能同时将 W_in 和 W_out 全部置零，否则两者的梯度始终是零。
    visited = np.zeros(n, dtype=bool)
    trained = np.zeros(n, dtype=bool)
    history = []
    total_walks = n * num_walks
    walks = np.full((total_walks, walk_length), -1, dtype=np.int32)
    lengths = np.ones(total_walks, dtype=np.int32)
    counts = np.zeros(n, dtype=np.int64)

    def notify(stage, **kwargs):
        if progress_callback is not None:
            progress_callback(dict(stage=stage, **kwargs))

    row_index = 0
    for _ in range(num_walks):
        for start in walk_rng.permutation(n):
            current = int(start)
            previous = None
            walks[row_index, 0] = current
            counts[current] += 1
            for position in range(1, walk_length):
                candidates = neighbors[current]
                if not len(candidates):
                    break
                if previous is None or (p == 1.0 and q == 1.0):
                    # 无偏基线可直接等概率抽样，省去逐步创建权重数组。
                    following = int(candidates[walk_rng.integers(len(candidates))])
                else:
                    weights = np.array([
                        1.0 / p if int(x) == previous else
                        (1.0 if int(x) in neighbor_sets[previous] else 1.0 / q)
                        for x in candidates
                    ], dtype=np.float64)
                    weights /= weights.max()
                    following = int(walk_rng.choice(candidates, p=weights / weights.sum()))
                walks[row_index, position] = following
                counts[following] += 1
                lengths[row_index] += 1
                previous, current = current, following
            row_index += 1
            if row_index % 1024 == 0 or row_index == total_walks:
                notify("sampling", completed_walks=row_index, total_walks=total_walks)
    visited[:] = counts > 0
    sampling_seconds = time.perf_counter() - started

    if n and np.any(lengths > 1):
        negative_probabilities = counts.astype(np.float64) ** 0.75
        negative_probabilities /= negative_probabilities.sum()
        negative_cdf = np.cumsum(negative_probabilities)
        negative_cdf[-1] = 1.0
        for epoch in range(1, epochs + 1):
            epoch_start = time.perf_counter()
            # 与教师示例一致，按 epoch 线性衰减，最后一轮仍保留正学习率。
            epoch_lr = learning_rate * (1.0 - (epoch - 1) / epochs)
            loss_sum = 0.0
            positive_pairs = 0
            negative_count = 0
            for completed, row in enumerate(train_rng.permutation(total_walks), 1):
                walk = walks[row, :lengths[row]]
                for position, center_value in enumerate(walk):
                    center = int(center_value)
                    for context_position in range(max(0, position - window),
                                                  min(len(walk), position + window + 1)):
                        if position == context_position:
                            continue
                        positive = int(walk[context_position])
                        negatives = _negative_draws(train_rng, negative_cdf,
                                                    negative_probabilities, positive,
                                                    negative_samples)
                        loss_sum += sgns_update(W_in, W_out, center, positive,
                                                negatives, epoch_lr)
                        positive_pairs += 1
                        negative_count += len(negatives)
                        trained[center] = trained[positive] = True
                if completed % 1024 == 0 or completed == total_walks:
                    notify("training", epoch=epoch, epochs=epochs,
                           completed_walks=completed, total_walks=total_walks,
                           positive_pairs=positive_pairs)
            if not np.isfinite(W_in).all() or not np.isfinite(W_out).all():
                raise FloatingPointError("训练产生 NaN/Inf，请降低学习率并检查输入")
            binary_samples = positive_pairs + negative_count
            history.append({
                "epoch": epoch, "learning_rate": epoch_lr,
                "mean_loss": float(loss_sum / binary_samples) if binary_samples else None,
                "positive_pairs": positive_pairs, "negative_samples": negative_count,
                "binary_samples": binary_samples,
                "epoch_elapsed_seconds": time.perf_counter() - epoch_start,
                "elapsed_seconds": time.perf_counter() - started,
            })

    # 没有正上下文的节点不拥有学得的输入表示；零向量也方便近邻检索排除。
    W_in[~trained] = 0.0
    coverage = {
        "total_nodes": n, "start_nodes": n,
        "visited_nodes": int(visited.sum()),
        "visited_fraction": float(visited.mean()) if n else 0.0,
        "positive_trained_nodes": int(trained.sum()),
        "positive_trained_fraction": float(trained.mean()) if n else 0.0,
        "untrained_indices": np.flatnonzero(~trained).tolist(),
    }
    metrics = {
        "history": history, "coverage": coverage,
        "elapsed_seconds": time.perf_counter() - started,
        "sampling_seconds": sampling_seconds,
        "walk_count": total_walks, "walk_positions": int(counts.sum()),
        "corpus_bytes": int(walks.nbytes + lengths.nbytes),
        "negative_distribution": "walk_frequency^0.75 conditioned on not positive context",
        "optimizer": "SGD per positive pair and its negative samples; manual gradients",
        "window_type": "fixed", "seed": seed,
        "stopping_reason": "epochs_completed" if history else "no_positive_pairs",
        "parameters": {
            "dimensions": dimensions, "walk_length": walk_length,
            "num_walks": num_walks, "window": window, "negative_samples": negative_samples,
            "epochs": epochs, "p": p, "q": q, "learning_rate": learning_rate,
        },
    }
    notify("complete", coverage=coverage, elapsed_seconds=metrics["elapsed_seconds"])
    return W_in, metrics


def cosine_topk(embeddings, index, k=10, exclude_indices=None):
    """返回 [(节点下标, 余弦相似度), ...]；不构造 N×N 相似度矩阵。"""
    matrix = np.asarray(embeddings)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("embeddings 必须是有限数构成的二维矩阵")
    index = _positive_int(index, "index", allow_zero=True)
    k = _positive_int(k, "k", allow_zero=True)
    if index >= len(matrix):
        raise ValueError("index 超出节点范围")
    excluded = {index}
    if exclude_indices is not None:
        for vertex in exclude_indices:
            vertex = _positive_int(vertex, "exclude_indices", allow_zero=True)
            if vertex >= len(matrix):
                raise ValueError("排除节点超出范围")
            excluded.add(vertex)
    if k == 0:
        return []
    # 只针对一个查询向量计算 N 个分数，使用 float64 减少数值舍入。
    values = matrix.astype(np.float64, copy=False)
    norms = np.sqrt(np.sum(values * values, axis=1))
    if norms[index] == 0:
        return []
    valid = norms > 0
    valid[list(excluded)] = False
    candidates = np.flatnonzero(valid)
    # 显式逐元素求和，避免部分 macOS BLAS 实现在此小矩阵乘法上的异常警告。
    dot_products = np.sum(values[candidates] * values[index], axis=1)
    similarities = dot_products / (norms[candidates] * norms[index])
    if not np.isfinite(similarities).all():
        raise FloatingPointError("余弦相似度产生 NaN/Inf，请检查向量的数值范围")
    similarities = np.clip(similarities, -1.0, 1.0)
    order = np.lexsort((candidates, -similarities))[:k]
    return [(int(candidates[i]), float(similarities[i])) for i in order]
