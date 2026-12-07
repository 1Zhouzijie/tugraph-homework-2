# 基于 TuGraph 的科研合作网络分析

**PageRank 与 Node2Vec 自主实现**

专业综合实践 · 实验 2　|　作者 Zhou Zijie

ca-CondMat 合作网络包含 23,133 位作者和 93,439 对合作关系。实验用 PageRank 给作者排名，比较不同作者名单能联系到的合作者人数，以及移除这些作者后网络连通性的变化，再用 Node2Vec 分析作者的合作圈，并检验隐藏部分合作关系后，作者向量还能否识别已有的合作者。合作图存于 TuGraph，两种算法均在本地用 Python 编写，通过 REST 读取节点和边。

[算法源码](src/algorithms.py) · [数据处理](src/data_pipeline.py) · [实验汇总](results/summary.json) · [测试记录](results/tests.log) · [结果查询语句](作业2_结果核对.cypher)。

**目录**

- [1 数据来源与图建模](#1-数据来源与图建模)
- [2 实验环境与 TuGraph 数据读写](#2-实验环境与-tugraph-数据读写)
- [3 PageRank 原理与自主实现](#3-pagerank-原理与自主实现)
- [4 PageRank 实验结果](#4-pagerank-实验结果)
- [5 Node2Vec 原理与自主实现](#5-node2vec-原理与自主实现)
- [6 Node2Vec 实验结果](#6-node2vec-实验结果)
- [7 Node2Vec 在科研合作网络中的应用](#7-node2vec-在科研合作网络中的应用)
- [8 测试结果](#8-测试结果)
- [9 本地复现](#9-本地复现)
- [10 仓库结构与结果文件](#10-仓库结构与结果文件)
- [参考资料](#参考资料)

## 1 数据来源与图建模

斯坦福大学 SNAP 发布的 ca-CondMat 数据集记录了 1993 年 1 月至 2003 年 4 月 arXiv 凝聚态物理领域的论文合作关系。每条数据记录包含两个作者编号。两个不同编号出现在同一行，表示这两位作者至少合写过一篇论文。

数据说明：[https://snap.stanford.edu/data/ca-CondMat.html](https://snap.stanford.edu/data/ca-CondMat.html)

原始数据下载：[https://snap.stanford.edu/data/ca-CondMat.txt.gz](https://snap.stanford.edu/data/ca-CondMat.txt.gz)

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/dataset-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/dataset-tablet.svg">
  <img src="figures/tables/dataset.svg" width="100%" alt="原始数据、清洗和入库后的图规模">
</picture>

<details><summary>表格数据</summary>

| 阶段 | 统计项 | 数量 |
| :--- | :--- | ---: |
| 原始数据 | 数据行（不含注释） | 186,936 |
| 原始数据 | 作者节点 | 23,133 |
| 原始数据 | 无向节点对（含自环） | 93,497 |
| 清洗 | 移除的自环 | 58 |
| 清洗 | 无向合作边 | 93,439 |
| 入库 | 有向存储边 | 186,878 |

</details>

原文件里，同一对作者通常有正反两条记录。先提取所有作者编号，去掉两端编号相同的记录，再将每对编号按从小到大排序并去重。导入 TuGraph 时，每对作者各存一条指向对方的边，这样从任一作者出发都能沿出边查到合作者。

![图1 清洗后合作网络的度分布](figures/degree_distribution.png)

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/graph-model-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/graph-model-tablet.svg">
  <img src="figures/tables/graph-model.svg" width="100%" alt="作者节点与合作边的定义">
</picture>

<details><summary>表格数据</summary>

| 图模型 | 含义 |
| :--- | :--- |
| 顶点 `Author` | 每位作者一个顶点，以原始编号 `author_id` 为主键 |
| 边 `COAUTHOR` | 连接两位作者，每对合作关系按两个方向存储 |
| 编号映射 | `author_id` 对应作者在向量矩阵中的行号 |

</details>

![TuGraph 图模型：COAUTHOR 边的两端均为 Author 类型](figures/coauthor_schema_300.png)

图中的圆圈表示顶点类型 `Author`。箭头两端都是该类型，表示一条 `COAUTHOR` 边连接两位共同发表过论文的作者。

### 作者 73647 的局部合作网络

图中展示了作者 73647 的 8 条合作边。中心节点是作者 73647，每个外围节点都代表一位与其合写过论文的作者。

```cypher
MATCH (a:Author {author_id: 73647})-[r:COAUTHOR]->(b:Author)
RETURN a, r, b LIMIT 8;
```

![作者 73647 与其中 8 位合作者](figures/query_coauthor_graph.png)

## 2 实验环境与 TuGraph 数据读写

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/environment-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/environment-tablet.svg">
  <img src="figures/tables/environment.svg" width="100%" alt="本地软件版本与 TuGraph 运行环境">
</picture>

<details><summary>表格数据</summary>

| 本地软件与版本 | 运行环境 |
| :--- | :--- |
| Python 3.9.6 | TuGraph 版本 · 4.5.0 |
| NumPy 2.0.2 | 容器 · tugraph-hw1 |
| requests 2.32.5 | 容器架构 · x86_64 |
| Matplotlib 3.9.4 | 执行路径 · Local Python + TuGraph REST |

</details>

将清洗后的作者表和合作关系表导入 `condmat_hw2` 子图，再通过 REST 分页读取节点和边。Python 按作者整理出边，构建邻接表。

将读回的节点和边按编号排序后计算 SHA-256，所得值与导入前相同。[导入校验记录](results/graph_validation.json)

### 导入后的合作边数

TuGraph 中共有 186,878 条 `COAUTHOR` 边。每对作者的合作关系按两个方向各存一次，对应 93,439 对合作关系。

```cypher
MATCH (:Author)-[r:COAUTHOR]->(:Author)
RETURN count(r) AS directed_records;
```

![TuGraph 中的 186,878 条有向合作边记录](figures/query_edge_count.png)

## 3 PageRank 原理与自主实现

为了找出在科研合作网络中处于重要位置的作者，本实验使用 PageRank 对作者进行排名，并分析排名与合作者人数的关系。

在合作图上随机选一位作者，从这位作者出发，每一步以 85% 的概率随机走向一位合作者，以 15% 的概率重新从全图选一位作者。走过很多步后，落在某位作者上的概率就是这位作者的 PageRank。沿合作边前进时，只有一位合作者的作者总会走向同一个人，有多位合作者的作者则把这部分概率分给不同的人。

### 一轮迭代怎样分配分数

设全图有 N 位作者，初始分数均为 1/N。计算作者 v 的新分数时，要逐一查看其合作者 u。如果 u 有 k 位合作者，那么 v 从 u 得到的分数是 d × PR(u) / k，其中 d 是沿合作边前进的概率。最后，每位作者还会从随机跳转中得到相同的一份 (1−d)/N。

```text
PR_new(v) = (1-d)/N + d*D/N
            + d*sum(PR(u)/out_degree(u), for u -> v)
D = sum(PR(u), for out_degree(u) == 0)
```

合作边按两个方向存储，所以公式中的出度就是作者的合作者人数。D 是所有出度为零的作者在上一轮的分数之和。这部分分数均匀分给全图。本次清洗后的合作图中，每位作者都至少有一位合作者，因此 D 为 0。

### PageRank 分数传播与收敛

代码用两个数组保存每条有向边的两端。对于边 u → v，`source` 记录 u 的下标，`target` 记录 v 的下标。`scores[source] / degrees[source]` 算出每条边分到的份额，`np.bincount` 按接收者 v 把这些份额相加。同一轮的所有贡献都取自旧分数，汇总完才一起更新。

每轮将各作者新旧分数之差取绝对值再求和，得到 L1 差。取绝对值是因为有人的分数上升，就有人的分数下降，直接求和会相互抵消。当 L1 差小于阈值或迭代次数达到上限时，程序停止。

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/pagerank-parameters-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/pagerank-parameters-tablet.svg">
  <img src="figures/tables/pagerank-parameters.svg" width="100%" alt="PageRank 迭代参数">
</picture>

<details><summary>表格数据</summary>

| 阻尼系数 | 迭代上限 | 收敛阈值 |
| :---: | :---: | :---: |
| 0.85 | 200 | 1e-08 |

</details>

源码位置：[src/algorithms.py 第 67–86 行](src/algorithms.py#L67-L86)。

```python
    degrees = np.array([len(row) for row in adj], dtype=np.int64)
    source = np.repeat(np.arange(n, dtype=np.int64), degrees)
    target = np.array([v for row in adj for v in row], dtype=np.int64)
    dangling = degrees == 0
    scores = np.full(n, 1.0 / n, dtype=np.float32)
    history = []
    converged = False
    for iteration in range(1, max_iter + 1):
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
```

## 4 PageRank 实验结果

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/pagerank-results-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/pagerank-results-tablet.svg">
  <img src="figures/tables/pagerank-results.svg" width="100%" alt="PageRank 迭代与收敛结果">
</picture>

<details><summary>表格数据</summary>

| 阶段 | 指标 | 结果 |
| :--- | :--- | ---: |
| 迭代 | 迭代轮数 | 80 |
| 迭代 | 已达到收敛条件 | 是 |
| 收敛 | 最终 L1 差 | 8.981e-09 |
| 收敛 | 分数总和 | 1 |
| 运行 | 耗时（秒） | 0.092812 |

</details>

![图2 PageRank 收敛过程](figures/pagerank_convergence.png)

![图3 PageRank 排名前20的作者](figures/pagerank_top20.png)

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/pagerank-top20-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/pagerank-top20-tablet.svg">
  <img src="figures/tables/pagerank-top20.svg" width="100%" alt="PageRank 排名前 20 的作者">
</picture>

<details><summary>表格数据</summary>

| 排名 | 作者编号 | 合作度 | PageRank | 排名 | 作者编号 | 合作度 | PageRank |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | 73647 | 279 | 0.001102399 | **11** | 22987 | 182 | 0.000474173 |
| **2** | 52658 | 252 | 0.000796335 | **12** | 84209 | 98 | 0.000472357 |
| **3** | 78667 | 201 | 0.000599630 | **13** | 97788 | 158 | 0.000467748 |
| **4** | 101425 | 165 | 0.000569417 | **14** | 9991 | 88 | 0.000447344 |
| **5** | 91392 | 124 | 0.000557726 | **15** | 101191 | 102 | 0.000443755 |
| **6** | 46269 | 142 | 0.000513017 | **16** | 45942 | 138 | 0.000439050 |
| **7** | 101355 | 124 | 0.000510559 | **17** | 15439 | 148 | 0.000429542 |
| **8** | 22757 | 125 | 0.000509750 | **18** | 26075 | 101 | 0.000422919 |
| **9** | 97632 | 190 | 0.000504319 | **19** | 56672 | 92 | 0.000400534 |
| **10** | 46016 | 131 | 0.000478125 | **20** | 8536 | 94 | 0.000395662 |

</details>

合作人数与 PageRank 分数的 Pearson 相关系数为 0.928。作者 73647 有 279 位合作者，在全图中排名第一。

作者 91392 有 124 位合作者，排第 5。作者 97632 有 190 位合作者，排第 9。在 PageRank 的更新式中，每位合作者传来的分数还取决于其上一轮的得分和这份得分要分给多少人。

### TuGraph 中的 PageRank 排名

Python 将每位作者的分数和名次分别写入 `pagerank` 和 `pr_rank`。下图列出前 10 名。作者 73647 排名第一，得分约为 0.001102399，与本地计算结果一致。

```cypher
MATCH (a:Author)
RETURN a.pr_rank AS pr_rank, a.author_id AS author_id, a.pagerank AS pagerank
ORDER BY a.pr_rank LIMIT 20;
```

![TuGraph 中 PageRank 前 10 名作者的编号、名次和得分](figures/query_pagerank.png)

### 排在前面的作者占了多少 PageRank？

把全网作者的 PageRank 相加，总和约为 1。将排名前列作者的分数相加，就能看出按第 3 节的规则长期随机游走时，有多少比例的停留会落在这些作者身上。

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/pagerank-share-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/pagerank-share-tablet.svg">
  <img src="figures/tables/pagerank-share.svg" width="100%" alt="排名靠前的作者及其 PageRank 分数占比">
</picture>

<details><summary>表格数据</summary>

| 范围 | 人数 | 人数占比 | 分数占比 |
| :--- | ---: | ---: | ---: |
| 前 20 名 | 20 | 0.09% | 1.05% |
| 前 100 名 | 100 | 0.43% | 3.46% |
| 前 1% | 232 | 1.00% | 6.33% |
| 前 10% | 2,314 | 10.00% | 29.42% |

</details>

排名前 1% 的 232 位作者占总分的 6.33%。把范围扩大到前 10%，随机游走每 100 次停留中，平均约有 29 次落在这组作者身上。

### 选一批作者，能直接联系到多少位不同的合作者？

假设选出一批作者，请每人将一则会议通知转给自己的直接合作者。在原图上沿合作边走一步，统计名单外能联系到的不同作者。一个人即使与多位入选作者合作，也只算一次。对比 PageRank 排名、合作人数排名和等概率随机选人。随机组在全图不放回抽取同样人数，重复 100 次取平均。

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/pagerank-reach-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/pagerank-reach-tablet.svg">
  <img src="figures/tables/pagerank-reach.svg" width="100%" alt="三种作者名单直接联系到的合作者人数">
</picture>

<details><summary>表格数据</summary>

| 入选人数 | PageRank | 合作人数 | 随机均值 |
| ---: | ---: | ---: | ---: |
| 20 | 2,156 | 1,984 | 152.5 |
| 100 | 5,022 | 4,435 | 769.5 |
| 232 | 7,321 | 6,561 | 1,675.1 |

</details>

选 100 人时，PageRank 名单能多联系到 587 位不同作者。合作人数名单有 8,930 条边通向名单外，去重后是 4,435 人。PageRank 名单有 8,683 条边通向名单外，去重后是 5,022 人。合作人数名单虽然多出 247 条对外合作边，重复联系同一人的次数也多了 834 次。

### 移除排名靠前的作者，原有合作网络会怎样变化？

原图最大的连通分量有 21,363 位作者，其中任意两人都能沿合作边相连。在图的副本上分别移除上一项实验各份名单中的作者及其合作边，两份排名都沿用原图的顺序。下表统计原最大分量中有多少位作者仍在图上，却已无法沿合作边到达剩下的最大一组。

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/pagerank-connectivity-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/pagerank-connectivity-tablet.svg">
  <img src="figures/tables/pagerank-connectivity.svg" width="100%" alt="移除作者后与原最大连通分量分开的作者人数">
</picture>

<details><summary>表格数据</summary>

| 移除人数 | PageRank | 合作人数 | 随机均值 |
| ---: | ---: | ---: | ---: |
| 20 | 76 | 44 | 3.6 |
| 100 | 210 | 144 | 20.2 |
| 232 | 386 | 243 | 48.4 |

</details>

PageRank 前 100 名都在原最大分量内。移除这 100 位后，最大一组还有 21,053 人，另有 210 位作者分散到较小的组中。按合作人数选出的前 100 名对应 144 人，随机移除 100 人平均对应 20.2 人。在这张合作图上，移除 PageRank 高分作者后，更多原本相连的作者与主群分开。[名单覆盖与连通性实验](results/pagerank_connectivity.json)

## 5 Node2Vec 原理与自主实现

两位作者即使没有合写过论文，也可能有多位共同合作者。为了比较他们在合作网络中的位置，本实验用 Node2Vec 把每位作者表示成一个向量，再用余弦相似度查找向量最接近的作者。

首先，从一位作者出发，在其合作者中随机选一人作为下一站，再从下一站的合作者中继续选择。基线实验让每位作者分别当两次起点，每条路线记录 20 个位置，包括起点，途中也可以回到同一位作者。这样，23,133 位作者一共生成 46,266 条游走序列。

随后用 Skip-gram 负采样模型（SGNS）学习向量。对每个正样本，程序另外抽取两位作者与中心作者配对，作为负样本。每次更新都以提高正样本的配对得分、降低负样本的配对得分为目标。如果两位作者的游走窗口里经常出现相同的人，他们的向量就倾向于相似。同一批游走序列用于训练 5 轮，最终每位作者得到一个 32 维向量。

### Node2Vec 二阶转移概率

```text
Given previous node t, current node v, candidate x in N(v):
weight(t,v,x) = 1/p   if x == t
                1     if x is adjacent to t
                1/q   otherwise
P(x | t,v) = weight(t,v,x) / sum(weight(t,v,z), z in N(v))
```

第一步在起点的邻居中等概率选择。此后，p 越小，越容易回到上一个节点。q 越小，越容易走向与上一个节点相距两步的邻居。p 和 q 都等于 1 时，每一步都等概率选择邻居。

源码位置：[src/algorithms.py 第 96–120 行](src/algorithms.py#L96-L120)。

```python
def transition_probabilities(adj, previous, current, p=1.0, q=1.0):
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
    weights /= weights.max()
    return neighbors, weights / weights.sum()
```

### SGNS 梯度更新

固定一个中心节点，将游走序列中落入前后窗口的节点作为正上下文。负采样概率与节点在序列中出现次数的 0.75 次方成正比，抽样时排除当前正上下文。输入向量 `W_in` 用小随机数初始化，输出向量 `W_out` 从零开始。训练结束后，取 `W_in` 的每一行作为对应作者的嵌入。

正样本的标签 y 为 1，负样本为 0。模型对中心向量 u 和上下文向量 v 求点积，再用 sigmoid 映射为概率。每次取一个正样本及其负样本，用更新前的参数一起计算梯度。若某个负节点被重复抽中，用 NumPy 的 `add.at` 累加它的各次梯度。

```text
s = sigmoid(dot(u_old, v_old))
g = learning_rate * (y-s)
u_new = u_old + g*v_old
v_new = v_old + g*u_old
loss = logaddexp(0, dot(u_old,v_old)) - y*dot(u_old,v_old)
```

源码位置：[src/algorithms.py 第 123–145 行](src/algorithms.py#L123-L145)。

```python
def sgns_update(W_in, W_out, center, positive, negative_indices, learning_rate):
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
    gradient[0] += learning_rate
    W_in[center] += gradient @ old_output
    np.add.at(W_out, contexts, gradient[:, None] * old_input[None, :])
    return float(np.logaddexp(0.0, scores).sum(dtype=np.float64) - float(scores[0]))
```

### 训练参数

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/node2vec-parameters-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/node2vec-parameters-tablet.svg">
  <img src="figures/tables/node2vec-parameters.svg" width="100%" alt="Node2Vec 随机游走与向量训练参数">
</picture>

<details><summary>表格数据</summary>

| 游走与复现 | 设置 | 向量训练 | 设置 |
| :--- | ---: | :--- | ---: |
| 游走节点数 | 20 | 向量维度 | 32 |
| 每节点游走次数 | 2 | 上下文窗口半径 | 2 |
| 返回参数 p | 1 | 负样本数 | 2 |
| 出入参数 q | 1 | 训练轮数 | 5 |
| 随机种子 | 42 | 学习率 | 0.05 |

</details>

各轮使用同一批游走序列，学习率按轮次线性衰减。

## 6 Node2Vec 实验结果

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/node2vec-results-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/node2vec-results-tablet.svg">
  <img src="figures/tables/node2vec-results.svg" width="100%" alt="Node2Vec 训练与采样结果">
</picture>

<details><summary>表格数据</summary>

| 类别 | 指标 | 实测值 |
| :--- | :--- | ---: |
| 训练 | 训练节点数 | 23,133 |
| 训练 | 训练覆盖率 | 100.00% |
| 训练 | 嵌入维度 | 32 |
| 训练 | 总耗时（秒） | 214.579365 |
| 采样 | 游走条数 | 46,266 |
| 采样 | 累计正样本对 | 17,118,420 |
| 采样 | 累计负样本 | 34,236,840 |

</details>

### 作者向量的覆盖情况

基线模型（q=1）训练完成后，Python 将向量写入作者节点的 `embedding` 属性。TuGraph 中的 23,133 位作者均有 32 维向量，覆盖率为 100%。

```cypher
MATCH (a:Author)
RETURN '图中作者总数' AS item, count(a) AS authors
UNION ALL
MATCH (a:Author)
WHERE a.embedding REGEXP '^([^,]+,){31}[^,]+$'
RETURN '具有 32 维向量的作者数' AS item, count(a) AS authors;
```

![作者总数与具有 32 维向量的作者数均为 23,133](figures/query_embeddings.png)

### 训练损失

![图4 Node2Vec 训练损失](figures/node2vec_loss.png)

基线的平均二分类损失从第 1 轮的 0.678391 降至第 5 轮的 0.095732。每轮损失按该轮全部正负样本取平均。

### 参数对比

这组实验考察改变随机游走的方向后，同一位作者的近邻名单会变多少。三次训练都固定 p=1，使用相同的随机种子和训练参数，只改变 q。以 q=1 为基线，每一步从当前作者的合作者中等概率选人。相较于基线，q=0.5 更容易走向离上一站较远的作者，q=2 则更容易留在上一站附近。

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/q-training-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/q-training-tablet.svg">
  <img src="figures/tables/q-training.svg" width="100%" alt="不同 q 值下的耗时、损失和训练覆盖率">
</picture>

<details><summary>表格数据</summary>

| q | 耗时（秒） | 最终损失 | 覆盖率 |
| ---: | ---: | ---: | ---: |
| 1 | 214.58 | 0.095732 | 100.00% |
| 0.5 | 223.60 | 0.100307 | 100.00% |
| 2 | 221.27 | 0.088004 | 100.00% |

</details>

三组实验的训练覆盖率都是 100%，即每位作者都参与了正样本训练。最终损失是最后一轮在正、负样本上的平均损失，本次 q=2 时最低（0.0880）。

从至少有 5 位合作者的作者中抽取同一组 30 人（抽样种子 2026）。对每位作者，用三组向量各取余弦相似度最高的 10 位，得到三份可以逐人比较的名单。

下表对每份 10 人名单计算两个比例，再对查询作者取平均。第二列统计名单中有多少人与查询作者合写过论文。第三列统计名单中有多少人也出现在同一作者的 q=1 名单里，顺序可以不同。q=1 与自己的名单完全重合，因此这一行是 100%。

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/q-neighbors-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/q-neighbors-tablet.svg">
  <img src="figures/tables/q-neighbors.svg" width="100%" alt="不同 q 值下的前十名单与基线重合率">
</picture>

<details><summary>表格数据</summary>

| q | 前十中已有合作的比例 | 与 q=1 的重合率 |
| ---: | ---: | ---: |
| 1 | 52.33% | 100.00% |
| 0.5 | 50.00% | 74.33% |
| 2 | 52.00% | 73.67% |

</details>

改变 q 后，每份 10 人名单平均保留了基线中的 7.37 至 7.43 人，约有两三位近邻发生变化。三组名单中已有合作者的占比介于 50.00% 和 52.33% 之间。在这批作者中，游走方向改变了部分近邻人选，但每份名单里仍有大约一半是已有合作者。

## 7 Node2Vec 在科研合作网络中的应用

### 全网最相似的作者，有多少就在合作圈内？

在完整合作图上，用 q=1 的向量为每位作者找出余弦相似度最高的 10 位其他作者。23,133 位作者共产生 231,330 条近邻记录。A 的名单中出现 B 算一条。如果 B 的名单中也有 A，两条分别计数。

对每条记录，先看两人是否合写过论文，再看没有直接合作的两人是否有共同合作者。作为参照，也计算了每位作者从全图其他人中等概率选人时，这三种关系各占多少。

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/neighbor-distance-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/neighbor-distance-tablet.svg">
  <img src="figures/tables/neighbor-distance.svg" width="100%" alt="相似度前十的作者与查询作者之间的合作距离">
</picture>

<details><summary>表格数据</summary>

| 作者关系 | 前十记录数（占比） | 随机期望占比 |
| :--- | ---: | ---: |
| 直接合作 | 97,537 (42.16%) | 0.035% |
| 相隔两步 | 93,096 (40.24%) | 0.402% |
| 其余作者 | 40,697 (17.59%) | 99.563% |

</details>

前十近邻中有 82.41% 可以通过一条或两条合作边找到。随机选人时，这一比例为 0.437%。按向量相似度找人，名单明显集中在作者自己的合作圈内。其余记录中，有 27,968 条的两位作者至少相隔三条合作边，另有 12,729 条来自互不连通的作者。

### 合作者多和合作者少的作者，前十名单有什么不同？

每位作者都有一份十人名单，列出 Node2Vec 找到的、与这位作者向量最相似的十个人。
下图按每位作者已有的合作者人数分为四组。蓝柱表示**十人名单里有多少是合作者**，橙柱表示**已有合作者中有多少进了前十**。每组先把各位作者相应的人数加起来，再计算这两个比例。

![不同合作人数下，前十名单中的合作者占比与已有合作关系覆盖率](figures/neighborhood_by_degree.png)

在只有 1–2 位合作者的一组（5,582 人），合作者占名单名额的 14.6%，这已经覆盖了他们已有合作者的 92.7%。在至少有 11 位合作者的一组（5,028 人），合作者占名单名额的 76.5%，却只覆盖了他们已有合作者的 35.1%。随着合作者人数增加，名单里已有合作者的比例上升。与此同时，每份名单都只有十个名额，能覆盖的合作者比例随之下降。

### 互相进入前十的作者，更常合作吗？

将所有前十名单合在一起，每对作者只计一次。如果 A 和 B 都出现在对方的前十名单中，就归入“互列前十”。如果只有 A 的名单里出现了 B，或只有 B 的名单里出现了 A，就归入“仅一方列入”。

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/mutual-neighbors-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/mutual-neighbors-tablet.svg">
  <img src="figures/tables/mutual-neighbors.svg" width="100%" alt="互列前十与单方列入前十的作者对">
</picture>

<details><summary>表格数据</summary>

| 近邻关系 | 作者对数 | 合作对数 | 合作占比 |
| :--- | ---: | ---: | ---: |
| 互列前十 | 75,395 | 40,262 | 53.40% |
| 仅一方列入 | 80,540 | 17,013 | 21.12% |

</details>

互列前十的作者对，直接合作占比高出 32.28 个百分点。如果想从相似作者名单中找已有合作者，可以先看双方都把对方排进前十的作者对。只看这一组也会漏掉 17,013 对仅出现在单方名单中的直接合作者。[全网近邻统计](results/neighborhood_analysis.json)

### 隐藏合作关系后，Node2Vec 还能把真实合作者排在前面吗？

假设 A 和 B 合写过论文，而 A 和 C 没有合作记录。把 A 与 B 之间的合作边暂时拿掉，只根据图中剩下的关系计算相似度，模型还能把 B 排在 C 前面吗？

实验从 93,439 对合作关系中随机隐藏 9,343 对，为每位作者保留至少一位合作者，再用剩余的 84,096 对关系重新训练 Node2Vec（q=1）。

每次从一对隐藏关系中随机选一人作为 A，另一人就是已知的合作者 B。再随机选 99 位对照作者，他们在剩余的图中都能通过合作关系连到 A，且在原始数据中都没有与 A 合写过论文的记录。隐藏后两人不再连通的有 24 对，找不齐对照作者的有 190 对。余下 9,129 对用于评估，每对做 99 次一对一比较，共 903,771 次。

两种方法都要给 A 的候选人排序。Node2Vec 看候选人与 A 的向量余弦相似度，另一种方法看候选人与 A 有几位共同合作者。每次只比较 B 和一位对照作者。B 排在前面记 1 分，并列记 0.5 分，排在后面记 0 分。表中百分比是每次比较的平均得分。最后两列按隐藏合作边后 A 和 B 是否还有共同合作者分组。

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/hidden-collaborations-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/hidden-collaborations-tablet.svg">
  <img src="figures/tables/hidden-collaborations.svg" width="100%" alt="隐藏合作关系后的排序得分">
</picture>

<details><summary>表格数据</summary>

| 评估项 | 全部 | 有共同合作者 | 无共同合作者 |
| :--- | ---: | ---: | ---: |
| 合作关系（对） | 9,129 | 8,808 | 321 |
| Node2Vec | 98.04% | 98.93% | 73.59% |
| 共同合作者法 | 98.15% | 99.91% | 49.64% |
| 随机排序期望 | 50.00% | 50.00% | 50.00% |

</details>

整体来看，每 100 次比较，Node2Vec 平均得 98.04 分，按共同合作者人数排序得 98.15 分。两种方法整体得分接近，因为样本中有 8,808 对在隐藏合作边后仍有共同合作者，两种方法在这组的得分都很高。

差别出现在没有共同合作者的 321 对。按人数排序时，B 和 A 的共同合作者数是 0，许多对照作者也是 0，打平只能得半分，所以平均得分为 49.64%，接近随机排序。在同一组中，Node2Vec 得到 73.59%。即使少了共同合作者这条线索，向量相似度仍能让真实合作者更常排在对照作者前面。[隐藏边实验记录](results/link_recovery.json)

### 三位作者的前十名单里，谁和他们合写过论文？

以三位作者为例，对照两份名单。一份是 TuGraph 中和这位作者合写过论文的所有人，另一份是 Node2Vec 在全图中找出的、与这位作者向量最相似的十个人。“前十中合作者”统计同时出现在两份名单中的人数。最后一列给出相似度排名第一的作者，括号内是余弦相似度。

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/author-examples-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/author-examples-tablet.svg">
  <img src="figures/tables/author-examples.svg" width="100%" alt="三位作者的合作人数与向量近邻">
</picture>

<details><summary>表格数据</summary>

| 作者 | 合作者总数 | 前十中合作者 | 最相似作者 |
| ---: | ---: | ---: | ---: |
| 73647 | 279 | 10 | 18080（0.926489） |
| 53880 | 77 | 10 | 57626（0.863534） |
| 68456 | 7 | 4 | 61800（0.950133） |

</details>

作者 73647 和 53880 各自的前十位都是已有合作者。他们还有其他合作者，只是与本人的向量相似度排在十名以外。

作者 68456 一共有 7 位合作者，其中 4 位进入了前十。十人名单中余下的 6 位也与 68456 的向量相似，但在原图中和这位作者没有直接合作记录。将这十个编号与 TuGraph 中的合作边核对，得到的 4 人是 49350、55210、61800、77024。[三位作者的完整近邻名单](results/similar_authors.csv)

```cypher
MATCH (a:Author {author_id: 68456})-[:COAUTHOR]->(b:Author)
WHERE b.author_id IN [61800, 49350, 84297, 31298, 92361, 55210, 71233, 77024, 93103, 40453]
RETURN b.author_id AS collaborator
ORDER BY b.author_id;
```

![作者 68456 的向量近邻中有过直接合作的作者编号](figures/query_direct_neighbors.png)

## 8 测试结果

用小图检查算法计算和近邻排序，用模拟数据检查 TuGraph 结果回读。本次 20 项测试全部通过。[测试记录](results/tests.log)

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/tests-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/tests-tablet.svg">
  <img src="figures/tables/tests.svg" width="100%" alt="各类测试的用例数与检查内容">
</picture>

<details><summary>表格数据</summary>

| 测试对象 | 用例 | 检查内容 |
| :--- | ---: | :--- |
| PageRank | 4 | 对称图分数、孤立节点、停止条件、参数范围 |
| Node2Vec 与 SGNS | 7 | 游走、负采样、向量更新、训练覆盖率、固定种子复现 |
| 余弦相似度 | 2 | 近邻得分与排序、排除自身和零向量、同分排序 |
| 图结构与回读 | 7 | 边的完整性、目标子图、作者编号映射、分页与异常数据 |

</details>

## 9 本地复现

以下命令在仓库根目录执行。先启动 Docker Desktop 和已有的 TuGraph 容器。本次服务为 TuGraph 4.5.0，REST 地址为 http://127.0.0.1:7070，实验子图为 `condmat_hw2`。

### 安装依赖

建议使用带 OpenSSL 的 Python 3.10 或以上版本建立虚拟环境。本次使用 Python 3.9.6，依赖版本见第 2 节。

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

### 运行测试与实验

```bash
python3 -m unittest discover -s tests -v
python3 run.py all --rerun
```

程序通过不回显的提示读取 TuGraph 密码。用户名、服务地址可用 `--user`、`--url` 指定，也可设置 `TUGRAPH_USER`、`TUGRAPH_URL`、`TUGRAPH_PASSWORD` 环境变量。

`all --rerun` 会重新导入并核验数据、训练三组参数模型、分析全图近邻，并在隐藏部分合作边后单独训练一组模型。命令结束时更新 README。省略 `--rerun` 时，参数、图指纹和算法源码指纹一致的 Node2Vec 结果可复用缓存。完整合作图上三组模型的采样和训练分别约耗时 215–224 秒。

脚本仅写入 `condmat_hw2` 或 `condmat_hw2_` 开头的实验图，既有图的描述还需与本项目匹配。重复导入使用 upsert，并在导入后核对完整拓扑。

### 按阶段运行

```bash
python3 run.py prepare     # 下载、校验、清洗，生成 CSV
python3 run.py import      # 创建图结构、导入、全量读回核验
python3 run.py fetch       # 通过 REST 重新获取图
python3 run.py experiment  # 使用已验证的 REST 快照计算
python3 run.py writeback   # 回写分数与向量，全量核对
python3 run.py report      # 根据已有结果生成 README.md
```

已有合作图快照和 PageRank 分数时，`python3 run.py pagerank-analysis` 可单独重做第 4 节的分析并更新报告。若还要重做第 7 节，可运行 `python3 run.py applications`。该命令读取本地基线向量，并重新训练隐藏合作边实验所用的模型。

查看已有结果或单独执行 `report` 无需启动数据库。`report` 读取 实验汇总、应用分析结果、图表和源码，不重新训练。报告文字由 [src/build_report.py](src/build_report.py) 生成，修改后执行 `report` 即可更新 README。

## 10 仓库结构与结果文件

```text
作业2/
├── README.md                 # 完整实验报告
├── run.py                    # 分阶段执行入口
├── requirements.txt          # 基础计算、通信和绘图库
├── src/                      # 算法、数据处理、实验及报告生成
├── tests/                    # 算法与数据链路测试
├── data/                     # 原始压缩数据及清洗 CSV
├── figures/                  # 图模型、实验图表与 TuGraph 查询结果截图
├── results/                  # 参数、日志、计算结果和校验记录
└── 作业2_结果核对.cypher       # 平台结果查询
```

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/source-index-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/source-index-tablet.svg">
  <img src="figures/tables/source-index.svg" width="100%" alt="分析代码">
</picture>

<details><summary>文件链接</summary>

| 分析代码 | 内容 |
| :--- | :--- |
| [核心算法](src/algorithms.py) | PageRank、Node2Vec、SGNS 与余弦相似度 |
| [数据处理](src/data_pipeline.py) | 数据清洗、REST 通信、导入及回读核对 |
| [实验流程](src/experiments.py) | 参数设置、对比实验与绘图 |
| [排名分析](src/pagerank_analysis.py) | 分数分布、名单重合与合作边贡献 |
| [连通性分析](src/pagerank_connectivity.py) | 直接联系人数与节点移除实验 |
| [向量近邻](src/neighborhood_analysis.py) | 全图近邻、合作距离与分组统计 |
| [隐藏边实验](src/link_recovery.py) | 隐藏合作关系、重新训练与候选评分 |

</details>

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/data-index-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/data-index-tablet.svg">
  <img src="figures/tables/data-index.svg" width="100%" alt="数据与校验">
</picture>

<details><summary>文件链接</summary>

| 数据与校验 | 内容 |
| :--- | :--- |
| [实验汇总](results/summary.json) | 实验参数与统计结果 |
| [清洗记录](results/preprocessing_stats.json) | 清洗统计与原始文件 SHA-256 |
| [图结构校验](results/graph_validation.json) | 导入后的拓扑完整性 |
| [图快照](results/tugraph_snapshot.json) | 通过 REST 读取的全部节点和边 |
| [导入日志](results/rest_audit_import.json) | 建模、导入与查询记录 |
| [回写日志](results/rest_audit_writeback.json) | 结果回写与查询记录 |
| [回写校验](results/writeback_validation.json) | 全部作者的分数、排名和向量核对结果 |

</details>

<picture>
  <source media="(max-width: 500px)" srcset="figures/tables/results-index-mobile.svg">
  <source media="(max-width: 780px)" srcset="figures/tables/results-index-tablet.svg">
  <img src="figures/tables/results-index.svg" width="100%" alt="结果与日志">
</picture>

<details><summary>文件链接</summary>

| 结果与日志 | 内容 |
| :--- | :--- |
| [作者排名](results/pagerank.csv) | 全部作者的 PageRank 分数与排名 |
| [分数分解](results/pagerank_analysis.json) | 排名重合人数与分数来源 |
| [连通性结果](results/pagerank_connectivity.json) | 三种名单的联系人数与连通分量变化 |
| [作者向量](results/embeddings.npy) | q=1 基线的完整节点向量 |
| [作者编号](results/author_ids.csv) | 向量行号与原始作者编号的对应关系 |
| [示例近邻](results/similar_authors.csv) | 三位作者各自的前十近邻 |
| [全网近邻](results/neighborhood_analysis.json) | 各类近邻的数量与随机参照 |
| [隐藏边结果](results/link_recovery.json) | 测试边划分、样本量与评分 |
| [训练日志](results/experiment.log) | 采样与训练过程 |
| [测试日志](results/tests.log) | 各项测试运行记录 |

</details>

## 参考资料

SNAP ca-CondMat 数据说明：[https://snap.stanford.edu/data/ca-CondMat.html](https://snap.stanford.edu/data/ca-CondMat.html)

原始数据下载：[https://snap.stanford.edu/data/ca-CondMat.txt.gz](https://snap.stanford.edu/data/ca-CondMat.txt.gz)

Node2Vec 项目与原论文入口：[https://snap.stanford.edu/node2vec/](https://snap.stanford.edu/node2vec/)

TuGraph 4.5.0 REST 接口：[https://tugraph-db.readthedocs.io/en/v4.5.0/7.client-tools/9.restful-api-legacy.html](https://tugraph-db.readthedocs.io/en/v4.5.0/7.client-tools/9.restful-api-legacy.html)
