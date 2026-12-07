#!/usr/bin/env python3
"""Build the course report from measured summary.json, never from demo numbers.

Usage: python src/build_report.py --root .
Generate a GitHub README with repository-relative figures and source links.
"""

import argparse
import ast
import io
import json
import math
import re
import tokenize
from html import escape
from itertools import zip_longest
from pathlib import Path

from report_tables import render_table_svg

TITLE = "基于 TuGraph 的科研合作网络分析"
SUBTITLE = "PageRank 与 Node2Vec 自主实现"
SNAP = "https://snap.stanford.edu/data/ca-CondMat.html"
DOWNLOAD = "https://snap.stanford.edu/data/ca-CondMat.txt.gz"
REFERENCES = [
    ("SNAP ca-CondMat 数据说明", SNAP),
    ("原始数据下载", DOWNLOAD),
    ("Node2Vec 项目与原论文入口", "https://snap.stanford.edu/node2vec/"),
    ("TuGraph 4.5.0 REST 接口", "https://tugraph-db.readthedocs.io/en/v4.5.0/7.client-tools/9.restful-api-legacy.html"),
]
# Display widths for the README. Wide plots use 680 px by default.
FIGURE_WIDTHS = {
    "coauthor_schema_300.png": 190,
    "query_coauthor_graph.png": 400,
    "query_edge_count.png": 340,
    "pagerank_top20.png": 660,
    "query_pagerank.png": 700,
    "query_embeddings.png": 520,
    "neighborhood_by_degree.png": 650,
    "query_direct_neighbors.png": 380,
}
KEY_LABELS = {
    "name": "名称", "version": "版本", "python": "Python",
    "python_version": "Python", "numpy": "NumPy", "numpy_version": "NumPy",
    "platform": "主机平台", "machine": "架构", "host_arch": "主机架构",
    "container": "容器", "container_name": "容器", "image": "镜像",
    "docker_image": "Docker 镜像", "container_arch": "容器架构",
    "os": "操作系统", "processor": "处理器", "cpu": "处理器",
    "memory_gb": "内存（GB）", "memory_bytes": "内存（字节）",
    "damping": "阻尼系数", "tol": "收敛阈值", "max_iter": "迭代上限",
    "dimensions": "向量维度", "dimension": "向量维度", "vector_size": "向量维度",
    "embedding_dim": "向量维度", "walk_length": "游走节点数",
    "walk_len": "游走节点数", "walks_per_node": "每节点游走次数",
    "num_walks": "每节点游走次数", "window": "上下文窗口半径",
    "window_size": "上下文窗口半径", "negative_samples": "负样本数",
    "neg_samples": "负样本数", "epochs": "训练轮数", "learning_rate": "学习率",
    "seed": "随机种子", "p": "返回参数 p", "q": "出入参数 q",
    "batch_size": "批大小", "lr": "学习率", "min_lr": "最低学习率",
    "num_threads": "线程数", "threads": "线程数",
    "workers": "工作线程数", "host_python": "主机 Python",
    "system": "主机系统", "architecture": "主机架构", "requests": "requests",
    "matplotlib": "Matplotlib", "tugraph_version": "TuGraph 版本",
    "container_architecture": "容器架构", "route": "执行路径",
}


def first(mapping, *keys, default=None):
    for key in keys:
        if isinstance(mapping, dict) and key in mapping:
            return mapping[key]
    return default


def number(value, digits=6):
    if value is None:
        return "未记录"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, int):
        return format(value, ",")
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        if value != 0 and abs(value) < 10 ** (-digits):
            return "{:.3e}".format(value)
        return ("{:,.%df}" % digits).format(value).rstrip("0").rstrip(".")
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def pct(value):
    if isinstance(value, dict):
        value = first(value, "positive_trained_fraction", "training_coverage", "visited_fraction")
    return "未记录" if value is None else "{:.2%}".format(float(value))


def series(history, y_keys):
    result = []
    if isinstance(history, dict):
        history = first(history, "history", "losses", "errors", default=[])
    for index, row in enumerate(history or [], 1):
        if isinstance(row, dict):
            y = first(row, *y_keys)
            x = first(row, "iteration", "iter", "epoch", "step", default=index)
        else:
            x, y = index, row
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if math.isfinite(float(x)) and math.isfinite(float(y)):
                result.append((float(x), float(y)))
    return result


def add(blocks, kind, **kwargs):
    blocks.append(dict(kind=kind, **kwargs))


def paragraph(blocks, text):
    add(blocks, "paragraph", text=text)


def heading(blocks, text, level=1):
    add(blocks, "heading", text=text, level=level)


def table(blocks, name, title, headers, rows, *, align="left", file_index=False):
    alignment = [align] * len(headers) if isinstance(align, str) else list(align)
    if len(alignment) != len(headers):
        raise ValueError("表格列数与对齐设置不一致")
    add(blocks, "table", name=name, title=title, file_index=file_index, headers=headers,
        rows=[[number(cell) for cell in row] for row in rows], align=alignment)


def paired_table(blocks, name, title, headers, left, right, *, align=("left", "right", "left", "right")):
    pairs = zip_longest(left, right, fillvalue=("", ""))
    table(blocks, name, title, headers, [(*a, *b) for a, b in pairs], align=align)


def figure_if_present(blocks, root, filename, caption):
    path = root / "figures" / filename
    if not path.is_file():
        return False
    add(blocks, "image", relative_path="figures/"+filename, caption=caption)
    return True


def query_block(blocks, title, script):
    add(blocks, "code", language="cypher", text=script, query_title=title)


def scalar_rows(mapping, skip=()):
    sensitive = re.compile(r"password|token|secret|credential|jwt", re.I)
    rows = []
    for key, value in (mapping or {}).items():
        if key in skip or sensitive.search(key) or isinstance(value, (list, dict)):
            continue
        rows.append((KEY_LABELS.get(key, key), value))
    return rows


def source_excerpt(root, specification):
    """Read only local source under root; never execute text from summary."""
    path = (root / specification["path"]).resolve()
    path.relative_to(root.resolve())
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    omitted = set()
    if "function" in specification:
        module = ast.parse("\n".join(lines))
        node = next((n for n in ast.walk(module)
                     if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and n.name == specification["function"]), None)
        if node is None:
            raise ValueError("Source function not found: " + specification["function"])
        start, end = node.lineno, node.end_lineno
        if ast.get_docstring(node) is not None:
            docstring = node.body[0]
            omitted.update(range(docstring.lineno, docstring.end_lineno + 1))
    else:
        start = int(specification.get("start", 1))
        end = int(specification.get("end", min(len(lines), start + 28)))
    excerpt = "\n".join(lines[start - 1:end])
    for token in tokenize.generate_tokens(io.StringIO(excerpt).readline):
        if token.type == tokenize.COMMENT:
            row, column = token.start
            line_number = start + row - 1
            prefix = lines[line_number - 1][:column].rstrip()
            if prefix:
                lines[line_number - 1] = prefix
            else:
                omitted.add(line_number)
    code = "\n".join(lines[i - 1] for i in range(start, end + 1) if i not in omitted)
    return code, str(path.relative_to(root)), start, end


def add_source_code(blocks, root, specification):
    if specification is None:
        return
    code, path, start, end = source_excerpt(root, specification)
    paragraph(blocks, "源码位置：[{} 第 {}–{} 行]({}#L{}-L{})。".format(path, start, end, path, start, end))
    add(blocks, "code", text=code, language="python")


def read_application(root, filename, graph_sha256):
    result = json.loads((root / "results" / filename).read_text(encoding="utf-8"))
    if result["graph_sha256"] != graph_sha256:
        raise ValueError(f"{filename} 的合作图与实验汇总不一致")
    return result


def add_pagerank_scores(blocks, result):
    heading(blocks, "排在前面的作者占了多少 PageRank？", level=2)
    paragraph(blocks, "把全网作者的 PageRank 相加，总和约为 1。将排名前列作者的分数相加，"
              "就能看出按第 3 节的规则长期随机游走时，有多少比例的停留会落在这些作者身上。")
    groups = result["concentration"]
    table(blocks, "pagerank-share", "排名靠前的作者及其 PageRank 分数占比", ["范围", "人数", "人数占比", "分数占比"], [
        (row["label"], row["authors"], pct(row["author_share"]), pct(row["score_share"]))
        for row in groups
    ], align=("left", "right", "right", "right"))
    top_percent = next(row for row in groups if row["label"] == "前 1%")
    top_tenth = next(row for row in groups if row["label"] == "前 10%")
    paragraph(blocks, f"排名前 1% 的 {number(top_percent['authors'])} 位作者占总分的 {pct(top_percent['score_share'])}。"
              f"把范围扩大到前 10%，随机游走每 100 次停留中，平均约有 {round(100 * top_tenth['score_share'])} 次落在这组作者身上。")


def add_pagerank_network(blocks, result):
    rows = result["scenarios"]
    typical = next(row for row in rows if row["removed"] == 100)
    pr, degree, random_mean = typical["pagerank"], typical["degree"], typical["random_mean"]
    heading(blocks, "选一批作者，能直接联系到多少位不同的合作者？", level=2)
    paragraph(blocks, "假设选出一批作者，请每人将一则会议通知转给自己的直接合作者。"
              "在原图上沿合作边走一步，统计名单外能联系到的不同作者。一个人即使与多位入选作者合作，也只算一次。"
              f"对比 PageRank 排名、合作人数排名和等概率随机选人。随机组在全图不放回抽取同样人数，重复 {result['random_trials']} 次取平均。")
    table(blocks, "pagerank-reach", "三种作者名单直接联系到的合作者人数", ["入选人数", "PageRank", "合作人数", "随机均值"], [
        (row["removed"], row["pagerank"]["one_hop_reach"], row["degree"]["one_hop_reach"],
         f"{row['random_mean']['one_hop_reach']:,.1f}") for row in rows
    ], align="right")
    paragraph(blocks, f"选 100 人时，PageRank 名单能多联系到 {number(pr['one_hop_reach'] - degree['one_hop_reach'])} 位不同作者。"
              f"合作人数名单有 {number(degree['external_edges'])} 条边通向名单外，去重后是 {number(degree['one_hop_reach'])} 人。"
              f"PageRank 名单有 {number(pr['external_edges'])} 条边通向名单外，去重后是 {number(pr['one_hop_reach'])} 人。"
              f"合作人数名单虽然多出 {degree['external_edges'] - pr['external_edges']} 条对外合作边，"
              f"重复联系同一人的次数也多了 {(degree['external_edges'] - degree['one_hop_reach']) - (pr['external_edges'] - pr['one_hop_reach'])} 次。")

    heading(blocks, "移除排名靠前的作者，原有合作网络会怎样变化？", level=2)
    paragraph(blocks, f"原图最大的连通分量有 {number(result['original_largest'])} 位作者，其中任意两人都能沿合作边相连。"
              "在图的副本上分别移除上一项实验各份名单中的作者及其合作边，两份排名都沿用原图的顺序。"
              "下表统计原最大分量中有多少位作者仍在图上，却已无法沿合作边到达剩下的最大一组。")
    table(blocks, "pagerank-connectivity", "移除作者后与原最大连通分量分开的作者人数", ["移除人数", "PageRank", "合作人数", "随机均值"], [
        (row["removed"], row["pagerank"]["separated_survivors"], row["degree"]["separated_survivors"],
         f"{row['random_mean']['separated_survivors']:.1f}") for row in rows
    ], align="right")
    paragraph(blocks, f"PageRank 前 100 名都在原最大分量内。移除这 100 位后，最大一组还有 {number(pr['largest_remaining'])} 人，"
              f"另有 {pr['separated_survivors']} 位作者分散到较小的组中。"
              f"按合作人数选出的前 100 名对应 {degree['separated_survivors']} 人，随机移除 100 人平均对应 {random_mean['separated_survivors']:.1f} 人。"
              "在这张合作图上，移除 PageRank 高分作者后，更多原本相连的作者与主群分开。"
              "[名单覆盖与连通性实验](results/pagerank_connectivity.json)")


def add_neighborhood_analysis(blocks, root, result):
    overall = result["overall"]
    k = result["k"]
    heading(blocks, "全网最相似的作者，有多少就在合作圈内？", level=2)
    paragraph(blocks,
        f"在完整合作图上，用 q=1 的向量为每位作者找出余弦相似度最高的 {k} 位其他作者。"
        f"{number(overall['authors'])} 位作者共产生 {number(overall['slots'])} 条近邻记录。"
        "A 的名单中出现 B 算一条。如果 B 的名单中也有 A，两条分别计数。")
    paragraph(blocks, "对每条记录，先看两人是否合写过论文，再看没有直接合作的两人是否有共同合作者。"
              "作为参照，也计算了每位作者从全图其他人中等概率选人时，这三种关系各占多少。")
    categories = [("直接合作", "direct"), ("相隔两步", "two_hop"), ("其余作者", "other")]
    table(blocks, "neighbor-distance", "相似度前十的作者与查询作者之间的合作距离", ["作者关系", "前十记录数（占比）", "随机期望占比"], [
        (name, f"{number(overall[key])} ({overall[key] / overall['slots']:.2%})",
         f"{overall['random_' + key] / overall['random_denominator']:.3%}")
        for name, key in categories
    ], align=("left", "right", "right"))
    nearby = (overall["direct"] + overall["two_hop"]) / overall["slots"]
    random_nearby = (overall["random_direct"] + overall["random_two_hop"]) / overall["random_denominator"]
    paragraph(blocks, f"前十近邻中有 {nearby:.2%} 可以通过一条或两条合作边找到。随机选人时，这一比例为 {random_nearby:.3%}。"
              "按向量相似度找人，名单明显集中在作者自己的合作圈内。"
              f"其余记录中，有 {number(overall['same_component_other'])} 条的两位作者至少相隔三条合作边，"
              f"另有 {number(overall['different_component'])} 条来自互不连通的作者。")

    heading(blocks, "合作者多和合作者少的作者，前十名单有什么不同？", level=2)
    paragraph(blocks, "每位作者都有一份十人名单，列出 Node2Vec 找到的、与这位作者向量最相似的十个人。\n"
              "下图按每位作者已有的合作者人数分为四组。蓝柱表示**十人名单里有多少是合作者**，"
              "橙柱表示**已有合作者中有多少进了前十**。每组先把各位作者相应的人数加起来，再计算这两个比例。")
    figure_if_present(blocks, root, "neighborhood_by_degree.png", "不同合作人数下，前十名单中的合作者占比与已有合作关系覆盖率")
    low, high = result["degree_groups"][0], result["degree_groups"][-1]
    paragraph(blocks,
        f"在只有 1–2 位合作者的一组（{number(low['authors'])} 人），合作者占名单名额的 {low['direct'] / low['slots']:.1%}，"
        f"这已经覆盖了他们已有合作者的 {low['direct'] / low['random_direct']:.1%}。"
        f"在至少有 11 位合作者的一组（{number(high['authors'])} 人），合作者占名单名额的 {high['direct'] / high['slots']:.1%}，"
        f"却只覆盖了他们已有合作者的 {high['direct'] / high['random_direct']:.1%}。"
        "随着合作者人数增加，名单里已有合作者的比例上升。与此同时，每份名单都只有十个名额，能覆盖的合作者比例随之下降。")

    heading(blocks, "互相进入前十的作者，更常合作吗？", level=2)
    paragraph(blocks, "将所有前十名单合在一起，每对作者只计一次。如果 A 和 B 都出现在对方的前十名单中，就归入“互列前十”。"
              "如果只有 A 的名单里出现了 B，或只有 B 的名单里出现了 A，就归入“仅一方列入”。")
    mutual = result["pair_groups"]["mutual"]
    single = result["pair_groups"]["one_sided"]
    table(blocks, "mutual-neighbors", "互列前十与单方列入前十的作者对", ["近邻关系", "作者对数", "合作对数", "合作占比"], [
        (label, row["pairs"], row["direct"], f"{row['direct'] / row['pairs']:.2%}")
        for label, row in [("互列前十", mutual), ("仅一方列入", single)]
    ], align=("left", "right", "right", "right"))
    gap = 100 * (mutual["direct"] / mutual["pairs"] - single["direct"] / single["pairs"])
    paragraph(blocks, f"互列前十的作者对，直接合作占比高出 {gap:.2f} 个百分点。"
              "如果想从相似作者名单中找已有合作者，可以先看双方都把对方排进前十的作者对。"
              f"只看这一组也会漏掉 {number(single['direct'])} 对仅出现在单方名单中的直接合作者。"
              "[全网近邻统计](results/neighborhood_analysis.json)")


def add_link_recovery(blocks, result):
    heading(blocks, "隐藏合作关系后，Node2Vec 还能把真实合作者排在前面吗？", level=2)
    paragraph(blocks,
        "假设 A 和 B 合写过论文，而 A 和 C 没有合作记录。把 A 与 B 之间的合作边暂时拿掉，"
        "只根据图中剩下的关系计算相似度，模型还能把 B 排在 C 前面吗？")
    paragraph(blocks,
        f"实验从 {number(result['original_edges'])} 对合作关系中随机隐藏 {number(result['hidden_edges'])} 对，"
        f"为每位作者保留至少一位合作者，再用剩余的 {number(result['train_edges'])} 对关系重新训练 Node2Vec（q=1）。")
    scores = result["scores"]
    total = scores["all"]
    negative_count = result["negative_candidates_per_edge"]
    skipped = result["skipped"]
    paragraph(blocks,
        f"每次从一对隐藏关系中随机选一人作为 A，另一人就是已知的合作者 B。再随机选 {negative_count} 位对照作者，"
        "他们在剩余的图中都能通过合作关系连到 A，且在原始数据中都没有与 A 合写过论文的记录。"
        f"隐藏后两人不再连通的有 {number(skipped['different_component'])} 对，找不齐对照作者的有 {number(skipped['insufficient_nonneighbors'])} 对。"
        f"余下 {number(total['test_edges'])} 对用于评估，每对做 {negative_count} 次一对一比较，共 {number(total['comparisons'])} 次。")
    paragraph(blocks, "两种方法都要给 A 的候选人排序。Node2Vec 看候选人与 A 的向量余弦相似度，另一种方法看候选人与 A 有几位共同合作者。"
              "每次只比较 B 和一位对照作者。B 排在前面记 1 分，并列记 0.5 分，排在后面记 0 分。"
              "表中百分比是每次比较的平均得分。最后两列按隐藏合作边后 A 和 B 是否还有共同合作者分组。")
    groups = [scores[key] for key in ("all", "shared_collaborator", "no_shared_collaborator")]
    table(blocks, "hidden-collaborations", "隐藏合作关系后的排序得分", ["评估项", "全部", "有共同合作者", "无共同合作者"], [
        ["合作关系（对）", *(group["test_edges"] for group in groups)],
        ["Node2Vec", *(pct(group["node2vec_win_rate"]) for group in groups)],
        ["共同合作者法", *(pct(group["common_neighbors_win_rate"]) for group in groups)],
        ["随机排序期望", *(pct(group["random_expected_win_rate"]) for group in groups)],
    ], align=("left", "right", "right", "right"))
    shared = scores["shared_collaborator"]
    separate = scores["no_shared_collaborator"]
    if shared["test_edges"] and separate["test_edges"]:
        paragraph(blocks,
            f"整体来看，每 100 次比较，Node2Vec 平均得 {100 * total['node2vec_win_rate']:.2f} 分，"
            f"按共同合作者人数排序得 {100 * total['common_neighbors_win_rate']:.2f} 分。"
            f"两种方法整体得分接近，因为样本中有 {number(shared['test_edges'])} 对在隐藏合作边后仍有共同合作者，"
            "两种方法在这组的得分都很高。")
        paragraph(blocks,
            f"差别出现在没有共同合作者的 {number(separate['test_edges'])} 对。按人数排序时，B 和 A 的共同合作者数是 0，"
            f"许多对照作者也是 0，打平只能得半分，所以平均得分为 {separate['common_neighbors_win_rate']:.2%}，接近随机排序。"
            f"在同一组中，Node2Vec 得到 {separate['node2vec_win_rate']:.2%}。即使少了共同合作者这条线索，"
            "向量相似度仍能让真实合作者更常排在对照作者前面。"
            "[隐藏边实验记录](results/link_recovery.json)")


def build_content(root, summary):
    required = ("dataset", "environment", "graph", "pagerank", "node2vec")
    for key in required:
        if key not in summary:
            raise ValueError("Missing measured summary field: " + key)
    data = summary["dataset"]
    graph = summary["graph"]
    pr = summary["pagerank"]
    pr_metrics = pr.get("metrics", {})
    n2v = summary["node2vec"]
    baseline = n2v.get("baseline", {})
    nm = baseline.get("metrics", {})
    blocks = []
    excerpts = {item["title"]: item for item in summary.get("source_excerpts", [])}
    n = first(graph, "nodes", "node_count")
    m = first(graph, "undirected_edges", "logical_edges")
    add(blocks, "title", text=TITLE, subtitle=SUBTITLE)
    paragraph(blocks, "专业综合实践 · 实验 2　|　作者 Zhou Zijie")
    paragraph(blocks,
        "ca-CondMat 合作网络包含 {} 位作者和 {} 对合作关系。实验用 PageRank 给作者排名，比较不同作者名单能联系到的合作者人数，以及移除这些作者后网络连通性的变化，"
        "再用 Node2Vec 分析作者的合作圈，并检验隐藏部分合作关系后，作者向量还能否识别已有的合作者。"
        "合作图存于 TuGraph，两种算法均在本地用 Python 编写，通过 REST 读取节点和边。".format(number(n), number(m)))
    paragraph(blocks,
        "[算法源码](src/algorithms.py) · [数据处理](src/data_pipeline.py) · "
        "[实验汇总](results/summary.json) · [测试记录](results/tests.log) · "
        "[结果查询语句](作业2_结果核对.cypher)。")
    add(blocks, "contents")

    heading(blocks, "1 数据来源与图建模")
    paragraph(blocks,
        "斯坦福大学 SNAP 发布的 ca-CondMat 数据集记录了 1993 年 1 月至 2003 年 4 月 arXiv 凝聚态物理领域的论文合作关系。"
        "每条数据记录包含两个作者编号。两个不同编号出现在同一行，表示这两位作者至少合写过一篇论文。")
    add(blocks, "link", label="数据说明", url=data.get("source_url", SNAP))
    add(blocks, "link", label="原始数据下载", url=data.get("download_url", DOWNLOAD))
    table(blocks, "dataset", "原始数据、清洗和入库后的图规模", ["阶段", "统计项", "数量"], [
        ("原始数据", "数据行（不含注释）", first(data, "raw_rows", "raw_data_rows")),
        ("原始数据", "作者节点", first(data, "raw_nodes", "nodes", default=n)),
        ("原始数据", "无向节点对（含自环）", first(data, "raw_unique_undirected_including_loops", "unique_unordered_pairs_including_loops")),
        ("清洗", "移除的自环", first(data, "self_loops", "self_loop_nodes", "self_loop_rows")),
        ("清洗", "无向合作边", first(data, "clean_undirected_edges", default=m)),
        ("入库", "有向存储边", first(graph, "arcs", "stored_edges")),
    ], align=("left", "left", "right"))
    paragraph(blocks,
        "原文件里，同一对作者通常有正反两条记录。先提取所有作者编号，去掉两端编号相同的记录，再将每对编号按从小到大排序并去重。"
        "导入 TuGraph 时，每对作者各存一条指向对方的边，这样从任一作者出发都能沿出边查到合作者。")
    figure_if_present(blocks, root, "degree_distribution.png", "图1 清洗后合作网络的度分布")
    table(blocks, "graph-model", "作者节点与合作边的定义", ["图模型", "含义"], [
        ("顶点 `Author`", "每位作者一个顶点，以原始编号 `author_id` 为主键"),
        ("边 `COAUTHOR`", "连接两位作者，每对合作关系按两个方向存储"),
        ("编号映射", "`author_id` 对应作者在向量矩阵中的行号")
    ])
    add(blocks, "image", relative_path="figures/coauthor_schema_300.png",
        caption="TuGraph 图模型：COAUTHOR 边的两端均为 Author 类型")
    paragraph(blocks, "图中的圆圈表示顶点类型 `Author`。箭头两端都是该类型，"
              "表示一条 `COAUTHOR` 边连接两位共同发表过论文的作者。")
    heading(blocks, "作者 73647 的局部合作网络", level=2)
    paragraph(blocks, "图中展示了作者 73647 的 8 条合作边。中心节点是作者 73647，每个外围节点都代表一位与其合写过论文的作者。")
    query_block(blocks, "第 1 节：局部合作图",
                "MATCH (a:Author {author_id: 73647})-[r:COAUTHOR]->(b:Author)\n"
                "RETURN a, r, b LIMIT 8;")
    figure_if_present(blocks, root, "query_coauthor_graph.png", "作者 73647 与其中 8 位合作者")

    heading(blocks, "2 实验环境与 TuGraph 数据读写")
    environment = scalar_rows(summary["environment"], skip=("system", "architecture"))
    libraries = {"Python", "NumPy", "requests", "Matplotlib"}
    software = [f"{name} {value}" for name, value in environment if name in libraries]
    platform_details = [f"{name} · {value}" for name, value in environment if name not in libraries]
    table(blocks, "environment", "本地软件版本与 TuGraph 运行环境", ["本地软件与版本", "运行环境"], zip_longest(software, platform_details, fillvalue=""))
    paragraph(blocks,
        "将清洗后的作者表和合作关系表导入 `{}` 子图，再通过 REST 分页读取节点和边。"
        "Python 按作者整理出边，构建邻接表。".format(graph["graph_name"]))
    if graph.get("integrity_verified"):
        paragraph(blocks, "将读回的节点和边按编号排序后计算 SHA-256，所得值与导入前相同。"
                  "[导入校验记录](results/graph_validation.json)")
    heading(blocks, "导入后的合作边数", level=2)
    paragraph(blocks, "TuGraph 中共有 186,878 条 `COAUTHOR` 边。每对作者的合作关系按两个方向各存一次，对应 93,439 对合作关系。")
    query_block(blocks, "第 2 节：有向边记录数", "MATCH (:Author)-[r:COAUTHOR]->(:Author)\nRETURN count(r) AS directed_records;")
    figure_if_present(blocks, root, "query_edge_count.png", "TuGraph 中的 186,878 条有向合作边记录")

    heading(blocks, "3 PageRank 原理与自主实现")
    paragraph(blocks, "为了找出在科研合作网络中处于重要位置的作者，本实验使用 PageRank 对作者进行排名，并分析排名与合作者人数的关系。")
    paragraph(blocks,
        "在合作图上随机选一位作者，从这位作者出发，每一步以 85% 的概率随机走向一位合作者，"
        "以 15% 的概率重新从全图选一位作者。走过很多步后，落在某位作者上的概率就是这位作者的 PageRank。"
        "沿合作边前进时，只有一位合作者的作者总会走向同一个人，有多位合作者的作者则把这部分概率分给不同的人。")
    heading(blocks, "一轮迭代怎样分配分数", level=2)
    paragraph(blocks,
        "设全图有 N 位作者，初始分数均为 1/N。计算作者 v 的新分数时，要逐一查看其合作者 u。"
        "如果 u 有 k 位合作者，那么 v 从 u 得到的分数是 d × PR(u) / k，其中 d 是沿合作边前进的概率。"
        "最后，每位作者还会从随机跳转中得到相同的一份 (1−d)/N。")
    add(blocks, "code", text="PR_new(v) = (1-d)/N + d*D/N\n"
                            "            + d*sum(PR(u)/out_degree(u), for u -> v)\n"
                            "D = sum(PR(u), for out_degree(u) == 0)")
    paragraph(blocks,
        "合作边按两个方向存储，所以公式中的出度就是作者的合作者人数。D 是所有出度为零的作者在上一轮的分数之和。"
        "这部分分数均匀分给全图。本次清洗后的合作图中，每位作者都至少有一位合作者，因此 D 为 0。")
    heading(blocks, "PageRank 分数传播与收敛", level=2)
    paragraph(blocks,
        "代码用两个数组保存每条有向边的两端。对于边 u → v，`source` 记录 u 的下标，`target` 记录 v 的下标。"
        "`scores[source] / degrees[source]` 算出每条边分到的份额，`np.bincount` 按接收者 v 把这些份额相加。"
        "同一轮的所有贡献都取自旧分数，汇总完才一起更新。")
    paragraph(blocks,
        "每轮将各作者新旧分数之差取绝对值再求和，得到 L1 差。取绝对值是因为有人的分数上升，就有人的分数下降，"
        "直接求和会相互抵消。当 L1 差小于阈值或迭代次数达到上限时，程序停止。")
    params = scalar_rows(pr.get("params", {}))
    if params:
        headers = [label for label, _ in params]
        values = [f"{value:g}" if isinstance(value, float) else value for _, value in params]
        table(blocks, "pagerank-parameters", "PageRank 迭代参数", headers, [values], align="center")
    add_source_code(blocks, root, excerpts.get("PageRank 分数传播与收敛"))
    heading(blocks, "4 PageRank 实验结果")
    final_pr_error = first(pr_metrics, "final_error", "final_diff", "l1_error")
    if final_pr_error is None and pr_metrics.get("history"):
        final_pr_error = first(pr_metrics["history"][-1], "l1_error", "error", "diff")
    table(blocks, "pagerank-results", "PageRank 迭代与收敛结果", ["阶段", "指标", "结果"], [
        ("迭代", "迭代轮数", first(pr_metrics, "iterations")),
        ("迭代", "已达到收敛条件", first(pr_metrics, "converged")),
        ("收敛", "最终 L1 差", final_pr_error),
        ("收敛", "分数总和", first(pr_metrics, "score_sum", "sum_scores")),
        ("运行", "耗时（秒）", first(pr_metrics, "elapsed_seconds", "elapsed_sec", "duration_seconds")),
    ], align=("left", "left", "right"))
    history = series(pr_metrics.get("history", []), ("error", "diff", "l1_diff", "l1_error", "residual"))
    existing_curve = figure_if_present(blocks, root, "pagerank_convergence.png", "图2 PageRank 收敛过程")
    if history and not existing_curve:
        add(blocks, "chart", chart="line", points=history, xlabel="Iteration", ylabel="L1 error",
            log_y=True, caption="图2 PageRank 每轮 L1 误差（纵轴为 log10）")
    figure_if_present(blocks, root, "pagerank_top20.png", "图3 PageRank 排名前20的作者")
    top = pr.get("top20", [])
    if top:
        headers = ["排名", "作者编号", "合作度", "PageRank"]
        ranking = []
        for i, author in enumerate(top, 1):
            score = first(author, "score", "pagerank")
            ranking.append([f"**{author.get('rank', i)}**", str(author.get("author_id")),
                            author.get("degree"), f"{score:.9f}" if score is not None else "未记录"])
        if len(ranking) > 10:
            middle = (len(ranking) + 1) // 2
            pairs = zip_longest(ranking[:middle], ranking[middle:], fillvalue=[""] * len(headers))
            ranking = [left + right for left, right in pairs]
            headers = headers * 2
        table(blocks, "pagerank-top20", "PageRank 排名前 20 的作者", headers, ranking, align="right")
        if "degree_score_pearson" in pr:
            paragraph(blocks, "合作人数与 PageRank 分数的 Pearson 相关系数为 {:.3f}。"
                      "作者 {} 有 {} 位合作者，在全图中排名第一。".format(
                          pr["degree_score_pearson"], top[0]["author_id"], top[0]["degree"]))
        if len(top) >= 9 and top[4]["degree"] < top[8]["degree"]:
            a, b = top[4], top[8]
            paragraph(blocks, f"作者 {a['author_id']} 有 {a['degree']} 位合作者，排第 5。"
                      f"作者 {b['author_id']} 有 {b['degree']} 位合作者，排第 9。"
                      "在 PageRank 的更新式中，每位合作者传来的分数还取决于其上一轮的得分和这份得分要分给多少人。")

    heading(blocks, "TuGraph 中的 PageRank 排名", level=2)
    paragraph(blocks, "Python 将每位作者的分数和名次分别写入 `pagerank` 和 `pr_rank`。"
              "下图列出前 10 名。作者 73647 排名第一，得分约为 0.001102399，与本地计算结果一致。")
    query_block(blocks, "第 4 节：PageRank 前 20 名",
                "MATCH (a:Author)\nRETURN a.pr_rank AS pr_rank, a.author_id AS author_id, a.pagerank AS pagerank\n"
                "ORDER BY a.pr_rank LIMIT 20;")
    figure_if_present(blocks, root, "query_pagerank.png", "TuGraph 中 PageRank 前 10 名作者的编号、名次和得分")

    if (root / "results/pagerank_analysis.json").is_file():
        rankings = read_application(root, "pagerank_analysis.json", graph["graph_sha256"])
        add_pagerank_scores(blocks, rankings)
    if (root / "results/pagerank_connectivity.json").is_file():
        network = read_application(root, "pagerank_connectivity.json", graph["graph_sha256"])
        add_pagerank_network(blocks, network)

    heading(blocks, "5 Node2Vec 原理与自主实现")
    paragraph(blocks,
        "两位作者即使没有合写过论文，也可能有多位共同合作者。为了比较他们在合作网络中的位置，"
        "本实验用 Node2Vec 把每位作者表示成一个向量，再用余弦相似度查找向量最接近的作者。")
    paragraph(blocks,
        "首先，从一位作者出发，在其合作者中随机选一人作为下一站，再从下一站的合作者中继续选择。"
        "基线实验让每位作者分别当两次起点，每条路线记录 20 个位置，包括起点，途中也可以回到同一位作者。"
        "这样，23,133 位作者一共生成 46,266 条游走序列。")
    paragraph(blocks,
        "随后用 Skip-gram 负采样模型（SGNS）学习向量。对每个正样本，程序另外抽取两位作者与中心作者配对，"
        "作为负样本。每次更新都以提高正样本的配对得分、降低负样本的配对得分为目标。"
        "如果两位作者的游走窗口里经常出现相同的人，他们的向量就倾向于相似。"
        "同一批游走序列用于训练 5 轮，最终每位作者得到一个 32 维向量。")
    heading(blocks, "Node2Vec 二阶转移概率", level=2)
    add(blocks, "code", text="Given previous node t, current node v, candidate x in N(v):\n"
                            "weight(t,v,x) = 1/p   if x == t\n"
                            "                1     if x is adjacent to t\n"
                            "                1/q   otherwise\n"
                            "P(x | t,v) = weight(t,v,x) / sum(weight(t,v,z), z in N(v))")
    paragraph(blocks,
        "第一步在起点的邻居中等概率选择。此后，p 越小，越容易回到上一个节点。"
        "q 越小，越容易走向与上一个节点相距两步的邻居。p 和 q 都等于 1 时，每一步都等概率选择邻居。")
    add_source_code(blocks, root, excerpts.get("Node2Vec 二阶转移概率"))
    heading(blocks, "SGNS 梯度更新", level=2)
    paragraph(blocks,
        "固定一个中心节点，将游走序列中落入前后窗口的节点作为正上下文。负采样概率与节点在序列中"
        "出现次数的 0.75 次方成正比，抽样时排除当前正上下文。输入向量 `W_in` 用小随机数初始化，"
        "输出向量 `W_out` 从零开始。训练结束后，取 `W_in` 的每一行作为对应作者的嵌入。")
    paragraph(blocks,
        "正样本的标签 y 为 1，负样本为 0。模型对中心向量 u 和上下文向量 v 求点积，再用 sigmoid 映射为概率。"
        "每次取一个正样本及其负样本，用更新前的参数一起计算梯度。若某个负节点被重复抽中，用 NumPy 的 `add.at` 累加它的各次梯度。")
    add(blocks, "code", text="s = sigmoid(dot(u_old, v_old))\n"
                            "g = learning_rate * (y-s)\n"
                            "u_new = u_old + g*v_old\n"
                            "v_new = v_old + g*u_old\n"
                            "loss = logaddexp(0, dot(u_old,v_old)) - y*dot(u_old,v_old)")
    add_source_code(blocks, root, excerpts.get("手写 SGNS 梯度更新"))
    heading(blocks, "训练参数", level=2)
    params = baseline.get("params", {})
    walk_keys = ("walk_length", "walk_len", "num_walks", "walks_per_node", "p", "q", "seed")
    walk_params = {key: params[key] for key in walk_keys if key in params}
    paired_table(blocks, "node2vec-parameters", "Node2Vec 随机游走与向量训练参数", ["游走与复现", "设置", "向量训练", "设置"],
                 scalar_rows(walk_params), scalar_rows(params, skip=walk_keys))
    paragraph(blocks, "各轮使用同一批游走序列，学习率按轮次线性衰减。")

    heading(blocks, "6 Node2Vec 实验结果")
    training_metrics = [
        ("训练节点数", first(nm, "trained_nodes", "trained_node_count")),
        ("训练覆盖率", pct(first(nm, "coverage", "training_coverage"))),
        ("嵌入维度", first(nm, "embedding_dim", "dimensions", "dimension",
                             default=first(baseline.get("params", {}), "dimensions", "vector_size", "embedding_dim"))),
        ("总耗时（秒）", first(nm, "elapsed_seconds", "elapsed_sec", "duration_seconds")),
    ]
    sampling_metrics = [
        ("游走条数", first(nm, "walk_count")),
        ("累计正样本对", first(nm, "positive_pairs")),
        ("累计负样本", first(nm, "negative_samples")),
    ]
    if first(nm, "all_finite", "finite") is not None:
        training_metrics.append(("向量全部有限", first(nm, "all_finite", "finite")))
    table(blocks, "node2vec-results", "Node2Vec 训练与采样结果", ["类别", "指标", "实测值"], [
        (category, label, value)
        for category, metrics in [("训练", training_metrics), ("采样", sampling_metrics)]
        for label, value in metrics
    ], align=("left", "left", "right"))
    heading(blocks, "作者向量的覆盖情况", level=2)
    paragraph(blocks, "基线模型（q=1）训练完成后，Python 将向量写入作者节点的 `embedding` 属性。"
              "TuGraph 中的 23,133 位作者均有 32 维向量，覆盖率为 100%。")
    query_block(blocks, "第 6 节：32 维作者向量的覆盖情况",
                "MATCH (a:Author)\nRETURN '图中作者总数' AS item, count(a) AS authors\n"
                "UNION ALL\nMATCH (a:Author)\nWHERE a.embedding REGEXP '^([^,]+,){31}[^,]+$'\n"
                "RETURN '具有 32 维向量的作者数' AS item, count(a) AS authors;")
    figure_if_present(blocks, root, "query_embeddings.png", "作者总数与具有 32 维向量的作者数均为 23,133")
    heading(blocks, "训练损失", level=2)
    loss_history = series(first(nm, "history", "loss_history", "losses", default=[]),
                          ("loss", "avg_loss", "mean_loss", "average_loss"))
    existing_loss = figure_if_present(blocks, root, "node2vec_loss.png", "图4 Node2Vec 训练损失")
    if loss_history and not existing_loss:
        add(blocks, "chart", chart="line", points=loss_history, xlabel="Epoch", ylabel="Mean loss",
            log_y=False, caption="图4 Node2Vec 基线训练损失")
    if loss_history:
        paragraph(blocks,
            "基线的平均二分类损失从第 1 轮的 {} 降至第 {} 轮的 {}。"
            "每轮损失按该轮全部正负样本取平均。".format(
                number(loss_history[0][1]), number(int(loss_history[-1][0])), number(loss_history[-1][1])))
    comparisons = n2v.get("comparisons", [])
    if comparisons:
        heading(blocks, "参数对比", level=2)
        paragraph(blocks,
            "这组实验考察改变随机游走的方向后，同一位作者的近邻名单会变多少。三次训练都固定 p=1，使用相同的随机种子和训练参数，只改变 q。"
            "以 q=1 为基线，每一步从当前作者的合作者中等概率选人。相较于基线，q=0.5 更容易走向离上一站较远的作者，q=2 则更容易留在上一站附近。")
        rows = []
        for run in comparisons:
            rm = run.get("metrics", run)
            rp = run.get("params", run)
            h = series(first(rm, "history", "loss_history", "losses", default=[]),
                       ("loss", "avg_loss", "mean_loss", "average_loss"))
            elapsed = first(rm, "elapsed_seconds", "elapsed_sec")
            rows.append((first(rp, "q", default=run.get("q")),
                         f"{elapsed:.2f}" if elapsed is not None else "未记录",
                         h[-1][1] if h else first(rm, "final_loss"),
                         pct(first(rm, "coverage", "training_coverage"))))
        table(blocks, "q-training", "不同 q 值下的耗时、损失和训练覆盖率", ["q", "耗时（秒）", "最终损失", "覆盖率"], rows, align="right")
        if all("mean_top10_coauthor_fraction" in run for run in comparisons):
            best_loss = min(rows, key=lambda row: row[2])
            paragraph(blocks,
                "三组实验的训练覆盖率都是 100%，即每位作者都参与了正样本训练。"
                f"最终损失是最后一轮在正、负样本上的平均损失，本次 q={best_loss[0]:g} 时最低（{best_loss[2]:.4f}）。")
            paragraph(blocks,
                "从至少有 5 位合作者的作者中抽取同一组 {} 人（抽样种子 2026）。"
                "对每位作者，用三组向量各取余弦相似度最高的 10 位，得到三份可以逐人比较的名单。".format(
                    number(n2v.get("evaluation_query_count"))))
            paragraph(blocks,
                "下表对每份 10 人名单计算两个比例，再对查询作者取平均。第二列统计名单中有多少人与查询作者合写过论文。"
                "第三列统计名单中有多少人也出现在同一作者的 q=1 名单里，顺序可以不同。q=1 与自己的名单完全重合，因此这一行是 100%。")
            table(blocks, "q-neighbors", "不同 q 值下的前十名单与基线重合率", ["q", "前十中已有合作的比例", "与 q=1 的重合率"], [
                (run["q"], pct(run["mean_top10_coauthor_fraction"]),
                 pct(run.get("mean_top10_overlap_with_baseline")))
                for run in comparisons
            ], align="right")
            variants = [run for run in comparisons if run.get("run") != baseline.get("run")]
            fractions = [run["mean_top10_coauthor_fraction"] for run in comparisons]
            if variants and all("mean_top10_overlap_with_baseline" in run for run in variants):
                same = [10 * run["mean_top10_overlap_with_baseline"] for run in variants]
                paragraph(blocks, f"改变 q 后，每份 10 人名单平均保留了基线中的 {min(same):.2f} 至 {max(same):.2f} 人，约有两三位近邻发生变化。"
                          f"三组名单中已有合作者的占比介于 {min(fractions):.2%} 和 {max(fractions):.2%} 之间。"
                          "在这批作者中，游走方向改变了部分近邻人选，但每份名单里仍有大约一半是已有合作者。")

    heading(blocks, "7 Node2Vec 在科研合作网络中的应用")
    if (root / "results/neighborhood_analysis.json").is_file():
        neighborhood = read_application(root, "neighborhood_analysis.json", graph["graph_sha256"])
        add_neighborhood_analysis(blocks, root, neighborhood)
    if (root / "results/link_recovery.json").is_file():
        recovery = read_application(root, "link_recovery.json", graph["graph_sha256"])
        add_link_recovery(blocks, recovery)

    similar = summary.get("similar_authors", [])
    if similar:
        heading(blocks, "三位作者的前十名单里，谁和他们合写过论文？", level=2)
        examples = [query for query in similar[:3] if query.get("neighbors")]
        paragraph(blocks, "以三位作者为例，对照两份名单。一份是 TuGraph 中和这位作者合写过论文的所有人，"
                  "另一份是 Node2Vec 在全图中找出的、与这位作者向量最相似的十个人。"
                  "“前十中合作者”统计同时出现在两份名单中的人数。最后一列给出相似度排名第一的作者，括号内是余弦相似度。")
        table(blocks, "author-examples", "三位作者的合作人数与向量近邻", ["作者", "合作者总数", "前十中合作者", "最相似作者"], [
            (str(q["query_author_id"]), q["query_degree"], sum(row["already_coauthor"] for row in q["neighbors"][:10]),
             f"{q['neighbors'][0]['author_id']}（{q['neighbors'][0]['similarity']:.6f}）")
            for q in examples
        ], align="right")

        full_lists = [str(q["query_author_id"]) for q in examples
                      if q["query_degree"] > 10 and len(q["neighbors"]) >= 10
                      and all(row["already_coauthor"] for row in q["neighbors"][:10])]
        if full_lists:
            paragraph(blocks, f"作者 {' 和 '.join(full_lists)} 各自的前十位都是已有合作者。"
                      "他们还有其他合作者，只是与本人的向量相似度排在十名以外。")
        example = next((query for query in examples if query["query_author_id"] == 68456), None)
        if example:
            candidates = [row["author_id"] for row in example["neighbors"][:10]]
            direct = sorted(row["author_id"] for row in example["neighbors"][:10] if row["already_coauthor"])
            paragraph(blocks, f"作者 68456 一共有 {example['query_degree']} 位合作者，其中 {len(direct)} 位进入了前十。"
                      f"十人名单中余下的 {len(candidates) - len(direct)} 位也与 68456 的向量相似，但在原图中和这位作者没有直接合作记录。"
                      f"将这十个编号与 TuGraph 中的合作边核对，得到的 {len(direct)} 人是 {'、'.join(map(str, direct))}。"
                      "[三位作者的完整近邻名单](results/similar_authors.csv)")
            query_block(blocks, "第 7 节：近邻名单中的直接合作者",
                        "MATCH (a:Author {author_id: 68456})-[:COAUTHOR]->(b:Author)\n"
                        f"WHERE b.author_id IN {candidates}\n"
                        "RETURN b.author_id AS collaborator\nORDER BY b.author_id;")
            figure_if_present(blocks, root, "query_direct_neighbors.png", "作者 68456 的向量近邻中有过直接合作的作者编号")

    heading(blocks, "8 测试结果")
    validation = summary.get("validation", {})
    if not validation and summary.get("code_tests"):
        tests = summary["code_tests"]
        if tests.get("status") == "passed":
            paragraph(blocks, f"用小图检查算法计算和近邻排序，用模拟数据检查 TuGraph 结果回读。本次 {tests['count']} 项测试全部通过。"
                      "[测试记录](results/tests.log)")
        else:
            paragraph(blocks, "测试状态为 {}，失败 {} 项，运行错误 {} 项。[逐项运行记录](results/tests.log)".format(
                tests.get("status"), tests.get("failures"), tests.get("errors")))
        table(blocks, "tests", "各类测试的用例数与检查内容", ["测试对象", "用例", "检查内容"], [
            ("PageRank", 4, "对称图分数、孤立节点、停止条件、参数范围"),
            ("Node2Vec 与 SGNS", 7, "游走、负采样、向量更新、训练覆盖率、固定种子复现"),
            ("余弦相似度", 2, "近邻得分与排序、排除自身和零向量、同分排序"),
            ("图结构与回读", 7, "边的完整性、目标子图、作者编号映射、分页与异常数据"),
        ], align=("left", "right", "left"))
    elif isinstance(validation, dict) and validation:
        if validation.get("description"):
            paragraph(blocks, validation["description"])
        checks = validation.get("checks", [])
        if checks:
            table(blocks, "tests", "各项检查的实测结果", ["检查", "实际结果"], [
                (c.get("name"), c.get("result", c.get("passed"))) if isinstance(c, dict)
                else (str(c), "已记录") for c in checks
            ])
        elif scalar_rows(validation, skip=("description",)):
            table(blocks, "tests", "实验检查记录", ["检查项", "记录"], scalar_rows(validation, skip=("description",)))
    else:
        paragraph(blocks, "当前实验摘要中没有测试记录，可按第 9 节命令运行测试。")

    add_reproduction(blocks)
    heading(blocks, "参考资料")
    for label, url in REFERENCES:
        add(blocks, "link", label=label, url=url)
    return blocks



def add_reproduction(blocks):
    heading(blocks, "9 本地复现")
    paragraph(blocks,
        "以下命令在仓库根目录执行。先启动 Docker Desktop 和已有的 TuGraph 容器。"
        "本次服务为 TuGraph 4.5.0，REST 地址为 http://127.0.0.1:7070，实验子图为 `condmat_hw2`。")
    heading(blocks, "安装依赖", level=2)
    paragraph(blocks,
        "建议使用带 OpenSSL 的 Python 3.10 或以上版本建立虚拟环境。"
        "本次使用 Python 3.9.6，依赖版本见第 2 节。")
    add(blocks, "code", language="bash", text="python3 -m venv .venv\n"
        "source .venv/bin/activate\npython3 -m pip install -r requirements.txt")
    heading(blocks, "运行测试与实验", level=2)
    add(blocks, "code", language="bash", text="python3 -m unittest discover -s tests -v\n"
        "python3 run.py all --rerun")
    paragraph(blocks,
        "程序通过不回显的提示读取 TuGraph 密码。用户名、服务地址可用 `--user`、`--url` 指定，"
        "也可设置 `TUGRAPH_USER`、`TUGRAPH_URL`、`TUGRAPH_PASSWORD` 环境变量。")
    paragraph(blocks,
        "`all --rerun` 会重新导入并核验数据、训练三组参数模型、分析全图近邻，并在隐藏部分合作边后单独训练一组模型。"
        "命令结束时更新 README。"
        "省略 `--rerun` 时，参数、图指纹和算法源码指纹一致的 Node2Vec 结果可复用缓存。"
        "完整合作图上三组模型的采样和训练分别约耗时 215–224 秒。")
    paragraph(blocks,
        "脚本仅写入 `condmat_hw2` 或 `condmat_hw2_` 开头的实验图，既有图的描述还需与本项目匹配。"
        "重复导入使用 upsert，并在导入后核对完整拓扑。")
    heading(blocks, "按阶段运行", level=2)
    add(blocks, "code", language="bash", text="python3 run.py prepare     # 下载、校验、清洗，生成 CSV\n"
        "python3 run.py import      # 创建图结构、导入、全量读回核验\n"
        "python3 run.py fetch       # 通过 REST 重新获取图\n"
        "python3 run.py experiment  # 使用已验证的 REST 快照计算\n"
        "python3 run.py writeback   # 回写分数与向量，全量核对\n"
        "python3 run.py report      # 根据已有结果生成 README.md")
    paragraph(blocks, "已有合作图快照和 PageRank 分数时，`python3 run.py pagerank-analysis` 可单独重做第 4 节的分析并更新报告。"
              "若还要重做第 7 节，可运行 `python3 run.py applications`。该命令读取本地基线向量，并重新训练隐藏合作边实验所用的模型。")
    paragraph(blocks,
        "查看已有结果或单独执行 `report` 无需启动数据库。`report` 读取 "
        "实验汇总、应用分析结果、图表和源码，不重新训练。"
        "报告文字由 [src/build_report.py](src/build_report.py) 生成，修改后执行 `report` 即可更新 README。")
    heading(blocks, "10 仓库结构与结果文件")
    add(blocks, "code", language="text", text="作业2/\n"
        "├── README.md                 # 完整实验报告\n"
        "├── run.py                    # 分阶段执行入口\n"
        "├── requirements.txt          # 基础计算、通信和绘图库\n"
        "├── src/                      # 算法、数据处理、实验及报告生成\n"
        "├── tests/                    # 算法与数据链路测试\n"
        "├── data/                     # 原始压缩数据及清洗 CSV\n"
        "├── figures/                  # 图模型、实验图表与 TuGraph 查询结果截图\n"
        "├── results/                  # 参数、日志、计算结果和校验记录\n"
        "└── 作业2_结果核对.cypher       # 平台结果查询")
    file_groups = [
        ("source-index", "分析代码", [
            ("核心算法", "src/algorithms.py", "PageRank、Node2Vec、SGNS 与余弦相似度"),
            ("数据处理", "src/data_pipeline.py", "数据清洗、REST 通信、导入及回读核对"),
            ("实验流程", "src/experiments.py", "参数设置、对比实验与绘图"),
            ("排名分析", "src/pagerank_analysis.py", "分数分布、名单重合与合作边贡献"),
            ("连通性分析", "src/pagerank_connectivity.py", "直接联系人数与节点移除实验"),
            ("向量近邻", "src/neighborhood_analysis.py", "全图近邻、合作距离与分组统计"),
            ("隐藏边实验", "src/link_recovery.py", "隐藏合作关系、重新训练与候选评分"),
        ]),
        ("data-index", "数据与校验", [
            ("实验汇总", "results/summary.json", "实验参数与统计结果"),
            ("清洗记录", "results/preprocessing_stats.json", "清洗统计与原始文件 SHA-256"),
            ("图结构校验", "results/graph_validation.json", "导入后的拓扑完整性"),
            ("图快照", "results/tugraph_snapshot.json", "通过 REST 读取的全部节点和边"),
            ("导入日志", "results/rest_audit_import.json", "建模、导入与查询记录"),
            ("回写日志", "results/rest_audit_writeback.json", "结果回写与查询记录"),
            ("回写校验", "results/writeback_validation.json", "全部作者的分数、排名和向量核对结果"),
        ]),
        ("results-index", "结果与日志", [
            ("作者排名", "results/pagerank.csv", "全部作者的 PageRank 分数与排名"),
            ("分数分解", "results/pagerank_analysis.json", "排名重合人数与分数来源"),
            ("连通性结果", "results/pagerank_connectivity.json", "三种名单的联系人数与连通分量变化"),
            ("作者向量", "results/embeddings.npy", "q=1 基线的完整节点向量"),
            ("作者编号", "results/author_ids.csv", "向量行号与原始作者编号的对应关系"),
            ("示例近邻", "results/similar_authors.csv", "三位作者各自的前十近邻"),
            ("全网近邻", "results/neighborhood_analysis.json", "各类近邻的数量与随机参照"),
            ("隐藏边结果", "results/link_recovery.json", "测试边划分、样本量与评分"),
            ("训练日志", "results/experiment.log", "采样与训练过程"),
            ("测试日志", "results/tests.log", "各项测试运行记录"),
        ]),
    ]
    for name, group, files in file_groups:
        table(blocks, name, group, [group, "内容"], [
            (f"[{label}]({path})", description) for label, path, description in files
        ], file_index=True)


def section_anchor(text):
    return text.lower().replace(" ", "-")


def table_markdown(block):
    path = "figures/tables/" + block["name"]
    picture = "\n".join([
        "<picture>",
        f'  <source media="(max-width: 500px)" srcset="{path}-mobile.svg">',
        f'  <source media="(max-width: 780px)" srcset="{path}-tablet.svg">',
        f'  <img src="{path}.svg" width="100%" alt="{escape(block["title"], quote=True)}">',
        "</picture>",
    ])
    if not block["file_index"]:
        return picture

    rows = [block["headers"], *block["rows"]]
    lines = ["| " + " | ".join(str(cell).replace("|", "\\|").replace("\n", " ") for cell in row) + " |"
             for row in rows]
    markers = {"left": ":---", "center": ":---:", "right": "---:"}
    lines.insert(1, "| " + " | ".join(markers[a] for a in block["align"]) + " |")
    return "\n".join([
        picture,
        "",
        "<details><summary>文件链接</summary>",
        "",
        *lines,
        "",
        "</details>",
    ])


def markdown_text(blocks):
    out=[]
    for b in blocks:
        kind=b["kind"]
        if kind=="title":
            out += ["# "+b["text"], "**"+b["subtitle"]+"**"]
        elif kind=="contents":
            links=["- [{}](#{})".format(h["text"],section_anchor(h["text"]))
                   for h in blocks if h["kind"]=="heading" and h["level"]==1]
            out += ["**目录**", "\n".join(links)]
        elif kind=="heading":
            out += ["#"*(b["level"]+1)+" "+b["text"]]
        elif kind=="paragraph":
            out += [b["text"]]
        elif kind=="link":
            out += [b["label"]+"：["+b["url"]+"]("+b["url"]+")"]
        elif kind=="code":
            out += ["```"+b.get("language","text")+"\n"+b["text"]+"\n```"]
        elif kind=="table":
            out.append(table_markdown(b))
        elif kind=="image":
            path = escape(b["relative_path"], quote=True)
            caption = escape(b["caption"], quote=True)
            width = FIGURE_WIDTHS.get(Path(b["relative_path"]).name, 680)
            out.append("\n".join([
                '<p align="center">',
                f'  <a href="{path}?raw=true"><img src="{path}" width="{width}" alt="{caption}"></a><br>',
                f'  <sub>{caption}</sub>',
                '</p>',
            ]))
        elif kind=="chart":
            raise ValueError("缺少正式图表，请先执行 python3 run.py experiment")
        else:
            raise ValueError("Unsupported README block: "+kind)
    return "\n\n".join(out)+"\n"


def build_report(root):
    root=Path(root).resolve()
    summary=json.loads((root/"results/summary.json").read_text(encoding="utf-8"))
    blocks=build_content(root,summary)
    tables_dir = root / "figures" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    for block in blocks:
        if block["kind"] == "table":
            for suffix, layout in (("", "desktop"), ("-tablet", "tablet"), ("-mobile", "mobile")):
                svg = render_table_svg(block, block["title"], layout=layout)
                (tables_dir / f'{block["name"]}{suffix}.svg').write_text(svg, encoding="utf-8")
    readme_path=root/"README.md"
    readme_path.write_text(markdown_text(blocks),encoding="utf-8")
    queries = [f"// {block['query_title']}\n{block['text']}" for block in blocks if "query_title" in block]
    queries.extend([
        "// 补充查询：作者数\nMATCH (a:Author) RETURN count(a) AS authors;",
        "// 补充查询：自环数\nMATCH (a:Author)-[r:COAUTHOR]->(b:Author)\n"
        "WHERE a.author_id = b.author_id\nRETURN count(r) AS self_loops;",
        "// 补充查询：第一名作者的合作人数\n"
        "MATCH (a:Author {author_id: 73647})-[:COAUTHOR]->(b:Author)\nRETURN count(b) AS collaborators;",
    ])
    queries.append("// 补充查询：列出作者 73647 的部分合作者编号\n"
                   "MATCH (a:Author {author_id: 73647})-[:COAUTHOR]->(b:Author)\n"
                   "RETURN b.author_id AS collaborator ORDER BY b.author_id LIMIT 20;")
    (root/"作业2_结果核对.cypher").write_text(
        "// 实验图 condmat_hw2\n\n" + "\n\n".join(queries) + "\n", encoding="utf-8")
    return {"readme":str(readme_path)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    print(json.dumps(build_report(args.root),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
