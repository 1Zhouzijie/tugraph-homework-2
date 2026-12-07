// 实验图 condmat_hw2

// 第 1 节：局部合作图
MATCH (a:Author {author_id: 73647})-[r:COAUTHOR]->(b:Author)
RETURN a, r, b LIMIT 8;

// 第 2 节：有向边记录数
MATCH (:Author)-[r:COAUTHOR]->(:Author)
RETURN count(r) AS directed_records;

// 第 4 节：PageRank 前 20 名
MATCH (a:Author)
RETURN a.pr_rank AS pr_rank, a.author_id AS author_id, a.pagerank AS pagerank
ORDER BY a.pr_rank LIMIT 20;

// 第 6 节：32 维作者向量的覆盖情况
MATCH (a:Author)
RETURN '图中作者总数' AS item, count(a) AS authors
UNION ALL
MATCH (a:Author)
WHERE a.embedding REGEXP '^([^,]+,){31}[^,]+$'
RETURN '具有 32 维向量的作者数' AS item, count(a) AS authors;

// 第 7 节：近邻名单中的直接合作者
MATCH (a:Author {author_id: 68456})-[:COAUTHOR]->(b:Author)
WHERE b.author_id IN [61800, 49350, 84297, 31298, 92361, 55210, 71233, 77024, 93103, 40453]
RETURN b.author_id AS collaborator
ORDER BY b.author_id;

// 补充查询：作者数
MATCH (a:Author) RETURN count(a) AS authors;

// 补充查询：自环数
MATCH (a:Author)-[r:COAUTHOR]->(b:Author)
WHERE a.author_id = b.author_id
RETURN count(r) AS self_loops;

// 补充查询：第一名作者的合作人数
MATCH (a:Author {author_id: 73647})-[:COAUTHOR]->(b:Author)
RETURN count(b) AS collaborators;

// 补充查询：列出作者 73647 的部分合作者编号
MATCH (a:Author {author_id: 73647})-[:COAUTHOR]->(b:Author)
RETURN b.author_id AS collaborator ORDER BY b.author_id LIMIT 20;
