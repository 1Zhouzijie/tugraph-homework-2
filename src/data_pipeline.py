"""ca-CondMat 下载清洗与 TuGraph REST 数据链路，不调用任何图算法。"""
import csv
import gzip
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import requests

SOURCE = 'https://snap.stanford.edu/data/ca-CondMat.txt.gz'
EXPECTED_SHA256 = '11b47db52441ce0140f2ec54999345459fecbc52ff6f9fe3956dc3cad9835872'


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def graph_hash(nodes, arcs):
    h = hashlib.sha256()
    for x in sorted(nodes):
        h.update(('v,%d\n' % x).encode())
    for u, v in sorted(arcs):
        h.update(('e,%d,%d\n' % (u, v)).encode())
    return h.hexdigest()


def prepare(root):
    raw = root / 'data' / 'ca-CondMat.txt.gz'
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        print('下载 SNAP 官方数据……', flush=True)
        with urlopen(SOURCE, timeout=60) as r:
            raw.write_bytes(r.read())
    sha = hashlib.sha256(raw.read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256:
        raise ValueError('源文件 SHA256 与已核对版本不同，请人工核对后再运行')
    nodes, directed, unordered = set(), set(), set()
    raw_rows = loop_rows = 0
    with gzip.open(raw, 'rt', encoding='utf-8') as f:
        for line in f:
            if not line.strip() or line.startswith('#'):
                continue
            u, v = map(int, line.split())
            raw_rows += 1
            nodes.update((u, v))
            directed.add((u, v))
            if u == v:
                loop_rows += 1
                continue
            unordered.add((min(u, v), max(u, v)))
    nodes = sorted(nodes)
    edges = sorted(unordered)
    arcs = sorted([(u, v) for u, v in edges] + [(v, u) for u, v in edges])
    stats = dict(source=SOURCE, source_page='https://snap.stanford.edu/data/ca-CondMat.html',
                 sha256=sha, compressed_bytes=raw.stat().st_size, raw_rows=raw_rows,
                 raw_unique_directed_pairs=len(directed), self_loops=loop_rows,
                 nodes=len(nodes), undirected_edges=len(edges), arcs=len(arcs),
                 graph_sha256=graph_hash(nodes, arcs),
                 checked_at=datetime.now(timezone.utc).isoformat())
    assert (len(nodes), len(edges), len(arcs), raw_rows, loop_rows) == (23133, 93439, 186878, 186936, 58)
    write_csv(root/'data/authors.csv', ['author_id'], ((x,) for x in nodes))
    write_csv(root/'data/collaborations_undirected.csv', ['source_id', 'target_id'], edges)
    write_csv(root/'data/collaborations_bidirectional.csv', ['source_id', 'target_id'], arcs)
    save_json(root/'results/preprocessing_stats.json', stats)
    print('清洗完成：%d 节点，%d 无向边，%d 存储边' % (len(nodes), len(edges), len(arcs)), flush=True)
    return nodes, arcs, stats


class TuGraphREST:
    """TuGraph 4.5.0 legacy /login 与 /cypher。令牌仅保存在内存。"""
    def __init__(self, password, base_url='http://127.0.0.1:7070', user='admin', graph='condmat_hw2'):
        self.base_url = base_url.rstrip('/')
        self.graph = graph
        self.session = requests.Session()
        self.session.trust_env = False
        self.audit = []
        response = self.session.post(self.base_url+'/login', json={'user': user, 'password': password}, timeout=(10, 30))
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict) or not body.get('jwt'):
            raise RuntimeError('登录响应不符合 TuGraph legacy REST 格式，未输出敏感响应')
        self.session.headers['Authorization'] = 'Bearer ' + body['jwt']

    def query(self, script, graph=None, parameters=None, audit_name=None):
        payload = {'graph': graph or self.graph, 'script': script}
        if parameters is not None:
            payload['parameters'] = parameters
        start = time.perf_counter()
        response = self.session.post(self.base_url+'/cypher', json=payload, timeout=(10, 180))
        if not response.ok:
            # 此端点只提交查询，不含口令或令牌。限制错误长度。
            raise RuntimeError('Cypher HTTP %d: %s' % (response.status_code, response.text[:1000]))
        body = response.json()
        if 'result' not in body:
            raise RuntimeError('Cypher 响应没有 result: '+str(body)[:600])
        if audit_name:
            self.audit.append({'step': audit_name, 'query': script, 'result': body,
                               'client_seconds': time.perf_counter()-start})
        return body['result']

    def ensure_schema(self):
        if self.graph != 'condmat_hw2' and not self.graph.startswith('condmat_hw2_'):
            raise ValueError('写入仅限 condmat_hw2 或 condmat_hw2_ 开头的独立实验图')
        graphs = self.query('CALL dbms.graph.listGraphs()', graph='default', audit_name='graphs_before')
        names = {row[0] for row in graphs}
        if self.graph in names:
            config = next(row[1] for row in graphs if row[0] == self.graph)
            config = json.loads(config) if isinstance(config, str) else config
            if config.get('description') != 'ca-CondMat homework 2 REST experiment':
                raise ValueError('同名图已存在但不是本项目创建，停止写入')
        if self.graph not in names:
            # graph 名仅来自受限 CLI 名称；不允许任意插入 Cypher。
            self.query("CALL dbms.graph.createGraph('%s', 'ca-CondMat homework 2 REST experiment', 2)" % self.graph,
                       graph='default', audit_name='create_graph')
        labels = {row[0] for row in self.query('CALL db.vertexLabels()')}
        if 'Author' not in labels:
            self.query("CALL db.createLabel('vertex','Author','author_id',"
                       "['author_id','int64',false],['pagerank','double',true],"
                       "['pr_rank','int64',true],['embedding','string',true])", audit_name='create_author')
        edges = {row[0] for row in self.query('CALL db.edgeLabels()')}
        if 'COAUTHOR' not in edges:
            self.query('CALL db.createLabel(\'edge\',\'COAUTHOR\',\'[["Author","Author"]]\')', audit_name='create_coauthor')
        self.query("CALL db.getLabelSchema('vertex','Author')", audit_name='author_schema')
        self.query("CALL db.getLabelSchema('edge','COAUTHOR')", audit_name='edge_schema')

    def import_graph(self, nodes, arcs, batch_size=1000):
        """使用主键 upsert，重跑同一数据不会增加重复边；不删除任何子图。"""
        start = time.perf_counter()
        for i in range(0, len(nodes), batch_size):
            rows = ','.join('{author_id:%d}' % x for x in nodes[i:i+batch_size])
            self.query("CALL db.upsertVertex('Author',[%s])" % rows)
        print('REST 节点导入完成', flush=True)
        for i in range(0, len(arcs), batch_size):
            rows = ','.join('{src:%d,dst:%d}' % (u, v) for u, v in arcs[i:i+batch_size])
            self.query("CALL db.upsertEdge('COAUTHOR',{type:'Author',key:'src'},"
                       "{type:'Author',key:'dst'},[%s])" % rows)
            if i % (batch_size*20) == 0:
                print('REST 边导入 %d/%d' % (min(i+batch_size, len(arcs)), len(arcs)), flush=True)
        return time.perf_counter()-start

    def fetch_graph(self, root, expected_hash=None, page_size=5000):
        """分页读回全部节点/边，稳定排序；图在此期间不得并发变更。"""
        start = time.perf_counter()
        nodes, arcs = [], []
        for offset in range(0, 10**9, page_size):
            rows = self.query('MATCH (a:Author) RETURN a.author_id ORDER BY a.author_id SKIP %d LIMIT %d' % (offset, page_size))
            nodes.extend(int(row[0]) for row in rows)
            if len(rows) < page_size:
                break
        for offset in range(0, 10**9, page_size):
            rows = self.query('MATCH (a:Author)-[:COAUTHOR]->(b:Author) RETURN a.author_id,b.author_id '
                              'ORDER BY a.author_id,b.author_id SKIP %d LIMIT %d' % (offset, page_size))
            arcs.extend((int(row[0]), int(row[1])) for row in rows)
            if len(rows) < page_size:
                break
        digest = graph_hash(nodes, arcs)
        arcset = set(arcs)
        if len(set(nodes)) != len(nodes) or len(arcset) != len(arcs):
            raise ValueError('TuGraph 数据有重复节点或重复有向边')
        if any(u == v or (v, u) not in arcset for u, v in arcs):
            raise ValueError('TuGraph 图有自环或缺少反向边')
        if expected_hash and digest != expected_hash:
            raise ValueError('REST 读回图与清洗 CSV 不一致，停止算法计算')
        id_to_idx = {x:i for i,x in enumerate(nodes)}
        adj = [[] for _ in nodes]
        for u,v in arcs:
            adj[id_to_idx[u]].append(id_to_idx[v])
        stats = dict(nodes=len(nodes), arcs=len(arcs), undirected_edges=len(arcs)//2,
                     graph_sha256=digest, integrity_verified=bool(expected_hash and digest==expected_hash),
                     source='TuGraph REST /cypher', graph_name=self.graph,
                     isolated_nodes=sum(not a for a in adj), fetch_seconds=time.perf_counter()-start)
        save_json(root/'results/tugraph_snapshot.json', {'author_ids':nodes,'arcs':arcs,'metadata':stats})
        for name, query in [
            ('author_count','MATCH (a:Author) RETURN count(a)'),
            ('stored_edge_count','MATCH (:Author)-[r:COAUTHOR]->(:Author) RETURN count(r)'),
            ('self_loops','MATCH (a:Author)-[r:COAUTHOR]->(b:Author) WHERE a.author_id=b.author_id RETURN count(r)')]:
            self.query(query,audit_name=name)
        return nodes, adj, stats

    def write_results(self, author_ids, scores, embeddings, batch_size=200):
        import numpy as np
        if self.graph != 'condmat_hw2' and not self.graph.startswith('condmat_hw2_'):
            raise ValueError('结果回写仅限本项目实验图')
        if len(author_ids) != len(scores) or len(scores) != len(embeddings):
            raise ValueError('ID/分数/向量长度不匹配')
        if not np.isfinite(scores).all() or not np.isfinite(embeddings).all():
            raise ValueError('结果含非有限数，拒绝回写')
        # 序列化参数采用 JSON 作为 Cypher 字符串常量，输入均为本地计算的数值。
        order = sorted(range(len(scores)), key=lambda i:(-float(scores[i]),author_ids[i]))
        ranks={idx:rank+1 for rank,idx in enumerate(order)}
        for start in range(0,len(author_ids),batch_size):
            rows=[]
            for i in range(start,min(start+batch_size,len(author_ids))):
                vector=json.dumps([float(x) for x in embeddings[i]],separators=(',',':'))
                rows.append('{author_id:%d,pagerank:%s,pr_rank:%d,embedding:%s}' %
                            (author_ids[i],repr(float(scores[i])),ranks[i],json.dumps(vector)))
            self.query("CALL db.upsertVertex('Author',[%s])" % ','.join(rows))
        self.query('MATCH (a:Author) RETURN a.author_id,a.pagerank,a.pr_rank '
                   'ORDER BY a.pr_rank LIMIT 20',audit_name='pagerank_writeback_top20')
        self.query('MATCH (a:Author) WHERE a.embedding IS NOT NULL RETURN count(a)',audit_name='embedding_writeback_count')
        # 全量逐作者验证，而不以提交成功或 Top20 查询替代完整验证。
        by_id={int(author_id):i for i,author_id in enumerate(author_ids)}
        seen=set()
        for offset in range(0,len(author_ids)+1000,1000):
            rows=self.query('MATCH (a:Author) RETURN a.author_id,a.pagerank,a.pr_rank,a.embedding '
                            'ORDER BY a.author_id SKIP %d LIMIT 1000' % offset)
            for author_id,score,rank,vector in rows:
                author_id=int(author_id)
                if author_id not in by_id or author_id in seen:
                    raise ValueError('回写校验发现额外或重复作者')
                i=by_id[author_id]
                actual=np.asarray(json.loads(vector),dtype=np.float32)
                if (not np.isfinite(float(score)) or abs(float(score)-float(scores[i]))>1e-12 or int(rank)!=ranks[i]
                        or actual.shape != embeddings[i].shape or not np.array_equal(actual,embeddings[i])):
                    raise ValueError('作者 %d 的回写数值与本地不一致' % author_id)
                seen.add(author_id)
            if len(rows)<1000:break
        if seen != set(by_id):
            raise ValueError('回写校验缺少作者')
        return {'graph':self.graph,'nodes':len(seen),'embedding_dimensions':int(embeddings.shape[1]),
                'fields':['pagerank','pr_rank','embedding'],'verified':True,
                'method':'full REST readback compared by author_id, rank, score and every vector element'}

