#!/usr/bin/env python3
"""入口：本地算法 + TuGraph REST。运行 python3 run.py --help 查看阶段。"""
import argparse
import getpass
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.cache/matplotlib'))
sys.path.insert(0, str(ROOT/'src'))
from data_pipeline import TuGraphREST, prepare, save_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['all','prepare','import','fetch','experiment','applications','pagerank-analysis','writeback','report'])
    parser.add_argument('--url',default=os.getenv('TUGRAPH_URL','http://127.0.0.1:7070'))
    parser.add_argument('--user',default=os.getenv('TUGRAPH_USER','admin'))
    parser.add_argument('--graph',default=os.getenv('TUGRAPH_GRAPH','condmat_hw2'))
    parser.add_argument('--rerun',action='store_true',help='重新训练 Node2Vec，不使用已验证缓存')
    args=parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_]*',args.graph):
        parser.error('graph 只允许字母开头及字母数字下划线')
    client=None
    if args.stage in ['all','import','fetch','writeback']:
        password=os.getenv('TUGRAPH_PASSWORD') or getpass.getpass('TuGraph 密码（不回显）: ')
        client=TuGraphREST(password,args.url,args.user,args.graph)
    try:
        if args.stage in ['all','prepare','import']:
            nodes,arcs,stats=prepare(ROOT)
        if args.stage in ['all','import']:
            client.ensure_schema()
            elapsed=client.import_graph(nodes,arcs)
            _,_,graph=client.fetch_graph(ROOT,stats['graph_sha256'])
            graph['import_seconds']=elapsed
            save_json(ROOT/'results/graph_validation.json',graph)
        if args.stage=='fetch':
            stats=json.loads((ROOT/'results/preprocessing_stats.json').read_text())
            _,_,graph=client.fetch_graph(ROOT,stats['graph_sha256'])
            save_json(ROOT/'results/graph_validation.json',graph)
        if args.stage in ['all','experiment']:
            from experiments import run_experiments
            run_experiments(ROOT,force=args.rerun)
        if args.stage in ['all','experiment','applications','pagerank-analysis']:
            from pagerank_analysis import run_pagerank_analysis
            from pagerank_connectivity import run_pagerank_connectivity
            run_pagerank_analysis(ROOT)
            run_pagerank_connectivity(ROOT)
        if args.stage in ['all','experiment','applications']:
            from neighborhood_analysis import run_neighborhood_analysis
            from link_recovery import run_link_recovery
            run_neighborhood_analysis(ROOT)
            run_link_recovery(ROOT)
        if args.stage in ['all','writeback']:
            import numpy as np
            summary_path=ROOT/'results/summary.json'
            summary=json.loads(summary_path.read_text())
            if summary['graph']['graph_name'] != args.graph:
                raise ValueError('回写目标图与本次实验来源图不一致')
            ids=np.load(ROOT/'results/author_ids.npy').tolist()
            scores=np.load(ROOT/'results/pagerank.npy')
            emb=np.load(ROOT/'results/embeddings.npy')
            current_ids,_,_=client.fetch_graph(ROOT,summary['graph']['graph_sha256'])
            if current_ids != ids:
                raise ValueError('回写前核对发现作者编号映射发生变化')
            verification=client.write_results(ids,scores,emb)
            save_json(ROOT/'results/rest_audit_writeback.json',client.audit)
            summary['writeback']=verification
            save_json(summary_path,summary)
        if args.stage in ['all','applications','pagerank-analysis','report']:
            from build_report import build_report
            build_report(ROOT)
    finally:
        if client:
            # 分阶段审计只包含必要查询与结果，不保存认证请求、口令或令牌。
            save_json(ROOT/('results/rest_audit_%s.json'%args.stage),client.audit)


if __name__=='__main__':
    main()
