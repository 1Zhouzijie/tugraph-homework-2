"""只使用从 TuGraph REST 导出的图快照开展本地实验。"""
import json
import os
import platform
import time
import hashlib
import io
import unittest
from pathlib import Path
from datetime import datetime, timezone, timedelta

import numpy as np
from algorithms import pagerank, node2vec, cosine_topk
from data_pipeline import save_json, write_csv, graph_hash


def _plot(root, summary, degrees):
    os.environ.setdefault('MPLCONFIGDIR',str(root/'.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font=Path('/System/Library/Fonts/Supplemental/Arial Unicode.ttf')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus':False,'figure.dpi':150,'axes.spines.top':False,
                         'axes.spines.right':False,'font.size':10,'axes.titlesize':13})
    (root/'figures').mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(root/'figures'/name,bbox_inches='tight');plt.close(fig)
    rows=summary['pagerank']['top20']
    fig,ax=plt.subplots(figsize=(9,5))
    ax.barh([str(r['author_id']) for r in rows][::-1],[r['score'] for r in rows][::-1],color='#245B7D')
    ax.set(title='PageRank 排名前20位作者',xlabel='PageRank 分数',ylabel='原始作者编号')
    save(fig,'pagerank_top20.png')
    history=summary['pagerank']['metrics']['history']
    fig,ax=plt.subplots(figsize=(8,4))
    ax.semilogy([r['iteration'] for r in history],[max(r['l1_error'],1e-16) for r in history],color='#245B7D')
    ax.axhline(1e-8,color='#C4703C',linestyle='--',label='停止阈值 1e-8')
    ax.set(title='PageRank 迭代收敛',xlabel='迭代轮数',ylabel='相邻两轮 L1 差');ax.legend()
    save(fig,'pagerank_convergence.png')
    fig,ax=plt.subplots(figsize=(8,4))
    for run in summary['node2vec']['comparisons']:
        hist=run['metrics']['history']
        ax.plot([r['epoch'] for r in hist],[r['mean_loss'] for r in hist],marker='o',label='q=%g'%run['q'])
    ax.set(title='Node2Vec 训练期间平均二分类损失',xlabel='Epoch',ylabel='平均损失')
    ax.set_xticks(range(1,summary['node2vec']['baseline']['params']['epochs']+1));ax.legend()
    save(fig,'node2vec_loss.png')
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    runs=summary['node2vec']['comparisons'];labels=[str(r['q']) for r in runs]
    axes[0].bar(labels,[r['mean_top10_coauthor_fraction'] for r in runs],color='#245B7D')
    axes[0].set(title='Top-10 中已有合作者比例',xlabel='q',ylabel='比例',ylim=(0,1))
    axes[1].bar(labels,[r['mean_top10_overlap_with_baseline'] for r in runs],color='#C4703C')
    axes[1].set(title='Top-10 与 q=1 的重合比例',xlabel='q',ylabel='比例',ylim=(0,1))
    save(fig,'q_comparison.png')
    fig,ax=plt.subplots(figsize=(8,4))
    k,counts=np.unique(degrees,return_counts=True)
    ax.loglog(k,counts,'o',markersize=4,color='#245B7D')
    ax.set(title='作者合作度分布',xlabel='合作伙伴数（对数坐标）',ylabel='作者数（对数坐标）')
    save(fig,'degree_distribution.png')


def run_experiments(root,force=False):
    root=Path(root)
    test_output=io.StringIO()
    suite=unittest.defaultTestLoader.discover(str(root/'tests'))
    test_result=unittest.TextTestRunner(stream=test_output,verbosity=2).run(suite)
    (root/'results').mkdir(exist_ok=True)
    (root/'results/tests.log').write_text(test_output.getvalue(),encoding='utf-8')
    save_json(root/'results/tests.json',{'count':test_result.testsRun,
              'status':'passed' if test_result.wasSuccessful() else 'failed',
              'failures':len(test_result.failures),'errors':len(test_result.errors)})
    if not test_result.wasSuccessful():
        raise RuntimeError('算法测试失败，请查看 results/tests.log')
    snap=json.loads((root/'results/tugraph_snapshot.json').read_text())
    source=json.loads((root/'results/preprocessing_stats.json').read_text())
    ids=snap['author_ids'];arcs=[tuple(x) for x in snap['arcs']]
    if graph_hash(ids,arcs)!=source['graph_sha256'] or not snap['metadata']['integrity_verified']:
        raise ValueError('图快照校验失败，需要先重新从 REST 获取')
    index={x:i for i,x in enumerate(ids)}
    adj=[[] for _ in ids]
    for u,v in arcs:adj[index[u]].append(index[v])
    degrees=np.array([len(row) for row in adj])
    np.save(root/'results/author_ids.npy',np.array(ids,dtype=np.int64))
    write_csv(root/'results/author_ids.csv',['index','author_id'],enumerate(ids))
    scores,pr_metrics=pagerank(adj,damping=.85,max_iter=200,tol=1e-8)
    assert np.isfinite(scores).all() and np.all(scores>=0)
    assert abs(float(scores.sum(dtype=np.float64))-1)<1e-5
    order=sorted(range(len(ids)),key=lambda i:(-float(scores[i]),ids[i]))
    pr_rows=[{'author_id':ids[i],'degree':int(degrees[i]),'score':float(scores[i]),'rank':r+1} for r,i in enumerate(order)]
    np.save(root/'results/pagerank.npy',scores)
    write_csv(root/'results/pagerank.csv',['author_id','degree','pagerank','rank'],
              [(r['author_id'],r['degree'],r['score'],r['rank']) for r in pr_rows])
    write_csv(root/'results/pagerank_iterations.csv',['iteration','l1_error'],
              [(r['iteration'],r['l1_error']) for r in pr_metrics['history']])
    save_json(root/'results/pagerank_metrics.json',pr_metrics)
    print('PageRank完成：迭代%d轮，converged=%s，用时%.3fs' %
          (pr_metrics['iterations'],pr_metrics['converged'],pr_metrics['elapsed_seconds']),flush=True)
    base_params=dict(dimensions=32,walk_length=20,num_walks=2,window=2,negative_samples=2,
                     epochs=5,p=1.0,learning_rate=.05,seed=42)
    algorithm_sha=hashlib.sha256((root/'src/algorithms.py').read_bytes()).hexdigest()
    # 固定30位作者用于描述性近邻对比；不是留出测试集，不能称为预测准确率。
    eligible=np.flatnonzero(degrees>=5)
    query_indices=np.random.default_rng(2026).choice(eligible,size=min(30,len(eligible)),replace=False).tolist()
    query_indices=sorted(query_indices)
    selected=[order[0],order[min(99,len(order)-1)],query_indices[len(query_indices)//2]]
    runs=[];base_neighbor_sets=None;baseline_embeddings=None
    for q in [1.0,0.5,2.0]:
        run='q_'+str(q).replace('.','_')
        emb_path=root/('results/embeddings_%s.npy'%run)
        metric_path=root/('results/node2vec_%s.json'%run)
        params=dict(base_params,q=q)
        print('Node2Vec开始 '+run,flush=True)
        if not force and emb_path.exists() and metric_path.exists():
            cached=json.loads(metric_path.read_text())
            if (cached.get('params')!=params or cached.get('graph_sha256')!=source['graph_sha256']
                    or cached.get('algorithm_sha256')!=algorithm_sha):
                raise RuntimeError('已缓存实验参数或数据不同，请先移走旧结果文件')
            embeddings=np.load(emb_path);metrics=cached['metrics']
            print('使用已完成且图指纹/参数匹配的结果',flush=True)
        else:
            last=[0.0]
            def progress(event):
                now=time.monotonic()
                if now-last[0]>12 or event['stage']=='complete':
                    last[0]=now
                    print(run+' '+json.dumps(event,ensure_ascii=False),flush=True)
            embeddings,metrics=node2vec(adj,progress_callback=progress,**params)
            assert embeddings.shape==(len(ids),params['dimensions']) and np.isfinite(embeddings).all()
            np.save(emb_path,embeddings)
            save_json(metric_path,{'params':params,'metrics':metrics,'graph_sha256':source['graph_sha256'],
                                   'algorithm_sha256':algorithm_sha})
        # 为报告提供一致且方便读取的派生字段，保留原始完整metrics。
        metrics['trained_nodes']=metrics['coverage']['positive_trained_nodes']
        metrics['embedding_dim']=params['dimensions']
        metrics['epochs']=params['epochs']
        metrics['positive_pairs']=sum(x['positive_pairs'] for x in metrics['history'])
        metrics['negative_samples']=sum(x['negative_samples'] for x in metrics['history'])
        neighbor_sets=[];coauthor_fractions=[]
        for i in query_indices:
            nearest=cosine_topk(embeddings,i,k=10)
            subset={j for j,_ in nearest};neighbor_sets.append(subset)
            coauthor_fractions.append(len(subset & set(adj[i]))/len(subset) if subset else 0)
        if q==1:
            base_neighbor_sets=neighbor_sets
            baseline_embeddings=embeddings
            np.save(root/'results/embeddings.npy',embeddings)
        overlap=float(np.mean([len(a & b)/10 for a,b in zip(neighbor_sets,base_neighbor_sets)]))
        runs.append({'run':run,'q':q,'params':params,'metrics':metrics,
                     'mean_top10_coauthor_fraction':float(np.mean(coauthor_fractions)),
                     'mean_top10_overlap_with_baseline':overlap})
        save_json(root/'results/comparisons_partial.json',runs)
    similar=[];similar_rows=[]
    for i in selected:
        neighbors=[]
        for rank,(j,sim) in enumerate(cosine_topk(baseline_embeddings,i,k=10),1):
            record={'author_id':ids[j],'similarity':sim,'degree':int(degrees[j]),'already_coauthor':j in adj[i]}
            neighbors.append(record)
            similar_rows.append((ids[i],rank,ids[j],sim,int(degrees[j]),j in adj[i]))
        similar.append({'query_author_id':ids[i],'query_degree':int(degrees[i]),'neighbors':neighbors})
    write_csv(root/'results/similar_authors.csv',['query_author_id','rank','author_id','cosine_similarity','degree','already_coauthor'],similar_rows)
    graph=json.loads((root/'results/graph_validation.json').read_text())
    dataset={'name':'ca-CondMat 凝聚态物理学者合作网络','source_url':source['source_page'],'download_url':source['source'],
             'raw_rows':source['raw_rows'],'raw_nodes':source['nodes'],
             'raw_unique_undirected_including_loops':source['undirected_edges']+source['self_loops'],
             'self_loops':source['self_loops'],'clean_nodes':source['nodes'],
             'clean_undirected_edges':source['undirected_edges'],'clean_arcs':source['arcs'],
             'sha256':source['sha256']}
    import requests,matplotlib
    summary={'created_at':datetime.now(timezone(timedelta(hours=8))).isoformat(),
             'dataset':dataset,'environment':{'python':platform.python_version(),'system':platform.platform(),
                 'architecture':platform.machine(),'numpy':np.__version__,'requests':requests.__version__,
                 'matplotlib':matplotlib.__version__,'tugraph_version':'4.5.0',
                 'container':'tugraph-hw1','container_architecture':'x86_64','route':'Local Python + TuGraph REST'},
             'graph':graph,'pagerank':{'params':{'damping':.85,'max_iter':200,'tol':1e-8},
                 'metrics':pr_metrics,'top20':pr_rows[:20],
                 'degree_score_pearson':float(np.corrcoef(degrees,scores)[0,1])},
             'node2vec':{'baseline':runs[0],'comparisons':runs,'evaluation_query_count':len(query_indices),
                 'evaluation_author_ids':[ids[i] for i in query_indices],
                 'evaluation_note':'训练图上的描述性近邻分析；未使用留出边，不是链接预测准确率'},
             'similar_authors':similar,'algorithm_sha256':algorithm_sha,
             'reproduction':{'description':'在项目目录安装依赖后运行。密码由运行时不回显输入；不写入代码。',
                 'commands':['python3 -m pip install -r requirements.txt',
                             'python3 -m unittest discover -s tests -v',
                             'python3 run.py all --rerun'],
                 'artifacts':[{'path':'src/algorithms.py','description':'手写算法核心'},
                              {'path':'results/summary.json','description':'实测数值来源'},
                              {'path':'results/rest_audit_writeback.json','description':'结果回写查询证据'}]},
             'code_tests':json.loads((root/'results/tests.json').read_text()),
             'source_excerpts':[
                 {'title':'PageRank 分数传播与收敛','path':'src/algorithms.py','start':67,'end':86},
                 {'title':'Node2Vec 二阶转移概率','path':'src/algorithms.py','function':'transition_probabilities'},
                 {'title':'手写 SGNS 梯度更新','path':'src/algorithms.py','function':'sgns_update'}],
             'figures':['pagerank_top20.png','pagerank_convergence.png','node2vec_loss.png','q_comparison.png','degree_distribution.png']}
    save_json(root/'results/summary.json',summary)
    _plot(root,summary,degrees)
    print('实验和图表生成完毕',flush=True)
    return summary
