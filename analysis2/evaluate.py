from pathlib import Path
import pandas as pd, numpy as np, json, hashlib
import retrieval as r

def load():
 m=pd.read_csv('manifest.csv'); q=pd.read_csv('needs.csv'); j=pd.read_csv('judgments.csv'); assert len(m)==141 and len(q)==48
 assert not j.duplicated(['qid','identifier']).any() and len(j)==len(q)*len(m) and j.groupby('qid').relevance.max().eq(2).all()
 assert set(zip(j.qid,j.identifier))==set((a,b) for a in q.qid for b in m.identifier)
 sig={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['needs.csv','judgments.csv','aliases.json','field_inventory.csv','manifest.csv','retrieval.py','evaluate.py']}; sig['archives']=r.archive_signature(m); sig['status']='exploratory field-and-scope proxy; not independent relevance'
 (r.OUT/'benchmark.json').write_text(json.dumps(sig,indent=2)); print('All',len(q),'needs evaluated with provisional content-based labels.'); return m,q,j

def report(scores,q,j):
 assert not scores.duplicated(['qid','identifier','index']).any() and np.isfinite(scores.score).all()
 assert len(scores)==len(q)*141*9
 x=scores.merge(j[['qid','identifier','relevance']],on=['qid','identifier'],validate='many_to_one'); rows=[]
 for (qid,index),g in x.groupby(['qid','index']):
  assert len(g)==141
  g=g.sort_values(['score','identifier'],ascending=[False,True]); rel=g.relevance.to_numpy()>=2; rank=np.flatnonzero(rel)[0]+1
  for k in [1,3,5,10]:
   w=1/np.log2(np.arange(2,k+2)); rows.append(dict(qid=qid,index=index,k=k,ndcg=(rel[:k]*w).sum()/w[:min(k,rel.sum())].sum(),precision=rel[:k].mean(),recall=rel[:k].sum()/rel.sum(),hit=int(rel[:k].any()),mrr=1/rank,rank=rank))
 d=pd.DataFrame(rows).merge(q,on='qid'); d.to_csv(r.OUT/'query_metrics.csv',index=False); metrics=['ndcg','precision','recall','hit','mrr']; a=d[d.k==10]; wide=a.pivot(index=['qid','domain','family'],columns='index',values='ndcg').reset_index(); wide['change']=wide.context-wide.original
 t=wide.groupby('domain')[['original','context','interpreted_residual']].mean(); t.insert(0,'Needs',wide.groupby('domain').size()); t['context_change']=t.context-t.original; t['interpreted_change']=t.interpreted_residual-t.original; t.loc['Domain-balanced overall']=t.mean(); t.loc['Domain-balanced overall','Needs']=len(q); t.to_csv(r.OUT/'Table3.csv'); print(t)
 import matplotlib.pyplot as plt
 ax=t.iloc[:-1][['original','context','interpreted_residual']].plot.barh(figsize=(10,5),color=['#9ba8b5','#83c3bb','#00877e']); ax.set_xlabel('Mean nDCG@10'); ax.set_xlim(0,1); ax.set_ylabel(''); ax.legend(['Original','DaME context','DaME interpreted residual'],loc='lower right'); ax.figure.tight_layout(); ax.figure.savefig(r.OUT/'Figure_retrieval.png',dpi=300); ax.figure.savefig(r.OUT/'Figure_retrieval.pdf'); plt.close(ax.figure)
 for group in ['domain','family','dimension']:
  d.groupby([group,'k','index'])[metrics].mean().to_csv(r.OUT/f'{group}_metrics.csv')
 d.groupby(['family','k','index'])[metrics].mean().groupby(['k','index']).mean().to_csv(r.OUT/'index_sensitivity.csv'); d.groupby(['domain','k','index'])[metrics].mean().groupby(['k','index']).mean().to_csv(r.OUT/'Table5.csv'); a.pivot(index='qid',columns='index',values='rank').merge(q,on='qid').to_csv(r.OUT/'Table4_all_cases.csv',index=False)
 # Family-cluster resampling within domains; descriptive conditional on proxy labels.
 rng=np.random.default_rng(20261130); draws=[]
 for _,g in wide.groupby('domain'):
  groups=[h.change.to_numpy() for _,h in g.groupby('family')]; ix=rng.integers(0,len(groups),(10000,len(groups))); sums=np.array([v.sum() for v in groups]); sizes=np.array([len(v) for v in groups]); draws.append(sums[ix].sum(1)/sizes[ix].sum(1))
 (r.OUT/'inference.json').write_text(json.dumps({'family_cluster_domain_balanced_ci':np.quantile(np.mean(draws,axis=0),[.025,.975]).tolist(),'warning':'Descriptive; proxy labels, reused development concepts; no confirmatory inference.'},indent=2)); return d
