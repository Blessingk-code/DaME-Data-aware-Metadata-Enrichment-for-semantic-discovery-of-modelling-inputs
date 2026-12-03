from pathlib import Path
import json, zipfile, unicodedata, re, gc, hashlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, shapiro, kruskal
import matplotlib.pyplot as plt
ROOT=Path.cwd(); OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
MODELS={'MPNet':('sentence-transformers/all-mpnet-base-v2',384),'BGE':('BAAI/bge-m3',512),'E5':('intfloat/multilingual-e5-base',512)}
VALUE_CAP=50

def clean(s): return ' '.join(unicodedata.normalize('NFC',s).split())
def text(x):
    if isinstance(x,dict): return ' '.join(text(v) for v in x.values())
    if isinstance(x,list): return ' '.join(text(v) for v in x)
    return '' if x is None else str(x)
def prepare():
    m=pd.read_csv(ROOT/'manifest.csv'); assert len(m)==141 and m.identifier.is_unique
    docs=[]
    with zipfile.ZipFile(ROOT.parent/'data'/'Pre.zip') as a, zipfile.ZipFile(ROOT.parent/'data'/'Post.zip') as b:
        missing=set(m.filename)-set(b.namelist())
        if missing: raise ValueError(f"Selected records missing from archive: {sorted(missing)}")
        for r in m.itertuples():
            pre=json.loads(a.read(r.filename)); post=json.loads(b.read(r.filename))
            assert pre['identifier']==post['identifier']==r.identifier
            assert all(post[k]==v for k,v in pre.items())
            base=clean(' '.join(text(pre.get(k)) for k in ['title','description','keyword']))
            lines=[]
            for block in post['enrichment']['datasets']:
                lines.append('Dataset structure: '+ ' '.join(f'{k}: {text(block[k])}' for k in ['layer_name','row_count','column_count','feature_count','geometry_type','crs','spatial','coordinate_columns','date_columns'] if block.get(k) is not None))
                for name,s in block.get('fields_summary',{}).items():
                    v=s.get('values',[]); v=v if isinstance(v,list) else []
                    if len(v)>VALUE_CAP: v=[v[i] for i in np.linspace(0,len(v)-1,VALUE_CAP,dtype=int)]
                    lines.append('Attribute '+name+'; '+ '; '.join(f'{k}: {text(s[k])}' for k in ['type','min','max','mean','unique_values','null_count','non_null_count'] if k in s)+ ('; values: '+text(v) if v else ''))
            ref=clean(' '.join(dict.fromkeys(lines)))
            assert base and ref
            docs.append({'identifier':r.identifier,'original':base,'enriched':base+' '+ref,'reference':ref})
    pd.DataFrame(docs).to_json(OUT/'representations.jsonl',orient='records',lines=True,force_ascii=False)
    return m,docs

def run_model(name,m,docs):
    import torch
    from transformers import AutoTokenizer, AutoModel
    import transformers
    checkpoint,limit=MODELS[name]
    device='cuda' if torch.cuda.is_available() else 'cpu'
    tok=AutoTokenizer.from_pretrained(checkpoint); model=AutoModel.from_pretrained(checkpoint).float().to(device).eval()
    revision=getattr(model.config,'_commit_hash',None)
    config={'checkpoint':checkpoint,'revision':revision,'device':device,'torch':torch.__version__,'transformers':transformers.__version__,'chunk':320,'overlap':64,'max_length':limit,'value_cap':VALUE_CAP,'pooling':'CLS' if name=='BGE' else 'masked mean','prefix':'query: ' if name=='E5' else ''}
    digest=hashlib.sha256(json.dumps([config,docs],sort_keys=True).encode()).hexdigest()
    path=OUT/f'{name}_scores.csv'; meta=OUT/f'{name}_config.json'
    if path.exists() and meta.exists() and json.loads(meta.read_text()).get('digest')==digest:
        old=pd.read_csv(path); assert len(old)==len(m) and list(old.identifier)==list(m.identifier); return old
    def encode(s):
        ids=tok(s,add_special_tokens=False,verbose=False)['input_ids']; prefix=tok('query: ',add_special_tokens=False)['input_ids'] if name=='E5' else []
        chunks=[]
        for i in range(0,len(ids),256):
            chunks.append(tok.prepare_for_model(prefix+ids[i:i+320],add_special_tokens=True,truncation=False,return_attention_mask=True))
            if i+320>=len(ids): break
        total=None; count=0
        with torch.inference_mode():
            for i in range(0,len(chunks),8):
                batch=tok.pad(chunks[i:i+8],padding=True,return_tensors='pt').to(device)
                assert batch['input_ids'].shape[1]<=limit
                h=model(**batch).last_hidden_state
                mask=batch['attention_mask'].unsqueeze(-1)
                vec=h[:,0] if name=='BGE' else (h*mask).sum(1)/mask.sum(1)
                vec=torch.nn.functional.normalize(vec,dim=1).sum(0).cpu().numpy()
                total=vec if total is None else total+vec; count+=len(batch['input_ids'])
        return total/np.linalg.norm(total)
    scores=[]
    for i,d in enumerate(docs):
        a,b,c=[encode(d[k]) for k in ['original','enriched','reference']]
        scores.append((float(a@c),float(b@c)))
        print(f'{name}: {i+1}/{len(docs)}',flush=True)
    df=m[['identifier','title','family','domain','provider']].copy(); df['model']=name; df[['original','enriched']]=scores; df['change']=df.enriched-df.original
    df.to_csv(path,index=False); meta.write_text(json.dumps(dict(config,digest=digest),indent=2)); del model; gc.collect(); torch.cuda.empty_cache(); return df

def report(frames):
    df=pd.concat(frames,ignore_index=True); df.to_csv(OUT/'paired_scores.csv',index=False)
    rng=np.random.default_rng(20261127); rows=[]; groups=[]
    for name,g in df.groupby('model',sort=False):
        clusters=[x.change.to_numpy() for _,x in g.groupby('family')]; n=len(clusters)
        sums=np.array([x.sum() for x in clusters]); sizes=np.array([len(x) for x in clusters]); ix=rng.integers(0,n,(10000,n)); boot=sums[ix].sum(1)/sizes[ix].sum(1)
        p=wilcoxon(g.change).pvalue if np.any(g.change!=0) else 1.
        rows.append({'Model':name,'N':len(g),'Original mean':g.original.mean(),'Enriched mean':g.enriched.mean(),'Paired change':g.change.mean(),'P-value':p,'CI lower':np.quantile(boot,.025),'CI upper':np.quantile(boot,.975),'Families':n,'Shapiro p':shapiro(g.change).pvalue})
        for col in ['domain','provider']:
            for label,x in g.groupby(col): groups.append({'model':name,'group_type':col,'group':label,'n':len(x),'original':x.original.mean(),'enriched':x.enriched.mean(),'change':x.change.mean()})
    table=pd.DataFrame(rows); table.to_csv(OUT/'Table2.csv',index=False); pd.DataFrame(groups).to_csv(OUT/'group_summary.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(10,3.8),sharey=True)
    for ax,(name,g) in zip(axes,df.groupby('model',sort=False)):
        for r in g.itertuples(): ax.plot([0,1],[r.original,r.enriched],color='#94b6ca',alpha=.25,lw=.6)
        ax.plot([0,1],[g.original.mean(),g.enriched.mean()],color='#00877e',marker='o',lw=2.5); ax.set_xticks([0,1],['Original','Enriched']); ax.set_title(name); ax.grid(False); ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Cosine correspondence'); fig.tight_layout(); fig.savefig(OUT/'Figure3.png',dpi=400); fig.savefig(OUT/'Figure3.pdf'); plt.show(); return table
