from pathlib import Path
import json, zipfile, hashlib
import numpy as np
import pandas as pd
ROOT=Path.cwd(); OUT=ROOT/'retrieval_results'; OUT.mkdir(exist_ok=True)
import unicodedata
def clean(s): return " ".join(unicodedata.normalize("NFC",s).split())
def text(x):
 if isinstance(x,dict): return " ".join(text(v) for v in x.values())
 if isinstance(x,list): return " ".join(text(v) for v in x)
 return "" if x is None else str(x)
from streaming import read_sampled
import gc

def channels(m):
 with zipfile.ZipFile('../data/Pre.zip') as a,zipfile.ZipFile('../data/Post.zip') as b:
  for r in m.itertuples():
   pre=json.loads(a.read(r.filename)); post=read_sampled(b,r.filename); assert pre['identifier']==post['identifier']==r.identifier
   base=clean(' '.join(text(pre.get(k)) for k in ['title','description','keyword'])); ctx=clean(' '.join(text(pre.get(k)) for k in ['title','keyword']))
   names=[]; summaries=[]; values=[]; interpreted=[]; passages=[]; aliases=json.loads(Path('aliases.json').read_text())
   for block in post['enrichment']['datasets']:
    for name,s in block.get('fields_summary',{}).items():
     names.append(name); summaries.append(name+'; '+ '; '.join(f'{k}: {text(s[k])}' for k in ['type','min','max','mean','unique_values','null_count','non_null_count'] if k in s))
     v=s.get('values',[])
     if isinstance(v,list) and v:
      if len(v)>50: v=[v[i] for i in np.linspace(0,len(v)-1,50,dtype=int)]
      values.append(name+': '+text(v))
     passages.append(name+'; '+summaries[-1]+ ('; values: '+text(v) if isinstance(v,list) and v else ''))
     label=aliases.get(name.casefold())
     if label: interpreted.append(name+' — '+label)
   result=[base,ctx,*['; '.join(dict.fromkeys(x)) for x in [names,summaries,values,interpreted]],list(dict.fromkeys(passages))]
   del post,pre
   gc.collect()
   yield result

def archive_signature(m):
 h=hashlib.sha256(Path("manifest.csv").read_bytes()+Path("streaming.py").read_bytes()+Path("aliases.json").read_bytes()+Path(__file__).read_bytes())
 for name in ["../data/Pre.zip","../data/Post.zip"]:
  with zipfile.ZipFile(name) as z:
   for row in m.itertuples():
    info=z.getinfo(row.filename); h.update(f"{name}:{row.filename}:{info.CRC}:{info.file_size}".encode())
 return h.hexdigest()

def prepare_channels(m):
 path=OUT/'channels.jsonl'; tmp=path.with_suffix('.tmp')
 with tmp.open('w',encoding='utf-8') as f:
  for row,parts in zip(m.itertuples(),channels(m)):
   f.write(json.dumps({'identifier':row.identifier,'parts':parts},ensure_ascii=False)+'\n')
   print('Prepared',row.Index+1,'/ 141',flush=True)
 tmp.replace(path)
 (OUT/"channels_signature.txt").write_text(archive_signature(m))

def cached_channels(m):
 assert (OUT/"channels_signature.txt").read_text()==archive_signature(m), "Cache mismatch; rerun prepare_channels(m)."
 with (OUT/'channels.jsonl').open(encoding='utf-8') as f:
  for row in m.itertuples():
   item=json.loads(next(f)); assert item['identifier']==row.identifier
   yield item['parts']
  assert not f.readline()

def score(m,q):
 import torch, transformers
 from transformers import AutoTokenizer,AutoModel
 ck='intfloat/multilingual-e5-base'; tok=AutoTokenizer.from_pretrained(ck, revision="d128750597153bb5987e10b1c3493a34e5a4502a"); device='cuda' if torch.cuda.is_available() else 'cpu'; model=AutoModel.from_pretrained(ck, revision="d128750597153bb5987e10b1c3493a34e5a4502a").float().to(device).eval()
 def ids(s): return tok(s,add_special_tokens=False,verbose=False)['input_ids']
 def embed(chunks):
  out=[]
  with torch.inference_mode():
   for i in range(0,len(chunks),8):
    b=tok.pad([tok.prepare_for_model(x,add_special_tokens=True,return_attention_mask=True) for x in chunks[i:i+8]],padding=True,return_tensors='pt').to(device); h=model(**b).last_hidden_state; mask=b.attention_mask.unsqueeze(-1); out.append(torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1),dim=1).cpu().numpy())
  return np.concatenate(out)
 forms=[(r.qid,f,getattr(r,f)) for r in q.itertuples() for f in ['primary']]; Q=embed([ids('query: '+s)[:510] for _,_,s in forms]); prefix=ids('passage: ')
 def channel(s,ctx=''):
  if not s.strip(): return None
  x=ids(s); c=ids(ctx)[:48]; chunks=[]
  for i in range(0,len(x),384):
   chunks.append(prefix+c+x[i:i+448]);
   if i+448>=len(x): break
  best=None
  for start in range(0,len(chunks),8):
   current=(Q@embed(chunks[start:start+8]).T).max(axis=1)
   best=current if best is None else np.maximum(best,current)
  return best
 def field_channel(passages,ctx):
  if not passages: return None
  c=ids(ctx)[:48]; best=None; batch=[]
  for passage in passages:
   x=ids(passage)
   for i in range(0,len(x),384):
    batch.append(prefix+c+x[i:i+448])
    if len(batch)==8:
     current=(Q@embed(batch).T).max(axis=1); best=current if best is None else np.maximum(best,current); batch=[]
    if i+448>=len(x): break
  if batch:
   current=(Q@embed(batch).T).max(axis=1); best=current if best is None else np.maximum(best,current)
  return best
 rows=[]
 checkpoint_dir=OUT/"score_parts"; checkpoint_dir.mkdir(exist_ok=True)
 signature=hashlib.sha256(Path("needs.csv").read_bytes()+Path("manifest.csv").read_bytes()+Path(__file__).read_bytes()+archive_signature(m).encode()+str(getattr(model.config,"_commit_hash",None)).encode()+str(torch.__version__).encode()+str(transformers.__version__).encode()+device.encode()).hexdigest()
 for r,(base,ctx,names,summaries,values,interpreted,passages) in zip(m.itertuples(),cached_channels(m)):
  part=checkpoint_dir/f"{signature}_{r.Index}.csv"
  if part.exists():
   rows.extend(pd.read_csv(part).to_dict("records")); print("Reused",r.Index+1,flush=True); continue
  start=len(rows)
  b=channel(base); n=channel(names); s=channel(summaries); v=channel(values); sc=channel(summaries,ctx); vc=channel(values,ctx)
  fallback=lambda x:b if x is None else x
  sem=channel(interpreted,ctx)
  # Fixed residual evidence: retain original score, add only positive attribute evidence.
  raw=fallback(field_channel(passages,ctx)); interpreted_best=np.maximum(raw,fallback(sem))
  scores={'original':b,'inventory':(b+fallback(n))/2,'comprehensive':(b+fallback(s)+fallback(v))/3,'context':(b+fallback(sc)+fallback(vc))/3,'summary_context':fallback(sc),'value_context':fallback(vc),'attribute_residual':b+0.5*np.maximum(0,raw-b),'interpreted_residual':b+0.5*np.maximum(0,interpreted_best-b)}
  for k,arr in scores.items():
   rows.extend(dict(qid=qid,form=f,identifier=r.identifier,index=k,score=float(z)) for (qid,f,_),z in zip(forms,arr))
  tmp=part.with_suffix('.tmp'); pd.DataFrame(rows[start:]).to_csv(tmp,index=False); tmp.replace(part)
  print(r.Index+1,'/ 141',flush=True)
 frame=pd.DataFrame(rows)
 # Fixed reciprocal rank fusion, no relevance-dependent tuning.
 wide=frame.pivot(index=['qid','form','identifier'],columns='index',values='score').reset_index()
 ranks=wide.groupby(['qid','form'])[['original','summary_context','value_context']].rank(method='average',ascending=False)
 wide['score']=(1/(60+ranks)).sum(axis=1); wide['index']='fusion'
 frame=pd.concat([frame,wide[['qid','form','identifier','index','score']]],ignore_index=True)
 frame.to_csv(OUT/'scores.csv',index=False)
 (OUT/'config.json').write_text(json.dumps(dict(checkpoint=ck,revision=getattr(model.config,'_commit_hash',None),torch=torch.__version__,transformers=transformers.__version__,chunk=448,overlap=64,context_cap=48,value_cap=50,device=device),indent=2))
 return frame
