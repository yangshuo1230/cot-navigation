"""Frozen-model candidate legality on seen training queries and held-out queries."""
import sys,os,json,gzip,hashlib,time
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified');sys.path.insert(0,str(ROOT/'studies/dfs_attention_lifecycle_20261030'))
import analyze as a
os.environ['CUDA_VISIBLE_DEVICES']='0'
import numpy as np,torch
from cot_navigation.data.scale_prepared import identity,cache_path
BASE=ROOT/'studies/base6_mixture_probe_20261105';R=BASE/'exposure_audit'
def save(n,x):(R/(n+'.json')).write_text(json.dumps(x,ensure_ascii=False,allow_nan=False))
def main():
 R.mkdir(exist_ok=True);torch.set_num_threads(2);cfg=a.load_config([a.RUN/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);a.TOK=tok;cp=a.RUN/'checkpoints/best.pt';sha=hashlib.sha256(cp.read_bytes()).hexdigest();assert sha==json.loads((BASE/'plan.json').read_text())['sha256'];blob=torch.load(cp,map_location='cpu',weights_only=False);model=a.build_model(cfg.model,len(tok),tok.pad).eval().cuda();model.load_state_dict(blob['model']);model.requires_grad_(False);sampler=blob['query_sampler'];counts=[int(s['epoch']*s['n_items']+s['cursor']) for s in sampler['samplers']];save('checkpoint_exposure',dict(step=blob['step'],queries_seen=blob['queries_seen'],sampler_step=sampler['step'],last_scale_weights=sampler['weights'],exact_scale_query_draws=counts,scale_roots=cfg.train.scale_roots));del blob
 jobs=[]
 for si in [0,4,5]:
  store=a.ContextStore(ROOT/cfg.train.scale_roots[si])
  for split in ['train','val']:
   for lab in [0,1]:
    ids=store.indices(split);ids=ids[store.arrays['label'][ids]==lab];chosen=ids[np.unique(np.linspace(0,len(ids)-1,min(128,len(ids)),dtype=int))]
    for j,ix in enumerate(chosen):jobs.append(dict(scale_member=si,scale=store.arrays['node_token'].shape[1],split=split,label=lab,index=int(ix),variant=j%4))
  del store
 save('tf_plan',dict(sha256=sha,sampling='128 uniformly index-spaced queries per label and split (train/val), one of four cached variants by j mod4, N16/N64/N100; selected without model outputs',conditions=['original cached edge list','deterministic train-like edge permutation'],jobs=jobs,scope='teacher-forced local candidate legality on valid gold prefixes, not natural rollout success and not final reachability accuracy',node_metric='any remaining legal candidate is correct; not required to match arbitrary canonical enumeration order'))
 events=[];metadata=[]
 for si in [0,4,5]:
  store=a.ContextStore(ROOT/cfg.train.scale_roots[si]);Z=np.load(cache_path(store,identity(store,cfg,tok)));T=Z['tokens'];offset=Z['offsets'];fields=Z['fields'];qo=Z['query_offsets'];these=[j for j in jobs if j['scale_member']==si]
  for ji,job in enumerate(these):
   ix=job['index'];vi=int(qo[ix]+job['variant']);start,end=map(int,offset[vi:vi+2]);seq=T[start:end].tolist();P=int(fields[vi,0]);records=a.parse(seq,P,tok);nodes=store.node_vocab_ids(ix,tok);adj=store.adj(ix);inv={v:i for i,v in enumerate(nodes)};spec=[];seen=set()
   for ri,r in enumerate(records):
    cur=r['stack'][-1] if r['stack'] else None;fresh=cur not in seen if cur is not None else False;seen.add(cur);out=[nodes[v] for v in adj[inv[cur]]] if cur is not None else [];terminal=cur is None or r['action'] in ['FOUND','EXHAUST'];cat='terminal' if terminal else 'fresh' if fresh else 'revisit';cands=r['candidates']
    for j in range(len(cands)+1):spec.append(dict(q=r['b']+j,remaining=len(cands)-j,allowed=cands[j:] or [tok.id('|')],outgoing=out,degree=len(out),cat=cat,record=ri,progress=j))
   positions=[s['q'] for s in spec];permutation=np.random.default_rng(20261105+ix*11+si*1000003+job['variant']).permutation((P-4)//3);shuf=np.array(seq[:P-4]).reshape(-1,3)[permutation].ravel().tolist()+seq[P-4:]
   for order,ss in [('original',seq),('trainlike_shuffle',shuf)]:
    with torch.inference_mode():log=model(torch.tensor(ss[:-1],device='cuda')[None])[0,positions];lp=log.log_softmax(-1).cpu();pred=lp.argmax(-1).numpy()
    for k,s in enumerate(spec):
     pp=int(pred[k]);allowed=s['allowed'];events.append(dict(**job,edge_order=order,q=s['q'],remaining=s['remaining'],degree=s['degree'],cat=s['cat'],record=s['record'],progress=s['progress'],legal=pp in allowed,canonical=pp==ss[s['q']+1],nonoutgoing=pp not in s['outgoing'],node_output=tok.node_lo<=pp<tok.node_lo+256,prediction=pp,legal_probability=float(lp[k,allowed].exp().sum()),canonical_nll=float(-lp[k,ss[s['q']+1]])))
   metadata.append(dict(**job,prompt_len=P,length=len(seq),records=len(records),truncated=tok.id('<STOP>') in seq));
   if ji%64==0:print(json.dumps(dict(scale=job['scale'],query=ji,total=len(these),events=len(events))),flush=True)
  del store,Z,T
 with gzip.open(R/'tf_events.json.gz','wt') as f:json.dump(events,f)
 save('tf_queries',metadata);save('TF_COMPLETE',dict(queries=len(metadata),presentations=len(metadata)*2,prediction_events=len(events),node_events=sum(e['remaining']>0 for e in events),stop_events=sum(e['remaining']==0 for e in events),scope='local candidate predictions only'))
if __name__=='__main__':main()
