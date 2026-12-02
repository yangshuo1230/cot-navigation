"""Independently reconstruct sampled prepared training variants, read-only."""
import sys,os,json,hashlib
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified');sys.path.insert(0,str(ROOT/'studies/dfs_attention_lifecycle_20261030'))
import analyze as a
import numpy as np
from cot_navigation.data.scale_prepared import identity,cache_path
from cot_navigation.training.augmentation import transform
from cot_navigation.protocols.render import truncate_example
R=ROOT/'studies/base6_mixture_probe_20261105/exposure_audit'
cfg=a.load_config([a.RUN/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);out=[];state_checks=0
for root in cfg.train.scale_roots:
 store=a.ContextStore(ROOT/root);Z=np.load(cache_path(store,identity(store,cfg,tok)));T=Z['tokens'];off=Z['offsets'];qo=Z['query_offsets'];fields=Z['fields']
 for ix in [0,10000]:
  for vi in [0,3]:
   seed=int(hashlib.sha256(b'dfs_state').hexdigest()[:8],16);rng=np.random.default_rng(seed+ix*104729+vi);adj=store.adj(ix);nodes=store.node_vocab_ids(ix,tok);s=int(store.arrays['s_topo'][ix]);t=int(store.arrays['t_topo'][ix]);row=store.render(ix,'dfs_state',tok);row=transform(row,'dfs_state',tok,adj,nodes,s,t,search_rng=rng);row=truncate_example(row,tok,4096,cfg.protocol.cot_margin);ri=int(qo[ix]+vi);actual=T[off[ri]:off[ri+1]].tolist();assert row.tokens==actual
   for rr in a.parse(actual,row.prompt_len,tok):
    if not rr['stack'] or rr['action'] in ['FOUND','EXHAUST']:continue
    inv={v:i for i,v in enumerate(nodes)};wanted={nodes[v] for v in adj[inv[rr['stack'][-1]]]}-set(rr['visited']);assert set(rr['candidates'])==wanted;state_checks+=1
   out.append(dict(scale=len(nodes),index=ix,variant=vi,length=len(actual),matches=True))
 del Z,T,store
(R/'independent_validation.json').write_text(json.dumps(dict(passed=True,reconstructed_variants=len(out),candidate_set_semantic_checks=state_checks,rows=out)));print('Validated',len(out),'variants and',state_checks,'candidate sets')
