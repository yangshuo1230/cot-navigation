"""Verify frozen data/cache contracts and write readiness without launching work."""
import json,sys,hashlib,time,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.config import load_config
from cot_navigation.data.dataset import ContextStore,collate_examples
from cot_navigation.data.flat_cache import load_flat_cache
from cot_navigation.data.provenance import digest
from cot_navigation.data.shards import atomic_json,file_sha256
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.protocols.trace_audit import validate_trace
OUT=ROOT/'outputs/dfs_n64_short300k_20261122';BASE=ROOT/'data/n64_short_v1'
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');args=parser.parse_args()
 manifest=json.load(open(OUT/'manifest.json'));plan=json.load(open(OUT/'evaluation_plan.json'))
 roots={Path(p['root']) for p in plan['panels']}
 for j in manifest['jobs']:
  c=load_config([j['config']]);assert c.model.max_seq_len==4096 and c.protocol.truncation_policy=='prefix_only';roots.update(Path(x) for x in c.train.scale_roots)
 if args.wait:
  while True:
   pending=[str(root) for root in sorted(roots) if not (root/'manifest.json.complete').exists() or any(not list((root/'prepared').glob(f'scale_{p}_*.audit.json')) for p in ('dfs_state','dfs_nodes'))]
   if not pending:break
   print('WAIT_PREPARATION',len(pending),'of',len(roots),flush=True);time.sleep(30)
 receipts=[];failures=[];t0=time.monotonic()
 for root in sorted(roots):
  try:
   s=ContextStore(root);a=s.arrays;splitsets={};sizes={}
   for split in ('train','val','test'):
    ids=s.indices(split);labels=a['label'][ids];unique,counts=np.unique(a['graph_id'][ids],return_counts=True)
    assert len(ids)%8==0 and (counts==8).all();assert int(labels.sum())*2==len(ids)
    assert len(np.unique(a['struct_hash'][ids]))==len(unique)
    assert np.all(a['graph_id'][ids].reshape(-1,8)==a['graph_id'][ids].reshape(-1,8)[:,0:1])
    for i in ids[::max(8,(len(ids)//64//8)*8)][:64]:
     block=np.column_stack([a['s_topo'][i:i+8],a['t_topo'][i:i+8]])
     assert len(np.unique(block,axis=0))==8
    splitsets[split]=set(map(int,a['struct_hash'][ids]));sizes[split]=dict(queries=len(ids),graphs=len(unique),positive=int(labels.sum()),negative=int((labels==0).sum()),vocab_coverage=len(np.unique(a['node_token'][ids])))
   assert not(splitsets['train']&splitsets['val'] or splitsets['train']&splitsets['test'] or splitsets['val']&splitsets['test'])
   assert sizes['test']['queries']==1024 and sizes['val']['queries']==512
   checks=[]
   for protocol in ('dfs_state','dfs_nodes'):
    cfg=load_config([ROOT/f'configs/generated/dfs_clean_capacity400k_20261110/simple__{protocol}__L6__s0.yaml']);cfg.protocol.truncation_policy='prefix_only';cfg.train.prepared_cache_root='';tok=Tokenizer.from_config(cfg)
    prepared=load_flat_cache(s,cfg,tok);source=Path(prepared.source_path);audit=json.load(open(source.with_suffix('.audit.json')))
    assert audit['source']==s.fingerprint and audit['identity']['truncation_policy']=='prefix_only'
    assert file_sha256(source)==audit['sha256']
    lengths=np.diff(prepared.arrays['offsets']);assert lengths.max()<=4088
    assert np.all(np.diff(prepared.arrays['query_offsets'])==4)
    truncated=[]
    for j,m in enumerate(prepared.arrays['metadata']):
     if 'truncated' not in str(m):continue
     data=json.loads(str(m))
     if data.get('truncated'):
      assert data.get('answer_supervised') is False
      prefix=data['supervised_prefix_end'];lo,hi=prepared.arrays['offsets'][j:j+2]
      assert prepared.arrays['tokens'][int(lo)+prefix]==tok.id('<STOP>')
      truncated.append(j)
    assert len(truncated)==sum(x['truncated'] for x in audit['counts'].values())
    ids=np.random.default_rng(1729).choice(len(s),min(64,len(s)),replace=False).tolist()
    ids+=list({j//4 for j in truncated[:16]})
    for i in ids:
     row=prepared.row(i,0);batch=collate_examples([row],tok.pad);raw=s.adj(i);nodes=s.node_vocab_ids(i,tok);adj={nodes[k]:[nodes[v] for v in values] for k,values in enumerate(raw)}
     if row.meta.get('truncated'):
      assert batch['answer_mask'].sum()==0 and batch['trace_mask'][0,row.meta['supervised_prefix_end']:].sum()==0
     else:
      assert batch['answer_mask'].sum()==1
      assert validate_trace(row.tokens[row.prompt_len:row.answer_index],row.label,protocol,adj,nodes[int(a['s_topo'][i])],nodes[int(a['t_topo'][i])],tok)['valid']
    checks.append(dict(protocol=protocol,cache=str(source),sha256=audit['sha256'],counts=audit['counts'],bytes=source.stat().st_size,rows=len(lengths),masked_truncated_rows=len(truncated)))
    del prepared
   receipts.append(dict(root=str(root),fingerprint=s.fingerprint,splits=sizes,caches=checks));del s,a
   print('READY',root.name,flush=True)
  except Exception as e:
   failures.append(dict(root=str(root),error=repr(e)));print('FAIL',root.name,repr(e),flush=True)
  atomic_json(OUT/'readiness_progress.json',dict(receipts=receipts,failures=failures))
 for family in ('simple','hard'):
  for n in (16,36,64):
   parent=json.load(open(BASE/f'{family}_n{n}_large/manifest.json'))
   for pool,count in [('small',16384),('medium',65536)]:
    child=json.load(open(BASE/f'{family}_n{n}_{pool}/manifest.json'))
    assert child['splits']['train']['count']==count
    for split in ('train','val','test'):
     assert child['splits'][split]['shards']==parent['splits'][split]['shards'][:len(child['splits'][split]['shards'])]
 hosts={h:sum(j['host']==h for j in manifest['jobs']) for h in (0,1)}
 result=dict(ready_for_lr_selection=not failures and len(receipts)==len(roots),active_dataset_roots=len(roots),training_authorized=False,
             ready_for_training=False,lr_status='not_selected',context=4096,budget_policy='prefix_only',
             formal_jobs=len(manifest['jobs']),host_jobs=hosts,receipts=receipts,failures=failures,
             seconds=time.monotonic()-t0,metric_version='conventional_plus_full_support_v1')
 atomic_json(OUT/'readiness.json',result);print('DONE',result['ready_for_lr_selection'],flush=True)
 if failures:raise SystemExit(1)
if __name__=='__main__':main()
