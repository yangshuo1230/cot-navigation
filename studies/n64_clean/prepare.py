"""Immutable graph-level nested pools and budget-labelled DFS caches. No training."""
import argparse, json, hashlib, os, sys, time, fcntl, multiprocessing as mp
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.data.graph import sample_edges,adj_from_presentation,structure_hash
from cot_navigation.data.reachability import build_reach
from cot_navigation.data.hard_graph import shortest_distances,graph_statistics
from cot_navigation.protocols.dfs import dfs_search,dfs_summary
from cot_navigation.data.shards import atomic_json,atomic_savez,mark_complete,file_sha256,is_complete
from cot_navigation.data.provenance import digest
from cot_navigation.data.dataset import ContextStore
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.training.augmentation import transform
from cot_navigation.protocols.render import truncate_example
from cot_navigation.data.scale_prepared import apply_budget_policy,identity,cache_path
from cot_navigation.config import load_config

BASE=ROOT/'data/n64_short_v1'; SHAPES={16:(4,4),24:(4,6),36:(6,6),48:(6,8),64:(8,8),80:(8,10),100:(10,10)}
def graph_edges(family,n,l,w,m,rng):
 if family.startswith('random'):
  pool=np.column_stack(np.triu_indices(n,1)); return [tuple(map(int,e)) for e in pool[rng.choice(len(pool),m,replace=False)]]
 return sample_edges(l,w,m,rng,'multiscale_dag_v1' if family=='hard' else 'layered')

def dataset(family,n,smoke=False):
 l,w=SHAPES[n];m=int(n*(2 if family=='hard' or family.startswith(('random','layered')) else 1.5))
 if family.endswith('_dense'):m=min((l-1)*w*w,3*n)
 root=BASE/f'{family}_n{n}_large';root.mkdir(parents=True,exist_ok=True)
 signature={'version':1,'family':family,'n':n,'m':m,'shape':[l,w],'seed':20261122,'query_per_graph':8,'policy':'balanced_shard_uniform_pairs_all_forward','pool_graphs':32 if smoke else (32768 if n in (16,36,64) and family in ('simple','hard') else 1),'val_queries':32 if smoke else 512,'test_queries':64 if smoke else 1024}
 fingerprint=digest(signature)
 if (root/'generation.json').exists():
  assert json.load(open(root/'generation.json'))['fingerprint']==fingerprint,'immutable data identity mismatch'
 else:atomic_json(root/'generation.json',{'fingerprint':fingerprint,'semantic':signature})
 if is_complete(root/'manifest.json'):return root
 seen=set();splits={};audit=[]
 for split,code,graphs in [('val',1,signature['val_queries']//8),('test',2,signature['test_queries']//8),('train',3,signature['pool_graphs'])]:
  folder=root/split;folder.mkdir(exist_ok=True);shards=[]
  for start in range(0,graphs,256):
   end=min(start+256,graphs);path=folder/f'shard-{start*8:08d}.npz'
   if is_complete(path):
    with np.load(path) as a:seen.update(map(int,a['struct_hash'][::8]));count=len(a['label']);pos=int(a['label'].sum())
    shards.append({'file':path.name,'count':count,'checksum':Path(str(path)+'.complete').read_text().strip()});continue
   slot_rng=np.random.default_rng([20261122,code,start]);slots=np.array([0,1]*((end-start)*4));slot_rng.shuffle(slots);rows=[]
   for g in range(start,end):
    labels=slots[(g-start)*8:(g-start+1)*8];nr=int(labels.sum())
    for attempt in range(2000):
     rng=np.random.default_rng([20261122,code,g,attempt,n,int(hashlib.sha256(family.encode()).hexdigest()[:8],16)])
     edges=graph_edges(family,n,l,w,m,rng);sh=structure_hash(l,w,edges)
     if sh in seen:continue
     edges=[edges[int(i)] for i in rng.permutation(len(edges))];adj=adj_from_presentation(n,edges);reach=build_reach(adj)
     pools={y:[] for y in (0,1)}
     for u in range(n):
      for v in range(u+1,n):pools[int(bool(reach[u]&(1<<v)))].append((u,v))
     if len(pools[1])<nr or len(pools[0])<8-nr:continue
     seen.add(sh);break
    else:raise RuntimeError(f'graph rejection exhausted {family}/{n}/{split}/{g}')
    chosen={y:iter([pools[y][int(i)] for i in rng.choice(len(pools[y]),int((labels==y).sum()),replace=False)]) for y in (0,1)}
    nodes=rng.choice(256,n,replace=False);order=rng.permutation(n);gs=graph_statistics(adj,w)
    for q,label in enumerate(labels):
     s,t=next(chosen[int(label)]);steps=dfs_search(adj,s,t);summary=dfs_summary(steps);dist=shortest_distances(adj,s)[t]
     rows.append(dict(sample_id=(code*1000000+g)*8+q,graph_id=code*1000000+g,query_in_graph=q,shape_id=0,distance=max(1,t//w-s//w),shortest_hops=dist,label=int(label),s_topo=s,t_topo=t,struct_hash=sh,node_token=nodes,node_order=order,edge_src=[x[0] for x in edges],edge_dst=[x[1] for x in edges],attempts=attempt+1,dfs_steps=summary['steps'],dfs_pops=summary['pops'],dfs_trace_tokens=summary['trace_tokens'],dfs_visited_nodes=summary['visited_nodes'],dfs_branch_records=summary['branch_records'],dfs_max_stack=summary['max_stack'],reach_count=reach[s].bit_count(),longest_path=gs['longest_path'],merge_excess_edges=gs['merge_excess_edges']))
   arrays={k:np.asarray([r[k] for r in rows],dtype=np.uint64 if k=='struct_hash' else np.int64 if k in ('sample_id','graph_id') else np.int32) for k in rows[0]}
   sha=atomic_savez(path,**arrays);mark_complete(path,sha);shards.append({'file':path.name,'count':len(rows),'checksum':sha})
   print('GRAPH',family,n,split,end,graphs,flush=True)
  splits[split]={'count':graphs*8,'n_graphs':graphs,'n_shards':len(shards),'shards':shards}
 config={'graph_family':'multiscale_dag_v1' if family=='hard' else 'layered','n_nodes':n,'n_edges':m,'node_vocab':256,'knowledge':'context_graph','shapes':{'main':{'layers':l,'width':w}},'splits':{k:v['count'] for k,v in splits.items()}}
 manifest={'schema_version':3,'kind':'context_graph','generation_fingerprint':fingerprint,'config':config,'shape_names':['main'],'splits':splits,'generator_spec':signature,'hash_dedup':'exact_pre_rename_edges_not_isomorphism'}
 atomic_json(root/'manifest.json',manifest);mark_complete(root/'manifest.json',file_sha256(root/'manifest.json'))
 if not smoke and n in (16,36,64) and family in ('simple','hard'):
  for pool,graphs in [('small',2048),('medium',8192)]:
   dst=BASE/f'{family}_n{n}_{pool}';dst.mkdir(exist_ok=True);ms=json.loads(json.dumps(manifest));spec={**signature,'pool_graphs':graphs,'parent_fingerprint':fingerprint};fp=digest(spec)
   atomic_json(dst/'generation.json',{'fingerprint':fp,'semantic':spec});ms['generation_fingerprint']=fp;ms['generator_spec']=spec
   ms['splits']['train']['shards']=ms['splits']['train']['shards'][:graphs//256];ms['splits']['train'].update(count=graphs*8,n_graphs=graphs,n_shards=graphs//256);ms['config']['splits']['train']=graphs*8
   for split,info in ms['splits'].items():
    (dst/split).mkdir(exist_ok=True)
    for shard in info['shards']:
     for suffix in ['', '.complete']:
      target=dst/split/(shard['file']+suffix);source=root/split/target.name
      if not target.exists():os.link(source,target)
   atomic_json(dst/'manifest.json',ms);mark_complete(dst/'manifest.json',file_sha256(dst/'manifest.json'))
 return root

_STORE=None
_TOK=None
_PROTOCOL=None
def render_block(bounds):
 store,tok,protocol=_STORE,_TOK,_PROTOCOL;start,end=bounds
 tokens=[];lengths=[];fields=[];metadata=[];counts={s:{'rows':0,'truncated':0,'full_max':0,'full_sum':0,'full_padded_over4096':0} for s in ('train','val','test')}
 for i in range(start,end):
  adj=store.adj(i);nodes=store.node_vocab_ids(i,tok);s,t=int(store.arrays['s_topo'][i]),int(store.arrays['t_topo'][i]);split=('train','val','test')[int(store.arrays['split_id'][i])];sid=int(store.arrays['sample_id'][i]);gid=int(store.arrays['graph_id'][i])
  base=store.render(i,protocol,tok)
  for v in range(4):
   row=transform(base,protocol,tok,adj,nodes,s,t,search_rng=np.random.default_rng([20261122,sid,v]))
   full=len(row.tokens);row=apply_budget_policy(truncate_example(row,tok,4096,8),tok,'prefix_only')
   row.meta.update(graph_id=gid,query_uid=f'{store.root.name.split("_n")[0]}:n{len(adj)}:{sid}',shortest_hops=int(store.arrays['shortest_hops'][i]),reference_full_tokens=full,reference_full_body_tokens=full-row.prompt_len-2,reference_budget_exceeded=full>4088)
   c=counts[split];c['rows']+=1;c['truncated']+=int(row.meta.get('truncated',False));c['full_max']=max(c['full_max'],full);c['full_sum']+=full;c['full_padded_over4096']+=full>4096
   tokens.extend(row.tokens);lengths.append(len(row.tokens));fields.append((row.prompt_len,row.answer_index,row.label,row.filler_tokens));metadata.append(json.dumps({k:v for k,v in row.meta.items() if k not in ('reference_steps','node_token','full_body')},separators=(',',':')))
 return end,np.asarray(tokens,dtype=np.int32),lengths,fields,metadata,counts

def prepare_cache(root,protocol):
 global _STORE,_TOK,_PROTOCOL
 template_protocol='dfs_nodes' if protocol=='dfs_nodes_backtrack' else protocol
 cfg=load_config([ROOT/f'configs/generated/dfs_clean_capacity400k_20261110/{"hard" if root.name.startswith("hard_") else "simple"}__{template_protocol}__L6__s0.yaml'])
 cfg.protocol.name=protocol
 cfg.data.root=str(root);cfg.protocol.truncation_policy='prefix_only';cfg.model.max_seq_len=4096;cfg.protocol.trajectory_variants=4
 store=ContextStore(root);tok=Tokenizer.from_config(cfg);spec=identity(store,cfg,tok);spec['variant_seed_policy']='stable_query_common_protocol_v1'
 # Source/cache policy identity records independent shared priorities for State/Node.
 path=cache_path(store,spec);path.parent.mkdir(exist_ok=True)
 if is_complete(path):return
 binary=path.with_suffix('.tokens.tmp');offsets=[0];fields=[];metadata=[];counts={s:{'rows':0,'truncated':0,'full_max':0,'full_sum':0,'full_padded_over4096':0} for s in ('train','val','test')}
 t0=time.monotonic()
 _STORE,_TOK,_PROTOCOL=store,tok,protocol
 print('RENDER_WORKERS',root.name,protocol,8,'PID',os.getpid(),flush=True)
 blocks=[(i,min(i+256,len(store))) for i in range(0,len(store),256)]
 # Standalone CPU-only preparation; fork shares immutable graph arrays.
 with mp.get_context('fork').Pool(min(8,len(blocks))) as pool,binary.open('wb') as f:
  for end,block,lens,fs,ms,cs in pool.imap(render_block,blocks,chunksize=1):
   block.tofile(f);offsets.extend((np.cumsum(lens,dtype=np.int64)+offsets[-1]).tolist());fields.extend(fs);metadata.extend(ms)
   for split,c in cs.items():
    for key,value in c.items():counts[split][key]=max(counts[split][key],value) if key=='full_max' else counts[split][key]+value
   if end%16384==0:print('CACHE',root.name,protocol,end,len(store),flush=True)
 qoffs=np.arange(len(store)+1,dtype=np.int64)*4
 tokens=np.memmap(binary,dtype=np.int32,mode='r');sha=atomic_savez(path,tokens=tokens,offsets=np.asarray(offsets,dtype=np.int64),fields=np.asarray(fields,dtype=np.int32),metadata=np.asarray(metadata,dtype=str),query_offsets=np.asarray(qoffs,dtype=np.int64));del tokens
 atomic_json(path.with_suffix('.json'),spec);mark_complete(path,sha);binary.unlink()
 atomic_json(path.with_suffix('.audit.json'),{'identity':spec,'source':store.fingerprint,'counts':counts,'seconds':time.monotonic()-t0,'sha256':sha,'bytes':path.stat().st_size})
 print('CACHE_DONE',root.name,protocol,flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--family',required=True);p.add_argument('--n',type=int,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--cache',action='store_true');p.add_argument('--pool',default='large',choices=['small','medium','large']);p.add_argument('--protocol',choices=['dfs_state','dfs_nodes','dfs_nodes_backtrack']);a=p.parse_args()
 BASE.mkdir(parents=True,exist_ok=True)
 lock=BASE/f'.{a.family}_n{a.n}_{a.pool}_{a.protocol or "graph"}.lock'
 with lock.open('a') as h:
  fcntl.flock(h,fcntl.LOCK_EX)
  if a.cache:
   root=BASE/f'{a.family}_n{a.n}_{a.pool}'
   for protocol in [a.protocol] if a.protocol else ['dfs_state','dfs_nodes']:prepare_cache(root,protocol)
  else:dataset(a.family,a.n,a.smoke)
if __name__=='__main__':main()
