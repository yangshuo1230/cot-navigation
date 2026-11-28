"""N32 analogue of the hard_n16_large graph pool, with identical question sampling."""
from pathlib import Path
import hashlib
import json
import numpy as np
from cot_navigation.data.graph import sample_edges, adj_from_presentation, structure_hash
from cot_navigation.data.reachability import build_reach
from cot_navigation.data.provenance import digest
from cot_navigation.data.shards import atomic_json, atomic_savez, mark_complete, file_sha256, is_complete

ROOT=Path('outputs/frontier_size_sampling_8k')
DATA32=ROOT/'hard_n32'
SEED=20261122


def prepare_data(nodes_count=32, root=DATA32, *, seed=SEED, graph_counts=(32768,64,128)):
    width=nodes_count//8
    edge_count=2*nodes_count
    assert nodes_count in (32,64)
    family=int(hashlib.sha256(b'hard').hexdigest()[:8],16)
    signature=dict(seed=seed,family='hard',nodes=nodes_count,edges=edge_count,shape=[8,width],queries_per_graph=8,
                   sampling='balanced_shard_uniform_pairs_all_forward',graphs=list(graph_counts))
    fingerprint=digest(signature)
    if is_complete(root/'manifest.json'):
        assert json.loads((root/'manifest.json').read_text())['generation_fingerprint']==fingerprint
        return
    atomic_json(root/'generation.json',dict(fingerprint=fingerprint,semantic=signature))
    pairs=list(zip(*np.triu_indices(nodes_count,1)))
    pairs=[(int(u),int(v)) for u,v in pairs]
    seen=set()
    splits={}
    train_count,val_count,test_count=graph_counts
    for split,code,n in [('val',1,val_count),('test',2,test_count),('train',3,train_count)]:
        shards=[]
        for start in range(0,n,256):
            size=min(n-start,256)
            labels=np.tile([0,1],4*size)
            np.random.default_rng([seed,code,start]).shuffle(labels)
            rows=[]
            for offset,group in enumerate(labels.reshape(-1,8)):
                graph=start+offset
                for attempt in range(2000):
                    rng=np.random.default_rng([seed,code,graph,attempt,nodes_count,family])
                    edges=sample_edges(8,width,edge_count,rng,'multiscale_dag_v1')
                    sig=structure_hash(8,width,edges)
                    if sig in seen:
                        continue
                    edges=[edges[i] for i in rng.permutation(edge_count)]
                    reach=build_reach(adj_from_presentation(nodes_count,edges))
                    pools=[[],[]]
                    for u,v in pairs:
                        pools[(reach[u]>>v)&1].append((u,v))
                    if all(len(pools[y])>=int(sum(group==y)) for y in (0,1)):
                        seen.add(sig)
                        break
                else:
                    raise RuntimeError('graph rejection budget exhausted')
                chosen=[iter([pool[j] for j in rng.choice(len(pool),sum(group==y),replace=False)])
                        for y,pool in enumerate(pools)]
                nodes=rng.choice(256,nodes_count,replace=False)
                src,dst=zip(*edges)
                for j,y in enumerate(group):
                    u,v=next(chosen[y])
                    rows.append(dict(sample_id=(code*1000000+graph)*8+j,graph_id=code*1000000+graph,
                                     label=y,s_topo=u,t_topo=v,node_token=nodes,edge_src=src,edge_dst=dst))
            arrays={k:np.asarray([r[k] for r in rows],dtype=np.int32 if k in ('sample_id','graph_id') else np.uint8)
                    for k in rows[0]}
            path=root/split/f'shard-{start*8:08d}.npz'
            sha=atomic_savez(path,**arrays)
            mark_complete(path,sha)
            shards.append(dict(file=path.name,count=len(rows),checksum=sha))
        splits[split]=dict(count=n*8,n_graphs=n,shards=shards)
        print('prepared',split,n,flush=True)
    path=root/'manifest.json'
    atomic_json(path,dict(kind='context_graph',schema_version=3,generation_fingerprint=fingerprint,
                          shape_names=['main'],generator_spec=signature,splits=splits))
    mark_complete(path,file_sha256(path))
