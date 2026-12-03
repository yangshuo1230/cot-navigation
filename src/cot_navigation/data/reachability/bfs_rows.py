"""Shared immutable BFS bodies; deterministic online rendering during preparation."""
from cot_navigation.tools.artifacts import artifact_path
import json
import time
import numpy as np

from cot_navigation.data.reachability.scale_prepared import apply_budget_policy
from cot_navigation.protocols.bfs import bfs_search, first_expansion_order
from cot_navigation.protocols.bfs_expand import expansion_body
from cot_navigation.protocols.render import RenderedExample, render_steps, truncate_example

PROTOCOLS=('bfs_nodes','bfs_nodes_expand','bfs_state')

def variant_steps(store,i,variant):
    a=store.arrays
    rng=np.random.default_rng([20261122,int(a['sample_id'][i]),variant])
    adj=[rng.permutation(v).astype(int).tolist() for v in store.adj(i)]
    return bfs_search(adj,int(a['s_topo'][i]),int(a['t_topo'][i]))

def body_for(protocol,steps,nodes,tok):
    if protocol=='bfs_state':return render_steps(steps,nodes,tok)
    if protocol=='bfs_nodes_expand':return expansion_body(steps,nodes,tok)
    if protocol=='bfs_nodes':return [nodes[v] for v in first_expansion_order(steps)]
    raise ValueError(protocol)

class BFSRows:
    def __init__(self,store,cfg,tok):
        self.store,self.cfg,self.tok=store,cfg,tok
        self.protocol=cfg.protocol.name
        assert self.protocol in PROTOCOLS and cfg.protocol.trajectory_variants==4
        self.folder=artifact_path(cfg.train.prepared_cache_root)/store.root.name/store.fingerprint/tok.hash()
        self.next_check=0
        self.body=None

    def variants(self,index):
        return 4

    def row(self,index,variant=0):
        a,tok=self.store.arrays,self.tok
        if self.body is None and time.monotonic()>=self.next_check:
            self.next_check=time.monotonic()+15
            if (self.folder/'ready.json').is_file():
                assert json.loads((self.folder/'ready.json').read_text())['queries']==len(self.store)
                self.offset=np.memmap(self.folder/(self.protocol+'.offsets'),mode='r',dtype='<u8')
                self.body=np.memmap(self.folder/(self.protocol+'.tokens'),mode='r',dtype='<u2')
                assert len(self.offset)==4*len(self.store)+1 and self.offset[-1]==len(self.body)
        nodes=a['node_token'][index]+tok.node_lo
        if self.body is None:
            body=body_for(self.protocol,variant_steps(self.store,index,variant),nodes.tolist(),tok)
        else:
            key=4*index+variant
            lo,hi=self.offset[key:key+2]
            body=self.body[int(lo):int(hi)].tolist()
        edges=np.empty((len(a['edge_src'][index]),3),dtype=np.int32)
        edges[:,0]=tok.id('<EDGE>')
        edges[:,1]=nodes[a['edge_src'][index]]
        edges[:,2]=nodes[a['edge_dst'][index]]
        p=edges.ravel().tolist()+[tok.id('<QUERY>'),int(nodes[a['s_topo'][index]]),int(nodes[a['t_topo'][index]]),tok.id('|')]
        label=int(a['label'][index]);sid=int(a['sample_id'][index]);ans=len(p)+len(body)
        tokens=p+body+[tok.label_id(label),tok.id('<EOS>')]
        cfg=self.cfg; family=self.store.root.name.split('_n')[0]
        meta=dict(index=index,sample_id=sid,split=int(a['split_id'][index]),shape=self.store.shape_names[int(a['shape_id'][index])],
                  distance=int(a['distance'][index]),graph_id=int(a['graph_id'][index]),shortest_hops=int(a['shortest_hops'][index]),
                  query_uid=f'{family}:n{len(nodes)}:{sid}',full_body_len=len(body),reference_full_tokens=len(tokens),
                  reference_full_body_tokens=len(body),reference_budget_exceeded=len(tokens)>cfg.model.max_seq_len-cfg.protocol.cot_margin)
        row=RenderedExample(tokens,len(p),ans,list(range(len(p),ans))+[ans+1],[],label,meta=meta)
        return apply_budget_policy(truncate_example(row,tok,cfg.model.max_seq_len,cfg.protocol.cot_margin),tok,cfg.protocol.truncation_policy)
