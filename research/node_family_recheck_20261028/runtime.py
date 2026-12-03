"""Classic curriculum using a frozen snapshot of the optimized native Trainer."""
from pathlib import Path
from collections import Counter
import json,shutil
import numpy as np
from cot_navigation.training.trainer import Trainer
from cot_navigation.data.prepared import PreparedRows
from cot_navigation.data.scale_prepared import identity
from cot_navigation.data.shards import load_npz,is_complete
from cot_navigation.data.dataset import ContextStore
from legacy_trace_audit import validate_nodes

HERE=Path(__file__).resolve().parent
def prepared(store,cfg,tok):
    expected=identity(store,cfg,tok);candidates=[]
    for p in (store.root/'prepared').glob(f'scale_{cfg.protocol.name}_*.json'):
        spec=json.loads(p.read_text())
        if all(spec.get(k)==v for k,v in expected.items() if k!='max_seq_len') and spec['max_seq_len']>=cfg.model.max_seq_len:candidates.append(p)
    if not candidates:raise FileNotFoundError(f'No matching offline node trajectories: {store.root}')
    p=min(candidates,key=lambda p:json.loads(p.read_text())['max_seq_len']).with_suffix('.npz')
    assert is_complete(p),p
    obj=PreparedRows.__new__(PreparedRows);obj.protocol=cfg.protocol.name;obj.arrays=load_npz(p);obj.source_path=str(p)
    assert int(np.diff(obj.arrays['offsets']).max())<=cfg.model.max_seq_len-cfg.protocol.cot_margin
    return obj

class ClassicTrainer(Trainer):
    def __init__(self,cfg,job,**kw):
        self.job=job;self._evaluating=False
        super().__init__(cfg,**kw)
    def _preload_member(self,member):
        # Reuse immutable flat caches. The native renderer caches rows as used.
        member.prepared_tasks=prepared(member.store,self.cfg,self.tok)
    def _scale_weights(self):
        if not self._evaluating:return super()._scale_weights()
        width=len(self.cfg.train.scale_roots)
        stage=min(max(0,self.completed-1)//50000,3)
        return self.cfg.train.scale_stage_weights[stage*width:(stage+1)*width]
    def _evaluate(self,kind):
        self._evaluating=True
        try:super()._evaluate(kind)
        finally:self._evaluating=False
    def _update(self,collect_metrics=True):
        if self.completed in (50000,150000):
            self._evaluate('teacher_forced');self._evaluate('free')
        return super()._update(collect_metrics)
    def _save(self):
        super()._save()
        if self.persist and self.completed and self.completed%50000==0:
            destination=self.out/'checkpoints'/f'stage_{self.completed:08d}.pt'
            if not destination.exists():
                tmp=destination.with_suffix('.writing');shutil.copyfile(self.out/'checkpoints/latest.pt',tmp);tmp.replace(destination)
    def _evaluate_final_checkpoints(self):
        self.raw.eval();reports={}
        manifest=json.loads((HERE/'manifest.json').read_text())
        roots={f'own_n{n}':self.cfg.train.scale_roots[i] for i,n in [(0,16),(3,36),(4,64),(5,100)]}
        roots['other_family_n100']=manifest['families']['hard' if self.job['family']=='simple' else 'simple']['roots'][-1]
        roots['own_n144']=manifest['families'][self.job['family']]['ood']
        members={m.root:m for m in self.scale_members}
        for name,root in roots.items():
            if root in members:self._activate(members[root])
            else:
                self.store=ContextStore(root);self.world=None;self._active_member=root
                self.prepared_tasks=prepared(self.store,self.cfg,self.tok)
            self._final_one(name,reports)
        if self.persist:(self.out/'final.json').write_text(json.dumps(reports,indent=2))
        self.raw.train()
    def _final_one(self,name,reports):
        chosen=self._selected_ids('test',512)
        rows=[self._render_task(int(i)) for i in chosen]
        report=self._free(rows,record_name='final_'+name)
        predictions=self.out/'eval'/f'predictions_final_{name}.jsonl'
        records=[json.loads(line) for line in predictions.read_text().splitlines()]
        errors=Counter();valid=joint=0;details=[]
        for record in records:
            i=record['query_id'];nodes=self.store.node_vocab_ids(i,self.tok);raw=self.store.adj(i)
            adj={nodes[u]:[nodes[v] for v in vs] for u,vs in enumerate(raw)}
            s,t=int(self.store.arrays['s_topo'][i]),int(self.store.arrays['t_topo'][i])
            result=validate_nodes(record['trace_tokens'],record['label'],adj,nodes[s],nodes[t],self.tok,self.cfg.protocol.name=='bfs_nodes')
            valid+=result['valid'];joint+=result['valid'] and record['correct']
            if not result['valid']:errors[result['error']]+=1
            details.append(dict(query_id=i,trace_valid=result['valid'],answer_correct=record['correct'],error=result['error']))
        report['semantic']=dict(n=len(records),valid_node_traversal_rate=valid/len(records),answer_and_traversal_correct_rate=joint/len(records),error_counts=dict(errors))
        (self.out/'eval'/f'semantic_{name}.json').write_text(json.dumps(dict(**report['semantic'],records=details),indent=2))
        reports[name]=report
