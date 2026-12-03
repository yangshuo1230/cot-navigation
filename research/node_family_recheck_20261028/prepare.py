from pathlib import Path
import os,sys,json,hashlib,copy
HERE=Path(__file__).resolve().parent;ROOT=Path('__COT_PRIVATE_TEXT_00000__')
sys.path.insert(0,str(HERE/'src'))
import numpy as np,yaml
from cot_navigation.config import load_config,to_plain
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.data.dataset import ContextStore
from cot_navigation.data.shards import file_sha256
from runtime import prepared
from legacy_trace_audit import validate_nodes
MIX=[(4,4),(4,6),(4,8),(6,6),(8,8),(10,10)]
def root(family,l,w,ood=False):
    if family=='simple':return f'data/scale_v1/context_l{l}w{w}_n{l*w}_m{l*w*3//2}_train{2 if ood else 50000}_s0'
    return f'data/hard_dag_v1/context_r{l}b{w}_n{l*w}_m{l*w*2}'+('' if ood else '_train50000')+'_s0'
def weights():
    return [v for main in (0,3,4,5) for v in ([1.]+[0.]*5 if main==0 else [.3/main]*main+[.7]+[0.]*(5-main))]
def make_config(job):
    family=job['family'];r=[root(family,l,w) for l,w in MIX]
    base=ROOT/'__COT_PRIVATE_TEXT_00001__'
    return load_config([base,ROOT/'configs/train/throughput.yaml'],[
        f'output_dir={ROOT/"outputs/node_family_recheck_20261028"/job["id"]}',
        f'data.root={r[-1]}',f'data.graph_family={"layered" if family=="simple" else "multiscale_dag_v1"}',
        f'data.n_edges={150 if family=="simple" else 200}',
        f'protocol.name={job["protocol"]}','protocol.random_search_order=true','protocol.trajectory_variants=4','protocol.cot_margin=8',
        'protocol.negative_random_path=false','model.architecture=standard','model.heads=1','model.max_seq_len=4096','model.swa_records=0',
        'train.max_steps=200000','__COT_PRIVATE_TEXT_00002__','__COT_PRIVATE_TEXT_00003__','train.warmup_steps=100',
        '__COT_PRIVATE_TEXT_00004__','__COT_PRIVATE_TEXT_00005__','train.grad_clip=1','train.trace_loss_lambda=1',
        'train.effective_query_batch_size=64',f'train.model_seed={job["seed"]}',f'train.exposure_seed={job["seed"]}',
        'train.shuffle_context_edges=true','train.query_hops=all','train.bucket_multiple=64','train.keep_last=1',
        'train.eval_samples=256','train.free_gen_samples=256','train.scale_roots='+json.dumps(r),
        'train.scale_stage_ends=[50000,100000,150000,200000]','train.scale_stage_weights='+json.dumps(weights()),
        'train.scale_weights=[]','train.scale_walk_weights=[]','train.world_roots=[]',
        'evaluation.final_checkpoints=[last]','evaluation.selection_min_step=1000000','evaluation.extra_sets=[]',
        'evaluation.test_samples=512','evaluation.save_trace_tokens=true','evaluation.batch_size=64',
        'evaluation.trace_diagnostics=false','tracking.mode=online','tracking.online_failure=error',
        'tracking.group=node_family_recheck_20261028','tracking.entity=yangshuo1230-sjtu-hpc-center',
        f'tracking.name={job["id"]}',
        '__COT_PRIVATE_TEXT_00006__'])
def main():
    os.chdir(ROOT);(HERE/'configs').mkdir(exist_ok=True)
    jobs=[]
    for seed in range(3):
        for protocol in ('dfs_nodes','bfs_nodes'):
            for family in ('simple','hard'):
                job=dict(id=f's{seed}/{protocol}/{family}',seed=seed,protocol=protocol,family=family)
                c=make_config(job);p=HERE/'configs'/(job['id'].replace('/','__')+'.yaml')
                p.write_text(yaml.safe_dump(to_plain(c),sort_keys=False));job['config']=str(p);jobs.append(job)
    # All training/model/optimizer settings must match across family pairs.
    for seed in range(3):
        for protocol in ('dfs_nodes','bfs_nodes'):
            a,b=[to_plain(make_config(j)) for j in jobs if j['seed']==seed and j['protocol']==protocol]
            for cfg in (a,b):
                for k in ('root','graph_family','n_edges'):cfg['data'].pop(k,None)
                cfg['train'].pop('scale_roots');cfg.pop('output_dir');cfg['tracking'].pop('name')
            assert a==b
    families={f:dict(roots=[root(f,l,w) for l,w in MIX],ood=root(f,12,12,True)) for f in ('simple','hard')}
    audit=[]
    for family,items in families.items():
        for r in items['roots']+[items['ood']]:
            store=ContextStore(r);entry=dict(root=r,family=family,fingerprint=store.fingerprint,splits={s:len(store.indices(s)) for s in ('train','val','test')},caches={})
            ids=[];rng=np.random.default_rng(20261028)
            for s in ('train','val','test'):ids.extend(map(int,rng.choice(store.indices(s),min(8,len(store.indices(s))),replace=False)))
            for protocol in ('dfs_nodes','bfs_nodes'):
                j=next(j for j in jobs if j['family']==family and j['protocol']==protocol);cfg=make_config(j);tok=Tokenizer.from_config(cfg);pr=prepared(store,cfg,tok)
                entry['caches'][protocol]=dict(path=pr.source_path,sha256=file_sha256(pr.source_path),max_length=int(np.diff(pr.arrays['offsets']).max()))
                for i in ids:
                    raw=store.adj(i);nodes=store.node_vocab_ids(i,tok);s,t=int(store.arrays['s_topo'][i]),int(store.arrays['t_topo'][i])
                    seen={s};todo=[s]
                    for u in todo:
                        for v in raw[u]:
                            if v not in seen:seen.add(v);todo.append(v)
                    assert int(t in seen)==int(store.arrays['label'][i])
                    for variant in range(pr.variants(i)):
                        row=pr.row(i,variant);adj={nodes[u]:[nodes[v] for v in vs] for u,vs in enumerate(raw)}
                        result=validate_nodes(row.tokens[row.prompt_len:row.answer_index],row.label,adj,nodes[s],nodes[t],tok,protocol=='bfs_nodes')
                        assert result['valid'],(r,i,variant,result)
            audit.append(entry)
    manifest=dict(group='node_family_recheck_20261028',jobs=jobs,families=families,data_audit=audit,
        paired_configs_match=True,steps=200000,stage_steps=[50000]*4,model_seeds=[0,1,2],data_seed=0,
        caveat='__COT_PRIVATE_TEXT_00007__')
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(dict(jobs=len(jobs),verified_data_roots=len(audit),config_pairs_match=True)))
if __name__=='__main__':main()
