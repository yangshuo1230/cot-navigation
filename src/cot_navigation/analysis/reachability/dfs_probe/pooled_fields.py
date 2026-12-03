"""Whole-field linear readouts with an expanded, graph-held-out corpus.

Every example is one completed field, not one token. All printed node states
participate in sum/mean pooling; the final node retains a distinct slot.
"""
from __future__ import annotations
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
os.environ.setdefault('WANDB_MODE','disabled')
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS','2')
import argparse
from collections import defaultdict
import gc
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from cot_navigation.analysis.reachability.common import AnalysisModel, write_json
from cot_navigation.analysis.reachability.dfs_probe.labels import annotate, FIELDS
from cot_navigation.analysis.reachability.dfs_probe.extract import vocabulary_labels, capture_positions, pack, save_table, load_table
from cot_navigation.analysis.reachability.dfs_probe.sample import cap_separator_positions, select_indices
from cot_navigation.analysis.reachability.dfs_probe.run import ROOT, identify, audit_splits, _generate, _type_info
from cot_navigation.analysis.reachability.dfs_probe.train import iter_specs, fit_tasks, transfer_tasks, comparisons
from cot_navigation.analysis.reachability.dfs_probe.metrics import jsonable
from cot_navigation.analysis.reachability.dfs_probe.provenance import source_hashes
from cot_navigation.models.compiled_inference import CompiledInference
from cot_navigation.data.reachability.dataset import ContextStore

CODE='dfs_whole_field_v1'
SOURCE=ROOT/'studies/incontext_dfs_probe_20261104_v2'
DEFAULT=ROOT/'studies/incontext_dfs_pooled_fields_20261105'
MULTI_FIELDS=('frontier','visited','candidates')
TRAIN_LARGE=8192


def read(p):return json.loads(p.read_text())


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def expanded_indices(store,small,seed,count=TRAIN_LARGE):
    """Include the original small training set, then balance reachable labels.

    Validation/test identities are copied exactly, never resampled. The source
    train set is large enough to supply count/2 distinct graphs of each label.
    """
    chosen={s:list(ids) for s,ids in small.items()}
    if 'train' not in chosen:return chosen
    have=set(chosen['train']);idx=store.indices('train')
    for label in [0,1]:
        need=count//2-sum(int(store.arrays['label'][q])==label for q in have)
        candidates=np.array([int(q) for q in idx if int(q) not in have and int(store.arrays['label'][q])==label],np.int64)
        assert need>=0 and len(candidates)>=need
        have.update(select_indices(candidates,store.arrays['label'][candidates],store.arrays['distance'][candidates],need,seed+label))
    assert len(have)==count
    chosen['train']=sorted(have)
    return chosen


def pool_states(states,empty_state):
    """states [nodes, layers, D] -> [layers, 3D+2], with no learned pooling.

    Nonempty: sum, mean, final-node activation, length, empty=0.
    Empty: zero sums/means, closing-boundary activation, length=0, empty=1.
    """
    layers,dim=empty_state.shape;n=len(states)
    if n:
        s=np.asarray(states,dtype=np.float32)
        parts=[s.sum(0),s.mean(0),s[-1]]
    else:parts=[np.zeros((layers,dim),np.float32),np.zeros((layers,dim),np.float32),np.asarray(empty_state,np.float32)]
    extra=np.tile(np.array([n,float(n==0)],np.float32),(layers,1))
    result=np.concatenate(parts+[extra],axis=1)
    assert result.shape==(layers,3*dim+2)
    return result.astype(np.float16)


def field_groups(row,store,tok,seed):
    q=row['index'];nodes=store.node_vocab_ids(q,tok)
    assert row['source']==int(store.arrays['s_topo'][q]) and row['target']==int(store.arrays['t_topo'][q])
    assert row['label']==int(store.arrays['label'][q])
    ann=annotate(row['tokens'],row['prompt_len'],store.adj(q),int(row['source']),int(row['target']),tok,nodes)
    boundaries=cap_separator_positions(ann['positions'],seed=seed,query=q,cap_records=8)['by_field']['separator']
    selected_records={m['record'] for m in boundaries}
    by_field=defaultdict(list)
    for m in ann['positions']:
        if m['record'] in selected_records and m['field'] in MULTI_FIELDS:
            if tok.node_lo<=m['token']<tok.node_lo+tok.n_node_tokens:
                by_field[m['record'],m['field']].append(m['t'])
    groups=[]
    for boundary in boundaries:
        site=boundary['separator_site']
        if site>2:continue
        field=MULTI_FIELDS[site]
        positions=by_field[boundary['record'],field]
        mark=vocabulary_labels(boundary,nodes,tok.node_lo,tok.n_node_tokens)
        mark.update(field=field,query=q,graph=int(row['struct_hash']),split=row['split'],shared=False,
            reach=int(row['label']),distance=int(row['distance']),cot=boundary['t']-row['prompt_len'],
            prompt_len=row['prompt_len'],input_node=-1,index_in_field=0,lm_correct=False)
        groups.append({'positions':positions,'close':boundary['t'],'mark':mark})
    return groups


def extract_fields(am,store,rows,seed,batch_size=4):
    """Prefill each natural trace once; discard unpooled token states per batch."""
    ordered=sorted(rows,key=lambda r:({'train':0,'val':1,'test':2}[r['split']],r['index']))
    marks=[];features=[];controls=[];lengths=[]
    for start in range(0,len(ordered),batch_size):
        batch=ordered[start:start+batch_size]
        groups=[field_groups(r,store,am.tok,seed) for r in batch]
        positions=[sorted({t for g in gg for t in (g['positions'] or [g['close']])}) for gg in groups]
        states,_=capture_positions(am.model,[r['tokens'] for r in batch],positions,am.tok.pad)
        for r,gg,pp,xx in zip(batch,groups,positions,states):
            lookup={p:i for i,p in enumerate(pp)}
            for g in gg:
                pos=g['positions'];n=len(pos)
                selected=xx[[lookup[p] for p in pos]] if n else xx[:0]
                fallback=xx[lookup[g['close']]] if not n else selected[-1]
                features.append(pool_states(selected,fallback));marks.append(g['mark']);lengths.append(n)
                # An observable-content control: bag of printed node tokens,
                # final node (or empty-field boundary), length and empty flag.
                bag=np.zeros(2*len(am.tok)+2,np.float16)
                for p in pos:bag[r['tokens'][p]]+=1
                bag[len(am.tok)+r['tokens'][pos[-1] if n else g['close']]]=1
                bag[-2:]=[n,float(n==0)];controls.append(bag)
        if start%128==0:print('POOLED EXTRACT',start,len(ordered),flush=True)
        del states;gc.collect()
    assert marks
    x,table=pack(marks,features,am.tok.n_node_tokens)
    table['field_length']=np.array(lengths,np.int16)
    table['token_features']=np.stack(controls)
    assert len({(int(q),int(r),int(f)) for q,r,f in zip(table['query'],table['record'],table['field'])})==len(marks)
    assert np.isfinite(x).all()
    return x,table


def report(out,cfg):
    finished=[];lines=['# 全字段汇总探针','',
        '每个样本为一条记录的一个完整字段，使用所有节点activation的sum/mean/final拼接，加长度与空字段标志。主探针仍为线性；不是逐节点位置分别评分。',
        '字段包括栈、visited、候选；旧动作/分隔符结果保留不变。空字段sum/mean为0，final槽使用结束分隔符。',
        '每图训练8192条查询，保留原512条子集对照；验证和测试查询保持原样。独立图级留出、查询等权、逐层验证选步，主集合阈值0.5，验证阈值另报。',
        'embedding汇总已含整字段的打印节点，不能把打印集合高分当作推理；bag-of-tokens/final-token/长度对照用于识别直接内容读出。',
        '真实状态在非法动作后删失；打印目标仍按各字段实际内容。模型保持冻结。','',
        '|图设置|训练查询|状态任务数|状态|','|---|---:|---:|---|']
    for s in cfg['settings']:
        for size in ([512,TRAIN_LARGE] if s['role']=='ordinary' else [TRAIN_LARGE]):
            p=out/'metrics'/f'{s["name"]}_q{size}.json'
            if p.exists():
                d=read(p);finished.append(p.stem)
                lines.append(f'|{s["name"]}|{size if s["role"]=="ordinary" else "冻结N100迁移"}|{len(d["tasks"])}|已完成|')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(out/'status.json',{'code':CODE,'completed':finished,'complete':len(finished)==15})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=DEFAULT);parser.add_argument('--names',nargs='*')
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);os.chdir(ROOT)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.18)
    torch.backends.cuda.matmul.allow_tf32=True;torch.set_float32_matmul_precision('high')
    base=read(SOURCE/'config.json');order=['n100','n16','n24','n32','n36','n64','deep','wide','larger']
    cfg={'code':CODE,'source':str(SOURCE.relative_to(ROOT)),'train_large':TRAIN_LARGE,'train_control':512,'seed':base['seed'],
        'pooling':'concat(sum,mean,final,length,empty)','steps':2000,'checkpoint_sha256':base['checkpoint_sha256'],
        'settings':sorted(base['settings'],key=lambda s:order.index(s['name']))}
    cfg['source_sha256']=source_hashes()
    if (out/'config.json').exists():assert read(out/'config.json')==cfg,'code/config changed; do not mix cached fits'
    else:write_json(out/'config.json',cfg)
    am=AnalysisModel({'run':base['run'],'checkpoint_name':base['checkpoint_name'],'checkpoint_step':200000},ROOT,device='cuda:0')
    write_json(out/'identity.json',identify(am,base));write_json(out/'splits.json',audit_splits(am,base['settings']))
    inference=CompiledInference(am.model).eval()
    specs=[s for s in iter_specs() if s['source']!='shared' and s['field'] in MULTI_FIELDS]
    # Directly observable printed labels serve as early sanity controls.
    priority=['printed/frontier/stack','printed/visited/visited','printed/candidates/candidates','printed/frontier/top']
    specs.sort(key=lambda s:priority.index(s['name']) if s['name'] in priority else len(priority))
    assert len(specs)==45;report(out,cfg)
    for setting in cfg['settings']:
        name=setting['name'];sizes=[512,TRAIN_LARGE] if setting['role']=='ordinary' else [TRAIN_LARGE]
        if args.names and name not in args.names:continue
        if all((out/'metrics'/f'{name}_q{size}.json').exists() for size in sizes):continue
        print('=== WHOLE FIELD',name,'===',flush=True)
        store=ContextStore(ROOT/setting['root']);selected=read(SOURCE/'selected'/f'{name}.json')
        chosen=expanded_indices(store,selected['indices'],base['seed'])
        path=out/'trajectories'/f'{name}.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            shutil.copy2(SOURCE/'trajectories'/f'{name}.jsonl',path)
            write_json(path.with_suffix('.origin.json'),{'reused_source_sha256':sha(SOURCE/'trajectories'/f'{name}.jsonl'),
                'reused_indices':selected['indices'],'new_generation':'compiled bf16 greedy; batch128; fixed rows; same frozen navigation model'})
        write_json(out/'selected'/f'{name}.json',{'indices':chosen,'small_train':selected['indices'].get('train',[]),
            'label_counts':{s:{str(y):sum(int(store.arrays['label'][q])==y for q in ids) for y in [0,1]} for s,ids in chosen.items()}})
        rows=_generate(inference,am.tok,store,chosen,path,path.with_suffix('.meta.json'),128,8,am.checkpoint['sha256'],generation_kwargs={'compact_finished':False})
        feature=out/'features'/name;signature={'code':CODE,'corpus_sha256':sha(path),'seed':base['seed'],'pooling':cfg['pooling']}
        if (feature/'x.npy').exists() and (feature/'meta.npz').exists() and (feature/'signature.json').exists() and read(feature/'signature.json')==signature:x,table=load_table(feature)
        else:
            x,table=extract_fields(am,store,rows,base['seed']);save_table(feature,x,table,compressed=True);write_json(feature/'signature.json',signature)
        for size in sizes:
            key=f'{name}_q{size}';dest=out/'metrics'/f'{key}.json'
            if dest.exists():continue
            local=dict(table)
            if size==512:
                split=table['split'].copy();split[(split==0)&~np.isin(table['query'],selected['indices']['train'])]=-1;local['split']=split
            if setting['role']=='ordinary':
                tasks=fit_tasks(local,x,n_nodes=256,vocab=len(am.tok),seed=base['seed'],steps=2000,batch_size=1024,history_every=100,
                    grid=[i/20 for i in range(1,20)],type_info=_type_info(am.tok),task_dir=out/'tasks'/key,weight_dir=out/'weights'/key,pred_dir=out/'preds'/key,specs=specs)
                paired=comparisons(local,tasks,out/'preds'/key,256)
            else:
                tasks=transfer_tasks(local,x,n_nodes=256,source_nodes=256,vocab=len(am.tok),type_info=_type_info(am.tok),
                    source_tasks=read(out/'metrics'/f'n100_q{TRAIN_LARGE}.json')['tasks'],source_weights=out/'weights'/f'n100_q{TRAIN_LARGE}',specs=specs)
                paired={}
            write_json(dest,jsonable({'code':CODE,'setting':setting,'train_queries':size if setting['role']=='ordinary' else 0,
                'pooling':cfg['pooling'],'feature_dim':int(x.shape[-1]),'tasks':tasks,'comparisons':paired,'signature':signature,
                'source_training_size':size,'transfer':setting['role']=='external'}));report(out,cfg)
            for p in (out/'preds'/key).glob('*.npz'):p.unlink()
            print('POOLED FIT COMPLETE',key,flush=True)
        del x,table,store,rows;gc.collect();torch.cuda.empty_cache();(feature/'x.npy').unlink()
    report(out,cfg)


if __name__=='__main__':main()
