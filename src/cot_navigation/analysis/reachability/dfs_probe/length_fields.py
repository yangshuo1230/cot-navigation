"""Independent length-specific linear heads on ordered node concatenations.

For L>0: z_l = W_{field,target,layer,L} [h1; ...; hL] + b.
There is no mean/sum pooling, no shared head between lengths, and no padding.
"""
from __future__ import annotations
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
os.environ.setdefault('WANDB_MODE','disabled')
os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS','2')
import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from cot_navigation.analysis.reachability.common import AnalysisModel,write_json
from cot_navigation.analysis.reachability.dfs_probe.pooled_fields import (
    ROOT,SOURCE,TRAIN_LARGE,MULTI_FIELDS,read,sha,expanded_indices,field_groups,
)
from cot_navigation.analysis.reachability.dfs_probe.extract import capture_positions,pack,load_table
from cot_navigation.analysis.reachability.dfs_probe.run import identify,audit_splits,_generate,_type_info
from cot_navigation.analysis.reachability.dfs_probe.train import iter_specs,fit_tasks,transfer_tasks
from cot_navigation.analysis.reachability.dfs_probe.metrics import jsonable
from cot_navigation.analysis.reachability.dfs_probe.provenance import source_hashes
from cot_navigation.models.compiled_inference import CompiledInference
from cot_navigation.data.reachability.dataset import ContextStore

CODE='dfs_length_concat_v1'
DEFAULT=ROOT/'studies/incontext_dfs_length_fields_20261105'
PREVIOUS=ROOT/'studies/incontext_dfs_pooled_fields_20261105'


def concatenate_states(states,empty_state):
    """[L,7,D] -> [7,L*D]; L=0 has its own boundary-only head [7,D]."""
    if not len(states):return np.asarray(empty_state,np.float16)
    z=np.asarray(states,np.float16)
    return z.transpose(1,0,2).reshape(z.shape[1],-1)


def extract_lengths(am,store,rows,seed,directory):
    """One prefill per trajectory, streaming ragged lengths into disk arrays.

    Metadata is packed one length at a time; no globally padded feature tensor
    is ever constructed. All activations are removed after their bucket fits.
    """
    ordered=sorted(rows,key=lambda r:({'train':0,'val':1,'test':2}[r['split']],r['index']))
    prepared=[];marks=defaultdict(list);descriptors=defaultdict(list)
    for i,row in enumerate(ordered):
        gg=field_groups(row,store,am.tok,seed)
        for g in gg:
            length=len(g['positions']);g['bucket_row']=len(marks[length]);marks[length].append(g['mark'])
            descriptors[length].append((i,g['positions'],g['close']))
        prepared.append(gg)
    arrays={};counters={}
    for length,mm in marks.items():
        path=directory/f'L{length:03d}';path.mkdir(parents=True,exist_ok=True)
        arrays[length]=np.lib.format.open_memmap(path/'x.npy',mode='w+',dtype=np.float16,
            shape=(len(mm),7,128*max(1,length)))
        counters[length]=0
    for start in range(0,len(ordered),4):
        batch=ordered[start:start+4];groups=prepared[start:start+4]
        positions=[sorted({p for g in gg for p in (g['positions'] or [g['close']])}) for gg in groups]
        states,_=capture_positions(am.model,[r['tokens'] for r in batch],positions,am.tok.pad)
        for gg,pp,xx in zip(groups,positions,states):
            lookup={p:i for i,p in enumerate(pp)}
            for g in gg:
                pos=g['positions'];length=len(pos)
                nodes=xx[[lookup[p] for p in pos]] if length else xx[:0]
                fallback=xx[lookup[g['close']]] if not length else nodes[-1]
                arrays[length][g['bucket_row']]=concatenate_states(nodes,fallback);counters[length]+=1
        if start%128==0:print('LENGTH EXTRACT',start,len(ordered),flush=True)
        del states;gc.collect()
    support={}
    for length,mm in marks.items():
        assert counters[length]==len(mm)
        xx=arrays[length];xx.flush()
        features,table=pack(mm,xx,256)
        table['field_length']=np.full(len(mm),length,np.int16)
        # Position-specific observable token control, with exactly the same
        # ordering as activation concatenation (also independent per length).
        controls=np.zeros((len(mm),max(1,length)*len(am.tok)),np.float16)
        for j,(row_id,pos,close) in enumerate(descriptors[length]):
            for slot,p in enumerate(pos or [close]):controls[j,slot*len(am.tok)+ordered[row_id]['tokens'][p]]=1
        table['token_features']=controls
        table['token_feature_kind']=np.array('ordered node-position one-hot; empty-field boundary one-hot')
        np.savez_compressed(directory/f'L{length:03d}'/'meta.npz',**table)
        support[str(length)]={str(split):{f:int(((table['split']==split)&(table['field']==idx)).sum())
            for idx,f in enumerate(('frontier','visited','candidates'))} for split in [0,1,2]}
        del features,table,controls;gc.collect()
    del arrays,prepared,marks,descriptors;gc.collect()
    write_json(directory/'complete.json',{'code':CODE,'lengths':sorted(counters),'support':support})


def report(out,cfg):
    completed=[];lines=['# 按长度独立的字段拼接探针','',
        '每个字段长度L使用L个节点的有序activation拼接，独立训练线性W_L与b_L；不同字段、目标、层、长度均不共享参数。没有求和或均值汇总，没有补零到最大长度。',
        'L=0独立使用字段结束分隔符activation。8192训练查询与原512查询对照；验证/测试各512张图不变。',
        '按长度报告支持数；训练/验证缺失的桶标N/A，外测没有对应N100长度权重则标未覆盖，不能替换成其他长度。',
        '同长度的打印字段embedding已直接包含全部节点身份；保留有序token one-hot及打乱标签对照，不把直接打印集合恢复视为规划。',
        '空集合F1可能未定义，另看整集合命中；不同长度结果不能直接平均成整体F1。','',
        '|设置/数据量|完成长度桶|','|---|---:|']
    for s in cfg['settings']:
        for size in [TRAIN_LARGE,512] if s['role']=='ordinary' else [TRAIN_LARGE]:
            key=f'{s["name"]}_q{size}';done=list((out/'metrics'/key).glob('L*.json'))
            if done:lines.append(f'|{key}|{len(done)}|')
            if (out/'metrics'/key/'complete.json').exists():completed.append(key)
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(out/'status.json',{'code':CODE,'complete':len(completed)==15,'completed':completed})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=DEFAULT);parser.add_argument('--names',nargs='*');args=parser.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);os.chdir(ROOT)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.18)
    torch.backends.cuda.matmul.allow_tf32=True;torch.set_float32_matmul_precision('high')
    base=read(SOURCE/'config.json');order=['n100','n16','n24','n32','n36','n64','deep','wide','larger']
    cfg={'code':CODE,'source':str(SOURCE),'previous_cache':str(PREVIOUS),'train_queries':[TRAIN_LARGE,512],
        'representation':'ordered raw node concatenation; independent linear W_L,b_L per length',
        'steps':2000,'seed':base['seed'],'settings':sorted(base['settings'],key=lambda s:order.index(s['name']))}
    cfg['source_sha256']=source_hashes()
    if (out/'config.json').exists():assert read(out/'config.json')==cfg,'Do not mix changed configurations'
    else:write_json(out/'config.json',cfg)
    am=AnalysisModel({'run':base['run'],'checkpoint_name':base['checkpoint_name'],'checkpoint_step':200000},ROOT,device='cuda:0')
    write_json(out/'identity.json',identify(am,base));write_json(out/'splits.json',audit_splits(am,base['settings']))
    inference=CompiledInference(am.model).eval();specs=[s for s in iter_specs() if s['source']!='shared' and s['field'] in MULTI_FIELDS]
    priority=['printed/frontier/stack','printed/visited/visited','printed/candidates/candidates','printed/frontier/top']
    specs.sort(key=lambda s:priority.index(s['name']) if s['name'] in priority else len(priority));report(out,cfg)
    for setting in cfg['settings']:
        name=setting['name'];sizes=[TRAIN_LARGE,512] if setting['role']=='ordinary' else [TRAIN_LARGE]
        if args.names and name not in args.names:continue
        if all((out/'metrics'/f'{name}_q{size}'/'complete.json').exists() for size in sizes):continue
        print('=== LENGTH CONCAT',name,'===',flush=True)
        store=ContextStore(ROOT/setting['root']);selected=read(SOURCE/'selected'/f'{name}.json')
        chosen=expanded_indices(store,selected['indices'],base['seed']);path=out/'trajectories'/f'{name}.jsonl'
        if not path.exists():
            old=PREVIOUS/'trajectories'/f'{name}.jsonl'
            if not old.exists():old=SOURCE/'trajectories'/f'{name}.jsonl'
            path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(old,path)
            write_json(path.with_suffix('.origin.json'),{'reused_path':str(old),'sha256':sha(old),'navigation_checkpoint':am.checkpoint['sha256']})
        write_json(out/'selected'/f'{name}.json',{'indices':chosen,'small_train':selected['indices'].get('train',[])})
        rows=_generate(inference,am.tok,store,chosen,path,path.with_suffix('.meta.json'),128,8,am.checkpoint['sha256'],generation_kwargs={'compact_finished':False})
        feature=out/'features'/name
        # All partially written arrays are overwritten if extraction was interrupted.
        if not (feature/'complete.json').exists():extract_lengths(am,store,rows,base['seed'],feature)
        lengths=read(feature/'complete.json')['lengths']
        # Common L=1 controls first; empty and longer fields follow.
        lengths=sorted(lengths,key=lambda n:(n!=1,n))
        for length in lengths:
            folder=f'L{length:03d}';needed=[size for size in sizes if not(out/'metrics'/f'{name}_q{size}'/f'{folder}.json').exists()]
            if not needed:continue
            x,table=load_table(feature/folder);assert x.shape[-1]==128*max(1,length)
            for size in needed:
                key=f'{name}_q{size}';local=dict(table)
                if size==512:
                    split=table['split'].copy();split[(split==0)&~np.isin(table['query'],selected['indices']['train'])]=-1;local['split']=split
                if setting['role']=='ordinary':
                    tasks=fit_tasks(local,x,n_nodes=256,vocab=len(am.tok),seed=base['seed'],steps=2000,batch_size=1024,history_every=100,
                        grid=[i/20 for i in range(1,20)],type_info=_type_info(am.tok),task_dir=out/'tasks'/key/folder,
                        weight_dir=out/'weights'/key/folder,pred_dir=out/'preds'/key/folder,specs=specs)
                else:
                    source=out/'metrics'/f'n100_q{TRAIN_LARGE}'/f'{folder}.json'
                    if source.exists():
                        tasks=transfer_tasks(local,x,n_nodes=256,source_nodes=256,vocab=len(am.tok),type_info=_type_info(am.tok),
                            source_tasks=read(source)['tasks'],source_weights=out/'weights'/f'n100_q{TRAIN_LARGE}'/folder,specs=specs)
                    else:tasks={s['name']:{'status':'missing','reason':'unseen_length_no_source_probe'} for s in specs}
                write_json(out/'metrics'/key/f'{folder}.json',jsonable({'code':CODE,'setting':setting,'length':length,
                    'feature_dim':int(x.shape[-1]),'train_queries':size,'tasks':tasks,
                    'support':read(feature/'complete.json')['support'][str(length)],'transfer':setting['role']=='external'}))
                for p in (out/'preds'/key/folder).glob('*.npz'):p.unlink()
                print('LENGTH FIT COMPLETE',key,length,flush=True);report(out,cfg)
            del x,table;gc.collect();torch.cuda.empty_cache();(feature/folder/'x.npy').unlink()
        for size in sizes:write_json(out/'metrics'/f'{name}_q{size}'/'complete.json',{'code':CODE,'lengths':lengths})
        report(out,cfg);del rows,store;gc.collect()
    report(out,cfg)


if __name__=='__main__':main()
