"""Prepare the nested graph pools and clone the frozen, completed cohort configs."""
import json
import os
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / 'studies/n64_clean'
sys.path[:0] = [str(LEGACY), str(ROOT / 'src')]
from prepare import BASE, prepare_cache
from cot_navigation.config import load_config
from cot_navigation.data.provenance import digest
from cot_navigation.data.shards import atomic_json, file_sha256, is_complete, mark_complete

OLD = ROOT / 'outputs/dfs_n64_short300k_20261122'
OUT = ROOT / 'outputs/dfs_n64_extend_20261124'
GEN = ROOT / 'configs/generated' / OUT.name
SIZES = dict(k4=4096, k8=8192, small=16384, medium=65536, large=262144)

def new_pools():
    for n in (16,36,64):
        parent = BASE / f'hard_n{n}_small'
        for tag in ('k4','k8'):
            count = SIZES[tag]
            dest = BASE / f'hard_n{n}_{tag}'
            dest.mkdir(exist_ok=True)
            m = json.loads((parent/'manifest.json').read_text())
            spec = dict(m['generator_spec'],pool_graphs=count//8,parent_fingerprint=m['generation_fingerprint'])
            m.update(generator_spec=spec,generation_fingerprint=digest(spec))
            info = m['splits']['train']
            shards = info['shards'][:count//2048]
            assert sum(x['count'] for x in shards)==count
            info.update(shards=shards,count=count,n_graphs=count//8,n_shards=len(shards))
            m['config']['splits']['train']=count
            for split,info in m['splits'].items():
                (dest/split).mkdir(exist_ok=True)
                for shard in info['shards']:
                    src=parent/split/shard['file']
                    assert is_complete(src) and file_sha256(src)==shard['checksum']
                    for f in (src,Path(str(src)+'.complete')):
                        target=dest/split/f.name
                        if not target.exists(): os.link(f,target)
                        assert target.samefile(f)
            manifest=dest/'manifest.json'
            if manifest.exists(): assert json.loads(manifest.read_text())==m
            atomic_json(dest/'generation.json',dict(fingerprint=digest(spec),semantic=spec))
            atomic_json(manifest,m)
            mark_complete(manifest,file_sha256(manifest))
            prepare_cache(dest,'dfs_state')
            cache,=(dest/'prepared').glob('scale_dfs_state_*.npz')
            audit=json.loads(cache.with_suffix('.audit.json').read_text())
            assert is_complete(cache) and audit['identity']['truncation_policy']=='prefix_only'
            assert all(audit['counts'][s]['rows']==4*m['splits'][s]['count'] for s in m['splits'])

def configure():
    old=json.loads((OLD/'manifest.json').read_text())
    prior={j['name']:j for j in old['jobs']}
    assert len(prior)==96
    jobs=[]
    GEN.mkdir(parents=True,exist_ok=True)
    for seed in range(4):
        for depth in (4,5,3,12,6,9):
            for family in ('hard','simple'):
                for protocol in ('dfs_state','dfs_nodes'):
                    for pool in ('large','small','medium','k4','k8'):
                        if family=='simple' and pool!='large': continue
                        if protocol=='dfs_nodes' and pool in ('k4','k8'): continue
                        name=f'{family}/{protocol}/L{depth}/s{seed}/{pool}'
                        if name in prior: continue
                        source_pool='small' if pool in ('k4','k8') else pool
                        src=prior[f'{family}/{protocol}/L6/s{seed}/{source_pool}']
                        cfg=yaml.safe_load(Path(src['config']).read_text())
                        assert digest(cfg)==src['config_hash']
                        cfg['output_dir']=str(OUT/name)
                        cfg['model']['layers']=depth
                        cfg['data']['root']=str(BASE/f'{family}_n64_{pool}')
                        cfg['data']['splits']['train']=SIZES[pool]
                        cfg['train']['scale_roots']=[str(BASE/f'{family}_n{n}_{pool}') for n in (16,36,64)]
                        cfg['tracking'].update(group=OUT.name,name=f'{OUT.name}/{name}',variant=f'L{depth}-{family}-{protocol}-{pool}',tags=[OUT.name,pool,family,protocol])
                        file=GEN/(name.replace('/','__')+'.yaml')
                        file.write_text(yaml.safe_dump(cfg,sort_keys=False))
                        checked=load_config([file])
                        assert checked.model.layers==depth and checked.train.model_seed==seed and checked.train.max_steps==300000
                        jobs.append(dict(name=name,config=str(file),config_hash=digest(cfg),output=cfg['output_dir'],steps=300000,host=(len(jobs)+seed)%2))
    assert len(jobs)==len({j['name'] for j in jobs})==144
    assert all(sum(j['host']==h for j in jobs)==72 for h in (0,1))
    OUT.mkdir(parents=True,exist_ok=True)
    atomic_json(OUT/'manifest.json',dict(old,name=OUT.name,jobs=jobs,reused_cohort=OLD.name,status='authorized_extension'))
    for host in (0,1):
        atomic_json(OUT/f'host{host}_jobs.json',dict(host=old['hosts'][host],jobs=[j for j in jobs if j['host']==host]))
    for file in ['evaluation_plan.json','lr_selection.json']:
        shutil.copyfile(OLD/file,OUT/file)
    atomic_json(OUT/'readiness.json',dict(ready_for_lr_selection=True,lr_reused=True,audited_nested_pools=['k4','k8']))
    atomic_json(OUT/'authorization.json',dict(training_authorized=True))

if __name__=='__main__':
    new_pools()
    configure()
