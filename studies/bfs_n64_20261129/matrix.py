import json
import os
from pathlib import Path
import sys
import yaml

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.config import load_config
from cot_navigation.data.shards import atomic_json
from cot_navigation.data.provenance import digest
from cot_navigation.data.bfs_rows import PROTOCOLS

OUT=ROOT/'outputs/bfs_n64_20261129'
CACHE=OUT/'bfs_cache'
def read(p):return json.loads(p.read_text())

def main():
    source=ROOT/'outputs/dfs_n64_short300k_20261122'
    src=read(source/'manifest.json')
    lookup={j['name']:j for j in src['jobs']}
    cfg_dir=ROOT/'configs/generated'/OUT.name
    cfg_dir.mkdir(exist_ok=True);CACHE.mkdir(parents=True,exist_ok=True)
    (CACHE/'bfs_bodies_v1').touch()
    jobs=[]
    for seed in range(4):
        for depth in [9,12,6,3]:
            for pi,proto in enumerate(PROTOCOLS):
                for fi,f in enumerate(['hard','simple']):
                    old=lookup[f"{f}/{'dfs_state' if proto=='bfs_state' else 'dfs_nodes'}/L{depth}/s{seed}/large"]
                    cfg=yaml.safe_load(Path(old['config']).read_text());assert digest(cfg)==old['config_hash']
                    name=f'{f}/{proto}/L{depth}/s{seed}/large'
                    cfg['protocol']['name']=proto
                    cfg['output_dir']=str(OUT/name)
                    cfg['train']['prepared_cache_root']=str(CACHE)
                    cfg['tracking'].update(group=OUT.name,name=OUT.name+'/'+name,variant=name.replace('/','-'),tags=[OUT.name,proto,f])
                    file=cfg_dir/(name.replace('/','__')+'.yaml')
                    if file.exists():assert yaml.safe_load(file.read_text())==cfg
                    else:file.write_text(yaml.safe_dump(cfg,sort_keys=False))
                    checked=load_config([file]);assert checked.protocol.trajectory_variants==4 and checked.train.max_steps==300000 and checked.train.flat_prepared_cache
                    jobs.append(dict(name=name,config=str(file),config_hash=digest(cfg),output=cfg['output_dir'],steps=300000,control=old['output']))
    # Spread every protocol, depth and family across machines and give 7/15 of work to host 0.
    for i,j in enumerate(jobs):j['host']=0 if (i*7)%15<7 else 1
    assert len(jobs)==len({j['name'] for j in jobs})==96
    atomic_json(OUT/'manifest.json',dict(jobs=jobs,hosts=src['hosts'],reserved_rl={'host':0,'port':42306,'gpu':1}))
    for h in (0,1):atomic_json(OUT/f'host{h}_jobs.json',dict(jobs=[j for j in jobs if j['host']==h]))
    atomic_json(OUT/'lr_selection.json',read(source/'lr_selection.json'))
    atomic_json(OUT/'authorization.json',dict(training_authorized=True))

if __name__=='__main__':main()
