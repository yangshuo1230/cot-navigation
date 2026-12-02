"""Clone every completed N64 Node control with the explicit-parent protocol."""
import json
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from cot_navigation.config import load_config, to_plain
from cot_navigation.data.provenance import digest
from cot_navigation.data.shards import atomic_json

OUT = ROOT/'outputs/dfs_node_backtrack_20261127'
GEN = ROOT/'configs/generated'/OUT.name
PROTOCOL = 'dfs_nodes_backtrack'
COHORTS = ['dfs_n64_short300k_20261122', 'dfs_n64_extend_20261124']


def read(path):
    return json.loads(path.read_text())


def configure():
    jobs = []
    OUT.mkdir(exist_ok=True)
    GEN.mkdir(exist_ok=True)
    for cohort in COHORTS:
        parent = ROOT/'outputs'/cohort
        old = read(parent/'manifest.json')
        completed = {name for h in (0,1) for name in read(parent/f'formal_queue_host{h}/status.json')['completed']}
        for source in old['jobs']:
            family,protocol,depth,seed,pool = source['name'].split('/')
            if protocol != 'dfs_nodes':
                continue
            assert source['name'] in completed and (Path(source['output'])/'checkpoints/milestone_00300000.pt').is_file()
            name = '/'.join((family,PROTOCOL,depth,seed,pool))
            cfg = yaml.safe_load(Path(source['config']).read_text())
            assert digest(cfg) == source['config_hash']
            cfg['protocol']['name'] = PROTOCOL
            cfg['output_dir'] = str(OUT/name)
            cfg['tracking'].update(group=OUT.name,name=f'{OUT.name}/{name}',variant=name.replace('/','-'),tags=[OUT.name,family,PROTOCOL,pool])
            file = GEN/(name.replace('/','__')+'.yaml')
            if file.exists():
                current = yaml.safe_load(file.read_text())
                assert {k:v for k,v in cfg.items() if k!='tracking'} == {k:v for k,v in current.items() if k!='tracking'}
                cfg=current
            else:
                file.write_text(yaml.safe_dump(cfg,sort_keys=False))
            actual, control = [to_plain(load_config([path])) for path in (file,source['config'])]
            for obj in (actual, control):
                obj.pop('tracking');obj.pop('output_dir')
            actual['protocol']['name'] = protocol
            assert actual == control
            jobs.append(dict(name=name,config=str(file),config_hash=digest(cfg),output=cfg['output_dir'],steps=source['steps'],control=source['output']))
    assert len(jobs)==len({j['name'] for j in jobs})==96
    # Smaller caches are ready first. Each layer/seed pair is spread across hosts.
    jobs.sort(key=lambda j: (['small','medium','large'].index(j['name'].split('/')[-1]), j['name'].split('/')[3],int(j['name'].split('/')[2][1:]),j['name'].split('/')[0]))
    for i,j in enumerate(jobs):
        j['host']=i%2
    atomic_json(OUT/'manifest.json',dict(hosts=old['hosts'],jobs=jobs,controls=COHORTS))
    for h in (0,1):
        atomic_json(OUT/f'host{h}_jobs.json',dict(jobs=[j for j in jobs if j['host']==h]))
    atomic_json(OUT/'authorization.json',dict(training_authorized=True))
    atomic_json(OUT/'lr_selection.json',read(ROOT/'outputs'/COHORTS[0]/'lr_selection.json'))


if __name__=='__main__':
    configure()
