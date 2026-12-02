"""Read-only frozen-population/checkpoint audit before test dispatch."""
import json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.data.shards import file_sha256,atomic_json
OUT=ROOT/'outputs/dfs_n64_short300k_20261122'
def main():
    m=json.load(open(OUT/'manifest.json'));plan=json.load(open(OUT/'evaluation_plan.json'))
    training={};val={};rows=[]
    for family in ['simple','hard']:
        for n in [16,36,64]:
            root=ROOT/f'data/n64_short_v1/{family}_n{n}_large';meta=json.load(open(root/'manifest.json'))
            for split,container in [('train',training),('val',val)]:
                hashes=set()
                for shard in meta['splits'][split]['shards']:
                    with np.load(root/split/shard['file']) as a:hashes.update(map(int,a['struct_hash'][::8]))
                container[(family,n)]=hashes
    for panel in plan['panels']:
        root=Path(panel['root']);meta=json.load(open(root/'manifest.json'));hashes=set();labels=[];promptmax=0
        for shard in meta['splits']['test']['shards']:
            f=root/'test'/shard['file'];assert file_sha256(f)==shard['checksum']
            with np.load(f) as a:
                labels.extend(a['label'].tolist());hashes.update(map(int,a['struct_hash'][::8]))
                promptmax=max(promptmax,a['edge_src'].shape[1]*3+4)
        assert len(labels)==1024 and sum(labels)==512 and len(hashes)==128
        assert promptmax<4096-8
        overlaps={f'{fam}/{split}':len(hashes & container.get((fam,panel['n']),set())) for fam in ['simple','hard'] for split,container in [('train',training),('val',val)]}
        assert not any(overlaps.values()),(panel['name'],overlaps)
        rows.append(dict(panel=panel['name'],count=1024,positive=512,negative=512,graphs=128,prompt_tokens=promptmax,overlaps=overlaps,manifest_sha256=file_sha256(root/'manifest.json'),generator=meta['generator_spec'],dedup_scope='exact_pre_rename_structure_hash_not_isomorphism'))
    missing=[dict(job=j['name'],step=s) for j in m['jobs'] for s in plan['base_global_steps'] if not (Path(j['output'])/'checkpoints'/f'milestone_{s:08d}.pt').exists()]
    result=dict(time=time.time(),panels=rows,missing_checkpoints=missing,expected_checkpoint_tasks=768,expected_panel_results=13056,expected_queries=13369344,context=4096)
    atomic_json(OUT/'test_launch_audit.json',result);print('PASS',len(rows),'panels; missing checkpoints deferred:',missing,flush=True)
if __name__=='__main__':main()
