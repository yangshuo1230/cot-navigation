"""Read-only integrity audit of both BFS host ledgers, receipts and retained checkpoint files."""
import argparse
from collections import Counter
import json
from pathlib import Path

from cot_navigation.tools.artifacts import digest, sha_file


def read(path):
    return json.loads(path.read_text())


def audit(root):
    jobs = read(root/'manifest.json')['jobs']
    plan = read(root/'evaluation_plan.json')
    datasets = {p['name']:digest(read(Path(p['root'])/'manifest.json')) for p in plan['panels']}
    result = dict(hosts={}, missing_checkpoints=[], retained=Counter(), panels=0)
    for host in (0, 1):
        names = [j['name'] for j in jobs if j['host']==host]
        train = read(root/f'formal_queue_host{host}/status.json')
        ev = read(root/f'test_queue_host{host}/status.json')
        expected = [n.replace('/','__')+f'__{s}' for n in names for s in plan['base_global_steps']]
        assert sorted(names)==sorted(train['completed']) and sorted(expected)==sorted(ev['completed'])
        assert all(not row[k] for row in (ev,train) for k in ('running','pending','failed'))
        result['hosts'][host] = dict(training=len(names),evaluation=len(expected))
    for job in jobs:
        for step in plan['base_global_steps']:
            ck = Path(job['output'])/'checkpoints'/f'milestone_{step:08}.pt'
            folder=root/'evaluations'/job['name']/f'step_{step:08}'
            checkpoint_hashes=set()
            for panel in plan['panels']:
                if panel['kind']!='basic' and step not in plan['structure_global_steps']:continue
                n=panel['name']; rec=read(folder/f'receipt_{n}.json')
                identity=rec['identity'];checkpoint_hashes.add(identity['checkpoint'])
                assert identity['sample_count']==plan['test_samples'] and identity['dataset_manifest']==datasets[n],(folder,n)
                report=folder/'eval'/f'free_test_milestone-{n}.json'
                preds=report.with_name(f'predictions_test_milestone-{n}.jsonl')
                assert sha_file(report)==rec['report_sha256'] and sha_file(preds)==rec['predictions_sha256'],(folder,n)
                result['panels']+=1
            assert len(checkpoint_hashes)==1,folder
            if ck.is_file():
                assert sha_file(ck)==checkpoint_hashes.pop(),ck
                result['retained'][step]+=1
            else:
                result['missing_checkpoints'].append(dict(job=job['name'],step=step,sha256=checkpoint_hashes.pop()))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();a.out.write_text(json.dumps(audit(a.root),indent=2)+'\n')
