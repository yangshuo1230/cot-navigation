"""Export only verified complete panels and pair all models by actual inputs."""
from pathlib import Path
import gzip
import hashlib
import json
import sys
import numpy as np

ROOT=Path.cwd()/'outputs/dfs_hard_n120_20261129'
def sha(b):
    return hashlib.sha256(b).hexdigest()

def collect():
    questions={}
    runs=[]
    identity=None
    for p in sorted(ROOT.glob('evaluations/*/*/*/*/*/*/receipt_hard_n120.json')):
        family,proto,depth,seed,pool,step,_=p.relative_to(ROOT/'evaluations').parts
        receipt=json.loads(p.read_bytes())
        key=receipt['identity']['dataset_manifest']
        if identity is None:identity=key
        assert key==identity
        report=Path(receipt['report']).read_bytes()
        assert sha(report)==receipt['report_sha256']
        preds=(p.parent/'eval/predictions_test_milestone-hard_n120.jsonl').read_bytes()
        assert sha(preds)==receipt['predictions_sha256']
        rows={}
        for r in map(json.loads,preds.splitlines()):
            q=r['query_id']; prompt=r['prompt_tokens']; trace=r['trace_tokens']
            assert len(prompt)==724 and r['context_limit']==4096 and q not in rows
            pair=[sha(np.array(prompt,dtype='<i4').tobytes()),r['label'],r.get('graph_id')]
            if q in questions:assert questions[q]==pair
            else:questions[q]=pair
            fit=not r['reference_budget_exceeded'] if 'reference_budget_exceeded' in r else None
            rows[q]=dict(label=r['label'],valid=r['semantic_valid'],start=bool(trace and trace[0]==prompt[-3]),
                         fit=fit,err=(r['first_error'] or {}).get('kind'),budget=r['budget_terminated'])
        assert len(rows)==1024 and sum(r['label'] for r in rows.values())==512
        forced=p.parent/'forced_source.json'
        if forced.is_file():
            fs=json.loads(forced.read_bytes())
            assert len(fs)==1024 and set(rows)=={x['q'] for x in fs}
            for x in fs:
                row=rows[x['q']]
                assert row['valid']==x['archived'] and row['label']==x['label']
                row.update(free=x['free'],forced=x['forced'],forced_err=(x['first_forced'] or {}).get('kind'))
        runs.append(dict(proto=proto,depth=int(depth[1:]),seed=int(seed[1:]),step=int(step.split('_')[1]),
            metrics=json.loads(report)['overall'],receipt=receipt,rows=rows))
    return dict(questions=questions,runs=runs,dataset=identity)

if __name__=='__main__':
    sys.stdout.buffer.write(gzip.compress(json.dumps(collect(),separators=(',',':')).encode()))
