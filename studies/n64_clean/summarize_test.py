"""Incremental CPU analysis of receipt-verified frozen test predictions."""
import argparse,collections,hashlib,json,statistics,time
from pathlib import Path
import numpy as np

def ratio(a,b): return a/b if b else None
def stats(rows):
    n=len(rows);pos=sum(r['label']==1 for r in rows);neg=n-pos
    c={k:0 for k in ['tp','tn','fp','fn','invalid_positive','invalid_negative']}
    for r in rows:
        pred=r['pred'];y=r['label']
        k=('invalid_positive' if y else 'invalid_negative') if pred not in (0,1) else ('tp' if pred==y==1 else 'tn' if pred==y==0 else 'fp' if pred==1 else 'fn')
        c[k]+=1
    tp,tn,fp,fn=[c[k] for k in ['tp','tn','fp','fn']]
    recall=ratio(tp,tp+fn);specificity=ratio(tn,tn+fp)
    errs=[r for r in rows if r['first_error'] and r['first_error']['kind']!='budget_termination']
    types=collections.Counter(r['first_error']['kind'] for r in errs)
    positions=[r['first_error']['token_index0']+1 for r in errs if r['first_error'].get('token_index0') is not None]
    steps=[r['first_error']['search_step0']+1 for r in errs if r['first_error'].get('search_step0') is not None]
    relative=[(r['first_error']['token_index0']+1)/r['reference_full_body_tokens'] for r in errs if r['first_error'].get('token_index0') is not None and r.get('reference_full_body_tokens',0)>0]
    def dist(a):return dict(n=len(a),mean=statistics.mean(a) if a else None,median=statistics.median(a) if a else None,q25=float(np.quantile(a,.25)) if a else None,q75=float(np.quantile(a,.75)) if a else None)
    valid=sum(r['semantic_valid'] is True for r in rows)
    unknown=sum(r['semantic_valid'] is not True and not r['first_error'] for r in rows)
    firstbudget=sum(bool(r['first_error'] and r['first_error']['kind']=='budget_termination') for r in rows)
    assert valid+len(errs)+unknown+firstbudget==n
    return dict(n=n,positive_support=pos,negative_support=neg,**c,
        accuracy=ratio(tp+tn,n),precision=ratio(tp,tp+fp),recall=recall,specificity=specificity,
        f1=ratio(2*tp,2*tp+fp+fn),balanced_accuracy=(recall+specificity)/2 if recall is not None and specificity is not None else None,
        all_positive_support_recall=ratio(tp,pos),all_negative_support_specificity=ratio(tn,neg),
        all_support_balanced_accuracy=(tp/pos+tn/neg)/2 if pos and neg else None,
        answer_coverage=ratio(tp+tn+fp+fn,n),valid_rate=ratio(valid,n),joint_rate=ratio(sum(r['semantic_valid'] is True and r['correct'] for r in rows),n),
        valid_given_correct=ratio(sum(r['semantic_valid'] is True and r['correct'] for r in rows),tp+tn),
        invalid_trace_correct_answer=ratio(sum(r['semantic_valid'] is False and r['correct'] for r in rows),n),
        reference_budget_exceeded=ratio(sum(r['reference_budget_exceeded'] for r in rows),n),
        budget_terminated=ratio(sum(r['budget_terminated'] for r in rows),n),
        first_budget_rate=ratio(firstbudget,n),unknown_rate=ratio(unknown,n),error_rate=ratio(len(errs),n),
        error_types=dict(types),error_count=len(errs),first_token=dist(positions),first_step=dist(steps),relative_first_token=dist(relative))

def analyze(receipt):
    rec=json.loads(receipt.read_text());rp=Path(rec['report'])
    pred=rp.parent/('predictions_'+rp.name.removeprefix('free_').removesuffix('.json')+'.jsonl')
    # Streaming SHA verification avoids treating partial or stale predictions as complete.
    def sha(p):
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
        return h.hexdigest()
    assert sha(rp)==rec['report_sha256'] and sha(pred)==rec['predictions_sha256']
    rows=[]
    for line in pred.open():
        r=json.loads(line);r.pop('prompt_tokens',None);r.pop('trace_tokens',None);rows.append(r)
    report=json.loads(rp.read_text());allstats=stats(rows)
    assert len(rows)==1024 and allstats['positive_support']==allstats['negative_support']==512
    for k in ['tp','tn','fp','fn','invalid_positive','invalid_negative']:assert allstats[k]==report['overall'][k],k
    assert abs(allstats['valid_rate']-report['semantic']['valid_rate'])<1e-10
    out=dict(receipt_sha=sha(receipt),seconds=rec['seconds'],prediction_bytes=pred.stat().st_size,identity=rec['identity'],
             strata={name:stats(rs) for name,rs in [('all',rows),('positive',[r for r in rows if r['label']==1]),('negative',[r for r in rows if r['label']==0]),('reference_fits',[r for r in rows if not r['reference_budget_exceeded']])]},
             graph_count=len({r['graph_id'] for r in rows}),query_count=len({r['query_uid'] for r in rows}))
    assert out['graph_count']==128 and out['query_count']==1024
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root
    manifest=json.loads((root/'manifest.json').read_text());plan=json.loads((root/'evaluation_plan.json').read_text());allrows=[];updated=0;errors=[]
    for j in manifest['jobs']:
        family,protocol,depth,seed,pool=j['name'].split('/')
        for step in plan['base_global_steps']:
            folder=root/'evaluations'/j['name']/f'step_{step:08d}'
            for panel in plan['panels']:
                receipt=folder/f"receipt_{panel['name']}.json"
                if not receipt.exists():continue
                output=folder/f"analysis_{panel['name']}.json"
                try:
                    rs=hashlib.sha256(receipt.read_bytes()).hexdigest()
                    obj=json.loads(output.read_text()) if output.exists() else {}
                    if obj.get('receipt_sha')!=rs:
                        obj=analyze(receipt);tmp=output.with_suffix('.tmp');tmp.write_text(json.dumps(obj));tmp.replace(output);updated+=1
                    allrows.append(dict(job=j['name'],train_family=family,protocol=protocol,depth=int(depth[1:]),seed=int(seed[1:]),pool=pool,step=step,main_iter=step-40000,panel=panel['name'],test_family=panel['family'],n_nodes=panel['n'],kind=panel['kind'],**obj))
                except Exception as e:errors.append(dict(receipt=str(receipt),error=repr(e)))
    out=root/'paper_results';out.mkdir(exist_ok=True)
    snapshot=dict(timestamp=time.time(),expected=13056,completed=len(allrows),updated=updated,errors=errors,rows=allrows)
    temp=out/'results.tmp';temp.write_text(json.dumps(snapshot,separators=(',',':')));temp.replace(out/'results.json')
    print('ANALYSIS',len(allrows),'/',13056,'new',updated,'errors',errors[:5],flush=True)
    if errors:raise SystemExit(1)
if __name__=='__main__':main()
