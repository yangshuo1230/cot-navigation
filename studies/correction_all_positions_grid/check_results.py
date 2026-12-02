"""Read completed final tests, including partial cohorts; no new inference or HTML."""
import argparse
import json
from pathlib import Path

TASKS=['n32','n64','main','deep','hard']


def classify(rows):
    c=dict(tp=0,tn=0,fp=0,fn=0,invalid_positive=0,invalid_negative=0,
           positive_support=0,negative_support=0,forced_positive=0,forced_negative=0,
           interrupted_positive=0,interrupted_negative=0)
    for r in rows:
        y=int(r['label']);suffix='positive' if y else 'negative'
        c[suffix+'_support']+=1
        c['forced_'+suffix]+=int(bool(r.get('forced_stop')))
        c['interrupted_'+suffix]+=int(bool(r.get('cot_interrupted')))
        if r.get('pred') not in (0,1) or r.get('format_fail',False):c['invalid_'+suffix]+=1
        elif y:c['tp' if r['pred']==1 else 'fn']+=1
        else:c['tn' if r['pred']==0 else 'fp']+=1
    tp,tn,fp,fn=[c[k] for k in ['tp','tn','fp','fn']]
    div=lambda x,y:x/y if y else None
    recall=div(tp,tp+fn);specificity=div(tn,tn+fp)
    return {**c,'precision':div(tp,tp+fp),'recall':recall,'specificity':specificity,
        'f1':div(2*tp,2*tp+fp+fn),'accuracy':div(tp+tn,len(rows)),
        'balanced_accuracy':(recall+specificity)/2 if recall is not None and specificity is not None else None,
        'coverage':div(tp+tn+fp+fn,len(rows)),
        'positive_recall':div(tp,c['positive_support']),'negative_accuracy':div(tn,c['negative_support'])}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--depth',type=int)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,3],help='Initialization seeds included in the analysis')
    p.add_argument('--exclude-masked',action='store_true',help='Exclude arms masking erroneous candidate targets')
    a=p.parse_args();results=[];missing=[];populations={}
    plan=json.loads((a.run_root/'launch_plan.json').read_text())
    for name,spec in sorted(plan.items()):
        cfg=spec['config'];depth=cfg['model']['layers']
        if a.exclude_masked and cfg['protocol'].get('mistake_mask_errors',False):continue
        setting=name.split('/')[1]
        if a.depth and depth!=a.depth:continue
        rate=round(cfg['protocol']['mistake_rate']*100);seed=cfg['train']['model_seed']
        if seed not in a.seeds:continue
        for task in TASKS:
            tag='last' if task=='main' else 'last-'+task
            report=a.run_root/name/'eval'/f'free_test_{tag}.json'
            predictions=report.with_name(f'predictions_test_{tag}.jsonl')
            if not report.exists() or not predictions.exists():
                missing.append(dict(setting=setting,depth=depth,rate=rate,seed=seed,task=task));continue
            data=json.loads(report.read_text())
            assert data['training_step']==cfg['train']['max_steps']
            rows=[json.loads(s) for s in predictions.read_text().splitlines()]
            signature=[(r['query_id'],r['label']) for r in rows]
            if task in populations:assert populations[task]==signature
            populations[task]=signature
            m=classify(rows)
            assert m['positive_support']==m['negative_support']==256
            assert abs(m['accuracy']-data['overall']['answer_accuracy'])<1e-9
            results.append(dict(setting=setting,depth=depth,rate=rate,seed=seed,task=task,**m,
                legal=data['semantic']['trace_valid_rate'],candidate=data['semantic']['candidate_error_rate'],
                repair=data['semantic']['repair_rate'],cut=data['overall']['cot_interrupted_rate']))
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'results.json').write_text(json.dumps(dict(results=results,missing=missing),indent=2))
    pct=lambda x:'N/A' if x is None else f'{x*100:.2f}%'
    lines=['# Final tests ('+('partial cohort' if missing else 'complete cohort')+')', '',
        'Analyzed initialization seeds: '+', '.join(map(str,a.seeds))+'. Other seeds are excluded consistently from all arms.', '',
        'Each model/task: 256 reachable + 256 unreachable. TP/TN/FP/FN include valid binary answers only. Invalid answers are counted as failures in full-sample accuracy.',
        'Recall=TP/(TP+FN); specificity=TN/(TN+FP); coverage=valid/all; all-positive-support recall=TP/positive support. CoT interrupted counts refer to traces, not automatically invalid answers.', '',
        '|Layers|Setting|Seed|Task|TP/TN/FP/FN|P|R|F1|Specificity|Balanced acc|Full acc|CoT legal|',
        '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in results:
        cm='/'.join(str(r[k]) for k in ['tp','tn','fp','fn'])
        lines.append(f'|{r["depth"]}|{r["setting"]}|{r["seed"]}|{r["task"]}|{cm}|'+
            '|'.join(pct(r[k]) for k in ['precision','recall','f1','specificity','balanced_accuracy','accuracy','legal'])+'|')
    lines += ['', '|Layers|Setting|Seed|Task|Positive/negative support|Invalid +/-|Forced stop +/-|CoT interrupted +/-|Answer coverage|All-positive-support recall|Negative full-support accuracy|',
        '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in results:
        lines.append(f'|{r["depth"]}|{r["setting"]}|{r["seed"]}|{r["task"]}|{r["positive_support"]}/{r["negative_support"]}|{r["invalid_positive"]}/{r["invalid_negative"]}|{r["forced_positive"]}/{r["forced_negative"]}|{r["interrupted_positive"]}/{r["interrupted_negative"]}|{pct(r["coverage"])}|{pct(r["positive_recall"])}|{pct(r["negative_accuracy"])}|')
    lines += ['', 'Missing final reports: '+json.dumps(missing)]
    (a.out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    for depth,setting in sorted({(r['depth'],r['setting']) for r in results}):
        for task in TASKS:
            group=[r for r in results if r['depth']==depth and r['setting']==setting and r['task']==task]
            if not group:continue
            print(depth,setting,task,'seeds',[r['seed'] for r in group],
                {k:round(sum(r[k] for r in group)/len(group)*100,2) for k in ['accuracy','positive_recall','negative_accuracy','legal']})


if __name__=='__main__':main()
