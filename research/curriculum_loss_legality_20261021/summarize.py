"""Paired legality comparisons on common queries, with no test-based selection."""
from pathlib import Path
from collections import Counter
import csv
import gzip
import hashlib
import json
import numpy as np

ROOT=Path.cwd()
OUT=ROOT/'research/curriculum_loss_legality_20261021'
CASES=['n16','n24','n32','n36','n64','n100','deep','wide','larger']

def metrics(rows):
    n=len(rows)
    errors=Counter(r['first_error']['kind'] for r in rows if r['first_error'])
    local=Counter(k for r in rows for k in {k for e in r['events'] for k in e.get('kinds',[])})
    fractions=[r['first_error_fraction'] for r in rows if r['first_error_fraction'] is not None]
    return {'n':n,'answer_correct':sum(r['correct'] for r in rows),
        'complete_valid':sum(r['complete_valid'] for r in rows),'action_valid':sum(r['action_valid'] for r in rows),
        'prefix_valid':sum(r['prefix_valid'] for r in rows),'stop':sum(r['stop'] for r in rows),
        'forced_stop':sum(r['forced_stop'] for r in rows),
        'legal_prefix_stopped':sum(r['stop'] and r['prefix_valid'] and not r['complete_valid'] for r in rows),
        'median_trace_tokens':float(np.median([r['trace_token_count'] for r in rows])),
        'median_records':float(np.median([r['units'] for r in rows])),
        'correct_answer_invalid':sum(r['correct'] and not r['complete_valid'] for r in rows),
        'annotation_only_invalid':sum(not r['complete_valid'] and r['action_valid'] for r in rows),
        'four_or_more_bad_units':sum(r['bad_unit_count']>=4 for r in rows),
        'median_first_error_fraction':float(np.median(fractions)) if fractions else None,
        'first_error_counts':dict(errors),'local_error_query_counts':dict(local)}

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v) if isinstance(v,dict) else v for k,v in r.items()})

def main():
    data={};meta=[];table=[];paired=[];examples=[]
    for path in sorted((OUT/'models').glob('*/*.json')):
        m=json.loads(path.read_text());e=m['model'];ck=e['checkpoint_label'];lam=e['lambda'];case=m['case']
        checkpoint=Path(e['run'])/'checkpoints'/(e['checkpoint_name']+'.pt')
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==m['checkpoint_sha256']
        with gzip.open(path.with_suffix('.jsonl.gz'),'rt') as f:rr=[json.loads(s) for s in f]
        query=json.loads((OUT/'queries/context'/(case+'.json')).read_text())
        assert [r['query'] for r in rr]==query['ids']
        assert len(rr)==m['n']
        data[ck,lam,case]=rr
        for scope,subset in [('all',rr),('positive',[r for r in rr if r['label']==1]),('negative',[r for r in rr if r['label']==0])]+[
            (f'gap={gap},label={label}',[r for r in rr if r['gap']==gap and r['label']==label])
            for gap,label in sorted({(r['gap'],r['label']) for r in rr})]:
            table.append({'checkpoint':ck,'lambda':lam,'step':m['step'],'case':case,'scope':scope,**metrics(subset)})
        m['summary']=metrics(rr);meta.append(m)
    for ck in ['best','last']:
        for case in CASES+['pooled']:
            if case=='pooled':
                if not all((ck,lam,c) in data for lam in [1,4,16] for c in CASES):continue
                by_lam={lam:[r for c in CASES for r in data[ck,lam,c]] for lam in [1,4,16]}
            elif all((ck,lam,case) in data for lam in [1,4,16]):by_lam={lam:data[ck,lam,case] for lam in [1,4,16]}
            else:continue
            for lam in [4,16]:
                baseline=by_lam[1];candidate=by_lam[lam]
                assert [(r['query'],r['label'],r['n_nodes'],r['gap']) for r in baseline]==[(r['query'],r['label'],r['n_nodes'],r['gap']) for r in candidate]
                for scope,label in [('all',None),('positive',1),('negative',0)]:
                    pairs=[(a,b) for a,b in zip(baseline,candidate) if label is None or a['label']==label]
                    for measure in ['complete_valid','action_valid','correct']:
                        gained=sum(not a[measure] and b[measure] for a,b in pairs)
                        lost=sum(a[measure] and not b[measure] for a,b in pairs)
                        paired.append({'checkpoint':ck,'case':case,'scope':scope,'lambda':lam,'measure':measure,
                            'n':len(pairs),'baseline_success':sum(a[measure] for a,b in pairs),
                            'candidate_success':sum(b[measure] for a,b in pairs),'gained':gained,'lost':lost,
                            'delta_percentage_points':100*(gained-lost)/len(pairs)})
                    if scope=='all' and case in ['n100','larger']:
                        for direction in ['gained','lost']:
                            if direction=='gained':
                                changed=[(a,b) for a,b in pairs if not a['complete_valid'] and b['complete_valid']]
                            else:
                                changed=[(a,b) for a,b in pairs if a['complete_valid'] and not b['complete_valid']]
                            for a,b in changed[:2]:
                                fields=['query','label','gap','correct','complete_valid','action_valid','stop','units','first_error','bad_unit_count']
                                examples.append({'checkpoint':ck,'case':case,'lambda':lam,'direction':direction,
                                    'baseline':{k:a[k] for k in fields},'candidate':{k:b[k] for k in fields}})
    OUT.mkdir(exist_ok=True)
    if table:write_csv(OUT/'legality_by_scale_hop_label.csv',table)
    if paired:write_csv(OUT/'paired_changes.csv',paired)
    verification={'finished_conditions':len(meta),'expected_conditions':54,'all_finished':len(meta)==54,
        'checkpoint_hashes_unchanged':True,'shared_query_ids_verified':True,
        'queries':sum(m['n'] for m in meta),'sampling':'8 per exact layer-gap/label cell; same 20261021 seed as earlier panel',
        'batch':64,'precision':'bf16','max_seq_len':4096,'no_training_or_wandb':True,
        'oracle_source_sha256':hashlib.sha256((ROOT/'__COT_PRIVATE_TEXT_00000__').read_bytes()).hexdigest()}
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    (OUT/'summary.json').write_text(json.dumps(meta,indent=2)+'\n')
    (OUT/'paired_examples.json').write_text(json.dumps(examples,indent=2)+'\n')
    with gzip.open(OUT/'per_query_errors.jsonl.gz','wt') as f:
        for (ck,lam,case),rr in data.items():
            for r in rr:f.write(json.dumps({'checkpoint':ck,'lambda':lam,'case':case,**r})+'\n')
    report(data,meta,paired,verification)
    if verification['all_finished']:
        findings={}
        for ck in ['best','last']:
            findings[ck]={str(l):metrics([r for c in CASES for r in data[ck,l,c]]) for l in [1,4,16]}
        (OUT/'findings.json').write_text(json.dumps(findings,indent=2)+'\n')
    plot(data)
    print(json.dumps(verification))

def report(data,meta,paired,v):
    lines=['__COT_PRIVATE_TEXT_00001__','',
        '__COT_PRIVATE_TEXT_00002__','',
        '__COT_PRIVATE_TEXT_00003__', '',
        '__COT_PRIVATE_TEXT_00004__','',
        '__COT_PRIVATE_TEXT_00005__',
        '__COT_PRIVATE_TEXT_00006__',
        '__COT_PRIVATE_TEXT_00007__',
        '__COT_PRIVATE_TEXT_00008__',
        '__COT_PRIVATE_TEXT_00009__',
        '__COT_PRIVATE_TEXT_00010__','']
    if v['all_finished']:
        last={l:metrics([r for c in CASES for r in data['last',l,c]]) for l in [1,4,16]}
        lines += ['__COT_PRIVATE_TEXT_00011__','',
            '__COT_PRIVATE_TEXT_00012__',
            '|---|---:|---:|---:|']
        for l,s in last.items():
            lines.append('__COT_PRIVATE_TEXT_00013__')
        lines += ['',
            '__COT_PRIVATE_TEXT_00014__', '',
            '__COT_PRIVATE_TEXT_00015__','']
    for ck in ['best','last']:
        lines += ['__COT_PRIVATE_TEXT_00016__','',
            '__COT_PRIVATE_TEXT_00017__','|---|---:|---:|---:|---:|']
        for case in CASES:
            ss=[metrics(data[ck,l,case]) if (ck,l,case) in data else None for l in [1,4,16]]
            cells=['__COT_PRIVATE_TEXT_00018__' if s else '__COT_PRIVATE_TEXT_00019__' for s in ss]
            n=next((s['n'] for s in ss if s),0)
            lines.append(f'| {case} | {n} | '+' | '.join(cells)+' |')
        lines += ['','__COT_PRIVATE_TEXT_00020__','',
            '__COT_PRIVATE_TEXT_00021__',
            '|---|---:|---:|---:|---:|---:|']
        for l in [1,4,16]:
            if (ck,l,'n100') not in data:continue
            rr=data[ck,l,'n100'];s=metrics(rr)
            cells=[]
            for label in [1,0]:
                subset=[r for r in rr if r['label']==label]
                good=sum(r['complete_valid'] for r in subset)
                cells.append('__COT_PRIVATE_TEXT_00022__')
            pos=s['median_first_error_fraction']
            position='__COT_PRIVATE_TEXT_00023__' if pos is not None else '__COT_PRIVATE_TEXT_00024__'
            lines.append(f"| {l} | "+' | '.join(cells)+f" | {s['correct_answer_invalid']}/{s['n']} | {s['stop']}/{s['n']} | {position} |")
        lines += ['','__COT_PRIVATE_TEXT_00025__','',
            '__COT_PRIVATE_TEXT_00026__',
            '|---|---|---:|---:|---:|']
        for p in paired:
            if p['checkpoint']==ck and p['case']=='n100' and p['scope']=='all':
                lines.append(f"| {p['lambda']} vs 1 | {p['measure']} | {p['gained']} | {p['lost']} | {p['delta_percentage_points']:+.2f} |")
        lines += ['','__COT_PRIVATE_TEXT_00027__','']
        for l in [1,4,16]:
            if (ck,l,'n100') not in data:continue
            s=metrics(data[ck,l,'n100'])
            lines.append('__COT_PRIVATE_TEXT_00028__')
    lines += ['','__COT_PRIVATE_TEXT_00029__','']
    for m in meta:
        if m['case']=='n100':lines.append('__COT_PRIVATE_TEXT_00030__')
    lines += ['','__COT_PRIVATE_TEXT_00031__', '',
        '__COT_PRIVATE_TEXT_00032__', '',
        '__COT_PRIVATE_TEXT_00033__','']
    example_path=OUT/'paired_examples.json'
    if example_path.exists():
        ee=json.loads(example_path.read_text())
        for direction in ['gained','lost']:
            match=next((e for e in ee if e['checkpoint']=='last' and e['case']=='n100' and e['lambda']==16 and e['direction']==direction and e['baseline']['label']==1),None)
            if match:
                a,b=match['baseline'],match['candidate']
                lines.append('__COT_PRIVATE_TEXT_00034__')
    lines += ['', '__COT_PRIVATE_TEXT_00035__', '',
        '__COT_PRIVATE_TEXT_00036__','',
        '__COT_PRIVATE_TEXT_00037__',
        '__COT_PRIVATE_TEXT_00038__',
        '__COT_PRIVATE_TEXT_00039__',
        '__COT_PRIVATE_TEXT_00040__',
        '__COT_PRIVATE_TEXT_00041__',
        '__COT_PRIVATE_TEXT_00042__']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def plot(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(16,8),layout='constrained')
    for i,ck in enumerate(['best','last']):
        for j,(scope,label) in enumerate([('all',None),('reachable',1),('unreachable',0)]):
            ax=axes[i,j]
            for lam in [1,4,16]:
                xs=[];ys=[]
                for k,case in enumerate(CASES):
                    if (ck,lam,case) not in data:continue
                    rr=[r for r in data[ck,lam,case] if label is None or r['label']==label]
                    xs.append(k);ys.append(sum(r['complete_valid'] for r in rr)/len(rr))
                ax.plot(xs,ys,'o-',label=f'lambda={lam}')
            ax.set_title(f'{ck}: {scope}');ax.set_ylim(0,1.03)
            ax.set_xticks(range(len(CASES)),CASES,rotation=45);ax.grid(alpha=.2)
            ax.set_ylabel('Complete semantic trace validity');ax.legend()
    fig.savefig(OUT/'legality_comparison.png',dpi=160);plt.close(fig)

if __name__=='__main__':main()
