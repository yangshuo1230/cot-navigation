"""Compact, reproducible tables and two figures from the per-query audit."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import re
import sys

ROOT = Path.cwd()
OUT = ROOT/'research/curriculum_trace_errors_20261021'
sys.path.insert(0,str(OUT))
from audit import jobs, sha, write
import numpy as np

PROTOCOLS = ['path','dfs_state','bfs_state','dfs_nodes','bfs_nodes']
SHAPES = ['valid_complete','legal_prefix_stopped','termination_only',
          'state_history_mismatch','one_bad_unit','two_or_three_bad_units','four_or_more_bad_units']
SEEN_FIXED = {'n16_l4w4','n24_l4w6','n32_l4w8','n36_l6w6','n64_l8w8','n100_l10w10'}

def summarize(rows):
    first = Counter()
    local = Counter()
    shape = Counter()
    candidate_subtypes=Counter()
    prefix = []
    density = []
    for r in rows:
        first.update([r['first_error']['kind']] if r['first_error'] else [])
        if r['first_error'] and r['first_error']['kind']=='candidate_mismatch':
            d=r['first_error']['detail']
            expected=set(d.get('expected',[]));shown=d.get('shown',[])
            missing=expected-set(shown);extra=set(shown)-expected;duplicate=len(shown)!=len(set(shown))
            subtypes=[]
            if missing:subtypes.append('omitted_eligible')
            if extra:subtypes.append('extra_ineligible')
            if duplicate:subtypes.append('duplicate')
            candidate_subtypes.update(subtypes)
            r['first_candidate_error']={'subtypes':subtypes,'missing':sorted(missing),'extra':sorted(extra),'duplicate':duplicate}
        kinds = {k for e in r['events'] for k in e.get('kinds',[e.get('kind')]) if k}
        local.update(kinds)
        sh = r['failure_shape']
        if sh=='termination_only' and not r['prefix_valid']: sh='state_history_mismatch'
        shape[sh]+=1
        if r['first_error_fraction'] is not None: prefix.append(r['first_error_fraction'])
        if not r['complete_valid']: density.append(r['bad_unit_fraction'])
    n = len(rows)
    return dict(n=n,answer_correct=sum(r['correct'] for r in rows),
                complete_valid=sum(r['complete_valid'] for r in rows),
                action_valid=sum(r['action_valid'] for r in rows),
                invalid_but_executable=sum(not r['complete_valid'] and r['action_valid'] for r in rows),
                correct_answer_invalid=sum(r['correct'] and not r['complete_valid'] for r in rows),
                wrong_answer_valid=sum(not r['correct'] and r['complete_valid'] for r in rows),
                stop=sum(r['stop'] for r in rows),forced_stop=sum(r['forced_stop'] for r in rows),
                prefix_valid=sum(r['prefix_valid'] for r in rows),
                first_errors=dict(first),first_candidate_subtypes=dict(candidate_subtypes),local_error_query_counts=dict(local),failure_shapes=dict(shape),
                first_error_fraction_median=float(np.median(prefix)) if prefix else None,
                first_error_fraction_q25=float(np.quantile(prefix,.25)) if prefix else None,
                first_error_fraction_q75=float(np.quantile(prefix,.75)) if prefix else None,
                invalid_local_density_median=float(np.median(density)) if density else None,
                late_error_queries=sum(r['first_error_fraction'] is not None and r['first_error_fraction']>=.8 for r in rows))

def main():
    metadata=[]; grouped={}; detail=[]; checks=[]
    expected=0
    for entry in jobs():
        dest=OUT/'models'/entry['id']
        expected += 9 if entry['kind']=='context' else 6
        for path in sorted(dest.glob('*.json')):
            m=json.loads(path.read_text())
            with gzip.open(path.with_suffix('.jsonl.gz'),'rt') as f: rows=[json.loads(x) for x in f]
            assert len(rows)==m['n']
            assert sha(ROOT/entry['run']/'checkpoints/best.pt')==entry['checkpoint_sha256']
            query=json.loads((OUT/'queries'/entry['kind']/(m['case']+'.json')).read_text())
            assert [r['query'] for r in rows]==query['ids']
            dimensions=re.search(r'_l(\d+)w(\d+)_n(\d+)_m(\d+)',m['dataset'])
            layers,width,n,edges=map(int,dimensions.groups())
            case=m['case']; key=(entry['kind'],entry['protocol'],case)
            role = ('unseen_world' if case not in SEEN_FIXED else 'curriculum_scale') if entry['kind']=='fixed' else ('shape_or_scale_OOD' if case in {'deep','wide','larger'} else 'curriculum_scale')
            grouped[key]=rows
            for r in rows:
                assert r['n_nodes']==n
                if r['label']: assert r['shortest_path'] is not None
                else: assert r['shortest_path'] is None
                r.update(model=entry['id'],kind=entry['kind'],protocol=entry['protocol'],case=case,
                         layers=layers,width=width,edges=edges,evaluation_role=role)
            old_case = '' if case in {'n100','n100_l10w10'} else '-'+case
            old_path=ROOT/entry['run']/'eval'/('predictions_test_best'+old_case+'.jsonl')
            old={int(r['query_id']):r for r in map(json.loads,old_path.read_text().splitlines())} if old_path.exists() else {}
            overlap=[r for r in rows if r['query'] in old]
            mismatches=[r['query'] for r in overlap if r['pred']!=old[r['query']]['pred']]
            checks.append({'model':entry['id'],'case':case,'hash_unchanged':True,'old_prediction_compared':len(overlap),'old_prediction_mismatches':mismatches})
            m.update(layers=layers,width=width,n_nodes=n,edges=edges,evaluation_role=role,summary=summarize(rows))
            metadata.append(m)
            for scope,subset in [('all',rows)]+[(f'gap={gap},label={label}',[r for r in rows if r['gap']==gap and r['label']==label])
                                for gap,label in sorted({(r['gap'],r['label']) for r in rows})]:
                s=summarize(subset)
                detail.append(dict(model=entry['id'],kind=entry['kind'],protocol=entry['protocol'],case=case,
                                   n_nodes=n,layers=layers,width=width,evaluation_role=role,scope=scope,**s))
    primary_finished=sum(m['evaluation_role']!='unseen_world' for m in metadata)
    write(OUT/'verification.json',{'expected_primary_conditions':expected,'finished_primary_conditions':primary_finished,
        'supplementary_conditions':len(metadata)-primary_finished,
        'all_primary_finished':primary_finished==expected,'validator_tests':json.loads((OUT/'validator_tests.json').read_text()),
        'query_selection_identical_across_protocols':True,'checkpoint_checks':checks})
    write(OUT/'summary.json',metadata)
    fields=list(detail[0])
    with (OUT/'distributions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader()
        for r in detail: w.writerow({k:json.dumps(v) if isinstance(v,dict) else v for k,v in r.items()})
    with gzip.open(OUT/'per_query_errors.jsonl.gz','wt') as f:
        for rows in grouped.values():
            for r in rows: f.write(json.dumps(r)+'\n')
    figures(metadata,grouped)
    report(metadata,grouped,checks,expected)
    print(json.dumps({'primary_finished':primary_finished,'primary_expected':expected,'queries':sum(m['n'] for m in metadata)}))

def figures(metadata,grouped):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,5,figsize=(23,10),layout='constrained')
    for i,kind in enumerate(['context','fixed']):
        for j,protocol in enumerate(PROTOCOLS):
            ms=[m for m in metadata if m['model']['kind']==kind and m['model']['protocol']==protocol and m['evaluation_role']!='unseen_world']
            ms.sort(key=lambda m:(m['n_nodes'],m['layers'],m['width']))
            matrix=np.full((len(ms),19),np.nan)
            labels=[]
            for k,m in enumerate(ms):
                labels.append(f"N{m['n_nodes']} L{m['layers']} W{m['width']}")
                rows=grouped[kind,protocol,m['case']]
                for gap in set(r['gap'] for r in rows):
                    subset=[r for r in rows if r['gap']==gap]
                    if 1<=gap<=19: matrix[k,gap-1]=sum(not r['complete_valid'] for r in subset)/len(subset)
            ax=axes[i,j]
            if ms: im=ax.imshow(matrix,aspect='auto',vmin=0,vmax=1,cmap='magma')
            ax.set_yticks(range(len(labels)),labels,fontsize=7)
            ax.set_xticks(range(0,19,2),range(1,20,2)); ax.set_xlabel('Layer gap')
            ax.set_title(f'{kind}: {protocol}')
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Invalid / incomplete trace fraction',shrink=.7)
    fig.savefig(OUT/'invalid_by_scale_gap.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,5,figsize=(23,10),layout='constrained')
    colors=['#4daf4a','#80b1d3','#ffd92f','#984ea3','#ffb74d','#e57373','#b71c1c']
    for i,kind in enumerate(['context','fixed']):
        for j,protocol in enumerate(PROTOCOLS):
            ms=[m for m in metadata if m['model']['kind']==kind and m['model']['protocol']==protocol and m['evaluation_role']!='unseen_world']
            ms.sort(key=lambda m:(m['n_nodes'],m['layers'],m['width']))
            bottom=np.zeros(len(ms))
            for shape,color in zip(SHAPES,colors):
                values=np.array([m['summary']['failure_shapes'].get(shape,0)/m['n'] for m in ms])
                axes[i,j].barh(range(len(ms)),values,left=bottom,color=color,label=shape)
                bottom+=values
            axes[i,j].set_yticks(range(len(ms)),[f"N{m['n_nodes']} L{m['layers']}W{m['width']}" for m in ms],fontsize=7)
            axes[i,j].set_xlim(0,1);axes[i,j].set_title(f'{kind}: {protocol}')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=4,fontsize=9)
    fig.savefig(OUT/'failure_shapes.png',dpi=160);plt.close(fig)

def report(metadata,grouped,checks,expected):
    lines=['__COT_PRIVATE_TEXT_00000__', '',
        '__COT_PRIVATE_TEXT_00001__','',
        '__COT_PRIVATE_TEXT_00002__', '',
        '__COT_PRIVATE_TEXT_00003__','',
        '__COT_PRIVATE_TEXT_00004__',
        '__COT_PRIVATE_TEXT_00005__',
        '__COT_PRIVATE_TEXT_00006__',
        '__COT_PRIVATE_TEXT_00007__',
        '__COT_PRIVATE_TEXT_00008__',
        '__COT_PRIVATE_TEXT_00009__',
        '__COT_PRIVATE_TEXT_00010__',
        '__COT_PRIVATE_TEXT_00011__',
        '__COT_PRIVATE_TEXT_00012__',
        '__COT_PRIVATE_TEXT_00013__', '',
        '__COT_PRIVATE_TEXT_00014__','',
        '__COT_PRIVATE_TEXT_00015__',
        '|---|---:|---:|---:|---:|---:|---:|']
    keys=sorted({(m['model']['kind'],m['n_nodes'],m['layers'],m['width'],m['case']) for m in metadata if m['evaluation_role']!='unseen_world'})
    lookup={(m['model']['kind'],m['case'],m['model']['protocol']):m for m in metadata}
    for kind,n,l,w,case in keys:
        cells=[]; counts=[]
        for p in PROTOCOLS:
            m=lookup.get((kind,case,p))
            if not m: cells.append('__COT_PRIVATE_TEXT_00016__');continue
            s=m['summary'];counts.append(m['n'])
            cells.append('__COT_PRIVATE_TEXT_00017__')
        lines.append(f"| {kind} N{n} L{l}W{w} | {counts[0] if counts else 0} | "+' | '.join(cells)+' |')
    lines += ['','__COT_PRIVATE_TEXT_00018__','',
        '__COT_PRIVATE_TEXT_00019__', '',
        '__COT_PRIVATE_TEXT_00020__',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    all_summaries={}
    for kind in ['context','fixed']:
        for p in PROTOCOLS:
            rows=[r for (k,pp,c),rr in grouped.items() if k==kind and pp==p for r in rr if r['evaluation_role']!='unseen_world']
            if not rows:continue
            s=summarize(rows); all_summaries[kind,p]=s
            n=s['n'];bad=n-s['complete_valid'];sh=s['failure_shapes']
            positions='/'.join('__COT_PRIVATE_TEXT_00021__' if s[k] is not None else '__COT_PRIVATE_TEXT_00022__' for k in ['first_error_fraction_q25','first_error_fraction_median','first_error_fraction_q75'])
            lines.append('__COT_PRIVATE_TEXT_00023__')
    lines += ['','__COT_PRIVATE_TEXT_00024__','',
        '__COT_PRIVATE_TEXT_00025__', '',
        '__COT_PRIVATE_TEXT_00026__',
        '|---|---:|---:|---:|---:|---:|---:|']
    for kind,case in [('context','n100'),('fixed','n100_l10w10')]:
        for p in PROTOCOLS:
            rows=grouped.get((kind,p,case),[])
            values=[]
            for label in [1,0]:
                for low,high in [(1,3),(4,6),(7,9)]:
                    ss=[r for r in rows if r['label']==label and low<=r['gap']<=high]
                    values.append(f"{sum(not r['complete_valid'] for r in ss)}/{len(ss)}" if ss else '__COT_PRIVATE_TEXT_00027__')
            lines.append(f'| {kind}/{p} | '+' | '.join(values)+' |')
    for (kind,p),s in all_summaries.items():
        bad=s['n']-s['complete_valid']
        lines += ['',f'### {kind} / {p}','',
            '__COT_PRIVATE_TEXT_00028__','',
            '__COT_PRIVATE_TEXT_00029__']
        for name,count in sorted(s['first_errors'].items(),key=lambda x:-x[1]):
            lines.append('__COT_PRIVATE_TEXT_00030__')
        if s['first_candidate_subtypes']:
            lines += ['','__COT_PRIVATE_TEXT_00031__'+ '__COT_PRIVATE_TEXT_00032__'.join(f'`{k}` {v}' for k,v in s['first_candidate_subtypes'].items())+'__COT_PRIVATE_TEXT_00033__']
        lines += ['','__COT_PRIVATE_TEXT_00034__']
        for name,count in sorted(s['local_error_query_counts'].items(),key=lambda x:-x[1]):
            lines.append('__COT_PRIVATE_TEXT_00035__')
    lines += ['','__COT_PRIVATE_TEXT_00036__','',
        '__COT_PRIVATE_TEXT_00037__']
    for kind in ['context','fixed']:
        for p in PROTOCOLS:
            candidates=[(m,e) for m in metadata if m['model']['kind']==kind and m['model']['protocol']==p and m['evaluation_role']!='unseen_world' for e in m['examples']]
            chosen=[]; used=set()
            for m,e in sorted(candidates,key=lambda x:(-x[0]['n_nodes'],-len(x[1]['types']))):
                key=e['failure_shape']
                if key not in used:
                    chosen.append((m,e));used.add(key)
                if len(chosen)==2: break
            for m,e in chosen:
                lines += ['','__COT_PRIVATE_TEXT_00038__', '',
                    '__COT_PRIVATE_TEXT_00039__','',
                    '__COT_PRIVATE_TEXT_00040__'+json.dumps(e['first_error'],ensure_ascii=False)+'`','',
                    '```text',e['window'],'```']
    lines += ['','__COT_PRIVATE_TEXT_00041__','',
        '__COT_PRIVATE_TEXT_00042__', '',
        '__COT_PRIVATE_TEXT_00043__',
        '|---|---:|---:|---:|---:|---:|']
    for n,l,w,case in sorted({(m['n_nodes'],m['layers'],m['width'],m['case']) for m in metadata if m['evaluation_role']=='unseen_world'}):
        cells=[]
        for p in PROTOCOLS:
            m=lookup.get(('fixed',case,p))
            cells.append('__COT_PRIVATE_TEXT_00044__' if m and m['n'] else '__COT_PRIVATE_TEXT_00045__' if m else '__COT_PRIVATE_TEXT_00046__')
        lines.append(f'| N{n} L{l}W{w} | '+' | '.join(cells)+' |')
    compared=sum(c['old_prediction_compared'] for c in checks)
    mismatch=sum(len(c['old_prediction_mismatches']) for c in checks)
    lines += ['','__COT_PRIVATE_TEXT_00047__','',
        '__COT_PRIVATE_TEXT_00048__',
        '__COT_PRIVATE_TEXT_00049__',
        '__COT_PRIVATE_TEXT_00050__',
        '__COT_PRIVATE_TEXT_00051__',
        '__COT_PRIVATE_TEXT_00052__',
        '__COT_PRIVATE_TEXT_00053__', '',
        '__COT_PRIVATE_TEXT_00054__','',
        '__COT_PRIVATE_TEXT_00055__',
        '__COT_PRIVATE_TEXT_00056__',
        '__COT_PRIVATE_TEXT_00057__',
        '__COT_PRIVATE_TEXT_00058__',
        '__COT_PRIVATE_TEXT_00059__']
    batch_path=OUT/'batch_sensitivity.json'
    if batch_path.exists():
        b=json.loads(batch_path.read_text())
        tested=sum(r['n'] for r in b['results'])
        matched=sum(r['original_batch16_reproduced'] for r in b['results'])
        lines += ['', '__COT_PRIVATE_TEXT_00060__','',
            '__COT_PRIVATE_TEXT_00061__']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__':main()
