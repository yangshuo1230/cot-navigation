"""First CoT error census on every cached 200k/400k/1M current/retention set.

No inference, no final-answer evaluation. Fast streaming legality checker is
cross-checked against the prior 4096-trajectory original-oracle census.
"""
import sys,json,gzip,hashlib
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified')
sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.config import load_config
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.data.dataset import ContextStore
from cot_navigation.protocols.trace_audit import validate_trace
R=ROOT/'studies/depth_first_errors_20261106'
bindings=json.loads((ROOT/'studies/depth_attention_20261104/models.json').read_text())
inventory=json.loads((R/'step_inventory.json').read_text())
cfg=load_config([Path(bindings[0]['checkpoint']).parents[1]/'resolved_config.yaml'])
tok=Tokenizer.from_config(cfg);bar=tok.id('|');semi=tok.id(';')
stores={}
for path in cfg.train.scale_roots:
 store=ContextStore(ROOT/path);stores[int(store.arrays['node_tokens'].shape[-1]) if 'node_tokens' in store.arrays else int(path.split('_n')[1].split('_')[0])]=store

def replay(prompt,trace,nn,risks=None,label=None):
    adj={v:[] for v in nn}
    for p in range(0,len(prompt)-4,3):adj[prompt[p+1]].append(prompt[p+2])
    stack=[prompt[-3]];visited=stack[:];seen=set(stack);tops=set();record=0;previous='ROOT';stage='stack';j=0;chosen=[];arg=None
    for offset,t in enumerate(trace):
        initial=set(adj[stack[-1]])-seen
        sub='root' if record==0 else 'fresh' if stack[-1] not in tops else 'revisit'
        if stage in ['stack','visited']:
            vals=stack if stage=='stack' else visited
            allowed={vals[j]} if j<len(vals) else {bar};remaining=len(vals)-j
            phase=(stage+'_init_'+previous if stage=='stack' else 'visited_init') if j==0 else stage+'_end' if j==len(vals) else stage+'_continue'
        elif stage=='candidates':
            left=initial-set(chosen);remaining=len(left);allowed=left or {bar}
            phase=('candidate_init_'+sub if left else 'candidate_empty') if not chosen else 'candidate_continue' if left else 'candidate_end'
        elif stage=='action':
            action='FOUND' if stack[-1]==prompt[-2] else 'PUSH' if initial else 'POP' if len(stack)>1 else 'EXHAUST'
            allowed={tok.id('<'+action+'>')};remaining=0;phase='action_'+action
        elif stage=='argument':allowed={chosen[0]};remaining=0;phase='push_argument'
        else:allowed={semi};remaining=0;phase='record_end'
        legal=t in allowed
        if risks is not None:
            keys=[('stage',stage),('phase',phase)]
            if stage=='candidates':keys += [('remaining',str(remaining) if remaining<5 else '5+'),('initial',str(len(initial)) if len(initial)<5 else '5+'),('progress','first' if not chosen else 'continuation'),('position',str((len(prompt)+offset-1)//512))]
            for axis,key in keys:
                for y in ['all',str(label)]:
                    cell=risks[(axis,key,y)];cell['n']+=1;cell['errors']+=not legal
        if not legal:
            kind='wrong_symbol';node=tok.node_lo<=t<tok.node_lo+tok.n_node_tokens
            if stage=='candidates':
                if t==bar:kind='early_stop'
                elif node:
                    kind='duplicate' if t in chosen else 'visited_leak' if t in adj[stack[-1]] and t in seen else 'outside_graph' if t not in nn else 'non_successor' if t not in adj[stack[-1]] else 'other_node'
                    if remaining==0:kind='overrun_'+kind
            elif stage in ['stack','visited']:
                if t==bar:kind='early_stop'
                elif node:kind='repeat' if t in vals[:j] else 'overrun' if j>=len(vals) else 'skip_or_reorder' if t in vals[j+1:] else 'wrong_node'
            names={v:f'N{i+1:02d}' for i,v in enumerate(nn)}
            return dict(q=len(prompt)+offset-1,p=len(prompt)+offset,record=record,stage=stage,phase=phase,kind=kind,actual=t,actual_name=names.get(t,tok.name(t)),expected=sorted(allowed),expected_names=[names.get(v,tok.name(v)) for v in sorted(allowed)],initial_candidates=len(initial),remaining=remaining,printed_candidates=len(chosen),field_progress=j if stage in ['stack','visited'] else len(chosen),depth=len(stack),visited_size=len(visited),sub=previous if stage in ['stack','visited'] else sub),False
        if stage in ['stack','visited']:
            if t==bar:stage='visited' if stage=='stack' else 'candidates';j=0;chosen=[]
            else:j+=1
        elif stage=='candidates':
            if t==bar:stage='action'
            else:chosen.append(t)
        elif stage=='action':stage='argument' if action=='PUSH' else 'semicolon'
        elif stage=='argument':arg=t;stage='semicolon'
        else:
            tops.add(stack[-1]);previous=action;record+=1
            if action=='PUSH':stack=stack+[arg];visited.append(arg);seen.add(arg)
            elif action=='POP':stack=stack[:-1]
            else:return None,True
            stage='stack';j=0;chosen=[];arg=None
    return None,False

def category(e):
    if e is None:return 'no_first_error'
    if e['stage']!='candidates':return e['stage']+'_'+e['kind']
    k=e['kind']
    if k=='early_stop':return 'candidate_early_stop'
    if 'visited_leak' in k:return 'candidate_visited_leak'
    if 'duplicate' in k:return 'candidate_duplicate'
    if 'outside_graph' in k or 'non_successor' in k:return 'candidate_unrelated'
    return 'candidate_other'

def summarize(rows):
    out=[]
    for y in ['all','0','1']:
        rr=[r for r in rows if y=='all' or str(r['label'])==y];ee=[r['first_error'] for r in rr if r['first_error']]
        cc=[e for e in ee if e['stage']=='candidates']
        out.append(dict(label=y,n=len(rr),first_errors=len(ee),complete_clean=sum(r['first_error'] is None and r['complete'] for r in rr),incomplete_clean=sum(r['first_error'] is None and not r['complete'] for r in rr),categories=dict(Counter(category(e) for e in ee)),stage=dict(Counter(e['stage'] for e in ee)),candidate_remaining=dict(Counter(str(e['remaining']) for e in cc)),candidate_initial=dict(Counter(str(e['initial_candidates']) for e in cc)),candidate_first=sum(not e['printed_candidates'] for e in cc),candidate_continuation=sum(bool(e['printed_candidates']) for e in cc),forced_stop=sum(r['forced_stop'] for r in rr)))
    return out

# Validate the new fast checker against the previous original oracle on all 4096
# stored test trajectories, before using it for any additional checkpoint.
prior=json.load(gzip.open(R/'per_query.json.gz','rt'));prior={(r['model'],r['index']):r for r in prior};validated=0
for b in bindings:
    pp=Path(b['checkpoint']).parents[1]/'eval/predictions_test_last.jsonl'
    for line in pp.read_text().splitlines():
        c=json.loads(line);nn=stores[100].node_vocab_ids(c['query_id'],tok);e,complete=replay(c['prompt_tokens'],c['trace_tokens'],nn);old=prior[(b['name'],c['query_id'])]
        assert complete==old['completed_cot']
        if old['first_error'] is None:assert e is None
        else:
            for key in ['q','p','stage','phase','remaining','initial_candidates','printed_candidates','actual','expected','depth','visited_size']:
                assert e[key]==old['first_error'][key],(b['name'],c['query_id'],key,e,old['first_error'])
        validated+=1
print('Validated fast replay on '+str(validated)+' frozen trajectories',flush=True)
summaries=[];detail=[]
for file in inventory:
    path=Path(file['source']);assert hashlib.sha256(path.read_bytes()).hexdigest()==file['source_sha256']
    risk=defaultdict(lambda:Counter(n=0,errors=0));rows=[];nnstore=stores[file['nodes']]
    for line in path.read_text().splitlines():
        c=json.loads(line);nn=nnstore.node_vocab_ids(c['query_id'],tok)
        e,complete=replay(c['prompt_tokens'],c['trace_tokens'],nn,risk,c['label'])
        adj={v:[] for v in nn}
        for p in range(0,len(c['prompt_tokens'])-4,3):adj[c['prompt_tokens'][p+1]].append(c['prompt_tokens'][p+2])
        check=validate_trace(c['trace_tokens'],c['label'],'dfs_state',adj,c['prompt_tokens'][-3],c['prompt_tokens'][-2],tok)
        if check['valid']:assert e is None and complete
        elif complete and e is None:raise AssertionError(('inconsistent validation',file,c['query_id'],check))
        rows.append(dict(index=c['query_id'],label=c['label'],first_error=e,complete=complete,forced_stop=c.get('forced_stop',False)))
    assert len(rows)==file['queries'] and sum(r['label']==1 for r in rows)==file['positive']
    summary=dict(**file,slices=summarize(rows),risks=[dict(axis=a,key=k,label=y,**v) for (a,k,y),v in risk.items()])
    summaries.append(summary);detail.append(dict(**file,rows=rows));print(json.dumps(dict(model=file['model'],step=file['step'],nodes=file['nodes'],errors=summary['slices'][0]['first_errors'],categories=summary['slices'][0]['categories'])),flush=True)
    if len(summaries)%8==0:(R/'steps_progress.json').write_text(json.dumps(dict(done=len(summaries),total=len(inventory))))
with gzip.open(R/'steps_per_query.json.gz','wt') as f:json.dump(detail,f)
(R/'steps_summary.json').write_text(json.dumps(dict(scope='All available original current/retention populations at 200k,400k,1M; CoT first-error census only; no final-answer evaluation',models=bindings,files=summaries),ensure_ascii=False))
matched=[]
for model in [b['name'] for b in bindings]:
    for n in [12,16,24,32]:
        ff=sorted([f for f in detail if f['model']==model and f['nodes']==n],key=lambda f:f['step'])
        if len(ff)<2:continue
        assert len({f['population_sha256'] for f in ff})==1
        for before,after in zip(ff,ff[1:]):
            aa={r['index']:r for r in before['rows']};bb={r['index']:r for r in after['rows']};assert aa.keys()==bb.keys()
            cells=Counter()
            for ix,a in aa.items():
                b=bb[ix];ka=category(a['first_error']) if a['first_error'] else 'clean_complete' if a['complete'] else 'clean_incomplete';kb=category(b['first_error']) if b['first_error'] else 'clean_complete' if b['complete'] else 'clean_incomplete'
                cells[(str(a['label']),ka,kb)]+=1
            matched.append(dict(model=model,nodes=n,before=before['step'],after=after['step'],population_sha256=before['population_sha256'],cells=[dict(label=y,before=a,after=b,n=v) for (y,a,b),v in cells.items()]))
(R/'steps_transitions.json').write_text(json.dumps(matched,indent=2))
(R/'steps_validation.json').write_text(json.dumps(dict(passed=True,files=len(summaries),trajectories=sum(f['queries'] for f in summaries),fast_checker_matches_prior=validated,source_hashes_verified=True,all_valid_traces_pass_stream_check=True,matched_populations_verified=True,matched_transitions=len(matched),no_new_inference=True),indent=2))
