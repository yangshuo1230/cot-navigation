from collections import Counter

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
