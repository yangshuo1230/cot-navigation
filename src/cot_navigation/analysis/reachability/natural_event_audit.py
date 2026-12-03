"""Record-level error/marker census on mixed-label natural DFS trajectories.

Uses public graph replay. Never scores a fictitious global state after an
illegal action. Multiple cancelled retries may share one successful retry.
"""
from collections import Counter

from cot_navigation.analysis.reachability.error_continuation import audit_continuation
from cot_navigation.protocols.correction_replay import replay

SCOPES=('first','after_repaired_history','after_unresolved_history','all')


def analyze(trace,pred,adj,src,dst,tok,*,label,prompt_len,max_seq_len,interrupted=False):
    detail=audit_continuation(trace,adj,src,dst,tok)
    shared=replay(trace,pred,adj,src,dst,tok,label=label,prompt_len=prompt_len,interrupted=interrupted)
    # The public legacy replay normalizes context position by 4096. Correct
    # the derived position for this cohort without changing its error labels.
    if shared['first'] is not None:
        shared['first']['context_fraction']=(prompt_len+shared['first']['token'])/max_seq_len
    records=detail['records'];scopes={s:Counter() for s in SCOPES}
    types={s:Counter() for s in SCOPES};events=[]
    errors_seen=0;persistent=0;pending=[];repair_blocks=0;unmarked_recoveries=0

    def add(scope,key,value=1):
        scopes[scope][key]+=value;scopes['all'][key]+=value

    for i,r in enumerate(records):
        scope='first' if not errors_seen else 'after_repaired_history' if not persistent and not pending else 'after_unresolved_history'
        add(scope,'scored_records')
        event=dict(record=r['record'],start=r['token_start'],end=r['token_end'],bad=r['bad'],
            errors=r['errors'],cancel=r['cancel'],action_legal=r['action_legal'],scope=scope)
        if r['bad']:
            add(scope,'error_records');errors_seen+=1
            for kind in r['errors']:
                types[scope][kind]+=1;types['all'][kind]+=1
            if not r['cancel']:persistent+=1
        if r['cancel']:
            add(scope,'marks');add(scope,'true_marks' if r['bad'] else 'false_marks')
            if r['bad']:
                pending.append((scope,len(events)))
                # Strict immediate repair: the very next record must be good,
                # legal and executed, rather than another cancelled attempt.
                if i+1<len(records):
                    nxt=records[i+1];add(scope,'immediate_observed')
                    if not nxt['bad'] and nxt['action_legal'] and not nxt['cancel']:
                        add(scope,'immediate_repairs');event['immediate_repaired']=True
                else:add(scope,'immediate_censored')
        elif pending:
            success=not r['bad'] and r['action_legal']
            repair_blocks+=int(success)
            for pending_scope,at in pending:
                add(pending_scope,'retry_observed')
                if success:add(pending_scope,'retry_repaired_marks')
                events[at]['retry_repaired']=bool(success)
            pending=[]
        if i and records[i-1]['bad'] and not records[i-1]['cancel'] and not r['bad'] and r['action_legal'] and not r['cancel']:
            unmarked_recoveries+=1
        events.append(event)
    for scope,_ in pending:add(scope,'retry_censored')
    for s in SCOPES:
        c=scopes[s];c['unmarked_errors']=c['error_records']-c['true_marks']
        assert c['unmarked_errors']>=0 and c['true_marks']+c['false_marks']==c['marks']
    raw=trace.count(tok.stoi.get('<MISTAKE>',-999));auditable=scopes['all']['marks']
    assert raw>=auditable
    first=shared['first']
    first_event=next((r for r in events if r['bad']),None)
    return dict(first=first,first_record_error=first_event['errors'] if first_event else None,
        first_detected=shared['first_detected'],first_repaired=shared['first_repaired'],
        trace_valid=shared['trace_valid'],literal_valid=shared['literal_valid'],
        execution_complete=shared['execution_complete'],terminal=shared['terminal'],
        raw_marks=raw,unverifiable_marks=raw-auditable,repair_blocks=repair_blocks,
        unmarked_local_recoveries=unmarked_recoveries,
        whole_repaired=bool(first is not None and shared['trace_valid']),
        whole_repaired_answer_correct=bool(first is not None and shared['answer_and_trace_valid'] and pred==label),
        stopped_on_illegal_action=detail['stopped_on_illegal_action'],
        trailing_partial=detail['trailing_partial'],unscored_suffix_tokens=detail['unscored_suffix_tokens'],
        scopes={s:dict(v) for s,v in scopes.items()},types={s:dict(v) for s,v in types.items()},events=events)
