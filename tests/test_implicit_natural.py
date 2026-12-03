"""Implicit errors must preserve actions and visibly recover on a later return."""
from types import SimpleNamespace

import pytest

from cot_navigation.data.reachability.implicit_natural import eligible_events,replace_candidates
from cot_navigation.data.reachability.mistakes import records,audit_reference
from cot_navigation.protocols.render import context_prompt,render_task
from cot_navigation.protocols.tokenizer import Tokenizer
from test_natural_mistakes import event


def fixture(dst=6,adj=None):
    tok=Tokenizer(16,enable_stop=True,enable_mistake=True)
    adj=adj or [[1,2],[3],[4],[5],[5],[],[]]
    nodes=[tok.node_id(i) for i in range(len(adj))]
    prompt=context_prompt(tok,nodes,[(u,v) for u,vs in enumerate(adj) for v in vs],0,dst)
    row=render_task(tok,'dfs_state',int(dst!=6),prompt,adj,0,dst,nodes)
    row.meta.update(index=0,split=0)
    return tok,row,SimpleNamespace(model=SimpleNamespace(max_seq_len=8192))


@pytest.mark.parametrize('dst',[4,6])
@pytest.mark.parametrize('kind',['add','drop'])
def test_action_preserved_error_and_later_revisit_are_clean(dst,kind):
    tok,row,cfg=fixture(dst);recs=records(row,tok);audit_reference(row,recs,tok,fifo=False)
    root=recs[0];pred=root['cands']+[tok.node_id(4)] if kind=='add' else root['cands'][:1]
    events=eligible_events(row,[event(root,pred)],tok);assert len(events)==1
    got=replace_candidates(row,events,tok,cfg);changed=records(got,tok)
    assert len(changed)==len(recs)
    assert all(a['action']==b['action'] and a['stack']==b['stack'] and a['visited']==b['visited']
               for a,b in zip(recs,changed))
    assert changed[0]['cands']==pred
    j=next(i for i,r in enumerate(recs) if r['start']==events[0]['return_start'])
    assert j>1 and changed[j]['cands']==recs[j]['cands']
    if kind=='drop':assert tok.node_id(2) in changed[j]['cands']
    else:assert tok.node_id(4) not in changed[j]['cands']
    assert tok.id('<MISTAKE>') not in got.tokens
    assert got.tokens[got.answer_index:]==row.tokens[row.answer_index:]
    assert all(r['action_start'] in got.trace_indices for r in changed)


def test_reject_changed_first_choice_and_no_return():
    tok,row,_=fixture();r=records(row,tok)[0]
    assert not eligible_events(row,[event(r,[tok.node_id(2)])],tok)
    tok,row,_=fixture(dst=1);r=records(row,tok)[0]
    assert not eligible_events(row,[event(r,r['cands']+[tok.node_id(4)])],tok)


def test_omission_must_still_be_visible_as_corrected_on_return():
    tok,row,_=fixture(adj=[[1,2],[2],[],[],[],[],[]]);r=records(row,tok)[0]
    assert not eligible_events(row,[event(r,r['cands'][:1])],tok)


def test_multiple_splices_restore_clean_tokens_and_do_not_repeat_node_error():
    tok,row,cfg=fixture();recs=records(row,tok)
    proposals=[event(r,r['cands']+[tok.node_id(15)]) for r in recs if r['cands']]
    events=eligible_events(row,proposals,tok);assert len(events)>1
    got=replace_candidates(row,events,tok,cfg)
    recovered=[];cursor=0
    for e in got.meta['natural_events']:
        recovered.extend(got.tokens[cursor:e['candidate_start']]);recovered.extend(e['original_candidates'])
        cursor=e['candidate_end']
    recovered.extend(got.tokens[cursor:]);assert recovered==row.tokens
    changed={r['start']:r for r in records(got,tok)}
    for e in got.meta['natural_events']:
        assert tok.node_id(15) not in changed[e['return_start']]['cands']
