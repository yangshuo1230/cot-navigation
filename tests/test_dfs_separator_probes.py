import numpy as np
from cot_navigation.analysis.reachability.dfs_probe.labels import annotate
from cot_navigation.analysis.reachability.dfs_probe.sample import cap_separator_positions
from cot_navigation.analysis.reachability.dfs_probe.train import iter_specs, population, metrics_from_z
from cot_navigation.protocols.tokenizer import Tokenizer

SITES=('bar1','bar2','bar3','semicolon')


def test_empty_candidate_has_four_distinct_boundary_labels_and_pre_action_state():
    tok=Tokenizer(8);a,b=tok.node_id(0),tok.node_id(1)
    bar,semi=tok.id('|'),tok.id(';')
    trace=[a,bar,a,bar,bar,tok.id('<EXHAUST>'),semi,tok.no]
    marks=annotate(trace,0,[[],[]],0,1,tok,[a,b])['positions']
    selected=cap_separator_positions(marks,seed=1,query=0,cap_records=8)['by_field']['separator']
    assert [(m['t'],m['separator_site']) for m in selected]==[(1,0),(3,1),(4,2),(6,3)]
    assert all(m['field']=='separator' and m['true_visited']=={0} for m in selected)
    assert all(m['true_prev_op']=='NONE' for m in selected)
    assert selected[2]['printed_candidates']==set()


def test_push_semicolon_keeps_record_pre_action_labels():
    tok=Tokenizer(8);a,b=tok.node_id(0),tok.node_id(1);bar=tok.id('|')
    trace=[a,bar,a,bar,b,bar,tok.id('<PUSH>'),b,tok.id(';'),a,b,bar]
    marks=annotate(trace,0,[[1],[]],0,1,tok,[a,b])['positions']
    semi=next(m for m in marks if m['separator_site']==3)
    assert semi['true_stack']=={0} and semi['true_top']==0
    assert next(m for m in marks if m['t']==9)['true_stack']=={0,1}


def test_matched_sampling_includes_late_records_and_keeps_semantic_errors():
    marks=[{'record':r,'separator_site':s,'next_token':1,'t':4*r+s,'field_error':True} for r in range(100) for s in range(4)]
    sampled=cap_separator_positions(marks,seed=1,query=0,cap_records=8)['by_field']['separator']
    assert len(sampled)==32
    sets=[{m['record'] for m in sampled if m['separator_site']==s} for s in range(4)]
    assert sets[0]==sets[1]==sets[2]==sets[3] and max(sets[0])>8
    assert all(m['field_error'] for m in sampled)
    marks[-1]['next_token']=None
    assert 99 not in {m['record'] for m in cap_separator_positions(marks,seed=1,query=0,cap_records=100)['by_field']['separator']}


def test_malformed_record_is_not_given_four_matched_sites():
    tok=Tokenizer(8);a,b=tok.node_id(0),tok.node_id(1);bar=tok.id('|')
    trace=[a,bar,a,bar,b,bar,bar,tok.id('<PUSH>'),b,tok.id(';'),tok.yes]
    marks=annotate(trace,0,[[1],[]],0,1,tok,[a,b])['positions']
    assert not cap_separator_positions(marks,seed=1,query=0,cap_records=8)['by_field']['separator']


def test_specs_keep_old_tasks_and_select_one_boundary_per_split():
    assert len(list(iter_specs()))==62
    specs=list(iter_specs(SITES));assert len(specs)==60
    spec=next(s for s in specs if s['name']=='true/bar3/top')
    table={'split':np.array([0,1,2,2,2]),'separator_site':np.array([2,2,1,2,2]),
           'true_top':np.array([1,1,1,1,-2])}
    assert population(table,spec,2,'inside').tolist()==[3]
    assert population(table,spec,2,'all').tolist()==[3]
    assert spec['site']==2 and spec['field'] is None
