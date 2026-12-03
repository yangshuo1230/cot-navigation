from cot_navigation.analysis.reachability.natural_event_audit import analyze
from cot_navigation.protocols.tokenizer import Tokenizer


def test_repair_then_second_error_is_a_separate_history_scope():
    tok=Tokenizer(8,enable_mistake=True,enable_stop=True)
    a,b,c,d=[tok.node_id(i) for i in range(4)]
    bar,semi=tok.id('|'),tok.id(';');mistake=tok.id('<MISTAKE>')
    rec=lambda s,v,cs,op:s+[bar]+v+[bar]+cs+[bar]+op+[semi]
    bad=rec([a],[a],[c],[mistake])
    good=rec([a],[a],[b],[tok.id('<PUSH>'),b])
    bad2=rec([a,b],[a,b],[a],[mistake])
    found=rec([a,b],[a,b],[],[tok.id('<FOUND>')])
    trace=bad+good+bad2+found
    x=analyze(trace,1,{a:[b],b:[],c:[],d:[]},a,b,tok,label=1,prompt_len=10,max_seq_len=8192)
    assert x['scopes']['first']['error_records']==1
    assert x['scopes']['after_repaired_history']['error_records']==1
    assert x['scopes']['all']['true_marks']==2
    assert x['scopes']['all']['retry_repaired_marks']==2
    assert x['scopes']['all']['immediate_repairs']==2
    assert x['repair_blocks']==2 and x['whole_repaired']
    assert x['first']['context_fraction']==(10+x['first']['token'])/8192


def test_repeated_retries_one_block_and_censored_mark():
    tok=Tokenizer(8,enable_mistake=True,enable_stop=True)
    a,b,c=[tok.node_id(i) for i in range(3)]
    bar,semi=tok.id('|'),tok.id(';');m=tok.id('<MISTAKE>')
    bad=[a,bar,a,bar,c,bar,m,semi]
    good=[a,bar,a,bar,b,bar,tok.id('<PUSH>'),b,semi]
    x=analyze(bad+bad+good,1,{a:[b],b:[],c:[]},a,b,tok,label=1,prompt_len=0,max_seq_len=8192)
    assert x['scopes']['all']['true_marks']==2
    assert x['scopes']['all']['immediate_repairs']==1
    assert x['scopes']['all']['retry_repaired_marks']==2 and x['repair_blocks']==1
    assert x['scopes']['after_unresolved_history']['error_records']==1
    tail=analyze(bad,0,{a:[b],b:[],c:[]},a,b,tok,label=1,prompt_len=0,max_seq_len=8192)
    assert tail['scopes']['all']['retry_censored']==1
    assert not tail['whole_repaired']


def test_illegal_suffix_markers_are_unverifiable_not_false_positives():
    tok=Tokenizer(8,enable_mistake=True,enable_stop=True)
    a,b,c=[tok.node_id(i) for i in range(3)]
    bar,semi=tok.id('|'),tok.id(';');m=tok.id('<MISTAKE>')
    illegal=[a,bar,a,bar,b,bar,tok.id('<PUSH>'),c,semi]
    suffix=[a,bar,a,bar,b,bar,m,semi]
    x=analyze(illegal+suffix,0,{a:[b],b:[],c:[]},a,b,tok,label=1,prompt_len=0,max_seq_len=8192)
    assert x['raw_marks']==1 and x['unverifiable_marks']==1
    assert x['scopes']['all'].get('false_marks',0)==0
    assert x['scopes']['all']['unmarked_errors']==1


def test_clean_false_mark_and_unmarked_field_error_are_not_repaired_history():
    tok=Tokenizer(8,enable_mistake=True,enable_stop=True)
    a,b,c=[tok.node_id(i) for i in range(3)]
    bar,semi=tok.id('|'),tok.id(';');m=tok.id('<MISTAKE>')
    false=[a,bar,a,bar,b,bar,m,semi]
    # Wrong printed visited, but PUSH B is executable. The bad printed record
    # was never cancelled; a later good field does not erase it from the CoT.
    unmarked=[a,bar,c,bar,b,bar,tok.id('<PUSH>'),b,semi]
    later_bad=[a,b,bar,a,b,bar,a,bar,m,semi]
    found=[a,b,bar,a,b,bar,bar,tok.id('<FOUND>'),semi]
    x=analyze(false+unmarked+later_bad+found,1,{a:[b],b:[],c:[]},a,b,tok,label=1,prompt_len=0,max_seq_len=8192)
    assert x['scopes']['first']['false_marks']==1
    assert x['scopes']['all']['true_marks']==1 and x['scopes']['all']['unmarked_errors']==1
    assert x['scopes']['after_unresolved_history']['error_records']==1
    assert x['scopes']['after_repaired_history'].get('error_records',0)==0
    assert not x['whole_repaired']
