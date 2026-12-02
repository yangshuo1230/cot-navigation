import itertools
from collections import Counter
from types import SimpleNamespace
import numpy as np
import torch
import importlib.util
from pathlib import Path
import pytest
from cot_navigation.protocols.tokenizer import Tokenizer
from cot_navigation.protocols.dfs import dfs_search
from cot_navigation.protocols.bfs import first_expansion_order
from cot_navigation.protocols.render import render_task,render_steps,truncate_example
from cot_navigation.data.scale_prepared import apply_budget_policy
from cot_navigation.data.dataset import collate_examples
from cot_navigation.data.prepared import PreparedRows
from cot_navigation.protocols.trace_audit import validate_trace
from cot_navigation.protocols.clean_audit import audit_clean_trace
from cot_navigation.evaluation.metrics import MetricAccumulator,classification_counts
from cot_navigation.training.loss import combine_losses
from cot_navigation.training.trainer import Trainer,_reduce_logged
from cot_navigation.evaluation.sampling import stratified_ids

def test_panel_class_balance_with_unequal_distance_support():
    labels=[0]*12+[1]*12
    distances=[1]*12+[1,2,3]*4
    ids=stratified_ids(list(range(24)),['x']*24,distances,labels,16,0)
    assert sum(labels[i] for i in ids)==8 and len(set(ids))==16

def test_prefix_only_loss_has_gradients_and_no_answer_stop_eos_targets():
    tok=Tokenizer(32,enable_stop=True);adj=[[i+1] if i<15 else [] for i in range(16)];nodes=[tok.node_id(i) for i in range(16)]
    row=render_task(tok,'dfs_state',1,[tok.id('<QUERY>'),nodes[0],nodes[15],tok.id('|')],adj,0,15,nodes)
    row=apply_budget_policy(truncate_example(row,tok,128,8),tok,'prefix_only')
    arrays=collate_examples([row],tok.pad)
    assert row.meta['answer_supervised'] is False
    assert arrays['answer_mask'].sum()==0
    assert arrays['trace_mask'].sum()>0
    stop=row.tokens.index(tok.id('<STOP>'))
    assert arrays['trace_mask'][0,stop:].sum()==0
    logits=torch.randn(1,len(row.tokens),len(tok),requires_grad=True)
    parts=combine_losses(logits,torch.tensor(arrays['tokens']),torch.tensor(arrays['answer_mask']),torch.tensor(arrays['trace_mask']),torch.tensor(arrays['walk_mask']),1,0)
    assert parts['total_loss'].item()>0
    parts['total_loss'].backward()
    assert logits.grad[:,:stop-1].abs().sum()>0
    assert logits.grad[:,stop-1:].abs().sum()==0
    logged=_reduce_logged([{**parts,'backward_total':parts['total_loss']}],1,0)
    assert logged['total_loss']>0 and logged['answer_loss']==0

def test_classification_denominators():
    c=classification_counts(Counter(tp=1,tn=1,fp=1,fn=1,invalid_positive=1,invalid_negative=1))
    assert c['recall']==c['specificity']==c['f1']==c['balanced_accuracy']==.5
    assert c['all_positive_support_recall']==c['answer_accuracy']==1/3
    assert c['answer_coverage']==2/3
    z=classification_counts(Counter(tp=2))
    assert z['specificity'] is None and z['balanced_accuracy'] is None

def test_first_error_matches_semantic_validator_exhaustive():
    tok=Tokenizer(4,enable_stop=True);nodes=[tok.node_id(i) for i in range(4)];pairs=list(itertools.combinations(range(4),2))
    for mask in range(64):
        adj=[[] for _ in nodes]
        for i,(u,v) in enumerate(pairs):
            if mask>>i&1:adj[u].append(v)
        mapped={nodes[u]:[nodes[v] for v in vs] for u,vs in enumerate(adj)}
        for s,t in itertools.permutations(range(4),2):
            steps=dfs_search(adj,s,t);label=int(steps[-1].action=='FOUND')
            for protocol,trace in [('dfs_state',render_steps(steps,nodes,tok)),('dfs_nodes',[nodes[x] for x in first_expansion_order(steps)])]:
                for candidate in [trace,trace[:-1],trace+[nodes[0]],[]]:
                    actual=audit_clean_trace(candidate,label,protocol,mapped,nodes[s],nodes[t],tok)
                    assert actual['valid']==validate_trace(candidate,label,protocol,mapped,nodes[s],nodes[t],tok)['valid']
                    if actual['first']:
                        assert 0<=actual['first']['token_index0']<=len(candidate)

def test_node_first_position_and_budget():
    tok=Tokenizer(4,enable_stop=True);n=[tok.node_id(i) for i in range(4)];adj={n[0]:[n[1],n[2]],n[1]:[],n[2]:[],n[3]:[]}
    a=audit_clean_trace([n[0],n[1],n[1]],1,'dfs_nodes',adj,n[0],n[2],tok)
    assert a['first']==dict(kind='repeated_node',token_index0=2,search_step0=2)
    b=audit_clean_trace([n[0],tok.id('<STOP>')],1,'dfs_nodes',adj,n[0],n[2],tok)
    assert b['first']['kind']=='budget_termination'

def test_state_first_wrong_token_before_unfinished_record():
    tok=Tokenizer(4,enable_stop=True);n=[tok.node_id(i) for i in range(4)];adj={n[0]:[n[1]],n[1]:[],n[2]:[],n[3]:[]}
    trace=[n[0],tok.id('|'),n[0],tok.id('|'),n[3]]
    a=audit_clean_trace(trace,1,'dfs_state',adj,n[0],n[1],tok)
    assert a['first']==dict(kind='candidate_mismatch',token_index0=4,search_step0=0)
    b=audit_clean_trace(trace[:-1],1,'dfs_state',adj,n[0],n[1],tok)
    assert b['first']['token_index0']==4 and b['first']['kind']=='unfinished_record'

def test_milestones_survive_periodic_rotation(tmp_path):
    # Invoke save only, without constructing a trainer or doing any optimizer update.
    fake=SimpleNamespace(persist=True,out=tmp_path,completed=40000,
        cfg=SimpleNamespace(train=SimpleNamespace(keep_last=1,evaluate_previous_stage=False,scale_stage_ends=[],save_steps=[40000])),
        _payload=lambda:{'step':fake.completed,'model':{'x':torch.tensor(1)}})
    Trainer._save(fake)
    fake.completed=50000;Trainer._save(fake)
    assert (tmp_path/'checkpoints/milestone_00040000.pt').exists()
    assert not (tmp_path/'checkpoints/step_00040000.pt').exists()

def test_parallel_renderer_matches_frozen_serial_smoke_cache():
    root=Path(__file__).resolve().parents[1];source=root/'studies/n64_clean/prepare.py'
    if not (root/'data/n64_short_v1/smoke_n16_large/manifest.json').exists():pytest.skip('prepared integration fixture absent')
    spec=importlib.util.spec_from_file_location('n64_render_fixture',source);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    store=mod.ContextStore(root/'data/n64_short_v1/smoke_n16_large');tok=Tokenizer(256,enable_stop=True)
    for protocol in ('dfs_state','dfs_nodes'):
        mod._STORE,mod._TOK,mod._PROTOCOL=store,tok,protocol
        cache=next((store.root/'prepared').glob(f'scale_{protocol}_*.npz'))
        with np.load(cache) as old:
            end,tokens,lens,fields,metadata,counts=mod.render_block((0,16))
            assert np.array_equal(tokens,old['tokens'][:old['offsets'][64]])
            assert np.array_equal(lens,np.diff(old['offsets'][:65]))
            assert np.array_equal(fields,old['fields'][:64])
            assert metadata==old['metadata'][:64].tolist()


def test_queue_does_not_use_busy_or_unexplained_occupied_gpu():
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('n64_queue',root/'studies/n64_clean/run_queue.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    free=dict(idle=True,memory_used_mb=0,util=0)
    assert mod.available(free)
    assert not mod.available({**free,'idle':False})
    assert not mod.available({**free,'memory_used_mb':2000})
    assert not mod.available({**free,'util':10})


def test_lr_freezing_uses_all_validation_cells_and_smaller_lr_on_tie(tmp_path,monkeypatch):
    import yaml,json
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('n64_lr',root/'studies/n64_clean/freeze_lr.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    monkeypatch.setattr(mod,'OUT',tmp_path)
    jobs=[]
    for i in range(8):
        out=tmp_path/f'cal{i}';(out/'eval').mkdir(parents=True)
        (out/'eval/free_00060000.json').write_text(json.dumps(dict(step=60000,overall={'n':512},semantic={'joint_rate':.5})))
        (out/'metrics.jsonl').write_text(json.dumps(dict(step=60000,loss=.1))+'\n')
        cfg=tmp_path/f'cal{i}.yaml';cfg.write_text(yaml.safe_dump(dict(output_dir=str(out))))
        jobs.append(dict(name=f'cal{i}',config=str(cfg),lr=.0003 if i%2==0 else .001))
    (tmp_path/'calibration_plan.json').write_text(json.dumps(dict(jobs=jobs,selection='macro_mean',tie_break='smaller_lr')))
    for h in (0,1):(tmp_path/f'calibration_queue_host{h}').mkdir();(tmp_path/f'calibration_queue_host{h}/status.json').write_text(json.dumps(dict(running={},pending=[],failed={})))
    cfg=tmp_path/'formal.yaml';cfg.write_text(yaml.safe_dump(dict(train={'lr':.001,'min_lr':.001},tracking={})))
    (tmp_path/'manifest.json').write_text(json.dumps(dict(jobs=[dict(config=str(cfg),host=0)],hosts=[{},{}])))
    mod.main()
    result=json.loads((tmp_path/'lr_selection.json').read_text())
    assert result['selected_lr']==.0003 and len(result['records'])==8
    assert yaml.safe_load(cfg.read_text())['train']=={'lr':.0003,'min_lr':.0003}


def test_completed_queue_restart_refreshes_stale_status(tmp_path,monkeypatch):
    import json,os,sys
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('n64_queue_restart',root/'studies/n64_clean/run_queue.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    monkeypatch.setattr(mod,'OUT',tmp_path);monkeypatch.setattr(sys,'argv',['run_queue.py','--host','0','--phase','calibration'])
    for name,value in [('authorization',dict(training_authorized=True)),('readiness',dict(ready_for_lr_selection=True)),('manifest',dict(hosts=[dict(hostname=os.uname().nodename)])),('calibration_plan',dict(jobs=[dict(name='finished',config='dummy',steps=60000)]))]:
        (tmp_path/f'{name}.json').write_text(json.dumps(value))
    out=tmp_path/'finished';(out/'eval').mkdir(parents=True);(out/'eval/free_00060000.json').write_text('{}')
    monkeypatch.setattr(mod.scheduler,'load_config',lambda _:SimpleNamespace(output_dir=str(out)))
    monkeypatch.setattr(mod,'completion_ready',lambda _:True)
    queue=tmp_path/'calibration_queue_host0';queue.mkdir();(queue/'status.json').write_text(json.dumps(dict(running={},pending=['finished'],completed=[])))
    mod.main();status=json.loads((queue/'status.json').read_text())
    assert status['completed']==['finished'] and status['pending']==[] and status['running']=={}


def test_cli_numpy_large_page_default_preserves_explicit_override():
    import subprocess,os,sys
    code="import cot_navigation.cli, os; print(os.environ['NUMPY_MADVISE_HUGEPAGE'])"
    env={**os.environ,'CUDA_VISIBLE_DEVICES':''};env.pop('NUMPY_MADVISE_HUGEPAGE',None)
    assert subprocess.check_output([sys.executable,'-c',code],env=env,text=True).strip()=='0'
    env['NUMPY_MADVISE_HUGEPAGE']='1'
    assert subprocess.check_output([sys.executable,'-c',code],env=env,text=True).strip()=='1'


def test_training_cli_isolates_shared_compiler_cache(tmp_path):
    import subprocess,os,sys,json
    code="import sys; sys.argv=['cot-nav','train','--config','unused']; import cot_navigation.cli,os,json; print(json.dumps([os.environ[k] for k in ('TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR')]))"
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','TORCHINDUCTOR_CACHE_DIR':str(tmp_path/'inductor'),'TRITON_CACHE_DIR':str(tmp_path/'triton')}
    a=json.loads(subprocess.check_output([sys.executable,'-c',code],env=env,text=True));b=json.loads(subprocess.check_output([sys.executable,'-c',code],env=env,text=True))
    assert a!=b
    assert Path(a[0]).parent==tmp_path/'inductor/processes'
    assert Path(a[1]).parent==tmp_path/'triton/processes'


def test_queue_adoption_validates_process_and_preserves_live_job(tmp_path,monkeypatch):
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('n64_adopt',root/'studies/n64_clean/run_queue.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    monkeypatch.setattr(mod,'PROC',tmp_path/'proc');p=mod.PROC/'123';p.mkdir(parents=True)
    job=SimpleNamespace(config=tmp_path/'job.yaml')
    (p/'cmdline').write_bytes(b'python\0'+str(job.config).encode()+b'\0');(p/'environ').write_bytes(b'CUDA_VISIBLE_DEVICES=2\0');(p/'status').write_text('State:\tR (running)\n')
    live=mod.AdoptedProcess(123,job,'2');assert live.poll() is None
    with pytest.raises(AssertionError):mod.AdoptedProcess(123,job,'3')
    (p/'cmdline').write_bytes(b'unrelated\0')
    with pytest.raises(AssertionError):mod.AdoptedProcess(123,job,'2')
    monkeypatch.setattr(mod.scheduler,'job_complete',lambda _:False);assert live.poll()==1


def test_compile_failure_recovery_archives_evidence_never_checkpoints(tmp_path,monkeypatch):
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('n64_recovery',root/'studies/n64_clean/run_queue.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    monkeypatch.setattr(mod,'OUT',tmp_path);out=tmp_path/'job';out.mkdir();(out/'train.log').write_text('autotune_cache.py\njson.decoder.JSONDecodeError: Extra data')
    job=SimpleNamespace(output=out,name='job');event=mod.archive_compile_failure(job)
    assert event and Path(event['archive'],'train.log').exists() and not out.exists()
    (out/'checkpoints').mkdir(parents=True);(out/'train.log').write_text('autotune_cache.py JSONDecodeError');(out/'checkpoints/latest.pt').write_text('preserve')
    assert mod.archive_compile_failure(job) is None and (out/'checkpoints/latest.pt').read_text()=='preserve'


def test_completion_requires_final_validation_and_stage_panels(tmp_path,monkeypatch):
    import json
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('n64_completion',root/'studies/n64_clean/run_queue.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    job=SimpleNamespace(output=tmp_path,config='unused',steps=100)
    cfg=SimpleNamespace(train=SimpleNamespace(eval_interval=100,free_eval_interval=100,evaluate_previous_stage=True,scale_stage_ends=[100],scale_roots=['/data/n64']))
    monkeypatch.setattr(mod.scheduler,'load_config',lambda _:cfg);monkeypatch.setattr(mod.scheduler,'job_complete',lambda _:True)
    (tmp_path/'eval').mkdir();assert not mod.completion_ready(job)
    for kind in ('teacher_forced','free'):(tmp_path/f'eval/{kind}_00000100.json').write_text(json.dumps(dict(step=100,overall={'n':512})))
    assert not mod.completion_ready(job)
    (tmp_path/'eval/panel_00000100_n64.json').write_text(json.dumps(dict(step=100,overall={'n':512})))
    assert mod.completion_ready(job)


def test_resume_replays_missing_boundary_panel_even_when_main_report_exists(tmp_path):
    import json
    t=object.__new__(Trainer);t.completed=100;t._resuming=True;t.persist=True;t.out=tmp_path;t.raw=torch.nn.Identity()
    t.cfg=SimpleNamespace(train=SimpleNamespace(max_steps=100,eval_interval=100,free_eval_interval=100,free_gen_samples=512,stage='context',evaluate_previous_stage=True,scale_stage_ends=[100]),evaluation=SimpleNamespace(final_checkpoints=[]))
    t.scale_members=[SimpleNamespace(root='/data/n64')];events=[];t._evaluate=lambda kind:events.append(kind);t._save=lambda:None;t.tracker=SimpleNamespace(finish=lambda:None)
    (tmp_path/'eval').mkdir()
    for kind in ('teacher_forced','free'):(tmp_path/f'eval/{kind}_00000100.json').write_text(json.dumps(dict(step=100)))
    t.fit();assert events==['free']
