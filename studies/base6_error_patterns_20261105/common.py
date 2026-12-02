import os,sys,json,hashlib,gzip
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified')
sys.path.insert(0,str(ROOT/'studies/dfs_attention_lifecycle_20261030'))
sys.path.insert(0,str(ROOT/'studies/base6_natural_errors_20261105'))
import analyze as a
from analyze_native import oracle,features
os.environ['CUDA_VISIBLE_DEVICES']='0'
import numpy as np,torch
R=ROOT/'studies/base6_error_patterns_20261105'
def save(n,x):(R/(n+'.json')).write_text(json.dumps(x,ensure_ascii=False,allow_nan=False))
def read(p):return json.loads(p.read_text())
def setup(model=True):
 R.mkdir(exist_ok=True);torch.set_num_threads(2);cfg=a.load_config([a.RUN/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);a.TOK=tok;cp=a.RUN/'checkpoints/best.pt';sha=hashlib.sha256(cp.read_bytes()).hexdigest();assert sha=='eda85e4deb717c71166d49b6c3f4f1c760fcd3965ed2e9b07eb33a69887e7613';store=a.ContextStore(ROOT/'data/scale_v1'/a.SETS['n100']);m=None
 if model:
  m=a.build_model(cfg.model,len(tok),tok.pad).eval().cuda();m.requires_grad_(False);m.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model'])
 return cfg,tok,store,m,sha
def classify(e,pred,adj,ids,tok):
 if pred in e['expected']:return 'legal'
 stage=e['stage'];node=tok.node_lo<=pred<tok.node_lo+256;r=e['current'];j=e['field_progress'];bar=pred==tok.id('|')
 if pred in [tok.yes,tok.no]:return 'premature_answer_in_'+stage
 if pred==tok.id('<EOS>'):return 'premature_eos_in_'+stage
 if stage=='candidates':
  if bar:return 'candidate_missing_early_stop'
  if node:
   if pred in r['candidates']:return 'candidate_duplicate'
   if pred in r['visited'] and pred in adj[e['cur']]:return 'candidate_visited_leak'
   if pred not in ids:return 'candidate_outside_graph'
   if pred not in adj[e['cur']]:return 'candidate_non_successor'
   return 'candidate_other_node'
  return 'candidate_symbol'
 if stage in ['stack','visited']:
  vals=r[stage]
  if bar:return stage+'_missing_early_stop'
  if node:
   if pred in vals[:j]:return stage+'_repeat'
   if j>=len(vals):return stage+'_overrun'
   if pred in vals[j+1:]:return stage+'_skip_or_reorder'
   return stage+'_wrong_node'
  return stage+'_symbol'
 if stage=='action':return 'action_'+tok.name(e['expected'][0]).strip('<>')+'_to_'+tok.name(pred).strip('<>')
 if stage=='argument':return 'push_argument_binding'
 if stage=='semicolon':return 'record_boundary'
 return 'out_of_scope_answer'
def environment(store,ix,tok):
 ids=store.node_vocab_ids(ix,tok);adj={ids[i]:[ids[v] for v in nn] for i,nn in enumerate(store.adj(ix))};return ids,adj
def r_candidates(e):return e['current']['candidates']
def compact(e,ix,label,pred,mode,adj,ids,seq,tok):
 return dict(index=ix,label=label,q=e['q'],p=e['p'],record=e['record'],phase=e['phase'],sub=e['sub'],stage=e['stage'],remaining=e['remaining'],progress=e['field_progress'],depth=e['depth'],visited_size=e['visited_size'],degree=len(adj.get(e['cur'],[])),input=seq[e['q']],prediction=pred,reference=e['actual'],expected=e['expected'],legal=pred in e['expected'],error_type=classify(e,pred,adj,ids,tok),mode=mode,current_node=e['cur'],outgoing=adj.get(e['cur'],[]),emitted_candidates=r_candidates(e),expected_stack=e['current']['stack'],expected_visited=e['current']['visited'],prediction_in_visited=pred in e['current']['visited'],prediction_is_outgoing=pred in adj.get(e['cur'],[]))
def local_suffix(seq,P,adj,source,target,tok,first_p):
 records=a.parse(seq,P,tok);rows=[];prior=None
 for ri,r in enumerate(records):
  if not all(tok.node_lo<=v<tok.node_lo+256 for field in ['stack','visited','candidates'] for v in r[field]):continue
  after=first_p is not None and r['start']>first_p;dirty=first_p is not None and r['end']>first_p
  def add(kind,**kw):rows.append(dict(record=ri,q=r['start']-1,type=kind,after_first=after,contains_or_after_first=dirty,**kw))
  if prior is None:wantstack=[source];wantvisited=[source]
  elif prior['action']=='PUSH' and prior['argument'] is not None:wantstack=prior['stack']+[prior['argument']];wantvisited=prior['visited']+[prior['argument']]
  elif prior['action']=='POP':wantstack=prior['stack'][:-1];wantvisited=prior['visited']
  else:wantstack=None;wantvisited=None
  if wantstack is not None and r['stack']!=wantstack:add('stack_local_transition_mismatch')
  if wantvisited is not None and r['visited']!=wantvisited:add('visited_local_transition_mismatch')
  if len(set(r['stack']))<len(r['stack']):add('stack_duplicate_values')
  if len(set(r['visited']))<len(r['visited']):add('visited_duplicate_values')
  if len(set(r['candidates']))<len(r['candidates']):add('candidate_duplicate_values')
  current=r['stack'][-1] if r['stack'] else None;expected=set(adj[current])-set(r['visited']) if current in adj else None
  if expected is not None:
   got=set(r['candidates']);missing=expected-got;extra=got-expected
   if missing:add('candidate_missing_relative_displayed_visited',count=len(missing),nodes=sorted(missing))
   if extra:add('candidate_extra_relative_displayed_visited',count=len(extra),nodes=sorted(extra))
  wantaction='FOUND' if current==target else 'PUSH' if r['candidates'] else 'POP' if len(r['stack'])>1 else 'EXHAUST'
  if r['action']!=wantaction:add('action_inconsistent_with_displayed_fields',expected=wantaction,actual=r['action'])
  if r['action']=='PUSH' and (not r['candidates'] or r['argument']!=r['candidates'][0]):add('push_argument_inconsistent_with_displayed_candidates')
  prior=r
 return dict(completed_records=len(records),unparsed_semicolon_records=sum(t==tok.id(';') for t in seq[P:])-len(records),events=rows)
