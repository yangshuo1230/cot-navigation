"""Attach visible source context to already measured sparse attention rows."""
from common import *
from cot_navigation.data.scale_prepared import identity,cache_path
cfg,tok,store,_,sha=setup(False);Z=np.load(cache_path(store,identity(store,cfg,tok)));T=Z['tokens'];off=Z['offsets'];qo=Z['query_offsets'];fields=Z['fields'];jobs={j['index']:j for j in read(R/'plan.json')['jobs']};native={r['index']:r for r in read(R/'native_rollouts.json')};data=json.load(gzip.open(R/'diagnostics.json.gz','rt'));count=0
for d in data:
 ix=d['index'];q=d['q']
 if d['mode']=='native':seq=native[ix]['tokens'];P=native[ix]['prompt_len']
 else:ri=int(qo[ix]+jobs[ix]['variant']);seq=T[off[ri]:off[ri+1]].tolist();P=int(fields[ri,0])
 recs=a.parse(seq[:q+1],P,tok);d['source_records']={}
 for layer in d['top']:
  for key in layer:
   p=key['p'];lo=max(0,p-4);hi=min(q+1,p+5);assert hi<=q+1;key['context_start']=lo;key['context']=seq[lo:hi];ri=key['record']
   if 0<=ri<len(recs):
    r=recs[ri];assert r['end']<=q+1;d['source_records'][str(ri)]=dict(start=r['start'],end=r['end'],stack=r['stack'],visited=r['visited'],candidates=r['candidates'],action=r['action'],argument=r['argument'])
   count+=1
with gzip.open(R/'diagnostics.json.gz','wt') as f:json.dump(data,f)
save('token_names',{str(i):tok.name(i) for i in range(len(tok))});save('context_validation',dict(passed=True,examples=len(data),source_contexts=count,all_source_contexts_at_or_before_receiver=True));print('Enriched',len(data),count)
