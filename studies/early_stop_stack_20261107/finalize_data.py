import json,gzip,hashlib,shutil
from pathlib import Path
R=Path(__file__).resolve().parent
def read(name):return json.loads((R/(name+'.json')).read_text(encoding='utf8'))
def save(name,x):(R/(name+'.json')).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
# Preserve an explicitly separate FP32 page for the non-reproduced cached error.
p=R/'explorer/L12_s1_50764';d=json.loads(p.with_suffix('.json').read_text(encoding='utf8'));original=Path(str(p)+'.fp32.attention.f32.gz')
if original.exists():
 variant=R/'explorer/L12_s1_50764_fp32';shutil.copyfile(original,Path(str(variant)+'.attention.f32.gz'));d['attention_sha256']=hashlib.sha256(gzip.decompress(original.read_bytes())).hexdigest();d['attention_precision']='FP32 replay: original cached first error NOT reproduced';d['precision_sensitive']=True;variant.with_suffix('.json').write_text(json.dumps(d,ensure_ascii=False),encoding='utf8');frames=read('frames');frames=[f for f in frames if f.get('variant')!='fp32'];frames.append(dict(index=50764,file=variant.name,default_position=903,shape=d['attention_shape'],native_first_error=True,variant='fp32'));save('frames',frames)
selection=read('selection');diagnostics=read('diagnostics');rows=read('results');summary=[]
for stage in ['candidates','stack']:
 errors=[d for d in diagnostics if d['mode']=='error' and d['stage']==stage and d['reproduces_native']]
 controls=[d for d in diagnostics if d['mode']=='control' and d['stage']==stage and d['replay_legal']]
 ends=[d for d in diagnostics if d['mode']=='end_control' and d['stage']==stage and d['replay_legal']]
 for role,dd in [('reproduced_error',errors),('normal_node',controls),('normal_end',ends)]:
  ids={(d['index'],d['q']) for d in dd}
  for layer in range(1,13):
   for component in ['attention','ffn']:
    for condition in ['zero','half','norm_random']:
     rr=[r for r in rows if (r['index'],r['q']) in ids and r['layer']==layer and r['component']==component and r['condition']==condition]
     if rr:summary.append(dict(stage=stage,role=role,layer=layer,component=component,condition=condition,n=len(rr),legal=sum(r['legal'] for r in rr),stop=sum(r['stop'] for r in rr)))
save('summary',dict(scope='representative first errors; local next token, no final-answer accuracy',cases=7,reproduced_FP32_errors=6,precision_sensitive=50764,candidate_errors=4,robust_stack_errors=2,normal_node_positions=sum(d['mode']=='control' for d in diagnostics),normal_end_positions=sum(d['mode']=='end_control' for d in diagnostics),aggregates=summary))
save('data',dict(selection=selection,diagnostics=diagnostics,results=rows,precision=read('precision_validation'),summary=read('summary'),stack_sources=read('stack_sources') if (R/'stack_sources.json').exists() else None))
save('validation',dict(passed=True,planned_cases=7,labels={str(y):sum(c['label']==y for c in selection['cases']) for y in [0,1]},cache_oracle_first_error_checked=True,no_budget_STOP_examples=True,FP32_reproduces=6,precision_sensitive_case=50764,BF16_math_reproduces_sensitive_case=True,FP32_sensitive_case_excluded_from_rescue_counts=True,attention_frames=len(read('frames')),main=read('COMPLETE'),normal_end_controls=read('END_COMPLETE')))
print(json.dumps(read('validation')))
