"""Preselected mixed test cohort; native CoT, no token correction or forced STOP."""
from common import *
cfg,tok,store,model,sha=setup();jobs=[]
for label in [0,1]:
 ids=store.indices('test');ids=ids[store.arrays['label'][ids]==label]
 for j,ix in enumerate(ids[np.linspace(0,len(ids)-1,64,dtype=int)]):jobs.append(dict(index=int(ix),label=label,variant=j%4))
save('plan',dict(sha256=sha,checkpoint=str(a.RUN/'checkpoints/best.pt'),step=185000,jobs=jobs,selection='64 per true label, uniformly index-spaced N100 test queries; fixed before outputs',native='greedy fp32, no repairs, no forced STOP or constrained answer; stop at completed FOUND/EXHAUST record, before final answer',scope='CoT behavior only, no final-answer classification',reference='same test queries, one cached valid random-search variant per query; local legal-next-token audit including stack/visited/candidates/action/argument/boundary',attention='sparse exact QK rows at clean-prefix errors and matched legal rows; source routes are observations, not causal claims'))
rolls=[]
for start in range(0,len(jobs),16):
 batch=jobs[start:start+16];prompts=[]
 for j in batch:row=store.render(j['index'],'dfs_state',tok);prompts.append(row.tokens[:row.prompt_len])
 with torch.inference_mode():out=a.generate(model,prompts,'dfs_state',tok,'fp32',cot_margin=0,record_stop=lambda i,trace:len(trace)>=2 and trace[-2] in [tok.id('<FOUND>'),tok.id('<EXHAUST>')])
 for j,r in zip(batch,out):rolls.append(dict(**j,**r))
 save('native_rollouts',rolls);print(json.dumps(dict(done=len(rolls),budget=sum(r['generation_limit_reached'] for r in rolls),terminal_stopped=sum(r['analysis_stopped'] for r in rolls))),flush=True)
save('GEN_COMPLETE',dict(queries=len(rolls),labels={str(l):sum(r['label']==l for r in rolls) for l in [0,1]},scope='native CoT prefixes, no final answer accuracy'))
