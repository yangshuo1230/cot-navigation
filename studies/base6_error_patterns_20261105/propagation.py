"""Separate faithful copying of invalid PUSH state from field-copy mismatch."""
from common import *
cfg,tok,store,_,sha=setup(False);rolls=read(R/'native_rollouts.json');audits=read(R/'audits.json');out=[]
for case in rolls:
 ix=case['index'];seq=case['tokens'];P=case['prompt_len'];ids,adj=environment(store,ix,tok);recs=a.parse(seq,P,tok);prior=None;events=[];first=next(t for t in audits if t['index']==ix and t['mode']=='native')['first_error'];fp=first['p'] if first else None
 for ri,r in enumerate(recs):
  if prior is not None:
   ps=prior['stack'];pv=prior['visited'];arg=prior['argument'];push=prior['action']=='PUSH';known=push and arg is not None and ps
   wantstack=ps+[arg] if known else ps[:-1] if prior['action']=='POP' else None;wantvisited=pv+[arg] if known else pv if prior['action']=='POP' else None;stacksame=wantstack is not None and r['stack']==wantstack;visitedsame=wantvisited is not None and r['visited']==wantvisited;invalid_push=bool(known and (arg not in adj.get(ps[-1],[]) or arg in pv));duplicate=len(set(r['visited']))<len(r['visited']);previousduplicate=len(set(pv))<len(pv)
   events.append(dict(record=ri,start=r['start'],after_first=fp is not None and r['start']>fp,invalid_previous_push=invalid_push,stack_faithful=stacksame,visited_faithful=visitedsame,both_faithful=stacksame and visitedsame,visited_duplicate=duplicate,previous_visited_duplicate=previousduplicate,new_duplicate_from_repeated_push=bool(duplicate and not previousduplicate and known and arg in pv and visitedsame),carried_duplicate_faithfully=bool(duplicate and previousduplicate and visitedsame)))
  prior=r
 out.append(dict(index=ix,label=case['label'],first_p=fp,events=events))
save('propagation_audits',out);print('Propagation audited',len(out),'queries')
