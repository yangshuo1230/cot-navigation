import os,json,sys
from pathlib import Path
from dfs_outcome_grpo import *
arm,step,out=sys.argv[1:];protocol,depth=arm.rsplit('_L',1)
modeldir=Path('__COT_PRIVATE_TEXT_00000__')/arm;meta=json.loads((modeldir/'config.json').read_text())
cfg=load_config([str(Path(meta['parent']).parent.parent/'resolved_config.yaml')]);tok=Tokenizer.from_config(cfg);store=ContextStore(cfg.data.root);ids=store.indices('test')
result={}
for role in ('base','entropy'):
 folder=modeldir if role=='entropy' else Path('outputs')/('dfs_joint_grpo_10k' if int(step)<=10000 else 'dfs_joint_grpo_50k')/arm
 model=build_model(cfg.model,len(tok),tok.pad).cuda().eval()
 model.load_state_dict(torch.load(folder/f'grpo_{int(step):05}.pt',map_location='cpu',weights_only=False)['model']);model.to(torch.bfloat16);dec=Decoder(model,tok);wins=[]
 for i in range(0,len(ids),64):
  sub=[question(store,j,tok) for j in ids[i:i+64]];seq,_=dec.generate(sub,True)
  wins.extend(int(j) for j,q,t in zip(ids[i:i+64],sub,seq) if verdict(q,t,protocol,tok)[0])
 result[role]=wins;del model,dec
(Path(out)/f'{arm}_{step}.json').write_text(json.dumps(result))
