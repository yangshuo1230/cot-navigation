"""Separate precision-sensitive cached error from FP32 causal results."""
import sys,os,json,gzip,hashlib
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified');sys.path.insert(0,str(ROOT/'studies/dfs_attention_lifecycle_20261030'))
import analyze as a
os.environ['CUDA_VISIBLE_DEVICES']='0'
import torch,numpy as np
R=ROOT/'studies/early_stop_stack_20261107'
def main():
 torch.set_num_threads(2);selection=json.loads((R/'selection.json').read_text());cp=Path(selection['binding']['checkpoint']);cfg=a.load_config([cp.parent.parent/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);model=a.build_model(cfg.model,len(tok),tok.pad).eval().cuda();model.requires_grad_(False);model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model']);cachefile=cp.parents[1]/'eval/predictions_test_last.jsonl';c=next(c for c in map(json.loads,cachefile.read_text().splitlines()) if c['query_id']==50764);q=903;seq=(c['prompt_tokens']+c['trace_tokens'])[:q+2];store=a.ContextStore(ROOT/cfg.data.root);nn=store.node_vocab_ids(50764,tok);names={v:f'N{i+1:02d}' for i,v in enumerate(nn)};out=[]
 for precision in ['fp32','bf16']:
  for recorded in [False,True]:
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):
    result=model(torch.tensor(seq,device='cuda')[None],return_attn=recorded);log,ws=result if recorded else (result,None)
   prob=log[0,q].float().softmax(-1);top=prob.topk(4);out.append(dict(precision=precision,return_attn=recorded,prediction=int(top.indices[0]),prediction_name=names.get(int(top.indices[0]),tok.name(int(top.indices[0]))),top=[dict(token=names.get(int(k),tok.name(int(k))),prob=float(prob[k])) for k in top.indices],native=seq[q+1],matches_native=int(top.indices[0])==seq[q+1]))
   if precision=='bf16' and recorded and int(top.indices[0])==seq[q+1]:
    W=np.stack([w[0,0].float().cpu().numpy() for w in ws]);raw=W.astype('<f4').tobytes();file=R/'explorer/L12_s1_50764';backup=R/'explorer/L12_s1_50764.fp32.attention.f32.gz';backup.write_bytes(Path(str(file)+'.attention.f32.gz').read_bytes()) if not backup.exists() else None;Path(str(file)+'.attention.f32.gz').write_bytes(gzip.compress(raw,compresslevel=3));d=json.loads(file.with_suffix('.json').read_text());d['attention_sha256']=hashlib.sha256(raw).hexdigest();d['attention_precision']='BF16 autocast explicit attention (native error reproduced), weights stored as float32 without renormalization; FP32 interventions separate';d['precision_sensitive']=True;file.with_suffix('.json').write_text(json.dumps(d,ensure_ascii=False));
    diagnostics=json.loads((R/'diagnostics.json').read_text());dd=next(d for d in diagnostics if d['index']==50764 and d['q']==903);dd['native_precision_top']=[[dict(position=int(k),token=names.get(seq[k],tok.name(seq[k]).strip('<>')),weight=float(W[l,q,k])) for k in np.argsort(W[l,q])[-6:][::-1]] for l in range(12)];dd['native_precision_route_mass']={name:[float(W[l,q,kk].sum()) for l in range(12)] for name,kk in dd['routes'].items()};(R/'diagnostics.json').write_text(json.dumps(diagnostics,ensure_ascii=False))
   del log,ws,result
 (R/'precision_validation.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':main()
