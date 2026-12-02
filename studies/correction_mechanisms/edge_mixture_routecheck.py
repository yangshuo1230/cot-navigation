"""Sensitivity: select highest validation routing, without requiring identity decoding.

This avoids treating a probe-decodable, low-attention site as evidence against
mixture interference at the actual routing site. No test-based carrier selection.
"""
import argparse
import gc
import json
from pathlib import Path
import time
import numpy as np
from edge_mixture_study import ROOT,SOURCE,read,write,Receiver,edge_positions,AnalysisModel,torch,atomic_json,sha_file


def evaluate(receiver,s,layer,offset,tok):
    edge,pos,_=edge_positions(s['prefix'][:s['prompt_len']],tok,offset)
    weights,error=receiver.row(layer);a=weights[0].cpu().numpy().astype(float)
    bank=receiver.messages(layer).cpu().numpy().astype(float)
    ix=edge[:,1]==s['current'];ms=bank[pos[ix]];route=a[pos[ix]];mass=float(route.sum())
    pred=int(receiver.logits.argmax());legal=pred in s['allowed'];dim=bank.shape[1]
    result=dict(baseline_pred=pred,baseline_legal=legal,native_match=pred==s['natural_actual'],
        applicable=bool(len(ms)>=2 and mass>1e-5),route_mass=mass,layer=layer,offset=offset,conditions={})
    if not result['applicable']:return result
    w=route/mass;group=route@ms;norm=np.linalg.norm(group);variants={'sham':np.zeros(dim)}
    for name,z in [('hard',np.eye(len(ms))[int(w.argmax())]),('power8',w**8/max(float((w**8).sum()),1e-30))]:
        new=mass*(z@ms);variants[name]=new-group
        variants[name+'_norm']=new*norm/max(np.linalg.norm(new),1e-30)-group
    rng=np.random.default_rng(20261105+s['query']+s['token'])
    for j in range(3):
        z=rng.normal(size=dim);variants[f'random_{j}']=z/np.linalg.norm(z)*np.linalg.norm(variants['hard_norm'])
    names=list(variants);logits=receiver.evaluate(layer,np.stack(list(variants.values())))
    assert float(np.max(abs(logits[0]-receiver.logits.cpu().numpy())))<.01
    assert int(logits[0].argmax())==pred
    result['conditions']={name:dict(pred=int(z.argmax()),legal=int(z.argmax()) in s['allowed']) for name,z in zip(names,logits)}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output
    while not (out/'status.json').exists() or json.loads((out/'status.json').read_text()).get('phase')!='complete':
        if (out/'failure.json').exists():raise RuntimeError((out/'failure.json').read_text())
        time.sleep(10)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.2);torch.set_float32_matmul_precision('highest')
    plan=json.loads((SOURCE/'plan.json').read_text());dest=out/'route_carrier_check';dest.mkdir(exist_ok=True)
    identity=dict(source_plan=sha_file(out/'plan.json'),code_sha256=sha_file(Path(__file__)),rule='maximum validation outgoing mass, no identity-probe filter')
    path=dest/'results.json.gz';data=read(path) if path.exists() else dict(identity=identity,complete=False,models=[],rows=[])
    assert data['identity']==identity
    for m in plan['models']:
        if m['id'] in data['models']:continue
        cal=json.loads((out/'calibration'/f"{m['id']}.json").read_text());c=max(cal['scan'],key=lambda x:x['outgoing_mass'])
        same=(c['layer'],c['offset'])==(cal['chosen']['layer'],cal['chosen']['offset'])
        am=None if same else AnalysisModel(m,ROOT,device='cuda:0')
        if am:
            assert am.checkpoint['sha256']==m['checkpoint_sha256'];am.model.float().eval().requires_grad_(False)
        for task in plan['tasks']:
            primary=read(out/'results'/f"{m['id']}__{task}.json.gz")['rows']
            contexts=read(out/'contexts'/f"l{m['layers']}_s{m['seed']}_{task}.json.gz")['contexts']
            for old,s in zip(primary,contexts):
                if same:
                    result={k:old[k] for k in ['baseline_pred','baseline_legal','native_match','applicable','route_mass','layer','offset']}
                    result['conditions']={k.replace('random_hard_norm_','random_'):v for k,v in old['conditions'].items() if k in ['sham','hard','hard_norm','power8','power8_norm'] or k.startswith('random_hard_norm_')}
                else:
                    receiver=Receiver(am.model,s['prefix']);result=evaluate(receiver,s,c['layer'],c['offset'],am.tok);del receiver
                data['rows'].append(dict(result,model=m['id'],depth=m['layers'],seed=m['seed'],rate=round(m['error_rate']*100),task=task,
                    query=s['query'],label=s['label'],kind=s['kind'],source=s['source'],phase=s['phase'],prefix_sha256=s['prefix_sha256'],
                    own_source=s['source']==m['id'],source_error_type=s['error_type'],reused_primary=same))
        data['models'].append(m['id']);write(path,data);atomic_json(dest/'status.json',dict(completed=len(data['models']),total=24))
        print('ROUTE CHECK',m['id'],'reuse',same,'val mass',c['outgoing_mass'],flush=True)
        if am:del am;gc.collect();torch.cuda.empty_cache()
    data['complete']=True;write(path,data);atomic_json(dest/'status.json',dict(phase='complete',completed=24,total=24))


if __name__=='__main__':main()
