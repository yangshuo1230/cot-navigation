"""Intervene at validation-localized layer, carrier and receiver positions.

Navigation models stay frozen. Carrier selection never uses test rescue rates.
Current-node receiver edits propagate through all later positions/layers via a
full forward; the final-row-only condition is retained as a location control.
"""
import argparse
import gc
import json
import math
from pathlib import Path
import numpy as np
from edge_read_location import ROOT,SOURCE,read,write,Receiver,AnalysisModel,torch,atomic_json,sha_file,apply_rope,full_evaluate


@torch.inference_mode()
def intervene(am,site,selection):
    receiver=Receiver(am.model,site['prefix']);lo=am.tok.node_lo;nodes=np.arange(lo,lo+am.tok.n_node_tokens)
    layer=selection['layer']-1;offset=selection['offset'];scope=selection['scope'];start=site['prompt_len']-4
    edge=np.asarray(site['prefix'][:start]).reshape(-1,3);positions=np.arange(len(edge))*3+2+offset
    keep=(edge[:,1]==site['current'])&(positions<start);keys=positions[keep];dest=edge[keep,2]
    if not len(keys):return None
    recipients=np.array([receiver.length-1]) if scope=='last' else np.flatnonzero(np.asarray(site['prefix'][start:])==site['current'])+start
    assert len(recipients)>0
    attn=am.model.blocks[layer].attn;z=receiver.qkv[layer][0].view(receiver.length,3,1,attn.head_dim)
    pos=torch.tensor(recipients,device=receiver.device);q=apply_rope(z[pos,0].transpose(0,1)[None],pos[None],attn.rope_base)[0,0]
    scores=q@receiver.cache.k[layer][0,0,:receiver.length].T/math.sqrt(attn.head_dim)
    scores.masked_fill_(torch.arange(receiver.length,device=receiver.device)[None]>pos[:,None],float('-inf'))
    weights=scores.softmax(-1);bank=receiver.messages(layer);w=weights[:,keys].cpu().numpy().astype(float);ms=bank[keys].cpu().numpy().astype(float)
    mass=w.sum(-1);group=w@ms;norm=np.linalg.norm(group,axis=-1);dim=ms.shape[1]
    baseline=receiver.logits.cpu().numpy();pred=int(baseline.argmax());zeros=torch.zeros(receiver.length-start,dim,device=receiver.device)
    meta=[dict(name='sham')];deltas=[zeros]
    row_ix=torch.tensor(recipients-start,device=receiver.device)
    def append(name,values):
        delta=zeros.clone();delta[row_ix]=torch.tensor(values,dtype=torch.float32,device=receiver.device);deltas.append(delta);meta.append(dict(name=name))
    changes={};rng=np.random.default_rng(20261106+site['query']+site['token'])
    append('ablate',-group)
    for n in [1,2,3,4]:
        if n>len(keys):continue
        order=np.argsort(-w,axis=-1)[:,:n];v=np.zeros_like(w);np.put_along_axis(v,order,np.take_along_axis(w,order,-1),-1)
        v=v/np.maximum(v.sum(-1,keepdims=True),1e-30)*mass[:,None]
        new=v@ms;name='hard' if n==1 else f'top{n}'
        append(name,new-group)
        delta=new*norm[:,None]/np.maximum(np.linalg.norm(new,axis=-1,keepdims=True),1e-30)-group
        append(name+'_norm',delta)
        if n==1:hard_norm=delta
    sharp=w**8;sharp=sharp/np.maximum(sharp.sum(-1,keepdims=True),1e-30)*mass[:,None];append('power8',sharp@ms-group)
    for j in range(3):
        random=rng.normal(size=group.shape);random=random/np.maximum(np.linalg.norm(random,axis=-1,keepdims=True),1e-30)*np.linalg.norm(hard_norm,axis=-1,keepdims=True);append(f'random_{j}',random)
    for j in range(len(keys)):append(f'single_{j}',mass[:,None]*ms[j]-group)
    if scope=='node':
        # Identical layer/carrier edit at only the final prediction row.
        last_w=receiver.row(layer)[0][0,keys].cpu().numpy().astype(float);last_group=last_w@ms
        new=float(last_w.sum())*ms[int(last_w.argmax())];delta=zeros.clone();delta[-1]=torch.tensor(new-last_group,device=receiver.device,dtype=torch.float32)
        deltas.append(delta);meta.append(dict(name='last_row_hard_control'))
    logits=full_evaluate(receiver,layer,start,deltas,batch=4);sham_error=float(abs(logits[0]-baseline).max());assert sham_error<.01 and int(logits[0].argmax())==pred
    prob=torch.softmax(torch.tensor(logits),-1).numpy();allowed=site['allowed'];result={}
    valid_nodes=np.intersect1d(nodes,allowed);wrong_nodes=np.setdiff1d(nodes,valid_nodes)
    for i,m in enumerate(meta):
        pp=int(logits[i].argmax());semantic=float(np.logaddexp.reduce(logits[i,valid_nodes])-np.logaddexp.reduce(logits[i,wrong_nodes])) if len(valid_nodes) else None
        kind='legal' if pp in allowed else 'out_of_graph' if pp in nodes and pp not in site['graph_nodes'] else 'nonedge' if pp in nodes and pp not in site['out_nodes'] else 'ineligible_node' if pp in nodes else 'non_node'
        result[m['name']]=dict(pred=pp,node=pp-lo if pp in nodes else None,legal=pp in allowed,error_kind=kind,
            legal_mass=float(prob[i,allowed].sum()),original_wrong_probability=float(prob[i,pred]),node_mass=float(prob[i,nodes].sum()),semantic_margin=semantic,
            same_as_original=pp==pred,delta_norm=float(torch.linalg.vector_norm(deltas[i])))
    detail=[dict(position=int(pos),cot_offset=int(pos)-site['prompt_len'],token=site['prefix'][pos],
        previous_token=site['prefix'][pos-1] if pos else None,own_mass=float(mass[j]),top_edge_weight=float(w[j].max()/max(mass[j],1e-30))) for j,pos in enumerate(recipients)]
    return dict(baseline_pred=pred,baseline_legal=pred in allowed,native_match=pred==site['natural_actual'],conditions=result,receivers=detail,
        scope=scope,layer=layer+1,offset=offset,carrier_count=len(keys),dest_nodes=(dest-lo).tolist(),sham_error=sham_error,
        current_node=site['current']-lo,allowed_nodes=[n-lo for n in allowed if n in nodes])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args();out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.2);torch.set_float32_matmul_precision('highest')
    plan=json.loads((SOURCE/'plan.json').read_text());study=ROOT/'outputs/analysis/correction_mechanisms/edge_mixture_matched_v3_20261105'
    cal=ROOT/'outputs/analysis/correction_mechanisms/edge_read_location_v3_20261106'
    count=0
    for m in plan['models']:
        if m['layers']!=6 or m['error_rate']!=0:continue
        cpath=cal/f"{m['id']}_validation.json";selection=json.loads(cpath.read_text())['selections']['functional_carrier'];selection={k:v for k,v in selection.items() if k!='scan'}
        am=AnalysisModel(m,ROOT,device='cuda:0');assert am.checkpoint['sha256']==m['checkpoint_sha256'];am.model.float().eval().requires_grad_(False)
        for task in ['main','deep','hard','n32','n64']:
            path=out/f"{m['id']}__{task}.json.gz"
            if path.exists() and read(path)['complete']:count+=1;continue
            contexts=read(study/'contexts'/f"l6_s{m['seed']}_{task}.json.gz")['contexts']
            data=dict(complete=False,model=m,task=task,selection=selection,calibration_sha256=sha_file(cpath),source_plan_sha256=sha_file(study/'plan.json'),code_sha256=sha_file(Path(__file__)),rows=[])
            for site in contexts:
                if site['source']!=m['id'] or site['degree']<2:continue
                record=intervene(am,site,selection)
                if record is None:continue
                record.update({k:site[k] for k in ['query','label','kind','error_type','phase','prefix_sha256','token']})
                data['rows'].append(record)
            data['complete']=True;write(path,data);count+=1;atomic_json(out/'status.json',dict(completed=count,total=20,model=m['id'],task=task));print('LOCALIZED PATCH',m['id'],task,len(data['rows']),flush=True)
        del am;gc.collect();torch.cuda.empty_cache()
    atomic_json(out/'status.json',dict(phase='complete',completed=count,total=20))


if __name__=='__main__':main()
