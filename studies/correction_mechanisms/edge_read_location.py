"""Locate graph reads across layers and actual edge token roles, then intervene.

Localization uses held-out validation graphs. Final-row and prefix-wide graph
ablations distinguish direct reads from graph information imported at earlier
query/CoT positions. No full attention matrices or activations are saved.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import math
import gc
import numpy as np
from edge_mixture_study import ROOT,SOURCE,read,write,Receiver,AnalysisModel,torch,atomic_json,sha_file,ContextStore,prompt,edge_positions
from cot_navigation.models.attention import apply_rope

OWN_OFFSETS=tuple(range(13))


@torch.inference_mode()
def graph_contributions(receiver,layer,query_start,edge_end,chunk=128,key_groups=None):
    """Return writes by EDGE/source/destination roles at all post-graph rows."""
    attn=receiver.model.blocks[layer].attn;assert attn.n_heads==1
    length=receiver.length;z=receiver.qkv[layer][0].view(length,3,1,attn.head_dim)
    positions=torch.arange(query_start,length,device=receiver.device)
    q=apply_rope(z[query_start:,0].transpose(0,1)[None],positions[None],attn.rope_base)[0,0]
    keys=receiver.cache.k[layer][0,0,:length];messages=receiver.messages(layer)
    if key_groups is None:key_groups=[np.arange(role,edge_end,3) for role in range(3)]
    writes=torch.zeros(len(key_groups),len(positions),messages.shape[1],device=receiver.device)
    masses=torch.zeros(len(key_groups),len(positions),device=receiver.device)
    for start in range(0,len(positions),chunk):
        end=min(start+chunk,len(positions));scores=q[start:end]@keys.T/math.sqrt(attn.head_dim)
        scores.masked_fill_(torch.arange(length,device=receiver.device)[None]>positions[start:end,None],float('-inf'))
        weights=scores.softmax(-1)
        for role,indices in enumerate(key_groups):
            pos=torch.as_tensor(indices,device=receiver.device,dtype=torch.long)
            masses[role,start:end]=weights[:,pos].sum(-1)
            writes[role,start:end]=weights[:,pos]@messages[pos]
    reconstruction=sum(receiver.row(layer)[0][h]@receiver.messages(layer,h) for h in range(attn.n_heads))
    assert float(abs(reconstruction-receiver.attn[layer][0,-1]).max())<.01
    return writes,masses


@torch.inference_mode()
def full_evaluate(receiver,layer,query_start,deltas,batch=8):
    """Patch multiple rows; recompute full forward so earlier-row effects propagate."""
    outputs=[];model=receiver.model;tokens=torch.tensor(receiver.tokens,device=receiver.device)
    for start in range(0,len(deltas),batch):
        changes=torch.stack(deltas[start:start+batch]);count=len(changes)
        def hook(module,args,out):
            z=out[0].clone();z[:,query_start:]+=changes;return z,out[1]
        h=model.blocks[layer].attn.register_forward_hook(hook)
        try:outputs.append(model(tokens[None].expand(count,-1))[:,-1].float().cpu().numpy())
        finally:h.remove()
    return np.concatenate(outputs)


def locate_site(am,tokens,allowed,edge_end,mode='full',current=None):
    rec=Receiver(am.model,tokens);base=rec.logits.cpu().numpy();base_prob=torch.softmax(torch.tensor(base),-1).numpy()
    nodes=np.arange(am.tok.node_lo,am.tok.node_lo+am.tok.n_node_tokens)
    allowed_nodes=np.intersect1d(nodes,allowed);wrong_nodes=np.setdiff1d(nodes,allowed_nodes)
    def semantic(z):
        return float(np.logaddexp.reduce(z[allowed_nodes])-np.logaddexp.reduce(z[wrong_nodes])) if len(allowed_nodes) else None
    meta=dict(baseline_pred=int(base.argmax()),baseline_legal=int(base.argmax()) in allowed,legal_mass=float(base_prob[allowed].sum()),
        node_mass=float(base_prob[nodes].sum()),semantic_margin=semantic(base),layers=[])
    key_groups=[np.arange(role,edge_end,3) for role in range(3)]
    if current is not None:
        for offset in OWN_OFFSETS:
            edge=np.asarray(tokens[:edge_end],dtype=np.int64).reshape(-1,3)
            pos=np.arange(len(edge))*3+2+offset
            key_groups.append(pos[(edge[:,1]==current)&(pos<edge_end)])
    node_mask=torch.tensor(np.asarray(tokens[edge_end:])==current,device=rec.device)[:,None] if current is not None else None
    for layer in range(am.model.n_layers):
        writes,mass=graph_contributions(rec,layer,edge_end,edge_end,key_groups=key_groups)
        graph=writes[:3].sum(0);zeros=torch.zeros_like(graph)
        deltas=[zeros];names=['sham']
        for role,name in enumerate(['edge_marker','edge_source','edge_target']):
            deltas.append(-writes[role]);names.append('prefix_ablate_'+name)
        deltas.append(-graph);names.append('prefix_ablate_all_graph')
        last=zeros.clone();last[-1]=-graph[-1];deltas.append(last);names.append('last_ablate_all_graph')
        if node_mask is not None:
            deltas.append(-graph*node_mask);names.append('node_ablate_all_graph')
            for offset in OWN_OFFSETS:
                deltas.append(-writes[3+offset]*node_mask);names.append(f'node_ablate_own_off{offset}')
                last=zeros.clone();last[-1]=-writes[3+offset,-1];deltas.append(last);names.append(f'last_ablate_own_off{offset}')
        logits=full_evaluate(rec,layer,edge_end,deltas);assert float(abs(logits[0]-base).max())<.01 and int(logits[0].argmax())==int(base.argmax())
        prob=torch.softmax(torch.tensor(logits),-1).numpy()
        row=dict(layer=layer+1,last_mass=mass[:3,-1].tolist(),prefix_mean_mass=mass[:3].mean(-1).tolist(),
            node_own_carrier_mass=[float(mass[3+offset][node_mask[:,0]].mean()) for offset in OWN_OFFSETS] if node_mask is not None else None,
            last_own_carrier_mass=mass[3:,-1].tolist(),
            top_receiver_positions=[dict(position=int(i)+edge_end,token=int(tokens[int(i)+edge_end]),mass=float(graph_mass)) for graph_mass,i in zip(*mass[:3].sum(0).topk(min(5,mass.shape[1])))],conditions={})
        for i,name in enumerate(names):row['conditions'][name]=dict(pred=int(logits[i].argmax()),legal=int(logits[i].argmax()) in allowed,
            legal_mass=float(prob[i,allowed].sum()),node_mass=float(prob[i,nodes].sum()),semantic_margin=semantic(logits[i]),logit_change=float(abs(logits[i]-base).max()))
        meta['layers'].append(row)
    del rec
    return meta


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--case-only',action='store_true');a=p.parse_args();out=ROOT/a.output;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.2);torch.set_float32_matmul_precision('highest')
    plan=json.loads((SOURCE/'plan.json').read_text());study=ROOT/'outputs/analysis/correction_mechanisms/edge_mixture_matched_v3_20261105'
    models=[m for m in plan['models'] if m['layers']==6 and m['error_rate']==0 and (not a.case_only or m['seed']==2)]
    for m in models:
        am=AnalysisModel(m,ROOT,device='cuda:0');assert am.checkpoint['sha256']==m['checkpoint_sha256'];am.model.float().eval().requires_grad_(False)
        if m['seed']==2:
            cc=read(study/'contexts/l6_s2_main.json.gz')['contexts'];s=next(s for s in cc if s['source']==m['id'] and s['query']==50739 and s['token']==17)
            result=locate_site(am,s['prefix'],s['allowed'],s['prompt_len']-4,current=s['current'])
            atomic_json(out/'example_seed2.json',dict(model=m,site={k:v for k,v in s.items() if k!='prefix'},result=result))
            print('EXAMPLE',json.dumps(result),flush=True)
        if a.case_only:continue
        calibration=json.loads((study/'calibration'/f"{m['id']}.json").read_text());store=ContextStore(ROOT/plan['tasks']['main']['root']);rows=[]
        for q in calibration['validation_queries']:
            pp=prompt(store,q,am.tok);nodes=store.node_vocab_ids(q,am.tok);src=nodes[int(store.arrays['s_topo'][q])]
            graph={nodes[i]:[nodes[j] for j in c] for i,c in enumerate(store.adj(q))};allowed=sorted(set(graph[src])-{src}) or [am.tok.id('|')]
            tokens=pp+[src,am.tok.id('|'),src,am.tok.id('|')]
            rr=locate_site(am,tokens,allowed,len(pp)-4,current=src);rr.update(query=q,label=int(store.arrays['label'][q]),degree=len(graph[src]))
            rows.append(rr)
        # Select dependency layer on validation only, separately for direct/earlier-row routes.
        selections={}
        clean=[r for r in rows if r['baseline_legal'] and r['degree']>=2]
        assert clean,'no legal multi-edge validation receivers'
        for scope in ['last','prefix']:
            scores=[float(np.mean([r['semantic_margin']-r['layers'][ell]['conditions'][scope+'_ablate_all_graph']['semantic_margin'] for r in clean])) for ell in range(am.model.n_layers)]
            selections[scope]=dict(layer=int(np.argmax(scores))+1,scores=scores,validation_queries=len(clean))
        carrier_scores=[]
        for scope in ['node','last']:
            for ell in range(am.model.n_layers):
                for offset in OWN_OFFSETS:
                    score=float(np.mean([r['semantic_margin']-r['layers'][ell]['conditions'][f'{scope}_ablate_own_off{offset}']['semantic_margin'] for r in clean]))
                    field='node_own_carrier_mass' if scope=='node' else 'last_own_carrier_mass'
                    mass=float(np.mean([r['layers'][ell][field][offset] for r in clean]))
                    carrier_scores.append(dict(scope=scope,layer=ell+1,offset=offset,score=score,attention_mass=mass))
        selections['functional_carrier']=dict(max(carrier_scores,key=lambda s:s['score']),scan=carrier_scores,validation_queries=len(clean))
        atomic_json(out/f"{m['id']}_validation.json",dict(model=m,rows=rows,selections=selections,
            selection='maximum validation log-odds loss of legal versus illegal NODE classes, on baseline-legal multi-outdegree first-candidate positions; format-node mass separate',
            source_sha256=sha_file(SOURCE/'plan.json'),code_sha256=sha_file(Path(__file__))))
        print('VALIDATION',m['id'],json.dumps(selections),flush=True)
        del am;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()
