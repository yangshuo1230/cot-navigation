"""Enumerate retained edge-carrier subsets at one frozen natural failure.

A local case study, not an estimate of population improvement. Other-edge
ablation and redistribution have different signal-scale effects and stay separate.
"""
import argparse
from itertools import combinations
from pathlib import Path
import json
import numpy as np
from edge_mixture_study import ROOT,SOURCE,read,Receiver,edge_positions,AnalysisModel,torch,atomic_json,sha_file


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',default='dfs_state_l6_p0_s2');p.add_argument('--task',default='main')
    p.add_argument('--query',type=int,default=50739);p.add_argument('--token',type=int,default=17);p.add_argument('--output',required=True);args=p.parse_args()
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.2);torch.set_float32_matmul_precision('highest')
    study=ROOT/'outputs/analysis/correction_mechanisms/edge_mixture_matched_v3_20261105'
    plan=json.loads((SOURCE/'plan.json').read_text());m=next(m for m in plan['models'] if m['id']==args.model)
    cc=read(study/'contexts'/f"l{m['layers']}_s{m['seed']}_{args.task}.json.gz")['contexts']
    site=next(s for s in cc if s['query']==args.query and s['token']==args.token and s['source']==args.model)
    cal=json.loads((study/'calibration'/f'{args.model}.json').read_text());layer,offset=cal['chosen']['layer'],cal['chosen']['offset']
    am=AnalysisModel(m,ROOT,device='cuda:0');assert am.checkpoint['sha256']==m['checkpoint_sha256'];am.model.float().eval().requires_grad_(False)
    rec=Receiver(am.model,site['prefix']);assert int(rec.logits.argmax())==site['natural_actual']
    edge,pos,_=edge_positions(site['prefix'][:site['prompt_len']],am.tok,offset)
    aw,error=rec.row(layer);a=aw[0].cpu().numpy().astype(float);bank=rec.messages(layer).cpu().numpy().astype(float)
    own=np.flatnonzero(edge[:,1]==site['current']);other=np.flatnonzero(edge[:,1]!=site['current'])
    own_weight=a[pos[own]];own_mass=float(own_weight.sum());own_g=own_weight@bank[pos[own]];own_norm=np.linalg.norm(own_g)
    graph_mass=float(a[pos].sum());graph_g=a[pos]@bank[pos];dim=bank.shape[1];delta=[np.zeros(dim)];meta=[dict(family='sham')]
    assert len(own)<=10,'exhaustive subsets intended only for small-degree nodes'
    for n in range(1,len(own)+1):
        for subset in combinations(range(len(own)),n):
            ix=own[list(subset)];weight=a[pos[ix]];new=own_mass*(weight@bank[pos[ix]])/weight.sum()
            for constraint,value in [('attention_mass',new),('contribution_norm',new*own_norm/max(np.linalg.norm(new),1e-30))]:
                delta.append(value-own_g);meta.append(dict(family='current_subsets',constraint=constraint,retained=n,
                    nodes=(edge[ix,2]-am.tok.node_lo).tolist(),kept_original_attention=float(weight.sum())))
    other_g=a[pos[other]]@bank[pos[other]]
    for retain in [0,.25,.5,.75,1]:
        delta.append((retain-1)*other_g);meta.append(dict(family='other_carriers_attenuate',other_retained_fraction=retain,
            current_attention_mass=own_mass,other_attention_mass=float(a[pos[other]].sum())*retain))
    order=other[np.argsort(-a[pos[other]])]
    for keep in sorted(set([0,1,2,5,10,20,40,75,100,len(other)])):
        if keep>len(other):continue
        ix=np.concatenate([own,order[:keep]]);mass=float(a[pos[ix]].sum());g=a[pos[ix]]@bank[pos[ix]]
        delta.append(graph_mass*g/max(mass,1e-30)-graph_g);meta.append(dict(family='other_carriers_prune_redistribute',retained_other=keep,
            current_attention_mass=own_mass*graph_mass/max(mass,1e-30),all_carrier_attention_mass=graph_mass))
    outputs=[];baseline=rec.logits.cpu().numpy();old=site['natural_actual'];allowed=site['allowed']
    for start in range(0,len(delta),32):
        logits=rec.evaluate(layer,np.stack(delta[start:start+32]));prob=torch.softmax(torch.tensor(logits),dim=-1).numpy()
        for j,z in enumerate(logits):
            i=start+j;pred=int(z.argmax());kind='legal' if pred in allowed else 'out_of_graph' if am.tok.node_lo<=pred<am.tok.node_lo+am.tok.n_node_tokens and pred not in site['graph_nodes'] else 'nonedge' if am.tok.node_lo<=pred<am.tok.node_lo+am.tok.n_node_tokens and pred not in site['out_nodes'] else 'ineligible_node' if am.tok.node_lo<=pred<am.tok.node_lo+am.tok.n_node_tokens else 'non_node'
            outputs.append(dict(meta[i],pred_token=pred,pred_node=pred-am.tok.node_lo if am.tok.node_lo<=pred<am.tok.node_lo+am.tok.n_node_tokens else None,
                legal=pred in allowed,error_kind=kind,same_as_original=pred==old,legal_mass=float(prob[j,allowed].sum()),
                original_wrong_probability=float(prob[j,old]),logit_max_change=float(abs(z-baseline).max()),delta_norm=float(np.linalg.norm(delta[i]))))
    assert outputs[0]['logit_max_change']<.01 and outputs[0]['pred_token']==old
    # Independent complete-forward hook audit for a nontrivial subset.
    hook=rec.full_hook(layer,delta[1]);local=rec.evaluate(layer,np.asarray(delta[1]))[0];hook_error=float(abs(hook-local).max());assert hook_error<.01
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    result=dict(model=m,task=args.task,query=args.query,token=args.token,prefix_sha256=site['prefix_sha256'],layer=layer+1,offset=offset,
        current_node=site['current']-am.tok.node_lo,allowed_nodes=[n-am.tok.node_lo for n in allowed],
        own_attention_mass=own_mass,all_carrier_attention_mass=graph_mass,hook_error=hook_error,
        scope='single receiver at one selected layer; edge carriers only, not deletion of full EDGE/source/destination triples',
        source_plan_sha256=sha_file(study/'plan.json'),code_sha256=sha_file(Path(__file__)),rows=outputs)
    atomic_json(out/'results.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
