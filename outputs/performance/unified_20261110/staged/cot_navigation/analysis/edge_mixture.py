"""Projected-value mixtures and last-row interventions for causal Transformers.

No full attention matrices are materialized. Downstream layers recompute the
receiver row with fixed earlier history; a full forward hook is an independent
numerical check. Probes classify physical edge-message identities, not errors.
"""
import math
import numpy as np
import torch
from cot_navigation.models.attention import KVCache,apply_rope


class Receiver:
    @torch.inference_mode()
    def __init__(self,model,tokens):
        self.model=model;self.tokens=list(tokens);self.length=len(tokens)
        self.device=next(model.parameters()).device
        self.before={};self.qkv={};self.attn={};hooks=[]
        for i,block in enumerate(model.blocks):
            hooks.append(block.register_forward_pre_hook(lambda m,a,i=i:self.before.__setitem__(i,a[0].detach())))
            hooks.append(block.attn.qkv.register_forward_hook(lambda m,a,z,i=i:self.qkv.__setitem__(i,z.detach())))
            hooks.append(block.attn.register_forward_hook(lambda m,a,z,i=i:self.attn.__setitem__(i,z[0].detach())))
        self.cache=model.new_cache(1,self.device,torch.float32);self.cache.valid_length=self.length
        try:
            logits=model(torch.tensor(tokens,device=self.device)[None],cache=self.cache,cache_mode='prefill')
            self.logits=logits[0,-1].float().clone()
        finally:
            for hook in hooks:hook.remove()

    @torch.inference_mode()
    def messages(self,layer,head=0):
        a=self.model.blocks[layer].attn;d=a.head_dim
        z=self.qkv[layer][0].view(self.length,3,a.n_heads,d)
        return z[:,2,head]@a.proj.weight[:,head*d:(head+1)*d].T

    @torch.inference_mode()
    def row(self,layer):
        a=self.model.blocks[layer].attn;d=a.head_dim
        z=self.qkv[layer][0].view(self.length,3,a.n_heads,d)
        q=z[-1:,0].transpose(0,1)[None]
        q=apply_rope(q,torch.tensor([[self.length-1]],device=self.device),a.rope_base)[0,:,0]
        key=self.cache.k[layer][0,:,:self.length]
        weights=((key*q[:,None]).sum(-1)/math.sqrt(d)).softmax(-1)
        recon=sum(weights[h]@self.messages(layer,h) for h in range(a.n_heads))
        error=float((recon-self.attn[layer][0,-1]).abs().max())
        return weights,error

    @torch.inference_mode()
    def evaluate(self,layer,deltas):
        """deltas[B,D] change only this row's attention output at this layer."""
        delta=torch.as_tensor(np.asarray(deltas),dtype=torch.float32,device=self.device)
        if delta.ndim==1:delta=delta[None]
        count=len(delta);block=self.model.blocks[layer]
        x=self.before[layer][:,-1:,:].expand(count,-1,-1)
        x=x+self.attn[layer][:,-1:,:]+delta[:,None,:]
        x=x+block.ffn(block.norm2(x))
        cache=KVCache.__new__(KVCache)
        cache.max_len=self.length;cache.valid_length=self.length
        cache.lengths=torch.full((count,),self.length,device=self.device,dtype=torch.long)
        cache.k=[None]*len(self.model.blocks);cache.v=[None]*len(self.model.blocks)
        for i in range(layer+1,len(self.model.blocks)):
            cache.k[i]=self.cache.k[i][:,:,:self.length].expand(count,-1,-1,-1).clone()
            cache.v[i]=self.cache.v[i][:,:,:self.length].expand(count,-1,-1,-1).clone()
        pos=torch.full((count,1),self.length-1,device=self.device,dtype=torch.long)
        for i in range(layer+1,len(self.model.blocks)):
            x,_=self.model.blocks[i](x,pos,cache=cache,layer_idx=i,cache_mode='decode')
        return self.model.lm_head(self.model.final_norm(x))[:,0].float().cpu().numpy()

    @torch.inference_mode()
    def full_hook(self,layer,delta):
        delta=torch.as_tensor(delta,device=self.device,dtype=torch.float32)
        def patch(module,args,out):
            z=out[0].clone();z[:,-1]+=delta;return z,out[1]
        hook=self.model.blocks[layer].attn.register_forward_hook(patch)
        try:return self.model(torch.tensor(self.tokens,device=self.device)[None])[0,-1].float().cpu().numpy()
        finally:hook.remove()


def edge_positions(prompt,tok,offset):
    query=prompt.index(tok.id('<QUERY>'))
    if query%3:raise ValueError('edge presentation is not EDGE/source/destination triples')
    edge=np.asarray(prompt[:query],dtype=np.int64).reshape(-1,3)
    if not np.all(edge[:,0]==tok.id('<EDGE>')):raise ValueError('unexpected edge-token layout')
    positions=np.arange(len(edge))*3+2+offset
    if np.any(positions>=len(prompt)):raise ValueError('carrier beyond prompt')
    return edge,positions,positions>=query


def ridge(x,y,classes=256,alpha=.01):
    scale=max(float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2))),1e-8)
    xx=np.asarray(x,dtype=np.float64)/scale
    target=np.eye(classes)[np.asarray(y,dtype=int)]
    w=np.linalg.solve(xx.T@xx/len(xx)+alpha*np.eye(xx.shape[1]),xx.T@target/len(xx))/scale
    return w.astype(np.float32)


def cross_entropy_probe(x,y,vx,vy,classes=256,steps=200,seed=20261105):
    """Zero-bias linear probe; validation alone chooses its update."""
    torch.manual_seed(seed);device='cuda:0'
    scale=max(float(np.sqrt(np.mean(np.asarray(x,dtype=np.float64)**2))),1e-8)
    xx=torch.tensor(x/scale,device=device,dtype=torch.float32);yy=torch.tensor(y,device=device,dtype=torch.long)
    valid=torch.tensor(vx/scale,device=device,dtype=torch.float32);gold=torch.tensor(vy,device=device,dtype=torch.long)
    net=torch.nn.Linear(x.shape[1],classes,bias=False).to(device);torch.nn.init.zeros_(net.weight)
    opt=torch.optim.Adam(net.parameters(),lr=.05);best=None;chosen=0;best_score=None
    for step in range(1,steps+1):
        ix=torch.randint(len(xx),(min(1024,len(xx)),),device=device)
        loss=torch.nn.functional.cross_entropy(net(xx[ix]),yy[ix])+5e-5*net.weight.square().sum()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%20==0:
            with torch.no_grad():
                z=net(valid);acc=float((z.argmax(-1)==gold).float().mean());ce=float(torch.nn.functional.cross_entropy(z,gold))
            score=(acc,-ce)
            if best_score is None or score>best_score:best_score=score;best=net.weight.detach().clone();chosen=step
    return (best.T/scale).cpu().numpy(),dict(validation_accuracy=best_score[0],validation_ce=-best_score[1],selected_step=chosen,steps=steps,seed=seed,l2=1e-4)


def rotate_direction(mu,w,true_nodes,target,sign,random_repeats=3,seed=0):
    """Keep true-node linear scores and vector norm; change a false direction.

    Random controls follow the same nullspace sphere and match edit magnitude.
    Constraints refer to the probe, not every possible semantic feature.
    """
    mu=np.asarray(mu,dtype=np.float64);w=np.asarray(w,dtype=np.float64)
    if not true_nodes or target in true_nodes:return None
    u,s,_=np.linalg.svd(w[:,true_nodes],full_matrices=False)
    rank=int((s>max(s[0] if len(s) else 0,1)*1e-9).sum());u=u[:,:rank]
    project=np.eye(len(mu))-u@u.T
    free=project@mu;fixed=mu-free;radius=np.linalg.norm(free)
    direction=project@w[:,target];dn=np.linalg.norm(direction)
    if radius<1e-8 or dn<1e-8:return None
    axis=direction/dn;ax=float(free@axis);ort=free-ax*axis;on=np.linalg.norm(ort)
    if on<1e-8:return None
    score=mu@w;gap=abs(float(score[target]-max(score[true_nodes])))+1
    newax=float(np.clip(ax+sign*gap/dn,-radius+1e-10,radius-1e-10))
    new=fixed+newax*axis+math.sqrt(max(radius**2-newax**2,0))*ort/on
    distance=np.linalg.norm(new-mu);cos=float(np.clip(1-distance**2/(2*radius**2),-1,1));sin=math.sqrt(max(1-cos*cos,0))
    rng=np.random.default_rng(seed);random=[]
    unit=free/radius
    for _ in range(random_repeats):
        z=project@rng.normal(size=len(mu));z-=unit*(z@unit);z/=max(np.linalg.norm(z),1e-30)
        random.append(fixed+cos*free+sin*radius*z)
    vectors=[new]+random
    errors=dict(true_score_error=max(float(np.max(abs((v-mu)@w[:,true_nodes]))) for v in vectors),
        norm_error=max(abs(float(np.linalg.norm(v)-np.linalg.norm(mu))) for v in vectors),
        edit_norm_error=max(abs(float(np.linalg.norm(v-mu)-distance)) for v in random),rank=rank)
    return new,random,errors
