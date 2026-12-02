"""Receiver-local natural swaps across a legal one-token goal counterfactual."""
from run import *
def capture(model,prefix):
 cap={};hooks=[];cache=model.new_cache(1,'cuda',torch.float32);cache.valid_length=len(prefix)
 for l,b in enumerate(model.blocks):
  def pre(m,args,l=l):cap[l,'input']=args[0][:,-1:].cpu().clone()
  hooks.append(b.register_forward_pre_hook(pre))
  for kind,module in [('attention',b.attn),('ffn',b.ffn),('residual',b)]:
   def grab(m,args,out,l=l,kind=kind):cap[l,kind]=(out[0] if isinstance(out,tuple) else out)[:,-1:].cpu().clone()
   hooks.append(module.register_forward_hook(grab))
 with torch.inference_mode():log,_=model(torch.tensor(prefix,device='cuda')[None],cache=cache,cache_mode='prefill',return_attn=True)
 for h in hooks:h.remove()
 cache.k=[x.cpu() for x in cache.k];cache.v=[x.cpu() for x in cache.v];cache.lengths=cache.lengths.cpu()
 return dict(cap=cap,cache=cache,log=log[0,-1].cpu(),q=len(prefix)-1)
def main():
 plan=json.loads((PREV/'plan.json').read_text());sem=json.loads((OUT/'goal_results.json').read_text());rows=[];checks=[];torch.set_num_threads(2)
 for binding in json.loads((PREV/'models.json').read_text()):
  name=binding['name'];cp=Path(binding['checkpoint']);cfg=a.load_config([cp.parent.parent/'resolved_config.yaml']);tok=a.Tokenizer.from_config(cfg);a.TOK=tok;model=a.build_model(cfg.model,len(tok),tok.pad).eval().cuda();model.requires_grad_(False);model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=False)['model']);cpu=a.build_model(cfg.model,len(tok),tok.pad).eval();cpu.requires_grad_(False);cpu.load_state_dict({k:v.cpu() for k,v in model.state_dict().items()});store=a.ContextStore(ROOT/cfg.data.root);depth=cpu.n_layers
  for task in [r for r in sem if r['model']==name and r['condition']=='baseline']:
   data=store.render(task['index'],'dfs_state',tok);seq=data.tokens[:-1];P=data.prompt_len;r=a.parse(seq,P,tok)[task['record']-1];prefix=seq[:r['c']+1];new=prefix[:];new[P-2]=r['stack'][-1];states=[capture(model,p) for p in [prefix,new]]
   for si,state in enumerate(states):
    donor=states[1-si];expected=['POP','FOUND'][si];wanted=['POP','FOUND'][1-si];original=int(state['log'].argmax());base_correct=tok.name(original).strip('<>')==expected;donor_correct=tok.name(int(donor['log'].argmax())).strip('<>')==wanted
    for l in range(depth):
     for kind in ['attention','ffn','residual']:
      old=state['cap'][l,kind];other=donor['cap'][l,kind];rng=np.random.default_rng(20261105+task['index']+l);random=torch.tensor(rng.normal(size=old.shape),dtype=old.dtype);random*=((other-old).norm()/random.norm())
      for condition,replacement in [('sham',old),('goal_donor',other),('goal_norm_random',old+random)]:
       cap=state['cap'];b=cpu.blocks[l]
       with torch.inference_mode():
        if kind=='attention':x=cap[l,'input']+replacement;x=x+b.ffn(b.norm2(x))
        elif kind=='ffn':x=cap[l,'input']+cap[l,'attention']+replacement
        else:x=replacement
        for j in range(l+1,depth):x,_=cpu.blocks[j](x,torch.tensor([[state['q']]]),cache=state['cache'],cache_mode='decode',layer_idx=j,return_attn=True)
        log=cpu.lm_head(cpu.final_norm(x))[0,0]
       pred=tok.name(int(log.argmax())).strip('<>');rows.append(dict(model=name,index=task['index'],original_label=task['label'],q=state['q'],record=task['record'],receiver_expected=expected,donor_expected=wanted,baseline_correct=base_correct,donor_correct=donor_correct,layer=l+1,component=kind,condition=condition,prediction=pred,follows_goal_donor=pred==wanted,delta_norm=float((replacement-old).norm())))
       if condition=='sham':
        error=float((log-state['log']).abs().max());assert error<.005 and int(log.argmax())==original;checks.append(error)
   print(name,task['index'],len(rows),flush=True)
  del model,cpu;torch.cuda.empty_cache();save('goal_patch',rows);save('goal_patch_validation',dict(shams=len(checks),max_error=max(checks),only_receiver_patched=True,original_history_for_each_receiver=True))
 save('GOAL_PATCH_COMPLETE',dict(models=8,conditions=len(rows)))
if __name__=='__main__':main()
