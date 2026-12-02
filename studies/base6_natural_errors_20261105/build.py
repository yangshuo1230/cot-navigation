import sys,json,gzip,re,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;OLD=R.parent/'attention_long_20261031';sys.path.insert(0,str(OLD));import build as old
sys.path.insert(0,str(R.parent/'depth_attention_20261104'));from integrate_explorer import selector
def main():
 audits=json.loads((R/'audits.json').read_text(encoding='utf-8'));pairs=json.loads((R/'pairs.json').read_text(encoding='utf-8'));summary=json.loads((R/'summary.json').read_text(encoding='utf-8'));events=json.load(gzip.open(R/'events.json.gz','rt',encoding='utf-8'));errors=[e for e in events if not e['legal']];validation=[]
 eventmap={(e['index'],e['q']):e for e in events}
 for pair in pairs:
  e=eventmap[pair['index'],pair['q']]
  for key in ['routes','entropy','edge_peak_share','edge_entropy','top1_mass','last_readout']:
   pair.setdefault(key,e[key])
 old.LOADER=old.LOADER.replace("Uint8Array.from(atob('__PACKED__'),c=>c.charCodeAt(0))","new Uint8Array(await (await fetch('__PACKED__')).arrayBuffer())")
 choices=[dict(index=a['index'],label=a['label'],healthy=a['full_healthy'],url=('/attention_long_20261031/token_explorer.html' if a['label'] else '/attention_long_20261031/token_explorer_no.html') if a['full_healthy'] else f"/base6_natural_errors_20261105/explorer/{a['index']}.html") for a in audits]
 def decorate(s,ix):
  s=re.sub(r'<label id="natural-case-picker">.*?</label>','',s)
  options=''.join('<option value="'+x['url']+'"'+(' selected' if x['index']==ix else '')+'>'+str(x['index'])+' · '+('完整合法' if x['healthy'] else '首错前缀')+' · '+('可达' if x['label'] else '不可达')+'</option>' for x in choices)
  nav='<label id="natural-case-picker">自然轨迹 <select onchange="location.href=this.value">'+options+'</select></label>'
  s=s.replace('<div class="toolbar">','<div class="toolbar">'+nav,1)
  tag='<script src="/base6_natural_errors_20261105/natural_error.js?v=20261105"></script>'
  if tag not in s:s=s.replace('</html>',tag+'</html>')
  return s
 for audit in audits:
  if audit['full_healthy']:continue
  ix=audit['index'];p=R/'explorer'/str(ix);d=json.loads(p.with_suffix('.json').read_text(encoding='utf-8'));blob=Path(str(p)+'.attention.f32.gz').read_bytes();raw=gzip.decompress(blob);assert hashlib.sha256(raw).hexdigest()==d['attention_sha256'];A=np.frombuffer(raw,dtype='<f4').reshape(d['attention_shape']);assert np.allclose(A.sum(-1),1,atol=4e-6);d['animation_url']='#';s=old.explorer(d,str(ix)+'.attention.f32.gz','yes' if audit['label'] else 'no')
  event=next(e for e in errors if e['index']==ix);cur=d['labels'][d['raw_ids'].index(event['cur'])];event['edge_details']=[]
  for edge_i,(u,v) in enumerate(d['graph']['edges']):
   if d['graph']['labels'][u]!=cur:continue
   destination=d['graph']['labels'][v];dest_p=3*edge_i+2;carrier=dest_p+3
   if carrier>event['q']:continue
   event['edge_details'].append(dict(current=cur,destination=destination,destination_position=dest_p,carrier=carrier,visible=d['labels'][carrier],remaining=destination in event['expected_labels'],visited=destination in d['records'][-1]['visited'],L5_weight=float(A[4,event['q'],carrier]),L1_write=float(A[0,carrier,dest_p])))
  s=re.sub(r'<span class="badge">.*?</span>',f'<span class="badge">原六层185k · 自然生成 · 首错R{audit["first_error"]["record"]+1}</span>',s)
  s=s.replace('完整序列 ·','首错前缀 ·').replace("{name:'最终答案'","{name:'首错输出'")
  s=re.sub(r'<(?:div|p) class="intro">.*?</(?:div|p)>',f'<div class="intro">原始自然轨迹，保留首错前的全部token和首错输出；此前{audit["legal_records"]}条完整记录合法。默认定位到预测首错的行 #{audit["first_error"]["q"]}。</div>',s,flags=re.S)
  s=re.sub(r'<a href="#">搜索过程 ↗</a>','',s).replace('href="token_explorer.html"','href="/attention_long_20261031/token_explorer.html"').replace('href="token_explorer_no.html"','href="/attention_long_20261031/token_explorer_no.html"')
  s=s.replace('序列最后一个答案 token；本位置无后续记录的输出。','这里是首错输出token被消费后的位置，不属于首错前统计；本页面未展示后续生成。')
  s=re.sub(r'<div class="foot">.*?</div>',f'<div class="foot">query {ix}，原六层185k，真实自然生成前缀。首错输出位置#{audit["first_error"]["p"]}；其预测行#{audit["first_error"]["q"]}的输入仍全部合法。末尾首错token本身的attention属于错误发生后，不用于前兆统计。N编号为各图拓扑展示名。</div>',s,flags=re.S)
  s=decorate(selector(s,'base6','yes' if audit['label'] else 'no'),ix);p.with_suffix('.html').write_text(s,encoding='utf-8');validation.append(dict(index=ix,shape=d['attention_shape'],sha256=True))
 for ix,file in [(50708,'token_explorer.html'),(50951,'token_explorer_no.html')]:
  p=OLD/file;p.write_text(decorate(p.read_text(encoding='utf-8'),ix),encoding='utf-8')
 payload=dict(audits=audits,pairs=pairs,summary=summary,choices=choices,errors=[{k:e[k] for k in ['index','q','phase','sub','actual_label','expected_labels','routes','entropy','last_readout','top','edge_peak_share','edge_entropy','edge_details']} for e in errors]);(R/'comparison_data.json').write_text(json.dumps(payload,ensure_ascii=False))
 fig,axes=plt.subplots(2,2,figsize=(13,8));xs=np.arange(len(errors));error_mass=[e['routes']['graph_outgoing_shift3'][4] for e in errors];controls={p['index']:p for p in pairs if p['kind']=='early_correct_pool' and p['lag']==0 and p['control_count']};axes[0,0].plot(xs,error_mass,'o',color='#c5573c',label='First-error prediction');axes[0,0].plot([i for i,e in enumerate(errors) if e['index'] in controls],[controls[e['index']]['control_routes']['graph_outgoing_shift3'][4] for e in errors if e['index'] in controls],'s',color='#167c9d',label='Matched correct controls');axes[0,0].set(xticks=xs,xticklabels=[str(e['index']) for e in errors],ylim=(0,1),ylabel='L5 related-edge carrier mass',title='Relevant carriers are still read at first error');axes[0,0].tick_params(axis='x',rotation=45);axes[0,0].legend(fontsize=8)
 for kind,color in [('early_correct_pool','#167c9d'),('early_correct_pool_strict','#c5573c')]:
  rr=[r for r in summary if r['kind']==kind];x=[-r['lag'] for r in rr]
  for ax,key in [(axes[0,1],'primary_route_delta'),(axes[1,0],'entropy_delta'),(axes[1,1],'edge_peak_share_delta')]:
   vals=[r[key][4] if isinstance(r[key],list) else r[key] for r in rr];y=[v['mean'] if v else np.nan for v in vals];ax.plot(x,y,'-o',color=color,label=kind)
   for xx,yy,r,v in zip(x,y,rr,vals):
    if v and v['ci95']:ax.vlines(xx,*v['ci95'],color=color,alpha=.55)
    if v:ax.annotate('n='+str(v['n']),(xx,yy),textcoords='offset points',xytext=(2,5),fontsize=7,color=color)
 for ax,title in zip([axes[0,1],axes[1,0],axes[1,1]],['Phase-specific prior route: error-window minus control','L5 normalized attention entropy: paired difference','L5 within-edge peak share: paired difference']):ax.axhline(0,color='gray',ls='--',lw=.8);ax.set(title=title,xlabel='Tokens relative to first-error prediction (0)');ax.legend(fontsize=7)
 axes[1,1].clear();counts=[];bad=[]
 for k in range(5):
  zz=[e for e in events if e['stage']=='candidates' and e['remaining']==k];counts.append(len(zz));bad.append(sum(not e['legal'] for e in zz))
 axes[1,1].bar(range(5),np.array(counts)-bad,color='#167c9d',label='Legal next token');axes[1,1].bar(range(5),bad,bottom=np.array(counts)-bad,color='#c5573c',label='First illegal token')
 for k,(n,b) in enumerate(zip(counts,bad)):axes[1,1].text(k,n+3,f'{b}/{n}',ha='center',fontsize=9)
 axes[1,1].set(xlabel='Remaining legal candidates (0 = end bar)',ylabel='At-risk positions, censored at first error',title='Descriptive exposure counts; positions are correlated',ylim=(0,max(counts)*1.15));axes[1,1].legend(fontsize=8)
 for ax in axes.ravel():ax.spines[['top','right']].set_visible(False)
 fig.tight_layout();fig.savefig(R/'native_error_overview.png',dpi=170);plt.close(fig)
 assert len(errors)==10 and len(audits)==12 and all(x['first_error']['forward_matches_native'] for x in audits if x['first_error']);assert all(not a['forward_mismatch_positions'] for a in audits)
 check=dict(passed=True,queries=12,positive=sum(a['label'] for a in audits),negative=sum(not a['label'] for a in audits),first_errors=10,healthy_traces=2,first_error_types={k:sum(bool(a['first_error']) and a['first_error']['candidate_error_type']==k for a in audits) for k in ['outside_graph','not_outgoing']},all_native_argmax_match=True,first_error_prefix_semantically_legal=True,attention_files=validation,matched_rows=len(pairs))
 # bool(None) from healthy rows is explicitly excluded in count construction.
 check['first_error_types']={k:sum(bool(a['first_error']) and a['first_error']['candidate_error_type']==k for a in audits) for k in ['outside_graph','not_outgoing']}
 (R/'validation.json').write_text(json.dumps(check,indent=2));print(json.dumps(check))
if __name__=='__main__':main()
