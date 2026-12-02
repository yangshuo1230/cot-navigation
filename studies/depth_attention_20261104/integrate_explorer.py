"""Add current depth models to the original token explorer UI."""
import sys,json,re,gzip,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;OLD=R.parent/'attention_long_20261031';sys.path.insert(0,str(OLD));import build as old
MODELS=['base6']+[f'L{d}_s{s}' for d in [3,6,9,12] for s in [0,1]]
def selector(s,current,case):
 options=''.join(f'<option value="{m}"'+(' selected' if m==current else '')+'>'+('原六层 base · 185k' if m=='base6' else m+' · 1M')+'</option>' for m in MODELS)
 nav=f'''<label id="model-picker">模型 <select onchange="location.href=(this.value==='base6'?'/attention_long_20261031/token_explorer{'_no' if case=='no' else ''}.html':'/depth_attention_20261104/explorer/'+this.value+'_{case}.html')">{options}</select></label>'''
 s=re.sub(r'<label id="model-picker">.*?</label>','',s);return s.replace('<div class="toolbar">','<div class="toolbar">'+nav,1)
def main():
 old.LOADER=old.LOADER.replace("Uint8Array.from(atob('__PACKED__'),c=>c.charCodeAt(0))","new Uint8Array(await (await fetch('__PACKED__')).arrayBuffer())").replace('6*N*N','D.attention_shape[0]*N*N').replace('length:6','length:D.attention_shape[0]')
 validation=[]
 for m in MODELS[1:]:
  for case in ['yes','no']:
   name=m+'_'+case;p=R/'explorer'/name;data=json.loads(p.with_suffix('.json').read_text(encoding='utf-8'));raw=gzip.decompress(Path(str(p)+'.attention.f32.gz').read_bytes());assert hashlib.sha256(raw).hexdigest()==data['attention_sha256'];a=np.frombuffer(raw,dtype='<f4').reshape(data['attention_shape']);assert np.allclose(a.sum(-1),1,atol=4e-6)
   data['animation_url']='#';s=old.explorer(data,name+'.attention.f32.gz',case);depth=data['attention_shape'][0]
   s=s.replace('Math.min(6,','Math.min(D.attention_shape[0],').replace('state.l===6','state.l===D.attention_shape[0]').replace('attentionLayer<=6','attentionLayer<=D.attention_shape[0]').replace('l<=6','l<=D.attention_shape[0]')
   s=s.replace('locate(D.default_position,4)','locate(D.default_position,Math.min(4,D.attention_shape[0]))')
   s=s.replace('已到 L6；模型没有第7层attention。','已到最后一层；模型没有更高层attention。')
   s=re.sub(r'<span class="badge">.*?</span>',f'<span class="badge">{m} · 完整参考 CoT · 非自由生成</span>',s)
   s=s.replace('N100 / 150边','N100 / 200边').replace('实际生成 CoT','参考 CoT').replace('整个模型最终输出','参考轨迹下一 token 为')
   s=s.replace('href="token_explorer.html"',f'href="{m}_yes.html"').replace('href="token_explorer_no.html"',f'href="{m}_no.html"').replace('YES长实例','可达参考轨迹').replace('NO穷尽实例','不可达参考轨迹')
   s=re.sub(r'<a href="#">搜索过程 ↗</a>','',s)
   s=re.sub(r'<div class="foot">.*?</div>',f'<div class="foot">{m}，最终1M步。困难图 N100/M200，query {data["summary"]["index"]}。所有新模型使用相同参考轨迹，完整FP32 attention；不代表该模型自由生成了这条轨迹。N01…N100为拓扑节点名。</div>',s,flags=re.S)
   s=selector(s,m,case)
   if m=='L12_s1':s=s.replace('</html>','<script src="/visited_l10_l12_20261105/explorer.js?v=20261105"></script><script src="/visited_missing_push_20261106/explorer.js?v=20261106"></script><script src="/candidate_routes_20261106/explorer.js?v=20261106"></script></html>')
   s=s.replace('</html>','<script src="/depth_causal_20261105/explorer_causal.js?v=20261105"></script><script src="/depth_seed_metrics_20261106/explorer.js?v=20261106"></script><script src="/early_stop_stack_20261107/explorer.js?v=20261107b"></script></html>');p.with_suffix('.html').write_text(s,encoding='utf-8');validation.append(dict(model=m,case=case,shape=data['attention_shape'],sha256_verified=True))
 for case,file in [('yes','token_explorer.html'),('no','token_explorer_no.html')]:
  p=OLD/file;s=selector(p.read_text(encoding='utf-8'),'base6',case)
  tag='<script src="/early_stop_stack_20261107/explorer.js?v=20261107b"></script>'
  p.write_text(s if tag in s else s.replace('</html>',tag+'</html>'),encoding='utf-8')
 (R/'explorer_validation.json').write_text(json.dumps(validation,indent=2));print('Integrated',len(validation),'model/case pages')
if __name__=='__main__':main()
