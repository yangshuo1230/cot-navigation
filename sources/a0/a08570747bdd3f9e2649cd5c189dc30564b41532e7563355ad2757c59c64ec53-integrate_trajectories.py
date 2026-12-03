"""Put measured error prefixes in the standard token explorer selector."""
from pathlib import Path
import json,re
R=Path(__file__).resolve().parent
ROOT=R.parent
OUT=R/'explorer';OUT.mkdir(exist_ok=True)
template=(ROOT/'attention_long_20261031/token_explorer.html').read_text(encoding='utf-8')
cases=json.loads((R/'trace_manifest.json').read_text(encoding='utf-8'))['cases']
audits=json.loads((ROOT/'base6_natural_errors_20261105/audits.json').read_text(encoding='utf-8'))
choices=[]
for a in audits:
    url=('/attention_long_20261031/token_explorer.html' if a['label'] else '/attention_long_20261031/token_explorer_no.html') if a['full_healthy'] else f"/base6_natural_errors_20261105/explorer/{a['index']}.html"
    choices.append(dict(url=url,title=f"{a['index']} · 自然生成 · {'完整合法' if a['full_healthy'] else '候选首错'} · {'可达' if a['label'] else '不可达'}"))
for case in cases:
    stem=f"{case['mode']}_{case['index']}_{case['q']}"
    d=json.loads((R/'traces'/f'{stem}.json').read_text(encoding='utf-8'))
    n=case['q']+1
    labels=d['labels'][:n];info=d['info'][:n]
    records=[{**r,'record':r['record']+1} for r in d['records'] if r['end']<=n]
    # Render the unfinished current record too, without inventing future fields.
    if info[-1]['record']>=len(records):
        ri=info[-1]['record'];ps=[p for p in range(d['prompt_len'],n) if info[p]['record']==ri]
        vals=lambda role:[labels[p] for p in ps if info[p]['role']==role]
        bars=[p for p in ps if labels[p]=='|']
        records.append(dict(record=ri+1,start=min(ps),end=n,a=bars[0] if bars else n,b=bars[1] if len(bars)>1 else n,c=bars[2] if len(bars)>2 else n,stack=vals('stack'),visited=vals('visited'),candidates=vals('candidates'),action='未完成',argument=None))
    names=[f'N{i+1:02d}' for i in range(100)]
    graph=dict(labels=names,edges=[[names.index(labels[p+1]),names.index(labels[p+2])] for p in range(0,d['prompt_len']-4,3)])
    summary=dict(index=d['index'],records=len(records),max_depth=max(len(r['stack']) for r in records),pushes=sum(r['action']=='PUSH' for r in records),pops=sum(r['action']=='POP' for r in records),visited=max(len(r['visited']) for r in records))
    data=dict(labels=labels,raw_ids=d['raw_ids'][:n],info=info,prompt_len=d['prompt_len'],records=records,graph=graph,source=labels[d['prompt_len']-3],target=labels[d['prompt_len']-2],default_position=case['q'],summary=summary,attention_shape=[6,n,n],checkpoint_sha256=d['sha256'],error=d['error'],prefix_mode=case['mode'],animation_url='#')
    s=re.sub(r'^const D=.*?;\s*$',lambda _: 'const D='+json.dumps(data,ensure_ascii=False,separators=(',',':'))+",$=id=>document.getElementById(id),NS='http://www.w3.org/2000/svg';",template,flags=re.M)
    s=re.sub(r'^const packed=.*?;\s*$',f"const packed=new Uint8Array(await (await fetch('{stem}.attention.f32.gz')).arrayBuffer());",s,flags=re.M)
    # Keep a Float32Array view per row instead of duplicating hundreds of MB as JS numbers.
    s=s.replace('Array.from(flat.subarray((l*N+q)*N,(l*N+q+1)*N))','flat.subarray((l*N+q)*N,(l*N+q+1)*N)')
    # Typed-array map cannot return objects: convert only the selected row.
    s=s.replace('D.attention[state.l-1][state.p].slice(0,state.p+1).map','Array.from(D.attention[state.l-1][state.p].subarray(0,state.p+1)).map')
    s=s.replace('D.attention[attentionLayer-1][state.p].slice(0,state.p+1).map','Array.from(D.attention[attentionLayer-1][state.p].subarray(0,state.p+1)).map')
    mode='自然生成前缀' if case['mode']=='native' else '合法参考前缀 · 单步预测（非自然生成）'
    s=re.sub(r'<span class="badge">.*?</span>',f'<span class="badge">原六层185k · {mode}</span>',s)
    s=re.sub(r'<p class="intro">.*?</p>',f'<p class="intro">query {d["index"]} · {mode} · {case["title"]}。完整逐token、逐层FP32 attention；默认在错误预测行 #{case["q"]}，不含错误输出之后的状态。</p>',s)
    s=re.sub(r'完整序列 · \d+ tokens',f'完整前缀 · {n} tokens',s)
    s=s.replace("{name:'最终答案',lo:D.labels.length-1,hi:D.labels.length}","{name:'当前预测位置',lo:D.labels.length-1,hi:D.labels.length}")
    s=s.replace("?'图的查询':'实际生成 CoT'","?'图的查询':'CoT 前缀'")
    s=s.replace("function render(){state.sort=", "function render(){state.sort=")
    s=s.replace('renderContext();renderComparison();',"$('focus-scope').textContent=state.p<D.prompt_len?'输入提示':(D.prefix_mode==='native'?'自然生成前缀':'合法参考前缀');if(state.p===D.error.q){$('prediction').textContent=`此位置消费 ${label(state.p)} → 模型实际预测 ${D.error.prediction_name}；合法下一token：${D.error.expected_names.join(' ')}。`;$('focus-description').textContent+=` · 实际预测 ${D.error.prediction_name} · 合法下一token ${D.error.expected_names.join(' ')}`;}renderContext();renderComparison();")
    s=re.sub(r'document.getElementById\("loading"\).textContent="[^"]*"\+e.message;console.error\(e\)', 'console.error(e);const box=document.getElementById("loading")||document.body.appendChild(document.createElement("p"));box.id="loading";box.textContent="加载失败："+e.message',s)
    s=s.replace('href="search_animation.html"','href="/attention_long_20261031/search_animation.html"').replace('href="token_explorer.html"','href="/attention_long_20261031/token_explorer.html"').replace('href="token_explorer_no.html"','href="/attention_long_20261031/token_explorer_no.html"')
    (OUT/f'{stem}.html').write_text(s,encoding='utf-8')
    (OUT/f'{stem}.json').write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')
    choices.append(dict(url=f'/base6_error_patterns_20261105/explorer/{stem}.html',title=f"{case['index']} · {mode} · {case['title']}",trace_key=f"{case['mode']}:{case['index']}:{case['q']}",q=case['q']))
(R/'trajectory_choices.json').write_text(json.dumps(choices,ensure_ascii=False),encoding='utf-8')
pages=[ROOT/'attention_long_20261031/token_explorer.html',ROOT/'attention_long_20261031/token_explorer_no.html']+list((ROOT/'base6_natural_errors_20261105/explorer').glob('*.html'))+list(OUT.glob('*.html'))
for p in pages:
    s=p.read_text(encoding='utf-8')
    s=re.sub(r'<script src="/base6_error_patterns_20261105/(?:errors|trace_view|trajectory_nav)\.js[^"<>]*"></script>','',s)
    options=''.join(f'<option value="{c["url"]}?v=unified-20261106"'+(' selected' if c['url']==('/'+p.relative_to(ROOT).as_posix()) else '')+'>'+c['title']+'</option>' for c in choices)
    s=re.sub(r'<label id="natural-case-picker">.*?</label>','<label id="natural-case-picker">轨迹 <select onchange="location.href=this.value">'+options+'</select></label>',s)
    s=s.replace('</html>','<script src="/base6_error_patterns_20261105/trajectory_nav.js?v=unified-20261106"></script></html>')
    if 'id="unified-selector-style"' not in s:s=s.replace('</style>','</style><style id="unified-selector-style">#natural-case-picker{max-width:100%}#natural-case-picker select{max-width:min(420px,85vw)}@media(max-width:550px){.toolbar label{max-width:100%}.toolbar select{max-width:85vw}}</style>',1)
    p.write_text(s,encoding='utf-8')
print(json.dumps(dict(pages=len(pages),trajectories=len(choices),new_cases=len(cases))))
