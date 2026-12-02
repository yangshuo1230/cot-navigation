(()=>{
const button=document.createElement('button');button.id='early-stack-open';button.textContent='提前结束／栈首错';button.disabled=true;document.getElementById('model-picker')?.after(button);const timer=setInterval(()=>{if(window.tokenExplorerTest){button.disabled=false;clearInterval(timer)}},100);
const style=document.createElement('style');style.textContent=`#early-stack-dialog{width:min(1280px,95vw);max-height:90vh;overflow:auto;padding:20px;border:1px solid #bacbd8;border-radius:10px;color:#20364f}#early-stack-dialog::backdrop{background:#16334b66}#early-stack-dialog table{width:100%;border-collapse:collapse;font-size:12px}#early-stack-dialog th,#early-stack-dialog td{padding:7px;border:1px solid #dce5ed;text-align:left}#early-stack-dialog th{background:#eef4f8}#early-stack-dialog .scroll{overflow:auto}#early-stack-dialog p{line-height:1.7}#early-stack-dialog select{max-width:100%;margin:5px}#early-stack-dialog small{display:block;color:#61778a}#early-stack-dialog .head{display:flex;justify-content:space-between;gap:12px}#early-stack-dialog .bad{color:#ad4229}#early-stack-dialog .good{color:#127555}#early-stack-dialog .warning{background:#fff3dc;border:1px solid #edce91;padding:10px}`;document.head.append(style);const dialog=document.createElement('dialog');dialog.id='early-stack-dialog';document.body.append(dialog);let data, depthTracks;
const esc=x=>String(x??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const pct=x=>x==null?'—':(100*x).toFixed(1)+'%';const labels={graph_outgoing_shift2:'全部出边载体',graph_remaining_shift2:'剩余合法候选的边载体',visited_end_bar:'当前visited结束符',current_visited:'当前visited节点',history_same_node_PUSH:'同节点历史PUSH符号',history_same_node_candidates:'同节点旧候选',previous_stack:'上一记录的栈',previous_PUSH_argument:'上一PUSH参数',parent_first_visited:'对应父节点的历史visited首位置',history_roots:'历史记录roots',correct_node_occurrences:'合法节点的同名位置',wrong_node_occurrences:'原错节点的同名位置'};
const url=(ix,q,normal=false)=>'/early_stop_stack_20261107/explorer/L12_s1_'+ix+(ix===50764&&normal?'_fp32':'')+'.html#p='+q+'&l='+(ix===50667?10:12);
function navigate(href){const u=new URL(href,location.href);dialog.close();if(u.pathname===location.pathname){const h=new URLSearchParams(u.hash.slice(1));tokenExplorerTest.locate(+h.get('p'),+h.get('l'));history.replaceState(null,'',u.href)}else location.href=u.href}
button.onclick=async()=>{
 const model=document.querySelector('#model-picker select')?.value||tokenExplorerTest.data.model||'base6';
 dialog.innerHTML='<p>读取自然生成轨迹…</p>';
 dialog.showModal();
 try {
  if(model==='L12_s1'){
   data??=await load('/early_stop_stack_20261107/data.json');
   open();
  }else{
   depthTracks??=await load('/early_stop_stack_20261107/depth_tracks.json');
   openTracks(model);
  }
 }catch(e){dialog.innerHTML='<p>'+esc(e.message)+'</p><button onclick="this.closest(\'dialog\').close()">关闭</button>'}
};
async function load(path){
 const response=await fetch(path);
 if(!response.ok)throw Error('HTTP '+response.status);
 return response.json();
}
function openTracks(model){
 const base=model==='base6';
 const entries=depthTracks[model]||[];
 dialog.innerHTML='<div class="head"><h2></h2><button id="early-stack-close">关闭</button></div>'
  +'<p>展示自然生成到第一次错误的原始前缀及各层 attention 回放。</p>'
  +'<h3>候选提前结束</h3><ul id="early-stack-candidates"></ul>'
  +'<h3>栈首错</h3><ul id="early-stack-stack"></ul>';
 dialog.querySelector('h2').textContent=(base?'原六层 base · 185k':model)+' · 自然错误轨迹';
 dialog.querySelector('#early-stack-close').onclick=()=>dialog.close();
 function add(stage,label,href){
  const item=document.createElement('li');
  if(href){
   const link=document.createElement('a');
   link.href=href;
   link.textContent=label;
   link.onclick=e=>{e.preventDefault();navigate(href)};
   item.append(link);
  }else item.textContent=label;
  dialog.querySelector('#early-stack-'+stage).append(item);
 }
 if(base){
  add('candidates','query 50700 · 预测行 #2123 · 自然生成',
      '/base6_error_patterns_20261105/explorer/native_50700_2123.html#p=2123&l=6');
  add('stack','此前已审计的 N100/M150 自然生成样本中，未找到以栈错误为首错的记录。');
  return;
 }
 for(const e of entries){
  const label='query '+e.index+' · '+(e.label?'可达':'不可达')+' · R'+e.record+' · #'+e.q
   +' · '+e.native+'（应为 '+e.expected.join(' / ')+'）'+(e.native==='<STOP>'?' · 栈内自行停止':'')+(e.reproduces_native?'':' · 显式回放未复现');
  add(e.stage,label,'/early_stop_stack_20261107/explorer/'+e.file+'.html#p='+e.q+'&l='+e.shape[0]);
 }
 if(!entries.some(e=>e.stage==='stack'))
  add('stack','现有测试记录中未找到可列入的自然栈首错。');
}
function open(){const T=tokenExplorerTest;dialog.innerHTML=`<div class="head"><h2>L12 seed1 · 自然候选提前结束与栈首错</h2><button id="early-stack-close">关闭</button></div><p>7条代表自然首错：4条候选提前结束、3条栈错误，原标签正4/负3；不是新的准确率评估。6例在FP32复现，1例精度/内核路径敏感。此前历史经逐token oracle检查合法，未选接近上下文上限的强制STOP作为栈案例。</p><label>首错实例<select id="early-stack-case"></select></label><label>查看位置<select id="early-stack-position"></select></label><button id="early-stack-go">打开这条attention轨迹</button><p id="early-stack-info"></p><p id="early-stack-precision"></p><div id="early-stack-specific"></div><h3>所有层的当前token读取路线</h3><p><small>原始attention权重，未在展示组内归一化；路线可能重叠。“剩余/正确”标签使用oracle，只作诊断，不是模型额外输入。具体每个来源token请打开轨迹使用原浏览器逐层回溯。</small></p><div id="early-stack-routes" class="scroll"></div><h3>当前接收位置的组件干预</h3><p><small>只改一层、一个q；本层后续FFN及后层自然重算，历史缓存恢复原版。绿=下一token合法；随机只取一个等范数方向。正常结束控制只补测L8–L12，空白是未测。</small></p><div class="scroll"><table><thead><tr><th>层</th><th>删attention</th><th>attention×0.5</th><th>attention随机</th><th>删FFN</th><th>FFN×0.5</th><th>FFN随机</th><th>同query语义供体 A / F</th></tr></thead><tbody id="early-stack-components"></tbody></table></div><details><summary>按历史／边／分隔符路线删value的结果（L8–L12）</summary><div class="scroll"><table><thead><tr><th>层</th><th>读取路线</th><th>删贡献后</th><th>等范数随机</th></tr></thead><tbody id="early-stack-deletions"></tbody></table></div></details><p>初步发现：4例候选提前结束仍在L10/L11读取相关边；删除L12 visited结束符贡献可恢复其中3例，随机为0/4，但也会破坏1/4正常候选结束控制。它是局部停止竞争证据，不是可靠修复算法。另1例回访更依赖L11 FFN。栈错节点与栈提前结束的敏感路线不同，不能一并归为长度计数失灵。</p>`;
const $=x=>dialog.querySelector('#'+x);$('early-stack-close').onclick=()=>dialog.close();for(const c of data.selection.cases)$('early-stack-case').add(new Option(c.title+' · '+c.index+(c.index===50764?'【精度敏感】':''),c.index));$('early-stack-case').value=data.selection.cases.some(c=>c.index===T.data.summary.index)?T.data.summary.index:data.selection.cases[0].index;let choices=[];
function positions(){const c=data.selection.cases.find(c=>c.index===+$('early-stack-case').value);choices=[{index:c.index,q:c.first_error.q,kind:'首错预测行',normal:false}];for(const x of c.controls)if(!choices.some(z=>z.index===x.index&&z.q===x.q))choices.push({index:x.index,q:x.q,kind:({matched:'状态匹配正常续写',same_query:'同query先前正常续写',semantic_donor:'同输入且输出目标一致的供体'})[x.kind],normal:true,matching:x.matching});if(c.end_control)choices.push({index:c.end_control.index,q:c.end_control.q,kind:'正常结束控制',normal:true});$('early-stack-position').replaceChildren();for(let i=0;i<choices.length;i++)$('early-stack-position').add(new Option(choices[i].kind+' · '+choices[i].index+' #'+choices[i].q,i));render()}
const cell=r=>!r?'—':`<span class="${r.legal?'good':'bad'}">${esc(r.prediction)}</span><small>合法集合概率 ${pct(r.prob_allowed)}</small>`;
function render(){const choice=choices[+$('early-stack-position').value],c=data.selection.cases.find(c=>c.index===+$('early-stack-case').value),d=data.diagnostics.find(d=>d.index===choice.index&&d.q===choice.q);if(!d)throw Error('Missing position diagnostic');const rr=data.results.filter(r=>r.index===d.index&&r.q===d.q);$('early-stack-info').textContent=`当前展示 ${choice.kind}：query ${d.index}，R${d.record}，q #${d.q}。${d.phase} / ${d.sub}，已输出 ${d.field_progress} 项，仍应输出 ${d.remaining} 项。当前token ${d.input}；合法下一token [${d.expected.join(', ')}]；原生 ${d.native_prediction}，FP32回放 ${d.replay_prediction}。本字段已打印 [${d.printed_field.join(', ')}]。${d.stage==='stack'?'正确栈 ['+d.correct_stack.join(', ')+']。':''}${choice.matching?'与首错匹配：'+Object.entries(choice.matching).map(([k,v])=>k+' '+(v?'相同':'不同')).join('；')+'。':''}`;
const sensitive=c.index===50764&&!choice.normal;$('early-stack-precision').className=sensitive?'warning':'';$('early-stack-precision').innerHTML=sensitive?`<b>精度/内核敏感：此处FP32原错未复现，下面FP32合法输出不能算“修复”。</b><br>缓存与BF16显式attention输出N57；FP32输出N59；BF16 fused整前缀也输出N59。主矩阵为复现原错的BF16显式attention路径，不能声称逐算子复原了原生compiled生成。<button id="early-stack-fp32">打开FP32对照矩阵</button>`:'';if(sensitive)$('early-stack-fp32').onclick=()=>navigate('/early_stop_stack_20261107/explorer/L12_s1_50764_fp32.html#p=903&l=12');
const specific=$('early-stack-specific');specific.innerHTML='';if(d.index===50667&&d.q===806&&data.stack_sources){const source=data.stack_sources;specific.innerHTML=`<p><b>定向复查：相同字面 N15，实际来自不同历史栈状态。</b>下面各载体是历史 visited 首位置；L10 在当前接收行读取它们，L8 在各历史位置强读对应的栈顶。中间有残差和FFN，不能把两层权重相乘当作因果贡献。</p><div class="scroll"><table><thead><tr><th>历史载体（点击查看其L8）</th><th>L10读取</th><th>该载体L8主要读取</th></tr></thead><tbody>${source.keys.map(k=>`<tr><td><button data-root="${k.position}">#${k.position} ${esc(k.token)} · R${k.record}</button></td><td>${pct(k.L10_weight)}</td><td>#${k.L8_source} ${esc(k.L8_source_token)} · ${pct(k.L8_weight)}</td></tr>`).join('')}</tbody></table></div><p>删掉两个旧 N30 状态载体：N30→N31，正确概率 2.95%→99.9%；单删 N31 载体仍错。用 N31 载体的 value 替换两条 N30 来源，保持原权重，恢复 N31。删除/替换的等范数随机各 2/8 次恢复；是同一接收位置的重复控制。</p>`;for(const b of specific.querySelectorAll('[data-root]'))b.onclick=()=>navigate('/early_stop_stack_20261107/explorer/L12_s1_50667.html#p='+b.dataset.root+'&l=8')}
if(d.index===50519&&d.q===1247)specific.innerHTML='<p><b>同一query的 #1108 是正常结束对照：</b>已打印的19个栈节点完全相同，都是N94结尾；#1108在PUSH后应结束，#1247在POP后还应输出N95。L12 attention减半使两者都正确；整块删掉则修复#1247但破坏正常#1108。</p>';
const routes=d.stage==='candidates'?['graph_outgoing_shift2','graph_remaining_shift2','visited_end_bar','history_same_node_PUSH','history_same_node_candidates']:['previous_stack','previous_PUSH_argument','parent_first_visited','history_roots','correct_node_occurrences','wrong_node_occurrences'];$('early-stack-routes').innerHTML='<table><thead><tr><th>层</th>'+routes.map(k=>'<th>'+esc(labels[k])+'</th>').join('')+'</tr></thead><tbody>'+Array.from({length:12},(_,l)=>'<tr><td>L'+(l+1)+'</td>'+routes.map(k=>'<td>'+pct(d.route_mass[k]?.[l])+(sensitive&&d.native_precision_route_mass?'<small>BF16 '+pct(d.native_precision_route_mass[k]?.[l])+'</small>':'')+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
$('early-stack-components').innerHTML=Array.from({length:12},(_,i)=>{const layer=i+1;return '<tr><td>L'+layer+'</td>'+['attention','ffn'].map(component=>['zero','half','norm_random'].map(condition=>'<td>'+cell(rr.find(r=>r.layer===layer&&r.component===component&&r.condition===condition))+'</td>').join('')).join('')+'<td>'+['attention','ffn'].map(component=>cell(rr.find(r=>r.layer===layer&&r.component===component&&r.condition==='semantic_donor'))).join(' / ')+'</td></tr>'}).join('');
$('early-stack-deletions').innerHTML=rr.filter(r=>r.condition==='delete_route').map(r=>'<tr><td>L'+r.layer+'</td><td>'+esc(labels[r.route]||r.route)+'</td><td>'+cell(r)+'</td><td>'+cell(rr.find(z=>z.layer===r.layer&&z.route===r.route&&z.condition==='route_random'))+'</td></tr>').join('');$('early-stack-go').onclick=()=>navigate(url(choice.index,choice.q,choice.normal));window.earlyStackTest={data,dialog,choice,diagnostic:d,render,positions};}
$('early-stack-case').onchange=positions;$('early-stack-position').onchange=render;positions();}
})();
