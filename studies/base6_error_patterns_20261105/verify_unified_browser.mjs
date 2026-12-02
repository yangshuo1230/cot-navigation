import {spawn} from 'node:child_process';
import {mkdir,writeFile} from 'node:fs/promises';
import {createServer} from 'node:net';
const root='G:/CoT/base6_error_patterns_20261105';
const port=await new Promise(resolve=>{const s=createServer();s.listen(0,'127.0.0.1',()=>{const p=s.address().port;s.close(()=>resolve(p))})});
await mkdir(root+'/qa_unified_profile',{recursive:true});
const proc=spawn('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',['--headless=new','--disable-extensions','--disable-gpu','--no-first-run','--remote-debugging-port='+port,'--user-data-dir='+root+'/qa_unified_profile','about:blank'],{windowsHide:true,stdio:'ignore'});let ws;
try{
 let tabs;for(let i=0;i<50;i++){try{tabs=await(await fetch(`http://127.0.0.1:${port}/json/list`)).json();if(tabs.length)break}catch{}await new Promise(r=>setTimeout(r,200))}
 ws=new WebSocket(tabs.find(t=>t.type==='page').webSocketDebuggerUrl);await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject});let seq=0;const pending=new Map(),errors=[];ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id){const p=pending.get(d.id);pending.delete(d.id);d.error?p.reject(d.error):p.resolve(d.result)}else if(d.method==='Runtime.exceptionThrown')errors.push(d.params.exceptionDetails)};
 const call=(method,params={})=>new Promise((resolve,reject)=>{const id=++seq;pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}))});const evaluate=async expression=>{const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value};

 await call('Runtime.enable');await call('Page.enable');await call('Emulation.setDeviceMetricsOverride',{width:1440,height:1100,deviceScaleFactor:1,mobile:false});
 const pause=ms=>new Promise(r=>setTimeout(r,ms));
 const cs=await(await fetch('http://127.0.0.1:8765/base6_error_patterns_20261105/trajectory_choices.json')).json();
 const results=[];
 for(const c of cs.filter(c=>c.trace_key)){
  await call('Page.navigate',{url:'http://127.0.0.1:8765'+c.url+'?v=qa-unified'});
  let ready=false;for(let i=0;i<1200;i++){if(await evaluate('Boolean(document.getElementById("loading")?.textContent.includes("失败"))'))throw Error(await evaluate('document.getElementById("loading").textContent'));if(await evaluate('Boolean(window.tokenExplorerTest)')){ready=true;break}await pause(100)}
  if(!ready)throw Error('Loading failed '+c.url+' '+await evaluate('document.getElementById("loading")?.textContent'));
  const r=await evaluate(`(()=>{const T=tokenExplorerTest,D=T.data,q=D.error.q;const opts=[...document.querySelectorAll('#natural-case-picker option')];if(opts.length!==18)throw Error('Missing choices');if(document.getElementById('field-errors-open')||document.getElementById('attention-trace-open'))throw Error('Separate error buttons remain');const layers=[];for(let l=1;l<=6;l++){T.locate(q,l);const rows=T.items();const sum=rows.reduce((s,r)=>s+r.w,0);if(Math.abs(sum-1)>2e-6)throw Error('Incomplete row');const top=rows.slice().sort((a,b)=>b.w-a.w)[0];layers.push({l,p:top.p,w:top.w});T.follow(top);if(T.state().p!==top.p||T.state().l!==l-1)throw Error('Follow failed')}T.locate(q,5);T.setDirection('down');T.setDirection('up');if(!document.getElementById('prediction').textContent.includes(D.error.prediction_name))throw Error('Wrong prediction missing');return {index:D.summary.index,q,tokens:D.labels.length,layers,choices:opts.length,prediction:document.getElementById('prediction').textContent}})()`);
  const [mode,ix,q]=c.trace_key.split(':');const trace=await(await fetch(`http://127.0.0.1:8765/base6_error_patterns_20261105/traces/${mode}_${ix}_${q}.json`)).json();
  for(const row of r.layers){if(row.p!==trace.layers[row.l-1][r.q][0][0]||Math.abs(row.w-trace.layers[row.l-1][r.q][1][0])>2e-5)throw Error('Trace mismatch')}
  results.push(r);
  if(r.index===50906){const shot=await call('Page.captureScreenshot',{format:'png'});await writeFile(root+'/unified_preview.png',Buffer.from(shot.data,'base64'))}
 }
 // Old links now enter the standard explorer directly.
 await call('Page.navigate',{url:'http://127.0.0.1:8765/attention_long_20261031/token_explorer.html?v=qa-unified#errors=1&trajectory=1&traceCase=native%3A50733%3A925'});
 let redirected=false;for(let i=0;i<400;i++){if(await evaluate('location.pathname.includes("native_50733_925")&&Boolean(window.tokenExplorerTest)')){redirected=true;break}await pause(100)}if(!redirected)throw Error('Old link not redirected');
 await call('Emulation.setDeviceMetricsOverride',{width:430,height:932,deviceScaleFactor:1,mobile:true});
 const mobile=await evaluate('({body:document.body.scrollWidth,viewport:innerWidth})');if(mobile.body>432)throw Error('Mobile overflow');
 if(errors.length)throw Error(JSON.stringify(errors));
 await writeFile(root+'/unified_browser_validation.json',JSON.stringify({passed:true,results,redirected,mobile,errors},null,2));console.log(JSON.stringify({passed:true,cases:results.length,redirected,mobile}));
}finally{ws?.close();proc.kill()}
