import {spawn} from 'node:child_process';
import {mkdir,writeFile} from 'node:fs/promises';
import {createServer} from 'node:net';
const root='G:/CoT/visited_l10_l12_20261105';
const port=await new Promise(resolve=>{const s=createServer();s.listen(0,'127.0.0.1',()=>{const p=s.address().port;s.close(()=>resolve(p))})});
await mkdir(root+'/qa_profile',{recursive:true});
const proc=spawn('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',['--headless=new','--disable-gpu','--no-first-run','--remote-debugging-port='+port,'--user-data-dir='+root+'/qa_profile','about:blank'],{windowsHide:true,stdio:'ignore'});let ws;
try{
 let tabs;for(let i=0;i<50;i++){try{tabs=await(await fetch(`http://127.0.0.1:${port}/json/list`)).json();if(tabs.length)break}catch{}await new Promise(r=>setTimeout(r,200))}
 ws=new WebSocket(tabs.find(t=>t.type==='page').webSocketDebuggerUrl);await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject});
 let seq=0;const pending=new Map(),errors=[];ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id){const p=pending.get(d.id);pending.delete(d.id);d.error?p.reject(d.error):p.resolve(d.result)}else if(d.method==='Runtime.exceptionThrown')errors.push(d.params.exceptionDetails)};
 const call=(method,params={})=>new Promise((resolve,reject)=>{const id=++seq;pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}))});
 const evaluate=async expression=>{const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value};
 await call('Runtime.enable');await call('Page.enable');await call('Emulation.setDeviceMetricsOverride',{width:1440,height:1150,deviceScaleFactor:1,mobile:false});
 const results=[];
 for(const caseName of ['no','yes']){
 await call('Page.navigate',{url:'http://127.0.0.1:8765/depth_attention_20261104/explorer/L12_s1_'+caseName+'.html'});
 for(let i=0;i<150;i++){if(await evaluate('Boolean(window.tokenExplorerTest && document.getElementById("visited-ablation-open") && !document.getElementById("visited-ablation-open").disabled)'))break;await new Promise(r=>setTimeout(r,100))}
 const result=await evaluate(`(async()=>{document.getElementById('visited-ablation-open').click();for(let i=0;i<100;i++){if(window.visitedAblationTest)break;await new Promise(r=>setTimeout(r,100))}const V=visitedAblationTest;if(V.data.summary.validation.conditions!==1255)throw Error('Missing conditions');const q=document.getElementById('visited-q');let checks=0;for(const opt of q.options){q.value=opt.value;q.dispatchEvent(new Event('change'));if(document.querySelectorAll('#visited-rows tr').length<13)throw Error('Missing rows');for(const sub of ['all','pattern'])for(const label of ['all','0','1']){document.getElementById('visited-subset').value=sub;document.getElementById('visited-label').value=label;document.getElementById('visited-label').dispatchEvent(new Event('change'));if(document.querySelectorAll('#visited-aggregate tr').length<10)throw Error('Missing aggregate');checks++}}q.value=V.data.rows.some(r=>r.q===1123)?1123:1287;q.dispatchEvent(new Event('change'));document.getElementById('visited-label').value='all';document.getElementById('visited-label').dispatchEvent(new Event('change'));return {query:V.data.rows[0].index,positions:q.options.length,checks,info:document.getElementById('visited-info').innerText,firstRow:document.querySelector('#visited-rows tr').innerText}})()`);
 results.push(result);const shot=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});await writeFile(root+'/preview_'+caseName+'.png',Buffer.from(shot.data,'base64'));
 const jump=await evaluate(`(()=>{const b=document.querySelector('#visited-rows [data-jump]'),p=+b.dataset.jump;b.click();return {p,actual:tokenExplorerTest.state().p,closed:!visitedAblationTest.dialog.open}})()`);if(jump.p!==jump.actual||!jump.closed)throw Error('Jump failed');
 }
 await call('Emulation.setDeviceMetricsOverride',{width:430,height:932,deviceScaleFactor:1,mobile:true});await evaluate("document.getElementById('visited-ablation-open').click()");await new Promise(r=>setTimeout(r,400));const mobile=await evaluate('({viewport:innerWidth,body:document.body.scrollWidth,dialog:document.getElementById("visited-dialog").getBoundingClientRect().width})');if(mobile.body>432||mobile.dialog>432)throw Error('Overflow '+JSON.stringify(mobile));if(errors.length)throw Error(JSON.stringify(errors));await writeFile(root+'/browser_validation.json',JSON.stringify({passed:true,results,mobile,errors},null,2));console.log(JSON.stringify({passed:true,results,mobile}));
}finally{ws?.close();proc.kill()}
