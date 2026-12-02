import {spawn} from 'node:child_process';
import {mkdir,writeFile} from 'node:fs/promises';
import {createServer} from 'node:net';
const root='G:/CoT/depth_seed_metrics_20261106';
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
 for(const caseName of ['L3_s0_yes','L6_s1_no','L9_s0_yes','L12_s1_no']){
 await call('Page.navigate',{url:'http://127.0.0.1:8765/depth_attention_20261104/explorer/'+caseName+'.html'});
 for(let i=0;i<150;i++){if(await evaluate('Boolean(window.tokenExplorerTest && document.getElementById("depth-metrics-open") && !document.getElementById("depth-metrics-open").disabled)'))break;await new Promise(r=>setTimeout(r,100))}
 const result=await evaluate(`(async()=>{document.getElementById('depth-metrics-open').click();for(let i=0;i<100;i++){if(window.depthSeedMetricsTest)break;await new Promise(r=>setTimeout(r,100))}const T=depthSeedMetricsTest;if(T.models.length!==8||document.querySelectorAll('#depth-metrics-dialog tbody tr').length!==16)throw Error('Missing models');const row=document.querySelector('#depth-metrics-dialog tr.current');if(!row)throw Error('Missing current model');if(T.models.some(m=>m.metrics.n!==512||m.metrics.invalid_positive||m.metrics.invalid_negative))throw Error('Unexpected population');return {current:T.current,models:T.models.length,currentRow:row.innerText}})()`);
 results.push(result);const shot=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});await writeFile(root+'/preview_'+caseName+'.png',Buffer.from(shot.data,'base64'));

 }
 await call('Emulation.setDeviceMetricsOverride',{width:430,height:932,deviceScaleFactor:1,mobile:true});await evaluate("document.getElementById('depth-metrics-open').click()");await new Promise(r=>setTimeout(r,400));const mobile=await evaluate('({viewport:innerWidth,body:document.body.scrollWidth,dialog:document.getElementById("depth-metrics-dialog").getBoundingClientRect().width})');if(mobile.body>432||mobile.dialog>432)throw Error('Overflow '+JSON.stringify(mobile));if(errors.length)throw Error(JSON.stringify(errors));await writeFile(root+'/browser_validation.json',JSON.stringify({passed:true,results,mobile,errors},null,2));console.log(JSON.stringify({passed:true,results,mobile}));
}finally{ws?.close();proc.kill()}

