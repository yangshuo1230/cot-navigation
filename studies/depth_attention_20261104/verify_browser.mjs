import {spawn} from 'node:child_process';
import {mkdir,writeFile} from 'node:fs/promises';
import {createServer} from 'node:net';
const root='G:/CoT/depth_attention_20261104';
const port=await new Promise(resolve=>{const s=createServer();s.listen(0,'127.0.0.1',()=>{const p=s.address().port;s.close(()=>resolve(p))})});
await mkdir(root+'/qa_profile',{recursive:true});
const proc=spawn('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',['--headless=new','--disable-gpu','--no-first-run','--remote-debugging-port='+port,'--user-data-dir='+root+'/qa_profile','about:blank'],{windowsHide:true,stdio:'ignore'});let ws;
try{
 let tabs;for(let i=0;i<50;i++){try{tabs=await(await fetch(`http://127.0.0.1:${port}/json/list`)).json();if(tabs.length)break}catch{}await new Promise(r=>setTimeout(r,200))}
 ws=new WebSocket(tabs.find(t=>t.type==='page').webSocketDebuggerUrl);await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject});
 let seq=0;const pending=new Map(),errors=[];ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id){const p=pending.get(d.id);pending.delete(d.id);d.error?p.reject(d.error):p.resolve(d.result)}else if(d.method==='Runtime.exceptionThrown')errors.push(d.params.exceptionDetails)};
 const call=(method,params={})=>new Promise((resolve,reject)=>{const id=++seq;pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}))});
 const evaluate=async expression=>{const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value};
 await call('Runtime.enable');await call('Page.enable');await call('Emulation.setDeviceMetricsOverride',{width:1440,height:1150,deviceScaleFactor:1,mobile:false});await call('Page.navigate',{url:'http://127.0.0.1:8765/depth_attention_20261104/comparison.html'});
 for(let i=0;i<100;i++){if(await evaluate('Boolean(window.depthTest)'))break;await new Promise(r=>setTimeout(r,100))}
 const result=await evaluate(`(()=>{let checks=0,D=depthTest.data;for(let p of D.phases)for(let c of ['all','0','1']){document.getElementById('p').value=p;document.getElementById('c').value=c;depthTest.render();let rows=document.querySelectorAll('#body tr');if(rows.length!==8)throw Error('models');for(let r of rows)if(r.children.length!==13)throw Error('layers');checks++}document.getElementById('p').value='candidate_init_fresh';document.getElementById('c').value='all';depthTest.render();return {models:D.models.length,phases:D.phases.length,views:checks}})()`);if(errors.length)throw Error(JSON.stringify(errors));const shot=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});await writeFile(root+'/control_preview.png',Buffer.from(shot.data,'base64'));
 await call('Emulation.setDeviceMetricsOverride',{width:430,height:932,deviceScaleFactor:1,mobile:true});const mobile=await evaluate('({viewport:innerWidth,body:document.body.scrollWidth})');if(mobile.viewport!==430||mobile.body>431)throw Error('Overflow '+JSON.stringify(mobile));await writeFile(root+'/browser_validation.json',JSON.stringify({passed:true,result,mobile,errors},null,2));console.log(JSON.stringify({passed:true,result,mobile}));
}finally{ws?.close();proc.kill()}
