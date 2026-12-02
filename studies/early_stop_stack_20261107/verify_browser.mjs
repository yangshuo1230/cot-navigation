import {spawn} from 'node:child_process';
import {mkdir,writeFile} from 'node:fs/promises';
import {createServer} from 'node:net';
const root='G:/CoT/early_stop_stack_20261107';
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
 const pages=['/attention_long_20261031/token_explorer.html','/depth_attention_20261104/explorer/L12_s1_no.html',...['50648','50844','50982','50549','50667','50764','50519','50764_fp32','50523','50701'].map(id=>'/early_stop_stack_20261107/explorer/L12_s1_'+id+'.html')];
 for(const page of pages){
 await call('Page.navigate',{url:'http://127.0.0.1:8765'+page});let ready=false;
 for(let i=0;i<180;i++){if(await evaluate('Boolean(window.tokenExplorerTest && document.getElementById("early-stack-open") && !document.getElementById("early-stack-open").disabled)')){ready=true;break}await new Promise(r=>setTimeout(r,100))}
 if(!ready)throw Error('Page not ready: '+page);
 const result=await evaluate(`(async()=>{document.getElementById('early-stack-open').click();for(let i=0;i<100;i++){if(window.earlyStackTest)break;await new Promise(r=>setTimeout(r,100))}const q=document.getElementById('early-stack-case'),pos=document.getElementById('early-stack-position');if(q.options.length!==7||earlyStackTest.data.results.length!==3063)throw Error('Missing cases/results');let checks=0;const start=q.value;for(const op of q.options){q.value=op.value;q.dispatchEvent(new Event('change'));for(const z of pos.options){pos.value=z.value;pos.dispatchEvent(new Event('change'));if(document.querySelectorAll('#early-stack-components tr').length!==12||document.querySelectorAll('#early-stack-routes tbody tr').length!==12)throw Error('Missing layers');if(!earlyStackTest.diagnostic.expected.length)throw Error('Missing target');checks++}}q.value=start;q.dispatchEvent(new Event('change'));return {model:tokenExplorerTest.data.model||'base6',index:tokenExplorerTest.data.summary.index,checks,info:document.getElementById('early-stack-info').innerText,precision:document.getElementById('early-stack-precision').innerText}})()`);results.push({page,...result});
 if(page.endsWith('/L12_s1_50667.html')){const shot=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});await writeFile(root+'/preview_stack.png',Buffer.from(shot.data,'base64'));const jump=await evaluate(`(()=>{const b=document.querySelector('#early-stack-specific [data-root]');if(!b)throw Error('No source jump');b.click();return {p:tokenExplorerTest.state().p,l:tokenExplorerTest.state().l}})()`);if(jump.p!==759||jump.l!==8)throw Error('Wrong history jump '+JSON.stringify(jump));}
 if(page.endsWith('/L12_s1_50844.html')){const shot=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});await writeFile(root+'/preview_candidate.png',Buffer.from(shot.data,'base64'));}
 if(page.endsWith('/L12_s1_50519.html')){const jump=await evaluate(`(()=>{const p=document.getElementById('early-stack-position');p.value=[...p.options].find(o=>o.text.includes('正常结束控制')).value;p.dispatchEvent(new Event('change'));document.getElementById('early-stack-go').click();return tokenExplorerTest.state().p})()`);if(jump!==1108)throw Error('End control jump failed');}
 }
 await call('Emulation.setDeviceMetricsOverride',{width:430,height:932,deviceScaleFactor:1,mobile:true});await evaluate("if(!document.getElementById('early-stack-dialog').open)document.getElementById('early-stack-open').click()");await new Promise(r=>setTimeout(r,400));const mobile=await evaluate('({viewport:innerWidth,body:document.body.scrollWidth,dialog:document.getElementById("early-stack-dialog").getBoundingClientRect().width})');if(mobile.body>432||mobile.dialog>432)throw Error('Overflow '+JSON.stringify(mobile));if(errors.length)throw Error(JSON.stringify(errors));await writeFile(root+'/browser_validation.json',JSON.stringify({passed:true,results,mobile,errors},null,2));console.log(JSON.stringify({passed:true,results,mobile}));
}finally{ws?.close();proc.kill()}

