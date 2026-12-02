import {spawn} from 'node:child_process';
import {mkdir,readFile,writeFile} from 'node:fs/promises';
import {createServer} from 'node:net';
const root='G:/CoT/early_stop_stack_20261107';
const port=await new Promise(resolve=>{const s=createServer();s.listen(0,'127.0.0.1',()=>{const p=s.address().port;s.close(()=>resolve(p))})});
await mkdir(root+'/qa_depth_tracks_profile',{recursive:true});
const proc=spawn('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',['--headless=new','--disable-gpu','--disable-extensions','--no-first-run','--remote-debugging-port='+port,'--user-data-dir='+root+'/qa_depth_tracks_profile','about:blank'],{windowsHide:true,stdio:'ignore'});let ws;
try{
 let tabs;for(let i=0;i<50;i++){try{tabs=await(await fetch(`http://127.0.0.1:${port}/json/list`)).json();if(tabs.length)break}catch{}await new Promise(r=>setTimeout(r,200))}
 ws=new WebSocket(tabs.find(t=>t.type==='page').webSocketDebuggerUrl);await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject});
 let seq=0;const pending=new Map(),errors=[];ws.onmessage=e=>{const d=JSON.parse(e.data);if(d.id){const p=pending.get(d.id);pending.delete(d.id);d.error?p.reject(d.error):p.resolve(d.result)}else if(d.method==='Runtime.exceptionThrown')errors.push(d.params.exceptionDetails)};
 const call=(method,params={})=>new Promise((resolve,reject)=>{const id=++seq;pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}))});
 const evaluate=async expression=>{const r=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value};
 await call('Runtime.enable');await call('Page.enable');await call('Emulation.setDeviceMetricsOverride',{width:1440,height:1150,deviceScaleFactor:1,mobile:false});
 const tracks=JSON.parse(await readFile(root+'/depth_tracks.json','utf8'));
 const origin='http://127.0.0.1:8765';
 async function ready(){
  for(let i=0;i<400;i++){
   if(await evaluate('Boolean(window.tokenExplorerTest && !document.getElementById("early-stack-open")?.disabled)'))return;
   await new Promise(r=>setTimeout(r,100));
  }
  throw Error('Page not ready: '+await evaluate('location.href'));
 }
 const results=[];
 for(const [model,entries] of Object.entries(tracks)){
  await call('Page.navigate',{url:origin+'/depth_attention_20261104/explorer/'+model+'_no.html'});
  await ready();
  const links=await evaluate(`(async()=>{
   document.getElementById('early-stack-open').click();
   for(let i=0;i<80&&!document.querySelector('#early-stack-candidates');i++)await new Promise(r=>setTimeout(r,50));
   return [...document.querySelectorAll('#early-stack-dialog li a')].map(a=>a.href);
  })()`);
  if(links.length!==entries.length)throw Error('Wrong number of links '+model);
  await evaluate("document.querySelector('#early-stack-candidates a').click()");
  for(let i=0;i<entries.length;i++){
   const e=entries[i];
   if(i)await call('Page.navigate',{url:links[i]});
   else for(let j=0;j<50 && (await evaluate('location.href'))!==links[0];j++)await new Promise(r=>setTimeout(r,50));
   await ready();
   const info=await evaluate(`(()=>{
    const t=tokenExplorerTest;
    return {url:location.href,model:t.data.model,q:t.state().p,l:t.state().l,cards:document.querySelectorAll('.layer-card').length,
            options:document.getElementById('layer').options.length,next:t.data.labels[t.state().p+1]};
   })()`);
   if(info.url!==links[i]||info.model!==model||info.q!==e.q||info.l!==e.shape[0]||info.cards!==e.shape[0]||info.options!==e.shape[0]+1||info.next!==e.native)
    throw Error(JSON.stringify({info,e}));
   results.push(info);
  }
 }
 await call('Page.navigate',{url:origin+'/attention_long_20261031/token_explorer.html'});
 await ready();
 const base=await evaluate(`(async()=>{
  document.getElementById('early-stack-open').click();
  for(let i=0;i<80&&!document.querySelector('#early-stack-candidates a');i++)await new Promise(r=>setTimeout(r,50));
  return document.querySelector('#early-stack-candidates a')?.href;
 })()`);
 if(!base?.includes('native_50700_2123'))throw Error('Missing base link');
 await call('Page.navigate',{url:origin+'/depth_attention_20261104/explorer/L12_s1_no.html'});
 await ready();
 const legacy=await evaluate(`(async()=>{
  document.getElementById('early-stack-open').click();
  for(let i=0;i<80&&!window.earlyStackTest;i++)await new Promise(r=>setTimeout(r,50));
  return document.getElementById('early-stack-case')?.options.length;
 })()`);
 if(legacy!==7||errors.length)throw Error(JSON.stringify({legacy,errors}));
 await writeFile(root+'/depth_tracks_browser_validation.json',JSON.stringify({passed:true,results,base,legacy,errors},null,2));
 console.log('Verified '+results.length+' new pages, base link and preserved L12_s1 dialog');
}finally{ws?.close();proc.kill()}
