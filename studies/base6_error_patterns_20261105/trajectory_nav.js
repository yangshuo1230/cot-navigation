/* Error examples use the same token/layer/attention UI as all other trajectories. */
(()=>{
 const params=new URLSearchParams(location.hash.slice(1)),oldKey=params.get('traceCase');
 if(oldKey){fetch('/base6_error_patterns_20261105/trajectory_choices.json?v=unified-20261106').then(r=>r.json()).then(cs=>{const c=cs.find(c=>c.trace_key===oldKey);if(c)location.replace(c.url+'?v=unified-20261106#p='+c.q+'&l=5')}).catch(console.error)}
 const timer=setInterval(()=>{
  const T=window.tokenExplorerTest;if(!T)return;clearInterval(timer);
  const d=T.data;if(!d.error)return;
  const q=d.error.q;
  const b=document.createElement('button');b.textContent='定位错误预测 #'+q;b.onclick=()=>T.locate(q,5);
  document.querySelector('.toolbar').append(b);
  const style=document.createElement('style');style.textContent='.tok[data-p="'+q+'"]{box-shadow:inset 0 -3px #cb6548}';document.head.append(style);
  // Start on L5 unless an explicit layer was requested.
  if(!params.has('l'))T.locate(q,5);
 },120);
})();
