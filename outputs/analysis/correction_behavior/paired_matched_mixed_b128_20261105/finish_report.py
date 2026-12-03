"""Finish/report the existing natural audit; never launch generation or training."""
import pathlib,subprocess,os,json,time,traceback
root=pathlib.Path(__file__).resolve().parents[4]
out=pathlib.Path(__file__).resolve().parent
# Resolve repository via a known installed runner rather than directory depth.
root=pathlib.Path('__COT_PRIVATE_TEXT_00000__')
env=dict(os.environ,COT_PLOT_FONT=str(out/'plot_font.ttc'),MPLBACKEND='Agg',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
last=0
while True:
 try:
  status=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else {}
  summary=json.loads((out/'summary.json').read_text()) if (out/'summary.json').exists() else {}
  count=len(summary.get('results',[]));complete=bool(summary.get('complete'))
  if complete or count>=last+20:
   subprocess.run([str(root/'.venv/bin/python'),str(root/'__COT_PRIVATE_TEXT_00001__'),'--output',str(out)],cwd=root,env=env,check=True)
   last=count
   (out/'delivery.json').write_text(json.dumps({'complete':complete,'reported_cases':count,'total_cases':120}))
   if complete:break
  if (out/'failure.json').exists():
   print('Generation failed; see failure.json',flush=True);break
  pid=json.loads((out/'launch.json').read_text())['pid']
  if not pathlib.Path('/proc/'+str(pid)).exists() and not complete:
   (out/'watch_failure.json').write_text(json.dumps({'error':'generation process exited before completion','status':status}));break
 except Exception:
  traceback.print_exc();(out/'report_failure.json').write_text(json.dumps({'error':traceback.format_exc()}));break
 time.sleep(30)
