import subprocess,pathlib,json,os
root=pathlib.Path('__COT_PRIVATE_TEXT_00000__');out=root/'__COT_PRIVATE_TEXT_00001__'
cmd=[str(root/'.venv/bin/python'),'-u','__COT_PRIVATE_TEXT_00002__']
p=subprocess.Popen(cmd,cwd=root);(out/'worker.json').write_text(json.dumps({'pid':p.pid,'command':cmd}));rc=p.wait()
if rc:
 (out/'failure.json').write_text(json.dumps({'returncode':rc,'message':'Study failed; inspect run.log, existing snapshots preserved'}))
else:
 env=dict(os.environ,COT_PLOT_FONT=str(root/'__COT_PRIVATE_TEXT_00003__'))
 report=[str(root/'.venv/bin/python'),str(root/'__COT_PRIVATE_TEXT_00004__'),'--output',str(out)]
 result=subprocess.run(report,cwd=root,env=env)
 (out/'delivery.json').write_text(json.dumps({'analysis_complete':True,'report_complete':result.returncode==0}))
