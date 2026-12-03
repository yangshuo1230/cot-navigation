import subprocess,pathlib,json,os,sys
root=pathlib.Path('__COT_PRIVATE_TEXT_00000__');out=pathlib.Path(sys.argv[1])
cmd=[str(root/'.venv/bin/python'),'-u','__COT_PRIVATE_TEXT_00001__','--output',str(out)]
p=subprocess.Popen(cmd,cwd=root);(out/'worker.json').write_text(json.dumps({'pid':p.pid,'command':cmd}));rc=p.wait()
if rc:
 (out/'failure.json').write_text(json.dumps({'returncode':rc,'message':'Study failed; inspect run.log; snapshots retained'}))
else:
 env=dict(os.environ,COT_PLOT_FONT=str(root/'__COT_PRIVATE_TEXT_00002__'))
 r=subprocess.run([str(root/'.venv/bin/python'),str(root/'__COT_PRIVATE_TEXT_00003__'),'--output',str(out)],cwd=root,env=env)
 (out/'delivery.json').write_text(json.dumps({'analysis_complete':True,'report_complete':r.returncode==0}))
