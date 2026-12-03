from pathlib import Path
import os,sys,json,argparse,fcntl,hashlib
HERE=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--resume',action='store_true');args=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=str(args.gpu)
    sys.path.insert(0,str(HERE/'src'))
    import torch
    torch.set_num_threads(2)
    from cot_navigation.config import load_config
    from runtime import ClassicTrainer
    jobs=json.loads((HERE/'manifest.json').read_text())['jobs'];j=next(j for j in jobs if j['id']==args.job)
    cfg=load_config([j['config']],['runtime.cuda_device=0']);out=Path(cfg.output_dir);out.mkdir(parents=True,exist_ok=True)
    lock=(out/'.worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'COMPLETE.json').exists():return
    latest=out/'checkpoints/latest.pt'
    if latest.exists() and not args.resume:raise RuntimeError('Refusing checkpoint overwrite; use resume')
    (out/'experiment_job.json').write_text(json.dumps(j,indent=2))
    t=ClassicTrainer(cfg,j,resume=str(latest) if args.resume else None)
    if not args.resume:
        digest=hashlib.sha256()
        for k,v in t.raw.state_dict().items():digest.update(k.encode());digest.update(v.detach().cpu().contiguous().numpy().tobytes())
        (out/'initialization.json').write_text(json.dumps(dict(seed=j['seed'],weights_sha256=digest.hexdigest(),model=t.raw.report()),indent=2))
    try:
        t.fit();assert (out/'final.json').is_file()
        (out/'COMPLETE.json').write_text(json.dumps(dict(step=t.completed,queries_seen=t.queries_seen)))
    except KeyboardInterrupt:t._save();t.tracker.finish();raise
if __name__=='__main__':main()
