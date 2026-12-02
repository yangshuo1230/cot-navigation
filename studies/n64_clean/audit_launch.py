"""Verify the actual formal launch on the current host, not merely queue intent."""
import argparse,json,os,sys
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
from cot_navigation.config import load_config
from cot_navigation.data.shards import atomic_json
from cot_navigation.runtime.launch import idle_gpus
OUT=ROOT/'outputs/dfs_n64_short300k_20261122'
def main():
 p=argparse.ArgumentParser();p.add_argument('--host',type=int,required=True,choices=[0,1]);args=p.parse_args()
 m=json.load(open(OUT/'manifest.json'));lr=json.load(open(OUT/'lr_selection.json'));ready=json.load(open(OUT/'readiness.json'))
 assert ready['ready_for_training'] and len(ready['receipts'])==28 and not ready['failures']
 assert len(lr['records'])==8 and Counter(r['lr'] for r in lr['records'])=={.0003:4,.001:4}
 expected={f'{f}/{p}/L{d}/s{s}/large' for f in ('simple','hard') for p in ('dfs_state','dfs_nodes') for d in (3,6,9,12) for s in range(4)}
 expected|={f'hard/{p}/L{d}/s{s}/{pool}' for p in ('dfs_state','dfs_nodes') for d in (6,9) for s in range(4) for pool in ('small','medium')}
 assert len(m['jobs'])==96 and {j['name'] for j in m['jobs']}==expected
 paired=defaultdict(Counter)
 for j in m['jobs']:
  c=load_config([j['config']]);f,p,d,s,pool=j['name'].split('/')
  assert c.model.max_seq_len==4096 and c.protocol.truncation_policy=='prefix_only'
  assert c.protocol.name==p and c.model.layers==int(d[1:]) and c.train.model_seed==int(s[1:])
  assert c.train.max_steps==300000 and c.train.effective_query_batch_size==64
  assert c.train.lr==c.train.min_lr==lr['selected_lr'] and c.train.warmup_steps==100
  assert list(c.train.scale_stage_ends)==[20000,40000,300000]
  assert list(c.train.scale_stage_weights)==[1,0,0,.3,.7,0,.15,.15,.7]
  assert list(c.train.save_steps)==[20000,40000,50000,60000,80000,120000,160000,220000,300000]
  assert c.train.exposure_seed==0
  assert list(c.train.scale_roots)==[str(ROOT/f'data/n64_short_v1/{f}_n{n}_{pool}') for n in (16,36,64)]
  paired[(f,p,d,pool)][j['host']]+=1
 assert all(dict(count)=={0:2,1:2} for count in paired.values())
 assert (ROOT/'outputs/dfs_clean_capacity400k_20261110/PAUSED_BY_USER.json').exists()
 assert not (OUT/'PAUSED_BY_USER.json').exists()
 assert os.uname().nodename==m['hosts'][args.host]['hostname']
 queue=OUT/f'formal_queue_host{args.host}';state=json.load(open(queue/'status.json'));assert not state['failed']
 assert len(state['pending'])+len(state['running'])+len(state['completed'])==48
 names=state['pending']+state['completed']+[r['job'] for r in state['running'].values()]
 assert len(set(names))==48 and set(names)=={j['name'] for j in m['jobs'] if j['host']==args.host}
 receipts=[json.loads(line) for line in (queue/'dispatches.jsonl').read_text().splitlines()]
 evidence=[]
 for gpu,item in state['running'].items():
  proc=Path('/proc')/str(item['pid']);argv=proc.joinpath('cmdline').read_bytes().split(b'\0')
  assert item['config'].encode() in argv
  env=proc.joinpath('environ').read_bytes().split(b'\0');assert f'CUDA_VISIBLE_DEVICES={gpu}'.encode() in env
  receipt=next(r for r in reversed(receipts) if r['pid']==item['pid'])
  assert receipt['gpu']['idle'] and not receipt['gpu']['busy'] and receipt['gpu']['memory_used_mb']<1024 and receipt['gpu']['util']==0
  cfg=load_config([item['config']]);metrics=Path(cfg.output_dir)/'metrics.jsonl'
  actual=load_config([Path(cfg.output_dir)/'resolved_config.yaml'])
  assert actual.train.lr==actual.train.min_lr==lr['selected_lr']
  assert actual.model.max_seq_len==4096 and actual.protocol.truncation_policy=='prefix_only'
  assert actual.train.model_seed==cfg.train.model_seed and actual.model.layers==cfg.model.layers
  assert actual.train.max_steps==300000 and actual.train.effective_query_batch_size==64
  rows=[json.loads(line) for line in metrics.read_text().splitlines()]
  train=[r for r in rows if 'total_loss' in r];assert train and train[-1]['step']>0
  evidence.append(dict(job=item['job'],pid=item['pid'],gpu=int(gpu),uuid=receipt['gpu']['uuid'],last_step=train[-1]['step'],loss=train[-1]['total_loss'],dispatch=receipt))
 assert evidence,'no verified running training jobs'
 report=dict(verified=True,hostname=os.uname().nodename,host=args.host,formal_jobs=96,selected_lr=lr['selected_lr'],running=evidence,pending=len(state['pending']),completed=len(state['completed']),gpu_snapshot=idle_gpus())
 atomic_json(OUT/f'launch_verified_host{args.host}.json',report)
 print(json.dumps(dict(verified=True,host=args.host,running=len(evidence),steps=[r['last_step'] for r in evidence],pending=report['pending'])))
if __name__=='__main__':main()
