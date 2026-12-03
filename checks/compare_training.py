"""Compare two independent source trees, repeated training, and bidirectional checkpoint resume."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

PROTOCOLS = ('direct', 'dfs_nodes_backtrack', 'bfs_nodes_expand')


def digest(obj):
    """Hash scientific values, including tensor dtype/shape; omit serialization container metadata."""
    import numpy as np
    import torch
    def encode(v):
        if isinstance(v, torch.Tensor):
            v = v.detach().cpu().contiguous().numpy()
        if isinstance(v, np.ndarray):
            return dict(dtype=str(v.dtype), shape=v.shape, bytes=hashlib.sha256(v.tobytes()).hexdigest())
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v).__name__)
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), default=encode).encode()).hexdigest()


def state(path):
    import torch
    payload = torch.load(path, map_location='cpu', weights_only=False)
    return {key: digest(value) for key, value in payload.items() if key not in ('wandb_run_id','parent_run_id')}


def probe_check(prefix):
    import numpy as np
    import torch
    from types import SimpleNamespace
    from cot_navigation.models.transformer import TransformerLM
    probes = importlib.import_module(prefix + '.probes')
    patch = importlib.import_module(prefix + '.patching')
    rng = np.random.default_rng(804)
    def fixture(n):
        x = rng.normal(size=(n, 3, 8)).astype('float32')
        y = (x[:, 0, :2] > 0).astype('float32')
        return dict(x=x, y=y, mask=np.ones_like(y), query=np.arange(n)//2, stage=np.full(n,'input'))
    tr, val, test = fixture(32), fixture(16), fixture(16)
    results = {}
    for shuffled in (False, True):
        fitted = probes.fit(tr,val,device='cpu',seed=19,steps=15,shuffled=shuffled)
        results[str(shuffled)] = digest([fitted,probes.evaluate(fitted,test,shuffled=shuffled,seed=19)])
    torch.manual_seed(91)
    model = TransformerLM(32, 2, 1, 16, 32, 64, dropout=0).eval()
    x = torch.tensor([[1,2,3,4,5,6]])
    with torch.no_grad():
        clean = model(x)
        for mode in ('chain','prefix'):
            with patch.dot_attention_ablation(SimpleNamespace(model=model), 3, mode):
                changed = model(x)
            assert not torch.equal(clean, changed) and torch.equal(clean, model(x))
            results[mode] = digest(changed)
    return results


def worker(args):
    import numpy as np
    import torch
    import cot_navigation
    from cot_navigation.config import load_config, ShapeSpec
    from cot_navigation.protocols.tokenizer import Tokenizer
    source = Path(os.environ['PYTHONPATH'])
    assert Path(cot_navigation.__file__).resolve().is_relative_to(source)
    legacy = args.worker == 'legacy'
    data = 'cot_navigation.' + ('data' if legacy else 'data.reachability')
    train = 'cot_navigation.' + ('training' if legacy else 'sft')
    analysis = 'cot_navigation.' + ('analysis' if legacy else 'analysis.reachability')
    trainer_cls = importlib.import_module(train+'.trainer').Trainer
    prep = importlib.import_module(data+'.prepared').prepare_dataset
    fixture = runpy.run_path(str(source.parent/'tests/test_train.py'))['_write_cfg']
    root = args.work
    cfgfile = fixture(root/'cfg', root/'unused', 4, root/'data')
    cfg = load_config([cfgfile])
    protocols = ('direct','path','dfs_state','bfs_state','dfs_nodes','dfs_nodes_backtrack','bfs_nodes','bfs_nodes_expand','filler')
    tok = Tokenizer.from_config(cfg)
    report = {}
    for setting in ('new_graph','fixed_graph'):
        data_cfg = load_config([cfgfile])
        data_cfg.data.root = str(root/setting)
        if setting == 'fixed_graph':
            d = data_cfg.data
            d.knowledge='parametric_graph'
            d.n_nodes, d.n_edges = 32, 48
            d.shapes={'balanced':ShapeSpec(8,4)}
            d.graph_shape='balanced'
            d.n_walks, d.min_edge_coverage=64,2
            data_cfg.train.stage='A'
        first = prep(data_cfg, protocols)
        assert not first['reused'] and prep(data_cfg, protocols)['reused']
        files = {}
        directory = Path(data_cfg.data.root)
        for path in sorted(directory.rglob('*')):
            if path.suffix == '.npz':
                with np.load(path,allow_pickle=False) as arr:
                    files[str(path.relative_to(directory))]=digest({k:arr[k] for k in arr.files})
            elif path.suffix == '.npy':
                files[str(path.relative_to(directory))]=digest(np.load(path,allow_pickle=False))
        assert files and len(first['caches']) >= len(protocols)
        report[setting] = dict(signature=first['signature'], files=files)
    runs = {}
    for protocol in PROTOCOLS:
        out = root/protocol
        conf = load_config([cfgfile],[f'data.root={root/"new_graph"}',f'output_dir={out}',
                                      f'protocol.name={protocol}', 'model.dropout=0.1',
                                      'train.semantic_evaluation=true','evaluation.max_new_tokens=24',
                                      'evaluation.save_trace_tokens=true'])
        checkpoint = args.donor/protocol/'checkpoints/step_00000002.pt' if args.donor else None
        model = trainer_cls(conf,resume=str(checkpoint) if checkpoint else None)
        try:
            assert model.completed == (2 if checkpoint else 0)
            model.fit()
            ev = model.evaluate_split('test', checkpoint_tag='parity')
        finally:
            model.tracker.finish()
        for field in ('generation_wall_time','diagnostics_wall_time'):
            ev.pop(field)
        losses = []
        for line in (out/'metrics.jsonl').read_text().splitlines():
            row = json.loads(line)
            if 'total_loss' in row:
                losses.append({k:row[k] for k in ('total_loss','answer_loss','trace_loss','lr') if k in row})
        assert len(losses) == (2 if checkpoint else 4)
        preds = list((out/'eval').rglob('*parity*.jsonl'))
        if not preds:
            preds = list(out.rglob('*parity*.jsonl'))
        assert len(preds) == 1, list(out.rglob('*.jsonl'))
        predictions = [json.loads(line) for line in preds[0].read_text().splitlines()]
        assert len(predictions) == 4 and all('trace_tokens' in row for row in predictions)
        one = dict(losses=losses, final=state(out/'checkpoints/latest.pt'), evaluation=digest(ev),
                   predictions=digest(predictions))
        if not checkpoint:
            one['step2']=state(out/'checkpoints/step_00000002.pt')
        runs[protocol]=one
    report['training']=runs
    report['mechanism']=probe_check(analysis)
    report['vocab']=tok.hash()
    args.result.write_text(json.dumps(report,sort_keys=True))


def check(a,b,path='result'):
    if a == b:
        return
    if isinstance(a,dict) and isinstance(b,dict) and a.keys()==b.keys():
        for k in a:
            check(a[k],b[k],f'{path}/{k}')
    raise ValueError(f'{path}: {str(a)[:180]} != {str(b)[:180]}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legacy-src',required=True,type=Path)
    p.add_argument('--worker',choices=['legacy','candidate'],help=argparse.SUPPRESS)
    for k in ('work','donor','result'):
        p.add_argument('--'+k,type=Path,help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.worker:
        worker(a)
        return
    candidate=Path(__file__).resolve().parents[1]/'src'
    with TemporaryDirectory(prefix='cot-parity-') as tmp:
        def run(name,mode,donor=None):
            source=a.legacy_src.resolve() if mode=='legacy' else candidate
            root=Path(tmp)/name
            root.mkdir()
            record=root/'report.json'
            argv=[sys.executable,__file__,'--legacy-src',str(a.legacy_src.resolve()),'--worker',mode,
                  '--work',str(root),'--result',str(record)]
            if donor:
                argv.extend(['--donor',str(Path(tmp)/donor)])
            env=dict(os.environ,PYTHONPATH=str(source),CUDA_VISIBLE_DEVICES='',PYTHONHASHSEED='0',
                     PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                     OPENBLAS_NUM_THREADS='1',WANDB_MODE='disabled',GIT_OPTIONAL_LOCKS='0')
            subprocess.run(argv,cwd=root,env=env,check=True,stdout=sys.stderr)
            return json.loads(record.read_text())
        old=run('old','legacy')
        new=run('new','candidate')
        check(old,new)
        check(new,run('new-repeat','candidate'))
        for mode,donor in [('legacy','new'),('candidate','old')]:
            resumed=run(mode+'-resume',mode,donor)
            for protocol,full in new['training'].items():
                expected=dict(full,losses=full['losses'][2:])
                expected.pop('step2')
                check(expected,resumed['training'][protocol],f'{mode}-resume/{protocol}')
        print(json.dumps(dict(equal=True,protocols=PROTOCOLS,steps=4,resume_step=2,
                              comparisons=['old_vs_new','fresh_process_repeat','old_to_new_resume','new_to_old_resume'],
                              scientific_results=new),indent=2))


if __name__=='__main__':
    main()
