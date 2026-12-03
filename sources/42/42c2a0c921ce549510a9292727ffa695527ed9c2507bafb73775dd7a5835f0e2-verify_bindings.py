"""Read-only checkpoint/config provenance check, independent of generation."""
import sys,json,hashlib
from pathlib import Path
ROOT=Path('/mnt/ningxuefei/yangshuo/cot-navigation-unified');sys.path.insert(0,str(ROOT/'src'))
import torch
from cot_navigation.config import load_config
R=ROOT/'studies/depth_graph_first_errors_20261106'
plan=json.loads((R/'plan.json').read_text());out=[]
for m in plan['models']:
    cp=Path(m['checkpoint']);cfg=load_config([cp.parents[1]/'resolved_config.yaml'])
    assert cfg.model.layers==m['depth'] and cfg.model.heads==1 and cfg.model.d_model==128 and cfg.model.d_ff==512
    assert cfg.train.model_seed==m['seed'] and cfg.protocol.name=='dfs_state' and not cfg.protocol.enable_mistake
    assert cfg.data.graph_family==('layered' if m['train_family']=='simple' else 'multiscale_dag_v1')
    state=torch.load(cp,map_location='cpu',weights_only=False);assert state['step']==m['step'];del state
    out.append(dict(**m,sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),layers=cfg.model.layers,heads=cfg.model.heads,d_model=cfg.model.d_model,d_ff=cfg.model.d_ff,training_data=str(cfg.data.root),graph_family=cfg.data.graph_family))
(R/'bindings_validation.json').write_text(json.dumps(dict(passed=True,checkpoints=len(out),models=out),indent=2))
print('Verified',len(out),'checkpoint/config bindings')
