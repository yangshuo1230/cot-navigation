import json,hashlib
from pathlib import Path
from recovery import atomic_json
root=Path(__file__).resolve().parents[2]
scratch=root/'outputs/performance/unified_20261122'
reports=[json.loads((scratch/f'case{i}.json').read_text()) for i in range(4)]
assert all(r['phase']=='complete' for r in reports)
cases=[c for r in reports for c in r['cases']]
assert len(cases)==4
gate=dict(phase='complete',baseline_ok=all(r['baseline_ok'] for r in reports),
          enable_fused=all(r['enable_fused'] for r in reports),cases=cases,
          rule=reports[0]['rule'],source_hashes={})
for relative in ('src/cot_navigation/training/trainer.py','src/cot_navigation/training/loss.py',
                 'src/cot_navigation/config.py','studies/unified_training/benchmark_unified.py'):
    gate['source_hashes'][relative]=hashlib.sha256((root/relative).read_bytes()).hexdigest()
atomic_json(root/'outputs/dfs_clean_capacity400k_20261110/performance_gate.json',gate)
for case in cases:
    print(case['protocol'],case['layers'],case['stage'],[(v['variant'],round(v.get('step_seconds',0)*1000,3),v.get('error')) for v in case['variants']])
print('baseline_ok',gate['baseline_ok'],'enable_fused',gate['enable_fused'])
