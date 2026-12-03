"""Audit saved rollouts and training logs; no training or checkpoint selection."""
import json, sys
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'src'))
from cot_navigation.protocols.tokenizer import Tokenizer
from legacy_trace_audit import validate_nodes

ROOT = HERE.parents[1] / 'outputs' / HERE.name
tok = Tokenizer(enable_stop=True)

def audit(path, fifo):
    records = [json.loads(x) for x in path.read_text().splitlines()]
    errors = Counter()
    positive_errors = Counter()
    valid = positive_valid = joint = 0
    for r in records:
        prompt = r['prompt_tokens']
        q = prompt.index(tok.id('<QUERY>'))
        assert q % 3 == 0 and len(prompt) == q + 4
        adj = {tok.node_id(i): [] for i in range(tok.n_node_tokens)}
        for i in range(0, q, 3):
            assert prompt[i] == tok.id('<EDGE>')
            adj[prompt[i+1]].append(prompt[i+2])
        result = validate_nodes(r['trace_tokens'], r['label'], adj,
                                prompt[q+1], prompt[q+2], tok, fifo)
        valid += result['valid']
        joint += result['valid'] and r['correct']
        positive_valid += result['valid'] and r['label'] == 1
        if not result['valid']:
            errors[result['error']] += 1
            if r['label'] == 1:
                positive_errors[result['error']] += 1
    pos = [r for r in records if r['label'] == 1]
    return dict(n=len(records), n_positive=len(pos),
                positive_accuracy=sum(r['correct'] for r in pos)/len(pos),
                positive_valid=positive_valid/len(pos), valid=valid/len(records),
                joint=joint/len(records), errors=dict(errors),
                positive_errors=dict(positive_errors))

reports = []
for p in sorted(ROOT.glob('s*/*/*')):
    if not (p/'metrics.jsonl').is_file():
        continue
    logs = [json.loads(x) for x in (p/'metrics.jsonl').read_text().splitlines()]
    curves = []
    for e in sorted((p/'eval').glob('free_0*.json')):
        free = json.loads(e.read_text())
        step = free['step']
        stage = min((step-1)//50000, 3)
        semantic = audit(p/'eval'/f'predictions_val_{step:08d}.jsonl', p.parent.name == 'bfs_nodes')
        teacher = json.loads((p/'eval'/f'teacher_forced_{step:08d}.json').read_text())
        curves.append(dict(step=step, n_nodes=[16,36,64,100][stage],
                           ba=free['overall']['balanced_accuracy'],
                           teacher_answer_accuracy=teacher['overall']['answer_accuracy'],
                           **semantic))
    windows = []
    for hi in range(10000, 200001, 10000):
        rows = [x for x in logs if hi-10000 < x['step'] <= hi and 'answer_loss' in x]
        windows.append(dict(end=hi, n=len(rows), **{
            k: sum(x[k] for x in rows)/len(rows)
            for k in ['answer_loss','trace_loss','lr','grad_norm']}))
    reports.append(dict(job=str(p.relative_to(ROOT)), curves=curves, windows=windows))
out = ROOT/'curriculum_audit.json'
out.write_text(json.dumps(reports, indent=2))
for r in reports:
    print(r['job'], 'step:N:BA:positiveAcc:positiveValid:teacherAcc')
    print([(x['step'],x['n_nodes'],*[round(x[k]*100,2) for k in
            ['ba','positive_accuracy','positive_valid','teacher_answer_accuracy']]) for x in r['curves']])
print('Saved', out)
