from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
DATA = HERE if (HERE / 'summary.json').exists() else HERE / 'results'
R = json.loads((DATA / 'summary.json').read_text())

def pct(x):
    return f'{100*x:.2f}%'

def cell(r, condition):
    v = r['reports'][condition]
    return f"{v['correct']}/{v['n']} ({pct(v['accuracy'])})"

def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---']*len(headers)) + ' |',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]])

context = []
for key, r in R.items():
    if key.startswith('context/'):
        context.append([key.split('/')[1], *[cell(r, c) for c in ('forward_yes', 'forward_no', 'reverse', 'same_layer')],
                        pct(r['forward_reverse_both_correct'])])
fixed = []
individual = []
for model in ('direct', 'dfs_state', 'dfs_random', 'bfs_state'):
    per_world = [R[f'fixed{i}/{model}'] for i in range(3)]
    row = [model]
    for c in ('forward_yes', 'forward_no', 'reverse', 'same_layer'):
        n = sum(r['reports'][c]['n'] for r in per_world)
        correct = sum(r['reports'][c]['correct'] for r in per_world)
        row.append(f'{correct}/{n} ({pct(correct/n)})')
    fixed.append(row)
    for i, r in enumerate(per_world):
        individual.append([i, model, *[cell(r, c) for c in ('forward_yes', 'forward_no', 'reverse', 'same_layer')]])

trace = []
for key, r in R.items():
    if r['protocol'] == 'direct':
        continue
    trace.append([key, *[pct(r['reports'][c]['trajectory_valid']) for c in ('forward_yes','forward_no','reverse','same_layer')]])

start_rows = []
for model in ('dfs_state', 'dfs_random', 'bfs_state'):
    total = starts_source = starts_target = valid = 0
    for seed in range(3):
        path = HERE / 'results' / f'fixed{seed}__{model}_predictions.json'
        predictions = json.loads(path.read_text())['reverse']
        for item in predictions:
            tokens = item['tokens']
            total += 1
            starts_source += int(tokens[4] == tokens[1])
            starts_target += int(tokens[4] == tokens[2])
            valid += int(item['trace_verdict']['valid'])
    start_rows.append([model, total, starts_source, starts_target, total-starts_source-starts_target,
                       f'{valid}/{total} ({pct(valid/total)})'])

report = '__COT_PRIVATE_TEXT_00000__'
(HERE / 'REPORT.md').write_text(report, encoding='utf-8')
print(table(['__COT_PRIVATE_TEXT_00001__','__COT_PRIVATE_TEXT_00002__','__COT_PRIVATE_TEXT_00003__','__COT_PRIVATE_TEXT_00004__','__COT_PRIVATE_TEXT_00005__','__COT_PRIVATE_TEXT_00006__'],context))
print(table(['__COT_PRIVATE_TEXT_00007__','__COT_PRIVATE_TEXT_00008__','__COT_PRIVATE_TEXT_00009__','__COT_PRIVATE_TEXT_00010__','__COT_PRIVATE_TEXT_00011__'],fixed))
