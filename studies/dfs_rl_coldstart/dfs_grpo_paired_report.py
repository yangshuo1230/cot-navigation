"""Summarize matched, greedy N64 evaluations for the six DFS GRPO arms."""
import argparse
import json
from pathlib import Path

from dfs_outcome_grpo import atomic


def main(root):
    report = {}
    common = None
    for protocol in ('dfs_nodes', 'dfs_nodes_backtrack', 'dfs_state'):
        for depth in (6, 12):
            arm = f'{protocol}_L{depth}'
            path = root / arm
            before, after = [json.loads((path / f'test_{step:05}.json').read_text())
                             for step in (0, 10000)]
            assert before['step'] == 0 and after['step'] == 10000
            def indexed(result):
                rows = {r['index']: r for r in result['rows']}
                assert len(rows) == result['n'] == 1024
                return rows
            a, b = indexed(before), indexed(after)
            assert {i:r['label'] for i,r in a.items()} == {i:r['label'] for i,r in b.items()}
            config = json.loads((path / 'config.json').read_text())
            signature = (config['dataset'], sorted((i,r['label']) for i,r in a.items()))
            if common is None:
                common = signature
            assert common == signature
            scores = {}
            for label in (None, 0, 1):
                ids = [i for i in a if label is None or a[i]['label'] == label]
                totals = {'n':len(ids)}
                for metric in ('joint', 'answer', 'valid'):
                    totals[metric] = {
                        'sft':sum(a[i][metric] for i in ids),
                        'grpo':sum(b[i][metric] for i in ids),
                        'gained':sum(not a[i][metric] and b[i][metric] for i in ids),
                        'lost':sum(a[i][metric] and not b[i][metric] for i in ids),
                    }
                scores[{None:'all',0:'unreachable',1:'reachable'}[label]] = totals
            report[arm] = scores
    atomic(root/'paired_test_summary.json',lambda p:p.write_text(json.dumps(report,indent=2)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    main(parser.parse_args().root)
