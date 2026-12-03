"""Read-only final audit of all 12 runs; retain positive-only primary results."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / '__COT_PRIVATE_TEXT_00000__'
ARMS = ['original_clean', 'matched_clean', 'correction']
TASKS = dict(n32='-n32', n64='-n64', main='', deep='-deep', hard='-hard')


def main():
    status = json.loads((RUN / 'status.json').read_text())
    assert len(status['completed']) == 12 and not status['running'] and not status['pending']
    result = dict(status=status, checkpoint='last200000', seeds=list(range(4)),
                  population_primary='reachable positive queries only; 256 per seed/task',
                  semantic_positive_legality_available=False, tasks={}, training={})
    for task, suffix in TASKS.items():
        groups = {}; reference_ids = None
        for arm in ARMS:
            seeds = []
            for seed in range(4):
                folder = RUN / f'dfs_state/{arm}/s{seed}/eval'
                d = json.loads((folder / f'free_test_last{suffix}.json').read_text())
                assert d['training_step'] == d['checkpoint_step'] == 200000
                assert d['overall']['n'] == 512 and d['overall']['n_yes'] == 256
                assert d['evaluation_batch_size'] == 16 and d['generation_compile_fallbacks'] == 0
                pred = [json.loads(line) for line in (folder / f'predictions_test_last{suffix}.jsonl').read_text().splitlines()]
                ids = [r['query_id'] for r in pred]
                if reference_ids is None: reference_ids = ids
                assert ids == reference_ids and len(set(ids)) == len(ids) == 512
                pos = [r for r in pred if r['label'] == 1]
                assert len(pos) == 256
                assert sum(r['correct'] for r in pos)/256 == d['overall']['yes_recall']
                assert sum(r['correct'] for r in pred)/512 == d['overall']['answer_accuracy']
                seeds.append(dict(seed=seed, positive_correct=sum(r['correct'] for r in pos),
                    positive_accuracy=d['overall']['yes_recall'],
                    positive_interrupted=sum(r['cot_interrupted'] for r in pos)/256,
                    **{'all_accuracy':d['overall']['answer_accuracy'],
                       'negative_accuracy':d['overall']['no_recall'],
                       'all_legal':d['semantic']['trace_valid_rate'],
                       'all_candidate_error':d['semantic']['candidate_error_rate'],
                       'all_visited_error':d['semantic']['visited_error_rate'],
                       'all_repair':d['semantic']['repair_rate'],
                       'all_marker':d.get('mistake_markers',{}).get('query_rate',0),
                       'all_interrupted':d['overall']['cot_interrupted_rate'],
                       'all_generation_seconds':d['generation_wall_time']}))
            metrics = {k:dict(mean=float(np.mean([r[k] for r in seeds])),
                             seed_std=float(np.std([r[k] for r in seeds],ddof=1)))
                       for k in seeds[0] if k not in ['seed','positive_correct']}
            groups[arm] = dict(seeds=seeds, metrics=metrics)
        contrasts = {}
        for baseline in ARMS[:2]:
            contrasts[baseline] = {}
            for metric in ['positive_accuracy','all_accuracy','all_legal']:
                delta=np.asarray([r[metric] for r in groups['correction']['seeds']])-np.asarray([r[metric] for r in groups[baseline]['seeds']])
                # 4 independent training repeats, not 4*256 independent models.
                half=3.182446305*delta.std(ddof=1)/2
                contrasts[baseline][metric]=dict(mean=float(delta.mean()),
                    seed_std=float(delta.std(ddof=1)),paired_seed_t95=[float(delta.mean()-half),float(delta.mean()+half)],
                    by_seed=delta.tolist(),wins=int((delta>0).sum()),ties=int((delta==0).sum()))
        result['tasks'][task]=dict(groups=groups,correction_minus=contrasts)
    for arm in ARMS:
        for seed in range(4):
            folder=RUN/f'dfs_state/{arm}/s{seed}'
            records=[]
            for line in (folder/'metrics.jsonl').read_text().splitlines():
                try:records.append(json.loads(line))
                except ValueError:pass
            rows=[r for r in records if 'answer_loss' in r]
            assert rows[-1]['step']==200000
            assert all(np.isfinite(r['total_loss']) for r in rows)
            log=(folder/'train.log').read_text(errors='replace')
            assert 'Traceback (most recent call last)' not in log
            assert 'Synced 4 W&B' in log
            result['training'][f'{arm}/s{seed}']=dict(last=rows[-1],
                recent_update_seconds=float(np.mean([r['update_time'] for r in rows[-20:]])),
                recent_data_seconds=float(np.mean([r['data_time'] for r in rows[-20:]])),
                free_validation_seconds=[r['free/wall_time'] for r in records if 'free/wall_time' in r],
                wandb=json.loads((folder/'wandb_status.json').read_text()))
    result['checks']=dict(completed_runs=12,final_reports=60,paired_predictions=30720,
        matching_query_order=True,generation_batch=16,compiled_generation_fallbacks=0,
        finite_logged_loss=True,no_tracebacks=True,wandb_synced=True)
    (HERE/'full_results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result['checks']))


if __name__=='__main__':
    main()
