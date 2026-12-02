"""Audit existing final evaluations and summarize a multi-launch cohort; no inference."""
import argparse
import json
from pathlib import Path

LAUNCHES = ['dfs_all_positions_equal400k_20261103', 'dfs_all_positions_equal400k_s23_20261103']
TASKS = ['n32', 'n64', 'main', 'deep', 'hard']
LABELS = ['简单 N32', '简单 N64', '简单 N100', '窄深 N100', '复杂 N100']


def collect(root, out):
    import yaml
    records = []
    identities = {}
    for launch in LAUNCHES:
        folder = root/launch
        state = json.loads((folder/'status.json').read_text())
        assert len(state['completed']) == 12 and not state['running'] and not state['pending']
        for path in sorted(folder.glob('dfs_state/*/s*')):
            cfg = yaml.safe_load((path/'resolved_config.yaml').read_text())
            assert cfg['train']['max_steps'] == 400000
            assert cfg['train']['scale_stage_ends'] == [100000, 200000, 300000, 400000]
            row = dict(launch=launch, run=str(path.relative_to(folder)), depth=cfg['model']['layers'],
                rate=round(cfg['protocol']['mistake_rate']*100), seed=cfg['train']['model_seed'], tests={})
            latest_train = None
            for line in (path/'metrics.jsonl').read_text().splitlines():
                m = json.loads(line)
                if 'tokens_seen' in m:
                    latest_train = m
            assert latest_train['step'] == 400000
            row['tokens'] = latest_train['tokens_seen']
            for task in TASKS:
                tag = 'last' if task == 'main' else f'last-{task}'
                report = json.loads((path/'eval'/f'free_test_{tag}.json').read_text())
                assert report['training_step'] == report['checkpoint_step'] == 400000
                overall = report['overall']; semantic = report['semantic']
                assert overall['n'] == 512 and overall['n_yes'] == 256 and semantic['n'] == 512
                # Verify identical query identities, labels, and ordering across models.
                predictions = [json.loads(s) for s in (path/'eval'/f'predictions_test_{tag}.jsonl').read_text().splitlines()]
                identity = [(r['query_id'], r['label']) for r in predictions]
                assert len(identity) == len(set(q for q, _ in identity)) == 512
                if task in identities: assert identities[task] == identity
                identities[task] = identity
                positives = [r for r in predictions if r['label'] == 1]
                assert sum(r['correct'] for r in positives)/256 == overall['yes_recall']
                row['tests'][task] = dict(positive=overall['yes_recall'], accuracy=overall['answer_accuracy'],
                    legal=semantic['trace_valid_rate'], candidate=semantic['candidate_error_rate'],
                    visited=semantic['visited_error_rate'], repair=semantic['repair_rate'],
                    cut=overall['cot_interrupted_rate'])
            records.append(row)
    assert len(records) == 24
    out.mkdir(parents=True, exist_ok=True)
    (out/'summary.json').write_text(json.dumps(records, indent=2))
    print('Verified 24 completed runs and 120 test reports; identical ordered queries per task.')


def report(out):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    records = json.loads((out/'summary.json').read_text())
    if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams['font.family'] = 'Microsoft YaHei'
    plt.rcParams['axes.unicode_minus'] = False
    lines = ['# 统一400k步：四初始化种子汇总', '',
        '24个模型全部完成；每模型五个测试集，每集512条（正负各256）。准确率仅正样本；CoT合法率正负合并，不能直接相减。',
        '逐模型已核对400k步和测试query ID、标签、顺序一致。以下均为四种子均值；对比使用最终checkpoint，不按测试挑选。', '']
    for metric, title in [('positive', '正样本答案准确率'), ('legal', 'CoT合法率')]:
        lines += [f'## {title}', '', '|层数|错误比例|'+'|'.join(LABELS)+'|', '|---|---|'+'---|'*5]
        fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
        for ax, depth in zip(axes, [6, 9]):
            x = np.arange(5)
            for i, (rate, color) in enumerate(zip([0, 30, 60], ['#487AAB', '#E19D39', '#BD5364'])):
                group = sorted([r for r in records if r['depth'] == depth and r['rate'] == rate], key=lambda r:r['seed'])
                assert [r['seed'] for r in group] == [0, 1, 2, 3]
                values = np.array([[r['tests'][t][metric]*100 for t in TASKS] for r in group])
                means = values.mean(axis=0)
                lines.append(f'|{depth}|{rate}%|'+'|'.join(f'{v:.2f}%' for v in means)+'|')
                center = x+(i-1)*.25
                ax.bar(center, means, .23, color=color, alpha=.85, label=f'{rate}%')
                ax.vlines(center, values.min(axis=0), values.max(axis=0), color='#333333', lw=.9)
                for j in range(4):
                    ax.scatter(center+(j-1.5)*.035, values[j], s=18, marker=['o','s','^','D'][j], color='#253647', zorder=3)
            ax.set_title(f'{depth} 层'); ax.set_xticks(x, LABELS); ax.set_ylim(0, 105)
            ax.grid(axis='y', alpha=.18); ax.set_axisbelow(True)
        axes[0].set_ylabel(title+'（%）'); axes[1].legend(title='错误数据比例')
        fig.suptitle('统一训练 400k 步｜'+title, fontsize=18)
        fig.text(.5, .025, '柱：4种子均值；点：seed 0/1/2/3；竖线：种子极值范围（非置信区间）。\n同一图规模/形状共享测试查询；合法率为正负合并，允许协议定义的 MISTAKE 取消及修复。', ha='center', fontsize=10)
        fig.tight_layout(rect=[0,.10,1,.94])
        for ext in ['png','svg']: fig.savefig(out/f'{metric}.{ext}', dpi=160)
        plt.close(fig)
    lines += ['', '## 相对同层baseline的变化与种子一致性', '', '|层数|比例|任务|准确率差(pp)|准确率提升seed数|合法率差(pp)|合法率提升seed数|', '|---|---|---|---|---|---|---|']
    for depth in [6,9]:
        baseline = {r['seed']:r for r in records if r['depth']==depth and r['rate']==0}
        for rate in [30,60]:
            group = [r for r in records if r['depth']==depth and r['rate']==rate]
            for task, label in zip(TASKS,LABELS):
                diffs = {k:np.array([r['tests'][task][k]-baseline[r['seed']]['tests'][task][k] for r in group])*100 for k in ['positive','legal']}
                a,b = diffs['positive'],diffs['legal']
                lines.append(f'|{depth}|{rate}%|{label}|{a.mean():+.2f}|{sum(a>0)}/4|{b.mean():+.2f}|{sum(b>0)}/4|')
    lines += ['', '## 各种子N100简单图结果', '', '|层数|比例|seed|正样本准确率|合法率|', '|---|---|---|---|---|']
    for r in sorted(records,key=lambda r:(r['depth'],r['rate'],r['seed'])):
        m=r['tests']['main'];lines.append(f'|{r["depth"]}|{r["rate"]}%|{r["seed"]}|{m["positive"]*100:.2f}%|{m["legal"]*100:.2f}%|')
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, help='Remote launches directory; collect only')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.root: collect(a.root,a.out)
    else: report(a.out)
