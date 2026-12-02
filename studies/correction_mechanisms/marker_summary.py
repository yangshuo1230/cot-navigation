"""CPU-only marker census from frozen natural annotations; never regenerate traces.

Whole repair counts trajectories, immediate repair counts events. Raw token
counts are reported only when retained tokens match the original trace hash.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    with gzip.open(path, 'rt') as f:
        return json.load(f)


def detection_metrics(row):
    """Record-level confusion matrix; a MISTAKE predicts that this record is bad."""
    tp, fp = row['true_marks'], row['false_marks']
    fn = row['error_records'] - tp
    tn = row['scored_records'] - row['error_records'] - fp
    assert min(tp, tn, fp, fn) >= 0
    assert tp + tn + fp + fn == row['scored_records']

    def ratio(a, b):
        return a / b if b else None

    recall, specificity = ratio(tp, tp+fn), ratio(tn, tn+fp)
    return dict(tp=tp, tn=tn, fp=fp, fn=fn,
        precision=ratio(tp, tp+fp), recall=recall, specificity=specificity,
        f1=ratio(2*tp, 2*tp+fp+fn), accuracy=ratio(tp+tn, tp+tn+fp+fn),
        balanced_accuracy=(recall+specificity)/2 if recall is not None and specificity is not None else None,
        false_positive_rate=ratio(fp, fp+tn), false_negative_rate=ratio(fn, fn+tp),
        error_prevalence=ratio(tp+fn, tp+tn+fp+fn))


def aggregate(manifest_path):
    from cot_navigation.config import load_config
    from cot_navigation.protocols.tokenizer import Tokenizer

    manifest = json.loads(manifest_path.read_text())
    base = ROOT / manifest['output']
    assert not (base / 'DEPRECATED.json').exists()
    summary = json.loads((base / 'summary.json').read_text())
    assert summary['complete']
    result = dict(cohort=manifest['cohort'], complete=True, groups={}, sources={},
        definitions=dict(
            auditable_marks='MISTAKE in complete scored records before illegal-action censoring',
            true_marks='cancelled record contains a verified semantic error',
            immediate_repairs='true mark followed immediately by a non-cancelled, error-free legal record',
            whole_repaired='trajectory with at least one immediate repair, complete legal CoT and correct answer',
            raw_marks='all MISTAKE tokens; null unless original full tokens retained and hash verified'))
    grouped = defaultdict(list)
    for model in manifest['models']:
        tok = Tokenizer.from_config(load_config([ROOT / model['run'] / 'resolved_config.yaml']))
        corpus_path = base / 'probe_corpus' / (model['id'] + '__test.json.gz')
        corpus = read(corpus_path) if corpus_path.exists() else None
        if corpus:
            assert corpus['complete']
            tokens = {r['query']: r['trace'] for r in corpus['rows']}
        else:
            tokens = {}
        for task in manifest['tasks']:
            path = base / 'results' / f"{model['id']}__{task}.json.gz"
            data = read(path)
            assert data['complete'] and data['identity']['model']['id'] == model['id']
            result['sources'][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
            c = Counter(queries=0, auditable_marks=0, true_marks=0, false_marks=0,
                immediate_repairs=0, whole_repaired=0, error_records=0, scored_records=0,
                raw_covered=0, raw_known=0)
            for t in data['rows']:
                rr = t['records']
                true = sum(r['true_cancel'] for r in rr)
                false = sum(r['false_cancel'] for r in rr)
                repairs = sum(r['true_cancel'] and i+1 < len(rr) and
                    not rr[i+1]['bad'] and rr[i+1]['action_legal'] and
                    not rr[i+1]['cancel'] for i, r in enumerate(rr))
                assert true + false == sum(r['cancel'] for r in rr)
                assert true == sum(r['bad'] and r['cancel'] for r in rr)
                assert false == sum(not r['bad'] and r['cancel'] for r in rr)
                c.update(queries=1, auditable_marks=true+false, true_marks=true,
                    false_marks=false, immediate_repairs=repairs,
                    whole_repaired=int(repairs > 0 and t['trace_valid'] and t['correct']),
                    error_records=sum(r['bad'] for r in rr), scored_records=len(rr))
                if task == 'main' and t['query'] in tokens:
                    trace = tokens[t['query']]
                    assert hashlib.sha256(np.asarray(trace, np.int32).tobytes()).hexdigest() == t['trace_sha256']
                    c.update(raw_covered=1, raw_known=trace.count(tok.id('<MISTAKE>')))
            assert c['queries'] == 256
            grouped[task, model['group']].append(dict(seed=model['seed'], **c))
    for (task, group), rows in grouped.items():
        totals = {k: sum(r[k] for r in rows) for k in rows[0] if k != 'seed'}
        totals['raw_marks'] = totals['raw_known'] if totals['raw_covered'] == totals['queries'] else None
        totals['per_seed'] = rows
        assert totals['scored_records'] == summary['tasks'][task][group]['all']['n']
        totals['detection'] = detection_metrics(totals)
        for row in rows:
            row['detection'] = detection_metrics(row)
        # Independent record-audit definition; shared replay counts remain in the source summary.
        totals['shared_replay_true_marks'] = summary['tasks'][task][group]['true_marks']
        totals['shared_replay_repairs'] = summary['tasks'][task][group]['repairs']
        result['groups'].setdefault(task, {})[group] = totals
    out = ROOT / 'outputs/analysis/correction_mechanisms' / manifest['cohort']
    (out / 'marker_counts.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# 自然 MISTAKE 检错：混淆矩阵与分类指标', '',
        '单位是可核验完整动作记录；实际正类=记录出错，预测正类=该记录输出 MISTAKE。',
        'TP：错误且标记；TN：无错且未标记；FP：无错但标记；FN：错误但未标记。',
        '仅统计严格语义审计可评分范围，非法动作后的后缀与不完整记录排除。每组两种子合计；保留每种子结果于 JSON。',
        'Precision=TP/(TP+FP)；Recall=TP/(TP+FN)；Specificity=TN/(TN+FP)；F1=2TP/(2TP+FP+FN)。',
        'Accuracy=(TP+TN)/总记录数；Balanced accuracy=(Recall+Specificity)/2。分母为零记作缺失。',
        '检错准确率与导航答案准确率、整条 CoT 合法率分别衡量不同目标。多数无错记录会使 Accuracy 偏高，应同时查看 Recall、F1 与平衡准确率。']
    for task, groups in result['groups'].items():
        lines += ['', '## '+task, '', '|模型组|TP|TN|FP|FN|Precision|Recall|F1|Specificity|Accuracy|Balanced accuracy|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for group, row in groups.items():
            if int(group.split('_p')[1]) == 0: continue
            m = row['detection']
            rates = ['—' if m[k] is None else f'{m[k]:.2%}' for k in
                     ['precision','recall','f1','specificity','accuracy','balanced_accuracy']]
            lines.append('|'+group+'|'+'|'.join(str(m[k]) for k in ['tp','tn','fp','fn'])+'|'+'|'.join(rates)+'|')
    (out/'MARKER_METRICS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('MARKER SUMMARY', len(result['sources']), 'frozen files; no inference')


def plot(data, manifest, out):
    # Reuse the same styles, Chinese font, model labels and graph ordering.
    from report import plt, COLORS, TASKS, LABELS, label, save
    depths = sorted({m['layers'] for m in manifest['models']})
    groups = {d: sorted({m['group'] for m in manifest['models'] if m['layers'] == d},
                       key=lambda g: int(g.split('_p')[1])) for d in depths}
    specs = [('auditable_marks', '可核验 MISTAKE 数'),
             ('true_marks', '标对错误记录数'),
             ('unmarked_errors', '未标出错误记录数'),
             ('immediate_repairs', '下一条修复成功次数'),
             ('whole_repaired', '整条修复成功轨迹数')]

    def value(task, group, metric):
        row = data['groups'][task][group]
        if metric == 'unmarked_errors':
            # Same complete-record audit for both terms; count records, not error fields.
            assert 0 <= row['true_marks'] <= row['error_records']
            return row['error_records'] - row['true_marks']
        return row[metric]

    # One model group and graph per panel; colors identify the five metrics.
    panels = [(depth, g) for depth in depths for g in groups[depth]
              if int(g.split('_p')[1]) > 0]
    metric_colors = ['#277DA1', '#459B76', '#D65A4A', '#E9A23B', '#8864AA']
    short_labels = ['MISTAKE', '标对', '未标出', '下一条\n修复', '整条\n修复']
    fig, aa = plt.subplots(len(panels), len(TASKS), figsize=(21, 3*len(panels)+2), squeeze=False)
    fig.subplots_adjust(top=.94, bottom=.13, hspace=.65, wspace=.3)
    for row, (depth, g) in enumerate(panels):
        for col, task in enumerate(TASKS):
            ax = aa[row, col]
            values = [value(task, g, metric) for metric, _ in specs]
            for x, ((_, title), count, color) in enumerate(zip(specs, values, metric_colors)):
                ax.bar(x, count, width=.65, color=color, label=title)
                ax.text(x, count, str(count), ha='center', va='bottom', fontsize=9)
            if row == 0:
                ax.set_title(LABELS[col].replace('\n', ' '), fontsize=13)
            ax.set_xticks(range(len(specs)), short_labels, fontsize=9)
            if col == 0:
                ax.set_ylabel(f'{depth}层 / {label(g)}\n次数 / 轨迹数', fontsize=10)
            # Same graph column uses a common scale across all model settings.
            maximum = max(value(task, group, metric)
                          for _, group in panels for metric, _ in specs)
            ax.set_ylim(0, max(1, maximum)*1.18)
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=.15)
    save(fig, out, '08_natural_mistake_repairs', '自然生成：MISTAKE 标注、漏标与修复',
         '每模型每图 256 个可达查询；每组两种子合计 512 条。仅核验非法动作删失前的完整记录。\n'
         '未标出＝可核验错误记录总数－标对记录数；同一记录多个字段错误只计一条；不可核验后缀不计入。\n'
         '下一条修复要求：标对后紧接的记录合法、无错误且不是 MISTAKE；整条修复按轨迹去重，且要求最终合法并答对。')
    fig, aa = plt.subplots(1, len(depths), figsize=(13, 5), squeeze=False)
    fig.subplots_adjust(top=.8, bottom=.3)
    for col, depth in enumerate(depths):
        ax = aa[0, col]
        for gi, g in enumerate(groups[depth]):
            r = data['groups']['main'][g]
            assert r['raw_marks'] is not None
            values = [r['raw_marks'], r['auditable_marks'], r['true_marks'], r['immediate_repairs'], r['whole_repaired']]
            x = np.arange(5) + (gi-1)*.24
            ax.bar(x, values, width=.23, color=COLORS[int(g.split('_p')[1])], label=label(g))
            for xx, y in zip(x, values): ax.text(xx, y, str(y), ha='center', va='bottom', fontsize=8)
        ax.set_xticks(range(5), ['原始全部\nMISTAKE', '可核验\nMISTAKE', '标对次数', '下一条\n修复次数', '整条修复\n轨迹数'])
        ax.set_title(f'{depth}层 / 普通 N100')
        ax.set_ylabel('次数 / 轨迹数');ax.spines[['top', 'right']].set_visible(False);ax.margins(y=.2)
    save(fig, out, '09_main_raw_mistake_counts', '普通 N100：原始 MISTAKE 全量计数与可核验计数',
         '仅普通 N100 保留完整原始 token，逐轨迹哈希核对；其他图原始全量未知，不以可核验计数代替。\n'
         '每组两种子合计 512 条；整条修复按轨迹去重；完整计数、误报及每种子结果见 marker_counts.json。')
    if all('detection' in data['groups'][task][g] for _,g in panels for task in TASKS):
        from matplotlib.ticker import PercentFormatter
        for name, specs2, title, percent in [
            ('10_mistake_confusion', [('tp','TP 标对'),('tn','TN 正确未标'),('fp','FP 误标'),('fn','FN 漏标')],
             '自然 MISTAKE 检错：TP、TN、FP、FN', False),
            ('11_mistake_detection_metrics', [('precision','精确率'),('recall','召回率'),('f1','F1'),
                ('specificity','特异度'),('accuracy','准确率'),('balanced_accuracy','平衡准确率')],
             '自然 MISTAKE 检错：分类指标', True)]:
            fig, aa = plt.subplots(len(panels), len(TASKS), figsize=(23,3*len(panels)+2), squeeze=False)
            fig.subplots_adjust(top=.94,bottom=.13,hspace=.65,wspace=.3)
            palette=['#459B76','#277DA1','#E9A23B','#D65A4A','#8864AA','#6E777D']
            for row,(depth,g) in enumerate(panels):
                for col,task in enumerate(TASKS):
                    ax=aa[row,col];metrics=data['groups'][task][g]['detection']
                    for x,((key,caption),color) in enumerate(zip(specs2,palette)):
                        y=metrics[key]
                        if y is None:
                            ax.text(x,.02,'缺失',ha='center',fontsize=8);continue
                        ax.bar(x,y,width=.65,color=color,label=caption)
                        ax.text(x,y,f'{y:.1%}' if percent else str(y),ha='center',va='bottom',fontsize=8)
                    if row==0: ax.set_title(LABELS[col].replace('\n',' '),fontsize=13)
                    ax.set_xticks(range(len(specs2)),
                        ['精确率','召回率','F1','特异度','准确率','平衡\n准确率'] if percent else ['TP','TN','FP','FN'],fontsize=8)
                    if col==0: ax.set_ylabel(f'{depth}层 / {label(g)}\n'+('比例' if percent else '记录数'))
                    if percent: ax.set_ylim(0,1.15);ax.yaxis.set_major_formatter(PercentFormatter(1))
                    else:
                        maximum=max(data['groups'][task][gg]['detection'][k] for _,gg in panels for k,_ in specs2)
                        ax.set_ylim(0,max(1,maximum)*1.18)
                    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15)
            save(fig,out,name,title,
                 '实际正类＝完整记录出错；预测正类＝该记录输出 MISTAKE。TP 错且标记；TN 无错未标；FP 无错却标记；FN 错但未标。\n'
                 '同一可核验范围；每组两种子合计；排除不可评分后缀。分类准确率不等于导航答案准确率；类别不平衡时结合召回率、F1 与平衡准确率解读。')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    aggregate(p.parse_args().manifest)
