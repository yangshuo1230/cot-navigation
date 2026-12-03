"""Chinese write-up, metric tables, and a few layer plots.

Figures name the threshold, the denominator, and n. They describe linear
readability only.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

LAYERS = ['embed', 'layer1', 'layer2', 'layer3', 'layer4', 'layer5', 'layer6']
ORDER = ('n16', 'n24', 'n32', 'n36', 'n64', 'n100', 'deep', 'wide', 'larger')
ORDINARY = ORDER[:6]
HEADLINES = (
    ('shared/next_token', 'class', '下一词'),
    ('shared/field', 'class', '字段身份'),
    ('true/frontier/stack', 'set', '真实栈集合'),
    ('printed/frontier/stack', 'set', '打印栈集合'),
    ('true/frontier/visited', 'set', '真实已访问'),
    ('printed/frontier/visited', 'set', '打印已访问'),
    ('true/action/unsucc', 'set', '真实未访问后继'),
    ('printed/action/unsucc', 'set', '打印未访问后继'),
    ('true/action/top', 'class', '真实栈顶'),
    ('printed/action/top', 'class', '打印栈顶'),
)


def _fmt(value, digits=3):
    if value is None:
        return 'N/A'
    return f'{float(value):.{digits}f}'


def _load(path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def _block(task, layer, key='primary_0.5'):
    if not task or task.get('status') != 'ok':
        return None
    for item in task.get('layers') or []:
        if item.get('layer') == layer:
            return item.get(key)
    return None


def _value(block, kind):
    if not block or block.get('status') != 'ok':
        return None, 0
    if kind == 'set':
        rows = block.get('n_rows')
        if rows is None:
            rows = (block.get('empty_rows') or 0) + (block.get('nonempty_rows') or 0)
        return block.get('f1'), int(rows or 0)
    return block.get('accuracy'), int(block.get('n') or 0)


def _series(task, kind, key='primary_0.5'):
    values, n = [], None
    for layer in LAYERS:
        value, count = _value(_block(task, layer, key), kind)
        values.append(value)
        if count:
            n = count
    return values, n


def _control_series(task, kind):
    layers = ((task or {}).get('shuffle') or {}).get('layers') or []
    values = []
    n = None
    for item in layers:
        value, count = _value(item.get('primary_0.5'), kind)
        values.append(value)
        if count:
            n = count
    if len(values) != len(LAYERS):
        values = [None] * len(LAYERS)
    return values, n


def _token_value(task, kind):
    layers = ((task or {}).get('token_position') or {}).get('layers') or []
    if not layers:
        return None, 0
    return _value(layers[0].get('primary_0.5'), kind)


def _setup_font():
    import matplotlib
    from matplotlib import font_manager
    matplotlib.rcParams['axes.unicode_minus'] = False
    for name in ('Noto Sans CJK SC', 'Noto Sans CJK JP', 'Source Han Sans SC', 'WenQuanYi Zen Hei', 'Droid Sans Fallback'):
        if any(font.name == name for font in font_manager.fontManager.ttflist):
            matplotlib.rcParams['font.family'] = 'sans-serif'
            matplotlib.rcParams['font.sans-serif'] = [name, 'DejaVu Sans']
            return name
    return None


def _plot(path, title, ylabel, series, hlines, note):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(8.2, 4.8))
    xs = np.arange(len(LAYERS))
    for label, values in series:
        axis.plot(xs, [np.nan if value is None else value for value in values], marker='o', label=label)
    for label, value in hlines:
        if value is not None:
            axis.axhline(value, ls='--', label=label)
    axis.set_xticks(xs)
    axis.set_xticklabels(['embed', 'L1', 'L2', 'L3', 'L4', 'L5', 'L6'])
    axis.set_ylim(0, 1)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.legend(fontsize=8)
    figure.text(0.01, 0.01, note, fontsize=8)
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _ordered(metrics):
    names = [name for name in ORDER if name in metrics]
    names += [name for name in metrics if name not in names]
    return [(name, metrics[name]) for name in names]


def _answer_rows(metrics):
    rows = []
    for setting, payload in _ordered(metrics):
        for split, block in (payload.get('answers') or {}).items():
            overall = block.get('all') or {}
            rows.append({
                'setting': setting, 'split': split, 'n': overall.get('n_queries'),
                'positive_support': overall.get('n_positive_queries'),
                'negative_support': overall.get('n_negative_queries'),
                'coverage': overall.get('answer_coverage'), 'full_accuracy': overall.get('full_accuracy'),
                'tp': overall.get('tp'), 'tn': overall.get('tn'), 'fp': overall.get('fp'), 'fn': overall.get('fn'),
                'invalid_positive': overall.get('invalid_positive'), 'invalid_negative': overall.get('invalid_negative'),
                'precision': overall.get('precision'), 'recall_valid_positive': overall.get('recall'),
                'f1': overall.get('f1'), 'specificity_valid_negative': overall.get('specificity'),
                'balanced_accuracy': overall.get('balanced_accuracy'),
                'positive_support_recall': overall.get('positive_support_recall'),
                'negative_support_specificity': overall.get('negative_support_specificity'),
                'cot_interrupted': block.get('cot_interrupted'), 'forced_stop': block.get('forced_stop'),
                'format_fail': block.get('format_fail'),
            })
    return rows


def _probe_rows(metrics):
    rows = []
    for setting, payload in _ordered(metrics):
        tasks = payload.get('tasks') or {}
        for name, kind, _title in HEADLINES:
            task = tasks.get(name)
            shuffle, _sn = _control_series(task, kind)
            token, _tn = _token_value(task, kind)
            for index, layer in enumerate(LAYERS):
                block = _block(task, layer)
                value, n = _value(block, kind)
                rows.append({
                    'setting': setting, 'task': name, 'layer': layer, 'n_positions': n,
                    'n_queries': None if not block else block.get('n_queries'),
                    'n_cells': None if not block else block.get('n_cells', block.get('n') if kind == 'set' else None),
                    'threshold': None if kind == 'class' else 0.5,
                    'score': value,
                    'score_name': 'f1' if kind == 'set' else 'accuracy',
                    'balanced_accuracy': None if not block else block.get('balanced_accuracy'),
                    'macro_query': None if not block else block.get('macro_query_f1', block.get('macro_query_accuracy')),
                    'precision': None if not block else block.get('precision'),
                    'recall': None if not block else block.get('recall'),
                    'specificity': None if not block else block.get('specificity'),
                    'tp': None if not block else block.get('tp'),
                    'tn': None if not block else block.get('tn'),
                    'fp': None if not block else block.get('fp'),
                    'fn': None if not block else block.get('fn'),
                    'exact_set_accuracy': None if not block else block.get('exact_set_accuracy'),
                    'nonempty_f1': None if not block else block.get('nonempty_f1'),
                    'nonempty_exact_accuracy': None if not block else block.get('nonempty_exact_accuracy'),
                    'shuffle_score': None if index >= len(shuffle) else shuffle[index],
                    'token_position_score': token,
                    'majority_accuracy': None if not block else block.get('majority_accuracy'),
                    'status': None if not task else task.get('status'),
                    'reason': None if not task else task.get('reason'),
                })
    return rows


def _selection_rows(metrics):
    rows = []
    for setting, payload in _ordered(metrics):
        for name, task in (payload.get('tasks') or {}).items():
            if task.get('status') != 'ok':
                continue
            steps = task.get('steps') or []
            train = task.get('train_loss_at_selected') or []
            val = task.get('val_loss_at_selected') or []
            falling = task.get('val_loss_still_falling') or []
            last = task.get('selected_is_last_step') or []
            history = task.get('history') or []
            first_step = history[0]['step'] if history else None
            final_step = history[-1]['step'] if history else None
            for index, layer in enumerate(LAYERS):
                if index >= len(steps):
                    break
                rows.append({
                    'setting': setting, 'task': name, 'layer': layer,
                    'selected_step': steps[index],
                    'first_checked_step': first_step, 'last_checked_step': final_step,
                    'selected_is_first_check': steps[index] == first_step,
                    'selected_is_last_check': bool(last[index]) if index < len(last) else None,
                    'val_still_lower_at_final_check': bool(falling[index]) if index < len(falling) else None,
                    'train_loss': None if index >= len(train) else train[index],
                    'val_loss': None if index >= len(val) else val[index],
                })
    return rows


def _md_table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for row in rows:
        lines.append('| ' + ' | '.join(str(cell) for cell in row) + ' |')
    return '\n'.join(lines)


def _falling(metrics):
    """Count probes whose selected step is the final step for at least one layer."""
    count = probes = 0
    for payload in metrics.values():
        for task in (payload.get('tasks') or {}).values():
            if task.get('status') != 'ok' or 'selected_is_last_step' not in task:
                continue
            probes += 1
            if any(task.get('selected_is_last_step') or []):
                count += 1
    return count, probes


def _selection_sentence(metrics):
    first = last = layers = nan = 0
    for _setting, payload in _ordered(metrics):
        for task in (payload.get('tasks') or {}).values():
            if task.get('status') != 'ok':
                continue
            history = task.get('history') or []
            first_step = history[0]['step'] if history else None
            for row in history:
                for value in list(row.get('train_loss') or []) + list(row.get('val_loss') or []):
                    if value is None or not np.isfinite(value):
                        nan += 1
            steps = task.get('steps') or []
            flags = task.get('selected_is_last_step') or []
            for index, step in enumerate(steps):
                layers += 1
                if step == first_step:
                    first += 1
                if index < len(flags) and flags[index]:
                    last += 1
    return f'已记录的 {layers} 个层里，{first} 个选了第一次检查，{last} 个选了最后一次检查。历史损失里非有限值 {nan} 个。'


def _coverage_sentence(output):
    path = Path(output) / 'features' / 'n100' / 'meta.npz'
    if not path.exists():
        return 'n100 的抽样表已经删除或尚未写出，这里不统计词表覆盖。'
    meta = np.load(path)
    train = meta['split'] == 0
    present = meta['node_mask'][train].any(0)
    positive = meta['true_stack'][train].any(0)
    absent = int((~present).sum())
    never_pos = int((~positive).sum())
    if absent == 0 and never_pos == 0:
        return (
            f'n100 训练集 {int(train.sum())} 个抽样位置覆盖了全部 {int(present.size)} 个显示节点：'
            '每个节点都至少进入过一次集合 loss，也都至少作为真实栈成员出现过。'
            'larger 用的是同一套显示名，所以不是一组从未见过的类别；这些监督来自 n100 图上的随机重命名，不是 larger 自己的搜索。'
        )
    return (
        f'n100 训练集共 {int(train.sum())} 个抽样位置、词表 {int(present.size)} 个节点。'
        f'其中 {absent} 个节点从未出现在训练图里，因而没有进入集合 loss；'
        f'{never_pos} 个节点从未作为真实栈成员出现。'
        '这些节点迁到 larger 时没有对应的成员监督。'
    )


def _agreement_from_meta(output, setting, key):
    """Label agreement on test positions inside the field. Not a probe score."""
    path = Path(output) / 'features' / setting / 'meta.npz'
    if not path.exists():
        return None
    field, target = key.split('/')
    field_id = ('frontier', 'visited', 'candidates', 'action').index(field)
    meta = np.load(path)
    inside = (meta['split'] == 2) & (meta['phase'][:, field_id] == 1)
    if target == 'top':
        ok = inside & (meta['true_top'] >= -1) & (meta['printed_top'] >= -1)
        if not ok.any():
            return None
        equal = meta['true_top'][ok] == meta['printed_top'][ok]
    elif target in ('stack', 'visited', 'succ', 'unsucc'):
        ok = inside & meta[f'true_{target}_ok'] & meta[f'printed_{target}_ok']
        if not ok.any():
            return None
        equal = np.equal(meta[f'true_{target}'][ok], meta[f'printed_{target}'][ok]).all(1)
    else:
        return None
    n_paired = int(equal.size)
    n_agree = int(equal.sum())
    return {'n_paired': n_paired, 'n_agree': n_agree, 'n_disagree': n_paired - n_agree,
            'agreement': n_agree / n_paired}


def write_report(output):
    output = Path(output)
    identity = _load(output / 'identity.json') or {}
    splits = _load(output / 'splits.json') or {}
    metrics = {}
    metric_paths = sorted((output / 'metrics').glob('*.json')) if (output / 'metrics').exists() else []
    for path in metric_paths:
        metrics[path.stem] = json.loads(path.read_text(encoding='utf-8'))
    _write_csv(output / 'tables' / 'answers.csv', _answer_rows(metrics))
    _write_csv(output / 'tables' / 'primary_layers.csv', _probe_rows(metrics))
    _write_csv(output / 'tables' / 'selection.csv', _selection_rows(metrics))
    font = _setup_font()
    figure_notes = []
    figure_dir = output / 'figures'
    for task_name, kind, ylabel, filename, note in (
        ('shared/next_token', 'class', 'accuracy', 'next_token_by_scale.png',
         'Each line is one graph scale. Argmax accuracy on that scale\'s own shared test positions. Not pooled.'),
        ('shared/field', 'class', 'accuracy', 'field_by_scale.png',
         'Each line is one graph scale. Field identity of token t. Not pooled.'),
        ('true/frontier/stack', 'set', 'micro-F1', 'true_stack_by_scale.png',
         'Threshold 0.5. Denominator: nodes present in the current graph. Not pooled across scales.'),
    ):
        series = []
        for name in ORDINARY:
            task = ((metrics.get(name) or {}).get('tasks') or {}).get(task_name)
            if not task or task.get('status') != 'ok':
                continue
            values, n = _series(task, kind)
            series.append((f'{name} (n={n})', values))
        if series:
            _plot(figure_dir / filename, filename.replace('_', ' ').replace('.png', ''), ylabel, series, [], note)
            caption = {
                'next_token_by_scale.png': '各普通规模自己的下一词 argmax 准确率。每条线一个规模，没有跨规模平均。这不是 CoT 合法率。',
                'field_by_scale.png': '各普通规模自己的字段身份 argmax 准确率。每条线一个规模。',
                'true_stack_by_scale.png': '各普通规模自己的真实 frontier 栈集合 micro-F1，阈值 0.5。分母是当前图节点，不是整个 256 词表。',
            }[filename]
            figure_notes.append((f'figures/{filename}', caption))
    n100 = metrics.get('n100') or {}
    tasks = n100.get('tasks') or {}
    if tasks:
        figure_dir = output / 'figures'
        next_task = tasks.get('shared/next_token')
        values, n = _series(next_task, 'class')
        shuffle, _ = _control_series(next_task, 'class')
        token, _tn = _token_value(next_task, 'class')
        lm = (next_task or {}).get('lm_head_prefill') or {}
        _plot(figure_dir / 'next_token.png',
              f'Next-token accuracy, argmax, n={n} test positions',
              'accuracy',
              [('probe', values), ('shuffled train labels', shuffle)],
              [('token+position', token), ('lm_head prefill', lm.get('accuracy'))],
              'Denominator: shared sampled positions. Correct means argmax equals the actual next generated token.')
        figure_notes.append(('figures/next_token.png',
                            f'下一词准确率。决策是 argmax，没有概率阈值。分母是测试集共享抽样位置，n={n}。虚线是词与位置对照，以及同一次 bf16 前向里 lm_head(final_norm(h)) 的参照。'))
        field_task = tasks.get('shared/field')
        values, n = _series(field_task, 'class')
        shuffle, _ = _control_series(field_task, 'class')
        token, _ = _token_value(field_task, 'class')
        _plot(figure_dir / 'field.png',
              f'Field identity accuracy, argmax, n={n} test positions',
              'accuracy', [('probe', values), ('shuffled train labels', shuffle)],
              [('token+position', token)],
              'Denominator: shared positions from all five fields. The label is the field of token t.')
        figure_notes.append(('figures/field.png', f'字段身份准确率。五个字段混合训练。分母是测试集共享位置，n={n}。'))
        state_series = []
        for name, label in (
            ('true/frontier/stack', 'true stack'),
            ('printed/frontier/stack', 'printed stack'),
            ('true/frontier/visited', 'true visited'),
            ('printed/frontier/visited', 'printed visited'),
            ('true/action/unsucc', 'true unvisited successors'),
            ('printed/action/unsucc', 'printed unvisited successors'),
        ):
            values, n = _series(tasks.get(name), 'set')
            state_series.append((f'{label} (n={n})', values))
        _plot(figure_dir / 'state_f1.png',
              'True vs printed micro-F1, threshold 0.5',
              'micro-F1', state_series, [],
              'Denominator: every current-graph node. n is the number of inside-field test positions and can differ by target.')
        figure_notes.append(('figures/state_f1.png',
                            'n100 上真实状态和打印状态的 micro-F1，阈值 0.5。栈和已访问看 frontier 字段内部；未访问直接后继看 action 字段内部。分母是当前图 mask 里的节点，词表里图外节点不计入 TN。完全漏检的 F1 是 0；只有 TP=FP=FN=0 时才是 N/A。'))
        paired = (n100.get('comparisons') or {}).get('frontier/stack') or {}
        if paired.get('status') == 'ok' and paired.get('n_disagree'):
            true_values, printed_values = [], []
            for layer in LAYERS:
                item = next(row for row in paired['layers'] if row['layer'] == layer)
                true_values.append(_value(item.get('true_disagree'), 'set')[0])
                printed_values.append(_value(item.get('printed_disagree'), 'set')[0])
            _plot(figure_dir / 'disagreement.png',
                  f'Stack micro-F1 on true/printed disagreements, threshold 0.5, n={paired.get("n_disagree")}',
                  'micro-F1',
                  [('true probe on disagreements', true_values), ('printed probe on disagreements', printed_values)],
                  [],
                  'Same frontier positions. Each probe is scored on its own label. Agreement rate is in the report.')
            figure_notes.append(('figures/disagreement.png',
                                f'frontier 栈集合在真实标签和打印标签不一致的位置上的 micro-F1，阈值 0.5。配对数 n={paired.get("n_paired")}，不一致 n={paired.get("n_disagree")}，一致率 {_fmt(paired.get("agreement"))}。'))
    falling, probes = _falling(metrics)
    lines = [
        '# In-context DFS 线性探针',
        '',
        '这组实验只回答一个问题：冻结的导航模型，在自然生成的 DFS 轨迹上，某些状态能不能被线性读出来。',
        '读得出来不等于模型在用这些量做搜索，也不能据此说干预残差就会改变搜索。',
        '',
        '## 模型和数据',
        '',
        f'- 检查点：`{identity.get("checkpoint_name")}`，step={identity.get("step")}，SHA256=`{identity.get("sha256")}`。',
        '- 这是 scale_v1、in-context、图规模课程的 6 层 DFS-state 模型。课程按图的规模分阶段，不是按 query hop。没有使用 best.pt、latest.pt、hard DAG、固定图或没有规模课程的 context/l10。',
        f'- 层数 {identity.get("layers")}，宽度 {identity.get("d_model")}，词表 {identity.get("vocab")}，dropout {identity.get("dropout")}。',
        f'- 规模阶段终点：{identity.get("scale_stage_ends")}。训练日志末尾：{identity.get("training_log_tail")}。',
        f'- 规模权重（6 个图根，每个阶段 6 个数）：{identity.get("scale_stage_weights")}。',
        '- 激活：位置 t 的向量是读完 token t 之后的状态。嵌入是第一层之前的 token embedding。layer k 是第 k 个 Transformer block 的输出，取 final_norm 之前。下一词目标是 token t+1。',
        '- 原模型的下一词参照是同一次 bf16 整段前向的 `lm_head(final_norm(h))`。它不是带缓存的逐步解码，也不是 DFS 对错。',
        f'- 提示检查：{identity.get("prompt_check")}。',
        '- 图级划分用 struct_hash。同一张重命名前的图不能跨 train/val/test，也不能跨本实验的数据集。交集为空才会继续。',
        '',
        '## 标签和抽样',
        '',
        '- 轨迹是贪心、bf16、cot_margin=8 的自由生成。没有 teacher forcing，没有动作改写，没有只保留成功轨迹。',
        '- 每个图只有一个 query。训练默认每个规模抽 512 条，按标签和距离分层；验证和测试用该划分的全部 512 条。测试不参与选步、选阈值或早停。',
        '- 共享探针每条轨迹最多 24 个 CoT 位置，并且每个出现过的字段至少留一个。字段探针每个字段最多 8 个位置。记录先随机打乱再轮流抽取，避免只抽到轨迹开头。同一批位置给所有层。',
        '- 读出坐标是显示节点词 `token_id - node_lo`，不是图内部拓扑编号。集合 loss、验证阈值和测试指标都乘当前图的节点 mask，词表里这张图没有的节点不贡献 TN。分类的栈顶和动作参数使用 256 个节点类加一个单独的空/无参数类。',
        '- 一条记录里的真实状态是该记录动作执行前的状态。分号位置也标动作前状态，下一条记录才更新。打印目标是该字段最终印出的内容，不是当前位置已经读到的前缀。before、inside、after 分开评分。非法动作之后的真实状态删失，不补造。',
        '- 共享下一词的标签是实际生成的下一个 token，不是语义上正确的 token。不要把下一词准确率或字段身份准确率叫做 CoT 合法率。',
        '- 真实状态由真实图和实际执行过的合法动作重放。打印出来的栈、已访问和候选不会改写它。动作要等记录的分号读完才执行。非法动作从把它变成非法的那个 token 之后停止真实状态评分；该 token 仍保留动作前状态。',
        '- 打印标签来自实际印出的字段。空栈是空集，栈顶用单独的一类；这时直接后继记为缺失，而不是补一个点。字段没写完或写进了图外 token，也记为缺失。',
        '- 集合探针只在当前图的节点上做 sigmoid。主表阈值固定 0.5。验证集 macro-F1 可以另选一个阈值，并列时更靠近 0.5，只作为补充，不替换 0.5。',
        '- micro 把所有节点成员判断合在一起再算比例。macro 是每条 query 的比例的不加权平均；分母为 0 的 query 记为未定义，不填 0。',
        '- 最终回答单独成表。YES 是可达，NO 是不可达。没有 YES/NO 的答案按真实类别计入 invalid，并在全样本准确率里算错，不改写成 NO。',
        '',
        '## 最终回答',
        '',
        '分母是该划分里实际生成的 query。训练划分是分层抽出的子集，不是全部 50000 条。invalid 不进入常规 recall 的分母；全样本准确率把它们算错。',
        '',
    ]
    answer_header = ['数据', '划分', 'n', '正支持', '负支持', '覆盖率', '全样本准确率', 'TP', 'TN', 'FP', 'FN', 'invalid+', 'invalid-', 'Precision', 'Recall', 'F1', 'Specificity', '平衡准确率']
    answer_body = []
    for row in _answer_rows(metrics):
        if row['split'] != 'test':
            continue
        answer_body.append([
            row['setting'], row['split'], row['n'], row['positive_support'], row['negative_support'],
            _fmt(row['coverage']), _fmt(row['full_accuracy']),
            row['tp'], row['tn'], row['fp'], row['fn'], row['invalid_positive'], row['invalid_negative'],
            _fmt(row['precision']), _fmt(row['recall_valid_positive']), _fmt(row['f1']),
            _fmt(row['specificity_valid_negative']), _fmt(row['balanced_accuracy']),
        ])
    lines.append(_md_table(answer_header, answer_body) if answer_body else '还没有回答指标。')
    lines += ['', '上表只列测试划分。训练和验证的同一套数字在 `tables/answers.csv`。常规 recall 的分母是有效正类回答 TP+FN；正类支持 recall 的分母还加上 invalid 的可达题。全样本准确率把 invalid 算错。只有一类样本时，另一类的 specificity 或 balanced accuracy 是 N/A。这些是导航 YES/NO，不是探针准确率。', '']
    lines += ['## 线性读出', '']
    lines.append('下表按图规模分开，没有把不同规模平均成一个分数。分类任务是 argmax 准确率，集合任务是阈值 0.5 的 micro-F1。n 是该规模自己的测试位置数。集合分母是当前图 mask 中的节点。没有样本的格子是 N/A。')
    lines.append('下一词准确率表示自然轨迹里 token t+1 能不能被线性读出，不是 CoT 合法率，也不是 DFS 动作是否正确。字段身份同样只是当前 token 属于哪个字段。')
    lines.append('')
    head = ['数据', '目标', '嵌入', '第6层', 'n', '查询等权', '平衡', '打乱第6层', '词与位置']
    body = []
    for setting, payload in _ordered(metrics):
        setting_tasks = payload.get('tasks') or {}
        for name, kind, title in HEADLINES:
            task = setting_tasks.get(name)
            embed_block = _block(task, 'embed')
            last_block = _block(task, 'layer6')
            embed, n0 = _value(embed_block, kind)
            last, n6 = _value(last_block, kind)
            shuffle, _ = _control_series(task, kind)
            token, _ = _token_value(task, kind)
            macro_key = 'macro_query_f1' if kind == 'set' else 'macro_query_accuracy'
            reason = '' if not task or task.get('status') == 'ok' else f' ({task.get("reason")})'
            body.append([
                setting, title + reason, _fmt(embed), _fmt(last), n6 or n0 or 0,
                _fmt(None if not last_block else last_block.get(macro_key)),
                _fmt(None if not last_block else last_block.get('balanced_accuracy')),
                _fmt(None if not shuffle else shuffle[-1]), _fmt(token),
            ])
    lines.append(_md_table(head, body) if body else '还没有探针指标。')
    lines += ['', '逐层准确率或 micro-F1、TP/TN/FP/FN、非空集合、exact-set accuracy 和对照都在 `tables/primary_layers.csv`。集合主阈值是 0.5。验证集 macro-F1 另选的阈值写在每层的 `calibrated_threshold` 里，不替换 0.5。分类任务没有 sigmoid 阈值。', '']
    agree_rows = []
    for setting, payload in _ordered(metrics):
        for key, title in (('frontier/stack', 'frontier 栈'), ('frontier/visited', 'frontier 已访问'),
                           ('action/unsucc', 'action 未访问后继'), ('action/top', 'action 栈顶')):
            paired = (payload.get('comparisons') or {}).get(key) or {}
            if paired.get('status') != 'ok':
                paired = _agreement_from_meta(output, setting, key) or {}
            if 'n_paired' not in paired:
                continue
            agree_rows.append([setting, title, paired.get('n_paired'), paired.get('n_agree'),
                               paired.get('n_disagree'), _fmt(paired.get('agreement'))])
    if agree_rows:
        lines += [
            '## 真实状态和打印状态是否一致',
            '',
            '下面只统计两边标签都有定义的字段内部位置。一致率不是探针分数。打印探针用打印标签评分，真实探针用真实标签评分。',
            '',
            _md_table(['数据', '目标', '配对位置', '一致', '不一致', '一致率'], agree_rows),
            '',
        ]
    lines += ['## 图', '']
    if font:
        lines.append(f'图使用字体 {font}。')
    else:
        lines.append('图上的坐标用英文，避免缺中文字体时丢字。每个图对应的中文说明写在下面。')
    lines.append('')
    for path, caption in figure_notes:
        lines += [f'![]({path})', '', caption, '']
    if not figure_notes:
        lines.append('n100 的探针结果还没写出，所以这轮没有层曲线。')
        lines.append('')
    lines += [
        '## 外推',
        '',
        'deep、wide、larger 都使用冻结的 n100 探针，不在外测的 2 条训练图上拟合，也不重新选步或选阈值。节点读出共用 256 维显示词表，所以 larger 的 144 个节点不再因为图内节点数不同而整组跳过。三套外推的回答和探针都按各自规模列出，不并进普通规模的平均。',
        _coverage_sentence(output),
        '',
        '## 抽样轨迹',
        '',
        '案例按测试集下标顺序取第一条干净轨迹、第一条字段写错但动作仍合法的轨迹，以及第一条非法动作轨迹。不是按探针分数挑的。',
        '',
    ]
    cases = _load(output / 'cases' / 'n100.json') or {}
    for kind in ('clean', 'field_error', 'illegal'):
        case = cases.get(kind)
        if not case:
            lines.append(f'- {kind}：这批评测里没有这种轨迹，或者还没生成。')
            continue
        check = case.get('check') or {}
        lines += [
            f'### {kind}，query {case.get("index")}，标签 {case.get("label")}，距离 {case.get("distance")}，预测 {case.get("pred")}',
            '',
            f'审查点：位置 {check.get("t")}，字段 {check.get("field")}，层位 {check.get("stratum")}，token `{check.get("token")}`，下一词 `{check.get("next")}`，下一词对齐 {check.get("next_matches_following_token")}。',
            '',
            '```text',
            case.get('window') or '',
            '```',
            '',
        ]
    lines += [
        '## 训练是否还在下降',
        '',
        f'{probes} 个已完成探针里，有 {falling} 个至少有一层把最后一次检查选成了验证损失最低的一步。这些层在 800 步结束时验证损失仍可能下降。步数没有根据测试集加长。',
        '另外统计了选中第一次检查（第 1 步）的层数，用来看早期验证有没有接住很快过拟合的小探针。逐层选步、训练损失和验证损失在 `tables/selection.csv`。',
        _selection_sentence(metrics),
        '',
        '## 可以得出的结论',
        '',
    ]
    next_task = tasks.get('shared/next_token') if tasks else None
    if next_task and next_task.get('status') == 'ok':
        embed, n = _value(_block(next_task, 'embed'), 'class')
        last_block = _block(next_task, 'layer6')
        last, _ = _value(last_block, 'class')
        majority = None if not last_block else last_block.get('majority_accuracy')
        shuffle, _ = _control_series(next_task, 'class')
        token, _ = _token_value(next_task, 'class')
        lm = (next_task.get('lm_head_prefill') or {}).get('accuracy')
        lines.append(
            f'在 n100 测试集的 {n} 个共享位置上，下一词线性探针的嵌入准确率是 {_fmt(embed)}，第 6 层是 {_fmt(last)}。'
            f'同一批位置上，多数类基线是 {_fmt(majority)}，词与位置对照是 {_fmt(token)}，打乱训练标签后的第 6 层是 {_fmt(None if not shuffle else shuffle[-1])}，模型自己的 lm_head 参照是 {_fmt(lm)}。'
            '这只说明下一词在这些位置上的线性可读性，不说明残差在因果上负责生成这个词。'
        )
    else:
        lines.append('主数据 n100 的探针还没有完成，这里不写读出结论。')
    stack_task = tasks.get('true/frontier/stack') if tasks else None
    if stack_task and stack_task.get('status') == 'ok':
        embed, n = _value(_block(stack_task, 'embed'), 'set')
        last, _ = _value(_block(stack_task, 'layer6'), 'set')
        shuffle, _ = _control_series(stack_task, 'set')
        exact = (_block(stack_task, 'layer6') or {}).get('exact_set_accuracy')
        lines.append(
            f'n100 真实 frontier 栈集合在 {n} 个字段内部位置上，阈值 0.5 的 micro-F1 是嵌入 {_fmt(embed)}、第 6 层 {_fmt(last)}，'
            f'打乱训练标签后的第 6 层是 {_fmt(None if not shuffle else shuffle[-1])}。第 6 层整集完全命中率是 {_fmt(exact)}。'
            'micro-F1 高于打乱对照只表示成员关系有一点线性可读性；整集完全命中率接近 0 时，不能说栈集合被恢复出来。'
        )
    lines += [
        '',
        '集合读出同样只说明线性可读性。真实状态和打印状态分开评分；字段已经印完之后的高分是读出已有文本，不把它叫做规划。',
        '打乱训练集标签、嵌入层、词表加位置这三项对照用来判断读出是否超过这些明显的替代解释。词与位置对照只有一层，名义学习率和 7 层残差探针相同，所以它的有效步长更大。',
        '',
        '## 复现',
        '',
        '```bash',
        'CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m cot_navigation.analysis.reachability.dfs_probe.run',
        '```',
        '',
        '配置在同目录的 `config.json`。种子、抽样上限、阈值规则和检查点哈希都写在配置和 `identity.json` 里。探针完成后会删除激活文件，保留轨迹、抽样下标、线性权重、损失和指标。',
        '',
    ]
    if splits.get('cross_dataset_struct_hash_intersections'):
        lines.append(f'跨数据集结构哈希交集：{splits["cross_dataset_struct_hash_intersections"]}')
    else:
        lines.append('跨数据集结构哈希交集为空。各划分的计数和标签平衡在 `splits.json`。')
    lines.append('')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'report written to {output / "REPORT.md"}', flush=True)
