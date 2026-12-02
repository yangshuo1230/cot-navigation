"""Chinese report. Decodability is kept separate from identity cues and from causation."""

from __future__ import annotations

from common import STUDY, load_json

MARGIN = 0.05
SWAP_HIGH = 0.60
SWAP_LOW = 0.55
SWAP_MIN = 20
REL_GAP = 0.25
PRIMARY_SIZES = ("n12", "n16", "n24")
CLAIM_TASKS = (
    "stack_set",
    "visited",
    "search_ancestors",
    "parent_next",
    "out_neighbors",
    "out_neighbors_open",
    "parent_out",
    "parent_open",
)
PEAK_TASKS = ("out_neighbors", "out_neighbors_open", "parent_next", "stack_set")
TASK_ZH = {
    "stack_set": "栈集合",
    "visited": "已访问",
    "search_ancestors": "搜索祖先",
    "out_neighbors": "出邻居",
    "out_neighbors_open": "未访问出邻居",
    "parent_out": "下一父亲的出邻居",
    "parent_open": "下一父亲的未访问出邻居",
    "dag_ancestors": "DAG 祖先",
    "parent_next": "下一展开的父亲",
}


def _metric(task):
    return "top1" if task == "parent_next" else "auprc"


def _grab(pack, task, layer, sl, metric):
    if not pack:
        return None
    return pack.get("cells", {}).get(task, {}).get(str(layer), {}).get(sl, {}).get(metric)


def _fmt(cell):
    if not cell:
        return "无"
    return f"{cell['mean']:.3f} [{cell['min']:.3f}, {cell['max']:.3f}]"


def _num(cell):
    if not cell:
        return "无"
    return f"{cell['mean']:.3f}"


def _baseline(task, controls, identity, embedding, shuffle, untrained, layer):
    metric = _metric(task)
    values = []
    for pack, layer_id in ((embedding, 0), (identity, 0)):
        cell = _grab(pack, task, layer_id, "all", metric)
        if cell:
            values.append(cell["mean"])
    if shuffle:
        cell = _grab(shuffle, task, layer, "all", metric)
        if cell:
            values.append(cell["mean"])
    if untrained:
        cell = _grab(untrained, task, layer, "all", metric)
        if cell:
            values.append(cell["mean"])
    if task == "parent_next":
        values.append(float(controls["chance_top1"]))
        for rule in controls["rules"].values():
            accuracy = rule.get("all", {}).get("accuracy")
            if accuracy is not None:
                values.append(float(accuracy))
    else:
        values.append(float(controls["positive_rate_test"][task]))
        freq = controls["frequency"][task].get("auprc")
        if freq is not None:
            values.append(float(freq))
    return max(values) if values else 0.0


def _classify(linear, controls, identity, embedding, shuffle, untrained, n_layers):
    """Layer calls use the pre-specified blocks plus the val-chosen peak.

    Missing the bar at block 1 and the last block does not mean every block
    missed it. ``middle_then_weaker`` means an interior block clears the bar
    and the last block's test score is at least 0.05 lower.
    """

    mid = (n_layers + 1) // 2
    peaks = linear.get("peaks") or {}
    out = {}
    for task in CLAIM_TASKS:
        metric = _metric(task)
        early = _grab(linear, task, 1, "all", metric)
        middle = _grab(linear, task, mid, "all", metric)
        late = _grab(linear, task, n_layers, "all", metric)
        peak = peaks.get(task) if peaks else None
        if early is None or middle is None or late is None:
            out[task] = {
                "status": "missing", "early": early, "mid": middle, "late": late, "peak": peak,
            }
            continue
        base_early = _baseline(task, controls, identity, embedding, shuffle, untrained, 1)
        base_mid = _baseline(task, controls, identity, embedding, shuffle, untrained, mid)
        base_late = _baseline(task, controls, identity, embedding, shuffle, untrained, n_layers)
        above_early = early["mean"] >= base_early + MARGIN
        above_mid = middle["mean"] >= base_mid + MARGIN
        above_late = late["mean"] >= base_late + MARGIN
        grew = late["mean"] >= early["mean"] + MARGIN
        peak_layer = int(peak["val_layer"]) if peak and peak.get("val_layer") else None
        peak_test = peak.get("test") if peak else None
        above_peak = False
        base_peak = None
        if peak_layer and peak_test and peak_test.get("mean") is not None:
            base_peak = _baseline(task, controls, identity, embedding, shuffle, untrained, peak_layer)
            above_peak = peak_test["mean"] >= base_peak + MARGIN
        interior = []
        if above_mid:
            interior.append(middle["mean"])
        if above_peak and peak_layer not in (1, n_layers):
            interior.append(peak_test["mean"])
        weaker = bool(interior) and late["mean"] <= max(interior) - MARGIN
        if weaker:
            status = "middle_then_weaker"
        elif above_early and grew:
            status = "shallow_and_deeper"
        elif above_early:
            status = "shallow"
        elif above_late and grew:
            status = "deeper"
        elif above_mid or (above_peak and peak_layer not in (1, n_layers)):
            status = "middle"
        elif above_late:
            status = "late"
        else:
            status = "not_decoded"
        out[task] = {
            "status": status,
            "early": early,
            "mid": middle,
            "late": late,
            "peak": peak,
            "above": {
                "first": above_early,
                "mid": above_mid,
                "last": above_late,
                "peak": above_peak,
            },
            "base_early": round(base_early, 4),
            "base_mid": round(base_mid, 4),
            "base_late": round(base_late, 4),
            "base_peak": None if base_peak is None else round(base_peak, 4),
            "metric": metric,
        }
    return out


def _names(tasks):
    if not tasks:
        return "没有"
    return "、".join(TASK_ZH[task] for task in tasks)


def _status_groups(classified):
    groups = {name: [] for name in (
        "shallow", "shallow_and_deeper", "deeper", "middle", "middle_then_weaker",
        "late", "not_decoded", "missing",
    )}
    for task, row in classified.items():
        groups[row["status"]].append(task)
    return groups


def _seed_sentence(cell_a, cell_b):
    if not cell_a or not cell_b:
        return "缺一个 seed 的分数"
    gap = abs(cell_a["mean"] - cell_b["mean"])
    span = max(cell_a["max"] - cell_a["min"], cell_b["max"] - cell_b["min"])
    if gap <= span + 1e-9:
        return f"seed 差 {gap:.3f}，不超过探针初始化极差 {span:.3f}"
    return f"seed 差 {gap:.3f}，大于探针初始化极差 {span:.3f}"


def _swap_sentence(entry, layer):
    if not entry:
        return "无配对结果"
    support = int(entry.get("support_pairs") or 0)
    layer_cell = entry.get("layers", {}).get(str(layer))
    if support < SWAP_MIN:
        shown = "无" if not layer_cell else f"{layer_cell['mean']:.3f}"
        return f"只有 {support} 对，检验效力不足（得分 {shown}）"
    if not layer_cell:
        return f"{support} 对，但该层没有得分"
    score = layer_cell["mean"]
    if score >= SWAP_HIGH:
        return f"对调得分 {score:.3f}（{support} 对），两条隐藏状态能对上各自的标签"
    if score <= SWAP_LOW:
        return f"对调得分 {score:.3f}（{support} 对），不能靠对调把两种历史分开"
    return f"对调得分 {score:.3f}（{support} 对），落在 0.55 和 0.60 之间，不算分开也不算分不开"


def _peak_sentence(peaks):
    rels = []
    bits = []
    for task in PEAK_TASKS:
        peak = peaks.get(task) if peaks else None
        if not peak or not peak.get("test"):
            bits.append(f"{TASK_ZH[task]}没有 val 峰值")
            continue
        rels.append(peak["relative"])
        bits.append(
            f"{TASK_ZH[task]}的 val 峰值在第 {peak['val_layer']} 块"
            f"（相对深度 {peak['relative']:.2f}），该层 test {_metric(task)} {peak['test']['mean']:.3f}"
        )
    if len(rels) < 2:
        return "；".join(bits) + "。峰值比较的层数不够。"
    spread = max(rels) - min(rels)
    tail = (
        f"相对深度极差 {spread:.2f}，预先规定的 0.25 以上，这几项的可解码峰值不在同一相对深度。"
        if spread >= REL_GAP
        else f"相对深度极差 {spread:.2f}，没有达到预先规定的 0.25，不能说它们的可解码峰值分开了。"
    )
    return "；".join(bits) + "。" + tail


def _table(runs, size, summary):
    lines = [
        "打乱列是第 1 块。parent_next 行是 top-1，其余行是 AUPRC。",
        "",
        "| 模型 | 步数 | 任务 | embedding | 身份 | 打乱 | 第1块 | 中间块 | 最后一块 |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    identity = summary["identity"]
    for run in runs:
        pack = summary["fits"][run["id"]][size]
        linear = pack["linear"]
        n_layers = int(run["layers"])
        mid = (n_layers + 1) // 2
        for task in CLAIM_TASKS:
            metric = _metric(task)
            shuffle = pack.get("shuffle")
            cells = [
                _num(_grab(pack["embedding"], task, 0, "all", metric)),
                _num(_grab(identity[run["difficulty"]][size], task, 0, "all", metric)),
                _num(_grab(shuffle, task, 1, "all", metric)) if shuffle else "无",
                _num(_grab(linear, task, 1, "all", metric)),
                _num(_grab(linear, task, mid, "all", metric)),
                _num(_grab(linear, task, n_layers, "all", metric)),
            ]
            label = TASK_ZH[task] + (" top-1" if task == "parent_next" else " AUPRC")
            lines.append(
                f"| {run['id']} | {run['step']} | {label} | " + " | ".join(cells) + " |"
            )
    return lines


def _write_run_claims(lines, run, size, summary):
    pack = summary["fits"][run["id"]][size]
    controls = summary["controls"][run["difficulty"]][size]
    classified = _classify(
        pack["linear"], controls, summary["identity"][run["difficulty"]][size],
        pack["embedding"], pack.get("shuffle"), pack.get("untrained"), int(run["layers"]),
    )
    groups = _status_groups(classified)
    passed = {slot: [] for slot in ("first", "mid", "last", "peak")}
    for task, row in classified.items():
        above = row.get("above") or {}
        for slot, flag in above.items():
            if flag:
                passed[slot].append(task)
    lines.append(
        f"{run['id']}（{run['step']} 步，{run['layers']} 层，seed {run['model_seed']}）："
        f"第 1 块高于对照的是 {_names(passed['first'])}；"
        f"中间块高于对照的是 {_names(passed['mid'])}；"
        f"最后一块高于对照的是 {_names(passed['last'])}；"
        f"val 峰值层的 test 高于对照的是 {_names(passed['peak'])}；"
        f"中间层可读且末层至少低 0.05 的是 {_names(groups['middle_then_weaker'])}；"
        f"这四个读数都没有高出对照的是 {_names(groups['not_decoded'])}。"
        f"末层没过线只说明最后一块的这份读出没过线。"
    )
    n_layers = int(run["layers"])
    for task in ("stack_set", "parent_open", "parent_out", "parent_next"):
        row = classified[task]
        if row["status"] == "missing":
            continue
        peak = row.get("peak") or {}
        peak_txt = "无"
        if peak.get("test") and peak.get("val_layer"):
            peak_txt = f"第 {peak['val_layer']} 块 {_fmt(peak['test'])}，门槛 {row['base_peak']:.3f}"
        lines.append(
            f"- {TASK_ZH[task]}：第 1 块 {_fmt(row['early'])}，门槛 {row['base_early']:.3f}；"
            f"中间块 {_fmt(row['mid'])}，门槛 {row['base_mid']:.3f}；"
            f"最后一块 {_fmt(row['late'])}，门槛 {row['base_late']:.3f}；"
            f"val 峰值层 {peak_txt}。"
        )
    lift_bits = []
    for task in ("stack_set", "parent_out", "parent_open"):
        row = classified[task]
        if row["status"] == "missing":
            continue
        lift_bits.append(f"{TASK_ZH[task]} {row['late']['mean'] - row['base_late']:+.3f}")
    if lift_bits:
        lines.append("最后一块相对各自对照的 AUPRC 超出：" + "，".join(lift_bits) + "。parent_next 是 top-1，不和这些 AUPRC 相减。")
    mlp_bits = []
    for task in ("stack_set", "parent_next", "out_neighbors", "out_neighbors_open"):
        metric = _metric(task)
        left = _grab(pack["linear"], task, n_layers, "all", metric)
        right = _grab(pack["mlp"], task, n_layers, "all", metric)
        if not left or not right:
            continue
        delta = right["mean"] - left["mean"]
        if delta >= MARGIN:
            relation = "MLP 更高"
        elif delta <= -MARGIN:
            relation = "线性更高"
        else:
            relation = "两者相差不到 0.05"
        mlp_bits.append(f"{TASK_ZH[task]} {relation}（线性 {_num(left)}，MLP {_num(right)}）")
    if mlp_bits:
        lines.append("固定 MLP 和线性头在最后一块：" + "；".join(mlp_bits) + "。")
    lines.append(_peak_sentence(pack["linear"].get("peaks")))
    matched = summary["matched"][run["id"]][size]
    kind = matched["kinds"].get("linear", {})
    lines.append(
        f"同结点不同历史共 {matched['n_same_node_pairs']} 对；DAG 祖先不同的配对是 "
        f"{matched['dag_ancestor_differing_pairs']}。"
    )
    for task in ("stack_set", "visited", "search_ancestors", "parent_next", "parent_open"):
        lines.append(f"- 对调，{TASK_ZH[task]}，第 1 块：{_swap_sentence(kind.get(task), 1)}")
        lines.append(f"- 对调，{TASK_ZH[task]}，最后一块：{_swap_sentence(kind.get(task), n_layers)}")
    free = summary["free"][run["id"]][size]
    behavior = free["behavior"]
    lines.append(
        f"自由生成 {behavior['n_queries']} 条：最终 YES/NO 准确率 {_fmt_rate(behavior['answer_accuracy'])}，"
        f"格式失败 {_fmt_rate(behavior['format_fail_rate'])}，"
        f"完整轨迹合法 {_fmt_rate(behavior['trace_legal_rate'])}，"
        f"合法前缀平均 {behavior['mean_legal_nodes']:.2f} 个结点，"
        f"参考轨迹平均 {behavior['mean_reference_nodes']:.2f} 个结点，"
        f"打上标签的位置 {behavior['n_legal_positions']}。"
    )
    if behavior["n_legal_positions"] and free.get("linear"):
        for task in ("stack_set", "parent_next", "visited"):
            metric = _metric(task)
            ref = _grab(pack["linear"], task, n_layers, "all", metric)
            gen = _grab(free["linear"], task, n_layers, "all", metric)
            lines.append(f"- 自由生成迁移，{TASK_ZH[task]}，最后一块：参考 {_num(ref)}，合法前缀 {_num(gen)}。")
    return classified


def _fmt_rate(value):
    if value is None:
        return "无"
    return f"{float(value):.3f}"


def _phase_lines(run, size, summary):
    pack = summary["fits"][run["id"]][size]["linear"]
    lines = []
    for task in ("stack_set", "parent_next", "parent_open"):
        metric = _metric(task)
        bits = []
        for sl in ("down", "backtrack_1", "backtrack_multi"):
            cell = _grab(pack, task, int(run["layers"]), sl, metric)
            count = _grab(pack, task, int(run["layers"]), sl, "n_positions")
            n = "无" if not count else str(int(round(count["mean"])))
            bits.append(f"{sl} {_num(cell)}（位置 {n}）")
        lines.append(f"{TASK_ZH[task]} 在最后一块按阶段：" + "，".join(bits) + "。")
    return lines


def write():
    summary = load_json(STUDY / "summary.json")
    timing = summary["timing"]
    synthetic = summary["synthetic"]
    lines = []
    lines.append("# DFS Nodes 深度隐藏状态探针")
    lines.append("")
    lines.append("这份报告只回答隐藏状态里能不能读出搜索状态。它不回答模型是否靠这些状态做预测。")
    lines.append("")
    lines.append("## 读数规则")
    lines.append("")
    lines.append(
        "主探针是固定词表上的线性读出，图内结点做 mask。集合任务看查询加权的 AUPRC，"
        "parent_next 看 top-1。第 1 块、中间块 ceil(L/2) 和最后一块是事先指定的层。"
        f"某一层要高出 embedding、当前结点身份、打乱标签、未训练探针，以及基率或规则基线 {MARGIN:.2f}，才记为可读。"
        "Val 上的峰值层只用来描述，并附上该层的 test 数字；选层不用 test。"
        "线性头有 3 个初始化，表里的区间是初始化极差。简单图的深度曲线只有 seed 0；"
        "简单 L3 的 seed 1 只做同一步数的 seed 对照。困难图两个 seed 都在 1000000 步。"
    )
    lines.append("")
    lines.append(
        f"可分假数据上，线性 AUROC {synthetic['linear_auroc']:.3f}，MLP AUROC {synthetic['mlp_auroc']:.3f}。"
        f"预先写的 40 个 epoch、MLP 学习率 1e-3 在第 40 步 AUROC 只有 0.917，损失还在下降，"
        f"所以最大 epoch 改成了 {synthetic['max_epochs']}。学习率、宽度 64、dropout 0.1、weight decay 和 patience 8 没改。"
        "这是在读取任何导航模型的 test 分数之前做的。"
    )
    lines.append("")
    lines.append(
        "backtrack_multi 就是「至少再弹出直接父结点」的那些位置，也就是操作定义里的跳过已耗尽父结点。"
        "下面的 POP 次数直方图是全部 test 位置，不把这两个名字当成两套样本。"
        "到达目标和搜索耗尽出现在参考轨迹的最后一个结点上，parent_next 和 parent_out / parent_open 在那里被 mask。"
    )
    lines.append("")
    lines.append("## 检查点")
    lines.append("")
    lines.append("| id | 预算 | 角色 | 层 | seed | 步数 | latest 权重相同 |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | --- |")
    for run in summary["runs"]:
        lines.append(
            f"| {run['id']} | {run['budget']} | {run['role']} | {run['layers']} | {run['model_seed']} | "
            f"{run['step']} | {run['latest_match']} |"
        )
    lines.append("")
    lines.append("未启动的运行：")
    for row in summary["missing_runs"]:
        lines.append(f"- 简单 L{row['layers']} seed {row['model_seed']}：{row['reason']}")
    lines.append("")
    lines.append(summary["audit_note"])
    hard_runs = [run for run in summary["runs"] if run["difficulty"] == "hard" and run["budget"] == "matched"]
    if hard_runs and all(run["latest_match"] for run in hard_runs):
        lines.append("困难图的 latest.pt 与 step_01000000.pt 权重相同，所以困难图不再做第二次深度比较。")
    else:
        lines.append("困难图 latest.pt 与 1000000 步编号检查点的权重并不都相同；深度比较仍以编号检查点为准。")
    lines.append("")
    lines.append(
        f"主探针拟合用时 {timing['primary_fit_seconds']:.0f} 秒。扩展规模：{', '.join(timing['extension'])}。"
        f"{timing['extension_reason']}"
    )
    lines.append("")
    lines.append("## 样本")
    lines.append("")
    for difficulty in ("simple", "hard"):
        for size, meta in summary["manifest"][difficulty].items():
            hist = meta["phase_hist"]["test"]
            pops = meta["pop_hist"]["test"]
            pop_text = ", ".join(f"{key}:{value}" for key, value in sorted(pops.items(), key=lambda item: int(item[0])))
            lines.append(
                f"- {difficulty} {size}：位置 {meta['n_positions']}，配额 {meta['quota']}，"
                f"加倍 {meta['doubled']}，test 多级回退位置 {meta['test_multi_positions']}。"
                f"test 阶段 {hist}。test POP 次数 {pop_text}。"
            )
    lines.append("")
    lines.append("同一 sample、同一条轨迹和同一个 struct_hash 都不跨 split。这个检查在写清单时已经作为断言跑过。")
    lines.append("")

    for difficulty in ("simple", "hard"):
        lines.append(f"## 同预算深度：{difficulty}")
        lines.append("")
        if difficulty == "simple":
            lines.append("深度曲线只用 seed 0 的 600000 步。seed 1 只有 L3 有同一步的检查点，不画进深度曲线。")
        else:
            lines.append("困难图 L3/L6/L9/L12 的 seed 0 和 seed 1 都是 1000000 步。层号相同不等于表示相同。")
        lines.append("")
        depth_runs = [
            run for run in summary["runs"]
            if run["difficulty"] == difficulty and run["role"] == "depth" and run["budget"] == "matched"
        ]
        depth_runs.sort(key=lambda run: (run["layers"], run["model_seed"]))
        for size in PRIMARY_SIZES:
            if size not in timing["sizes"]:
                continue
            lines.append(f"### {difficulty} {size}")
            lines.append("")
            lines.extend(_table(depth_runs, size, summary))
            lines.append("")
            classified_by_seed = {}
            for run in depth_runs:
                classified_by_seed[run["model_seed"]] = _write_run_claims(lines, run, size, summary)
                lines.extend(_phase_lines(run, size, summary))
                lines.append("")
            if difficulty == "hard" and 0 in classified_by_seed and 1 in classified_by_seed:
                disagree = [
                    TASK_ZH[task]
                    for task in CLAIM_TASKS
                    if classified_by_seed[0][task]["status"] != classified_by_seed[1][task]["status"]
                ]
                if disagree:
                    lines.append("两个 seed 的可读性分类不一致：" + "、".join(disagree) + "。")
                else:
                    lines.append("两个 seed 的可读性分类一致。")
                run0 = next(run for run in depth_runs if run["model_seed"] == 0 and run["layers"] == max(r["layers"] for r in depth_runs))
                run1 = next(run for run in depth_runs if run["model_seed"] == 1 and run["layers"] == run0["layers"])
                bits = []
                for task in ("stack_set", "parent_next", "out_neighbors_open"):
                    metric = _metric(task)
                    a = _grab(summary["fits"][run0["id"]][size]["linear"], task, run0["layers"], "all", metric)
                    b = _grab(summary["fits"][run1["id"]][size]["linear"], task, run1["layers"], "all", metric)
                    bits.append(f"{TASK_ZH[task]} {_seed_sentence(a, b)}")
                lines.append("最深层最后一块的 seed 对照：" + "；".join(bits) + "。")
                lines.append("")
        if difficulty == "simple":
            seed_run = next((run for run in summary["runs"] if run["id"] == "simple_L3_s1_matched"), None)
            curve = next((run for run in depth_runs if run["layers"] == 3), None)
            if seed_run and curve:
                lines.append("### 简单 L3 的 seed 对照")
                lines.append("")
                lines.append("这是 600000 步的同深度对照，不是深度曲线的第二个点。")
                for size in PRIMARY_SIZES:
                    if size not in timing["sizes"]:
                        continue
                    bits = []
                    for task in ("stack_set", "parent_next", "visited"):
                        metric = _metric(task)
                        a = _grab(summary["fits"][curve["id"]][size]["linear"], task, 3, "all", metric)
                        b = _grab(summary["fits"][seed_run["id"]][size]["linear"], task, 3, "all", metric)
                        bits.append(f"{TASK_ZH[task]} {_seed_sentence(a, b)}")
                    lines.append(f"{size}：" + "；".join(bits) + "。")
                lines.append("")

    lines.append("## 最新检查点")
    lines.append("")
    lines.append("这一节的步数并不相同，不能当成第二条深度曲线。困难图的最新点就是上面的 1000000 步，不在这里重复。")
    lines.append("")
    latest = [run for run in summary["runs"] if run["role"] == "latest"]
    latest.sort(key=lambda run: (run["layers"], run["model_seed"]))
    for size in PRIMARY_SIZES:
        if size not in timing["sizes"]:
            continue
        lines.append(f"### 最新检查点 {size}")
        lines.append("")
        lines.extend(_table(latest, size, summary))
        lines.append("")
        for run in latest:
            _write_run_claims(lines, run, size, summary)
            lines.append("")
    lines.append("简单 L9 seed 1 和 L12 seed 1 的目录不存在，训练没有启动。简单 L6 seed 1 只有 70000 步的检查点。")
    lines.append("")

    extension = [size for size in timing["sizes"] if size not in PRIMARY_SIZES]
    if extension:
        lines.append("## 扩展规模")
        lines.append("")
        lines.append("这些规模单独报告，不并进 N12/N16/N24 的结论。")
        lines.append("")
        for difficulty in ("simple", "hard"):
            depth_runs = [
                run for run in summary["runs"]
                if run["difficulty"] == difficulty and run["role"] == "depth" and run["budget"] == "matched"
            ]
            for size in extension:
                lines.append(f"### {difficulty} {size}")
                lines.append("")
                for run in sorted(depth_runs, key=lambda run: (run["layers"], run["model_seed"])):
                    _write_run_claims(lines, run, size, summary)
                lines.append("")

    lines.append("## 按规模的回答")
    lines.append("")
    lines.append("下面只使用同预算深度曲线。简单图是 seed 0，困难图同时看两个 seed，分类不一致时写明。")
    lines.append("")
    for difficulty in ("simple", "hard"):
        depth_runs = [
            run for run in summary["runs"]
            if run["difficulty"] == difficulty and run["role"] == "depth" and run["budget"] == "matched"
        ]
        signatures = []
        for size in PRIMARY_SIZES:
            if size not in timing["sizes"]:
                continue
            lines.append(f"### {difficulty} {size}")
            lines.append("")
            per_seed = []
            for run in sorted(depth_runs, key=lambda item: (item["layers"], item["model_seed"])):
                pack = summary["fits"][run["id"]][size]
                classified = _classify(
                    pack["linear"], summary["controls"][difficulty][size],
                    summary["identity"][difficulty][size], pack["embedding"],
                    pack.get("shuffle"), pack.get("untrained"), int(run["layers"]),
                )
                groups = _status_groups(classified)
                per_seed.append((run, groups, classified))
            if difficulty == "hard":
                by_layer = {}
                for run, groups, classified in per_seed:
                    by_layer.setdefault(run["layers"], {})[run["model_seed"]] = groups
                shallow = []
                deeper = []
                for task in CLAIM_TASKS:
                    flags = []
                    for layer, seeds in by_layer.items():
                        if 0 not in seeds or 1 not in seeds:
                            continue
                        left = task in seeds[0]["shallow"] or task in seeds[0]["shallow_and_deeper"]
                        right = task in seeds[1]["shallow"] or task in seeds[1]["shallow_and_deeper"]
                        flags.append(left and right)
                    if flags and all(flags):
                        shallow.append(task)
                    late_flags = []
                    for layer, seeds in by_layer.items():
                        if 0 not in seeds or 1 not in seeds:
                            continue
                        late_flags.append(task in seeds[0]["deeper"] and task in seeds[1]["deeper"])
                    if late_flags and all(late_flags):
                        deeper.append(task)
                lines.append(f"两个 seed、各个深度都在第 1 块高于对照的是 {_names(shallow)}。")
                lines.append(f"两个 seed、各个深度都要到更深的块才高于对照的是 {_names(deeper)}。")
                lines.append("其余任务在深度或 seed 之间不一致，以上面各模型的段落为准，不概括成一条深度规律。")
                signatures.append((tuple(shallow), tuple(deeper)))
            else:
                by_layer = {run["layers"]: groups for run, groups, _classified in per_seed}
                shallow = []
                deeper = []
                for task in CLAIM_TASKS:
                    if by_layer and all(
                        task in groups["shallow"] or task in groups["shallow_and_deeper"]
                        for groups in by_layer.values()
                    ):
                        shallow.append(task)
                    if by_layer and all(task in groups["deeper"] for groups in by_layer.values()):
                        deeper.append(task)
                lines.append(f"seed 0 的各个深度里，第 1 块已经高于对照的是 {_names(shallow)}。")
                lines.append(f"各个深度都要到更深的块才高于对照的是 {_names(deeper)}。")
                lines.append("只在部分深度出现的任务留在上面的分模型段落里，不写成所有深度共有。")
                signatures.append((tuple(shallow), tuple(deeper)))
            # matched and parent-vs-stack from the deepest seed-0 model
            deepest = max(depth_runs, key=lambda run: (run["layers"], -run["model_seed"]))
            if difficulty == "hard":
                deepest = next(run for run in depth_runs if run["layers"] == max(r["layers"] for r in depth_runs) and run["model_seed"] == 0)
            pack = summary["fits"][deepest["id"]][size]
            classified = _classify(
                pack["linear"], summary["controls"][difficulty][size],
                summary["identity"][difficulty][size], pack["embedding"],
                pack.get("shuffle"), pack.get("untrained"), int(deepest["layers"]),
            )
            def _lift(task):
                row = classified[task]
                if row["status"] == "missing":
                    return f"{TASK_ZH[task]} 缺分数"
                return f"{TASK_ZH[task]} {row['late']['mean'] - row['base_late']:+.3f}"

            lines.append(
                "以 "
                + deepest["id"]
                + " 的最后一块看后继集合和完整栈："
                + "，".join(_lift(task) for task in ("stack_set", "parent_out", "parent_open"))
                + "。"
            )
            parent = classified["parent_next"]
            if parent["status"] == "missing":
                lines.append("parent_next 缺最后一块的分数。")
            else:
                lines.append(
                    f"parent_next 最后一块 top-1 {parent['late']['mean']:.3f}，门槛 {parent['base_late']:.3f}。"
                    "这个 top-1 不和栈的 AUPRC 直接比较。"
                )
            matched = summary["matched"][deepest["id"]][size]["kinds"].get("linear", {})
            lines.append("匹配历史（最后一块，线性，查询宏平均）：")
            for task in ("stack_set", "visited", "search_ancestors", "parent_next", "parent_open"):
                lines.append(f"- {TASK_ZH[task]}：{_swap_sentence(matched.get(task), deepest['layers'])}")
            lines.append(_peak_sentence(pack["linear"].get("peaks")))
            lines.append("")
        if signatures and len({item for item in signatures}) == 1 and len(signatures) == len(PRIMARY_SIZES):
            lines.append(f"{difficulty} 的 N12、N16、N24 在「各深度都浅层可读」和「各深度都更深才可读」这两个集合上一致。")
        else:
            lines.append(f"{difficulty} 的主规模没有共享同一组浅层任务和深层任务，结论停在每个规模自己的段落。")
        lines.append("")

    lines.append("## 三件事分开")
    lines.append("")
    lines.append(
        "可解码：上面写明高于对照的任务和层。能被当前结点身份或静态图解释：没有超过身份、embedding、"
        "打乱或规则基线的分数留在对照里，DAG 祖先是单独命名的静态可达性对照，不并进六组搜索状态。"
        "对行为有因果作用：本轮没有做干预，不声称模型使用了这些可读出的状态。"
    )
    lines.append("")
    lines.append("## 复现")
    lines.append("")
    lines.append("```bash")
    lines.append("cd /mnt/ningxuefei/yangshuo/cot-navigation-unified")
    lines.append("PYTHONPATH=src .venv/bin/python studies/dfs_nodes_depth_probe_20261105/test_labels.py")
    lines.append("PYTHONPATH=src .venv/bin/python studies/dfs_nodes_depth_probe_20261105/run.py")
    lines.append("```")
    lines.append("")
    text = "\n".join(lines)
    (STUDY / "REPORT.md").write_text(text + "\n", encoding="utf-8")
    return text


if __name__ == "__main__":
    write()
