"""Chinese report for the shortcut audit. Original REPORT.md is left unchanged."""

from __future__ import annotations

from common import checkpoint_specs
from paths import AUDIT, MARGIN, dump_json, load_json

TASK_ZH = {
    "stack_set": "栈集合",
    "visited": "已访问",
    "search_ancestors": "搜索祖先",
    "parent_next": "下一父亲",
    "parent_out": "下一父亲的出邻居",
    "parent_open": "下一父亲的未访问出邻居",
    "out_neighbors": "当前出邻居",
    "out_neighbors_open": "当前未访问出邻居",
}
MASK_ZH = {
    "full": "原任务",
    "drop_current": "去掉当前结点",
    "drop_current_source": "去掉当前结点和起点",
}


def _mean(cell, key):
    if not cell:
        return None
    value = cell.get(key)
    if isinstance(value, dict):
        return value.get("mean")
    return value


def _layer(doc, kind, task, mask, layer):
    try:
        return doc["kinds"][kind]["tasks"][task][mask]["layers"][str(layer)]
    except (KeyError, TypeError):
        return None


def _peak(doc, kind, task, mask):
    try:
        block = doc["kinds"][kind]["tasks"][task][mask]
    except (KeyError, TypeError):
        return None, None
    layer = block.get("peak_layer")
    if layer is None:
        return None, None
    return int(layer), block["layers"].get(str(layer))


def _num(value):
    if value is None:
        return "无"
    return f"{value:.3f}"


def _load(path):
    if not path.exists():
        return None
    return load_json(path)


def _view_result(doc, kind):
    if not doc:
        return None
    if "kinds" in doc:
        return doc
    if "result" in doc:
        return {"kinds": {kind: doc["result"]}}
    return None


def _bar(static, identity, length, task, mask):
    values = []
    analytical = static["analytical"][task][mask]
    for key in ("frequency", "empty"):
        value = analytical[key].get("pooled_auprc")
        if value is not None:
            values.append(value)
    rate = analytical["frequency"].get("positive_rate")
    if rate is not None:
        values.append(rate)
    viewed = _view_result(identity, "identity")
    if viewed is not None:
        cell = _layer(viewed, "identity", task, mask, 0)
        value = _mean(cell, "pooled_auprc")
        if value is not None:
            values.append(value)
    if length is not None:
        try:
            cell = length["masks"][mask]["tasks"][task][mask]["layers"]["0"]
            value = _mean(cell, "pooled_auprc")
            if value is not None:
                values.append(value)
        except (KeyError, TypeError):
            pass
    return max(values) if values else 0.0


def _status(first, mid, last, peak, bar):
    def clears(value):
        return value is not None and value >= bar + MARGIN

    above = {
        "first": clears(first),
        "mid": clears(mid),
        "last": clears(last),
        "peak": clears(peak),
    }
    interior = [value for flag, value in ((above["mid"], mid), (above["peak"], peak)) if flag and value is not None]
    weaker = bool(interior) and last is not None and last <= max(interior) - MARGIN
    if weaker:
        name = "中间层可读、末层减弱"
    elif above["first"] and last is not None and last >= first + MARGIN:
        name = "浅层可读且末层更高"
    elif above["first"]:
        name = "浅层可读"
    elif above["last"] and first is not None and last >= first + MARGIN:
        name = "更深才可读"
    elif above["mid"] or above["peak"]:
        name = "中间层可读"
    elif above["last"]:
        name = "末层可读"
    else:
        name = "这四个读数都没过线"
    return name, above


def _spec(difficulty, layers, seed=0, role="depth"):
    for spec in checkpoint_specs():
        if spec["difficulty"] == difficulty and int(spec["layers"]) == layers and int(spec["model_seed"]) == seed and spec["role"] == role:
            return spec
    return None


def _residual_doc(spec, size, mask, kind):
    return _load(AUDIT / "residual" / f"{spec['id']}_{size}_{mask}_{kind}.json")


def _task_numbers(doc, original, task, mask, layer):
    view = doc if original else _view_result(doc, "linear")
    cell = _layer(view, "linear", task, mask, layer)
    return _mean(cell, "pooled_auprc"), _mean(cell, "position_ap"), _mean(cell, "exact")


def _lead_answers():
    lines = ["## 四个问题", ""]
    lines.append("下面先给结论，随后的表是每个规模的分母和读数。简单图深度曲线是 seed 0 的 600000 步。困难图两个 seed 都是 1000000 步。最新检查点单独列出，步数不相等。")
    lines.append("")
    lines.append("### 高 embedding 分数里，当前结点和起点占多少")
    lines.append("")
    lines.append("解析基线把当前结点或起点直接标成正例。one-hot 探针不是这个基线。embedding 和 one-hot 看到的都只是当前 raw id。")
    lines.append("")
    any_emb = False
    for difficulty in ("simple", "hard"):
        spec = _spec(difficulty, 12)
        if spec is None:
            continue
        for size in ("n12", "n16", "n24", "n32"):
            static = _load(AUDIT / "static" / f"{difficulty}_{size}.json")
            frozen = _load(AUDIT / "frozen" / f"{spec['id']}_{size}.json")
            identity = _load(AUDIT / "frozen" / f"identity_{difficulty}_{size}.json")
            if static is None or frozen is None:
                continue
            any_emb = True
            stack = static["analytical"]["stack_set"]["full"]
            emb = _mean(_layer(frozen, "embedding", "stack_set", "full", 0), "pooled_auprc")
            one = _mean(_layer(identity, "identity", "stack_set", "full", 0), "pooled_auprc") if identity else None
            lines.append(
                f"{difficulty} {size} 的栈：只预测当前结点 {_num(stack['only_current']['pooled_auprc'])}，"
                f"当前或起点 {_num(stack['current_or_source']['pooled_auprc'])}，"
                f"频率 {_num(stack['frequency']['pooled_auprc'])}，"
                f"one-hot {_num(one)}，embedding {_num(emb)}。"
                f"embedding 减去只预测当前结点是 {_num(None if emb is None else emb - stack['only_current']['pooled_auprc'])}。"
            )
    if not any_emb:
        lines.append("12 层模型的冻结评估还没有写完。")
    lines.append("")
    lines.append("同图同结点的 embedding 向量逐元素相同，对调得分是 0.5。embedding 高于 one-hot 时，多出来的是读出训练的差别。")
    lines.append("")
    lines.append("### 去掉当前结点和起点之后，各层还能读出什么")
    lines.append("")
    lines.append("原探针只改评估候选，权重不变。重训探针在去掉这些结点的标签上重新拟合。过线标准是高出该处理下的频率、长度和 one-hot 对照 0.05。没过线只说明这个探针族和预算没有读出来。")
    lines.append("")
    any_res = False
    for difficulty in ("simple", "hard"):
        for size in ("n12", "n16", "n24", "n32"):
            spec = _spec(difficulty, 12)
            static = _load(AUDIT / "static" / f"{difficulty}_{size}.json")
            if spec is None or static is None:
                continue
            trained = _residual_doc(spec, size, "drop_current", "linear")
            frozen = _load(AUDIT / "frozen" / f"{spec['id']}_{size}.json")
            if trained is None or frozen is None:
                continue
            any_res = True
            length = _load(AUDIT / "residual" / f"length_{difficulty}_{size}.json")
            identity = _load(AUDIT / "residual" / f"identity_{difficulty}_{size}_drop_current_identity.json")
            bits = []
            for task in ("stack_set", "visited", "search_ancestors"):
                bar = _bar(static, identity, length, task, "drop_current")
                view = _view_result(trained, "linear")
                n_layers = int(spec["layers"])
                mid = (n_layers + 1) // 2
                first = _mean(_layer(view, "linear", task, "drop_current", 1), "pooled_auprc")
                middle = _mean(_layer(view, "linear", task, "drop_current", mid), "pooled_auprc")
                last = _mean(_layer(view, "linear", task, "drop_current", n_layers), "pooled_auprc")
                peak_layer, peak_cell = _peak(view, "linear", task, "drop_current")
                peak = _mean(peak_cell, "pooled_auprc")
                status, _above = _status(first, middle, last, peak, bar)
                old = _mean(_layer(frozen, "linear", task, "drop_current", n_layers), "pooled_auprc")
                bits.append(f"{TASK_ZH[task]} 原探针末层 {_num(old)}，重训 {status}（峰值第 {peak_layer} 块 {_num(peak)}，末层 {_num(last)}）")
            lines.append(f"{difficulty} {size}：" + "；".join(bits) + "。")
    if not any_res:
        lines.append("去掉当前结点后的重训结果还没有写完。")
    else:
        lines.append("")
        lines.append("上面是 12 层。3、6、9 层去掉当前结点后的重训读数如下。简单图 L6 的 600000 步还没学会导航，它留在表里，不单独当成深度效应。")
        for difficulty in ("simple", "hard"):
            for size in ("n12", "n16", "n24"):
                static = _load(AUDIT / "static" / f"{difficulty}_{size}.json")
                length = _load(AUDIT / "residual" / f"length_{difficulty}_{size}.json")
                identity = _load(AUDIT / "residual" / f"identity_{difficulty}_{size}_drop_current_identity.json")
                if static is None:
                    continue
                bits = []
                for layers in (3, 6, 9, 12):
                    spec = _spec(difficulty, layers)
                    doc = _residual_doc(spec, size, "drop_current", "linear") if spec else None
                    if doc is None:
                        continue
                    view = _view_result(doc, "linear")
                    mid = (layers + 1) // 2
                    task_bits = []
                    for task in ("stack_set", "visited"):
                        bar = _bar(static, identity, length, task, "drop_current")
                        first = _mean(_layer(view, "linear", task, "drop_current", 1), "pooled_auprc")
                        middle = _mean(_layer(view, "linear", task, "drop_current", mid), "pooled_auprc")
                        last = _mean(_layer(view, "linear", task, "drop_current", layers), "pooled_auprc")
                        peak_layer, peak_cell = _peak(view, "linear", task, "drop_current")
                        status, _above = _status(first, middle, last, _mean(peak_cell, "pooled_auprc"), bar)
                        task_bits.append(f"{TASK_ZH[task]}{status}")
                    bits.append(f"{layers} 层：" + "；".join(task_bits))
                if bits:
                    lines.append(f"{difficulty} {size}：" + "；".join(bits) + "。")
    lines.append("")
    lines.append("### 同结点、同阶段、同长度、同集合大小时，历史还能不能分开")
    lines.append("")
    lines.append("条件 C 在同图同查询同当前结点上，再要求同阶段、同展开步数、同已访问个数和同集合大小。标签不同的配对少于 20，或查询少于 20，这一格支持都偏少。")
    lines.append("")
    any_pair = False
    for difficulty in ("simple", "hard"):
        spec = _spec(difficulty, 12)
        if spec is None:
            continue
        for size in ("n12", "n16", "n24", "n32"):
            doc = _residual_doc(spec, size, "drop_current", "linear")
            if doc is None:
                continue
            any_pair = True
            bits = []
            for task in ("stack_set", "visited", "search_ancestors"):
                row = _pair_from_result(doc, "C", task, spec["layers"])
                if row is None:
                    bits.append(f"{TASK_ZH[task]} 无配对")
                    continue
                _n_pairs, n_differ, n_queries, swap, _nodes, exact = row
                flag = "，支持偏少" if n_differ < 20 or (n_queries or 0) < 20 else ""
                bits.append(f"{TASK_ZH[task]} {n_differ} 对、{n_queries} 个查询，对调 {_num(swap)}，exact {_num(exact)}{flag}")
            lines.append(f"{difficulty} {size}：" + "；".join(bits) + "。")
    if not any_pair:
        lines.append("条件 C 的重训配对还没有写完。")
    lines.append("")
    lines.append("### 证据支持到哪一步")
    lines.append("")
    lines.append("对调得分说的是两条隐藏状态能不能对上各自的标签。exact 说的是预测集合是否和整份标签相同。对调高而 exact 低时，证据停在“状态差异可区分”。完整集合恢复要看 exact，以及去掉当前结点和起点之后的 pooled AUPRC 是否仍高出对照。")
    lines.append("可解码、读出难度和行为因果是三件事。本轮没有做干预，不把可读出写成模型使用了该状态。")
    lines.append("")
    return lines


def _pair_from_result(doc, condition, task, layer):
    try:
        block = doc["result"]["pairs"][condition][task]
        cell = block["layers"][str(layer)]
    except (KeyError, TypeError):
        return None
    swap = None if cell["swap"] is None else cell["swap"]["mean"]
    nodes = None if cell["differ_nodes"] is None else cell["differ_nodes"]["mean"]
    exact = None if cell["exact_on_differ_positions"] is None else cell["exact_on_differ_positions"]["mean"]
    return block.get("n_pairs"), block.get("n_differ"), block.get("n_queries"), swap, nodes, exact


def _missing_outputs():
    missing = []
    sizes = ("n12", "n16", "n24", "n32")
    for difficulty in ("simple", "hard"):
        for size in sizes:
            for path in (
                AUDIT / "static" / f"{difficulty}_{size}.json",
                AUDIT / "pairs" / f"{difficulty}_{size}_index.npz",
                AUDIT / "frozen" / f"identity_{difficulty}_{size}.json",
                AUDIT / "residual" / f"length_{difficulty}_{size}.json",
            ):
                if not path.exists():
                    missing.append(str(path.relative_to(AUDIT)))
            for mask in ("drop_current", "drop_current_source"):
                path = AUDIT / "residual" / f"identity_{difficulty}_{size}_{mask}_identity.json"
                if not path.exists():
                    missing.append(str(path.relative_to(AUDIT)))
    for spec in checkpoint_specs():
        for size in sizes:
            frozen = AUDIT / "frozen" / f"{spec['id']}_{size}.json"
            if not frozen.exists():
                missing.append(str(frozen.relative_to(AUDIT)))
            if spec["role"] not in ("depth", "seed_only"):
                continue
            for mask in ("drop_current", "drop_current_source"):
                for kind in ("linear", "embedding"):
                    path = AUDIT / "residual" / f"{spec['id']}_{size}_{mask}_{kind}.json"
                    if not path.exists():
                        missing.append(str(path.relative_to(AUDIT)))
                if size == "n32":
                    continue
                path = AUDIT / "residual" / f"{spec['id']}_{size}_{mask}_mlp.json"
                if not path.exists():
                    missing.append(str(path.relative_to(AUDIT)))
    return missing


def write(allow_partial=False):
    lines = [
        "# DFS Nodes 搜索历史捷径复核",
        "",
        "这份复核只回答隐藏状态里的高分从哪来。它不回答模型是否靠这些状态生成下一步。",
        "原报告和原始探针分数留在上一级目录，这里的数字全部重新计算。",
        "",
    ]
    lines.extend(_lead_answers())
    lines.extend([
        "## 读数",
        "",
        "集合分数里的 pooled AUPRC 把每个位置的候选展开后合在一起，位置权重复制到它的每个候选上。它不是逐位置 AP 的宏平均。",
        "position AP 先在一个位置内部算平均精度，空标签位置不进入这个平均，但分母单独写出；再让每个查询的权重合计为 1。",
        "同一查询的变体和长轨迹因此不会比短轨迹更重。exact match 和集合大小误差保留空标签位置。",
        f"一个读数要高出对照 {MARGIN:.2f} 才记为可读。对照取频率基线、空预测、阳性率、当前结点 one-hot 和长度基线里较高的那个。",
        "层的选择只用验证集。第一块、中间块和最后一块是事先指定的。峰值层是验证集 pooled AUPRC 最高的块，报告写的是该层的 test。",
        "没过线只说明当前这个探针族和训练预算没有把该状态读出来，不能说表示里没有这个信息。",
        "",
        "## Embedding 对照",
        "",
        "Embedding 特征是 `model.embed.weight[raw_id + node_lo]`，128 维。它不含位置、图、query、其他 token 或后续状态。",
        "标准化是训练集位置的无权均值和标准差，标准差下限 1e-6。探针是线性映射到 256 个结点，再对图内候选做 mask。",
        "同一个 raw id 的向量逐元素相同。同图同结点的配对上，两边的 embedding 相同，对调对数似然必然打成平手，得分是 0.5。这是代数结果，也在每个模型上检查过。",
        "One-hot 身份和 embedding 含有的当前 token 信息是同一份。两者分数不同，只能说明读出参数、训练和正则不同，不能解释成 embedding 看到了这次搜索的历史。",
        "",
    ])
    lines.extend(_question_embedding())
    lines.extend(_question_residual())
    lines.extend(_question_pairs())
    lines.extend(_question_recovery())
    lines.extend(_parent_section())
    lines.extend(_oracle_section())
    lines.extend(_depth_section())
    lines.extend([
        "## 三件事分开",
        "",
        "可解码：上面写明高出对照的层和任务。",
        "读出难度：去掉当前结点和起点之后，完整集合的 exact match 仍然单独报告。对调得分高只说明两条历史能被分开，不等于完整集合被恢复。",
        "行为因果：本轮没有做干预，不声称模型使用了这些可读出的量。",
        "",
        "## 复现",
        "",
        "```bash",
        "cd /mnt/ningxuefei/yangshuo/cot-navigation-unified",
        "PYTHONPATH=src .venv/bin/python studies/dfs_nodes_depth_probe_20261105/history_audit/test_audit.py",
        "PYTHONPATH=src .venv/bin/python studies/dfs_nodes_depth_probe_20261105/history_audit/run_audit.py",
        "```",
        "",
    ])
    missing = _missing_outputs()
    if missing:
        lines.extend(["## 尚未写完的结果", "", "以下文件还不在，对应格子在表里空着。", ""])
        lines.extend(f"- `{item}`" for item in missing[:40])
        if len(missing) > 40:
            lines.append(f"- 另有 {len(missing) - 40} 个文件。")
        lines.append("")
    text = "\n".join(lines)
    (AUDIT / "REPORT.md").write_text(text)
    dump_json(AUDIT / "report_status.json", {"missing": missing, "chars": len(text), "allow_partial": allow_partial})
    return text


def _specs_for(difficulty):
    rows = []
    for spec in checkpoint_specs():
        if spec["difficulty"] != difficulty:
            continue
        if spec["role"] == "depth" or spec["id"] == "simple_L3_s0_matched":
            rows.append(spec)
    return rows


def _question_embedding():
    lines = ["## 原先的高 embedding 分数有多少是当前结点", ""]
    lines.append("解析基线直接把当前结点、起点或二者标成正例，不经过有限步训练。one-hot 探针不是这个基线。")
    lines.append("")
    for difficulty in ("simple", "hard"):
        for size in ("n12", "n16", "n24", "n32"):
            static = _load(AUDIT / "static" / f"{difficulty}_{size}.json")
            if static is None:
                continue
            spec = next(spec for spec in checkpoint_specs() if spec["difficulty"] == difficulty and spec["layers"] == 12 and spec["model_seed"] == 0 and spec["role"] == "depth")
            frozen = _load(AUDIT / "frozen" / f"{spec['id']}_{size}.json")
            identity = _load(AUDIT / "frozen" / f"identity_{difficulty}_{size}.json")
            lines.append(f"### {difficulty} {size}，{spec['id']}")
            lines.append("")
            lines.append("| 任务 | 只预测当前 | 只预测起点 | 当前或起点 | 频率 | one-hot | embedding | 线性第1块 | 线性最后一块 |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for task in ("stack_set", "visited", "search_ancestors"):
                analytical = static["analytical"][task]["full"]
                cells = [
                    analytical["only_current"].get("pooled_auprc"),
                    analytical["only_source"].get("pooled_auprc"),
                    analytical["current_or_source"].get("pooled_auprc"),
                    analytical["frequency"].get("pooled_auprc"),
                    _mean(_layer(identity, "identity", task, "full", 0), "pooled_auprc") if identity else None,
                    _mean(_layer(frozen, "embedding", task, "full", 0), "pooled_auprc") if frozen else None,
                    _mean(_layer(frozen, "linear", task, "full", 1), "pooled_auprc") if frozen else None,
                    _mean(_layer(frozen, "linear", task, "full", spec["layers"]), "pooled_auprc") if frozen else None,
                ]
                lines.append("| " + TASK_ZH[task] + " | " + " | ".join(_num(value) for value in cells) + " |")
            denom = static["denominators_test"]["stack_set"]
            lines.append("")
            lines.append(
                f"栈的 test 位置 {denom['full']['n_positions']}，查询 {denom['full']['n_queries']}，"
                f"去掉当前结点后空标签 {denom['drop_current']['n_empty_label']}，"
                f"再去掉起点后空标签 {denom['drop_current_source']['n_empty_label']}。"
                f"阳性率从 {denom['full']['positive_rate']:.3f} 降到 {denom['drop_current']['positive_rate']:.3f} 和 {denom['drop_current_source']['positive_rate']:.3f}。"
            )
            lines.append("")
    lines.append("只预测当前结点已经吃掉栈和已访问里“当前结点一定在集合中”的那一部分。剩余差距如果还大于频率和 one-hot，才需要用隐藏状态或长度来解释。")
    lines.append("")
    return lines


def _question_residual():
    lines = ["## 去掉当前结点和起点之后还剩什么", ""]
    lines.append("每个单元格是 test pooled AUPRC。原探针列是旧权重只改评估候选。重训列是在这个标签上重新拟合的线性探针。")
    lines.append("")
    for difficulty in ("simple", "hard"):
        for size in ("n12", "n16", "n24", "n32"):
            static = _load(AUDIT / "static" / f"{difficulty}_{size}.json")
            length = _load(AUDIT / "residual" / f"length_{difficulty}_{size}.json")
            identities = {
                "drop_current": _load(AUDIT / "residual" / f"identity_{difficulty}_{size}_drop_current_identity.json"),
                "drop_current_source": _load(AUDIT / "residual" / f"identity_{difficulty}_{size}_drop_current_source_identity.json"),
            }
            if static is None:
                continue
            lines.append(f"### {difficulty} {size}")
            lines.append("")
            for spec in checkpoint_specs():
                if spec["difficulty"] != difficulty or spec["role"] != "depth" or spec["model_seed"] != 0:
                    continue
                frozen = _load(AUDIT / "frozen" / f"{spec['id']}_{size}.json")
                trained = {
                    "drop_current": _load(AUDIT / "residual" / f"{spec['id']}_{size}_drop_current_linear.json"),
                    "drop_current_source": _load(AUDIT / "residual" / f"{spec['id']}_{size}_drop_current_source_linear.json"),
                }
                if frozen is None:
                    lines.append(f"{spec['id']} 的冻结评估还没有。")
                    continue
                n_layers = int(spec["layers"])
                mid = (n_layers + 1) // 2
                lines.append(f"{spec['id']}，{n_layers} 层。")
                lines.append("")
                lines.append("| 任务 | 处理 | 对照 | 第1块 | 中间块 | 最后一块 | 末层逐位置AP | 末层 exact | 验证峰值层 |")
                lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
                for task in ("stack_set", "visited", "search_ancestors"):
                    rows = (
                        ("drop_current", frozen, "原探针改评估", True),
                        ("drop_current", trained["drop_current"], "重训剩余状态", False),
                        ("drop_current_source", trained["drop_current_source"], "重训并再去掉起点", False),
                    )
                    for mask, doc, label, original in rows:
                        if doc is None:
                            lines.append(f"| {TASK_ZH[task]} | {label} | 无 | 无 | 无 | 无 | 无 | 无 | 无 |")
                            continue
                        bar = _bar(static, identities.get(mask), length, task, mask)
                        lines.append(_residual_row(task, label, mask, doc, original, n_layers, mid, bar))
                lines.append("")
    return lines


def _view(doc, original):
    if original:
        return doc
    return _view_result(doc, "linear")


def _residual_row(task, label, mask, doc, original, n_layers, mid, bar):
    view = _view(doc, original)
    first = _mean(_layer(view, "linear", task, mask, 1), "pooled_auprc")
    middle = _mean(_layer(view, "linear", task, mask, mid), "pooled_auprc")
    last = _mean(_layer(view, "linear", task, mask, n_layers), "pooled_auprc")
    peak_layer, peak_cell = _peak(view, "linear", task, mask)
    peak = _mean(peak_cell, "pooled_auprc")
    status, _above = _status(first, middle, last, peak, bar)
    last_cell = _layer(view, "linear", task, mask, n_layers)
    peak_txt = "无" if peak_layer is None else f"第 {peak_layer} 块 {_num(peak)}"
    return (
        f"| {TASK_ZH[task]} | {label} | {_num(bar)} | {_num(first)} | {_num(middle)} | {_num(last)} | "
        f"{_num(_mean(last_cell, 'position_ap'))} | {_num(_mean(last_cell, 'exact'))} | {peak_txt}；{status} |"
    )


def _pair_line(doc, kind, condition, task, layer):
    try:
        block = doc["kinds"][kind]["pairs"][condition][task]
        cell = block["layers"][str(layer)]
    except (KeyError, TypeError):
        return None
    swap = None if cell["swap"] is None else cell["swap"]["mean"]
    nodes = None if cell["differ_nodes"] is None else cell["differ_nodes"]["mean"]
    exact = None if cell["exact_on_differ_positions"] is None else cell["exact_on_differ_positions"]["mean"]
    return block.get("n_pairs"), block.get("n_differ"), block.get("n_queries"), swap, nodes, exact


def _question_pairs():
    lines = ["## 同结点不同历史", ""]
    lines.append("配对只按合法轨迹变体构造，没有按探针分数挑选。A 是同图同查询同当前结点。B 再要求同阶段。C 在 B 上再要求同展开步数、同已访问个数和同集合大小。D 是同栈不同已访问。E 是同已访问、栈或祖先不同。F 是多级回退且下一父亲不同。")
    lines.append("八个语料里，条件 E 的配对数都是 0：同图同当前结点的合法变体中，已访问集合一旦相同，栈和搜索祖先也相同。简单图 N12 的条件 F 也是 0。这些格子按 0 报告，没有另造历史。")
    lines.append("条件 D 要求栈相同，所以栈和祖先的标签没有差异，对调没有分母。这一行要看已访问和未访问出邻居。")
    lines.append("对调得分是整份候选上的自身标签是否优于交换标签。differ 只保留两边标签不同的候选。exact 是这些位置上的完整集合是否逐候选一致。对调接近 1 不能读成 exact 接近 1。")
    lines.append("支持少于 20 对时，这一格效力不足。")
    lines.append("")
    for difficulty in ("simple", "hard"):
        for size in ("n12", "n16", "n24"):
            static = _load(AUDIT / "static" / f"{difficulty}_{size}.json")
            if static is None:
                continue
            lines.append(f"### {difficulty} {size} 的配对漏斗")
            lines.append("")
            funnel = static["pair_funnel_test"]
            lines.append("、".join(f"{key} {value}" for key, value in funnel.items()) + "。")
            lines.append("")
            spec = next(spec for spec in checkpoint_specs() if spec["difficulty"] == difficulty and spec["layers"] == 12 and spec["model_seed"] == 0 and spec["role"] == "depth")
            frozen = _load(AUDIT / "frozen" / f"{spec['id']}_{size}.json")
            if frozen is None:
                continue
            layer = spec["layers"]
            lines.append(f"{spec['id']} 最后一块。")
            lines.append("")
            lines.append("| 条件 | 任务 | 配对数 | 标签不同 | 查询 | 对调 | 不同候选 | exact | 备注 |")
            lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
            for condition in ("A", "B", "C", "D", "E", "F", "same_parent_diff_visited", "parent_set_before", "parent_set_after"):
                for task in ("stack_set", "visited", "search_ancestors", "parent_open", "parent_out", "parent_next"):
                    row = _pair_line(frozen, "linear", condition, task, layer)
                    if row is None:
                        continue
                    n_pairs, n_differ, n_queries, swap, nodes, exact = row
                    note = "效力不足" if (n_differ or 0) < 20 else ""
                    lines.append(
                        f"| {condition} | {TASK_ZH[task]} | {n_pairs} | {n_differ} | {n_queries} | {_num(swap)} | {_num(nodes)} | {_num(exact)} | {note} |"
                    )
            before = _pair_line(frozen, "linear", "parent_set_before", "parent_open", layer)
            after = _pair_line(frozen, "linear", "parent_set_after", "parent_open", layer)
            if before and after:
                lines.append("")
                lines.append(
                    f"parent_open 在要求两侧都还有下一次展开之前是 {_num(before[3])}（{before[1]} 对），之后是 {_num(after[3])}（{after[1]} 对）。"
                    "这里不预设剔除一定会降低分数。"
                )
            lines.append("")
    return lines


def _question_recovery():
    lines = [
        "## 完整恢复还是只是能分开",
        "",
        "上一节的对调得分使用全部候选上的对数似然，分母是标签不同的配对。exact 只在这些位置上计算，要求整份集合一致。",
        "去掉当前结点后重新训练的探针，在条件 C 上的对调和 exact 如下。",
        "",
    ]
    for difficulty in ("simple", "hard"):
        spec = _spec(difficulty, 12)
        if spec is None:
            continue
        for size in ("n12", "n16", "n24"):
            doc = _residual_doc(spec, size, "drop_current", "linear")
            if doc is None:
                continue
            lines.append(f"{difficulty} {size} {spec['id']} 最后一块，去掉当前结点后重训。")
            for task in ("stack_set", "visited", "search_ancestors"):
                row = _pair_from_result(doc, "C", task, spec["layers"])
                if row is None:
                    continue
                n_pairs, n_differ, n_queries, swap, nodes, exact = row
                lines.append(
                    f"- {TASK_ZH[task]}：条件内 {n_pairs} 对，标签不同 {n_differ} 对、{n_queries} 个查询，"
                    f"对调 {_num(swap)}，不同候选 {_num(nodes)}，这些位置的 exact {_num(exact)}。"
                )
            lines.append("")
    return lines


def _parent_section():
    lines = ["## parent_next 按阶段", ""]
    lines.append("正常展开时下一父亲就是当前结点，所以全体 top-1 会被这一阶段抬高。回退样本才需要越过已耗尽的父结点。")
    lines.append("始终预测 discovery parent 使用了重放得到的历史，它是带额外信息的规则基线，不是从单位置隐藏状态读出来的。")
    lines.append("候选限制在真实栈上的那一行是 oracle stack 条件诊断，不能当成从单位置隐藏状态独立恢复父结点。")
    lines.append("多级回退里额外排除的是当前结点的直接 discovery parent。语料保存的是栈集合和回退步数，没有逐个保存更早被弹出的祖先，所以这一行只去掉直接父结点。")
    lines.append("")
    for difficulty in ("simple", "hard"):
        for size in ("n12", "n16", "n24", "n32"):
            static = _load(AUDIT / "static" / f"{difficulty}_{size}.json")
            spec = next((spec for spec in checkpoint_specs() if spec["difficulty"] == difficulty and spec["layers"] == 12 and spec["model_seed"] == 0 and spec["role"] == "depth"), None)
            frozen = _load(AUDIT / "frozen" / f"{spec['id']}_{size}.json") if spec else None
            if static is None or frozen is None:
                continue
            lines.append(f"### {difficulty} {size}")
            lines.append("")
            lines.append("| 切片 | 位置 | 查询 | 金标在候选外 | 始终当前 | discovery parent | 始终起点 | 均匀期望 | 线性最后一块 |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            rules = static["parent_rules_test"]
            layer = str(spec["layers"])
            for name in (
                "down", "backtrack_1", "backtrack_multi", "gold_source", "gold_not_source",
                "backtrack_exclude_current", "multi_exclude_current_and_disc", "oracle_stack",
            ):
                current = rules["always_current"][name]
                probe = frozen["kinds"]["linear"]["parent_slices"][name]["layers"].get(layer, {})
                lines.append(
                    f"| {name} | {current['n_positions']} | {current['n_queries']} | {current['n_gold_outside']} | {_num(current['top1'])} | "
                    f"{_num(rules['always_discovery_parent'][name]['top1'])} | {_num(rules['always_source'][name]['top1'])} | "
                    f"{_num(current['uniform_expected'])} | {_num(_mean(probe, 'top1'))} |"
                )
            lines.append("")
    return lines


def _oracle_section():
    lines = ["## 静态出边和动态过滤", ""]
    lines.append("主结果是全图候选上的四个集合。后面四行的候选改成真实出邻居，只预测这些邻居里哪些还没访问。这一步不再要求探针认出非邻居。")
    lines.append("同 parent_next、不同 visited 的配对用来看未访问候选能不能被分开。父结点在配对两侧相同，所以父结点身份的变化不会被算进 visited 过滤。")
    lines.append("")
    for difficulty in ("simple", "hard"):
        spec = _spec(difficulty, 12)
        if spec is None:
            continue
        for size in ("n12", "n16", "n24", "n32"):
            frozen = _load(AUDIT / "frozen" / f"{spec['id']}_{size}.json")
            if frozen is None:
                continue
            layer = str(spec["layers"])
            linear = frozen["kinds"]["linear"]
            lines.append(f"### {difficulty} {size} {spec['id']} 最后一块")
            lines.append("")
            lines.append("| 任务 | pooled AUPRC | 逐位置AP | exact | 阳性率 | 平均候选 |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            for task in ("out_neighbors", "out_neighbors_open", "parent_out", "parent_open"):
                cell = linear["tasks"][task]["full"]["layers"].get(layer)
                lines.append(
                    f"| {TASK_ZH[task]} | {_num(_mean(cell, 'pooled_auprc'))} | {_num(_mean(cell, 'position_ap'))} | {_num(_mean(cell, 'exact'))} | "
                    f"{_num(_mean(cell, 'positive_rate'))} | {_num(_mean(cell, 'mean_candidates'))} |"
                )
            for name, title in (
                ("current_open_probe", "真实 N+(current) 内，open 探针"),
                ("current_one_minus_visited", "真实 N+(current) 内，1 减 visited"),
                ("parent_open_probe", "真实 N+(parent) 内，parent_open 探针"),
                ("parent_one_minus_visited", "真实 N+(parent) 内，1 减 visited"),
            ):
                cell = linear["oracle_neighbor"].get(name, {}).get("layers", {}).get(layer)
                lines.append(
                    f"| {title} | {_num(_mean(cell, 'pooled_auprc'))} | {_num(_mean(cell, 'position_ap'))} | {_num(_mean(cell, 'exact'))} | "
                    f"{_num(_mean(cell, 'positive_rate'))} | {_num(_mean(cell, 'mean_candidates'))} |"
                )
            full_cell = linear["tasks"]["out_neighbors_open"]["full"]["layers"].get(layer)
            oracle_cell = linear["oracle_neighbor"].get("current_open_probe", {}).get("layers", {}).get(layer)
            lines.append("")
            lines.append(
                f"全图上的未访问出邻居 pooled AUPRC 是 {_num(_mean(full_cell, 'pooled_auprc'))}，平均候选 {_num(_mean(full_cell, 'mean_candidates'))}。"
                f"收成真实邻居后，open 探针是 {_num(_mean(oracle_cell, 'pooled_auprc'))}，阳性率 {_num(_mean(oracle_cell, 'positive_rate'))}，exact {_num(_mean(oracle_cell, 'exact'))}。"
                "阳性率高时 pooled AUPRC 会被抬高，exact 才表示已知邻居里的未访问集合有没有被完整标对。"
            )
            lines.append("")
            for task in ("parent_open", "out_neighbors_open", "visited"):
                row = _pair_line(frozen, "linear", "same_parent_diff_visited", task, spec["layers"])
                if row is None:
                    continue
                n_pairs, n_differ, n_queries, swap, nodes, exact = row
                note = "效力不足。" if (n_differ or 0) < 20 else ""
                lines.append(
                    f"同 parent、不同 visited 的 {TASK_ZH[task]}：{n_pairs} 对里 {n_differ} 对标签不同、{n_queries} 个查询，"
                    f"对调 {_num(swap)}，不同候选 {_num(nodes)}，exact {_num(exact)}。{note}"
                )
            lines.append("")
    return lines


def _depth_section():
    lines = ["## 深度", ""]
    lines.append("简单图的深度曲线是 seed 0、600000 步。困难图两个 seed 都是 1000000 步。简单图 L6 在这个预算下还没学会导航行为，它留在曲线里，不单独当成深度效应。")
    lines.append("最新检查点步数不相等，只评估原来的探针，不在剩余标签上重训。N32 单独看，不和 N12、N16、N24 合在一起。")
    lines.append("下表是去掉当前结点后重新训练的线性探针，test pooled AUPRC。峰值层由验证集选出。")
    lines.append("")
    for difficulty in ("simple", "hard"):
        for size in ("n12", "n16", "n24", "n32"):
            static = _load(AUDIT / "static" / f"{difficulty}_{size}.json")
            if static is None:
                continue
            lines.append(f"### {difficulty} {size}")
            lines.append("")
            lines.append("| 层数 | seed | 任务 | 第1块 | 中间块 | 最后一块 | 验证峰值 | 对照 | seed1 最后一块 |")
            lines.append("| ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |")
            length = _load(AUDIT / "residual" / f"length_{difficulty}_{size}.json")
            identity = _load(AUDIT / "residual" / f"identity_{difficulty}_{size}_drop_current_identity.json")
            for layers in (3, 6, 9, 12):
                spec = _spec(difficulty, layers, 0)
                other = _spec(difficulty, layers, 1)
                if spec is None:
                    continue
                doc = _residual_doc(spec, size, "drop_current", "linear")
                other_doc = _residual_doc(other, size, "drop_current", "linear") if other else None
                if doc is None:
                    lines.append(f"| {layers} | 0 |  | 无 | 无 | 无 | 无 | 无 | 无 |")
                    continue
                view = _view_result(doc, "linear")
                mid = (layers + 1) // 2
                for task in ("stack_set", "visited", "search_ancestors"):
                    bar = _bar(static, identity, length, task, "drop_current") if static else None
                    first = _mean(_layer(view, "linear", task, "drop_current", 1), "pooled_auprc")
                    middle = _mean(_layer(view, "linear", task, "drop_current", mid), "pooled_auprc")
                    last = _mean(_layer(view, "linear", task, "drop_current", layers), "pooled_auprc")
                    peak_layer, peak_cell = _peak(view, "linear", task, "drop_current")
                    other_last = None
                    if other_doc is not None:
                        other_last = _mean(_layer(_view_result(other_doc, "linear"), "linear", task, "drop_current", layers), "pooled_auprc")
                    peak_txt = "无" if peak_layer is None else f"{peak_layer}/{_num(_mean(peak_cell, 'pooled_auprc'))}"
                    lines.append(
                        f"| {layers} | 0 | {TASK_ZH[task]} | {_num(first)} | {_num(middle)} | {_num(last)} | {peak_txt} | {_num(bar)} | {_num(other_last)} |"
                    )
            lines.append("")
    lines.append("## 最新检查点")
    lines.append("")
    for spec in checkpoint_specs():
        if spec["role"] != "latest":
            continue
        for size in ("n12", "n24"):
            frozen = _load(AUDIT / "frozen" / f"{spec['id']}_{size}.json")
            if frozen is None:
                continue
            layer = int(spec["layers"])
            stack = _mean(_layer(frozen, "linear", "stack_set", "drop_current", layer), "pooled_auprc")
            parent = _mean(_layer(frozen, "linear", "parent_next", "full", layer), "top1")
            lines.append(f"{spec['id']} 步数 {spec['step']}，{size} 最后一块：去掉当前结点后的栈 pooled AUPRC {_num(stack)}，parent_next top-1 {_num(parent)}。")
    lines.append("")
    return lines
