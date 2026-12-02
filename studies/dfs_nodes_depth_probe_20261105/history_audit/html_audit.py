"""One offline page. Sections toggle in the same document; nothing is fetched."""

from __future__ import annotations

import json

from common import checkpoint_specs
from paths import AUDIT, load_json


def _load(path):
    if not path.exists():
        return None
    return load_json(path)


def _mean(cell, key):
    if not cell:
        return None
    value = cell.get(key)
    if isinstance(value, dict):
        return value.get("mean")
    return value


def _spec(difficulty, layers):
    for spec in checkpoint_specs():
        if spec["difficulty"] == difficulty and int(spec["layers"]) == layers and int(spec["model_seed"]) == 0 and spec["role"] == "depth":
            return spec
    return None


def _panels():
    panels = {}
    for difficulty in ("simple", "hard"):
        for size in ("n12", "n16", "n24", "n32"):
            static = _load(AUDIT / "static" / f"{difficulty}_{size}.json")
            if static is None:
                continue
            key = f"{difficulty} {size}"
            panel = {"denominators": [], "embedding": [], "residual": [], "parent": [], "pairs": [], "oracle": []}
            for task, masks in static["denominators_test"].items():
                for mask, cell in masks.items():
                    analytical = static["analytical"][task][mask]
                    panel["denominators"].append({
                        "task": task,
                        "mask": mask,
                        "n_positions": cell["n_positions"],
                        "n_queries": cell["n_queries"],
                        "n_empty_label": cell["n_empty_label"],
                        "positive_rate": cell["positive_rate"],
                        "only_current": analytical["only_current"]["pooled_auprc"],
                        "current_or_source": analytical["current_or_source"]["pooled_auprc"],
                        "frequency": analytical["frequency"]["pooled_auprc"],
                    })
            spec = _spec(difficulty, 12)
            frozen = _load(AUDIT / "frozen" / f"{spec['id']}_{size}.json") if spec else None
            if frozen is not None:
                for task in ("stack_set", "visited", "search_ancestors"):
                    panel["embedding"].append({
                        "task": task,
                        "only_current": static["analytical"][task]["full"]["only_current"]["pooled_auprc"],
                        "embedding": _mean(frozen["kinds"]["embedding"]["tasks"][task]["full"]["layers"]["0"], "pooled_auprc"),
                        "linear_last": _mean(frozen["kinds"]["linear"]["tasks"][task]["full"]["layers"]["12"], "pooled_auprc"),
                    })
                rules = static["parent_rules_test"]
                for name, cell in rules["always_current"].items():
                    probe = frozen["kinds"]["linear"]["parent_slices"][name]["layers"].get("12", {})
                    panel["parent"].append({
                        "slice": name,
                        "n_positions": cell["n_positions"],
                        "n_queries": cell["n_queries"],
                        "always_current": cell["top1"],
                        "discovery_parent": rules["always_discovery_parent"][name]["top1"],
                        "uniform": cell["uniform_expected"],
                        "probe": _mean(probe, "top1"),
                    })
                for condition in ("A", "C", "parent_set_before", "parent_set_after"):
                    for task in ("stack_set", "visited", "parent_open"):
                        block = frozen["kinds"]["linear"]["pairs"].get(condition, {}).get(task)
                        if not block:
                            continue
                        cell = block["layers"].get("12", {})
                        panel["pairs"].append({
                            "condition": condition,
                            "task": task,
                            "n_pairs": block.get("n_pairs"),
                            "n_differ": block.get("n_differ"),
                            "swap": None if cell.get("swap") is None else cell["swap"]["mean"],
                            "exact": None if cell.get("exact_on_differ_positions") is None else cell["exact_on_differ_positions"]["mean"],
                        })
            panel["oracle"] = []
            if frozen is not None and frozen.get("oracle_candidate") == "true_neighbor_set":
                linear = frozen["kinds"]["linear"]["oracle_neighbor"]
                for name in ("current_open_probe", "current_one_minus_visited", "parent_open_probe", "parent_one_minus_visited"):
                    cell = linear[name]["layers"].get("12")
                    panel["oracle"].append({
                        "name": name,
                        "auprc": _mean(cell, "pooled_auprc"),
                        "exact": _mean(cell, "exact"),
                        "candidates": _mean(cell, "mean_candidates"),
                    })
            for layers in (3, 6, 9, 12):
                model = _spec(difficulty, layers)
                if model is None:
                    continue
                doc = _load(AUDIT / "residual" / f"{model['id']}_{size}_drop_current_linear.json")
                if doc is None:
                    continue
                block = doc["result"]["tasks"]["stack_set"]["drop_current"]
                last = block["layers"].get(str(layers), {})
                peak = block.get("peak_layer")
                peak_cell = block["layers"].get(str(peak), {}) if peak is not None else {}
                panel["residual"].append({
                    "layers": layers,
                    "last_auprc": _mean(last, "pooled_auprc"),
                    "last_exact": _mean(last, "exact"),
                    "peak_layer": peak,
                    "peak_auprc": _mean(peak_cell, "pooled_auprc"),
                })
            panels[key] = panel
    return panels


def _table(headers, rows):
    return {"headers": headers, "rows": rows}


def write():
    payload = json.dumps(_panels(), ensure_ascii=False)
    html = """<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>DFS Nodes 搜索历史捷径复核</title>
<style>
body { font-family: sans-serif; margin: 24px; color: #1c1c1c; max-width: 1100px; }
button { margin: 0 6px 6px 0; }
table { border-collapse: collapse; margin: 8px 0 24px; }
td, th { border: 1px solid #ccc; padding: 4px 8px; text-align: right; }
th:nth-child(-n+2), td:nth-child(-n+2) { text-align: left; }
section { display: none; }
section.active { display: block; }
</style>
</head>
<body>
<h1>搜索历史捷径复核</h1>
<p>同一页切换难度和规模。pooled AUPRC 是候选展开后的加权分数，不是逐位置 AP 的宏平均。对调得分高并不等于完整集合 exact 高。oracle stack 和真实邻居内的过滤是条件诊断。</p>
<div id="controls"></div>
<div id="panels"></div>
<script id="audit-data" type="application/json">__DATA__</script>
<script>
const panels = JSON.parse(document.getElementById("audit-data").textContent);
const controls = document.getElementById("controls");
const root = document.getElementById("panels");
function num(value) {
  if (value === null || value === undefined || value === "") return "";
  if (typeof value !== "number") return String(value);
  if (Number.isInteger(value)) return String(value);
  return value.toFixed(3);
}
function addTable(section, title, headers, records, fields) {
  const heading = document.createElement("h2");
  heading.textContent = title;
  section.appendChild(heading);
  const table = document.createElement("table");
  const head = document.createElement("tr");
  headers.forEach(function (header) {
    const th = document.createElement("th");
    th.textContent = header;
    head.appendChild(th);
  });
  table.appendChild(head);
  records.forEach(function (record) {
    const tr = document.createElement("tr");
    fields.forEach(function (field) {
      const td = document.createElement("td");
      const value = record[field];
      td.textContent = typeof value === "number" ? num(value) : value;
      tr.appendChild(td);
    });
    table.appendChild(tr);
  });
  section.appendChild(table);
}
Object.keys(panels).forEach(function (key, index) {
  const button = document.createElement("button");
  button.textContent = key;
  button.addEventListener("click", function () { show(key); });
  controls.appendChild(button);
  const section = document.createElement("section");
  section.dataset.key = key;
  if (index === 0) section.className = "active";
  const panel = panels[key];
  addTable(section, "分母和解析基线", ["任务", "处理", "位置", "查询", "空标签", "阳性率", "只预测当前", "当前或起点", "频率"],
    panel.denominators, ["task", "mask", "n_positions", "n_queries", "n_empty_label", "positive_rate", "only_current", "current_or_source", "frequency"]);
  addTable(section, "12 层 embedding", ["任务", "只预测当前", "embedding", "线性最后一块"],
    panel.embedding, ["task", "only_current", "embedding", "linear_last"]);
  addTable(section, "去掉当前结点后重训的栈", ["层数", "末层 AUPRC", "末层 exact", "验证峰值层", "峰值 AUPRC"],
    panel.residual, ["layers", "last_auprc", "last_exact", "peak_layer", "peak_auprc"]);
  addTable(section, "parent_next", ["切片", "位置", "查询", "始终当前", "discovery parent", "均匀期望", "线性最后一块"],
    panel.parent, ["slice", "n_positions", "n_queries", "always_current", "discovery_parent", "uniform", "probe"]);
  addTable(section, "配对", ["条件", "任务", "配对数", "标签不同", "对调", "exact"],
    panel.pairs, ["condition", "task", "n_pairs", "n_differ", "swap", "exact"]);
  addTable(section, "真实邻居内的未访问", ["诊断", "pooled AUPRC", "exact", "平均候选数"],
    panel.oracle, ["name", "auprc", "exact", "candidates"]);
  root.appendChild(section);
});
function show(key) {
  Array.prototype.forEach.call(root.children, function (section) {
    section.className = section.dataset.key === key ? "active" : "";
  });
}
</script>
</body>
</html>
"""
    page = html.replace("__DATA__", payload)
    lowered = page.lower()
    if "<iframe" in lowered or "fetch(" in page:
        raise RuntimeError("offline page must not iframe or fetch")
    path = AUDIT / "compare.html"
    path.write_text(page)
    return path
