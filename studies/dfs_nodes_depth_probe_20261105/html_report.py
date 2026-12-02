"""One offline HTML file. Data and SVG are embedded; nothing is fetched."""

from __future__ import annotations

from html import escape

from common import STUDY, TASKS, load_json

SHORT = {
    "stack_set": "stack",
    "visited": "visited",
    "search_ancestors": "anc",
    "out_neighbors": "out",
    "out_neighbors_open": "out-open",
    "parent_out": "p-out",
    "parent_open": "p-open",
    "dag_ancestors": "dag",
    "parent_next": "parent",
}


def _mean(pack, task, layer, sl, metric):
    cell = pack.get("cells", {}).get(task, {}).get(str(layer), {}).get(sl, {}).get(metric) if pack else None
    if not cell:
        return None
    return cell["mean"]


def _color(value):
    if value is None:
        return "#e6e6e6"
    t = min(1.0, max(0.0, float(value)))
    red = int(255 - t * (255 - 31))
    green = int(255 - t * (255 - 78))
    blue = int(255 - t * (255 - 121))
    return f"#{red:02x}{green:02x}{blue:02x}"


def _heatmap(title, row_labels, matrix):
    cell = 54
    width = 88 + cell * len(TASKS)
    height = 48 + 28 * len(row_labels)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" role="img">',
        f'<title>{escape(title)}</title>',
        f'<text x="0" y="14" font-size="13">{escape(title)}</text>',
    ]
    for col, task in enumerate(TASKS):
        parts.append(
            f'<text x="{88 + col * cell}" y="32" font-size="9">{escape(SHORT[task])}</text>'
        )
    for row, label in enumerate(row_labels):
        y = 40 + row * 28
        parts.append(f'<text x="0" y="{y + 16}" font-size="11">{escape(label)}</text>')
        for col, value in enumerate(matrix[row]):
            x = 88 + col * cell
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell - 4}" height="24" fill="{_color(value)}"/>'
            )
            if value is not None:
                parts.append(f'<text x="{x + 4}" y="{y + 16}" font-size="10">{value:.2f}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _matrix(summary, run, size):
    pack = summary["fits"][run["id"]][size]
    labels = ["E"] + [str(layer) for layer in range(1, int(run["layers"]) + 1)]
    rows = []
    for layer in [0] + list(range(1, int(run["layers"]) + 1)):
        source = pack["embedding"] if layer == 0 else pack["linear"]
        values = []
        for task in TASKS:
            metric = "top1" if task == "parent_next" else "auprc"
            values.append(_mean(source, task, layer, "all", metric))
        rows.append(values)
    return labels, rows


def _phase_table(summary, run, size):
    pack = summary["fits"][run["id"]][size]["linear"]
    lines = ["<table><tr><th>任务</th><th>down</th><th>一次回退</th><th>多级回退</th></tr>"]
    for task in ("stack_set", "visited", "search_ancestors", "parent_next", "parent_open", "out_neighbors_open"):
        metric = "top1" if task == "parent_next" else "auprc"
        cells = []
        for sl in ("down", "backtrack_1", "backtrack_multi"):
            value = _mean(pack, task, int(run["layers"]), sl, metric)
            count = _mean(pack, task, int(run["layers"]), sl, "n_positions")
            shown = "无" if value is None else f"{value:.3f}"
            n = "" if count is None else f" / {int(round(count))}"
            cells.append(f"<td>{shown}{n}</td>")
        lines.append(f"<tr><td>{escape(SHORT[task])}</td>{''.join(cells)}</tr>")
    lines.append("</table>")
    return "\n".join(lines)


def write():
    summary = load_json(STUDY / "summary.json")
    sizes = summary["timing"]["sizes"]
    difficulties = ("simple", "hard")
    blocks = []
    for difficulty in difficulties:
        runs = [
            run for run in summary["runs"]
            if run["difficulty"] == difficulty and run["budget"] == "matched" and run["role"] == "depth"
        ]
        runs.sort(key=lambda run: (run["layers"], run["model_seed"]))
        for size in sizes:
            body = [f"<h2>{escape(difficulty)} {escape(size)} 同预算</h2>"]
            body.append("<p>集合列是 test AUPRC，parent 列是 test top-1。E 是当前 token 的原始 embedding。颜色 0 到 1。</p>")
            for run in runs:
                labels, matrix = _matrix(summary, run, size)
                title = f"{run['id']} step {run['step']}"
                body.append(_heatmap(title, labels, matrix))
                body.append("<h3>最后一块的阶段</h3>")
                body.append(_phase_table(summary, run, size))
                behavior = summary["free"][run["id"]][size]["behavior"]
                body.append(
                    "<p>自由生成：YES/NO "
                    f"{_rate(behavior['answer_accuracy'])}，完整轨迹合法 {_rate(behavior['trace_legal_rate'])}，"
                    f"合法位置 {behavior['n_legal_positions']}。</p>"
                )
            blocks.append(
                f'<section class="block" data-difficulty="{difficulty}" data-size="{size}">'
                + "\n".join(body)
                + "</section>"
            )
    options_d = "\n".join(f'<option value="{name}">{name}</option>' for name in difficulties)
    options_s = "\n".join(f'<option value="{name}">{name}</option>' for name in sizes)
    page = f"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>DFS Nodes 深度探针</title>
<style>
body {{ font-family: sans-serif; margin: 24px; color: #172033; }}
table {{ border-collapse: collapse; margin: 8px 0 18px; }}
td, th {{ border: 1px solid #ccc; padding: 4px 6px; font-size: 12px; }}
svg {{ display: block; margin: 8px 0 4px; }}
.note {{ max-width: 820px; }}
</style>
</head>
<body>
<h1>DFS Nodes 深度隐藏状态探针</h1>
<p class="note">离线页面，图和数字都写在这个文件里。这里的分数是可解码性。它不表示模型靠这些状态做了预测。同预算的简单图深度曲线只有 seed 0 的 600000 步；困难图两个 seed 都是 1000000 步。</p>
<label>难度 <select id="difficulty">{options_d}</select></label>
<label>规模 <select id="size">{options_s}</select></label>
{"".join(blocks)}
<script>
function applyFilter() {{
  var difficulty = document.getElementById("difficulty").value;
  var size = document.getElementById("size").value;
  var blocks = document.querySelectorAll("section.block");
  for (var i = 0; i < blocks.length; i++) {{
    var block = blocks[i];
    block.style.display = (block.dataset.difficulty === difficulty && block.dataset.size === size) ? "" : "none";
  }}
}}
document.getElementById("difficulty").addEventListener("change", applyFilter);
document.getElementById("size").addEventListener("change", applyFilter);
applyFilter();
</script>
</body>
</html>
"""
    if "<iframe" in page.lower() or "fetch(" in page:
        raise RuntimeError("compare.html must stay offline")
    path = STUDY / "compare.html"
    path.write_text(page, encoding="utf-8")
    return path


def _rate(value):
    if value is None:
        return "无"
    return f"{float(value):.3f}"


if __name__ == "__main__":
    write()
