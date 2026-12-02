"""Generate a graph-paired summary once both seeds pass the formal run."""
from pathlib import Path
import json
import numpy as np

out=Path(__file__).resolve().parent/"division_results"
assert (out/"verified.json").exists()
def interval(x):
    x=np.asarray(x)
    b=np.random.default_rng(119).choice(x,(5000,len(x))).mean(1)
    return "%.3f [%.3f, %.3f]"%(x.mean(),*np.quantile(b,[.025,.975]))

lines=["# Hard L9：候选分工与历史检索","",
       "资格探针只接收当前 q 的 attention 或 FFN 写入量，与候选的静态身份嵌入逐维相乘。分组由最近一次访问其孩子的距离决定（1–3 步 / 更久），不使用资格标签选组。区间为图级配对 bootstrap 95%。",""]
for seed in (0,1):
    d=json.loads((out/f"s{seed}.json").read_text());p=d["probe"];a,b,h=d["chosen"]
    rows=d["causal"]["test"];cs=[r["cross"] for r in rows if "cross" in r];rs=[r["reuse"] for r in rows if "reuse" in r]
    def comp(row,l,idx):
        m=row["cells"][str(l)];k=1-idx
        return (m[idx][idx]-m[idx][k])-(m[2][idx]-m[2][k])
    def site(i):return f"L{i//2+1} "+("attention" if i%2==0 else "FFN")
    lines.extend([f"## Seed {seed}","","|资格读出|全体平衡准确率|近|远|","|---|---:|---:|---:|"])
    for key,v in p["balanced_accuracy"].items():lines.append(f"|{key}|"+'|'.join(f"{100*x:.1f}%" for x in v)+"|")
    lines.extend(["","固定层 / 近组 / 远组的验证集选点为 "+' / '.join(site(p["selection"][str(k)][1]) for k in (-1,0,1))+"。","",
        "条件路由与固定层、同层分组调阈值基线相比，逐图准确率差（比例单位）分别为 "+str(p["graph_gain_vs_common"])+"、"+str(p["graph_gain_vs_calibrated"])+"。",
        "",f"同题交叉干预 {len(cs)} 张确认图。验证集选定近组 L{a+1}、远组 L{b+1}。指定层对相应候选的选择性效应减去交叉层的选择性效应，近组为 {interval([comp(r,a,0)-comp(r,b,0) for r in cs])}，远组为 {interval([comp(r,b,1)-comp(r,a,1) for r in cs])}。两组均为正才支持双向分工。双来源联合消融对两个已耗尽孩子的平均 logit 边际，与交换层分配相比相差 "+interval([np.mean(r["joint"])-np.mean(r["swapped"]) for r in cs])+"。",
        "",f"历史复用 {len(rs)} 张确认图，L{h+1}。移除历史来源使已耗尽孩子相对当前正确分支的 logit 上升为正。原始孩子减附近无关来源 = "+interval([r["cells"][str(h)][0]-r["cells"][str(h)][2] for r in rs])+
        "；中间决策位置减无关来源 = "+interval([r["cells"][str(h)][1]-r["cells"][str(h)][2] for r in rs])+
        "；已移除原始孩子时再移除中间位置的增量 = "+interval([r["cells"][str(h)][3]-r["cells"][str(h)][0] for r in rs])+"。中间载体的结论仅适用于该测试层。",""])
(out/"候选分工结果.md").write_text("\n".join(lines),encoding="utf-8")
