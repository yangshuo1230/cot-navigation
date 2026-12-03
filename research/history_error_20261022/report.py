"""Summarize delayed error readout, graph controls and precision controls."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
verification = json.loads((HERE / "verification.json").read_text(encoding="utf-8"))
assert verification["status"] == "PASS" and len(verification["models"]) == 4
NAMES = ["context_l10_dfs_state", "context_l10_bfs_state", "fixed_l10_dfs_state", "fixed_l10_bfs_state"]
TITLES = ['__COT_PRIVATE_TEXT_00000__', '__COT_PRIVATE_TEXT_00001__', '__COT_PRIVATE_TEXT_00002__', '__COT_PRIVATE_TEXT_00003__']
TOKEN = ["pre_error", "error", "token_1", "token_4", "token_16", "token_64"]
TOKEN_LABELS = ['__COT_PRIVATE_TEXT_00004__', '__COT_PRIVATE_TEXT_00005__', "+1", "+4", "+16", "+64"]
RECORD = ["record_1_vis", "record_2_vis", "record_4_vis"]
RECORD_LABELS = ['__COT_PRIVATE_TEXT_00006__', '__COT_PRIVATE_TEXT_00007__', '__COT_PRIVATE_TEXT_00008__']
ALL = [*TOKEN[1:], *RECORD]
ALL_LABELS = [*TOKEN_LABELS[1:], '__COT_PRIVATE_TEXT_00009__', '__COT_PRIVATE_TEXT_00010__', '__COT_PRIVATE_TEXT_00011__']
plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 10,
    "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
    "svg.fonttype": "path", "figure.facecolor": "white", "savefig.facecolor": "white"})

models, rows, manifest = {}, [], []
for precision, folder in (("bf16", "results"), ("fp32", "results_fp32")):
    for path in sorted((HERE / folder / "models").glob("*.json")):
        raw = path.read_bytes()
        data = json.loads(raw)
        assert data["complete"] and data["checkpoint_unchanged"]
        model = path.stem
        models[(precision, model)] = data
        manifest.append({"path": str(path.relative_to(HERE)), "sha256": hashlib.sha256(raw).hexdigest()})
        for probe in data["probes"]:
            domain = "graph_trained" if probe.get("graph_trained") else "main"
            for r in probe["test"]:
                rows.append({"model": model, "precision": precision, "domain": domain,
                             "architecture": probe["architecture"], "seed": probe["seed"], **r})
            for r in probe.get("graph_zero_shot", []):
                rows.append({"model": model, "precision": precision, "domain": "graph_zero_shot",
                             "architecture": probe["architecture"], "seed": probe["seed"], **r})
assert len(models) == 8
groups = defaultdict(list)
for row in rows:
    key = tuple(row[k] for k in ("model", "precision", "domain", "architecture", "anchor", "layer"))
    groups[key].append(row)
summary = []
lookup = {}
for key, values in groups.items():
    record = dict(zip(("model", "precision", "domain", "architecture", "anchor", "layer"), key))
    record.update(pairs=values[0]["pairs"], queries=values[0]["queries"], probe_seeds=len(values))
    for metric in ("auroc", "paired_rank_accuracy", "balanced_accuracy"):
        record[metric + "_mean"] = float(np.mean([r[metric] for r in values]))
        record[metric + "_std"] = float(np.std([r[metric] for r in values]))
    summary.append(record)
    lookup[key] = record


def get(model, precision, domain, architecture, anchor, layer="L6", metric="auroc"):
    row = lookup.get((model, precision, domain, architecture, anchor, layer))
    return (row[metric + "_mean"], row[metric + "_std"]) if row else (np.nan, np.nan)


def save(fig, stem):
    fig.savefig(HERE / (stem + ".png"), dpi=210)
    fig.savefig(HERE / (stem + ".svg"))
    plt.close(fig)


def curves(stem, anchors, labels, title, xlabel, metric="auroc"):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.subplots_adjust(left=.075, right=.985, top=.85, bottom=.22, wspace=.15, hspace=.43)
    fig.suptitle(title, fontsize=18, fontweight="bold", y=.965)
    ylabel = "AUROC" if metric == "auroc" else '__COT_PRIVATE_TEXT_00012__'
    styles = [
        ("bf16", "mlp64", "L6", '__COT_PRIVATE_TEXT_00013__', "#2878B5", "o", "-"),
        ("fp32", "mlp64", "L6", '__COT_PRIVATE_TEXT_00014__', "#D65A42", "s", "--"),
        ("bf16", "linear", "L6", '__COT_PRIVATE_TEXT_00015__', "#279683", "D", "-"),
        ("bf16", "mlp64", "edited_and_current_node", '__COT_PRIVATE_TEXT_00016__', "#8B5DA8", "^", ":"),
    ]
    fig.text(.075, .91, '__COT_PRIVATE_TEXT_00017__', fontsize=10, color="#66758A")
    for ax, model, name in zip(axes.flat, NAMES, TITLES):
        for precision, arch, layer, label, color, marker, ls in styles:
            values = [get(model, precision, "main", arch, a, layer, metric) for a in anchors]
            y = np.array([v[0] for v in values]); sd = np.array([v[1] for v in values])
            ax.plot(range(len(anchors)), y, label=label, color=color, marker=marker, linestyle=ls, lw=1.9, markersize=5)
            ax.fill_between(range(len(anchors)), y-sd, y+sd, color=color, alpha=.10)
        ax.axhline(.5, color="#7D8998", ls="--", lw=.8)
        ax.set_ylim(0, 1.04); ax.set_yticks([0,.25,.5,.75,1])
        ax.set_xticks(range(len(labels)), labels, fontsize=9)
        ax.set_title(name + '__COT_PRIVATE_TEXT_00018__', loc="left", fontsize=12)
        ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=.18)
        if ax in axes[1]: ax.set_xlabel(xlabel, labelpad=9)
    handles, legends = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legends, ncol=2, loc="lower center", bbox_to_anchor=(.54,.09), frameon=False, fontsize=10)
    fig.text(.075,.047,'__COT_PRIVATE_TEXT_00019__',fontsize=9,color="#66758A")
    fig.text(.075,.022,'__COT_PRIVATE_TEXT_00020__',fontsize=9,color="#66758A")
    save(fig,stem)


curves("01_token_delay", TOKEN, TOKEN_LABELS, '__COT_PRIVATE_TEXT_00021__', '__COT_PRIVATE_TEXT_00022__')
curves("02_record_delay", RECORD, RECORD_LABELS, '__COT_PRIVATE_TEXT_00023__', '__COT_PRIVATE_TEXT_00024__')
curves("S1_paired_record_rank", RECORD, RECORD_LABELS, '__COT_PRIVATE_TEXT_00025__', '__COT_PRIVATE_TEXT_00026__', metric="paired_rank_accuracy")

fig, axes = plt.subplots(2,2,figsize=(13,8.8))
fig.subplots_adjust(top=.86,bottom=.18,left=.075,right=.89,hspace=.50,wspace=.20)
fig.suptitle('__COT_PRIVATE_TEXT_00027__',fontsize=18,fontweight="bold",y=.965)
fig.text(.075,.914,'__COT_PRIVATE_TEXT_00028__',fontsize=10,color="#66758A")
for ax,model,name in zip(axes.flat,NAMES,TITLES):
    matrix=np.array([[get(model,"bf16","main","mlp64",a,layer)[0] for a in ALL] for layer in ["L1","L2","L3","L4","L5","L6"]])
    im=ax.imshow(matrix,vmin=0,vmax=1,cmap="RdBu_r",aspect="auto")
    ax.set_xticks(range(len(ALL)),ALL_LABELS,rotation=30,ha="right",fontsize=9)
    ax.set_yticks(range(6),["L1","L2","L3","L4","L5","L6"])
    ax.set_title(name,loc="left",fontsize=12)
    for i in range(6):
        for j in range(len(ALL)):
            ax.text(j,i,f"{matrix[i,j]:.2f}",ha="center",va="center",fontsize=9,color="white" if abs(matrix[i,j]-.5)>.30 else "#233247")
cax=fig.add_axes([.92,.26,.018,.48]);fig.colorbar(im,cax=cax,label="AUROC")
fig.text(.075,.035,'__COT_PRIVATE_TEXT_00029__',fontsize=9,color="#66758A")
save(fig,"03_layer_heatmap")

fig,axes=plt.subplots(1,2,figsize=(13,5.8))
fig.subplots_adjust(top=.78,bottom=.28,left=.075,right=.985,wspace=.16)
fig.suptitle('__COT_PRIVATE_TEXT_00030__',fontsize=18,fontweight="bold",y=.97)
fig.text(.075,.88,'__COT_PRIVATE_TEXT_00031__',fontsize=10,color="#66758A")
aa=["error","token_1","token_4","record_1_vis"];ll=['__COT_PRIVATE_TEXT_00032__',"+1 token","+4 token",'__COT_PRIVATE_TEXT_00033__']
for ax,model,name in zip(axes,NAMES[:2],TITLES[:2]):
    for precision,color,marker,label in [("bf16","#2878B5","o",'__COT_PRIVATE_TEXT_00034__'),("fp32","#D65A42","s",'__COT_PRIVATE_TEXT_00035__')]:
        y=[get(model,precision,"graph_zero_shot","mlp64",a)[0] for a in aa]
        ax.plot(range(4),y,color=color,marker=marker,label=label,lw=2,ls="-" if precision=="bf16" else "--")
    y=get(model,"bf16","graph_trained","mlp64","record_1_vis")[0]
    ax.scatter([3],[y],color="#279683",marker="D",s=65,label='__COT_PRIVATE_TEXT_00036__',zorder=5)
    ax.axhline(.5,color="#8B5DA8",ls=":",label='__COT_PRIVATE_TEXT_00037__')
    ax.set_title(name,loc="left",fontsize=12);ax.set_xticks(range(4),ll,fontsize=9)
    ax.set_ylim(0,1.04);ax.set_yticks([0,.25,.5,.75,1]);ax.set_ylabel("AUROC");ax.grid(axis="y",alpha=.18)
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.53,.085),ncol=2,frameon=False,fontsize=10)
fig.text(.075,.025,'__COT_PRIVATE_TEXT_00038__',fontsize=9,color="#66758A")
save(fig,"04_graph_control")

for name,data in (("all_probe_runs.csv",rows),("summary.csv",summary)):
    with (HERE/name).open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in data for k in r)))
        writer.writeheader();writer.writerows(data)
(HERE/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
(HERE/"source_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")

def fmt(model,anchor,domain="main",precision="bf16"):
    mean,sd=get(model,precision,domain,"mlp64",anchor)
    return '__COT_PRIVATE_TEXT_00039__'

text=['__COT_PRIVATE_TEXT_00040__', "",
'__COT_PRIVATE_TEXT_00041__', "",
'__COT_PRIVATE_TEXT_00042__', "",
'__COT_PRIVATE_TEXT_00043__', "",
'__COT_PRIVATE_TEXT_00044__', "",
'__COT_PRIVATE_TEXT_00045__', "",
'__COT_PRIVATE_TEXT_00046__', "",
'__COT_PRIVATE_TEXT_00047__', "",
'__COT_PRIVATE_TEXT_00048__', "",
'__COT_PRIVATE_TEXT_00049__', "", '__COT_PRIVATE_TEXT_00050__', "",
'__COT_PRIVATE_TEXT_00051__',
"|---|---:|---:|---:|---:|---:|---:|---:|"]
for model,name in zip(NAMES,TITLES):
    text.append("| "+" | ".join([name,*[fmt(model,a) for a in ["error","token_1","token_4","token_64",*RECORD]]])+" |")
text += ["", '__COT_PRIVATE_TEXT_00052__'+(HERE/"01_token_delay.png").as_posix()+")", "",
'__COT_PRIVATE_TEXT_00053__'+(HERE/"02_record_delay.png").as_posix()+")", "",
'__COT_PRIVATE_TEXT_00054__', "",
'__COT_PRIVATE_TEXT_00055__', "",
'__COT_PRIVATE_TEXT_00056__', "",
'__COT_PRIVATE_TEXT_00057__',
"|---|---:|---:|---:|"]
for model,name in zip(NAMES[:2],TITLES[:2]):
    text.append("| "+" | ".join([name,fmt(model,"error","graph_zero_shot"),fmt(model,"record_1_vis","graph_zero_shot"),fmt(model,"record_1_vis","graph_trained")])+" |")
text += ["", '__COT_PRIVATE_TEXT_00058__', "",
'__COT_PRIVATE_TEXT_00059__', "",
'__COT_PRIVATE_TEXT_00060__'+(HERE/"04_graph_control.png").as_posix()+")", "",
'__COT_PRIVATE_TEXT_00061__', "",
'__COT_PRIVATE_TEXT_00062__', 
'__COT_PRIVATE_TEXT_00063__', 
'__COT_PRIVATE_TEXT_00064__', 
'__COT_PRIVATE_TEXT_00065__', 
'__COT_PRIVATE_TEXT_00066__', 
'__COT_PRIVATE_TEXT_00067__', 
'__COT_PRIVATE_TEXT_00068__', "",
'__COT_PRIVATE_TEXT_00069__'+(HERE/"03_layer_heatmap.png").as_posix()+")", "",
'__COT_PRIVATE_TEXT_00070__', "", '__COT_PRIVATE_TEXT_00071__',
'__COT_PRIVATE_TEXT_00072__',
'__COT_PRIVATE_TEXT_00073__',
'__COT_PRIVATE_TEXT_00074__',
'__COT_PRIVATE_TEXT_00075__', "",
'__COT_PRIVATE_TEXT_00076__', "", "```bash", ".venv/bin/python research/history_error_20261022/run.py --gpu 7",
'__COT_PRIVATE_TEXT_00077__',
"OMP_NUM_THREADS=2 .venv/bin/python research/history_error_20261022/verify.py", "```", "",
'__COT_PRIVATE_TEXT_00078__', ""]
(HERE/"REPORT.md").write_text("\n".join(text),encoding="utf-8")
print("Wrote four main figures, one supplement, report and tables",len(summary),"summary rows")
