"""Exposure census and seen-versus-heldout local legality, with precise denominators."""
import json,gzip,hashlib
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent;R=BASE/'exposure_audit'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
 checkpoint=read(R/'checkpoint_exposure.json');draws=checkpoint['exact_scale_query_draws'];assert sum(draws)==185000*64==checkpoint['queries_seen'];pop=[];wtotal=0.;expectedrare=0.
 for si,n in enumerate([16,24,32,36,64,100]):
  d=read(R/f'n{n}.json');assert d['variants']==200000;g=np.asarray(d['graph_degree_hist_by_label'],dtype=np.int64);h=np.asarray(d['field_counts'],dtype=np.int64);cn=np.asarray(d['candidate_node_steps'],dtype=np.int64);cw=np.asarray(d['candidate_node_trace_loss_weight'],dtype=np.float64);has=np.asarray(d['variant_any_fresh_at_least_k'],dtype=np.int64);bylabel=[]
  for lab in [-1,0,1]:
   gg=g.sum(0) if lab==-1 else g[lab];hh=h.sum(0)[0].sum(0) if lab==-1 else h[lab,0].sum(0);cc=cn.sum((0,1,2)) if lab==-1 else cn[lab].sum((0,1));ww=cw.sum((0,1,2)) if lab==-1 else cw[lab].sum((0,1));variants=d['variants'] if lab==-1 else d['label_variants'][lab];vv=has.sum(0) if lab==-1 else has[lab];bylabel.append(dict(label=lab,graph_nodes=int(gg.sum()),degree3_nodes=int(gg[3:].sum()),degree3_fraction=float(gg[3:].sum()/gg.sum()),fresh_fields=int(hh.sum()),fresh_fields3=int(hh[3:].sum()),fresh_fields3_fraction=float(hh[3:].sum()/hh.sum()),fresh_fields3_given_nonempty=float(hh[3:].sum()/hh[1:].sum()),node_steps=int(cc.sum()),node_steps3=int(cc[3:].sum()),node_steps3_fraction=float(cc[3:].sum()/cc.sum()),trace_supervision_fraction3=float(ww[3:].sum()/variants),candidate_trace_supervision_fraction=float(ww.sum()/variants),variants=variants,variants_with_any_fresh3=int(vv[2]),variant_any_fresh3_fraction=float(vv[2]/variants)))
  ss=bylabel[0];wtotal+=draws[si]*ss['trace_supervision_fraction3'];expectedrare+=float(draws[si])*float(ss['node_steps3'])/200000;pop.append(dict(scale=n,exact_query_draws=draws[si],mean_query_presentations=draws[si]/50000,mean_variant_presentations=draws[si]/200000,truncated_variants=d['truncated_variants'],by_label=bylabel))
 events=json.load(gzip.open(R/'tf_events.json.gz','rt'));tf=[]
 for n in [16,64,100]:
  for split in ['train','val']:
   for order in ['original','trainlike_shuffle']:
    for lab in [-1,0,1]:
     for cat in ['all','fresh','revisit']:
      pool=[e for e in events if e['scale']==n and e['split']==split and e['edge_order']==order and e['remaining']>0 and e['cat']!='terminal' and (lab==-1 or e['label']==lab) and (cat=='all' or e['cat']==cat)]
      for criterion in ['1','2','3','4','ge3','ge4','ge5']:
       rr=[e for e in pool if e['remaining']>=int(criterion[2:]) if criterion.startswith('ge')] if criterion.startswith('ge') else [e for e in pool if e['remaining']==int(criterion)]
       if not rr:continue
       perquery={}
       for e in rr:perquery.setdefault(e['index'],[]).append(e['legal'])
       tf.append(dict(scale=n,split=split,edge_order=order,label=lab,cat=cat,remaining=criterion,n=len(rr),query_support=len(perquery),legal=sum(e['legal'] for e in rr),legal_rate=sum(e['legal'] for e in rr)/len(rr),query_macro_rate=float(np.mean([np.mean(v) for v in perquery.values()])),nonoutgoing=sum(e['nonoutgoing'] for e in rr),mean_legal_probability=float(np.mean([e['legal_probability'] for e in rr]))))
 valid=read(R/'independent_validation.json');assert valid['passed'];result=dict(populations=pop,tf=tf,checkpoint=checkpoint,trace_supervision_fraction3_curriculum=wtotal/sum(draws),estimated_node_steps3_presentations=expectedrare,independent_validation=valid,complete=read(R/'COMPLETE.json'),tf_complete=read(R/'TF_COMPLETE.json'),caveats=['CoT supervision fractions are target coefficients, not measured loss values or gradient magnitudes','scale sample counts are exact checkpoint sampler counts; per-variant exposure is an average/expectation, not exact replay','local legality under gold history is not natural rollout or final answer accuracy','training and heldout TF selection has 128 queries per label per scale/split; multiple tokens within query are not independent','N100 cached traces were truncated according to the actual 4096-context training policy'])
 (R/'summary.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf-8')
 lines=['# 多边数据是否太少：原六层185k训练曝光审计','',
 '结论：多出边节点和三候选状态并非罕见，不能解释为模型几乎没有见过；但难候选步骤在每条CoT的平均损失中被显著稀释。模型对已见训练query也存在同样的多候选错误，更符合难步骤拟合不足，而非只在新图上泛化失败。尚未进行对照续训，不能把训练分布稀释确认为唯一原因。','',
 '## 完整训练缓存普查','',
 '统计模型实际使用的六个尺度各50000个训练query、每query4条随机搜索轨迹，共300000个训练query、1200000条轨迹；保留实际训练截断。图度数统计的是所有节点，首次字段统计排除FOUND/EXHAUST终止记录。剩余候选数统计每一个候选节点的预测行，而不是只统计字段开始。','',
 '| 尺度 | 图节点出度≥3 | 首次展开候选≥3 | 轨迹至少一次首次展开≥3 | 候选节点预测中剩余≥3 | 占CoT监督权重 | query平均呈现次数 |','|---:|---:|---:|---:|---:|---:|---:|']
 for p in pop:
  s=p['by_label'][0];lines.append(f'| N{p["scale"]} | {s["degree3_fraction"]:.2%} | {s["fresh_fields3_fraction"]:.2%} | {s["variant_any_fresh3_fraction"]:.2%} | {s["node_steps3_fraction"]:.2%} | {s["trace_supervision_fraction3"]:.3%} | {p["mean_query_presentations"]:.2f} |')
 lines+=['','首次展开候选≥3以全部非终止首次展开字段为分母，包括空字段。N100若只在非空首次展开中计，三候选以上为19.98%。轨迹含事件的比例与字段/节点token比例不是同一个分母。','',
 'CoT监督权重 = 平均每query里“剩余候选≥3”的节点target数 / 该query全部trace target数（包括EOS）。训练先对每条query的CoT token求平均，因此长visited/stack等字段会稀释少数难节点。这个数字不是实测梯度贡献或损失值份额。', '',
 f'按checkpoint保存的精确尺度query抽样数加权，剩余≥3步骤约占整个课程CoT监督系数的{result["trace_supervision_fraction3_curriculum"]:.3%}。按四轨迹均匀抽样估计，这类节点target累计呈现约{expectedrare:,.0f}次；这是期望/平均而不是逐次训练日志重放，不能说绝对样本量很少。','',
 'N100在150k以后才进入课程，到185k实际抽到1568000个query，平均每训练query31.36次、每缓存轨迹7.84次。N16每query平均77.89次。N100共12821/200000条轨迹被原训练截断策略截断，普查统计的是截断后的真实监督内容。','',
 '## 冻结模型：训练query和未见query比较','',
 '每尺度固定选训练/验证各256个query，正负各128个，按索引等距选择而非按模型输出；每query使用一条缓存随机轨迹，variant=j mod4。共1536个query、原始边序/训练式随机边序两种呈现共3072次前向。沿合法参考历史独立评估每个候选预测：任一剩余合法节点均算正确，不要求匹配参考中的任意枚举顺序。不是自然生成准确率，也不是最终YES/NO准确率。','',
 '| 尺度 | 剩余候选数 | 训练query合法预测 | 验证query合法预测 |','|---:|---:|---:|---:|']
 for n in [16,64,100]:
  for remaining in ['1','2','3','4','ge5']:
   rr=[next((t for t in tf if t['scale']==n and t['split']==split and t['remaining']==remaining and t['edge_order']=='original' and t['label']==-1 and t['cat']=='all'),None) for split in ['train','val']]
   show=lambda t:f'{t["legal"]}/{t["n"]} = {t["legal_rate"]:.2%}' if t else 'N/A';lines.append(f'| N{n} | {remaining} | {show(rr[0])} | {show(rr[1])} |')
 lines+=['','原始边序为上表主结果；训练式随机边序结果保留在summary.json和网页，趋势相同。N100剩余3：训练576/754、验证507/662为合法；对应错误178和155个全部是非后继token。剩余4：训练117/195、验证93/169合法。N16的训练query也在剩余3时仅142/178合法，说明不能只归咎于后期N100曝光少。','',
 '这些位置共享query，不能当成互相独立样本。正负类别与首次展开/重访的分层数据均保留在summary.json。已有训练query并不意味着每个随机边序和全部组合曾逐一出现，但原边序与训练式随机边序相似，不能把错误简单归因于呈现顺序不同。','',
 '## 当前解释与下一步因果验证','',
 '证据支持“训练目标对难候选生成的相对重视不够”，而非“训练数据几乎没有多边”。这仍是频率和拟合诊断，不是关于根因的因果证明。模型容量/优化、节点表示混合的几何、随机候选枚举造成的多目标竞争仍可能有作用。','',
 '最有区分力的续训对照：从相同185k checkpoint出发，A沿用原采样和原loss，B使用完全相同query/轨迹/边序，仅提高剩余≥3节点target的loss权重并保持每query总trace权重，C增加这类轨迹的采样并匹配训练token预算。多随机seed、同学习率和更新预算，比较新holdout上的分剩余候选数合法率、自然首错和正常字段停止。B若改善可支持监督稀释；C额外优于B才更支持组合覆盖不足。当前未启动这些新训练。','',
 '## 验证与复现','',
 f'缓存身份与原checkpoint SHA一致；完整缓存检查了字段语法和候选数≤出度。独立重新render/随机搜索/截断{valid["reconstructed_variants"]}条轨迹，与缓存逐token一致；另核对{valid["candidate_set_semantic_checks"]}条记录的候选集合=真实后继−visited。checkpoint query_sampler状态确认完整11840000次query呈现。',
 '服务器依次运行exposure_audit.py（纯CPU完整普查）、exposure_tf.py（GPU0冻结评估）、exposure_verify.py（独立重建），本地运行exposure_summary.py。未更改checkpoint、原始数据或训练配置。','']
 (R/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps({k:result[k] for k in ['trace_supervision_fraction3_curriculum','estimated_node_steps3_presentations','complete','tf_complete']},indent=2))
if __name__=='__main__':main()
