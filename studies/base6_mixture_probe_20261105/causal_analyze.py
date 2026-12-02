"""Summarize all follow-up conditions; preserve negative evidence and controls."""
import json,itertools,hashlib
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent;R=BASE/'causal_followup';ROOT=BASE.parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(n,x):(R/(n+'.json')).write_text(json.dumps(x,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def stats(rr):
 return dict(n=len(rr),legal=sum(r['legal'] for r in rr),target=sum(r['target_output'] for r in rr),all_single_probe_intact=sum(r['single_probe_intact'] for r in rr),target_with_single_probe_intact=sum(r['target_output'] and r['single_probe_intact'] for r in rr),legal_with_single_probe_intact=sum(r['legal'] and r['single_probe_intact'] for r in rr))
def main():
 rows=read(R/'directions.json');verts=read(R/'vertices.json');pairs=read(R/'pairs.json');dv=read(R/'direction_vertices.json');subs=read(R/'subsets.json');ramps=read(R/'ramps.json');geom=read(R/'geometry.json');checks=read(R/'checks.json');summary=[];lookup={(r['index'],r['q']):r for r in geom};base={(r['index'],r['q']):r for r in rows if r['kind']=='sham'}
 for kind in ['suppress_wrong','inject_wrong','random_direction','unrelated_false_direction']:
  for dose in [.5,1,2,4]:
   for err in [True,False]:
    rr=[r for r in rows if r['kind']==kind and r.get('dose')==dose and r['is_error']==err]
    if rr:summary.append(dict(kind=kind,dose=dose,is_error=err,**stats(rr),by_label=[dict(label=label,**stats([r for r in rr if r['label']==label])) for label in [0,1]],mean_margin_change=float(np.mean([r['model_target_margin']-base[r['index'],r['q']]['model_target_margin'] for r in rr]))))
 vertex_identity={}
 for key,g in lookup.items():
  rr=[r for r in dv if (r['index'],r['q'])==key];vertex_identity[key]={when:all(r['prediction']==r['source_node'] for r in rr if r['when']==when) for when in ['before','after']};assert len(rr)==len(g['nodes'])*2
 injected=[r for r in rows if r['kind']=='inject_wrong' and r['dose']==1];induction_detail=dict(n=len(injected),target_output=sum(r['target_output'] for r in injected),all_original_model_vertices_identity=sum(vertex_identity[r['index'],r['q']]['before'] for r in injected),all_edited_model_vertices_identity=sum(vertex_identity[r['index'],r['q']]['after'] for r in injected),target_output_and_all_vertices_preserved=sum(r['target_output'] and all(vertex_identity[r['index'],r['q']].values()) for r in injected))
 vertex_summary=[dict(index=ix,n=sum(r['index']==ix and r['norm_preserved']==norm for r in verts),identity=sum(r['index']==ix and r['norm_preserved']==norm and r['prediction']==r['source_node'] for r in verts),norm_preserved=norm) for ix in sorted({r['index'] for r in verts}) for norm in [False,True]]
 pair_summary=[]
 for norm in [False,True]:
  rr=[r for r in pairs if r['norm_preserved']==norm and 0<r['t']<1];pair_summary.append(dict(norm_preserved=norm,interior_points=len(rr),model_nonoutgoing=sum(r['model_nonoutgoing'] for r in rr),native_wrong=sum(r['target_output'] for r in rr),both_model_and_probe_native_wrong=sum(r['target_output'] and r['probe_prediction']==r['target'] for r in rr),both_endpoints_model_identity=sum(r['both_raw_vertices_identity'] for r in rr)))
 subset_summary=[]
 for norm in [False,True]:
  for size in [1,2,3,4]:
   rr=[r for r in subs if r['norm_preserved']==norm and r['size']==size];subset_summary.append(dict(norm_preserved=norm,size=size,n=len(rr),model_nonoutgoing=sum(r['model_nonoutgoing'] for r in rr),native_wrong=sum(r['target_output'] for r in rr),legal=sum(r['legal'] for r in rr)))
 # Audit constraints after actual float32 output replacement, not just ideal float64 geometry.
 F=np.load(BASE/'features.npz');S=np.load(BASE/'mixture_sources.npz');coef=np.load(BASE/'probe_parameters.npz')['cross_entropy_coef'];qm=read(BASE/'query_metadata.json');applied_true=0.;applied_norm=0.;ideal_true=0.;ideal_norm=0.
 for qi,m in enumerate(qm):
  key=(m['index'],m['q'])
  if m['split']!='test' or key not in lookup:continue
  g=lookup[key];mu=S['weights_'+str(m['test_row'])].astype(float)@S[str(m['test_row'])].astype(float);co=coef.astype(float);T=co[:,m['contributing_nodes']];U=np.linalg.svd(T,full_matrices=False)[0];P=np.eye(128)-U@U.T;u=P@mu;fixed=mu-u;rad=np.linalg.norm(u);d=P@co[:,g['target']];e=d/np.linalg.norm(d);a=u@e;o=u-a*e;score=mu@co;best=max(score[m['contributing_nodes']]);gap=max(score[g['target']]-best,0)+1 if m['is_error'] else abs(score[g['target']]-best)+1;A=F['query'][qi,6].astype(float);mass=m['attention_mass']
  for dose in [.5,1,2,4]:
   ax=np.clip(a+(-1 if m['is_error'] else 1)*dose*gap/np.linalg.norm(d),-rad+1e-10,rad-1e-10);new=fixed+ax*e+np.sqrt(max(rad*rad-ax*ax,0))*o/np.linalg.norm(o);actual=mu+((A+mass*(new-mu)).astype(np.float32).astype(float)-A)/mass;applied_true=max(applied_true,float(np.max(abs((actual-mu)@T))));applied_norm=max(applied_norm,float(abs(np.linalg.norm(actual)/np.linalg.norm(mu)-1)));ideal_true=max(ideal_true,float(np.max(abs((new-mu)@T))));ideal_norm=max(ideal_norm,float(abs(np.linalg.norm(new)/np.linalg.norm(mu)-1)))
 assert applied_true<1e-4 and applied_norm<1e-5
 assert all(c['same_token'] for c in checks);assert len(base)==119;assert all(not r['legal'] for r in rows if r['kind']=='sham' and r['is_error']);assert all(r['legal'] for r in rows if r['kind']=='sham' and not r['is_error']);assert all(r['prediction']==r['source_node'] for r in verts if not r['norm_preserved']);assert all(r['target_output'] for r in subs if r['size']==r['degree']);assert all(r['target_output'] for r in ramps if r['t']==0)
 validation=dict(passed=True,receivers=len(base),errors=sum(g['is_error'] for g in geom),normal=induction_detail['n'],shams=sum(c['kind']=='sham' for c in checks),full_hooks=sum(c['kind']=='full_hook' for c in checks),max_forward_error=max(c['max_error'] for c in checks),ideal_true_score_error=ideal_true,ideal_route_norm_error=ideal_norm,float32_true_score_error=applied_true,float32_route_norm_error=applied_norm,no_retraining=True,all_full_subsets_and_ramp_origin_reproduce_native_errors=True)
 save('summary',dict(direction_summary=summary,induction_detail=induction_detail,vertices=vertex_summary,pairs=pair_summary,subsets=subset_summary,validation=validation))
 # Compact UI data: every receiver and every target dose, randomized runs aggregated per receiver.
 names={}
 for ix in {g['index'] for g in geom}:
  path=ROOT/f'base6_natural_errors_20261105/explorer/{ix}.json' if ix not in [50708,50951] else ROOT/('attention_long_20261031/yes.json' if ix==50708 else 'attention_long_20261031/no.json');data=read(path);lo=read(BASE/'plan.json')['node_lo'];mp={int(raw)-lo:label for raw,label in zip(data['raw_ids'],data['labels']) if lo<=raw<lo+256};names[str(ix)]={str(i):mp.get(i,f'<V{i:03d}>') for i in range(256)}
 cases=[]
 for g in geom:
  key=(g['index'],g['q']);rr=[r for r in rows if (r['index'],r['q'])==key];direct=[r for r in rr if r['kind'] in ['sham','suppress_wrong','inject_wrong']];controls=[dict(kind=kind,dose=dose,**stats([r for r in rr if r['kind']==kind and r.get('dose')==dose])) for kind in ['random_direction','unrelated_false_direction'] for dose in [1,4] if any(r['kind']==kind for r in rr)];cases.append(dict(**g,conditions=direct,controls=controls,model_vertices=vertex_identity[key],direction_vertices=[r for r in dv if (r['index'],r['q'])==key],vertices=[r for r in verts if (r['index'],r['q'])==key],subsets=[r for r in subs if (r['index'],r['q'])==key],ramps=[r for r in ramps if (r['index'],r['q'])==key]))
 save('explorer_data',dict(summary=read(R/'summary.json'),names=names,cases=cases))
 lines=['# 固定 attention 的定向因果复核','', '这是一轮探索性因果复核，继续使用原六层185k和此前自然轨迹，不把10个错误当作新独立测试集。分析局部下一token，不评估最终可达性答案。','',
 '## 干预约束','', '固定L5的QK/attention权重、非出边来源和历史；只旋转当前行出边组贡献。旋转处于全部真实后继的线性探针列向量的零空间，并保持出边贡献向量范数。这样不会直接增强任何真实后继的探针分数。随后自然重算FFN5、L6、输出头。约束针对探针分数，不等于保留了全部真实节点信息。','',
 '错误位置定向压低实际错token；正常位置定向增强由探针选出的最高分非后继。剂量1使错误目标探针分数降至最高真实后继分数下方1单位；正常位置提高目标分数，步长为原目标与最高真实后继分差绝对值+1。不同剂量是几何旋转路径，不是相同的绝对扰动范数。控制在每个位置、剂量内严格匹配扰动范数，并满足同样真实分数/范数约束。','',
 '## 全部定向实验','', '| 位置/处理 | 剂量 | n | 合法输出 | 输出指定错误token | 单条探针身份全部保持 |','|---|---:|---:|---:|---:|---:|']
 for s in summary:lines.append(f'| {"首错" if s["is_error"] else "正常"} / {s["kind"]} | {s["dose"]} | {s["n"]} | {s["legal"]} | {s["target"]} | {s["all_single_probe_intact"]} |')
 lines+=['','每个位置20次随机方向；错误位置另有20个无关错误类别方向对照，剂量1和4分别测试。2180次正常随机对照仍只有109个接收位置，且这些位置来自12条query，不能视为独立2180样本。','',
 '## 主要解读','',
 '- 压低方向使原来的错token在剂量1下10/10消失，但只有2/10成为合法候选；其余改成另一个错误节点。不能据此宣称单个坏方向解释了整个错误。',
 '- 正常位置剂量1注入使27/109输出指定非后继，109/109都保持单条探针节点身份；随机同范数方向仅11/2180输出同一指定token。说明探针识别出的无关节点方向可以影响真实模型，并非只有读出器的统计现象。',
 '- 下表进一步检查真实模型在每条单独消息上是否仍输出对应source node，而不只检查探针：','',f'109个正常位置中，原始全部单边输入均被真实模型读对的有104处，注入后为104处。27个成功诱导位置中，有25处同时保持修改前后每条单边的真实模型节点身份输出。','',
 '## 真实消息的单边、双边与多边对照','',
 '10个首错共有36条出边消息。保留原组attention总量、逐条替换该组贡献时，真实模型36/36都输出该条消息对应的后继身份；其中已访问/已输出节点的身份正确不等于下一token合法。','',
 '| 双边处理 | 内部比例点数 | 非后继输出 | 与自然首错同token | 两端模型均读对 |','|---|---:|---:|---:|---:|']
 for s in pair_summary:lines.append(f'| {"恢复贡献范数" if s["norm_preserved"] else "只保持attention总量"} | {s["interior_points"]} | {s["model_nonoutgoing"]} | {s["native_wrong"]} | {s["both_endpoints_model_identity"]} |')
 lines+=['','48对真实消息，混合比例0,.05,...,1；统计内部点排除两端。不恢复范数时所有双边混合均未输出非后继；恢复原多边贡献范数后有22个非后继点，但都没有复现自然错token。因此当前自然首错更接近三/四条消息同时作用，不宜说“任意两条边混合就会错”。','',
 '| 子集大小 | 范数处理 | 子集数 | 非后继输出 | 自然错token | 合法输出 |','|---:|---|---:|---:|---:|---:|']
 for s in subset_summary:lines.append(f'| {s["size"]} | {"恢复原多边范数" if s["norm_preserved"] else "只保持attention总量"} | {s["n"]} | {s["model_nonoutgoing"]} | {s["native_wrong"]} | {s["legal"]} |')
 lines+=['','子集保留原组内相对权重并重新归一化，遍历全部非空子集，没有挑选有利边。另保存完整混合→每条消息的21点连续扫描，原点全部复现自然首错。','',
 '## 数值验证','',json.dumps(validation,ensure_ascii=False,indent=2),'',
 'float32检查基于实际写入A5后的增量，不只检查理想float64投影。119次零修改和10次完整前向hook一致。','',
 '## 证据边界','',
 '这组实验支持多节点消息竞争和可干预的错误类别方向；还没有证明模型所有自然错误都完全由此产生。删除坏方向后出现其他坏方向，说明需要考虑整个候选竞争结构。相同范数的旋转仍会改变其他未约束的特征；只保留探针分数不等于保留整个语义表示。方向注入是受控人工干预，不能替代在新的自然轨迹上验证错误发生机制。','']
 (R/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps(dict(induction=induction_detail,subsets=subset_summary,validation=validation),indent=2))
if __name__=='__main__':main()
