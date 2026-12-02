import json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
def main():
 d=json.loads((R/'explorer_data.json').read_text(encoding='utf-8'));v=d['validation'];lines=['# 原六层 185k：多边混合的线性探针与因果干预','',
 '结论：部分支持“正确的边消息混合后，出现无关节点的竞争方向”。它解释了部分首错，但不是全部首错的已证实统一机制。', '',
 '## 数据与探针','',
 '- 冻结原始六层 base checkpoint，step 185000；SHA256 `'+d['protocol']['checkpoint_sha256']+'`。未使用已废弃的九层纠错模型及其衍生结果。',
 '- 独立验证集 96 条训练 query、32 条开发 query，覆盖全部 256 类节点；按 query 划分。确定参数后在全部 128 条上重训。测试为之前固定的 12 条自然轨迹，包含 10 个首错与 2 条完整合法轨迹。',
 '- 只抽取合法前缀上的预测行；错误 token 尚未作为该预测行的输入。178 个正常候选节点预测、10 个首次错误候选预测、184 个正常停止预测。',
 '- 输入是 L5 各出边载体（destination+3）的投影 value：m_k=Proj(V_k)。标签是真实后继节点身份，256 类；不把模型错误输出当训练标签，不按当前图限制分类空间。',
 '- 主探针：无偏置线性分类器，以交叉熵训练，固定 L2=1e-4；LBFGS，最多 200 次迭代。训练和重训分别 58、56 次 closure 调用。开发单边准确率 100%，测试 1800/1800，含 12 个跨边界载体。',
 f'- 同 query 内打乱标签重训交叉熵探针，测试单边解码 {v["shuffled_ce_single_accuracy"]:.2%}。Ridge 无偏置/仿射作为不同训练目标的复核；alpha 只用开发集选择。', '',
 '## 真实 attention 混合的结果','',
 '每个位置取当前节点的所有真实后继载体，保留其原始 L5 权重，组内归一化得到 μ=Σw_k m_k。不会通过 visited 或剩余候选 oracle 提前过滤输入。非后继预测指探针 top-1 不属于任何参与混合的真实后继；与“选择了一个真实但已经访问的后继”分开。', '',
 '| 探针 | 单边正确 | 首错混合非后继 | 首错混合与实际错 token 相同 | 单边全对的首错中混合非后继 | 正常多边位置混合非后继 |',
 '|---|---:|---:|---:|---:|---:|']
 for family in ['cross_entropy','linear','affine']:
  p=d['carrier_probes'][family];s=d['mixture_summary'][family];lines.append(f'| {family} | {round(p["test_single"]["rate"]*1800)}/1800 | {s["errors"]["ghost_count"]}/10 | {s["errors"]["same_wrong_token_count"]}/10 | {s["errors_all_singles_correct"]["ghost_count"]}/{s["errors_all_singles_correct"]["n"]} | {s["normal_multiedge_nodes"]["ghost_count"]}/{s["normal_multiedge_nodes"]["n"]} |')
 lines+=['','正常多边对照要求出边数至少 2 且相应路线质量大于 1e-5。多个位置共享同一 query，不是 109 条独立正常轨迹。复杂度分层见网页：剩余候选 3 时首错组 4/6、正常组 4/11 出现非后继预测；剩余候选 4 时分别 2/3、0/2，样本很少。不能把总体比例差解释成稳定错误检测器。','','## 十个首错逐条对应','','| query / q | 模型原始首错 | 单边均正确 | 原始混合探针 | 是否非后继 | 与首错相同 | 最大边干预后模型输出 |','|---|---|---|---|---|---|---|']
 for c in d['cards']:
  n=lambda i:c['names'].get(str(i),'| ' if i==256 else str(i));p=c['probes']['cross_entropy'];hard=next(r for r in c['interventions'] if r['condition']=='hard');lines.append(f'| {c["index"]} / {c["q"]} | {n(c["actual"])} | {p["single_correct"]}/{len(c["nodes"])} | {n(p["predictions"][0])} | {p["ghost"]} | {p["matches_native_wrong"]} | {n(hard["prediction"])} |')
 c=next(c for c in d['cards'] if c['index']==50785);p=c['probes']['cross_entropy'];actual=c['actual'];mean=[sum(w*s[j] for w,s in zip(c['weights'],p['scores'])) for j in range(256)]
 lines+=['','## 具体例子：query 50785，q=556','',
 '当前节点 N88，真实后继 N99、N91、N96、N93。L5 对这一组载体的总 attention 质量为 '+f'{c["mass"]:.2%}'+'，组内权重分别为 '+', '.join(f'{w:.2%}' for w in c['weights'])+'。每条载体独立解码都正确；混合后探针读出 V201，模型也实际输出 V201。', '',
 'V201 在四条消息中的线性分数分别为 '+', '.join(f'{s[actual]:.3f}' for s in p['scores'])+f'，真实加权后为 {mean[actual]:.3f}。四个真实后继加权后的分数分别为 '+', '.join(f'{mean[k]:.3f}' for k in c['nodes'])+'。V201 不必在任何单条消息中获胜，只要其分数在多条消息里都偏高，混合后就能超过分别支持不同后继的方向。', '',
 '这不违反线性：W(Σw_k m_k)=Σw_k Wm_k。并没有在线性操作中“凭空生成”一个离散 token，而是竞争分数改变了 argmax。含偏置探针在权重和为 1 时同样满足此恒等式。实测最大数值误差 '+f'{v["linear_algebra_max_error"]:.3g}'+'。', '',
 '## 因果干预','',
 '在当前预测行改变 L5 attention 的出边组贡献，保留组外贡献和原有历史。重算 FFN5、整个 L6 和输出头。不是固定后续层激活，也没有改模型权重。权重集中定义为 w^γ/Σw^γ；hard 只取原权重最大边，不查看 oracle 正确答案。每次实验只修改一个接收行，随后恢复缓存。', '',
 '| 处理 | 修复首错 /10 | 破坏正常节点 /178 | 破坏正常停止 /184 |','|---|---:|---:|---:|']
 for condition in ['sham','uniform','power2','power4','power8','hard','power8_norm','hard_norm','weight_permutation']:
  find=lambda subset:next(r for r in d['causal'] if r['condition']==condition and r['subset']==subset);lines.append(f'| {condition} | {find("errors")["legal"]} | {178-find("normal_nodes")["legal"]} | {184-find("normal_stops")["legal"]} |')
 lines+=['','普通集中处理保留出边组 attention 总质量；norm 变体恢复该组贡献向量的原始范数，二者是不同约束，不能宣称同时保持。保范数 hard 仍修复 10/10，说明效果不完全来自贡献幅度变化。所有结果只是局部下一 token 合法性，不是完整 rollout 的成功率。', '',
 '额外重复对照：每个错误实例 20 次。与 hard_norm 等幅的随机方向修复 43/200；与 power8 等幅的随机方向修复 22/200；原权重随机重排修复 33/200。重复测量仍只涉及 10 个独立错误实例，不应当作 200 个独立样本。', '',
 '## 能支持和不能支持的解释','',
 '1. 支持：消息自身的节点身份可线性读出；在部分真实首错中，正确消息的真实加权和在线性读出层面出现与模型完全相同的无关节点；集中处理具有局部因果修复效果。',
 '2. 尚未支持：所有首错都由同一个线性混淆方向引起。交叉熵探针只精确复现 4/10 错 token，Ridge 精确复现 0/10，训练目标影响解码几何。',
 '3. 不成立的简化：模型应该始终只看一条边。正常多边位置也能有探针非后继预测而模型输出正确；模型还会利用残差、FFN、visited 等上下文处理混合表示。过度集中尤其破坏正常停止。',
 '4. 当前实验没有定位是哪条边对的哪个隐藏方向是最终输出 V201 的必要原因；最大边处理也可能帮助后续网络处理集合、抑制竞争或纠正边界。要进一步证明特定“错误 token 方向”因果，需要选择性移除该方向且保留后继信息的干预，再用新自然轨迹复核。',
 '5. 辅助 stage Ridge 下一 token 探针较弱、偏向高频停止符；不得据此宣称正确候选信息已从隐藏态丢失。其完整原始结果保留在 results.json，未作为核心证据。', '',
 '## 数值与页面验证','',
 f'- 原始回放的 372 个预测行全部与自然生成 token 一致，372 次零修改干预全部一致；10 个权重⁸局部后缀计算与完整前向 hook 一致。最大 logits 绝对误差 {v["max_forward_absolute_difference"]:.6g}。',
 '- 原网页增加“边信息混合 · 线性探针”入口。可切换 10 个首错、3 类探针、6 种组内权重；查看单边类别分数、混合分数、真实模型干预、双边混合滑块。',
 '- Edge 浏览器实测全部 180 种实例／探针／权重组合、窄屏和返回 attention 行，无 JavaScript 错误。', '',
 '## 复现','',
 '服务器运行 collect.py，提取冻结特征并进行真实激活干预；controls.py 运行每个首错的额外随机对照。本地依次运行 train_ce.py、fit.py、verify.py、build.py、report.py。特征、探针参数、原始预测和输入元数据均保留；verify_browser.mjs 验证实际网页。collect.py 需要原服务器 repo 与对应 checkpoint，不能直接在 Windows 本地运行。','']
 if (R/'causal_followup/REPORT.md').exists():lines += ['## 后续定向因果复核','','已进一步做固定attention、保持真实后继探针分数与贡献范数的定向抑制/注入、真实模型单边输入对照、全部消息子集和连续扫描。见 [后续完整报告](causal_followup/REPORT.md)。这些结果补充并收窄了本报告的机制解释。','']
 if (R/'exposure_audit/REPORT.md').exists():lines += ['## 训练曝光审计','','完整普查六尺度120万条训练轨迹，并比较训练/未见query的合法前缀局部候选预测，见 [训练曝光审计](exposure_audit/REPORT.md)。','']
 (R/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
 files=['collect.py','controls.py','train_ce.py','fit.py','verify.py','features.npz','mixture_sources.npz','probe_parameters.npz','results.json','validation.json','explorer_data.json'];(R/'manifest.json').write_text(json.dumps({f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in files},indent=2),encoding='utf-8')
if __name__=='__main__':main()
