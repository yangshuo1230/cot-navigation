"""Evidence tables for depth, graph size, curriculum progress and domain effects."""
from pathlib import Path
import json
from collections import Counter
R=Path(__file__).resolve().parent
A=[r for r in json.loads((R/'counts.json').read_text(encoding='utf-8')) if r['label']=='all']
def group(train,test,depth,step,n,seed=None):
    rr=[r for r in A if r['train_family']==train and r['test_family']==test and r['depth']==depth and r['step']==step and r['nodes']==n and (seed is None or r['seed']==seed)]
    assert rr
    out={k:sum(r[k] for r in rr) for k in ['queries','errors','early','leak','unrelated','duplicate','stack','visited','other','budget','clean']}
    assert out['errors']+out['budget']+out['clean']==out['queries']
    return out
lines=['# 随层数、图规模和训练程度变化的分析','',
'基于已完成的350组FP32自由生成首错评测。每个图设置512条固定test query，正负各256；错误类型为每条轨迹第一处CoT语义偏离。以下不涉及最终YES/NO准确率。', '',
'比较训练进度时固定模型层数、seed、训练图族与评测图；比较深度时固定训练图族、步数和评测设置。简单图模型只有3层seed0具备本批1M checkpoint，不能拿其单seed与其他深度早期模型作1M深度排名。主深度表采用困难图训练、1M、seed0/1合并；1024是模型×query数，相同query跨seed相关。', '',
'## 1. 固定1M训练进度，9层的观测首错最少','',
'下表为困难图训练→困难图评测，首错/全部query比例。预算耗尽另列在原始数据。','',
'|层数|N16|N24|N100|N144|N196|','|---|---:|---:|---:|---:|---:|']
for d in [3,6,9,12]:lines.append('|'+str(d)+'|'+'|'.join(f"{100*group('hard','hard',d,1000000,n)['errors']/1024:.2f}%" for n in [16,24,100,144,196])+'|')
lines+=['','3→6→9层总体改善，12层高于9层；这一排序在1M困难图训练→简单图评测的五种规模上也成立。早期checkpoint的排序更不稳定，例如200k困难图N24上9层567次首错、6层346次、12层409次。深度与收敛阶段有交互，不能把某一早期快照当作容量上限。', '',
'## 2. 图规模增加时，失败行为发生转移','',
'6层/1M困难图训练→困难图：','',
'|规模|全部首错|stack+visited字段|候选提前结束|','|---|---:|---:|---:|']
for n in [100,144,196]:
    g=group('hard','hard',6,1000000,n);lines.append(f"|N{n}|{g['errors']}|{g['stack']+g['visited']}|{g['early']}|")
lines+=['','总错误增加而候选提前结束数量下降，原因之一是更多轨迹先在状态字段失败，候选阶段机会被删失；不能据此说大图候选停止判断改善。3层seed0的N196困难图有429次首错发生于第一条stack初始化，表明脆弱性也出现在CoT尚未积累长历史时。', '',
'9层/1M困难图训练→困难图：N100→N196首错365→525，提前结束162→267，已访问后继泄漏143→153，无关节点36→37。首错构成仍主要是候选过滤和结束，而非无关节点计数持续上升。不同深度并非共享同一种规模退化。', '',
'图规模变化同时改变节点数、边数、层带数、query距离分布和搜索长度；这些是规模外推结果，不是只改变绝对位置/历史长度的控制实验。', '',
'## 3. 训练总体改善，局部会回退','',
'困难图训练→困难图的匹配规模：','',
'|层数/规模|200k 首错|400k 首错|1M 首错|','|---|---:|---:|---:|']
for d,n in [(3,16),(6,16),(9,16),(12,16),(3,24),(6,24),(9,24),(12,24),(9,100)]:
    lines.append(f'|{d}层/N{n}|'+'|'.join(str(group('hard','hard',d,s,n)['errors']) for s in [200000,400000,1000000])+'|')
lines+=['','N16六层400k→1M，两个seed首错分别30→36、42→57，总72→93；候选提前结束26→33。这是本批数据中真实的局部回退。3层N24总首错432→399，但提前结束134→172，无关节点175→103，说明某类错误的上升可以与总错误下降同时发生。', '',
'9层N100的候选提前结束372→162，但占首错比例约44.2%→44.4%。只看错误构成比例会掩盖绝对风险的改善。', '',
'训练步数与课程覆盖共同变化：200k训练到N16，400k到N32，1M到N100。N100上的巨大改善包含后来学到N100任务的作用，不能单独归因于额外优化步数。', '',
'## 4. 训练图族强烈影响跨域表现','',
'固定9层/seed0/400k，N24，每格分母512：','',
'|训练图族|困难图首错|简单图首错|','|---|---:|---:|']
for tr,label in [('hard','困难图'),('simple','简单图')]:
    lines.append('|'+label+'|'+'|'.join(str(group(tr,te,9,400000,24,0)['errors']) for te in ['hard','simple'])+'|')
lines+=['','简单图训练的模型在本域更好，但迁移到困难图损失明显；困难图训练模型向简单图迁移更平稳。hard/simple图的边数分别为2N和1.5N，图族与边数共同变化。', '',
'## 5. seed影响会在外推时放大','',
'困难图训练6层/1M：seed0在N100首错194，优于seed1的303；N196则为483，高于seed1的349，排序反转。N196 seed0有468次stack首错，seed1仅19次。9层两个seed在N100为184/181、N196为266/259，首错数量和候选型构成都更接近。', '',
'## 6. 长度外推同时需要考虑预算','',
'N196困难图：9层首错525、预算耗尽37，无首错且合法终止462；12层首错658、预算耗尽15、合法终止351。把预算耗尽也计为未完成后，9层仍较少：562 vs673。N196简单图：9层预算耗尽83，比12层30多；两者首错+预算为410 vs452。因此要同时看首错、预算与合法终止。', '',
'## 行为层面的总体判断','',
'浅层/早期/大图外推更常出现初始化和状态字段失败；收敛较好的9层主要保留候选过滤与结束瓶颈；部分6层/seed在规模外推时重新暴露状态维护问题。它们需要分别检查字段身份/初始化、stack与visited的复制进度、候选过滤/继续停止。首错类型只能定位行为失败位置，尚不能将它们统一归因为attention消息混合。']
(R/'ANALYSIS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Saved evidence-based analysis')
