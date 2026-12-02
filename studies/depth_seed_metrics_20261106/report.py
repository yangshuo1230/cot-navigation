import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
D=json.loads((R/'summary.json').read_text(encoding='utf8'));models=D['models']
def pct(x):return 'N/A' if x is None else str(Decimal(str(100*x)).quantize(Decimal('0.01'),rounding=ROUND_HALF_UP))+'%'
lines=['# 深度扫描：逐种子答案准确率与完整 CoT 合法率','',
'复核日期：2026-11-06。使用原生最终测试缓存重新计数并重新执行语义校验，没有新推理或训练。当前 attention 分析对应 DFS State；同批 DFS Node 单列保留。',
'','## 测试口径','',
'- 困难图 hard，N100/M200，4096 上下文，预定最终 1M checkpoint；不是按测试集择优的 best checkpoint。',
'- 每个模型相同 512 题，正例（可达 YES）256、负例（不可达 NO）256。图、query、prompt 与顺序配对签名已核对，全部标签独立 BFS 复核。',
'- 答案准确率：原生自由生成最终 YES/NO 与标签一致的题数 / 全部 512 题。不是 teacher forcing 或少量 attention 参考前缀的 token 一致率。',
'- CoT 合法率：独立按真实图和真实标签检查完整生成轨迹。DFS State 校验栈、visited、候选、动作及终止状态；允许一致的任意候选顺序，PUSH 须选择该记录候选的首个节点。DFS Node 校验合法首次展开序列，不把它当简单路径。',
'- 必须完整完成搜索；错误字段、非法动作、未终止记录、缺失终止和不完整 STOP 前缀均不合法。合法率的分母不以答案正确为条件。',
'- 各种子分别报告；不混入原始 base6、已撤回纠错队列、simple 未完成训练或独立泛化测试集。',
'- 下列16个模型均无无效/缺失二元答案：正例0/256、负例0/256；答案覆盖率100%。因此整体准确率=balanced accuracy，正例准确率=recall=全正例支持召回，负例准确率=specificity。CoT截断和答案缺失不同，强制STOP后仍可能有二元答案。','']
for protocol,title in [('dfs_state','DFS State：当前 attention 分析的8个模型'),('dfs_nodes','DFS Node：同批8个对照模型')]:
 rr=[r for r in models if r['protocol']==protocol]
 lines+=['## '+title,'','| 层 / seed | 答案准确率 / BA | 可达准确率 / recall | 不可达准确率 / specificity | 整体 CoT 合法率 | 可达 CoT 合法率 | 不可达 CoT 合法率 |','|---|---:|---:|---:|---:|---:|---:|']
 for r in rr:
  m=r['metrics'];lines.append('| '+f'L{r["depth"]}/s{r["seed"]}'+' | '+' | '.join(pct(m[k]) for k in ['accuracy','positive_accuracy','negative_accuracy','cot_legality','positive_cot_legality','negative_cot_legality'])+' |')
 lines+=['','| 层 / seed | TP | TN | FP | FN | Precision | Recall | F1 | Specificity | BA | 全样本准确率 | 正 / 负无效答案 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in rr:
  m=r['metrics'];lines.append('| '+f'L{r["depth"]}/s{r["seed"]}'+' | '+' | '.join(str(m[k]) for k in ['TP','TN','FP','FN'])+' | '+' | '.join(pct(m[k]) for k in ['precision','recall','F1','specificity','balanced_accuracy','accuracy'])+f' | {m["invalid_positive"]} / {m["invalid_negative"]} |')
 lines+=['','| 层 / seed | CoT 合法数：全 / 正 / 负 | 答案正确且 CoT 合法 / 512 | 强制 STOP / 512 | 生成预算触顶 / 512 |','|---|---|---:|---:|---:|']
 for r in rr:
  m=r['metrics'];lines.append(f'| L{r["depth"]}/s{r["seed"]} | {m["cot_legal"]}/512 · {m["positive_cot_legal"]}/256 · {m["negative_cot_legal"]}/256 | {m["joint"]} | {m["forced_stop"]} | {m["generation_limit_reached"]} |')
 fig,axes=plt.subplots(4,2,figsize=(9.6,12.5),layout='constrained')
 for ax,r in zip(axes.flat,rr):
  m=r['metrics'];values=np.array([[m['TN'],m['FP']],[m['FN'],m['TP']]]);ax.imshow(values,cmap='Blues',vmin=0,vmax=256)
  for i in range(2):
   for j in range(2):ax.text(j,i,f'{[["TN","FP"],["FN","TP"]][i][j]} = {values[i,j]}\n{values[i,j]/256:.2%}',ha='center',va='center',color='white' if values[i,j]>145 else '#142b3e',fontsize=10)
  ax.set_xticks([0,1],['Pred NO','Pred YES']);ax.set_yticks([0,1],['True NO','True YES']);ax.set_title(f'L{r["depth"]} seed{r["seed"]} | accuracy {pct(m["accuracy"])}',fontsize=11);ax.tick_params(length=0);ax.set_xlabel('Support: NO 256 / YES 256; invalid: NO 0 / YES 0',fontsize=8)
 fig.suptitle(f'{protocol} | hard N100/M200 | final 1M | original paired test512\nCell percentages use true-class denominator 256; same scale across panels.',fontsize=12)
 fig.savefig(R/(protocol+'_confusion.png'),dpi=160);fig.savefig(R/(protocol+'_confusion.svg'));plt.close(fig)
 lines+=['',f'![{protocol} confusion matrices]({protocol}_confusion.png)','']
lines+=['## 解释边界','',
'DFS State 的9层在这两个种子中整体准确率与合法率均高于同种子12层；6层的种子差异较大。只有两个初始化且深度同时改变参数量/算力，不能据此声称普遍或显著的深度规律。',
'','## 复核与来源','',
'验证文件 validation.json：16×512条缓存答案重新计数、全部图标签BFS复核、全部生成CoT语义重验。summary.json保留逐模型checkpoint及预测缓存路径/SHA256、计数与错误类型；per_query.json.gz保留每题结果及轨迹哈希。原始完整生成仍保留在服务器 eval/predictions_test_last.jsonl。',
'','| 模型 | checkpoint SHA256 | prediction cache SHA256 |','|---|---|---|']
for r in models:lines.append(f'| {r["name"]} | `{r["checkpoint_sha256"]}` | `{r["predictions_sha256"]}` |')
(R/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
for r in models:
 if r['protocol']=='dfs_state':
  m=r['metrics'];print(f'L{r["depth"]}/s{r["seed"]}',*[pct(m[k]) for k in ['accuracy','positive_accuracy','negative_accuracy','cot_legality','positive_cot_legality','negative_cot_legality']],f'{m["TP"]}/{m["TN"]}/{m["FP"]}/{m["FN"]}',pct(m['precision']),pct(m['F1']))
