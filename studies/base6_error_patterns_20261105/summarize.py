"""Keep native first errors, valid-reference mistakes and dirty suffixes separate."""
import json,gzip,collections,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;ROOT=R.parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
 events=json.load(gzip.open(R/'clean_events.json.gz','rt'));diags=json.load(gzip.open(R/'diagnostics.json.gz','rt'));audits=read(R/'audits.json');suffix=read(R/'suffix_audits.json');prop=read(R/'propagation_audits.json');checks=read(R/'math_checks.json');plan=read(R/'plan.json');summary=[]
 types=['candidate_non_successor','candidate_outside_graph','candidate_duplicate','candidate_missing_early_stop','candidate_visited_leak','stack_wrong_node','stack_missing_early_stop','stack_skip_or_reorder','stack_repeat','visited_wrong_node','action','push_argument_binding','record_boundary']
 for typ in types:
  rr=[d for d in diags if d['error_type']==typ or typ=='action' and d['stage']=='action'];modes={m:[d for d in rr if d['mode']==m] for m in ['native','reference']};paired=[d for d in rr if d['control']];routes=[]
  for name in sorted(set(k for d in paired for k in d['routes'])):
   pp=[d for d in paired if name in d['control']['routes']]
   if pp:routes.append(dict(route=name,n=len(pp),error_median=np.median([d['routes'][name] for d in pp],axis=0).tolist(),control_median=np.median([d['control']['routes'][name] for d in pp],axis=0).tolist(),paired_difference_median=np.median([np.array(d['routes'][name])-np.array(d['control']['routes'][name]) for d in pp],axis=0).tolist()))
  summary.append(dict(type=typ,native=len(modes['native']),reference=len(modes['reference']),native_queries=len({d['index'] for d in modes['native']}),reference_queries=len({d['index'] for d in modes['reference']}),remaining=dict(collections.Counter(d['remaining'] for d in rr)),phase=dict(collections.Counter(d['phase'] for d in rr)),sub=dict(collections.Counter(d['sub'] for d in rr)),q_median=float(np.median([d['q'] for d in rr])) if rr else None,paired_controls=len(paired),routes=routes))
 position=[];rates=[]
 for mode in ['native','reference']:
  for stage in ['stack','visited','candidates','action','argument','semicolon']:
   for lab in [-1,0,1]:
    pool=[e for e in events if e['mode']==mode and e['stage']==stage and (lab==-1 or e['label']==lab)]
    rates.append(dict(mode=mode,stage=stage,label=lab,n=len(pool),errors=sum(not e['legal'] for e in pool),queries_with_error=len({e['index'] for e in pool if not e['legal']})))
    for lo,hi in [(0,1024),(1025,2048),(2049,3072),(3073,4096)]:
     rr=[e for e in pool if lo<=e['q']<=hi]
     position.append(dict(mode=mode,stage=stage,label=lab,lo=lo,hi=hi,n=len(rr),errors=sum(not e['legal'] for e in rr),queries_with_error=len({e['index'] for e in rr if not e['legal']})))
 suffixstats=[]
 for typ in sorted({e['type'] for s in suffix for e in s['events']}):
  rr=[(s['index'],e) for s in suffix for e in s['events'] if e['type']==typ];assert all(e['contains_or_after_first'] for _,e in rr);suffixstats.append(dict(type=typ,records=len(rr),queries=len({ix for ix,_ in rr}),records_in_or_after_first=len(rr),records_after_first=sum(e['after_first'] for _,e in rr)))
 pp=[e for p in prop for e in p['events']];badpush=[e for e in pp if e['invalid_previous_push']];duplicates=[e for e in pp if e['visited_duplicate']];propstats=dict(invalid_push_transitions=len(badpush),invalid_push_both_fields_faithful=sum(e['both_faithful'] for e in badpush),visited_duplicate_records=len(duplicates),new_duplicate_from_repeated_push=sum(e['new_duplicate_from_repeated_push'] for e in duplicates),carried_duplicate_faithfully=sum(e['carried_duplicate_faithfully'] for e in duplicates),all_duplicate_after_first=all(e['after_first'] for e in duplicates))
 assert propstats['all_duplicate_after_first'];assert read(R/'COMPLETE.json')['native_forward_mismatch_events']==0;assert len(checks)==6 and max(c['max_attention_error'] for c in checks)<1e-5
 # Matching assertions prevent action/degree changes masquerading as routing differences.
 for d in diags:
  c=d['control']
  if c:
   assert all(d[k]==c[k] for k in ['index','mode','stage','sub','phase','remaining']);assert abs(d['depth']-c['depth'])<=1 and abs(d['progress']-c['progress'])<=1
   if d['stage']=='candidates':assert d['degree']==c['degree']
  if d['error_type']=='candidate_visited_leak':assert d['prediction_in_visited'] and d['prediction_is_outgoing']
  if d['error_type']=='candidate_duplicate':assert d['prediction'] in d['emitted_candidates']
  if d['error_type']=='candidate_missing_early_stop':assert d['remaining']>0
 native_errors=[a for a in audits if a['mode']=='native' and a['first_error']];old=read(ROOT/'base6_natural_errors_20261105/plan.json')['indices'];overlap=sorted(set(old)&{j['index'] for j in plan['jobs']});binding=read(ROOT/'base6_field_control_20261102/binding.json');assert binding['sha256']==plan['sha256']
 skip=[d for d in diags if d['error_type']=='stack_skip_or_reorder'];assert len(skip)==4 and all(d['sub']=='PUSH' and d['prediction']==d['expected_stack'][-1] for d in skip)
 result=dict(queries=128,label_queries={str(l):sum(j['label']==l for j in plan['jobs']) for l in [0,1]},stack_skip_all_early_append=True,native_first_errors=len(native_errors),native_without_observed_CoT_error=128-len(native_errors),types=summary,rates=rates,positions=position,suffix=suffixstats,propagation=propstats,old_panel_overlap=overlap,field_control_binding=binding,validation=dict(passed=True,native_logits_all_match=True,sparse_layers_checked=6,max_attention_error=max(c['max_attention_error'] for c in checks),max_math_logits_error=max(c['max_logits_error'] for c in checks),reference_prefixes_valid=True,source_contexts_past_only=read(R/'context_validation.json')['passed'],strict_control_matching=True,all_suffix_defects_after_or_containing_first=True),scope='CoT only; reference mistakes never fed back; dirty suffix observations are not independent natural first errors')
 (R/'summary.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf-8')
 data=dict(summary=result,examples=diags,token_names=read(R/'token_names.json'))
 (R/'explorer_data.json').write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf-8')
 lines=['# 原六层185k：候选重复、遗漏与其他字段错误','',
 '结论：存在多类错误，不能统一归给多边混合。自然首错仍以非后继节点为主；重复要区分未列完时重读与本应结束后继续输出；遗漏是继续/停止判定错误；长CoT还存在栈和visited历史读取的独立单步错误。许多自然后续字段异常是在继承更早的非法PUSH。','',
 '## 三种证据严格分开','',
 '- 原模型SHA256 `'+plan['sha256']+'`，step185000，原始六层base。N100 test按索引等距预选正负各64条，共128条。没有按错误类型挑query；与此前12条自然面板重叠索引为 '+str(overlap)+'。',
 '- 自然生成：fp32 greedy，无修正、无强制STOP、无受限答案选择。到完整FOUND/EXHAUST记录停止，最终答案不在研究范围。只将第一处语义偏离作为自然首错；首错以前的所有预测与单条完整前向argmax一致。',
 '- 合法参考前缀：同128条query、各一条真实缓存随机搜索变体，按原4096上下文截断，在每个合法gold前缀上取模型argmax，任一合法剩余候选均算对。错误预测不喂回，因此这些不是128条自然轨迹实际产生的错误。共129492个字段/动作/参数/分号预测。',
 '- 后续错误：单独核对自然完整记录相对于其显示状态和上一显示动作的局部一致性。首错后的记录不能当成新的独立错误起因，也不能把每个重复记录当成独立样本。','',
 '## 类型计数','',
 '| 类型 | 自然首错数 /128query | 合法参考前缀单步错误数 | 参考中涉及query |','|---|---:|---:|---:|']
 for s in summary:lines.append(f'| {s["type"]} | {s["native"]} | {s["reference"]} | {s["reference_queries"]} |')
 lines+=['','128条中74条出现CoT首错：71个非后继（含47个图外节点）、1个候选重复、1个真实后继的visited泄漏、1个提前结束候选。另54条在观测到的CoT范围内无语义偏离；这不是最终答案准确率。','',
 '## 候选重复：两种现象','',
 '- 自然首错1处，参考前缀4处。参考4处中3处本来应输出 `|`，因此首先是列表结束失败；只有1处是在仍有合法候选时重复已输出项。自然重复也发生在仍有2个候选时。',
 '- 自然例query50733/q925：输入N65后再次输出N65，剩余合法候选N61/N69。L3仍有85.5%读当前visited结束符，L5仍读出边载体；没有明显字段身份丢失。',
 '- 参考例query50998/q3908：应继续N14却再次N17。L5对历史同节点PUSH的动作/参数对仍有约95.8%质量，说明检索到既有候选载体并不足以保证去掉已输出项。游标/抑制与当前输入残差是候选解释，尚未做针对这一自然错误的因果定位。','',
 '## 候选遗漏：错误的空集/结束决定','',
 '- 自然首错1处、参考前缀35处；合计36处中26处只剩1个合法候选。不是只在三候选以上发生。',
 '- query50700/q2123：仍应输出N86却输出 `|`。它不是生成一个无关节点，而是过早结束字段；此后的POP若与显示的空候选一致，不应再称作独立action错误。',
 '- 严格同query、同phase/sub、同剩余数/出度、深度和字段进度差≤1的匹配，仅13/36处有对照。L3读visited结束符的中位质量约49.9%对48.5%；L5剩余合法边约15.6%对16.9%。当前看不到统一的attention路线崩塌。可能错在寄存内容、停止判断或后续读出，不能仅由attention权重判定是哪层出错。','',
 '## visited泄漏与字段出错不同','',
 '- 这里只把“输出一个真实后继且它已在visited中”归为泄漏。恰好落在visited中的非后继，仍归为非后继混淆，避免误认成过滤失败。自然1处、参考24处；合计25处中18处原本应输出 `|`。',
 '- visited字段本身：自然合法前缀没有独立首错；参考前缀4处，来自2个query，全部q≥3795。不是visited重复，而是应该复制一个历史节点却输出另一个节点。',
 '- query50894两处都在输入N34后，应N31却输出V106；L5混读多个字面同为N07的历史记录首位置。四处错误对已定义正确successor-root路线的质量中位约22.7%，匹配正确位置约45.6%。这是历史串接/载体选择错误的迹象，仅4处/2query，不能当作统一规律或因果证明。','',
 '## stack：主要是续写和长上下文','',
 '- 参考前缀21处：12个错误节点、4个提前结束、4个跳位/重排、1个应停却重复；无初始化错误。自然CoT首错未出现stack类。',
 '- 4个跳位全部在PUSH之后，旧栈还没复制完就提前输出了本应最后追加的新节点。这是明确的提前追加行为；L5当前栈位置质量中位4.4%对匹配位置26.6%，L1上一PUSH参数仍约97.3%对97.9%。只能说追加/复制协调可能失配，尚未因果证明是哪一组件。',
 '- 合法参考前缀的stack错误随位置增加：q≤1024为1/13654，1025–2048为3/9240，2049–3072为5/3499，3073–4096为12/1504。不同位置的query/深度不相同，这是观察性分层，不能单独断定位置是原因。',
 '- 错误节点处L1对上一PUSH参数的中位读取约97.2%，严格匹配正确位置约97.0%；因此不能说L1不再识别PUSH。更像后续历史游标/内容组合失配的候选解释。4个提前结束处L6当前栈质量中位88.0%，对照48.7%；样本少，可能涉及结束判断，但尚无本轮错误专属干预。','',
 '## 下游传播不能误当字段独立失灵','',
 f'- 完成记录中有{propstats["invalid_push_transitions"]}次前一个PUSH不合法（非边或已访问），其中{propstats["invalid_push_both_fields_faithful"]}次后续stack和visited都严格按这个错误PUSH更新。字段自身的更新路线可以是正常的，而搜索状态整体已错。',
 f'- {propstats["visited_duplicate_records"]}个重复visited记录涉及33条query，全部在首错之后；其中{propstats["carried_duplicate_faithfully"]}条是忠实携带之前已有重复，另{propstats["new_duplicate_from_repeated_push"]}次是对已访问节点再次PUSH后按追加规则引入重复。这些是相关的记录次数，不是1066个独立首错。',
 '- 对候选遗漏，后续action通常仍符合显示的候选字段；本批合法前缀action、PUSH参数与分号预测均未观察到独立错误。不能给它们编造自然出错attention规律。','',
 '## 与已有因果定位的关系','',
 '同checkpoint此前18条query的字段交换/消融研究表明：visited继续/停止对L5 attention敏感，非空候选结束对L3 attention敏感，深栈边界对L6 attention敏感。这是正常停止/继续表示的因果依赖；不是这些自然错误发生在哪一层的直接证据。本轮只做了错误类型审计和严格匹配的attention观察，不把路线变化当成因果归因。匹配合法位置可以来自同query更晚的gold前缀，仅作离线比较，不是错误接收行能读入的未来来源。','',
 '## 验证','',json.dumps(result['validation'],ensure_ascii=False,indent=2),'',
 '原始自然生成与合法gold前缀分别保存；所有分类、匹配与局部传播规则可复现。完整attention仅计算了所需行，六层权重与数学完整attention参考比对一致。统计不包含最终YES/NO分类。','']
 (R/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps(dict(native=result['native_first_errors'],types=[{k:s[k] for k in ['type','native','reference','paired_controls']} for s in summary],propagation=propstats,validation=result['validation']),indent=2))
if __name__=='__main__':main()
