# 同次完整生成中的首错 logit 与导航结果

有效旧批次6层200k，普通/30%纠错 × 初始化seed0–3。模型清单复用已有legacy manifest，
只取模型身份；没有改写旧manifest的正样本分析口径或缓存。

本轮普通N100，官方512条测试查询/模型，可达/不可达各256。冻结模型，GPU0，
BF16、batch128、固定cache行、完整贪心生成。复用公共checkpoint adapter、生成器、
DFS replay和合法下一token oracle，不训练模型或探针，不编辑任何生成token。

`CapturedDecode`只观察生成器实际使用的logit向量。prefill按各prompt长度选末位置，
之后每次decode对应一个生成时刻；为保持行身份，关闭finished-row compaction。
每批只保留临时GPU logit向量，事后抽取首错及前1/4/16位置，断言argmax与生成token完全一致。
没有完整前缀重算误差。落盘只含压缩轨迹、少量分数、top10及紧凑语义统计，不保留activation。

分析包括：

- 正负分别及合并的最终回答混淆矩阵/分类指标、完整CoT合法率、种子差异。
- 同query/seed的回答与CoT转变，以及避免首错/新增首错/两者都出错的精确净变化。
- 首错发生率与错误条件下表现的对称算术分解；不称作因果中介效应。
- 合法集合总概率与最强单token概率分别分箱；报告支持数。
- 控制模型组、seed、标签、错误类型、位置区间，额外按合法集合大小分层。
- 两者都出错的同类型、近位置、同合法集合及完全相同前缀子集。
- 原模型错误中，另一模型是否避免首错与原有正确候选强度的关系。
- 局部修复与整条合法的区别、STOP中断、动作执行与字段打印问题。
- query×seed交叉重采样区间、明确选择规则的具体案例。

STOP中断包含模型主动STOP及预算触发STOP；本批原始紧凑记录未区分forced_stop，
不能把所有中断归因于预算耗尽。部分小分层没有共同支持时留空。
图形仅保留两张关键结果图。完整数据与checkpoint哈希记录在identity/plan。

```bash
.venv/bin/python studies/correction_mechanisms/full_logit_outcomes.py
OPENBLAS_NUM_THREADS=2 .venv/bin/python studies/correction_mechanisms/full_logit_report.py
# 有中文字体的机器，仅渲染已完成汇总：
python studies/correction_mechanisms/full_logit_report.py --plot-only
```

输出：`outputs/analysis/error_logit_margin/legacy6_full_exact_b128_20261104/`。
原batch32未完成试运行在`legacy6_full_exact_20261104`，已标记停止，完全排除在结果之外。

本轮仍局限普通N100和4个种子。分析自身首错会遗漏被避免的错误位置；
不能根据剩余错误的分数关系，排除更早合法前缀处的logit margin改善机制。
