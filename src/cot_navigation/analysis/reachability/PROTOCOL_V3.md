# 自然行为协议 v3：正负查询、400k 最终模型和错误事件

本版本独立于 v1/v2 的可达正样本入口，不修改历史缓存。当前 cohort 为
`dfs_paired_matched400k_s0123_20261104`：6/9层 × 0/30/60% × seed0–3。
固定最终400k checkpoint及SHA256，保持8192上下文；五种图任务分别统计。
每任务沿用官方终测全部512条查询及顺序（正负各256）。

原终测不保留逐条CoT，因此重新自由生成；GPU0、BF16、贪心、公共编译推理及
缓存解码，不改token、不强制MISTAKE。本批显式指定batch128，可能与原终测batch16有
数值差异，新结果不得冒充原终测轨迹。记录新旧答案差异及数据/源码哈希。
压缩保存一份自然token及紧凑记录事件，不保留激活或logit大文件，可按batch续跑。

## 分层与分母

基本错误单位是错误记录，一条记录可含多种错误类型；多标签类型计数可以超过
错误记录数。首错使用公共token级replay确定最早可观测错误，包括未闭合记录
中已经出现的非法token；正确但尚未闭合的前缀不凭空算遗漏。

每条可核验记录在生成当时划分：

- first：此前从未出现错误，包括干净前缀及首条错误记录。
- after_repaired_history：此前有错误，且都已通过MISTAKE取消并以正确合法记录
  完成重试；没有未取消或待重试的历史错误。
- after_unresolved_history：此前还有未取消或待重试的错误。
- all：以上三类的并集。另记token级首错及未标出的首错数。

“修复后再次出错”只属于第二类；一个干净的新记录并不自动修复先前未取消的
错误记录。该严格定义不等同于最终答案仍然正确，也不把非法动作后的局部状态
当作可验证的全局状态。

每类保留：可评分记录、错误记录、MISTAKE标记、标对、误标、漏标、下一记录
可观察数、立即修复数、首次非取消重试可观察数、该重试修复的标记数、删失数。

- 标记准确率：标对 / 可核验标记。
- 检出率：标对 / 错误记录。
- 立即修复率：标对后紧接下一条正确、合法且未取消的记录 / 全部标对。
- 连续重试修复率：首次非取消记录正确且合法所修复的标记 / 全部标对。
  连续多个标记可以由一次重试修复，另报成功重试块数，避免误当成独立事件。
- 同时报告对后续可观察样本计算的修复率；无后续记录为删失，不当作已观察失败。
- 整条CoT修复：轨迹出现过错误，但最终完整有效，另报其中最终答案也正确的数量。

MISTAKE原始token频率包括全部轨迹；只在完整、动作字段恰为MISTAKE、非法
动作删失之前的记录判定真/误标。其余标记列为不可核验，不算误标。
首错位置同时保留CoT token、打印记录号、实际搜索步号与归一化位置；无错误
和截断分开列出，不把无首错查询当作末尾才出错。

## 汇总和输出

保留逐模型、逐图、正类/负类/合并结果及完整支持数；四seed为主结果，统一
排除seed2的三seed为敏感性分析。零分母为N/A。最终导航答案另报项目规定的
混淆矩阵、Precision/Recall/F1、特异度、平衡准确率、覆盖率和全样本准确率。
不得把错误记录总数称作非法动作后整条轨迹的全部错误。

入口：`studies/correction_behavior/run_natural_mixed.py`，本批必须传入：
`--batch 128 --output outputs/analysis/correction_behavior/paired_matched_mixed_b128_20261105`。
默认batch32的试采目录已停止，只保留审计，不混入正式128批次。
CPU汇总与绘图：`studies/correction_behavior/report_natural_mixed.py`。
结果：`outputs/analysis/correction_behavior/paired_matched_mixed_b128_20261105/`。

## 在新框架中核验冻结实验

在工作区恢复后，先比对冻结的模型、五种图任务、查询顺序、标签和生成参数。以下命令在新输出目录生成候选版的计划。

```bash
cot-nav --workspace /path/to/runtime analysis study natural_mixed \
  --cohort studies/correction_all_positions_grid/cohorts/dfs_paired_matched400k_s0123_20261104.json \
  --reference-plan outputs/analysis/correction_behavior/paired_matched_mixed_b128_20261105/plan.json \
  --output /path/to/new-plan --batch 128 --prepare-only
```

有些已完成的运行只保留了周期断点。若保留的 step_00400000.pt 能重建冻结计划指定的 latest.pt，程序会把逐字节校验通过的副本写入新输出目录的 verified-weights。原始运行目录仍可单独核对。恢复后的候选版计划记录当前实现的源文件哈希。在相同计划中接续时会重新核查缓存的模型、任务、生成来源、逐题顺序及标签。

复核已发布的自然轨迹只需要 CPU。对下列两个目录可以分别执行这条命令。把最后一个参数换成对应的目录即可。

```bash
cot-nav --workspace /path/to/runtime analysis study audit_natural_mixed \
  outputs/analysis/correction_behavior/paired_matched_mixed_b128_20261105
```

paired_matched_mixed_b128_20261105 包含 24 个模型、120 组模型与任务。l9_donor_400k_first_errors_20261110 包含 15 个模型、75 组模型与任务。复核程序从冻结数据重建每条查询的图与标签，重放保存的 token，比较整份错误事件记录、分层汇总和最终答案统计。两个实验的每组任务均有 256 条可达和 256 条不可达查询。

配对实验的报告入口为 `analysis study report_natural_mixed --output /path/to/report`。要在副本中重绘，将原 summary.json、results 和 plot_font.ttc 保存在该目录，工作区提供各模型的官方逐题终测。报告优先采用显式 COT_PLOT_FONT，其次使用归档内的字体。
