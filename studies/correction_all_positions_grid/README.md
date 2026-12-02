# DFS：全位置错误池的层数／混合比例实验

12个从头训练任务：6/9层 × 0%/30%/60%错误轨迹 × 初始化种子0/1。
仅DFS state。所有任务使用相同数据曝光种子0与错误采样种子0，只改变初始化。
同层、同初始化的三种比例初始参数哈希一致。0%组为纯干净轨迹，保留相同MISTAKE词表。

使用data/natural_correction/all_positions_v2_20261102中已完成的六个DFS池，
拒绝旧4位置池。准备时核验v2身份、全位置采样标记、文件hash、train隔离、全部训练
事件的原样错误token与正确修复、4K长度；独立验证/测试缓存也在启动前读取检查。
错误池按当前图规模和原查询label采样；natural_complex_share保持0.5。

采用逐阶段token预算匹配，60%组200k步为基准；0%组262370步、30%组226929步。
阶段步数分别为0%：[62641,65127,67722,66880]；30%：[55611,56570,57527,57221]；
60%：[50000,50000,50000,50000]。各阶段预计非padding完整序列token相近，总计约101.61亿。
计入图/查询/CoT/答案/EOS，不计padding和验证。实际采样会有少量波动；不是等FLOPs设计。
四阶段数据权重不变：N16；70%N36+前三档各10%；70%N64+前四档各7.5%；
70%N100+前五档各6%。学习率按每组自己的总步数衰减，阶段边界采用各自累计步数。

其余继承原复现实验resolved_config：d128、1头、FFN512、RoPE4K、有效batch64、
BF16、SDPA、torch.compile、缓存数据、长度分桶与token预算microbatch。
所有CoT错误与修复token参与loss；每样本lambda=clip(CoT长度/128,1,16)，
总任务loss为2*(answerCE+lambda*meanCoTCE)/(1+lambda)。每20k步验证、每10k步保存。
不使用RL。禁用W&B，保留本地metrics、checkpoint和最终评估。主终点各组最终checkpoint。

复用原correction_reproduction/worker.py和公共scheduler，不另建训练器。
公共调度器只使用空闲GPU，繁忙卡不抢占，余下任务自动排队。

```bash
.venv/bin/python studies/correction_all_positions_grid/run.py --wait
.venv/bin/python studies/correction_all_positions_grid/run.py --launch --background --wait
```

恢复用相同参数加--resume。新计划源码、配置或池hash变更会拒绝直接launch。
输出outputs/correction_all_positions_v2/launches/dfs_all_positions_tokenmatched_20261102。
之前的等步数批次已由用户停止并加保护，不恢复、不纳入正式比较。
prepared.json记录CPU审计和初始化哈希，status.json记录当前GPU分配和待运行任务。

## 2026-11-03：统一400k步的新批次

使用独立run名dfs_all_positions_equal400k_20261103，从头训练同一12条件矩阵。
传入--uniform-steps 400000覆盖token匹配预算，四阶段边界为100k/200k/300k/400k；
图规模混合权重、损失、学习率上限/下限、batch、曝光/错误种子和W&B禁用等保持不变。
学习率按照400k总步数衰减；不从上一批checkpoint继续，也不覆盖历史结果。

```bash
.venv/bin/python studies/correction_all_positions_grid/run.py --run-name dfs_all_positions_equal400k_20261103 --uniform-steps 400000 --wait
.venv/bin/python studies/correction_all_positions_grid/run.py --run-name dfs_all_positions_equal400k_20261103 --uniform-steps 400000 --launch --background --wait
```

新增初始化种子使用 `--model-seeds 2 3`，保持曝光/错误采样种子为0。
使用独立run名 `dfs_all_positions_equal400k_s23_20261103`，准备和启动均传入相同参数。
`--after-run outputs/correction_all_positions_v2/launches/dfs_all_positions_equal400k_20261103`
让前序批次优先派发完全部待运行任务，再由公共调度器在空闲卡上接续运行。
后台启动方式仍为 `--launch --background --wait`，排队状态见 `queue_dependency.json`。

## 2026-11-04：自然错误池与共同matched-clean曝光

旧的两批equal400k结果已按用户要求删除。新批次
`dfs_paired_matched400k_s0123_20261104`：6/9层 × 实际插错0/30/60% × 初始化seed0/1/2/3，全部400k步。

三组共享每十次曝光中的六次自然错误池查询/轨迹和四次普通查询/轨迹。
0%全部返回正确轨迹；30%在其中三次插入自然错误；60%在六次全部插入自然错误。
由此0%同时是两组的matched_clean，查询、变体、标签和图规模曝光相同。
没有人工错误，不因找不到错误而降低实际插错比例。
错误采样和曝光seed固定0；初始化独立；相同初始化的三个比例权重哈希一致。

保留原损失长度权重1→16、batch64、课程四阶段各100k、W&B关闭。
模型上下文上限8192，复用4096上限的原始干净轨迹；按实际长度分桶，不统一padding到8192。
最终五种图任务均评估完整预定义512条测试样本（可达/不可达各256），不筛正样本。
报告最终答案时遵循项目AGENTS.md中的混淆矩阵、无效答案及分母约定。

```bash
.venv/bin/python studies/correction_all_positions_grid/run.py --run-name dfs_paired_matched400k_s0123_20261104 --pool-policy paired_matched --uniform-steps 400000 --model-seeds 0 1 2 3 --wait
.venv/bin/python studies/correction_all_positions_grid/run.py --run-name dfs_paired_matched400k_s0123_20261104 --pool-policy paired_matched --uniform-steps 400000 --model-seeds 0 1 2 3 --launch --background --wait
```

输出`outputs/correction_paired_natural/launches/`；prepared收据包含六规模真实Trainer._training_task的CPU审计：
各比例每1000次曝光均为600错误池样本，实际插错数为0/300/600，移除插入记录后逐token匹配。
训练日志记录`matched_pool_batch_fraction`和实际`mistake_batch_fraction`。
单步比例随十次曝光的分组边界波动，日志只记录当前batch；每连续十次曝光及完整预算严格满足60%池比例和0/30/60%插错率，不能把稀疏日志中的batch比例均值当作全程比例。

## 2026-11-05：12层优先、4层随后

批次`dfs_paired_matched_l12l4_400k_s0123_20261105`，沿用上一批全部设置，包含seed2。
使用`--layers 12 4`指定模型深度与队列优先级，12层的12个任务全部排在4层之前。
每深度包含0/30/60%三种实际插错比例、seed0/1/2/3，共24个任务；400k步、四阶段各100k。

```bash
.venv/bin/python studies/correction_all_positions_grid/run.py --run-name dfs_paired_matched_l12l4_400k_s0123_20261105 --pool-policy paired_matched --uniform-steps 400000 --model-seeds 0 1 2 3 --layers 12 4 --wait
.venv/bin/python studies/correction_all_positions_grid/run.py --run-name dfs_paired_matched_l12l4_400k_s0123_20261105 --pool-policy paired_matched --uniform-steps 400000 --model-seeds 0 1 2 3 --layers 12 4 --launch --background --wait
```

已逐配置与相应的9层/6层配置核对，差异仅为层数、输出路径和tracking标识。

## 2026-11-06：前三阶段、错误数量与监督消融

`dfs_paired_loss3stage_210k_s013_20261106`：4/6/9层 × 四组 × 初始化seed0/1/3，共36个任务。
从头训练210k步，阶段结束70k/140k/210k。完全复用原课程前三行权重：
N16；70% N36＋各10% N16/N24/N32；70% N64＋各7.5% N16/N24/N32/N36。
N100的训练权重始终为0；仍加载已有缓存，以复用统一的五图最终评估入口。
最终N32/N64是已见尺度，普通/窄深/困难N100为未训练尺度评估，不混称域内结果。
学习率沿用warmup/cosine及上下限，cosine总跨度对应新210k预算。

| 组 | 实际插错轨迹比例 | 每条插错轨迹事件数 | 错误候选token loss |
|---|---:|---|---|
| p0 | 0% | 0 | 无错误token |
| p30_single_full | 30% | 最多1个 | 计算 |
| p30_all_full | 30% | 池中全部可容纳事件 | 计算 |
| p30_all_masked | 30% | 同all_full | 屏蔽 |

全部组沿用60%自然错误池查询/变体＋40%普通查询/变体曝光，0%为matched_clean。
三个30%组的插错曝光位置也相同。single组按曝光序号确定性选取不同自然错误位置，
不消耗坐标采样RNG；恢复训练只需已有checkpoint中的completed和采样器状态。
all_full与all_masked逐token输入相同。屏蔽插入的错误候选字段及其结束分隔符，
避免遗漏/空列表错误仍被监督为过早结束列表；MISTAKE、修复记录和后续轨迹仍监督。
整条CoT的长度权重仍按实际位置数计算，包含被屏蔽的输入token，避免顺带改变lambda。
池本身不重建，不写重复轨迹，不在线搜索或推理；沿用64k微批次token预算、BF16、compile与融合loss。
W&B关闭。每20k验证，最终保留标准混合正负512条/图测试。

```bash
.venv/bin/python studies/correction_all_positions_grid/run.py \
  --run-name dfs_paired_loss3stage_210k_s013_20261106 \
  --pool-policy paired_matched --supervision-ablation \
  --uniform-steps 210000 --curriculum-stages 3 \
  --layers 4 6 9 --model-seeds 0 1 3 --gpus 0 1 2 3 4 5 6 7 \
  --share-gpus 0 --wait
# 首次准备后，用完全相同参数加 --launch --background 启动。
```

显式的 `--share-gpus 0` 允许与分析共用0卡，要求至少20GB空闲，
本批内部仍每卡最多一个训练任务；其他卡仍默认要求无计算进程。
不要在已运行的同名批次重复launch。失败续跑使用同参数加 `--launch --background --resume`。
准备收据记录每规模1000次真实Trainer采样的曝光、插错事件数和mask审计，
cohort manifest注册到标准后续行为流程。历史日志估计与假设保存在批次的 `runtime_estimate.json`。

## 追加N100阶段：210k → 280k

批次 `dfs_paired_loss4stage_continue280k_s013_20261106` 恢复上轮全部36个210k最终checkpoint，
在新目录追加70k步。四个课程边界70k/140k/210k/280k，原前三阶段完全不变；
新阶段70% N100/M150、N16/N24/N32/N36/N64各6%。四组监督、matched曝光和种子不变。
恢复权重、AdamW状态、各采样器和全部RNG，保留原210k余弦衰减跨度，因此续训LR恒为已到达的1e-4。
这不等同于从头使用280k余弦计划；对比时须保留此区别。
原210k结果不覆盖，新结果按相同混合正负五图评估，N100普通图此后属于已训练尺度。

```bash
.venv/bin/python studies/correction_all_positions_grid/run.py \
  --run-name dfs_paired_loss4stage_continue280k_s013_20261106 \
  --pool-policy paired_matched --supervision-ablation \
  --uniform-steps 280000 --curriculum-stages 4 \
  --layers 4 6 9 --model-seeds 0 1 3 --share-gpus 0 \
  --continue-from-run outputs/correction_paired_natural/launches/dfs_paired_loss3stage_210k_s013_20261106 \
  --wait
# 首次准备后加 --launch --background；已启动批次不要重复launch。
```

续训准备审计原/新配置仅改变训练跨度、追加课程和输出/跟踪说明，逐个验证来源checkpoint的步数、
优化器/采样器调度状态和SHA256。共享Trainer仅允许在旧max_steps之后追加课程，
不允许修改过去阶段的边界或权重。共享调度器等待父批次全部训练及测试完成后再启动，
续训若中断用新目录自己的latest继续，而非重读210k来源。

## 2026-11-07：不标记错误、当前动作保持正确、后续回溯恢复

`dfs_implicit_revisit400k_s0123_20261107`：4/6/9层 × matched_clean/30% implicit × seed0/1/2/3，
共24个从头训练任务，四阶段各100k步。沿用模型、优化器、长度loss和评估设置，W&B关闭。
生成目标中没有MISTAKE，也不重复插入整条错误/修复记录；词表仍与对照相同，保留既有ID。

复用自然错误池，离线过滤而不人工补齐：

- 只改候选字段；原PUSH首选必须仍为候选首项且只出现一次，栈、visited和所有动作不改。
- 该节点必须在完整参考前缀内真实回溯重访，前一动作必须POP。
- 遗漏的所有候选在下次重访仍未访问，并在正确字段重新出现；新增错误节点在正确字段消失。
- 同一当前节点只污染一条记录，后续重访不再污染；不同节点可分别含自然错误。
- 所有错误token计算loss。训练时只查预载索引并替换span，不解析轨迹、不搜索图、不做模型推理。

简化例（图中A后继为B/C/D，B为叶节点；实际训练使用原自然预测）：

```text
A   | A   | B X | <PUSH> B ;
A B | A B |     | <POP> ;
A   | A B | C D | <PUSH> C ;
```

第一条虽然候选错误，PUSH B仍正确。第三条直接用恢复的正确候选，没有MISTAKE或显式重写。
matched_clean只将第一条候选改回B/C/D，其余动作、查询、轨迹变体均一致。
双方仍共享60%筛选池/40%普通曝光，纠错组实际30%插错，对照0%。

自然过滤后的各规模eligible变体：N16=781、N24=2397、N32=3741、N36=3575、N64=8609、N100=18094，
合计37197条、41041个事件。小图池覆盖窄是明确限制，不宣称覆盖全部普通轨迹。
准备逐条审计所有eligible轨迹的动作/状态保持、回溯恢复、答案/前缀保持和零marker，
另以真实Trainer每规模1000次采样审计matched曝光、实际0/30%和移除字段改动后逐token一致。

```bash
.venv/bin/python studies/correction_all_positions_grid/run.py \
  --run-name dfs_implicit_revisit400k_s0123_20261107 \
  --pool-policy paired_matched --implicit-revisit --uniform-steps 400000 \
  --layers 4 6 9 --model-seeds 0 1 2 3 --share-gpus 0 --wait
# 默认并行准备/复用六份CPU缓存并审计；同参数加 --launch --background 启动。
```

标准最终分类和canonical CoT合法性口径保持不变。现有semantic.repair_rate只统计显式MISTAKE修复，
不能用来评价本组隐式恢复；后续行为研究需在版本化协议中增加同节点回访的字段恢复指标。
自然错误池的来源、哈希、筛选规则和样例保存在新池header，原显式错误池未覆盖。
