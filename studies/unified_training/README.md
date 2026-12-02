# DFS 补全训练与统一入口（2026-11-10）

## 当前状态

- 服务器：`yangshuo@114.247.37.120:42306`，8 × A800 80GB。
- 项目：`/mnt/ningxuefei/yangshuo/cot-navigation-unified`。
- 新批次：`dfs_clean_capacity400k_20261110`，64 组已配置、预检并加入后台队列。
- 队列 PID：`1589386`。已核实进程存活，状态为 `waiting_for_existing_queue`。
- 等待现有纠错队列 PID `1499033` 退出，然后等待空闲 GPU，运行性能基准，最后调度训练。
- **目前没有新模型开始训练，也没有已测得的 GPU 提速数字。** 原有训练未中断。

## 为什么同时做简单图

简单图是容量和优化难度的对照：只有困难图失败，不能区分模型无法表达算法、训练尚未收敛和图结构带来的困难。简单/困难图使用同一模型、步数、课程、损失和评测规则，分别训练，并在两类图上交叉测试。

## 训练矩阵

| 维度 | 设置 |
|---|---|
| 监督 | DFS State、DFS Node |
| 训练图类型 | simple、hard（沿用既有数据集） |
| 层数 | 3、6、9、12 |
| 初始化 seed | 0、1、2、3 |
| 总计 | 2 × 2 × 4 × 4 = 64 |
| 更新步数 | 每组 400,000，从头训练 |
| 逻辑 query batch | 64，不因吞吐优化而改变 |
| 模型 | d_model=128、d_ff=512、单头、RoPE、SDPA、bf16 |
| 上下文 | 4096，与既有 1M 深度对照一致 |
| 数据 | 每个训练规模 50,000 query，正负各半；4 个固定随机搜索轨迹变体 |
| 随机性控制 | 所有模型共用数据及 exposure_seed=0，仅初始化 seed 不同 |
| 损失 | 固定 trace lambda=1，沿用干净深度对照；不是纠错实验的长度加权目标 |
| 优化器/学习率 | 沿用既有配置，lr=1e-3 → 1e-4，warmup=100 |

四阶段课程，每阶段 100k：

| 阶段 | N16 | N36 | N64 | N100 |
|---|---:|---:|---:|---:|
| 0–100k | 1 | 0 | 0 | 0 |
| 100–200k | .3 | .7 | 0 | 0 |
| 200–300k | .15 | .15 | .7 | 0 |
| 300–400k | .1 | .1 | .1 | .7 |

旧 1M 实验采用九阶段课程，其 400k checkpoint 不是这轮四阶段 400k 的等价完成结果，因此不能直接复用为本批次结果。400k 是首轮统一预算，不是“保证收敛”的结论；后续仅对末段仍持续改善的设置安排独立续训对照，并明确记录学习率策略。

## 保存与评测

- 每 20k 做 teacher-forced 和自由生成验证；后者才用于分析任务能力。
- 永久保存 100k、200k、300k、400k 阶段 checkpoint；同时保持可恢复的 latest。
- 阶段边界评测固定的 N16/36/64/100 验证面板，包括尚未训练到的规模。
- 400k 最终模型测试 simple/hard × N12/16/24/32/36/48/64/80/100，共 18 个测试集，每个 512 query、正负各 256。
- 输出答案准确率、混淆矩阵相关指标、语义 CoT 合法率、正例合法率、答案与轨迹联合正确率、错误计数和完整生成轨迹。
- 完整轨迹供既有首错位置/类型脚本进一步分析；本次没有改写所有离线首错分类或更新 HTML。
- 本轮四个 seed 只能估计**初始化方差**，不能声称覆盖数据集采样方差。

## 统一训练框架与效率改动

新增实验全部通过 `python -m cot_navigation.cli train --config ...` 调用同一个 `training/trainer.py`，不再为该批次创建 Trainer 子类。

共同能力改为配置开关：

1. 直接读取有身份信息的扁平轨迹缓存；避免启动时展开全量 Python token 列表，渲染缓存限制为 2048 条。
2. 固定损失与实际 CoT 长度加权损失共用更新循环；长度加权与既有纠错实现验证了数值及梯度一致性。恢复时禁止悄悄切换损失策略。
3. 核心训练器直接计算语义合法率，处理阶段边界评测和阶段 checkpoint 保存。
4. 提供模型与 loss 联合编译候选路径，保留原路径作为默认。

历史实验入口及其特殊行为保留兼容，正在运行的纠错实验不迁移。这里统一的是主更新循环与本批次使用的公共能力，并非宣称所有历史实验脚本已经删除。

空闲卡上的性能门控覆盖：L6 State 第1/4阶段、L12 State 第4阶段、L6 Node 第4阶段。每组比较 baseline → fused → baseline repeat，分别 warmup 30、计时 100 更新；检查 loss/梯度误差、相同 token 暴露，并记录峰值显存。只有四种情况均比两次 baseline 中较快的一次提速超过 5%，才对全批次启用联合编译。候选失败或未达阈值则回退；baseline 失败则阻止训练。

**显存占满不是目标。** 逻辑 batch 保持 64，避免把“训练算法改变”混入效率优化；原有 64k token microbatch 和 30% padding 限制保留。GPU 速度提升要以待生成的 `performance_gate.json` 为准。

## 验证与重要限制

- 部署后相关测试 **28 项通过**：训练/恢复、DFS State/Node 扁平缓存、阶段面板、阶段 checkpoint、损失一致性、训练策略及纠错重放。
- 已预检 36 份图类型/规模/协议缓存，核对身份、长度、各 split 正负支持量，并抽检未截断参考轨迹的合法性。这不是全数据逐条语义审计。
- 保留原始源代码快照 `../training_review_20261110.tar.gz`；部署前逐文件对照快照，防止覆盖同时发生的编辑。
- **上下文截断仍是容量分析的混杂因素。** 4096 下 hard N100 State 缓存有 37,414 个 STOP，simple N100 State 有 13,103 个；这是所有 split/变体的计数，不是模型错误数。分析时必须分开报告截断/中断样本，并检查未截断子集。不能把 State 与 Node 的全部差距解释为算法表达能力。完整计数见 `data_ready.json`。
- 尚未进行真实 GPU 上的新增路径训练/性能验证；队列中的性能门控负责这一步。也尚未产出本批次研究结论。

## 代码与产物入口

服务器相对项目根目录：

| 路径 | 用途 |
|---|---|
| `src/cot_navigation/training/trainer.py` | 唯一主训练更新循环、语义评测、阶段面板 |
| `src/cot_navigation/training/length_loss.py` | 实际长度加权目标 |
| `src/cot_navigation/data/flat_cache.py` | 轨迹缓存复用 |
| `src/cot_navigation/config.py` | 公共选项与校验 |
| `src/cot_navigation/experiments/scheduler.py` | 共用 GPU 调度与恢复检查 |
| `studies/unified_training/dfs_400k.py` | 生成配置、数据预检、等待与调度；没有训练循环 |
| `studies/unified_training/benchmark_unified.py` | GPU 性能门控 |
| `tests/test_unified_training.py` | 新增核心回归测试 |
| `configs/generated/dfs_clean_capacity400k_20261110/` | 64 个明确配置 |
| `outputs/dfs_clean_capacity400k_20261110/` | manifest、缓存收据、队列状态、性能结果及模型输出 |

检查状态（服务器项目目录）：

```bash
cat outputs/dfs_clean_capacity400k_20261110/queue_status.json
tail -n 30 outputs/dfs_clean_capacity400k_20261110/queue.log
cat outputs/dfs_clean_capacity400k_20261110/status.json
```

最后一个文件会在训练调度开始后出现；等待阶段使用 `queue_status.json`。若队列进程退出，先查看失败原因；确认原进程已退出后可运行 `python studies/unified_training/dfs_400k.py --launch`，训练器会从已有 checkpoint 恢复。不要在有模型产物后重新执行 `--configure`。
