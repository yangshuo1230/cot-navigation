# 训练吞吐优化

## 2026-11-06：matched 自然错误池复测

基于 `dfs_paired_matched_l12l4_400k_s0123_20261105/l12_p30_s0.yaml`，
在 GPU0 使用公共 Trainer 复放第四阶段的实际采样、matched 曝光和长度加权 loss。
短基准将模型深度设为6；每项预热20步、测100步，分五个区段同步计时。
相同初始权重与随机状态，测量阶段各项均消费9,577,883个真实token。
临时模型只在内存中，不创建训练记录、checkpoint或W&B run。

| 执行配置 | 稳态区段中位数 ms/update | 结论 |
|---|---:|---|
| 64k tokens / 30% padding（当前默认） | 75.4 | 保留 |
| 128k / 30% | 78.3 | 没有提速 |
| 64k / 45% | 76.1 | 没有稳定提速 |
| 128k / 45% | 80.3 | 没有提速 |

128k两项均在测量期间遇到一次额外编译，均值分别263/289ms，不能当作稳态耗时。
上述中位数是五个连续20步区段的中位数，避免将这次编译误报为持续训练性能。
另两次独立默认配置复测约76–77ms/update，说明1ms左右差异不足以认定收益。

实际12层完整训练日志中，第一至第四阶段平均 update_time 约
36.8/49.2/82.3/125.4ms，数据采样/渲染部分约2.8/3.6/4.3/5.3ms。
四阶段各100k步约8.16小时；训练中验证累计约8.5分钟，最终生成测试约23分钟。
这里 data_time 不包含后续 collation、pinning 和 H2D，不能把其余耗时全部叫作GPU计算。
后期图规模和序列变长是主要耗时来源；只降低验证频率收益有限。

Profiler确认训练已经使用Flash Attention。LayerNorm反向、矩阵乘法、RoPE反向
和大量小kernel启动仍有开销。`reduce-overhead` 在动态序列形状下出现超过51个
CUDA Graph形状录制，预热开销过大，已停止探索，没有启用为默认配置。
cuDNN替代后端也未在限定探索时间内完成预热，未取得可用稳态测量。
这些结果不证明静态分桶后的CUDA Graph无效，但不能据此承诺加速。

额外比较把编译器融合的LayerNorm替换为opaque原生ATen forward/backward：
同轮默认76.90ms/update、替换后82.09ms/update（慢6.7%），显存峰值2.087/2.105GiB。
CPU FP32/FP64单算子的值与输入/参数梯度逐值相同，GPU完整训练路径可执行；
由于性能回退，没有进一步将其纳入生产，也没有宣称GPU数值等价性已完整验证。
该实现仅在 `studies/correction_all_positions_grid/native_norm_experiment.py` 中作为实验对照，
普通训练不会导入它。紧凑结果为 `l6_native_norm.json`。

后续若继续优化，应优先验证有限长度分桶配合CUDA Graph、融合RoPE/归一化等路径。
必须计入新增padding和编译/录制时间，并验证loss与梯度；目前没有测得这些进一步方案的收益。

可复测（先确认GPU0空闲；外部timeout限制整个实验，包括数据预载和编译）：

```bash
CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM --kill-after=10s 600s \
  .venv/bin/python studies/correction_all_positions_grid/benchmark_training.py \
  --config configs/generated/correction_paired_natural/dfs_paired_matched_l12l4_400k_s0123_20261105/l12_p30_s0.yaml \
  --layers 6 --stage 4 --warmup 20 --steps 100 \
  --variants baseline large_micro padding45 large_padding45 \
  --report outputs/performance/matched_training_20261106/recheck.json
```

原始紧凑数据：`outputs/performance/matched_training_20261106/l6_stage4.json`。
本轮保持生产训练器与正式实验配置不变；未通过修改batch、loss、数据分布或监督预算换取吞吐。

2026-10-23 已应用到服务器 `/mnt/ningxuefei/yangshuo/cot-navigation`。
本页记录共享训练器的吞吐优化；现已同步到普通 Transformer 和双路 attention 的各训练入口。课程步数、逻辑 batch、样本分布和 loss 权重不变。

## 实测

使用现有 hard DAG N100、6层/d128/FFN512 的 DFS/BFS 模型，以及相同64条真实训练查询。
临时模型和AdamW只在内存中更新；没有导航checkpoint、W&B run或activation缓存。
每项先预热5步，再测30步。原/新训练器使用同一批缓存样本。

| 协议 | 原更新ms | 优化后ms | 有效吞吐提升 | 原/新微批次数 |
|---|---:|---:|---:|---:|
| DFS | 118.95 | 96.23 | 23.6% | 14 / 5 |
| BFS | 146.64 | 114.49 | 28.1% | 17 / 6 |

上表为不收集日志的完整 `_update` 路径中位数，包含collation、H2D、forward/backward、梯度裁剪、optimizer；不包含样本重抽取/边重排和验证。
收集日志时，DFS为123.33→97.89ms，BFS为150.68→116.34ms。
这些是固定真实批次的短基准，不代表所有图大小、所有架构或整轮训练均有同样加速。

## 修改

- 默认微批次token预算从16k提高到64k，逻辑query batch仍为64。hard DAG启动器和optimized context预设同步更新。
- 长度排序后限制混合不同长度产生的额外padding，默认上限30%；单条样本自身的bucket取整不算入该上限，不丢样本、不截断CoT。
- loss的FP32 NLL与per-example masked reduction使用`torch.compile`融合；CPU和smoke走eager参考路径，可设置`train.compile_loss=false`关闭。
- H2D仅传tokens和三个loss mask，不再搬运未参与训练计算的标签、长度等CPU元数据。
- 日志loss汇总合并为一次小向量CPU传输，减少逐微批次的GPU同步。总loss继续记录实际反向传播目标，保留lambda和WALK加权。
- 新增`update_time`、`end_to_end_tokens_per_s`、`gpu_reserved_mb`和验证`wall_time`，区分计算、渲染/汇总及评估时间。
- 新增独立`train.free_eval_interval`；默认 0 跟随 eval_interval；正式预设与 throughput 配置统一为 teacher-forced 和自由生成每 20k、W&B 每 100 步、checkpoint 每 10k。

16k→64k并不意味着padding更低。朴素64k会把DFS padding从8.6%推到29.3%；长度约束将它压到20.4%，以少量padding换取更少微批次。BFS朴素64k为26.4%，约束后16.7%。
实测继续扩大到128k/256k并没有更快，最严格5%长度约束也会产生过多小微批次。因此当前选择64k/30%，没有通过盲目占满80GB显存追求表面利用率。

## 使用

新配置默认获得64k、长度分组、loss融合和同步优化。旧resolved/generated配置若显式写了16k，会继续遵守该值；不要修改历史配置文件。可在实验配置之后叠加：

```bash
--config configs/train/throughput.yaml
```

完整的只读配置检查示例：

```bash
.venv/bin/cot-nav train \
  --config outputs/hard_dag_v1/launches/hard_dag_v1_s0/context/curriculum/dfs_state/resolved_config.yaml \
  --config configs/train/throughput.yaml \
  --set output_dir=outputs/throughput_new_run \
  --dry-run
```

throughput overlay 不改变 max_steps、学习率计划、数据、轨迹变体、逻辑 batch 或 loss 权重。当前默认最终测试为 last checkpoint 的主测试集 256 条，best、额外尺度/OOD 测试和逐字段诊断按需开启。验证频率变化会改变 best checkpoint 候选集合；结构比较应统一评估设置。
CUDA首次编译有额外开销，基准需预热；不同微批次和融合kernel不保证BF16位级复现。

## 验证

- 全套CPU回归：221 passed、6 skipped。
- CUDA定向检查：6 passed，包含融合前后loss值与梯度对照、不同序列长度。
- CPU覆盖训练续跑与不中断训练一致性；新增测试覆盖按长度分批不丢样本、全局query/WALK加权梯度、日志归约和独立验证调度。
- smoke继续禁止保存训练记录、导航checkpoint和W&B run。

可以复测：

```bash
.venv/bin/python research/training_speed_20261023/benchmark.py \
  --gpu 7 --protocol bfs_state --compile-loss \
  --budgets 16384 65536 131072 --padding-fractions 0.15 0.30 --tag recheck
```

请先确认目标GPU空闲。基准不保存临时训练权重，但会保存小型性能JSON。
原实现对照保存在本次研究目录中，未创建`.code_backups`。
