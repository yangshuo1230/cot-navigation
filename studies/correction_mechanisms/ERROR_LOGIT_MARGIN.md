# 自然首错前：正确下一 token 的 logit

使用有效旧批次6层、200k的8个模型：普通/30%纠错 × seed0–3。
模型清单复用 `correction_behavior/cohorts/legacy6_s0123_supplement_20261102.json`，
其旧正样本分析缓存仅作来源，本实验不改变旧 manifest 或结果口径。

本实验覆盖普通N100官方测试集512条查询/模型，可达/不可达各256。
复用通过checkpoint哈希和图指纹核验的自然正轨迹；负轨迹使用公共生成器，
首次错误所在记录结束后停止，不编辑任何token。不运行探针拟合，不更新模型。

在首错 token **尚未读入**时前向计算logit，另取首错前1/4/16 token作描述性对照。
合法下一token来自共享DFS语义重放，允许不同合法候选排列；排除MISTAKE、STOP、
提前YES/NO等取消/逃逸选项。首错前缀必须尚无语义错误，空合法集明确计为排除。
`MISTAKE` 概率单独保留，不能算合法导航步骤的概率。

主要结果：最强合法token的词表排名、距最大logit的差、softmax概率与全部合法token总概率。
排名≤2/5/10、logit差≤1/2、最强合法概率≥10%/25%分别保留；原始logit不能跨模型比较。
重算采用完整前缀BF16前向，与缓存生成可能有数值差异，因此保留原token与重算argmax一致率。

比较分两种：

- 各模型自身自然首错位置；样本选择不同，不能据此单独归因。
- 配对种子普通与纠错receiver读取同一个donor前缀；两组donor分别展示，保持目标合法集相同。

正负查询、错误字段/类型、四种子分别汇总。首错是查询—模型级观察，
同查询不同seed及不同donor不可当作独立查询。结果只说明分数分布，不证明模型因果使用了信息。

运行：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python studies/correction_mechanisms/error_logit_margin.py
.venv/bin/python studies/correction_mechanisms/error_logit_report.py
```

结果目录：`outputs/analysis/error_logit_margin/legacy6_s0123_main_all_20261104/`。
每模型原子断点，完成项复用。只保留压缩前缀、紧凑首错分数与top10，不保存activation或checkpoint。
图在有中文字体的机器运行report的`--plot`选项生成，PNG/SVG两张关键图。

完整导航回答指标独立复用模型原有完整测试评估，报告TP/TN/FP/FN及分类指标；
不能从分析提前停止的前缀推断最终回答。该独立来源与哈希在前缀identity中记录。

数值一致性补充：自身首错同时给出原生成token仍为完整前缀重算argmax的子集结果。
配对主比较排除donor自身重算argmax不一致的位置；未筛选配对结果保留在JSON。
这避免把缓存生成/完整前缀重算的数值差异误当作模型间收益；仍需把该限制写入结论。
