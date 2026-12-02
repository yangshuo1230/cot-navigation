# 字段与分隔符状态探针完整热图

新增八位置视图：栈内部、栈后|、visited内部、visited后|、候选内部、候选后|、动作内部、记录末;。字段与分隔符为各自原始抽样，不是八位置配对。

每张图覆盖 embedding 和全部六层、所选位置，以及该状态来源的所有目标。数值为百分比，集合使用阈值0.5的micro-F1，分类使用argmax准确率。
普通规模使用同一目标在四个位置的配对测试记录；外测仅有各位置全部有效样本结果，已在图上单独注明。不同目标可具有不同支持数。
同一目标在不同图和真实/打印来源中共享色标；不同目标色标不同。灰色N/A表示无定义。

|图设置|字段+分隔符：真实|字段+分隔符：打印|仅分隔符|
|---|---|---|---|
|N16|[查看](figures/overview/n16_true_fields_and_separators.png)|[查看](figures/overview/n16_printed_fields_and_separators.png)|[真实](figures/overview/n16_true_all_targets.png) / [打印](figures/overview/n16_printed_all_targets.png)|
|N24|[查看](figures/overview/n24_true_fields_and_separators.png)|[查看](figures/overview/n24_printed_fields_and_separators.png)|[真实](figures/overview/n24_true_all_targets.png) / [打印](figures/overview/n24_printed_all_targets.png)|
|N32|[查看](figures/overview/n32_true_fields_and_separators.png)|[查看](figures/overview/n32_printed_fields_and_separators.png)|[真实](figures/overview/n32_true_all_targets.png) / [打印](figures/overview/n32_printed_all_targets.png)|
|N36|[查看](figures/overview/n36_true_fields_and_separators.png)|[查看](figures/overview/n36_printed_fields_and_separators.png)|[真实](figures/overview/n36_true_all_targets.png) / [打印](figures/overview/n36_printed_all_targets.png)|
|N64|[查看](figures/overview/n64_true_fields_and_separators.png)|[查看](figures/overview/n64_printed_fields_and_separators.png)|[真实](figures/overview/n64_true_all_targets.png) / [打印](figures/overview/n64_printed_all_targets.png)|
|N100|[查看](figures/overview/n100_true_fields_and_separators.png)|[查看](figures/overview/n100_printed_fields_and_separators.png)|[真实](figures/overview/n100_true_all_targets.png) / [打印](figures/overview/n100_printed_all_targets.png)|
|N100 窄深|[查看](figures/overview/deep_true_fields_and_separators.png)|[查看](figures/overview/deep_printed_fields_and_separators.png)|[真实](figures/overview/deep_true_all_targets.png) / [打印](figures/overview/deep_printed_all_targets.png)|
|N100 宽浅|[查看](figures/overview/wide_true_fields_and_separators.png)|[查看](figures/overview/wide_printed_fields_and_separators.png)|[真实](figures/overview/wide_true_all_targets.png) / [打印](figures/overview/wide_printed_all_targets.png)|
|N144|[查看](figures/overview/larger_true_fields_and_separators.png)|[查看](figures/overview/larger_printed_fields_and_separators.png)|[真实](figures/overview/larger_true_all_targets.png) / [打印](figures/overview/larger_printed_all_targets.png)|
