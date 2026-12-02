# DFS Nodes 深度隐藏状态探针

模型和训练数据只读。新的代码、清单、探针分数、`REPORT.md` 和 `compare.html` 都在这个目录。

```bash
cd /mnt/ningxuefei/yangshuo/cot-navigation-unified
PYTHONPATH=src .venv/bin/python studies/dfs_nodes_depth_probe_20261105/test_labels.py
PYTHONPATH=src .venv/bin/python studies/dfs_nodes_depth_probe_20261105/run.py
```

`run.py` 会接着已经写好的缓存继续。标签、抽样或探针代码改过之后，要改 `common.py` 里的 `CODE_VERSION`，或者删掉对应缓存。

超参在 `common.py`，运行时会抄到 `config.json`。MLP 最大 epoch 是 80：指定的学习率 1e-3 在 40 步时，可分假数据的 AUROC 还只有 0.917，损失仍在下降。宽度、dropout、weight decay 和 patience 保持原设定。这个改动发生在读取任何导航模型 test 分数之前。

`compare.html` 是单文件，数据和图都嵌在里面，不需要 HTTP 服务。
