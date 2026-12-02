# 搜索历史捷径复核

读取 `studies/dfs_nodes_depth_probe_20261105` 里已经算好的语料、位置残差和探针权重。导航模型保持冻结。新的分数写在这个目录，不覆盖原来的 `REPORT.md`、`fits/` 和 `matched/`。

```bash
cd /mnt/ningxuefei/yangshuo/cot-navigation-unified
PYTHONPATH=src .venv/bin/python studies/dfs_nodes_depth_probe_20261105/history_audit/test_audit.py
PYTHONPATH=src .venv/bin/python studies/dfs_nodes_depth_probe_20261105/history_audit/run_audit.py
```

`compare.html` 是单个离线页面，用按钮切换难度和规模，不启动 HTTP 服务。
