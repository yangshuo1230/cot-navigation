# 图可达性实验框架

用数据生成、监督微调、强化学习、评测和机理分析研究图可达性。统一命令入口是 `nav.py`，源码位于 `src/cot_navigation/`。

| 模块 | 命令 | 主要用途 |
|---|---|---|
| 数据生成 | `data` | 构造图和查询、校验数据、准备训练缓存 |
| 监督微调 | `sft` | 标准 SFT、Frontier 监督、课程学习、断点续训 |
| 强化学习 | `rl` | DFS 与 Frontier GRPO、语义奖励和策略更新 |
| 评测 | `evaluation` | 自由生成、最终答案和轨迹诊断 |
| 机理分析 | `analysis` | 注意力分析、探针与因果干预 |
| 工具 | `tools` | 环境检查、任务队列、产物校验和历史恢复 |

## 安装与验证

在 Linux 上使用 Python 3.11 和锁定的依赖。从仓库根目录运行：

```bash
uv sync --frozen --group dev
.venv/bin/python nav.py --help
.venv/bin/python nav.py data generate --help
.venv/bin/python nav.py sft standard --help
.venv/bin/python nav.py rl frontier-grpo --help
.venv/bin/python nav.py evaluation --help
.venv/bin/python nav.py analysis --help
.venv/bin/python nav.py tools --help
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 .venv/bin/python -m pytest tests
```

`configs/` 提供基础配置和实验模板。标准 SFT 和评测接受 `--config` 和 `--out`。测试使用临时目录生成小型合成数据。

## 使用已有实验

将 `--workspace` 指向自己的实验工作区；该目录可以包含 `data/`、`outputs/` 和运行配置。访问既有实验需要相应的私有数据、权重或结果。复验原始 packed 训练还需要对应的资源目录，可通过其 `--resources`、`--world-root` 参数指定。历史恢复工具使用私有的 `resources/legacy/` 及工作区中的恢复元数据。跨机器重放原始绝对路径时，可以设置 `COT_ARCHIVED_HOME` 指向生成记录时的用户主目录。

旧版项目在本仓库的 `archive/legacy-*` 分支。旧默认分支的快照为 `archive/legacy-main-20261203`。
