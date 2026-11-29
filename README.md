# 《背包乱斗》AI

本分支 `local-ai-v7` 基于上游 v0.5.0，保留本地 AI、最新模型和网页工具；fork 的 `master` 为独立的上游新版。来源与同步范围见 [Fork 说明](docs/fork_provenance_2026-11-29.md)。

本项目保留游戏解包资源、战斗模拟器、AI 训练与推理源码、最新模型、网页可视化工具和开发文档。工作区于 **2026-11-25** 整理；历史介绍见 [原 README](docs/archive/README_legacy.md)。

## 启动网页

```bash
./web_tool/start.sh
```

访问 http://127.0.0.1:8765 。启动脚本使用现有 `.venv-backpack-ai` 环境，网页默认加载 v4 摆盘模型。功能、访问口令及部署说明见 [网页工具文档](web_tool/README.md)。

## 目录

| 路径 | 用途 |
| --- | --- |
| `native_sim/` | C++ 战斗模拟器，含当前 macOS 动态库、生成源码及构建脚本 |
| `simulator/`、`engine/` | Python 模拟器入口、游戏数据及兼容接口；AI 和网页仍依赖它们 |
| `gd_core/`、`gd_core_items/`、`gd_core_py/`、`gd_core_test/` | Godot 战斗内核、物品逻辑、Python 转写与对齐测试夹具 |
| `oracle/`、`decompiled_full/` | 游戏解包资源、脚本与反编译源文件；保留游戏导入资源 |
| `assets/` | 模拟器数据、物品索引、中文名称与网页贴图 |
| `backpack_v2/`、`backpack_ai/` | 当前 AI、训练及推理实现；旧模块中仍有当前版本依赖的公共代码 |
| `output/` | 保留的模型、必要数据、最新训练与评测结果，详见下表 |
| `web_tool/` | 网页服务、前端、资源图集与分享/部署工具 |
| `shards/`、`human_masters/` | 原始对局语料、解码工具和人类高手对局 |
| `tools/`、`core/` | 解包、数据处理、录制、审计与对齐验证工具及公共代码 |
| `lineups/` | 模拟器验证阵容 |
| `work/godot36/` | 原版 Godot 3.6 验证运行时，仍被校验工具引用 |
| `gui/`、`gripper/`、顶层 Python 脚本 | 原有桌面入口、日志导出及打包工具 |
| `docs/` | 开发报告、架构、逆向及验证文档；归档报告在 `docs/archive/experiments/` |

## 保留的模型与数据

| 路径（相对 `output/backpack_v2/`） | 说明 |
| --- | --- |
| `stage3_3a_v7/checkpoints/update-171.pt` | 最新实际训练完成的购买策略；选择记录、报告与确认集均保留 |
| `checkpoints/surrogate_v4_best.pt`、`checkpoints/policy_v4.pt` | 网页与训练所需的 v4 摆盘模型 |
| `stage3_3a_v7_m1/bc_init.pt` | v7 的 BC 热启动与策略锚点 |
| `human_prior/` | 人类先验 v1/v2、训练数据与说明 |
| `stage3_3a_v4/checkpoints/update-211.pt` | v7/v8 教师代码仍依赖的购买策略 |
| `stage3_3a_v6/checkpoints/update-096.pt`、`stage3_3a_v6/protocol.json` | 较强的上一版基线与当前数据隔离所需协议 |
| `stage3_3a_v8_m1/` | 最新开发中的教师评测记录；尚无 v8 模型权重 |
| `corpus/`、`semantic_catalog.npz` | 网页对手库、训练盘面与语义索引 |
| `stage3_2c_1/ranked-pools/` | 购买策略使用的段位对手库 |
| `late119b/frozen/*.json`、`stage3_2/prototype-v3/` | 当前代码引用的冻结数据、对手历史与策略档案 |

`output/backpack_ai/joint-v1/data/` 保留当前语料构建、数据隔离与封存集使用的数据。
所有保留权重的 SHA-256 见 [模型清单](docs/model_inventory_2026-11-25.json)。最新 v7 在历史确认集上未达到晋级门槛，结果见 [v7 报告](output/backpack_v2/stage3_3a_v7/report.md)。

## 开发与验证

```bash
# C++ / Python 模拟器小样本对齐
.venv-backpack-ai/bin/python native_sim/test_parity.py --limit 2 --threads 1

# 需要重新编译模拟器时
.venv-backpack-ai/bin/python native_sim/build.py
```

核心 AI 依赖见 `backpack_ai/requirements.txt`。现有环境另外包含网页图像处理依赖 Pillow，建议继续使用已保留的环境。

开发索引：[模拟器架构](docs/simulator_architecture.md) · [原始实施计划](docs/development/implementation_plan.md) · [开发过程](docs/development/walkthrough.md) · [摆盘参考](docs/reference/背包乱斗摆盘要点示例.md)。

清理范围和验证结果见 [本次整理记录](docs/cleanup_2026-11-25.md)。旧实验的完整训练轨迹、逐代检查点、临时对齐产物和重复打包文件已删除；历史文档中指向这些产物的路径仅作历史记录。
