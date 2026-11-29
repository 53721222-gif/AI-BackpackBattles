# Fork 来源与同步说明（2026-11-29）

- 上游：<https://github.com/cttt-des/AI-BackpackBattles>
- Fork：<https://github.com/53721222-gif/AI-BackpackBattles>
- 本地开发分支：`local-ai-v7`
- 基线：上游 `v0.5.0`，提交 `8622743ffeddca929a7ab5c63a442099454cb92e`

本地原为 ZIP 下载后持续修改的目录，没有 `.git` 历史。本次恢复上游 Git 历史，在 v0.5.0 上记录整理后的本地快照，没有重写上游历史或覆盖本地源码。对标签中的 Python、GDScript、Markdown、YAML、JSON 文件按 Git blob 哈希比对：3,496 个相同、16 个修改、0 个缺失，支持以 v0.5.0 为原始基线；之后新增的 AI、模型、网页和文档作为本地开发改动提交。

Fork 的 `master` 保留创建时的上游最新内容（v0.6.2 / 游戏 1.1.10）；本地 AI 分支使用旧版规则及对应资源。两个分支的模型、数据、模拟器应配套使用。

同步包含源码、文档、清理后保留的模型、派生运行数据、必要游戏资源和本机 C++ 动态库。虚拟环境、Godot 宿主程序、导入缓存、隧道工具二进制、原始真人数据库及 shard 数据留在本地，不进入新提交；源代码与解码工具仍保留。首次运行网页需按项目说明准备 Python 环境，原始数据仅在重建相应语料时需要。

```bash
git clone --branch local-ai-v7 https://github.com/53721222-gif/AI-BackpackBattles.git
```

Git 远程 `origin` 指向个人 fork，`upstream` 指向原仓库。后续开发在 `local-ai-v7` 上正常提交、推送即可；升级新版游戏规则需要另行适配，不能仅混用两分支文件。
