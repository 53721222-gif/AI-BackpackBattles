# 1.1.9b 后期摆盘实验

固定本轮已有库存。新求解模式支持散装宝石、按索引重镶以及袋与关键物品联排。旧 v3 权重保留。网页收到宝石库存时启用宝石搜索，也可以用 `--method` 显式选用实验组。

## 冻结数据与正确性

实验数据在 `output/backpack_v2/late119b/frozen/`。清单记录原始分片、三个历史库、原划分、物品表、权重和 v3 模拟器的摘要。旧 512 盘用于回归。新测试集 416 盘的 R16–18、R13–15、R1–12 配额分别为 160、128、128。训练目录预留 320 个试点和 1,680 个扩量库存。训练库存和训练的搜索、复标、复核面板按整局隔离。现有大师参考盘可教学或定位问题，用于独立大师评测时需另收新数据或逐玩家重新划分。

宝石槽数采用 1.1.9b 实时索引。旧物品表的一些槽数比原版多一位，例如木剑在当前原版有一个孔。CLI 和网页输入可在宿主的 `gems` 数组中传入空槽，也可用 `gem_pool` 提供散装宝石 ID。返回盘面的 `gems` 保留槽序，独立上盘宝石在 `items`，未镶且未上盘的宝石在 `gem_pool`。

定向对拍的可移植原版运行器补交牌组的帧末启动与光剑的下一帧回调。原版资源本身未修改。C++ 用 `live_deferred` 开启线上帧末语义，历史回放仍使用原模式。当前定向报告为 `oracle-live-final/report.json`。历史 1,690 场的报告比较了**新旧 C++ 的回放结果**。原版与冻结 C++ 的历史差异见仓库已有的 30 场报告。

## 重跑步骤

从项目根目录运行，按实际输出使用独立目录或原配置续跑。

```sh
PY=.venv-backpack-ai/bin/python
RUN=output/backpack_v2/late119b
FROZEN=$RUN/frozen
ORACLE=$RUN/oracle-live-final/report.json

"$PY" -B -m backpack_v2.late_data --output "$FROZEN"
"$PY" -B -m native_sim.build
"$PY" -B -m backpack_v2.late_oracle --output "$RUN/oracle-live-final"

"$PY" -B -m backpack_v2.late_experiment --frozen "$FROZEN" --oracle "$ORACLE" \
  --output "$RUN/ablation-v2" --workers 5 --threads 1
"$PY" -B -m backpack_v2.late_experiment --stage matched --limit 10 \
  --frozen "$FROZEN" --oracle "$ORACLE" --output "$RUN/matched-late-v2"
"$PY" -B -m backpack_v2.late_experiment --stage teacher \
  --frozen "$FROZEN" --oracle "$ORACLE" --output "$RUN/teacher-v2"
```

冻结 v3 使用旧模拟器。另跑匹配对照以测算新版模拟器与限时策略之外的重摆收益。教师阶段对比 30、60、300 秒联合搜索和 300 秒多起点，还会用人类原盘做开发诊断。每次比较共享 128 场确认对局，选择冠军的对局来自独立面板。

```sh
"$PY" -B -m backpack_v2.late_training label --scope pilot \
  --frozen "$FROZEN" --oracle "$ORACLE" --teacher-report "$RUN/teacher-v2/report.json" \
  --output "$RUN/pilot-v2"
"$PY" -B -m backpack_v2.late_training label --scope validation \
  --frozen "$FROZEN" --oracle "$ORACLE" --teacher-report "$RUN/teacher-v2/report.json" \
  --output "$RUN/labels-validation"
"$PY" -B -m backpack_v2.late_training train --frozen "$FROZEN" \
  --train "$RUN/pilot-v2/labels.jsonl" --val "$RUN/labels-validation/labels.jsonl" \
  --output "$RUN/models-pilot"
```

扩量时以 `--scope expansion` 指向新输出目录。教师报告必须达到 R16–18 的预注册门槛，才能开始采集这 1,680 盘。扩量训练用试点和扩量的合并 JSONL。每盘最多 12 个候选，共用 32 场初标前缀。对靠前和接近的候选补足 128 场，排序训练按候选对共享的对局计差值。

```sh
"$PY" -B -m backpack_v2.late_release choose --method gems --models "$RUN/models-pilot/report.json" \
  --frozen "$FROZEN" --oracle "$ORACLE" --output "$RUN/validation"
"$PY" -B -m backpack_v2.late_release latency --selection "$RUN/validation/selection.json" \
  --frozen "$FROZEN" --output "$RUN/latency"
```

`choose` 在验证组比较搜索、价值模型和价值加策略蒸馏。根据搜索消融结果给 `--method` 传入 `gems`、`geometry` 或 `joint`。候选通过全验证后，用同一模型与方法运行 `late_experiment --stage candidate --role heldout` 和 `--role regression`，并传入 `--validation-gate` 所指的全验证报告。正式强度门槛为 R16–18 提升 3 个百分点、R13–18 提升 2 个百分点，两个区间下界均大于零，R1–12 的下界至少为 −1 个百分点。另需 42 个 CLI 和本机 HTTP 请求在 30 秒内均返回合法盘。通过正式胜率、回归和延迟门槛后，用 `late_release promote` 记录本机默认权重与搜索模式。它核对报告、权重和模拟器的摘要。网页重启后读取通过验收的本地清单。

## 测试入口

```sh
"$PY" -B -m backpack_v2.tests_v2
"$PY" -B -m backpack_v2.tests_late
node --check web_tool/static/app.js
```
