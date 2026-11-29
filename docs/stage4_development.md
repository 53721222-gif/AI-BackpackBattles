# Stage 4：冷启动重摆、搜索教师与策略蒸馏

## 目标与边界

输入全部可用物品，忽略其原坐标与方向，在 7×9 棋盘重建布局。默认在线预算约 30 秒。
所有背包必须上场；普通物品可以入储物箱；宝石宿主、空槽顺序、戒指效果、crafted/pd 保持不变。
特殊容器 `in` 明确拒绝。奖励只衡量当前回合战斗，不含购买、合成、经济或跨回合收益。

新增代码保持旧训练/推理通道可用。新实验和检查点使用独立路径，不覆盖 stage2/stage3。
旧路径的模拟结果可能受下述内核修复影响，不能与新规则结果混作一组统计。

## 本轮修复的评分问题

1. 原版 `Character.startBattleRage` 调用 `Timer.start(fullDur)`，不是延长剩余时间。
   `_setRageTimer` 已修复为绝对重启，GDScript 测试镜像和 Python 转写同步。
   `Smoke.gd` 的即时断言现在读取引擎输入值，推进同步拍后才读取注册表剩余值。
2. 普通 `GDCoreEngine` 装配路径原来没有调用 `_bind_battle`。物品裸 `Array.shuffle()` 的
   随机流、实例编号强引用表会跨战斗累积。现在每场构造时重置，神谕分支保留自己的激活边界重播种。
   使用方式必须是每个进程内构造后立即 run，不支持多场交错推进。
3. 旧定向宿主没有完整传递戒指效果、场外回合、描述符预注册及 deferred 设置。
   扩大用例后暴露的问题已在测试宿主修正，没有为通过测试而删去对应机制。
4. Python 3.13 的 `ProcessPoolExecutor.map` 配合 `max_tasks_per_child=4` 会在本机出现
   16/32 状态后工作进程全部退出、父进程等待的情况。评估改用常驻进程；新流水线限制在途任务数量。

准入证据位于 `output/backpack_ai/stage4/`：

- `timer-gate.json`：提取原版战怒启动函数、原版录制器计时驱动，使用真实 Godot Timer，比较 gd/py。
- `original-gate.json`：七职业各一场新录制原版事件流，与 gd/py 双判据（canonical 事件、渲染战报）比较。
- `directed-gate.json`：16 套定向阵容的 240 场 gd/py 比较，含包效果、卡牌、药水、耐力压力、戒指与 Eggscalibur 全局随机流。
- `smoke.log`、`transpile-check.log`、`tests.log`：smoke、机械转写一致性和 AI 单元测试。
- `scorer-gate.json`：组合准入，只允许当前规则指纹生成新教师标签。

这些证据没有恢复或重新证明完整的 1,690 场历史成绩。

## 统一数据划分

`experiment/manifest.json` 固定 512 train、128 development、128 validation、256 test 个库存。
每个整局最多选一个库存。当前下载语料的合格记录均没有 `player_id`，故采用 `corpus_key` 整局分组；
若以后有玩家 ID，构建器会优先按玩家分组。旧 stage2～stage3 实验涉及的组不能进入新 test。

预训练、蒸馏和价值训练共用 `split_digest`。测试组不进入预训练的训练或验证部分。
对手组与全部被选库存组分离，并再次按 train/development/validation/test 划分；同回合抽样使用保存的权重。
原盘只放在独立 `references.json`，候选构建输入永远剥除位置与朝向。
正式 test 评估禁止只跑一个子集、禁止少于 128 场、禁止使用接触过旧全语料的 legacy 模型。

本机已生成：`repair-pretrain.jsonl`，train 93,551 行、validation 14,232 行。
初训检查点 `checkpoints/repair-policy-stage4.pt` 仅为 12,000 条训练样本、三 epoch 的试训，
不是已完成全量训练或已达到人类水平的声明。

## 搜索与模型

`lns.py` 缓存 63 位占格、旋转和四类影响格。背包有界回溯装包；普通物品支持移动、旋转、交换、
移除并重装 2～6 件、移动背包后修复以及储物箱交换。档案对整盘平移去重，保留方向和实例顺序。
静态谓词采用白名单 AST 求值；动态或未知条件标为未知，不假装已满足。启发式是提案排序，不是规则判决。
v3 增加主动停用能放下的普通物品，并为不同上场集合预留候选，避免启发式把所有储物箱反事实直接淘汰。

`repair_policy.py` 用剩余库存、已摆物品、宝石/实例特征与占用棋盘，逐步选择实例与位置/方向或储物箱。
合法动作精确遮罩，训练用随机拆盘恢复；相同属性实例共享可接受目标。当前构造器先放背包，策略负责普通物品；
背包的改变由搜索操作完成。教师精英盘与原人类样本混合，再训练下一轮策略。

价值 v3 保留有向关系图，增加物品类型、冷却、伤害、耐力消耗及静态目标谓词的“结果/已知”标记。
主要学习同库存排序，同时拟合战斗标签；对噪声范围内的弱差异不强制生成偏好。
旧 v2 检查点仍可读取，新 v3 使用单独类型。

`budget.py` 逐轮比较相同对手和种子；8→24→64 场逐阶段淘汰。未完成的配对轮次全部丢弃，
不能让最后一个候选因少打几场而占便宜。确认另用抽样和种子；战斗墙钟取消不算输，也不产生训练标签。
最终 JSON 包含实际场数、独立确认、Wilson 区间、搜索停止原因和数据/规则/模型指纹。

`stage4.py` 提供原子逐状态 checkpoint、来源校验、限量在途任务、教师独立标签复核、蒸馏缓存和固定集评估。
教师搜索的发现结果不会直接变成价值标签；会用第三套共同对手/种子重新给全部比较候选打分。

## 可复现命令

在仓库根目录使用 `.venv-backpack-ai/bin/python`。首次建立实验用新目录；已经锁定的 manifest 不允许覆盖。

```bash
# 已有实验的隔离审计
.venv-backpack-ai/bin/python -m backpack_ai stage4 audit

# 从新锁定划分生成具备完整实例绑定的预训练缓存
.venv-backpack-ai/bin/python -m backpack_ai stage4 prepare

# 策略预训练；新输出路径用于新规模/配置
.venv-backpack-ai/bin/python -m backpack_ai stage4 train-policy \
  --checkpoint output/backpack_ai/checkpoints/repair-policy-stage4-full.pt \
  --epochs 3 --batch-size 32 --device mps

# 全部评分准入（portable oracle 用 Python 只读 SQLite，规避缺失的 macOS dylib）
.venv-backpack-ai/bin/python tools/check_backpack_timer_contract.py \
  --godot work/godot36/Godot.app/Contents/MacOS/Godot
.venv-backpack-ai/bin/python tools/run_oracle_portable.py \
  --godot work/godot36/Godot.app/Contents/MacOS/Godot
.venv-backpack-ai/bin/python tools/check_backpack_original_gate.py \
  --godot work/godot36/Godot.app/Contents/MacOS/Godot
.venv-backpack-ai/bin/python tools/check_backpack_scorer.py --expanded \
  --godot work/godot36/Godot.app/Contents/MacOS/Godot \
  --output output/backpack_ai/stage4/directed-gate.json
.venv-backpack-ai/bin/python tools/combine_backpack_gate.py

# 小批教师验证。这里使用新目录；旧 teacher-pilot-v2 是历史产物
.venv-backpack-ai/bin/python -m backpack_ai stage4 teacher \
  --checkpoint output/backpack_ai/checkpoints/repair-policy-stage4.pt \
  --output output/backpack_ai/stage4/teacher-next \
  --train-states 32 --validation-states 8 --workers 4 \
  --time-budget 120 --candidates 8 --max-operations 128

.venv-backpack-ai/bin/python -m backpack_ai stage4 train-value \
  --replay output/backpack_ai/stage4/teacher-next \
  --value-checkpoint output/backpack_ai/checkpoints/layout-value-stage4-next.pt \
  --epochs 30 --device mps --seed 659

.venv-backpack-ai/bin/python -m backpack_ai stage4 distill \
  --replay output/backpack_ai/stage4/teacher-next \
  --output output/backpack_ai/stage4/repair-distill-next.jsonl
.venv-backpack-ai/bin/python -m backpack_ai stage4 train-policy \
  --cache output/backpack_ai/stage4/repair-distill-next.jsonl \
  --init-checkpoint output/backpack_ai/checkpoints/repair-policy-stage4.pt \
  --checkpoint output/backpack_ai/checkpoints/repair-policy-stage4-next.pt \
  --epochs 3 --device mps

# 正常库存推理；未提供对手池时 evaluation=null
.venv-backpack-ai/bin/python -m backpack_ai solve \
  --input output/backpack_ai/solve-real-input.json \
  --checkpoint output/backpack_ai/checkpoints/repair-policy-stage4.pt \
  --opponents output/backpack_ai/pool-v2.json \
  --time-budget 30 --candidates 16 --combat-candidates 8 --fights 64 \
  --output output/backpack_ai/stage4/solve-result.json

# 固定开发集；仅开发/验证允许旧预训练模型作为历史对照
.venv-backpack-ai/bin/python -m backpack_ai stage4 evaluate \
  --checkpoint output/backpack_ai/checkpoints/repair-policy-stage4.pt \
  --legacy-checkpoint output/backpack_ai/checkpoints/layout-policy.pt \
  --output output/backpack_ai/stage4/development-v2.json \
  --workers 4 --time-budget 30 --fights 128
```

## 扩大训练和验收

先检查固定开发集：完整方法相对 v4 完整推理提升 ≥5 个百分点，且配对组 bootstrap 下界 >0。
通过后用独立目录生成第一批完整 512/128 教师数据；扩大到 2,048 个库存需要新实验目录和足够独立组，
不能修改已经封存的测试集或将旧测试纳入训练。两轮搜索—蒸馏使用新检查点和新 replay，保留原人类数据。
超过 32 个训练库存的命令必须提供 `--milestone-report`，报告应为完整 128 个开发库存、当前规则/搜索版本和相同权重，
且确已通过 +5pp 与配对区间门槛；未通过时明确拒绝扩样。

正式验收使用全部 256 个 test 库存、每方法每库存至少 128 场、按独立组 bootstrap；
相对人类参考差值区间下界 >−3pp 才通过预设非劣门槛，下界 >0 才称超过人类。
报告同时给出 p50/p95 延迟、职业/回合分层和模拟范围；没有通过门槛就不扩大规模或声称达标。

`teacher-pilot/` 是全局 RNG/实例表修复前中止的资料，只供诊断，不能用于新训练。
`development-pilot-fixed.json` 同样属于该修复前的开发探查，不是最终强度报告。
