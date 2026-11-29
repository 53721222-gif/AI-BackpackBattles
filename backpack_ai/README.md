# 本机背包乱斗摆盘 AI

支持官方分片流式解码、人类布局预训练、CPU 并行战斗搜索、MPS 关系价值模型训练和 JSON 摆盘推理。游戏数据口径为 1.1.9，棋盘为 7 行 9 列。

## Round 7：学生前缀纠错

最新原版来源统一为 `oracle/`。本轮修复候选配额、动态药水几何、价值模型关系门控及版本兼容，并采集真实学生前缀，由教师在约束下修复。128 库存主对照已完成：前缀组 41.81%、同预算人类续训 42.28%，差值 −0.47pp（95%：−1.79～+0.77pp），未晋级，推荐保留 Round 6。85 项测试通过；14 个独立 CLI 请求 p95 22.50 秒。完整检查范围、数据、诊断和后续优先级见 [Round 7 执行记录](../docs/round7_report.md)。validation 战斗未运行，正式测试保持封存。

## Stage 4 开发入口

新增限时大邻域重摆、逐步放置策略、统一整局隔离、独立教师标签、策略蒸馏和固定开发/测试集评估。
实现、评分器修复、准入范围和完整命令见 [Stage 4 开发说明](../docs/stage4_development.md)。
新 `solve` 默认使用限时 LNS，可读取新 `repair-policy-stage4.pt` 或旧位置策略检查点；`--search legacy` 可复现旧搜索路径。
stage3 成绩属于其历史规则版本，不能与修复战怒及全局随机流后的结果直接比较。

## 输入与约束

参考 `request.example.json`。`items` 中每条记录代表一个可用实例。坐标 `at` 为 `[行, 列]`，`r` 为 0、90、180、270 度；求解器始终剥除输入坐标和朝向，从完整库存重新装包；附带人类坐标也不会成为搜索起点。宝石放在宿主 `gems` 数组中，空槽用 `null`，顺序保持不变。戒指须提供确定的 `effects`（`stackType` 与 `triggerType`）；解码后的 `pd` 会一并保存。

背包之间、普通物品之间不能重叠。每个普通物品的全部占格必须落在实际背包占格上；7×9 边界本身不提供支撑，基础背包也应列在输入中。普通物品可以进入储物箱。若搜索无法保留全部背包，会明确报错；该报错表示预算内未找到布局，并非穷举证明不可满足。

`health_override` 是当前回合的绝对生命值。`snapshot_stamina` 是已包含背包效果的当前耐力上限，搭配 `base_max_stamina` 使用。网站快照会填入这三个字段；自行输入时也可以使用项目既有的 `class_modifiers` 口径。移动物品时固定保留输入属性。本阶段不支持因上场选择改变而重新推导这些快照属性。

**特殊容器的内部绑定 `in` 尚未接入生产战斗适配器，solve 会明确拒绝此类输入。** 几何/格式转换层保留它们，但不能将其视为已支持模拟。未知物品、非宝石插槽、不支持的实例属性、版本不匹配和战斗超时均报错。

## 历史局部搜索试验（stage2，不能用作冷启动成绩）

在项目根目录使用 `.venv-backpack-ai/bin/python`，或先激活虚拟环境。训练使用 MPS，战斗使用可配置的 CPU 工作进程。下列 stage2 只保留历史命令；当前冷启动评估器会拒绝该 replay。

```bash
.venv-backpack-ai/bin/python tools/check_backpack_scorer.py \
  --godot work/godot36/Godot.app/Contents/MacOS/Godot

.venv-backpack-ai/bin/python -m backpack_ai combat-replay \
  --corpus shards --pool output/backpack_ai/pool-v2.json \
  --output output/backpack_ai/stage2-pilot \
  --gate output/backpack_ai/scorer-gate.json \
  --train-states 128 --validation-states 24 --test-states 32 \
  --candidates 8 --fights 16 --workers 4 \
  --proposal-checkpoint output/backpack_ai/checkpoints/layout-policy.pt

.venv-backpack-ai/bin/python -m backpack_ai train-value \
  --replay output/backpack_ai/stage2-pilot \
  --checkpoint output/backpack_ai/checkpoints/layout-value-stage2.pt \
  --epochs 60 --batch-size 32 --device mps

.venv-backpack-ai/bin/python -m backpack_ai evaluate-value \
  --replay output/backpack_ai/stage2-pilot \
  --checkpoint output/backpack_ai/checkpoints/layout-value-stage2.pt \
  --pool output/backpack_ai/pool-v2.json \
  --output output/backpack_ai/stage2-evaluation.json \
  --fights 64 --workers 4
```

### 冷启动训练（stage3）

冷启动试验用新目录与新检查点，与 stage2 已用整局完全隔离。候选生成前会剥除所有物品坐标和朝向；验证集也不携带人类原盘。只有测试集保存人类原盘，且只在所有候选、模型和战斗搜索选定后作为独立对照评分。

```bash
.venv-backpack-ai/bin/python -m backpack_ai combat-replay \
  --corpus shards --pool output/backpack_ai/pool-v2.json \
  --output output/backpack_ai/stage3-cold-pilot-v3 \
  --gate output/backpack_ai/scorer-gate.json \
  --exclude-replay output/backpack_ai/stage2-pilot \
  --train-states 128 --validation-states 24 --test-states 32 \
  --candidates 8 --fights 24 --workers 4 --seed 313 \
  --proposal-checkpoint output/backpack_ai/checkpoints/layout-policy.pt \
  --cold-start

.venv-backpack-ai/bin/python -m backpack_ai train-value \
  --replay output/backpack_ai/stage3-cold-pilot-v3 \
  --checkpoint output/backpack_ai/checkpoints/layout-value-stage3-cold.pt \
  --epochs 60 --batch-size 32 --device mps

.venv-backpack-ai/bin/python -m backpack_ai evaluate-value \
  --replay output/backpack_ai/stage3-cold-pilot-v3 \
  --checkpoint output/backpack_ai/checkpoints/layout-value-stage3-cold.pt \
  --pool output/backpack_ai/pool-v2.json \
  --output output/backpack_ai/stage3-cold-evaluation.json \
  --fights 64 --workers 4
```

冷启动模型编码全部可用库存，并显式标记物品在场上或储物箱；关系边与星位只在场上物品之间建立。这样选择标签会计入放弃物品的代价。独立测试报告将 `human_reference` 单列，`ai_value` 完全由没有坐标的库存输入生成候选并选盘；`ai_search` 则从同一组冷启动候选中按训练发现战斗结果选盘。主目标是让冷启动 `ai_value` 达到或超过人类原盘，而不是只在原盘附近局部调整。

`combat-replay` 使用原子状态文件；相同参数重新运行会跳过已完成状态，配置或源签名不一致时拒绝混用。价值检查点保存最佳验证模型、最新训练模型、优化器、随机状态、训练顺序和样本摘要。续训 `--resume --epochs N` 表示再训练 N 轮，并校验训练语料摘要；评估始终加载验证集上最佳的模型。

新规模的搜索应使用新目录，例如 `stage2-expanded`，以保留试验来源。请保留独立测试集，避免根据测试结果反复选择超参数。

## 模型与评估口径

价值模型读取可变长有向关系图：物品/宝石 ID、朝向、实例效果、相对位置、旋转后的四类星位覆盖、空星位、包格部分与完全覆盖、行列和潜在全局关系。图中不使用绝对坐标；平移不改变特征。方向作为特征保留，整体旋转不会被直接折叠。静态星位来自内核运行数据；动态脚本条件依然由模拟器判分，图特征未穷举全部动态联动。

stage3 候选只包含从纯库存重新装包的 `cold_random`、`cold_policy` 与按关系启发式选出的 `cold_heuristic`。背包通过有界回溯装入，普通物品再受支撑、冲突和方向约束放置，放不下的实例保留在储物箱。随机装包并非全部合法布局的均匀采样。人类原盘只在测试集单独保存，不能进入候选、模型选择或搜索选盘。启发式只统计潜在接触，关系价值网络只对候选排序，完整规则效果由模拟器判分。

训练标签是同回合 `rating>=300` 对手池中的战斗结果，不使用网站整局胜负当作摆放因果标签。对手按 split×回合×职业分桶蓄水抽样，保留权重以恢复自然职业比例。每个被选中的状态来自不同整局，全部状态所属整局从对手池排除。训练使用训练侧对手，验证和测试使用留出侧对手。

`evaluate-value` 不读取测试结果训练模型。它在未参与训练/验证的整局状态上，使用与搜索标签不同的种子、重新抽取对手进行复核，报告总体、己方职业、对手职业、回合分层结果，以及按整局 bootstrap 的置信区间和配对差值。留出对手池的阵容可能重复抽到，独立的是状态整局和评估抽样/种子；不是完全不同的对手库。`ai_search` 在固定候选池里按发现阶段模拟结果选盘，`ai_value` 只按网络选盘，两者分别报告。

评分器准入报告 `scorer-gate.json` 是 8 套定向阵容、56 场固定种子 Godot 3.6 与生产 Python 内核的一致性检查。旧历史回归的有效基准缺失，不能宣称已通过完整历史回归。另行重跑 `gd_core_test/Smoke.gd` 仍有 4 个战怒计时器契约断言失败，保留在 `output/backpack_ai/stage2-smoke.log`，本轮未修改战斗规则消除这些差异。本阶段只作为受限试训；进一步扩大训练前应修复或核实这些契约并恢复有效历史基准。

## 推理

```bash
.venv-backpack-ai/bin/python -m backpack_ai solve \
  --input backpack_ai/request.example.json \
  --checkpoint output/backpack_ai/checkpoints/layout-policy.pt \
  --value-checkpoint output/backpack_ai/checkpoints/layout-value-stage3-cold-v4.pt \
  --opponents output/backpack_ai/pool-v2.json \
  --candidates 16 --combat-candidates 4 --fights 24 \
  --output output/backpack_ai/solve-result.json
```

`solve` 始终从无坐标库存生成冷启动候选，即使输入附带合法原盘，也会忽略其坐标和朝向。`search.cold_start: true` 标识这一口径。价值模型排序后，对前几个候选使用共同对手与种子做战斗筛选，再用独立种子确认所选布局的胜率。输出包含合法盘面、保持实例属性的储物箱、胜率和置信区间。未提供对手池时输出 `evaluation: null`，模型 logit 不作为实测胜率。采集池模拟胜率不代表随机大厅实战胜率。

已完成 stage3-v3（8 候选）与 stage3-v4（16 候选）两轮冷启动训练，每轮 128 个训练整局、24 个验证整局、32 个测试整局，各阶段之间整局不重叠。v3 的 AI 价值选择/战斗搜索/人类参考胜率为 16.46% / 19.14% / 42.29%；v4 为 24.95% / 29.10% / 48.78%。每个单布局方法各 2048 场测试，AI 相对人类的配对差距分别仍为 −25.83 / −23.83 个百分点，尚未达到项目目标。两轮测试状态不同，不能直接将绝对胜率相减宣称模型提升。完整结果保存在 `output/backpack_ai/stage3-cold-evaluation*.json`。

同一方法在一个状态下若有多个随机/策略候选，配对比较先按该状态求候选平均；置信区间按整局 bootstrap，不能把这些候选视为独立整局。`win_rate` 保留场次加权描述，`run_mean_win_rate` 是按整局等权的指标，配对使用后者。

训练前可运行全量审计，检查候选几何合法、完整实例库存守恒、坐标剥除、参考隔离及整局无重叠：

```bash
.venv-backpack-ai/bin/python tools/audit_backpack_replay.py \
  --replay output/backpack_ai/stage3-cold-pilot-v4 \
  --exclude-replay output/backpack_ai/stage2-pilot,output/backpack_ai/stage3-cold-pilot-v3 \
  --output output/backpack_ai/stage3-audit-v4.json
```

## 原有预训练

```bash
.venv-backpack-ai/bin/python -m backpack_ai prepare \
  --corpus shards --output output/backpack_ai/train-v2.jsonl
.venv-backpack-ai/bin/python -m backpack_ai train \
  --cache output/backpack_ai/train-v2.jsonl \
  --checkpoint output/backpack_ai/checkpoints/layout-policy-v2.pt
```

解码使用官方 `decode_corpus.py`，按 `corpus_key` 去重，主分片与 `undated_parts` 不重复计入。宝石使用独立 `gem_order`，不可将其当普通物品 gid。语料没有储物箱和挪动过程，预训练仅学习人类位置/朝向；不上场策略来自后续搜索。请用新路径重建旧格式缓存。

```bash
.venv-backpack-ai/bin/python -m unittest discover -s backpack_ai/tests -v
```

## 第五轮：联合摆包与高段位教师（2026-11-10）

新增日期数据已通过继承划分接入：17,978个合格整局，162,045训练回合、25,905验证回合。
固定128开发库存、每方法每库存128场独立复核：新方法37.12%，v4完整方法23.50%，
配对提升13.62pp，整局bootstrap 95%区间[+11.31,+16.02]pp；人类原盘50.07%，仍未达到预设非劣门槛。

高段位加权和25%教师蒸馏均未建立稳定额外收益，新价值模型暂不默认启用。
本轮推荐 `output/backpack_ai/checkpoints/layout-policy-round5-best.pt`（联合策略v2），保留全部旧检查点。
代码、实际训练、受控对照、候选池诊断和推理配置见：

- `docs/round5_report.md`
- `docs/round5_development.md`
- `output/backpack_ai/round5/run-manifest.json`
- `output/backpack_ai/round5/inference-config.json`

在线配置为28秒内部预算、4个常驻战斗进程；14个分层库存逐次完整CLI实测p50为12.20秒、p95为22.18秒，全部合法且库存守恒。
71项AI测试通过。不能把并发开发评测延迟当作单请求延迟，也不能把14库存配置检查当作全输入覆盖证明。
正式256测试保持封存，本轮未执行512/2048教师扩样。
