# Round 8 报告 — 选择头饱和、机制补丁无效与下一轮训练方向

日期：2026-11-11 ｜ 状态：**无模型晋级** ｜ 线上 checkpoint 保持 Round 6 权重（digest `5ee93025…b0978`）

## 0. 摘要

1. **第 7 轮无效的原因已定位**：teacher 的 prefix 只在“所有背包放完后”才产生，因此它教的全是“在固定背包里继续摆普通物品”，`prefix removals = 0`；student 从未见过“拆背包/拆核心簇重排”的样本，而推理是冷启动——训练分布与使用分布错位，且 accepted target 由 64 场噪声验收（≈1.2pp 标准误）产生，信号本身就被噪声主导。
2. **本轮先测“选择天花板”**：把 128 状态报告里每个状态已经搜出来的 8 个候选，用完全相同的对手/种子重新打 128 场。28 个 dev 状态上：人类 45.95%、当前选中 40.18%、8 个候选里事后最优（oracle8）41.69%、几何分最高 39.04%、候选平均 35.88%。**选择头只有 +1.51pp，且 oracle8 仍比人类低 4.27pp**——最终排序的价值模型上限太小，44.5% 的目标不可能靠“更好的选法”达到。
3. **候选池（生成器）才是瓶颈**：8 个候选平均只有 35.88%，说明搜索产出的分布本身就在人类之下。本轮试的三个机制补丁（margin 平局、充能路径几何、学习型线性 archive 适应度）都没有在留出状态上带来可靠收益（详见 §4）。
4. **结论 / 下一轮**：不要再做“人类布局监督 + 最终选择排序”。应做以搜索为 teacher 的冷启动自模仿（expert iteration）：用更强预算/算子把搜索产出抬到人类以上，再让策略从**冷启动整盘**（而不是拆人类盘）学习它；同时补“拆背包/拆核心簇”的训练任务。详见 §7。

## 1. 协议与测量（重要修正）

- 正式评测：128 个固定 dev 状态 × 128 场独立战斗，30s 搜索预算，seed 647，4 个 inventory worker。
- **发现：搜索预算是墙钟时间，worker 数会改变有效搜索量。** 同一份代码：4 workers 平均 395 次操作、AI 40.18%；10 workers 平均 216 次操作、AI 36.2–36.7%。历史上若两次实验 worker 数不同，结论不可直接比较。
- 用 4 workers 复跑原始管线：`dev28-race-w4base.json` AI **39.96%**（1432/3584，297 ops），与 40.18% 在噪声内一致 → 代码已还原。
- 28 状态重复实验的 run-to-run 噪声约 ±2pp（同一代码 39.96 vs 40.18；10 workers 下 36.22 vs 36.66）。**28 状态只适合筛方向，不能用来判定 <2pp 的效应。**

## 2. 摆盘强度由什么决定（规则层 + 实测）

规则侧（wiki + oracle 代码一致）：

- **星位命中且目标合法**：每个物品的星标格子决定它能影响谁；旋转改变图案；在范围内 ≠ 目标合法（平底锅只对食物、磨刀石只对武器…）。[stars/bags/placement](https://backpackbattles.wiki/guides/stars-bags-and-item-placement)
- **背包内效果要“类型匹配”**：Fanny Pack 只给有冷却的物品 +10% 速度；Ranger Bag 只给能造成伤害的物品 +12% 暴击；Toolbox 只对可强化物品；Berserker Bag 只对有冷却物品；Sewing Case 只对 crafted 且有冷却/增益的物品；Scholar Bag 只对 Mana 堆叠；Relic Case 只对武器；Vineweave 只对 Nature；Engineer Box 只对能发射充能的物品（5s 后 150% 再发）。**同一个背包放在不同物品下面，价值差一个量级。**
- **充能路径拓扑**（Engineer）：Battery/Generator 沿固定路径发射，路径上第 1/2/3… 个消费者分别拿到 flat、flat+tile、flat+2·tile 的速度；Tesla Coil 把收到的充能转成冷却推进。**谁站在路径上，比有几个充能物品重要得多。**
- **空位星、卡链、宝石**：空位星给空包格加成；Deck of Cards 链越长越强；宝石插槽效果随槽位类型变化。
- **耐力/疲劳**：初始 5 耐力、每秒回 1；武器只有耐力条足够才行动，失败也进冷却；14s 起疲劳，17s 首次疲劳伤害。[cooldowns/fatigue](https://backpackbattles.wiki/guides/cooldowns-buff-ticks-and-fatigue)
- 全局物品（Lucky Cat、Bowl of Treats 等 18 个）与位置无关，不构成摆盘自由度。

实测（128 dev 状态，AI vs 人类）：

| 指标 | AI | 人类 |
|---|---|---|
| 星位连接总数 | 53.82 | 56.04 |
| 有 ≥1 连接的物品 | 11.23 | 11.27 |
| 同类型背包放置率 | 46.3% | — |
| 13–18 轮背包格 Jaccard | 0.86 | — |
| 13–18 轮胜率 | 32.6% | 48.2% |
| Engineer 胜率 | 27.0% | 47.4% |

关键：**后期背包“占地轮廓”几乎相同（Jaccard 0.86），差距却最大（−15.6pp）**——不是背包放哪，而是“哪个物品放进哪个背包/哪个星位”。最差状态（Engineer r17）AI 1.56% vs 人类 76.56%：两者背包格完全重合（Jaccard 1.0），但 63 格中只有 13 格放了同类型背包，且 AI 把 6 个 Battery、4 个 Coil 散在四个角，人类把它们排成一条充能链。

## 3. 选择天花板（Phase 0）

方法：`tools/round8_diagnose.py ceiling` 读取 `development-baseline-128.json`，对每个状态取 `search.selection.results` 里的 8 个候选，用该状态在评测中的**同一对手池（role+round 过滤）**、同一 seed（`647+digest(name)` + 4000007）重打 128 场。首次复现误差 0.0（113/128 完全一致），确认方法与评测完全同构。

28 个 dev 状态（`output/backpack_ai/round8/ceiling-28.json`）：

| 方法 | 胜率 |
|---|---|
| human_reference | 45.95% |
| chosen（当前） | 40.18% |
| oracle8（事后最优） | 41.69% |
| geo_top（几何分最高） | 39.04% |
| mean_all（8 候选平均） | 35.88% |

- 选择头（oracle8 − chosen）= **+1.51pp**（中位数 0.0，13/28 为正）。
- oracle8 − human = **−4.27pp**：即使 8 选 1 完美，也仍输人类 4.3pp。

这解释了为什么“再训一个更好的 value/ranker 去选最终布局”最多只能拿 1.5pp：**候选池的天花板低于人类**，必须改生成器。

## 4. 本轮机制实验（全部为负或不确定）

| 实验 | 结果 | 处置 |
|---|---|---|
| HP 差 margin 作为平局判据 | 10 workers 对照 35.94% vs 36.22%（−0.28pp，噪声内）；且改变了 3 场预赛的晋级路径，pool oracle64 从 0.469 掉到 0.405 | **保留 margin 采集**（写入战斗结果，作为下一轮标签），**不做平局判据**，race 还原为胜率+上游顺序 |
| 充能路径几何（7 种发射器、逐旋转路径、目标权重） | 10 workers 单批 38.20% vs base 36.66%/36.22%（+1.5~2.0pp，未达可靠）；r17 单状态仍 1/128（与基线 2/128 同量级） | 代码保留但 **默认关闭**（`BACKPACK_AI_CHARGE_GEOM=1` 开启）；4-worker 干净 A/B 因时间未完成，不作为本轮结论 |
| 学习型线性 archive 适应度（16 维特征，1024 个候选的 64 场标签训练） | dev-28 留出：几何 0.660 / 线性 0.627 pair accuracy；强对 0.612 / 0.694；top-64 0.372 / 0.361；regret 0.097 / 0.108 | **不集成**，模型仅存档 `layout-fitness-v1.json` |

margin 的用途在下一轮更值钱：它是连续标签，能让“搜索产出的两个都很强的布局”之间也能比较，而 64 场胜负标签在 0.5±0.1 区间基本是噪声。

## 5. 第 7 轮复盘（为什么收效甚微）

- **Teacher 从未教“拆”**：`prefix_teacher.Capture` 只在 `remaining` 里没有背包后才记录 prefix，因此所有 prefix 都锁死全部背包（+已放核心物品），teacher 只能往里塞剩余普通物品。498 个 prefix、204 个 accepted target、**removed 集合全部为空**。
- **验收噪声**：accepted 由“提议 vs 基线 64 对 64 场”决定，64 场的判定分辨率约 ±12pp；78/498 个 prefix 连 64 场确认都没跑完。
- **训练/使用错位**：训练是“从人类盘移除随机子集再补回”，推理是冷启动整盘；NLL 上 prefix student 反而比 control 差（1.7208 vs 1.6223），说明它学到的是“补位”而不是“构建”。
- **最终对比**：prefix − control = −0.47pp，95% CI [−1.79, +0.77]，不晋级。这与“teacher 只比 student 好 0.4pp、且 60% 的 target 只是继续摆”是一致的。

## 6. 为什么不是“继续人类监督”或“再训 value”

- 人类监督已连做 3 轮，边际收益：rank weighting +1.09pp（不显著）、teacher distillation −0.75pp、prefix +0.47pp（不显著）。策略对人类盘的模仿已接近饱和（NLL 1.62），瓶颈不在数据量。
- value 作为最终选择器上限 1.51pp（§3）；作为 archive 适应度本轮线性版无留出收益（§4）。它值得做的是**给搜索当适应度/给生成分布当引导**，而不是当“最后一票”。

## 7. 下一轮训练方案（推荐，按优先级）

### 7.1 核心：Search-as-teacher 的冷启动自模仿（expert iteration）

1. **Teacher 生成**：在 512 个 train 状态上，从冷启动跑当前 LNS（`count=16, combat_candidates=8, fights=64`），预算 300–600s 或固定 800–1200 ops；对每个状态的前 2 名做 128 场 paired confirm + margin 排序，保留 top-1/2 完整布局。
   - 成本估算：512 × 300s ÷ 4 workers ≈ 10.7h（可分批/并行）。
   - 先决条件（已在 §1/§3 给出）：一次 512-op 搜索对 216-op 的提升若 < 2pp，则说明“加大预算”无用，应转向 7.3 的算子/顺序模型，而不是硬堆 teacher 时间。
2. **Student 训练任务（冷启动整盘，不再从人类盘删子集为主）**：
   - 50% 人类盘：冷启动重建 + 随机子集修复（保留，用作正则/多样性）。
   - 25% teacher 盘：冷启动整盘模仿（set-likelihood，全部物品为目标，随机初始化顺序）。
   - 25% teacher 盘 + **拆背包**：随机移除 1–2 个背包及其内部物品，再要求重建（这正是第 7 轮缺失的“拆”能力；teacher 的 removed 集合记录可直接当监督）。
3. **顺序/槽位模型**：从 teacher 的构建轨迹（或人类盘的依赖关系）学一个“先放谁”的顺序先验（star-anchor 物品先放、被依赖物品后放），推理时按学到的顺序自回归。当前策略的顺序是启发式/随机的，贪心打包对顺序敏感——这是除算子里最便宜的单点改进。

### 7.2 机制算子（在生成器里，而不是在评分里）

- 充能拓扑：把本轮已验证的逐旋转路径（`CHARGE_PATHS`）作为 **repair 的引导项**（默认开启、仅 Engineer 物品集）而不是全局 score 项；目标：r17 类布局把消费者放到路径前 2 格。
- 背包效果匹配：把“背包效果类型 × 内部物品类型”的匹配度写进 bag 操作的候选生成（例如 Fanny→有冷却、Toolbox→可强化、Relic→武器），而不只是“speed bag/combat bag”两类。
- 空位星与卡链：当前几何已建模 Deck of Cards 链，但空位星只在 repair 的末段加分；把空位星纳入初始打包的约束（先留出空星格，再放普通物品）。

### 7.3 评测与预算（必须固定）

- 所有 A/B：4 workers + `seconds=30`（或固定 `max_operations=400`），报告 ops 分布；28 状态只筛方向，128 状态才做判定；判定用 paired bootstrap（种子级）。
- 晋级门槛：dev-128 ≥ 当前基线 +1.5pp 且 CI 下界 >0；随后 val-128 一次性确认；formal test 256 继续封存。

### 7.4 预算与时间线

| 阶段 | 内容 | 估算 |
|---|---|---|
| A（0.5 天） | 固定协议 + 512-op 饱和测试 + 顺序先验原型 | 2–3h 计算 |
| B（1–2 天） | teacher 512 状态 × 300s，128 场验收 | 10.7h（可 4 机并行） |
| C（1 天） | student 混合任务训练（3 epochs × 24k） | 1h |
| D（0.5 天） | dev-128 评测 + 单状态/类别分解 | 0.5h |

## 8. 代码与产物

改动（均已通过 48 个单测）：

- `backpack_ai/budget.py`：`battle()` 返回 `margin/winner_side/reason/player_hp/opponent_hp` 等；`stats()`/`confirm()` 记录 `margins`、`mean_margin`；`race()` 还原为“胜率 + 上游顺序”，margin 仅作诊断/标签。
- `backpack_ai/lns.py`：新增 `CHARGE_PATHS`（Battery/Generator/Lightning Staff/Charge Splitter/Cog Badge/Con-Trap-Tron/Mana Crystal 的逐旋转路径）、`Position.paths`、`charge_relation()`；默认关闭（`BACKPACK_AI_CHARGE_GEOM=1` 开启）。
- `backpack_ai/layout_fitness.py`：新增 16 维线性适应度（留出无收益，未集成）。
- `tools/round8_diagnose.py`：ceiling 复现工具（本次关键证据来源）。
- `output/backpack_ai/round8/`：`ceiling-28.json`、`dev28-*.json`、`run_dev28.py`、`run_saturation.py`、`train_fitness.py`、`layout-fitness-v1.json`、`saturation-120s.log`、`source-snapshot/`。

## 9. 风险与备选

- **Teacher 不够强**：若 512-op teacher 只比 400-op 学生好 <1pp，expert iteration 无意义；此时改做“人类盘 → 搜索精修”的局部改进（每状态只改 2–3 个槽位）或转向 §7.2 的算子，并用人类盘直接做搜索蒸馏。
- **策略容量/结构**：若冷启动整盘模仿的 NLL 降不下去，说明 64 维/2 层 Transformer 的容量或“逐物品 + 绝对格子”的表征不适合整盘构建；备选是换成 slot/star-cell 级别的指针网络（先选星位目标，再选物品）。
- **过拟合 dev-128**：dev 只用于方向；任何最终结论必须走 val-128 一次性确认 + 封存的 test-256。

## 10. 附录：512-op 预算饱和的初步证据（部分状态，非全量）

120s / 10 workers 的饱和测试被中途停止，但在停止前完成了 9 个状态（`dev28-sat-w10-120s.states/`，平均 484 ops）。与这些**相同状态**在其它运行中的结果对比：

| 运行 | 这些状态的平均胜率 |
|---|---|
| 120s / 484 ops（本次） | 57.6% |
| 30s / 4 workers / 395 ops（baseline-28） | 58.7% |
| 30s / 4 workers / 297 ops（w4base） | 56.9% |
| 30s / 10 workers / 216 ops（base2） | 51.4% |
| 30s / 10 workers / 252 ops（charge） | 56.7% |

解读：把操作数从 ~216 提到 ~484 值约 +6pp（相对 base2），但相对 4-worker 的 ~395 ops **没有增益**（−1.1pp，噪声内）；且 9 个状态里有 6 个在 120s 与 30s 下选出的是同一个布局（胜率逐位相同）。**在当前算子集下，搜索在 400–500 ops 附近已饱和**，这支持 §7.1 的前置判断：expert iteration 的价值不来自“给 teacher 更多时间”，而来自更强的算子/顺序先验；若 512-op 全量也只与 395-op 持平，应把预算投向 §7.2 与 §7.3。
