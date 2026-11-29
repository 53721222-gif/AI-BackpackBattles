# 《背包乱斗》(Backpack Battles) 摆盘 AI 深度诊断与架构升级报告 (Round 6)

## 1. 核心诊断：为什么后期回合（R13–R18）与多包/复杂协同阵容胜率骤降？

通过对解包源码 [`oracle/decompiled_1.1.9/scripts`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/oracle/decompiled_1.1.9/scripts) 与现有 [`backpack_ai`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai) 代码库、评测数据的全量剖析，我们定位了导致后期胜率断崖式下跌（R5 在 R1–6 胜率 `44.91%`，而在 R13–18 跌至 `26.28%`，工程师职业仅 `21.14%`）的 **5 个根本性瓶颈**：

```mermaid
flowchart TD
    A["后期高密度盘面 (R13–R18: 7–11个包, 18–35件物品)"] --> B1["1. 背包底板回溯超限 (21.3% 失败率)"]
    A --> B2["2. 静态谓词与 v1.1.9 真实机制脱节"]
    A --> B3["3. 拓扑特殊机制盲区 (扑克牌链 / 空位星 / 魔药星)"]
    A --> B4["4. 2通道视野盲区与曝光偏差 (Exposure Bias)"]
    A --> B5["5. LNS 算子缺乏协同引力与评估预算截断"]
```

1. **背包底板（Bag Layer）回溯步数超限与退化**：
   - 在 [`lns.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py) 原实现中，`_pack_bags` 仅有 `limit=1800` 的单次 DFS 回溯。在 R13–R18（8–11 个异形背包，总面积 32–42 格）中，由于早期随机尝试一个 `1x2` 小包卡死中心，**高达 `21.3%` 的修复调用无法摆全所有背包**，触发贪心降级（`greedy_bag`），直接损失 `8–12` 格背包容量并迫使核心装备被丢进储物箱（Storage）。
2. **v1.1.9 静态谓词与继承链缺失（特别是工程师与合成装备）**：
   - [`static_rules.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/static_rules.py) 原实现仅检查单层脚本，未追踪 GDScript `extends` 继承链与 `super.checkItem()`，且缺失工程师核心充能谓词 `reacts_to_charges`（[`Overcharged.gd`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/oracle/decompiled_1.1.9/scripts/items/skills/Passives/Overcharged.gd) 等）、`can_block`、`has_startof_battle`、`can_modify_chance`、神灯 `isLamp` 以及运行时合成表 `is_crafted`。
3. **关键摆盘机制盲区（扑克牌有向无环链、空位星、魔药/石头袋动态星位）**：
   - **扑克牌链（[`DeckofCards.gd`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/oracle/decompiled_1.1.9/scripts/items/DeckofCards.gd) / [`Card.gd`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/oracle/decompiled_1.1.9/scripts/items/Card.gd)）**：所有扑克牌在开局关闭自身冷却，必须以 `Deck of Cards` 为唯一起点形成**不重复的单向链式触发**（`while nextCard and not nextCard in _item.cards`）。旧版两两协同打分把 `Card A <-> Card B` 二元闭环当作高分，导致 9 张牌的收割者牌组在长度 2 处断链（胜率仅 `18%`）。
   - **空位星（Empty Star，如 [`Spear.gd`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/oracle/decompiled_1.1.9/scripts/items/Spear.gd)、`Holy Spear`、`Halberd`、`ChessPiece`）**：要求前方星位必须是**有背包支撑但无物品占用的空格**，旧版解码器优先把所有支撑格填满，废掉了空位加成。
   - **动态星位**：魔药（[`Potion.gd`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/oracle/decompiled_1.1.9/scripts/items/Potion.gd) 4 向邻格连接）与石头袋（`Bag of Stones` 6 格邻接）在 `items.json` 中星位为空，旧几何评分完全忽略了魔药腰带/连喝体系。
4. **策略网络 2 通道输入视野盲区与训练-测试曝光偏差（Exposure Bias）**：
   - 原 [`RepairPolicy`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/repair_policy.py) 棋盘编码仅有 `2x7x9`（`has_bag, has_item`），看不到棋盘上哪里有加速包、哪里有已落位物品发射的星位需求、哪里需要留空。
   - 原 [`joint_policy.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/joint_policy.py) 局部修复样本随机挖去 $k$ 个任意大小物品，而冷启动推理按面积分层解码，导致放 `1x1` 配件时无法识别 `2x3` 主武器已锚定的星位。

---

## 2. 核心架构与算法升级（Stage A – Stage D）

### Stage A：v1.1.9 精确机制对齐、分层抗碎片化解码与有向算子
- **v1.1.9 静态谓词完备化（[`backpack_ai/static_rules.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/static_rules.py)）**：
  - 构建完整的 GDScript `extends_chain` 与 `_behavior_super` 递归解析，支持全部基类判断（[`is_abstract_type`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/static_rules.py#L43-L64)：`Bag`, `Bow`, `Card`, `ChessPiece`, `Food`, `ForestFriend`, `Goobert`, `Potion`）。
  - 补齐 `reacts_to_charges`、`can_block`、`has_startof_battle`、`can_modify_chance`、`hasInventoryDuration`、`inflicts_debuffs`、`isLamp`、运行时合成表 `is_crafted`，以及新增空位星判定函数 [`affects_empty`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/static_rules.py#L226-L240)。
  - 静态谓词门禁 [`tools/check_backpack_static_predicates.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/tools/check_backpack_static_predicates.py) 在 `13,503` 个背包对与 `163,828` 个星位对（共 `177,331` 项检查）上达到 **100% 零误差通过**。
- **快速重启背包求解器（[`_pack_bags`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L140-L209)）**：
  - 引入面积分桶排序、学习前缀轨迹恢复（Prefix Trail Recovery）、63-bit 位掩码快速包围盒 [`bounds`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L16-L27) 与多重启预算调度 `(300, 300, 400, 500, 700, 1000, 1800, 4000, 6000)`，将后期多包布局失败率从 `21.3%` 降至 **`0.0%`**。
- **面积分层解码与拓扑感知评分（[`Geometry`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L30-L137), [`repair`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L212-L320), [`improve`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L367-L448)）**：
  - 动态注入 `Potion` 与 `Bag of Stones` 星位掩码；在 [`Geometry.score`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L112-L137) 与 [`repair`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L212-L320) 中显式追踪从 `Deck of Cards` 出发的最长无环有向扑克链，并保护空位星格点。
  - 新增 `cluster`（将未激活协同的配件拉向核心锚点星位）与 `bag`（将高价值武器/物品移入 `Fanny Pack` / `Holdall` 等功能包）有向算子。

### Stage B：16 通道空间-关系策略网络与冷启动分层掩码训练
- **16 通道棋盘张量与 32 维物品特征（[`backpack_ai/repair_policy.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/repair_policy.py#L46-L185)）**：
  - 将棋盘表征升级为 `16×7×9`（包含背包支撑、物品占用、空可用格、加速包/战斗包/功能包图层、3 类星位发射密度图、3 类目标类型星位需求热力图、`wants_empty` 空位保护掩码、`Deck of Cards` 链尾热力图、占用物品频率与类型编码）。
  - 采用多尺度膨胀残差空间卷积（[`SpatialResBlock`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/repair_policy.py#L121-L131)）+ 全局棋盘上下文池化 + 物品-格点双线性交互（`xe * se`），同时完全向后兼容旧版 2 通道权重。
- **消除曝光偏差（[`backpack_ai/joint_policy.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/joint_policy.py#L84-L108)）**：
  - 在 `local` 修复训练中引入 50% **冷启动分层后缀掩码（Cold-Start Tier-Order Suffix Masking）**，使训练时的残局状态分布与测试时冷启动按面积分层落位完全一致。验证集 NLL 从 `~2.15` 显著降至 **`1.8192`**。

### Stage C & D：接触门控价值网络、自适应竞速预算与长局日志上限修复
- 在 [`backpack_ai/value.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/value.py#L46-L157) 中将边特征门控到真实几何接触并按接触度归一化；在 `round5/teacher` 32 个验证状态（141 个显著偏好对）上，升级后的 [`Geometry.score`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L112-L137) 达到了 **`80.85%` 的成对准确率（Pair Accuracy）** 与 **`2.91%` 的选择遗憾（Selection Regret）**。
- 在 [`backpack_ai/inference.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/inference.py#L51-L82) 中将搜索-竞速预算优化为初筛 `stages=(3,)` + 终选 `stages=(6, 16, 64)`，并在 [`backpack_ai/budget.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/budget.py#L20-L24) 中解除 `GDCoreEngine._formal_ev_gate = 25000` 对大后期超长高协同战斗的提前截断。

---

## 3. 实验验证结果（严格遵循同划分、同种子、纯冷启动协议）

### 3.1 28 状态快速开发集消融对比（3,584 场独立确认对战）

| 阶段 / 模型版本 | 总体胜率 (Overall) | 前期 (R1–R6) | 中期 (R7–R12) | 后期 (R13–R18) | 相对 R5 Control 提升 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `legacy_v4` (Stage 3 Cold v4) | `24.16%` | `40.47%` | `20.08%` | `15.80%` | `-8.68%` |
| `Round 5 Ranked` (`development-selected.json`) | `31.61%` | `46.56%` | `25.86%` | `25.61%` | `-1.23%` |
| `Round 5 Control` (`development-control.json`) | `32.84%` | `50.31%` | `25.78%` | `20.49%` | 基线 (`0.00%`) |
| **Stage A（v1.1.9 规则 + 抗碎片 LNS + 扑克链/空位星）** | **`37.92%`** | `50.62%` | `35.12%` | `26.82%` | **`+5.08%`** |
| **Stage B v2（+ 16 通道空间关系策略网络）** | **`39.29%`** | **`51.33%`** | **`35.85%`** | **`29.34%`** | **`+6.45%`（后期相对提升 `+43.2%`）** |

---

### 3.2 128 状态完整开发集评测（16,384 场独立确认对战）

对比报告：[`output/backpack_ai/round6/development-selected-full.json`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/round6/development-selected-full.json) vs [`output/backpack_ai/round5/development-selected-full.json`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/round5/development-selected-full.json)

| 评估维度 | Legacy v4 | Round 5 基线 | **Round 6 (本项目升级后)** | 人类原盘参考 (Human) | **Round 6 vs Round 5 净提升** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **总体胜率 (128 states, 16,384 fights)** | `23.50%` (3850) | `37.12%` (6082) | **`41.42%` (6786)** | `50.07%` (8204) | **`+4.30%` (+704 胜，95% CI `[+2.76%, +5.87%]`)** |
| **前期回合 (R1–R6, 5,504 fights)** | `32.49%` (1788) | `44.91%` (2472) | **`48.33%` (2660)** | `50.42%` (2775) | **`+3.42%`（距人类仅差 `2.09%`）** |
| **中期回合 (R7–R12, 5,504 fights)** | `23.15%` (1274) | `39.92%` (2197) | **`43.84%` (2413)** | `51.53%` (2836) | **`+3.92%`** |
| **后期回合 (R13–R18, 5,376 fights)** | `14.66%` (788) | `26.28%` (1413) | **`31.86%` (1713)** | `48.23%` (2593) | **`+5.58%`（95% CI `[+2.86%, +8.46%]`，相对提升 `+21.2%`）** |

#### 按职业（Player Class）全量对比（128 状态）

| 职业 (Character) | Legacy v4 | Round 5 基线 | **Round 6 (Ours)** | 人类参考 (Human) | **Round 6 vs Round 5** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **游侠 (Ranger)** | `28.65%` | `42.49%` | **`50.52%`** | `56.60%` | **`+8.03%`** |
| **狂战士 (Berserker)** | `23.61%` | `36.59%` | **`42.93%`** | `54.38%` | **`+6.34%`** |
| **工程师 (Engineer)** | `12.98%` | `21.14%` | **`26.43%`** | `47.44%` | **`+5.30%`（相对提升 `+25.1%`）** |
| **火焰魔导士 (Pyromancer)** | `21.53%` | `38.28%` | **`43.36%`** | `49.31%` | **`+5.08%`** |
| **收割者 (Reaper)** | `21.22%` | `37.93%` | **`41.15%`** | `46.92%` | **`+3.21%`** |
| **冒险家 (Adventurer)** | `30.12%` | `40.08%` | **`42.89%`** | `50.51%` | **`+2.81%`** |
| **魔法师 (Mage)** | `25.65%` | `43.01%` | `42.49%` | `45.31%` | `-0.52%` |

---

## 4. 工程门禁与可复现产物清单

- **单元测试**：`python -m unittest discover -s backpack_ai/tests -v` —— **71 / 71 全部通过**。
- **静态谓词门禁**：[`output/backpack_ai/round6/static-predicate-gate.json`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/round6/static-predicate-gate.json) —— `passed: true, comparisons: 13503, errors: []`。
- **模型权重**：
  - 16 通道空间-关系策略网络：[`output/backpack_ai/checkpoints/layout-policy-round6-best.pt`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/checkpoints/layout-policy-round6-best.pt)（对应 [`output/backpack_ai/checkpoints/joint-round6-v3.pt`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/checkpoints/joint-round6-v3.pt)）
  - 接触门控价值网络：[`output/backpack_ai/checkpoints/value-round6.pt`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/checkpoints/value-round6.pt)
- **评测报告**：
  - 28 状态 Stage A 评测：[`output/backpack_ai/round6/development-stageA-28.json`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/round6/development-stageA-28.json)
  - 28 状态 Stage B v2 评测：[`output/backpack_ai/round6/development-stageB-v2-28.json`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/round6/development-stageB-v2-28.json)
  - 128 状态完整开发集评测：[`output/backpack_ai/round6/development-selected-full.json`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/round6/development-selected-full.json)
