# 《背包乱斗》(Backpack Battles) 摆盘 AI 深度诊断与下一代架构开发计划

## 1. 目标与背景说明

本项目旨在基于 1:1 逆向真值战斗模拟器（[`gd_core`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/gd_core) / [`gd_core_py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/gd_core_py)）与 Steam 高段位人类对局快照（[`shards/`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/shards)，1.1.9 版本，目前已接入 52,924 局，其中 `rating >= 300` 共 17,978 局、162,045 个训练回合），构建在**无坐标冷启动（Cold-Start）**条件下达到或超越人类高段位水平的摆盘 AI。

在第五轮（[round5_report.md](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/docs/round5_report.md)）中，完整 128 开发库存的独立评测胜率从 v4 的 `23.50%` 提升至 `37.12%`（`+13.62pp`），但距离人类原盘（`50.07%`）仍有 **`-12.95pp`** 的显著差距。尤其如用户所指出的，**随着回合推进、背包与物品数量增多，AI 胜率出现断崖式崩塌**：

| 回合区间 | 样本数 | 平均物品数 | 平均背包数 | AI 胜率 | 人类原盘胜率 | 配对差距 (AI − 人类) | 8 强战斗筛选平均完成场数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R1 ～ R6（前期）** | 43 | 17.1 | 5.7 | **44.91%** | 50.42% | **−5.51pp** | 61.2 场（93% 完成 64 场） |
| **R7 ～ R12（中期）** | 43 | 29.8 | 10.9 | **39.92%** | 51.53% | **−11.61pp** | 45.2 场（56% 完成 64 场） |
| **R13 ～ R18（后期）** | 42 | **44.3** | **17.0** | **26.28%** | 48.23% | **−21.95pp** | **14.7 场（64% 仅完成 8 场！）** |
| **Engineer（工程师专项）** | 18 | 31.4 | 11.2 | **21.14%** | 47.44% | **−26.30pp** | — |

通过对游戏底层机制与本地代码、实测日志的逐行审计，我们定位到了导致后期胜率崩塌、高段位加权无效、教师蒸馏与价值模型失效的 **6 个根本性缺陷**，并据此制定本推翻重做与系统升级计划。

---

## 2. 游戏核心机制：决定后期摆盘强度的五大要素

结合联网规则调研与 [`gd_core`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/gd_core) 源码逆向分析，《背包乱斗》后期（R13～R18）与前期最大的区别在于：**前期是“单点数值叠加”，后期是“拓扑网络与乘区引擎”**。决定后期摆盘强度的核心要素按权重排序如下：

1. **特殊背包（Special Bags）的精确宿主分配（乘区放大器）**
   - 后期平均有 17 个背包，其中包含大量特效包：`Fanny Pack`（腰包，每个提供 +10% 冷却加速，核心主武器横跨 3～4 个腰包即 +30%～40% 攻速）、`Ranger Bag`（游侠包，赋予暴击率）、`Berserker Bag`（狂战包，延长狂热时间 30% 并提供战怒加成）、`Stamina Sack`（耐力包）、`Protective Purse`（护身钱袋，开局护盾）、`Potion Belt`（药水腰带，喝药触发增益与净化）、`Vineweave Basket`（藤织篮，自然系加速）、`Engineer Bag 2` / `Engineer Box`（齿轮与充能加成）。
   - **致命红线**：如果把无需冷却的被动饰品塞进 `Fanny Pack`，而把核心主武器（如 `Eggscalibur`、`Holy Spear`、`Halberd`）放在普通 `Leather Bag` 里，战力直接折损 40% 以上。
2. **核心引擎（Build Engine）的高密度多星标拓扑聚拢**
   - 后期阵容围绕 1～2 件核心神话/传说装备运转：
     - **触发型核心**：如 `Eggscalibur`（圣剑锅，12 个星标格，每次攻击触发周围所有 `Food` 的冷却效果并按食物数加伤）、`Goobert` 家族（黏黏，被周围物品激活 5/6 次触发特效）、`Mana Orb`（魔法球，周围物品激活充能，满蓝全屏释放）、`Bloodthorne` / `Hungry Blade` / `Djinn Lamp`（神灯，对准主力武器加攻）。
     - **空置格敏感型核心（`affectsEmpty`）**：如 `Spear`、`Holy Spear`（神圣长矛，前方 4 个星标格每有 1 个**空置背包格**或 `Holy` 物品，每次攻击摧毁 6 点护甲并净化减益）、`Halberd`（长戟，空置星标格与格挡物品同享破甲收益）、`ChessPiece`（国际象棋棋子）。如果把非神圣垃圾物品塞在 `Holy Spear` 枪尖前的背包格里，长矛直接报废。
3. **跨物品链式传导机制（Chains & Directed Paths）**
   - **食物异种加速网（[`Food.gd`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/gd_core/Food.gd)）**：任何 `Food` 的星标照射到**不同名称**的另一种 `Food`（`item.hasType(Type.Food) and item.descriptor != descriptor`）时，冷却加快 10%。后期 8～12 个食物通过“香蕉-蓝莓-奶酪-菠萝”交错网格摆放，可实现全员 +40%～60% 极速充能与回耐。
   - **工程师电流传导链（`Battery` / `Charge Splitter` / `Cog` / `Resistor` / `Coil`）**：工程师的核心机制是通过 `send_charge` 沿着定向路径格传导电流，激活沿途所有具备 `onChargeReceived` / `onChargeEnteredCell`（即 `reacts_to_charges()`）的组件，以及齿轮（`Cog`）相邻合成件（`is_crafted()`）叠甲。
   - **药水纵向串联链（[`Potion.gd`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/gd_core/Potion.gd)）**：药水星标固定在瓶口正上方（`Vector2.UP`），喝下底层药水会白嫖触发正上方药水的效果而不消耗其充能；配合 `Potion Belt` 可瞬间爆发。
   - **扑克牌接龙链（[`Card.gd`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/gd_core/Card.gd)）**：所有扑克牌必须从 `Deck of Cards`（牌堆）出发首尾相连成链（`chainPosition` 递增），未连入牌堆链的扑克牌在战斗中**永远不会翻开生效**。
4. **耐力（Stamina）与魔法（Mana）供需平衡及主动储物箱（Storage）取舍**
   - 武器每次攻击消耗耐力；若多把高耗耐武器同时上场导致 `out_of_stamina_count` 飙升，主武器会因缺耐哑火，此时将低效副武器放入 `storage` 反而能提升胜率。

---

## 3. 现有系统深度诊断：为什么后期胜率断崖式下跌？

我们对 [`backpack_ai/`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai) 代码与 `round5` 产物进行了定量实证分析，发现了 **6 个根本性缺陷**：

> [!CAUTION]
> **实证反常现象**：在 R13～R18 的 42 个开发库存上，现有 AI 摆出盘面的启发式得分 `Geometry.score` 平均为 **`256.1`**，反而**高于人类原盘的 `246.8`**（在 Engineer 职业上 AI 为 `169.3` 高于人类的 `162.8`），但 AI 实测胜率却比人类低 **`21.95pp`**（Engineer 低 **`26.30pp`**）！这证明现有系统的静态评估、策略表征与搜索筛选存在严重失真。

### 根因一：静态规则解析器 [`static_rules.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/static_rules.py) 存在大片盲区，导致核心流派被当成“无联动白板”
1. **未解析继承链（`extends_chain`）**：
   [`predicate()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/static_rules.py#L15-L21) 只读取 `item_db[source]['behavior']['methods'][method]`，完全忽略了 `extends_chain` 與 [`linkage.inherited`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/simulator/extract_linkage.py)。
   - 结果：所有食物子类（`Banana`, `Blueberries`, `Garlic`, `Cheese`, `Pineapple`, `Carrot`, `Chili Pepper`）继承自 [`Food.gd`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/gd_core/Food.gd) 的异种食物加速谓词全部返回 `None`！
   - 结果：狂战/游侠后期核心神话武器 **`Eggscalibur`（圣剑锅）** 继承自 [`Pan.gd`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/gd_core/Pan.gd) 的食物加成谓词返回 `None`！在真实案例 `Berserker R13`（人类胜率 76% vs AI 18%）中，人类在 `Eggscalibur` 周围摆了 10 个食物，而 AI 因为不知道圣剑吃食物，在它周围摆满了长笛、客户卡、匕首。
   - 结果：所有国际象棋子类（`Black Knight`, `White Knight` 等）继承自 `ChessPiece.gd` 的谓词全部返回 `None`。
2. **关键静态描述符查询未收录**：
   - `item.reacts_to_charges()`（[`Battery`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/gd_core_items/Battery.gd)、[`Charge Splitter`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/gd_core_items/ChargeSplitter.gd) 等工程师全套闪电星标）未实现，导致 **Engineer 全职业电路星标 100% 返回 `None`**！
   - `item.has_startof_battle()`（`Piggybank` 存钱罐、`Repeater`、`Echoing Battlecry`）、`item.can_block()`（`Amulet of Steel`、`Shield of Valor`、`Moon Shield`、`Sun Shield`、`Halberd`）、`item.can_modify_chance()`（`Amulet of Fortune`、`Lucky Piggy`、`Fedora`）、`item.hasInventoryDuration()`（`Time Melting`、`Puzzlebag J`）、`item.inflicts_debuffs()`（`Puzzlebag Z`）、`item.has_tag(...)` / `item.is_a(...)` / `item.has_script(...)` 全部返回 `None`！
   - `item.is_crafted()`（`Cog` 齿轮、`Anvil` 铁砧）依赖于目标实例属性 `entry.get('crafted')`，但 [`valid_target(source, target)`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L52-L56) 只传了物品名称字符串而非实例 `entry`，导致铁砧和齿轮完全失明！
3. **动态星标几何（`script_affected`）与空置格机制（`affectsEmpty`）缺失**：
   - 所有 16 种药水（[`Potion.gd`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/gd_core/Potion.gd)）与 `Bag of Stones`（[`BagofStones.gd`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/gd_core/BagofStones.gd)）在 `runtime_data()` 中的 `affected` 为空 `{}`（因其星标由 `getAffectedCellsAfterRotate_primary` 动态生成，指向正上方 `Vector2.UP`），导致 AI 完全不知道药水串联机制！
   - [`Geometry.score()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L87-L92) 仅对 `script == 'Spear.gd'` 计入了空置格加分，漏掉了后期的 **`Holy Spear`（神圣长矛）** 与 **`Halberd`（长戟）**，导致 AI 疯狂拿非神圣杂物堵死神圣长矛的枪口（如案例 `Engineer R17` 中人类胜率 77%，AI 堵死神圣长矛且神灯照错目标，胜率 **0.00%**）！

### 根因二：策略网络 [`RepairPolicy`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/repair_policy.py) 存在严重的空间特征失明（Spatial Blindness）
查看 [`encode()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/repair_policy.py#L18-L44) 与 [`RepairPolicy.forward()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/repair_policy.py#L69-L79)：
1. **棋盘张量 `board` 只有 `2 × 7 × 9` 的二值（0/1）掩码**：
   - 通道 0 仅表示“有无背包（0或1）”，通道 1 仅表示“有无物品（0或1）”。
   - 在 R13～R18（17 个背包、44 个物品）时，棋盘上 50+ 个格子全是 `1`。卷积分支 `self.board(board)` **完全看不出哪几格是 +10% 攻速的 `Fanny Pack`（腰包），哪几格是 `Ranger Bag`（游侠包），哪几格是普通 `Leather Bag`（皮包）**！
   - 同时，`board` 上**没有任何星标热力图通道**，模型在放置下一个物品时，根本看不见棋盘上哪些格子正被已放置武器的黄星照射！
2. **动作打分头（Action Head）只看左上角单格 `(r, c)`，不看旋转后的实际占格（Footprint）与实际触发的联动增量（$\Delta$ Synergies）**：
   - [`RepairPolicy.forward()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/repair_policy.py#L77-L79) 用 `query[b, n, 63, 2*dim+2]` 对每个锚点 `(r, c)` 直接线性投影出 4 个旋转方向的 logit。
   - 一个 $1 \times 4$ 的长矛或 $2 \times 3$ 的大件在 `(r, c)` 旋转 0° 和 90° 时覆盖的背包格子与星标天差地别，但模型的 `query` 输入里既没有聚合该旋转占格区域的特征，也没有显式传入“将物品 $i$ 以 $(r, c, \text{rot})$ 放置能激活多少有效背包加成与双向星标联动”的动作级特征（Action-Conditioned Features）！

### 根因三：自回归解码与装包在大库存（40+ 物品 / 15+ 背包）下频繁崩溃与碎片化
我们对 15 个 R13～R18 开发库存进行了 75 次 `policy` 冷启动构造实测：
1. **策略摆包死胡同（Dead-End）率极高**：[`_pack_bags()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L115-L125) 用贪心无回溯的 `policy.choose_next` 逐个放包，在 15～19 个背包的紧密拼图下，**60%～100% 的尝试在中途卡死（放不下剩余的包）**，直接丢弃已摆好的包并退化为不看策略的纯几何矩形紧凑度回溯！
2. **策略摆物品无优先级约束，导致 21.3% 构造直接报废（返回 `None`）或把核心大件挤入储物箱**：
   - 在 [`repair()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L178-L186) 的 `policy` 分支中，`choose_next` 将所有未放置的 `rest` 物品（从 1 格的小石头到 4～6 格的核心大武器）混在一个扁平池里做 `temperature=0.65` 的 Gumbel 采样，甚至在每一步都把 `scores[i, 252]`（直接扔进储物箱）加入采样池！
   - 结果：1 格小物品优先把背包切割得支离破碎，等到最后放 4～6 格的必选武器或核心盾牌/神灯（如实测中的 `Frozen Buckler`、`Oil Lamp`、`Djinn Lamp`）时，已无连续空位，导致触发 [`any(entries[i]['id'] in geo.required for i in storage)`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L207) 直接返回 `None` 报废（占比 **21.3%**），或者把核心大件直接丢进储物箱！

### 根因四：[`shortlist()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L234-L260) 全局排序截断了 76% 的策略候选，且大邻域搜索算子（LNS）在后期粒度过小
1. **策略通道被 `shortlist` 扼杀**：[`improve()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L347) 原本按 `quotas={'policy': 6, 'heuristic': 5, 'random': 5}` 生成了 16 个候选，但在进入 [`inference.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/inference.py#L100) 的 `shortlist(..., count=8)` 时（未启用价值模型），`shortlist` 直接用残缺的 `geo.score(x)` 全局排序！因为 `heuristic` 分支本来就是贪心最大化 `geo.score` 的，它在 `shortlist` 中把 `policy` 候选全部挤掉——实测 R13～R18 进入 8 强战斗筛选的 336 个候选中，**`heuristic` 占了 245 个（73%），而 `policy` 只剩 81 个（24%，平均每库存不到 2 个）**！
2. **LNS 局部算子在大盘面下无法跳出局部最优**：在 44 个物品的后期盘面中，[`improve()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L307-L322) 的 `move`/`swap`/`cluster` 每次只随机拆 1～6 个物品，且先摆死背包再摆物品，背包布局从不随核心武器联动需求而协同调整。

### 根因五：后期战斗模拟耗时长，导致 30 秒预算内 64% 的后期库存只打了 8 场就草率选盘
- 后期回合（R13～R18）物品多、触发事件多，单场 [`GDCoreEngine`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/simulator/gd_core_engine.py) 模拟耗时是前期的 3～4 倍。
- 在 [`evaluate_search()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/stage4.py#L261)（单库存 30 秒预算）中，实测 R13～R18 的 42 个库存里，**27 个库存（64.3%）在 `race(stages=(8, 24, 64))` 中仅完成第 1 阶段（每候选 8 场）就耗尽时间预算**！8 场伯努利试验的标准误高达 $\pm 17.7\%$，从 8 个候选中靠 8 场对局挑优胜者具有极大的随机噪声。

### 根因六：价值网络 [`LayoutValue`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/value.py) 架构与训练目标缺陷，导致验证集排序准确率仅 45.4%（低于随机）
查看 [`train-value.log`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/round5/train-value.log) 与 [`value.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/value.py#L40-L55)：
1. **绝对胜率 BCE 损失导致严重的“背库存 ID 过拟合”**：[`train_value()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/combat_training.py#L398) 同时优化绝对胜率 `F.binary_cross_entropy_with_logits(prediction, targets)` 与成对排序损失，且仅有 128 个训练库存。模型拥有 532 个物品的 64 维 Embedding，只需记住“包含某几件物品 ID 的库存胜率高”，就能将训练损失降下去，而完全不学同一库存内不同摆放的边特征差异！结果验证集 BCE 从第 1 轮的 `0.646` 恶化到第 30 轮的 `0.808`，成对排序准确率僅 `45.39%`。
2. **全连接消息传递与 $\frac{1}{N}$ 均值池化淹没了后期有效联动信号**：[`LayoutValue.forward()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/value.py#L46-L54) 在所有 $N \times N$ 物品对之间传递非零消息 `tanh(source(x_i) + target(x_j) + edge(e_ij))`，并除以总物品数 $N$。在后期 $N=45$ 时，40+ 个无接触物品对产生的全连接背景噪声完全淹没了少数几个关键星标/背包接触边！

---

## 4. 架构重构与开发方案（Round 6 设计蓝图）

针对上述六大根因，我们制定以下四个核心模块的推翻重做与升级方案：

```mermaid
flowchart TD
    subgraph M1["模块一：全覆盖静态语义与几何引擎 (static_rules.py & lns.py)"]
        A1["补全 extends_chain 继承链方法解析<br/>(Food / Pan / ChessPiece / Card / Potion)"]
        A2["补全全量描述符与实例谓词<br/>(reacts_to_charges / can_block / has_startof_battle / is_crafted 等)"]
        A3["动态星标几何注入与空置格机制<br/>(Potion/BagOfStones 动态星标 + HolySpear/Halberd affectsEmpty + 工程师电流链)"]
    end

    subgraph M2["模块二：空间-关系感知动作价值策略网络 (Spatial-Relational Policy v3)"]
        B1["16 通道富语义棋盘张量 (16x7x9)<br/>(背包加成类型热力图 + 四色有效星标期待图 + 空置需求掩码)"]
        B2["Footprint & Delta-Synergy 动作特征头<br/>(对每个候选放置 (i, r, c, rot) 精确提取占格特征与双向新增联动数)"]
        B3["先核心后配件的分层自回归解码 + 束搜索回溯摆包<br/>(消除 21.3% 构造崩溃与大件误入储物箱)"]
    end

    subgraph M3["模块三：核心驱动的协同大邻域搜索与高效竞速 (Synergy-Driven LNS & Racing)"]
        C1["背包-核心协同重排算子 (Core-Centric Repack)<br/>(将 Fannypack/职业包优先锚定在核心武器/引擎周围)"]
        C2["保留通道配额的 Shortlist + 常见无差异早停/Successive Halving 预算优化<br/>(解决后期 64% 仅完成 8 场的评估瓶颈)"]
    end

    subgraph M4["模块四：纯相对偏好稀疏图注意力价值模型与在线前缀修复训练 (Training Loop)"]
        D1["移除绝对 BCE 损失 + 仅在物理接触/星标边上传播的 GATv2 价值网络<br/>(消除库存 ID 过拟合与 N=45 噪声稀释)"]
        D2["Student-Prefix DAgger 教师纠错 + 战斗配对优势加权训练 (AWR)<br/>(在学生冷启动真实前缀与失败后期盘面上针对性搜素与蒸馏)"]
    end

    M1 --> M2
    M1 --> M3
    M2 --> M3
    M3 --> M4
    M4 -.->|迭代闭环| M2
```

---

### 模块一：全覆盖静态语义与几何引擎（[`static_rules.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/static_rules.py) & [`lns.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py)）

#### [MODIFY] [static_rules.py](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/static_rules.py)
1. **支持继承链方法查找（`extends_chain`）与 `_behavior_super`**：
   - 当 `item_db[source]['behavior']['methods']` 中不存在目标方法（如 `canAffect`）时，沿 `item_db[source]['behavior']['extends_chain']` 依次在 `item_db` 同名基类及 [`engine.behavior.CLASS_METHODS`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/engine/behavior.py)（含 `Food`, `Pan`, `Potion`, `Card`, `ChessPiece`, `Goobert`, `Bag`, `Weapon`）中查找基类实现。
   - 支持 [`Food.gd`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/gd_core/Food.gd) 的 `item.hasType(Type.Food) and item.descriptor != descriptor`（即 `source != target` 的异种食物判定）。
   - 支持 [`Card.gd`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/gd_core/Card.gd) 的扑克牌链式判定（`Deck of Cards` $\to$ `Card` $\to$ `Card`）。
2. **补全全部 21 类未解析的静态描述符谓词与实例属性谓词**：
   - 将 [`predicate(item_db, source, target, color=0, bag=False, source_entry=None, target_entry=None)`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/static_rules.py#L15) 扩展为可选接收实例字典 `target_entry`：
     - `is_crafted()`：当传入 `target_entry` 时直接返回 `bool(target_entry.get('crafted', False))`（解决 `Cog` 齿轮与 `Anvil` 铁砧的精确联动识别）。
     - `reacts_to_charges()`：对齐原版 `Item.gd`，检查目标是否具备 `onChargeReceived` 或 `onChargeEnteredCell` 方法（全面打通 **Engineer** 电池 `Battery`、分电器 `Charge Splitter` 与所有导电组件 `Resistor`/`Coil` 的闪电星标）。
     - `can_block()`：检查 `int(data.get('gained_stacks', 0)) & 1` 或方法重写 `canBlock` returning `True`（打通 `Amulet of Steel`, `Shield of Valor`, `Moon Shield`, `Sun Shield`, `Full Body Protection`, `Halberd`）。
     - `has_startof_battle()`：检查 `onCombatStart` 方法存在性或 `start_of_battle` 标签（打通 `Piggybank`, `Repeater`, `Echoing Battlecry`）。
     - `can_modify_chance()`：检查 `chance` 相关 `named_params` 或 `canModifyChance`（打通 `Amulet of Fortune`, `Lucky Piggy`, `Fortunas Kiss`, `Fedora`）。
     - `hasInventoryDuration()` / `inflicts_debuffs()` / `isRangedWeapon()` / `isMeleeWeapon()` / `has_tag(Tag.X)` / `has_script(X)` / `is_a(XDescriptor)` / `is_class_item(Class)`：逐一对照 `oracle/Items/Item.gd` 与 `ItemDescriptor.gd` 精确实现，并通过全量（`519 × 519 × 5`）真值一致性门控测试。

#### [MODIFY] [lns.py](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py)
1. **注入动态脚本星标几何（`script_affected`）与工程师电流路径（`chargeCells`）**：
   - 在 [`Geometry.positions()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L33-L46) 中：
     - 对所有继承自 `Potion` 的药水，按 [`Potion.gd`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/gd_core/Potion.gd#L75-L82) 的精确旋转公式补充 `color=0` 的瓶口上方星标格；
     - 对 `Bag of Stones`，按 [`BagofStones.gd`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/gd_core/BagofStones.gd#L12-L13) 补充旋转后的上方/下方直线格；
     - 对包含 `send_charge`（`Battery`, `Charge Splitter` 等）的物品，提取其 `chargeCells` 旋转路径掩码，用于评估导电路径覆盖。
2. **通用化空置格加成（`affectsEmpty`）与负面星标区分**：
   - 将 [`Geometry.score()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L87-L92) 中硬编码的 `Spear.gd` 升级为通用 `affects_empty(db, item_id, color)` 检查（覆盖 `Spear`, `Holy Spear`, `Halberd`, `ChessPiece` 等全部具有 `affectsEmpty -> True` 的物品），对 `Holy Spear` 前方的空置背包格给予与神圣物品同等的破甲权重，严禁垃圾物品堵枪口。
   - 区分背包类型的战略价值权重（如 `Fanny Pack` 加速包对高 DPS/高频触发核心的权重高于普通 `Price` 权重；`Potion Belt` 优先容纳药水；`Ranger Bag` / `Berserker Bag` 优先容纳高伤武器或高频狂热件）。

---

### 模块二：空间-关系感知动作价值策略网络（[`repair_policy.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/repair_policy.py) & [`joint_policy.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/joint_policy.py) 推翻重做为 `v3`）

当前 [`RepairPolicy`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/repair_policy.py) 在后期失效的核心原因是“看不见背包类型、看不见棋盘星标、看不见候选动作放置后的占格与联动增量”。我们将设计 **`autoregressive-joint-repair-v3`**（保留 `v1`/`v2` 兼容读取）：

#### [MODIFY] [repair_policy.py](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/repair_policy.py)
1. **将棋盘表征从 `2 × 7 × 9` 升级为 `16 × 7 × 9` 富语义空间特征图**：
   - `ch 0`: 已放置背包支撑掩码（`support`）
   - `ch 1`: 已放置普通物品占格掩码（`filled`）
   - `ch 2`: 空闲可用背包格掩码（`support & ~filled`）
   - `ch 3..8`: **背包特效热力图**（分别编码该格上的背包是否提供：冷却加速 `Fanny Pack/Vineweave/Scholar`、暴击/伤害 `Ranger/Berserker`、耐力/护盾 `Stamina/Purse`、药水加成 `Potion Belt`、工程师加成 `Engineer Bag/Box`、特殊祭坛/拼图包 `Altar/Puzzlebag`）
   - `ch 9..12`: **已放置物品的四色星标需求场**（当前已摆在场上的物品，其 Primary / Secondary / Tertiary / Lightning 星标照射在每个格子 `(r, c)` 上的累计重要性权重）
   - `ch 13`: **空置格保护掩码（`affectsEmpty` 场）**（标记哪些格子正被 `Spear` / `Holy Spear` / `Halberd` 的空置星标照射，提醒网络不要用无关杂物覆盖）
   - `ch 14..15`: 已放置物品的冷却频率场（`1 / cd`）与类型标记场（如 `Food` / `Weapon` 分布）
2. **引入候选动作级特征（Action-Conditioned Footprint & $\Delta$-Synergy Features）**：
   - 过去模型对 `(i, r, c, rot)` 打分只看锚点 `(r, c)` 的特征。现在，利用 63-bit 位运算（Bitmask），我们可以极速（C/NumPy 矢量化，单步 $<0.3\text{ms}$）为每个合法动作 `(i, r, c, rot)` 计算 **8 维精确动作特征**：
     1. **旋转占格聚合特征**：对物品 $i$ 在 `(r, c, rot)` 下实际占用的所有格子 `p.mask`，从 CNN 输出的 `spatial` 特征图上做 **Footprint Masked Mean Pooling**（而非仅取左上角单格 `(r, c)`）！
     2. **显式联动增量向量 $\Delta\text{Synergy}(i, p)$**（直接喂入 Action MLP）：
        - `bag_synergy`：该动作落入有效特效背包（`valid_target(bag, i, bag=True) is True`）的格数与加速收益；
        - `outgoing_valid_stars`：物品 $i$ 在位置 $p$ 的星标点亮场上已有物品的有效黄星数；
        - `incoming_valid_stars`：场上已有物品点亮物品 $i$ 在位置 $p$ 的有效黄星数；
        - `empty_star_gain_or_loss`：物品 $i$ 自身获得的 `affectsEmpty` 空置格数，减去它堵死场上已有 `Spear`/`Holy Spear` 空置星标的惩罚；
        - `bounding_box_compactness`：放置后连通区域紧凑度变化。
3. **强制分层解码（Tiered Autoregressive Decoding）与轻量回溯装包**：
   - **消除 21.3% 构造崩溃与大件被挤入储物箱的问题**：
     - 在解码普通物品时，将未放置物品分为三个优先级梯队（Tier）：
       - **Tier 0（必选与核心大件）**：`id in geo.required` 或占格面积 $\ge 4$ 且 `importance` 排名前列的主力武器/核心引擎；
       - **Tier 1（中坚联动件）**：占格面积 $\ge 2$ 或具有星标/特效的常驻物品；
       - **Tier 2（1 格填充小件与可选挂件）**。
     - `choose_next` 严格按 Tier 顺序推进（同 Tier 内部由策略网络自由决定先后顺序与位置），且在棋盘仍有合法位置时**禁止在正常构造步中采样 `action=252`（丢入储物箱）**（主动储物箱交由专门的耐力反事实分支探索）。
   - **消除策略摆包 Dead-End**：在 [`_pack_bags()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L111-L145) 中，不再使用跑不通就全盘丢弃的单步贪心，而是将 `policy` 预测的背包位置概率作为树搜索回溯（`visit`）的**分支排序先验（Policy-Guided Backtracking）**，既保证 100% 装下所有 15～19 个背包，又遵循高段位人类的背包拓扑分布（如把腰包聚在中心、皮包放外围）！

---

### 模块三：核心驱动的协同大邻域搜索与高效战斗竞速（[`lns.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py), [`budget.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/budget.py), [`inference.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/inference.py)）

#### [MODIFY] [lns.py](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py)
1. **新增“核心驱动（Core-Centric）与链式簇（Chain-Cluster）”大邻域重排算子**：
   - 在后期 44 个物品的盘面中，除了原有的 `move` / `swap` / `cluster` / `bag` / `storage` 外，新增两个针对后期高密度盘面的强力算子：
     - **`core_neighborhood`（核心邻域重构）**：选中 1 个高重要性核心物品（如 `Eggscalibur`, `Holy Spear`, `Goobert`, `Mana Orb`, `Battery`），将其周围切比雪夫距离 $\le 2$ 内的非核心物品全部拆下，优先从全盘抽调能点亮该核心黄星的契合物品（如把散落在角落的 `Food` 全部抽调到 `Eggscalibur` 周围）重新紧密装填！
     - **`bag_core_align`（特殊背包与主武器对齐）**：检测当前盘面中 `Fanny Pack` / `Ranger Bag` / `Berserker Bag` 是否被低价值物品占用；若是，拆下其上的普通物品，优先将主武器/高频核心移入加速包，再重排剩余物品。
2. **修复 [`shortlist()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/lns.py#L234-L260) 抹杀 `policy` 通道的缺陷**：
   - 在 `shortlist` 从 16 个候选缩减至 8 个战斗候选时，增加 **`proposal_family` 最低保额机制**（例如当存在 `policy` 候选时，至少保留 Top-3 `policy` 候选与 Top-3 `heuristic`/价值候选进入战斗实测），防止 `heuristic` 凭虚高的静态分垄断全部战斗名额。

#### [MODIFY] [budget.py](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/budget.py) & [inference.py](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/inference.py)
1. **自适应时间分配与细粒度 Successive Halving 竞速**：
   - 针对后期回合（`round >= 13` 或 `len(items) >= 35`）单场模拟耗时长的特点：
     - 将竞速阶段 `stages` 从粗粒度的 `(8, 24, 64)` 调整为 **`(6, 14, 28, 64)`**（或 `(8, 16, 32, 64)`）：在第 1 阶段（6～8 场）后先淘汰垫底的 3/8（保留 5 个），第 2 阶段（14～16 场）淘汰至 3 个，第 3 阶段（28～32 场）决出前 1～2 名。
     - 这样在相同模拟总场次预算下，头部候选在 R13～R18 能打满 **24～32 场**（而非现在的 8 场），将选盘标准误降低一半！
   - **模拟器诊断反馈（Combat Diagnostics Feedback）驱动第二轮 LNS**：
     - [`battle()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/budget.py#L25-L27) 已经返回了 `out_of_stamina_count`（耐力耗尽次数）与 `activations`！
     - 在 [`_solve_lns()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/inference.py#L103-L122) 的 `feedback` 阶段，如果初步战斗发现 `out_of_stamina_count` 偏高（例如场均缺耐 $\ge 3$ 次），第二轮 `improve` 自动提高 `storage`（将低性价比副武器放入储物箱）与回耐食物聚拢的采样权重！

---

### 模块四：稀疏图注意力价值模型与“在线前缀修复 + 配对优势加权”训练范式（[`value.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/value.py), [`combat_training.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/combat_training.py), [`round5.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/round5.py)）

为什么第五轮中“高段位加权”、“25% 教师蒸馏”和“新价值模型”都没有带来额外提升？
1. **因为现有的蒸馏只是把人类原盘重复塞进训练集**：如 [round5_report.md](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/docs/round5_report.md) 所述，128 个训练教师里有 126 个直接保留了人类原盘，且训练时是在**人类原盘的局部随机挖洞（Random Masking）**上做恢复。这存在着经典的**模仿学习分布偏移（Covariate Shift / Exposure Bias）**：训练时模型看到的 `active` 上下文全都是“人类摆得完美无缺的半成品盘面”，而测试冷启动时模型面对的是“自己一步步从空盘摆出来的、带有次优背包和位置偏差的前缀盘面”！
2. **下一步最有效的训练方式**：**推翻单纯的“人类原盘重采样”，转向【富语义动作特征预训练 + 在线冷启动探索优势加权（Combat Advantage-Weighted Regression / Prefix-Repair DAgger） + 纯相对偏好稀疏价值网络】**！

#### [MODIFY] [value.py](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/value.py) & [combat_training.py](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/combat_training.py)
1. **纯相对偏好损失（Pure Intra-Inventory Listwise / Pairwise Ranking Loss）**：
   - **彻底移除 [`train_value()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/combat_training.py#L398) 中的绝对胜率 `BCE(prediction, targets)` 损失项**！价值模型的唯一职责是在**同一库存的不同候选布局之间排序**，绝不允许模型通过背诵物品 ID 来拟合库存基础胜率。
2. **稀疏接触边消息传递（Sparse Contact Graph Attention）**：
   - 在 [`LayoutValue.forward()`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/value.py#L46-L54) 中，不再让全图所有 $N \times N$ 节点对互相发消息并除以 $N$；
   - 改为**仅在存在真实几何关联的边**（星标重叠 `star > 0`、背包覆盖 `bag_overlap > 0`、相邻 `manhattan == 1`、同行同列 `related_columns` 或全局光环 `global`）上传播注意力加权消息，并使用度归一化 + 残差门控！这样无论盘面有 15 个物品还是 50 个物品，每个物品只聚合其真实作用的邻居信号，彻底解决后期 $N=45$ 时的信号稀释问题。

#### [MODIFY] [joint_policy.py](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/joint_policy.py) & [stage4.py](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/stage4.py)
1. **后期回合与高复杂度盘面课程采样（Late-Round & Complexity Curriculum）**：
   - 在 `RunSampler` 中，除了职业均衡与段位权重外，针对 `round >= 11`（或 `len(entries) >= 30`）的中后期高密度盘面增加采样配比，并提高大比例拆盘（50%～100% 物品重摆）的训练占比，直接强迫策略网络攻克多包多物品冷启动。
2. **冷启动自我博弈/搜索蒸馏（Cold-Start Search Distillation & Prefix Repair）**：
   - 生成教师数据时，除了 `human_train` 保底外，专门在训练集的**中后期库存（R10～R18）**上运行升级后的冷启动协同 LNS 搜索，收集经 64 场共同对手独立复核**显著击败学生默认盘面（甚至击败人类原盘）**的精英冷启动盘面，以及将学生在冷启动前缀下摆错的局部簇替换为高胜率构型的修复样本，实现真正的策略迭代闭环。

---

## 5. 需要用户确认的决策项（User Review Required）

> [!IMPORTANT]
> **关于数据隔离与评测基准的铁律保留**：
> 我们将严格遵守项目现有的实验隔离规范：
> 1. 现有的 `128 development`、`128 validation`、`256 test` 库存、人类原盘和对手池保持**逐字节不变**；`256 test` 在开发集通过预设人类非劣门槛前继续保持封存。
> 2. 所有在线推理、验证与评测**始终从剥离坐标与朝向的纯库存（Cold-Start）开始**，绝不泄露任何人类参考坐标。
> 3. 所有新增模型检查点与实验产物写入独立版本标识（如 `autoregressive-joint-repair-v3` 与 `output/backpack_ai/round6/`），保留全部历史检查点与可复现能力。

## 6. Open Questions

在正式开始编写代码与启动训练前，有以下 2 个执行层面的问题请您确认：

1. **开发与验证的推进节奏**：
   您是否同意我们先按 **“阶段 A：补全 `static_rules.py` 与 `lns.py` 协同搜索算子（无需重训模型即可立竿见影提升中后期与 Engineer 胜率） $\to$ 阶段 B：升级 16 通道空间-关系策略网络 `v3` 并训练 $\to$ 阶段 C：冷启动搜索蒸馏与稀疏价值网络训练”** 的顺序分步实施，并在每一步用相同的 28 库存快筛集与 128 完整开发集进行严格配对对照？
2. **单次推理时间预算配置**：
   目前完整 128 开发集评测使用的是单库存 30 秒预算（并发跑 4 个库存 worker）。在线实测配置为 28 秒预算、4 个常驻战斗 worker。下一轮评测是否继续保持完全相同的 **30 秒 / 128 场独立复核** 口径，以便与第五轮的 `37.12%`（R13～R18 `26.28%`）进行 1:1 公平对比？

---

## 7. 验证计划（Verification Plan）

### 自动化测试与门控校验
1. **单元测试全量通过**：
   ```bash
   .venv-backpack-ai/bin/python -m unittest discover -s backpack_ai/tests -v
   ```
   新增针对继承链静态谓词（`Food`, `Pan`/`Eggscalibur`, `ChessPiece`, `Card`, `Potion`）、工程师导电谓词（`reacts_to_charges`）、实例属性谓词（`is_crafted`）、动态星标几何与 `v3` 策略网络特征编码的专项单元测试。
2. **全量静态谓词对拍门控**：
   验证扩展后的 [`static_rules.py`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/backpack_ai/static_rules.py) 在全部 531 件物品上的判定与原版 [`gd_core`](file:///Users/zewen/Downloads/AI-BackpackBattles-0.5.0/gd_core) 纯描述符查询零冲突，统计 `unknown (None)` 比例的大幅下降。

### 强度评测与分层验收标准
1. **28 库存受控消融对照（种子 647，复用相同人类与 v4 基线）**：
   - 分别测量【静态规则+LNS 搜索升级】、【空间-关系策略网络 `v3`】、【冷启动搜索蒸馏+稀疏价值网络】相对第五轮最佳模型（`32.84%`）的配对净提升。
2. **128 完整开发集独立复核（每库存 128 场，整局 bootstrap 95% 置信区间）**：
   - 核心验收指标 1：**R13～R18（后期回合）胜率**从 `26.28%` 显著跃升，大幅缩小与人类原盘（`48.23%`）的差距；
   - 核心验收指标 2：**Engineer（工程师）胜率**从 `21.14%` 显著提升；
   - 核心验收指标 3：128 开发集整体胜率在第五轮 `37.12%` 基础上取得统计显著的正向提升（配对差值 95% CI 下界 $> 0$），向人类原盘 `50.07%` 逼近。
