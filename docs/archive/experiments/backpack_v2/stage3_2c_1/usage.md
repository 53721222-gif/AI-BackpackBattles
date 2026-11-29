# Step 3.2c-1 接口

所有实验输出在本目录；没有新增购买策略、训练或 Step 3.2c-2 的筛选提速。

## 本回合融合意图

```python
env = LiveShopEnv(seed=seed)
# 实例 ID 来自 items/storage 的 instance_id；新生物品默认 fusion_locked=True。
groups = [{"center_uid": center_uid,
           "ingredient_uids": [first_uid, second_uid]}]
env.set_active_fusions(groups)  # 校验原版配方及实例唯一性，并解锁指定成员
result = place_inventory(env, search_opponents, ctx=ctx,
                         speed="round", budget_s=3.0)
if not result["fusion_constraints"]["satisfied"]:
    # status 可区分当前袋层无法满足、时间不足及库存保护回退。
    # 可以撤回意图、延后购买或给更多摆盘时间；不要假装已经合成。
    ...
board = env.end_shop()          # 此时仍使用原料开战
# 真实战斗后，只有存活并进入下一商店才执行合成。
env.fight_against(actual_opponent, seed=battle_seed)
```

也可直接传 `place_inventory(..., active_fusions=groups)`。底层
`solve_state(..., starting_board=previous, active_fusions=groups)` 与
`solve_incremental(..., active_fusions=groups)` 只管空间约束，不作购物或解锁决定。

合成约束的直接返回值在 `result['fusion_constraints']`：`requested`、`satisfied`、
`status`、`protected_seed_generated`（早期预算回退时没有该字段）。
CP 只移动指定组的物品层实体，袋层保留。`infeasible_current_bags` 表示当前袋层下
无法满足，并不宣称任何袋层重铺都不可能；`time_limit` 不等于无解。

普通候选和合成候选均进入现有 C++ 竞速。已明确指定意图时，在满足相邻要求的
候选中选结果；未满足要求的原盘可作为战力参照，不能冒充已满足约束。

`set_active_fusions([])` 撤回意图并重新锁定全部实例。
`set_fusion_locked(uid, True)` 可重新锁住其中一件，阻止该配方结算。
手动解锁且没有 active_fusions 时，可继续使用原版邻居配方匹配规则；默认所有物品
锁定，因此不会自动开启这个兼容路径。新回合重置意图并重新锁定全部存活实例。

意图通过原版 `Recipe.fitsIngredient` 匹配，重复原料对应不同 UID，催化剂不会消耗。
镶嵌宝石的 UID 可从 `ShopRuntime` 的 `getGemsNoNull()` 取得，形如
`gem:(host_uid, socket_index, gem_id)`；其锁存于环境，中心/原料邻接由原版再次复核。
该 UID 是当前宿主槽位的定位标识，重镶后应重新发出意图。

环境 `step` 支持 `{'type':'active_fusions', 'active_fusions':groups}` 与
`{'type':'fusion_lock', 'uid':uid, 'locked':True}`，仅为接口。本阶段没有让购买 AI
自主选择这些动作，也没有写任何物品购买顺序或配方策略。

## 排位分段

```python
from backpack_v2.ranked_pool import repository
repo = repository(training_boards, tier=1)  # 1..5；缺回合会明确报错
scenarios = repo.scenarios(seeds, purpose='confirmation', panel_size=16)
```

门槛读取 `oracle/Core/Game.gd`：0、50、120、200、300。Tier 5 合并钻石及以上。
新的池文件位于 `ranked-pools/tier-1.json` 到 `tier-5.json`；每档的搜索、筛选与确认
整局分组与原 Step 3.2 同一固定哈希规则。不得用其他段位填补缺口。
历史 AI 盘不会自动混入低分段；本次黄铜烟测仅使用真实同段位人类盘。

池文件每段位/角色/回合最多保留 64 张，按固定哈希选样，不按战力或胜负挑选。
`ranked-pools/report.json` 同时提供保留后的可用数量/均分、原始候选数量及解码拒绝数。
严格只从训练日期 2026-09-17 至 2026-10-18 抽取对手；封存集合及后续日期仅用于
排除身份，未将其盘面或战果用于对手、参数选择或训练。
