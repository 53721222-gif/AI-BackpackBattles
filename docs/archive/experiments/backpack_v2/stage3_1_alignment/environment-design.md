# 收割者标准竞技场环境：接口与优化约定

## 不可替换的生命值与目标

初始 5 心；每次真实失败扣 1 心；0 心立即结束，禁止购物、战斗、收入和复活。活着进入第 8 回合加 1 心，首次达到 10 胜加 1 心，心数上限 5，最多打 18 回合。加心只能各发生一次。

下一阶段任何购买方法都必须读取当前回合 `round`、累计胜场 `wins`、剩余心数 `hearts`、当前金币 `gold`。环境观测同时提供 `policy_scalar_schema` 和 `policy_scalars`，不能用固定回合索引或满血常量代替。

优化目标是实际生命值规则下、整局不折扣的总胜场。逐场真实胜利奖励 1，失败奖励 0，购物操作奖励 0，死亡状态不可继续推进。默认无附加奖励；可选的一次性 10 胜奖励只允许 0–0.05。禁止用金币、活到后期或强行打满 18 回合替代目标。

## 对外入口

`LiveShopEnv` 是通过本轮验收的新环境；旧 `ShopEnv` 保留为原型，其购买评估开关仍关闭。

```python
from backpack_v2.live_shop import LiveShopEnv
from backpack_v2.shop_solver import prepare_shop_solver, place_inventory

prepare_shop_solver()  # 一次性准备，模型上下文 ctx 也应复用
env = LiveShopEnv(character='Reaper', seed=123, loadout=0)
env.require_purchase_evaluation_ready()
obs = env.observe()

# 这里只定义动作协议；本阶段没有挑选购买动作的优化器。
# env.step({'type': 'buy', 'slot': i})
# env.step({'type': 'sell', 'location': 'storage', 'index': i})
# env.step({'type': 'lock', 'slot': i, 'locked': True})
# env.step({'type': 'reroll'})

result = place_inventory(env, same_round_search_panel, ctx=ctx,
                         speed='quick', seed=123)
board = env.end_shop()
obs, reward, done = env.fight_against(same_round_battle_opponent, seed=456)
```

`speed='quick'` 默认预算 1.2 秒；`'round'` 默认 5 秒；`'full'` 保留 28 秒档。`budget_s` 可显式指定。结果中 `shop_placement.wall_s` 是商店摆盘调用的实际耗时。一次性初始化须提前完成；不要把首次约 13 秒的脚本转换、模型准备塞进每个购买分支。

商店动作本身不生成虚构战果。`end_shop()` 只冻结本回合盘面和配方；`fight_against()` 才调用 C++，检查战斗完整结束后推进生命值与下一回合。`settle(bool)` 是低层测试入口，购买评估应走真实战斗接口。

选择物品以商店槽位和库存实例为准。买入可能自动拆分、变形或补货，回执中的原商品可能已经不存在，后续状态以新的 `observe()` 为准。买入/出售/摆盘/结束购物遇到错误会回滚状态与随机数。

## 状态与库存继承

原版脚本的经济字段以可序列化状态保存；装备使用稳定实例 ID，宝石使用库存总量与实际槽位检查。原版脚本在每个动作中临时绑定到当前环境，不让临时运行对象泄漏进长期状态。

下一回合先继承当前实际合法盘，执行原版进店效果、合成和变形，再围绕新增库存摆盘。冷启动候选继续由冻结搜索提供。多余袋子可入库；改变袋子选择或位置的提案，要额外与原盘进行相同对手、相同种子的 C++ 保护竞速。

已有随机效果优先使用原版持久化编码恢复，不重新随机。历史对手只有 `pd` 时，先调用通用能力解析器补齐已有战斗接口的效果记录；编码与效果同时存在但不一致则拒绝。不能静默丢掉随机效果。

## 原版规则来源和随机性

概率、商店池与物品行为来自 `oracle/` 的商店、物品、配方和表格。转换器只替换明确的 UI/场景/声音宿主，经济分支仍执行原版代码。线上不按物品名选择购买或摆盘策略，也不注入人类参考盘。

本环境使用独立、可复现的商店随机源。它复刻原版抽样和保底规则，不复刻 Godot 的所有动画随机消耗，因此不能用“同一个游戏种子必须逐件发同样商品”作为声明。原版规则对照与环境内复现检查分别进行。战斗使用冻结的 `live_deferred=True` C++ 模式，不更换胜负规则。

当前只对收割者默认开局开放 `require_purchase_evaluation_ready()`；其他职业/开局继续拒绝。这个接口是环境验收边界，不代表购买 AI 已经实现或有强度结论。

## 下一阶段仍需用户确认

当前只有均匀随机的离线测试驱动，没有购买优化器、MAP-Elites、策略学习或权重更新。下一阶段应在真实生命值与总胜场目标下接入购买搜索，再单独验收购买质量与多样性。任何之后的数据回流和网络微调仍需按阶段获得授权，本轮未启动。
