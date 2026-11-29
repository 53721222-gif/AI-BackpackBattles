# 独立实验入口与复核

本版本完成了提速与真实合成，但 24 种子购买强度验收未通过。
旧购买入口保持原状，Step 3.3 未启动。

## 单局试运行

```sh
.venv-backpack-ai/bin/python tools/play_purchase_fast.py \
  --seed 42 --tier 1 \
  --output output/backpack_v2/stage3_2c_2/manual/run-42.json
```

输出文件必须位于本阶段目录下，已存在则拒绝覆盖。默认使用筛选用途的历史对手，
不写历史池、训练集或模型。接口可读取五档池；本轮正式确认范围只有 Tier 1，
职业范围仍是已验收的收割者默认开局。

## 嵌入现有环境

```python
actor = FastLookaheadBuyer(FastBuyingConfig())
for step in range(actor.config.max_actions):
    actions = actor.decide(env, search_panel, ctx=ctx, run_seed=seed, step=step)
    # decide 已经执行真实动作，调用方不要再 env.step 一次。
    if actions[0]['type'] == 'end':
        break
result = actor.finish_round(env, search_panel, ctx=ctx, run_seed=seed)
board = env.end_shop()  # 原料参战，成品尚未出现
# 必须提交真实 C++ 战斗结果，不能以假胜利继续整局。
env.fight_against(actual_opponent.board, seed=battle_seed)
```

`finish_round` 会传入最终 `active_fusions` 并做 2 秒终摆。
若已决定购物结束且库存没有变化，复用合成意图；购物动作预算用尽时则只重选
合成意图，不额外购买。所有成功融合以真实下一商店的 `generated=True` 日志计数。

## 两阶段边界

- 粗筛：全部可见交易的静态库存投影、增量落位、冻结 Surrogate、原版配方/产金/
  折扣/袋子特征。静态投影忽略完整商店回调与成品持久效果，仅用来排序。
- 精评：Top-3 不同动作以及必要的锁定对照，重新执行原版买卖与融合回调，
  用 8 个同回合搜索对手/战斗种子比较。虚拟成品只参与估值，绝不提前提交。
- 刷新：抽样使用独立 RNG，最多两次刷新；抽样商品不可直接下单。
- 提交：实际库存与试穿副本不一致时拒用副本布局，按实际库存重新落位、撤销
  当前意图，并记录 `unknown_outcome_mismatch`。

`FastBuyingConfig`：Top-3、8 场精评、2 秒终摆、最多 12 个购物决策、最多 2 次刷新、
每次刷新 2 个独立抽样、未来战斗收益折扣 0.65、几何分支预算 0.02 秒。
没有训练权重。这些设置及全部源码在 `confirmation-freeze.json` 中冻结。

## 结果与重现

- 主协议：`confirmation-protocol.json`，24 种子、正式对手、搜索面板全部固定。
- 主验收：`confirmation/`，三方法共 72 个终局；`comparison.json` 是唯一主统计。
- 隔离测速：`matched-timing/`，固定前 4 个种子，串行交替两种方法。它们的胜场
  不替换主验收结果，单独统计于 `timing-comparison.json`。
- 三件证据：`three-body-witnesses.json`，含实例 UID、原料位置、待合计划和实际产出。
- 回退明细：`preview-fallbacks.json`。
- 原版对照与回归：`original-rules/`、`tests-final.log`、`integrity.json`。
- 开发回放：`pilot-v1/` 至 `pilot-v7/`。只有独立筛选种子，包含失败与未完成记录，
  不计入确认成绩。早期刷新候选错误和性能试验保留追溯，没有挑选最好确认成绩。

```sh
.venv-backpack-ai/bin/python -m unittest discover -s backpack_v2 -p 'test_*.py'
.venv-backpack-ai/bin/python output/backpack_v2/stage3_2c_2/analyze.py
.venv-backpack-ai/bin/python output/backpack_v2/stage3_2c_2/audit_integrity.py
.venv-backpack-ai/bin/python output/backpack_v2/stage3_2c_2/write_report.py
```

没有调用购买进化、MAP-Elites 更新、历史池更新或神经网络训练流程。
