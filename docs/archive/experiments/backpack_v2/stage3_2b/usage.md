# 使用购买前瞻原型

以下命令在仓库根目录执行。每次给一个新的输出路径；程序拒绝覆盖已有实验。

纯前瞻打一局真实生命值对局：

```sh
.venv-backpack-ai/bin/python tools/play_purchase_lookahead.py \
  --seed 42 --output output/backpack_v2/stage3_2b/manual-pure-42.json
```

使用筛选并冻结后的 14 维宏观权重：

```sh
.venv-backpack-ai/bin/python tools/play_purchase_lookahead.py \
  --seed 42 --weights output/backpack_v2/stage3_2b/evolution-v1/champion.json \
  --output output/backpack_v2/stage3_2b/manual-macro-42.json
```

统一复跑四方法、24 个固定确认种子：

```sh
.venv-backpack-ai/bin/python tools/run_purchase_lookahead.py \
  --phase compare --workers 6 --threads 2 \
  --weights output/backpack_v2/stage3_2b/evolution-v1/champion.json \
  --output output/backpack_v2/stage3_2b/manual-comparison-v1
```

默认每个快评候选预算 0.25 秒，每回合终摆 3 秒；每个购物决策对照相同 16 场搜索战斗。完整决策需要试穿多个候选，完整一局耗时应读取结果的 wall_s，不能用一次快评时间代替。

主接口为 `LookaheadBuyer`、`MacroWeights` 和 `LookaheadConfig`。`LookaheadBuyer.decide` 会复制环境试穿、选择动作，并直接在传入的真实 `LiveShopEnv` 执行动作；调用方不能再重复执行返回的动作。返回 end 后，先进行 round 终摆，再由原版环境结束购物并打真实战斗。完整示例在 `purchase_lookahead_run.run_game`。

轨迹文件记录每回合真实胜负、扣心结果、实际与搜索对手 ID，每次候选试买的胜率变化、条件性合成收益和各宏观特征。生态库与部署冠军分别保存；历史盘仅作为对手，不导出神经网络训练样本。
