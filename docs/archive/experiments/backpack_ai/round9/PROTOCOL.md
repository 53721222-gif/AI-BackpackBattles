# Round 9 执行协议（冻结）

## 目标
用冷启动 search-as-teacher 自模仿提升策略的整盘构建能力；不提升则保留 Round 6 权重。

## 固定项（所有 A/B 与最终评测）
- 评测：`stage4.evaluate_search(role='development', workers=4, seconds=30, fights=128, seed=647)`
- 对手池：role+round 过滤；`split_digest` 固定为实验 manifest 中的值
- 战斗：`budget.confirm(..., fights=128, seed=state_seed+4000007)`
- 判定：paired bootstrap（种子级）；28 状态只筛方向，128 状态才判定
- 晋级门槛：dev-128 ≥ 基线 +1.0pp 且 CI 下界 > 0；val-128 一次性确认；test-256 封存

## Round 9 流程
1. teacher（冷启动）：`stage4.generate_teacher(diagnostic=True, teacher_init='cold', candidates=8, seconds=45, operations=512, train_limit=128, validation_limit=16, workers=10, policy=round6)`
2. distill：`stage4.distill_cache(replay, round5/repair-pretrain.jsonl, round9/repair-round9.jsonl)`
3. train：`joint_policy.train_joint(round9/repair-round9.jsonl, round9/policy-round9.pt, epochs=4, examples_per_epoch=24000, seed=821, teacher_fraction=.25, init_checkpoint=round6)`
4. dev-128 评测 → 与 41.96%（round7 corrected baseline）对比
5. 报告 + decision.json

## 已知限制
- 搜索是墙钟预算：评测必须 4 workers；teacher 生成用 10 workers 只影响搜索量，不影响其后的 48/64 场 relabel 口径。
- teacher 的标签来自独立 shared schedule（64 场），不是 search 内部的 3/6/16 场。
