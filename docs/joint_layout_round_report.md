# 《背包乱斗》1.1.9 联合摆盘本轮总结

本轮于 2026-11-16 11:55（上海时间）归档，**已按用户要求停止**。

原版定向对拍通过 8/8 组。测试检查了胜负、激活顺序与时点。[原版对拍报告](/Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/joint-v1/oracle-native/report.json)

冻结划分包含 128 个开发库存、256 个验证库存、512 个正式排位库存和 955 个大师库存。[数据清单](/Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/joint-v1/data/manifest.json)

## 停止时的进度

教师采集已落盘 150/2000 个库存，共完成 2386 个候选的复标。评测和自动恢复监控均已退出。[停止记录](/Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/joint-v1/experiment/stop.json)

## 开发集预算曲线

每盘 128 场独立共同对局。胜率按库存等权，差值与区间均为百分点，区间按整局配对 bootstrap。旧 Round 6 在本轮战斗入口复跑。[冻结配置](/Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/joint-v1/experiment/development-curve/config.json)

| 预算 | 方法 | 库存 | 胜率 | 较旧 Round 6（95% CI） | 较人类原盘（95% CI） | 较等预算 Round 6（95% CI） |
|---|---|---:|---:|---:|---:|---:|
| 30 秒 | 人类原盘 | 128 | 44.37% | — | — | — |
| 30 秒 | 旧 Round 6 | 128 | 35.24% | +0.00 [+0.00, +0.00] | -9.13 [-11.80, -6.56] | — |
| 30 秒 | 新划分 Round 6 | 128 | 34.08% | -1.15 [-2.61, +0.27] | -10.28 [-12.96, -7.74] | — |
| 30 秒 | 联合在线 | 128 | 35.10% | -0.14 [-1.77, +1.51] | -9.27 [-11.94, -6.79] | — |
| 30 秒 | Round 6 多起点 | 128 | 33.70% | -1.53 [-3.12, -0.01] | -10.66 [-13.27, -8.29] | — |
| 30 秒 | 联合深搜 | 128 | 33.33% | -1.91 [-3.50, -0.35] | -11.04 [-13.84, -8.32] | -0.38 [-1.72, +0.94] |
| 60 秒 | Round 6 多起点 | 128 | 34.86% | -0.37 [-1.91, +1.16] | -9.50 [-12.05, -7.08] | — |
| 60 秒 | 联合深搜 | 128 | 34.36% | -0.88 [-2.73, +1.01] | -10.01 [-12.57, -7.64] | -0.51 [-2.01, +0.99] |
| 300 秒 | Round 6 多起点 | 128 | 40.19% | +4.96 [+3.25, +6.84] | -4.17 [-6.53, -1.95] | — |
| 300 秒 | 联合深搜 | 128 | 36.95% | +1.72 [-0.18, +3.61] | -7.42 [-9.75, -5.15] | -3.24 [-4.80, -1.72] |
| 1800 秒 | Round 6 多起点 | 128 | 42.29% | +7.06 [+5.26, +9.08] | -2.08 [-4.40, +0.04] | — |
| 1800 秒 | 联合深搜 | 128 | 37.25% | +2.01 [+0.31, +3.73] | -7.12 [-9.39, -4.90] | -5.04 [-6.65, -3.52] |

[30 秒原始结果](/Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/joint-v1/experiment/development-curve/cut-30.json) · [60 秒原始结果](/Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/joint-v1/experiment/development-curve/cut-60.json) · [300 秒原始结果](/Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/joint-v1/experiment/development-curve/cut-300.json) · [1800 秒原始结果](/Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/joint-v1/experiment/development-curve/cut-1800.json)

### 5 分钟与 30 秒配对比较

| 比较 | 胜率差（百分点，95% CI） |
|---|---:|
| 联合深搜 5 分钟较同法 30 秒 | +3.63 [+1.94, +5.46] |
| 联合深搜 5 分钟较联合在线 30 秒 | +1.86 [+0.13, +3.66] |
| Round 6 多起点 5 分钟较同法 30 秒 | +6.49 [+4.90, +8.09] |
| Round 6 多起点 5 分钟较旧 Round 6 30 秒 | +4.96 [+3.20, +6.81] |
| 联合深搜 5 分钟较等预算 Round 6 多起点 | -3.24 [-4.83, -1.68] |

5 分钟结果支持继续 30 分钟档。该决定以完整的 128 盘对照为依据。[阶段决定](/Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/joint-v1/experiment/budget-review-300.json)

### 教师门槛

| 方法 | 较旧 Round 6 | 通过 |
|---|---:|---|
| 联合深搜 | +2.01 [+0.31, +3.73] | 否 |
| Round 6 多起点 | +7.06 [+5.26, +9.08] | 是 |

人类原盘领先旧 Round 6 +9.13 个百分点。最低要求为提升 4.57 个百分点且 95% 区间下界大于零。教师选择为 **Round 6 多起点**。

### 加长搜索的收益

| 方法 | 30 分钟较 30 秒 |
|---|---:|
| 联合深搜 | +3.92 [+2.12, +5.76] |
| Round 6 多起点 | +8.59 [+6.79, +10.39] |

### 重点库存

| 切片 | 库存 | 联合在线较旧 Round 6 | 联合深搜较等预算 Round 6 | 联合深搜较人类 |
|---|---:|---:|---:|---:|
| R13–18 | 42 | +1.19 [-1.49, +3.92] | -7.27 [-10.55, -3.98] | -14.10 [-19.05, -9.30] |
| 工程师 | 18 | +1.82 [-1.74, +4.82] | -3.30 [-8.29, +1.09] | -6.03 [-14.97, +1.43] |
| 充能 | 17 | +2.21 [-1.47, +5.24] | -3.72 [-8.69, +1.06] | -7.63 [-17.46, +0.32] |
| 棋子 | 3 | -5.73 [-25.78, +9.38] | -5.73 [-9.38, +0.00] | -10.16 [-21.09, +0.00] |
| 密集盘 | 62 | -0.19 [-2.47, +2.22] | -5.58 [-8.13, -3.25] | -11.64 [-15.34, -8.17] |

切片可能重叠。小切片区间用于定位构筑问题。

## 训练与正式验收

- 教师扩量未完成。
- 学习器三臂消融未完成。
- 完整 CLI 延迟验收未完成。
- 正式排位与大师对照未产生可验收结果，人类水平尚未获证实。

## 复现记录

[阶段判定](/Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/joint-v1/experiment/progress.json) · [运行日志](/Users/zewen/Downloads/AI-BackpackBattles-0.5.0/output/backpack_ai/joint-v1/experiment/run.log) · [复现与续跑说明](/Users/zewen/Downloads/AI-BackpackBattles-0.5.0/docs/joint_layout_experiment.md)
