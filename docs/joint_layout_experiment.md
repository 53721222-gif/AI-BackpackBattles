# 1.1.9 联合摆盘实验

实验从同库存、无坐标输入开始。通过模拟器比较 30 秒在线求解、30 分钟深搜、旧 Round 6、从新划分重新训练的 Round 6、人类原盘。正式结论按相同对手和种子计算配对胜率差。

## 已验证

- 日期分割从本地 47 个分片解出 52,924 局与 711,609 回合。正式排位库存 512 个，开发 128 个，验证 256 个。训练和各阶段的搜索、训练复标、复核对手以整局隔离。通过至少三轮且含中后期盘的高置信指纹，去除 10 个与大师库重合的公开整局。
- 1.1.9 大师库仅纳入段位分至少 300 的盘。三个玩家有 3,023、119、2,292 个合格回合，按每局每阶段最多一盘保留 955 个验收库存。原版位流保留宝石空槽、持久效果和实例顺序。公开语料缺少稳定玩家 ID，公开组的区间按整局估计。
- `oracle-native/report.json` 的 8 个新候选场景通过胜负、激活事件顺序、时点对拍。旧摆盘战斗入口此前在相同种子下出现漂移。新入口按原版 3.6 排序和全局随机流生成装配与开战顺序，按输入玩家段位应用冷却规则。验收对拍使用新入口独立从种子执行。读取原版已录制顺序的分支供定位。旧求解模式继续沿用各自历史战斗协议。
- 重新训练的 Round 6 对照使用 2,000 个冻结训练库存和 128 个开发参考库存，4 轮各抽样 24,000 次。检查点按验证 NLL 保留最佳轮。当前结论需由独立战斗验证。

## 入口

依赖和命令从项目根目录运行。下面示例中的输出根是已冻结实验所用路径。

```sh
.venv-backpack-ai/bin/python -m pip install -r backpack_ai/requirements.txt

.venv-backpack-ai/bin/python tools/run_backpack_joint.py prepare \
  --output output/backpack_ai/joint-v1/data

.venv-backpack-ai/bin/python tools/run_backpack_joint.py clean-baseline \
  --data output/backpack_ai/joint-v1/data \
  --output output/backpack_ai/joint-v1/round6-clean.pt

.venv-backpack-ai/bin/python tools/check_backpack_joint_oracle.py \
  --output output/backpack_ai/joint-v1/oracle-native

.venv-backpack-ai/bin/python tools/run_backpack_joint.py experiment \
  --data output/backpack_ai/joint-v1/data \
  --output output/backpack_ai/joint-v1/experiment \
  --checkpoint output/backpack_ai/joint-v1/round6-clean.pt \
  --oracle-report output/backpack_ai/joint-v1/oracle-native/report.json \
  --workers 4
```

用相同命令续跑。求解切点先原子冻结盘面，再进行独立对局。每个库存的断点保存候选池、种子、工时、已选盘与已完成复核。来源、依赖、并行度、权重或配置变化时使用新输出目录。当前运行入口和进程号保存在 `experiment/process.json`，阶段见 `experiment/progress.json`，每个预算点见 `experiment/development-curve/cut-*.json`。旧初始化的探索性预算曲线位于各自的 `diagnostic-curve*` 目录，使用各自报告解释。

```sh
.venv-backpack-ai/bin/python -m backpack_ai solve \
  --search joint-online --time-budget 30 \
  --input backpack_ai/request.example.json \
  --output output/backpack_ai/joint-v1/example.json
```

提供 `--opponents` 时使用搜索对手库。可传入冻结数据里的 `search-development.json` 或版本为 2 的旧缓存。有对手时执行共同对局竞速。省略对手时以几何和规则筛选返回合法盘。运行深搜使用 `--search joint-deep --time-budget 1800`。需要对手预测的学习权重通过 `--value-checkpoint` 指定。添加 `--joint-ranking-only` 可单独使用模型排序。

## 判定与分支

- 30、60、300、1,800 秒曲线使用同一批 128 个开发库存。每方法每库存独立复核 128 场。同一库存的搜索、训练标签和验证复核面板按整局隔离。完成阶段的战斗裁决只使用候选共享的对局。
- 原版对拍与 30 分钟教师门槛通过后采集 2,000 个训练库存并跑三个模型种子的三臂消融。通过验证后用 42 个独立 CLI 请求测 p95，再冻结在线和深搜档位并开启两个正式人类基准。失败时写出对应阶段。教师失败会补做开发集人类原盘起步诊断。
- 手动复测用 `benchmark`。固定工作量实验指定单个预算切点和 `--max-repairs`，以操作数和 CP-SAT 确定性工作量衡量。第二轮教师可给 `collect` 传入 `--student`。独立验证通过后可用 `--expansion-proof` 从已隔离的训练整局抽取更多回合，扩到 10,000 个库存。
- 30 秒档整体非劣界为 −2 个百分点，超过界为 0。两个正式人类群体都过线才合并表述。统计区间和延迟测试是不同验收项。对拍范围为上述定向场景。正式 512 库存和大师盘的强度结果等待实验门槛。
