# 第五轮：高段位教师与冷启动联合摆包

本轮沿用 stage4 的规则准入和固定评测库存，在独立 `output/backpack_ai/round5/` 目录工作。
最终实测结果另见 `round5_report.md`；训练损失下降不视为强度通过。

## 数据与隔离

- 当前日期分片解码得到 52,924 局，1.1.9 且 rating≥300 的 17,978 局；较旧划分增加 7,622 局。
- 本地原版 `Game.gd` 的阈值为 300 钻石、400 Master、480 Grandmaster、550 Grandma（超级大爷）。
- 74 局超级大爷有 1,183 个原始回合；继承旧角色并分配新增整局后，训练可用 52 局、816 个合法回合。
- 新缓存包含 162,045 个训练回合、25,905 个验证回合。其他角色不进入该缓存。
- 旧的全部 run→role/group 映射不变，128 development、128 validation、256 test 的库存、原盘和对手逐项不变。
  最高段位不构成跨分区挪用的理由。没有玩家 ID，仍只能声明整局隔离。
- 额外按版本、职业、完整逐轮快照和结果检测整局内容重复；新重复继承既有角色，既有跨角色重复会直接拒绝。
- 首批教师为128训练库存、32验证库存；训练库存优先纳入52局超级大爷和其他高段位库存。
  训练对手移除新教师所属组；开发、验证、测试对手保持原样。
- 独立训练对手缓存从11,275个未选库存的训练整局、154,157个合法回合建立，
  按回合和职业加权保留8,064个快照；不覆盖旧评测对手文件。

## 训练与搜索变更

- 独立模型类型 `autoregressive-joint-repair-v2`，网络宽度不变。合法解码先放背包，再放普通物品；
  背包全部必选，学习构造失败时用有界回溯恢复。宝石、空槽和实例属性保持绑定。
- 恢复任务按25%空盘、25%拆背包及受影响物品、50%局部拆物品采样。相同属性重复实例采用集合目标。
- 人类样本先均匀抽职业，再抽整局、再抽该局回合。高段位加权对照采用1/2/4/8倍权重，
  分别对应钻石、Master、Grandmaster、超级大爷，避免长局因回合多自动获得更大权重。
- 两个预训练对照均从同一旧隔离检查点初始化，种子701、3 epoch、每epoch抽24,000条、batch32、MPS。
  父检查点的迁移记录保留原类型、原split和文件hash；只有通过角色继承审计才能初始化，不能静默改签名。
- 搜索混合策略、规则和真实随机通道。战斗短名单保留不同背包形状、储物箱反事实和随机探索；
  模型不能通过一次排序删除全部反事实候选。发现阶段的初步战斗优胜盘继续参与局部重摆。
- 新增的静态谓词取自原版纯描述符查询：伤害、武器、可强化、获得/消耗资源、职业归属、稀有度、治疗和充能方法。
  动态实例条件（如crafted）仍保留未知，模拟器内核不作改动。
- `solve --combat-workers` 提供单库存内的常驻战斗进程；在线默认4。离线同时处理4个库存时每库存仍使用串行战斗，避免嵌套超额并发。

## 人类原盘教师的边界

只有 `split=train` 的教师允许用人类坐标初始化。人类原盘始终保留为候选；
发现阶段先选定改进盘，再用另一套共同对手和种子独立比较。配对精确符号检验支持改进时才替换原盘，否则回退原盘。
段位是教师优先级，不能把每个高手盘当作最优解或把其标签设为必胜。

验证教师、开发评测和正式推理始终从去坐标库存开始。验证回合的原盘不用于教师搜索初始化。
蒸馏样本不再简单重复16次后混入海量人类数据；训练时明确抽取75%人类、25%教师，验证损失仍使用隔离的人类验证样本。
价值训练使用共同对局的配对证据和软偏好，不再要求固定12.5个百分点差距及独立Wilson区间分离。
新价值检查点类型为 `relational-value-v4-paired`，保留旧v2/v3读取方式。

诊断教师允许最多256/64训练/验证库存，无需先通过+5pp；512/2048扩样仍要求完整128开发集通过原门槛。

## 可复现命令

所有命令在仓库根目录使用 `.venv-backpack-ai/bin/python`。已有锁定目录不得重建覆盖。

```bash
python -m backpack_ai round5 extend
python -m backpack_ai round5 audit
python -m backpack_ai round5 prepare
python -m backpack_ai round5 refresh-opponents

python -m backpack_ai round5 train-policy --unweighted --seed 701 \
  --init-checkpoint output/backpack_ai/checkpoints/repair-policy-stage4.pt \
  --checkpoint output/backpack_ai/checkpoints/joint-round5-unweighted.pt
python -m backpack_ai round5 train-policy --seed 701 \
  --init-checkpoint output/backpack_ai/checkpoints/repair-policy-stage4.pt \
  --checkpoint output/backpack_ai/checkpoints/joint-round5-ranked.pt

python -m backpack_ai round5 evaluate --seed 647 --limit-states 28 --time-budget 30 \
  --checkpoint output/backpack_ai/checkpoints/joint-round5-unweighted.pt \
  --legacy-checkpoint output/backpack_ai/checkpoints/layout-policy.pt \
  --output output/backpack_ai/round5/development-unweighted.json
python -m backpack_ai round5 evaluate --seed 647 --limit-states 28 --time-budget 30 \
  --checkpoint output/backpack_ai/checkpoints/joint-round5-ranked.pt \
  --legacy-checkpoint output/backpack_ai/checkpoints/layout-policy.pt \
  --output output/backpack_ai/round5/development-ranked.json

python -m backpack_ai round5 teacher --seed 709 \
  --checkpoint output/backpack_ai/checkpoints/joint-round5-ranked.pt \
  --output output/backpack_ai/round5/teacher
python -m backpack_ai round5 train-value --seed 719 --epochs 30 \
  --replay output/backpack_ai/round5/teacher \
  --value-checkpoint output/backpack_ai/checkpoints/value-round5.pt
python -m backpack_ai round5 distill --replay output/backpack_ai/round5/teacher \
  --output output/backpack_ai/round5/repair-distill.jsonl
python -m backpack_ai round5 train-policy --seed 727 --epochs 2 \
  --cache output/backpack_ai/round5/repair-distill.jsonl \
  --init-checkpoint output/backpack_ai/checkpoints/joint-round5-ranked.pt \
  --checkpoint output/backpack_ai/checkpoints/joint-round5-distilled.pt

# 相同步数的人类数据续训对照，与蒸馏使用同一初始化和种子
python -m backpack_ai round5 train-policy --seed 727 --epochs 2 \
  --init-checkpoint output/backpack_ai/checkpoints/joint-round5-ranked.pt \
  --checkpoint output/backpack_ai/checkpoints/joint-round5-control.pt
```

预训练和蒸馏的 `--resume` 按已完成epoch续跑；检查采样配置、缓存hash、物品索引和split。
教师和评测逐库存原子保存，重跑同命令会跳过已完成库存，配置或代码来源不同会拒绝续跑。
`run-manifest.json` 保存本轮实际配置；正式256测试在通过开发门槛前保持封存。

后续评测可用 `--baseline-report output/backpack_ai/round5/development-ranked.json`
复用逐场完全相同的人类/v4基线，检查分区、库存、种子、样本数、规则和旧权重；AI结果绝不复用。
新报告保存基线报告hash，缺失库存会重新模拟。正式测试不接受此开发基线缓存。

固定工作量诊断使用 `tools/diagnose_backpack_round5.py --report ... --output ...`：
对已保存候选每盘32场共同对局筛选，再对优胜盘、实际选盘、几何选盘和人类盘各64场独立确认。
候选池的筛选分数不冒充最终强度；该诊断目录不能作为训练replay。

## 本轮推荐推理

完整开发集通过首个+5pp门槛，推荐纯人类续训版本的字节一致副本
`output/backpack_ai/checkpoints/layout-policy-round5-best.pt`。新价值模型暂不默认启用。
已测配置为28秒内部预算、4个常驻战斗进程，14次独立CLI请求p50 12.20秒、p95 22.18秒。
示例输入、已测输出和完整CLI参数见 `output/backpack_ai/round5/inference-config.json`。

推理会自动返回已知的模型训练划分指纹；策略与价值模型分别携带不同已知划分时明确拒绝混用。
旧模型缺少来源时保持未知，不伪造共同来源。固定强度评测源码保存在sources-evaluation，
交付版本增加了这些来源检查；重放封存实验应在隔离副本恢复对应源码，或使用新输出路径重新评测。
本轮未扩大512/2048教师批次：受控蒸馏没有建立额外收益，下一步先修复学生前缀分布下的教师迁移。
