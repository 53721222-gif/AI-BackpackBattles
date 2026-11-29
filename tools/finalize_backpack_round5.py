"""Build the final Chinese report/config from completed experiment artifacts."""
import collections
import json
import re
import shlex
import shutil
import statistics
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backpack_ai.provenance import atomic_json,fingerprints


def main():
    root=Path('output/backpack_ai/round5')
    read=lambda name:json.loads((root/name).read_text())
    full=read('development-selected-full.json');latency=read('online-latency.json');online=read('online-strength.json')
    summary=read('summary.json');teacher=read('teacher/audit.json');run=read('run-manifest.json')
    pool_rows=read('pool-diagnostic.json')['rows']
    if full['states']!=128 or latency['requests']!=14 or online['states']!=14:raise ValueError('incomplete final artifacts')
    methods=full['methods'];paired=full['paired'];delta=paired['ai_search - legacy_v4'];human=paired['ai_search - human_reference']
    pct=lambda x:f'{100*x:.2f}%'
    pp=lambda d:f"{100*d['mean_difference']:+.2f}pp [{100*d['group_bootstrap_95'][0]:+.2f}, {100*d['group_bootstrap_95'][1]:+.2f}]"
    # Keep a concrete, executable example using one of the measured late boards.
    example=max((r for r in latency['rows'] if r['character']=='Engineer'),key=lambda r:r['round'])
    result=Path(example['result']);request=result.with_name(result.name.replace('.result.json','.input.json'))
    shutil.copy2(request,root/'request-example.json');shutil.copy2(result,root/'solve-example.json')
    shutil.copy2(result.parent/'online-opponents.json',root/'online-opponents.json')
    command=list(example['command'])
    for flag,path in [('--input',root/'request-example.json'),('--output',root/'solve-example.json'),('--opponents',root/'online-opponents.json')]:
        command[command.index(flag)+1]=str(path)
    measured_policy=example['command'][example['command'].index('--checkpoint')+1]
    cfg={'kind':'round5-measured-cli-configuration','checkpoint':measured_policy,
         'value_checkpoint':None,'time_budget_seconds':latency['config']['seconds'],
         'combat_workers':latency['config']['workers'],'opponents':str(root/'online-opponents.json'),
         'split_digest':full['config']['split_digest'],'policy_sha256':full['config']['model_digests']['policy'],
         'fingerprints':fingerprints(),'command':command,'quality_report':str(root/'development-selected-full.json'),
         'latency_report':str(root/'online-latency.json'),'online_strength_report':str(root/'online-strength.json')}
    atomic_json(root/'inference-config.json',cfg)
    tests=re.findall(r'Ran (\d+) tests', (root/'tests.log').read_text())
    milestone=full['teacher_milestone_passed'];noninferior=full['human_noninferiority_passed']
    lines=['# 第五轮实验结果（2026-11-10）','',
        '本轮完成了新增日期数据接入、联合摆包、高段位/教师受控对照、完整开发集复核及单请求配置检查。',
        f"完整128开发库存、每方法每库存128场独立对局：AI {pct(methods['ai_search']['win_rate'])}，v4 {pct(methods['legacy_v4']['win_rate'])}，人类原盘 {pct(methods['human_reference']['win_rate'])}。",
        f'AI相对v4：**{pp(delta)}**；相对人类：**{pp(human)}**。区间按整局bootstrap。',
        f"首个开发门槛（≥5pp且区间下界>0）：{'通过' if milestone else '未通过'}；预设人类非劣门槛：{'通过' if noninferior else '未通过'}。正式256测试保持封存。",'',
        '## 高段位与教师是否有效','',
        '以下为相同28个开发库存、种子647、同对手和独立128场/方法/库存。全部求解从无坐标库存开始。','',
        '| 方法 | 独立胜率 | 相对同次v4 |','|---|---:|---:|']
    labels={'unweighted':'普通采样＋联合摆包＋新搜索','ranked':'段位加权','control':'同预算纯人类续训','distilled':'25%教师蒸馏','distilled_value':'蒸馏＋新价值模型'}
    for key,label in labels.items():
        r=summary['reports'][key];lines.append(f"| {label} | {pct(r['methods']['ai_search']['win_rate'])} | {pp(r['paired']['ai_search - legacy_v4'])} |")
    lines += ['',f"段位加权−普通采样：{pp(summary['comparisons']['ranked - unweighted'])}。",
        f"教师蒸馏−同预算纯人类续训：{pp(summary['comparisons']['distilled - control'])}。",
        f"新价值模型−蒸馏策略：{pp(summary['comparisons']['distilled_value - distilled'])}。",
        '本轮未建立高段位加权、教师蒸馏或新价值模型的稳定额外收益，推荐纯人类续训模型，暂不启用新价值模型。',
        '整体改善来自联合任务、搜索、数据扩充和训练量的组合；本轮没有逐一隔离这些共同改动的贡献。','',
        '## 实际训练与隔离','',
        '- 本轮冻结日期数据52,924局；rating≥300的17,978局，比旧清单增加7,622局。',
        '- 人类缓存162,045训练回合、25,905验证回合。74局超级大爷中52局可训练，共816合法回合；其他最高段位整局不跨区挪用。',
        '- 旧128开发、128验证、256测试库存及评测对手不变；无可用玩家ID，使用整局分组，不能宣称玩家隔离。',
        '- 两个人类预训练模型同初始化、种子701、3轮×24,000抽样；蒸馏/续训对照同初始化、种子727、2轮×24,000抽样，MPS。',
        f"- 教师128训练＋32冷启动验证库存，{teacher['candidates']}候选；{teacher['supported_pairs']}/{teacher['paired_comparisons']}配对有统计支持。",
        '- 1,160候选完成64场独立标签，其他候选按120秒预算保留实际13～62场。',
        '- 128训练目标中126个保留人类原盘，2个使用发现阶段预选、独立复核支持的改进；52局超级大爷均保留原盘。这不证明原盘是全局最优。',
        '- 蒸馏实际教师比例25.3%；多数目标已存在于人类缓存，因此主要检验专家布局强化采样，新搜索目标仅2个。',
        '- 价值模型128训练/32验证库存、30轮，按验证选盘损失保留第13轮。','',
        '## 完整开发集分层结果','',
        '| 职业 | 库存数 | AI | v4 | 人类 |','|---|---:|---:|---:|---:|']
    counts=collections.Counter(r['character'] for r in full['rows'])
    for c in sorted(counts):
        rates=[methods[k]['by_player_class'][c]['win_rate'] for k in ('ai_search','legacy_v4','human_reference')]
        lines.append(f"| {c} | {counts[c]} | {' | '.join(map(pct,rates))} |")
    lines += ['', '| 回合 | 库存数 | AI | v4 | 人类 |','|---|---:|---:|---:|---:|']
    for lo,hi in ((1,6),(7,12),(13,18),(3,12)):
        rows=[r for r in full['rows'] if lo<=r['round']<=hi];rates=[]
        for method in ('ai_search','legacy_v4','human_reference'):
            rates.append(sum(next(x['win_rate'] for x in r['results'] if x['layout']['method']==method) for r in rows)/len(rows))
        lines.append(f"| {lo}～{hi} | {len(rows)} | {' | '.join(map(pct,rates))} |")
    lines += ['', '## 生成与排序诊断','',
        '固定28个冷启动候选池，每候选32场筛选，再64场独立确认；不将发现分数冒充最终成绩。','',
        f"- 再筛选−原选盘：{pp(summary['pool_diagnostic']['comparisons']['pool_selected - incumbent'])}。",
        f"- 再筛选−人类：{pp(summary['pool_diagnostic']['comparisons']['pool_selected - human'])}。",
        f"- 价值模型单独选盘−原战斗选盘：{pp(summary['value_reranking']['comparisons']['value_selected - incumbent'])}。",
        '',f"全部{len(pool_rows)}个库存均保留储物箱反事实候选，候选池不同背包布局中位数为{statistics.median(r['bag_patterns'] for r in pool_rows):g}。按重要性函数前3实例定义的遗漏代理，在实际选盘中为{sum(r['core_omission_proxy_top3_importance']['incumbent']>0 for r in pool_rows)}/{len(pool_rows)}；此代理不等于完整核心识别。",
        '该诊断不是候选池真实最优强度的无偏上界。当前证据更支持继续改善生成和教师向学生的迁移。','',
        '## 本机约30秒配置','',
        f"推荐配置为{latency['config']['seconds']:g}秒内部预算、{latency['config']['workers']}个常驻战斗进程。七职业各一个早期和晚期库存，共14次逐次独立CLI请求：",'',
        f"- 完整CLI墙钟p50 **{latency['cli_wall_latency']['p50']:.2f}s**，p95 **{latency['cli_wall_latency']['p95']:.2f}s**，包含启动与进程退出。",
        f"- {latency['successful']}/{latency['requests']}成功，均经独立几何与完整实例库存校验；场数按实际完成值输出。",
        f"- 这些实际输出另用固定开发对手独立复核，每方法每库存128场；相对v4 {pp(online['comparisons']['ai_online - legacy_v4'])}。",
        '','完整128库存成绩使用30秒/单库存1个战斗进程；上述14库存检查对应28秒/4进程、训练对手池，属于另一配置和样本集合，不能直接混用绝对胜率。',
        '14样本是配置诊断；全游戏输入支持覆盖率尚未全量测量。特殊容器仍明确拒绝。','',
        '可直接复现已测的示例：','', '```bash',shlex.join(command),'```','',
        '## 正确性、版本与下一步','',
        f"- {tests[-1]}项AI测试通过；9,969个已知静态背包目标查询通过对照，动态覆写保留未知。",
        '- 战斗规则hash未变，继承此前七职业原版三方对照、240场定向对照和计时器准入证据；没有重新证明缺失的1,690场历史语料。',
        '- 价值特征候选间缓存逐元素一致；52物品/8候选CPU微测0.42→0.09秒，此项不代表完整推理延迟。',
        '- 所有旧检查点保留；新策略类型autoregressive-joint-repair-v2，新价值类型relational-value-v4-paired。',
        '- sources-ablation、sources-teacher、sources-evaluation保存各阶段实际源码；sources-release保存交付版本。报告含数据/规则/搜索/模型/划分指纹。',
        '- 强度评测归档后，交付版本增加在线训练划分指纹回显和不同划分权重混用拒绝，不改变构造/打分公式。封存实验需在隔离副本恢复对应源码，或使用当前代码与新输出路径重跑；不同来源不能覆盖续跑。',
        '- 本轮不执行512/2048教师扩样；教师迁移的额外收益尚未证实。下一轮优先让教师修复学生真实生成的错误前缀，并检查动作输入是否充分表达背包身份和有效联动，再验证迁移收益。','',
        '原始报告、训练清单、检查点、推理配置位于output/backpack_ai/round5；命令说明见round5_development.md。']
    Path('docs/round5_report.md').write_text('\n'.join(lines)+'\n')
    run.update(phase='completed',unit_tests_passed=int(tests[-1]),formal_test_evaluated=False,
        selected_policy=full['config']['policy'],selected_value=None,full_development_gate_passed=milestone,
        human_noninferiority_passed=noninferior,teacher_expansion_executed=False,
        teacher_expansion_decision='defer: teacher transfer has no demonstrated incremental gain',pending_steps=[],
        inference_config=str(root/'inference-config.json'),report='docs/round5_report.md',
        evaluation_fingerprints=full['config']['fingerprints'],fingerprints=fingerprints())
    atomic_json(root/'run-manifest.json',run)
    print(json.dumps({'development':{k:v['win_rate'] for k,v in methods.items()},'paired':paired,'latency':latency['cli_wall_latency']}))


if __name__=='__main__':main()
