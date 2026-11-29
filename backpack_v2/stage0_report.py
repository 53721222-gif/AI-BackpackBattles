"""Summarize recorded stage-0 evidence without changing solver selection."""
import argparse
from collections import Counter
import json
from pathlib import Path

from backpack_ai.provenance import atomic_json
from backpack_v2.stage0_benchmark import OUT, check_rules


def read(path):
    return json.loads(path.read_text())


def aggregate(output=OUT):
    exam = read(output/"exam.json")
    by_case = {c["id"]: c for c in exam["cases"]}
    arms = {}
    for arm in ("default-auto", "default", "frozen-v3", "joint-diagnostic"):
        cases = []
        for case_id, case in by_case.items():
            reports = [read(p) for p in sorted((output/arm/case_id).glob("*/report.json"))]
            if not reports:
                continue
            searches = [read(output/arm/case_id/str(r["seed"])/"search.json") for r in reports]
            counts = Counter()
            rules = [dict(rule=rule, generated_hits=0, returned_hits=0) for rule in case["rules"]]
            best_joint = 0
            generated = 0
            near = []
            witness_levels = check_rules(case["witness_board"], case["rules"])["checks"]
            strict_thresholds = [r["rule"]["minimum"] if r["rule"]["kind"] == "gem" else
                                 max(r["value"], r["rule"]["minimum"]) for r in witness_levels]
            strict_trials = 0
            for search, report in zip(searches, reports, strict=True):
                row_checks = []
                strict_found = False
                for row in search["audit"]["candidates"]:
                    if not row["within_budget"]:
                        continue
                    checks = check_rules(row["board"], case["rules"])
                    generated += 1
                    for rule, check in zip(rules, checks["checks"], strict=True):
                        rule["generated_hits"] += int(check["passed"])
                    joint = sum(c["passed"] for c in checks["checks"])
                    strict_found |= all(c["value"] >= threshold for c, threshold in
                                        zip(checks["checks"], strict_thresholds, strict=True))
                    best_joint = max(best_joint, joint)
                    row_checks.append((joint, checks["progress"], row["id"], row, checks))
                strict_trials += int(strict_found)
                for rule, check in zip(rules, report["returned_geometry"]["checks"], strict=True):
                    rule["returned_hits"] += int(check["passed"])
                if row_checks:
                    joint, progress, cid, row, checks = max(row_checks, key=lambda x: x[:3])
                    near.append(dict(seed=search["seed"], id=cid, joint=joint, progress=progress,
                                     status=row["status"], checks=checks["checks"]))
                counts.update(report["complete_status_counts"])
            dynamic_available = bool(case["dynamic"])
            trials = len(reports)
            geometry_trials = sum(r["geometry_complete"] > 0 for r in reports)
            complete_trials = sum(r["mechanism_complete"] > 0 for r in reports)
            returned_geometry = sum(r["returned_geometry"]["passed"] for r in reports)
            mode_gap = any(r.get("witness_shadow_live_dynamic", {}).get("passed", False)
                           for r in reports if r.get("witness_shadow_live_dynamic"))
            if geometry_trials == 0:
                diagnosis = "完整几何未进池；先补候选"
            elif strict_trials == 0:
                diagnosis = "最低几何条件进池，参考关系水平未进池"
            elif dynamic_available and complete_trials == 0:
                diagnosis = "几何进池但事件未达标；"+("默认模拟模式阻断参考盘" if mode_gap else "先查启动/时序")
            elif counts.get("static_screen_rejected", 0) and not counts.get("race_not_returned", 0) and not counts.get("returned", 0):
                diagnosis = "完整候选被静态初筛挡住；独立胜率决定是否误筛"
            elif counts.get("race_not_returned", 0):
                diagnosis = "完整候选进入竞速；有未返回候选"
            else:
                diagnosis = "已有完整候选返回"
            row = dict(id=case_id, name=case["name"], trials=trials,
                       geometry_recall_trials=geometry_trials, complete_recall_trials=complete_trials,
                       witness_level_geometry_trials=strict_trials, witness_level_thresholds=strict_thresholds,
                       returned_geometry_trials=returned_geometry,
                       dynamic_checks_available=dynamic_available, mode_gap_on_witness=mode_gap,
                       diagnosis=diagnosis, complete_status_counts=dict(counts),
                       proposed_in_budget=generated, best_joint_rules=best_joint,
                       rule_hits=rules, near_misses=near,
                       returned_wr=sum(r["returned_independent"]["win_rate"] for r in reports)/trials,
                       human_wr=reports[0]["reference_independent"]["win_rate"],
                       wall_s=[s["wall_s"] for s in searches],
                       copy_overhead_s=[s["audit"]["observer_copy_overhead_s"] for s in searches],
                       online_total_sims=[s["result"]["total_sims"] for s in searches],
                       online_candidate_counts=[len(s["audit"]["candidates"]) for s in searches],
                       witness_kind=case["witness"],
                       representatives=[dict(seed=r["seed"], **candidate) for r in reports for candidate in r["representatives"]])
            cases.append(row)
        if cases:
            arms[arm] = cases
    result = dict(schema=1, arms=arms,
                  interpretation="Challenge exams selected for inventories and geometry, not a representative development set. "
                  "No strategy changes or training. Counts include complete duplicate proposals; recall is per search run. "
                  "Repeated seeds share one independent 128-fight panel; human outcomes are not independent repeats. "
                  "Static filtering blends neural score, heuristic, diversity and operator quotas; do not blame the network alone. "
                  "Independent replays use current native library and the arm's deferred mode; frozen-v3 refers to search engine/weights.")
    atomic_json(output/"diagnostic-summary.json", result)
    return result


def render(output=OUT, *, data=None):
    data = aggregate(output) if data is None else data
    lines = ["# 阶段 0：后期摆盘候选体检", "",
             "只加默认关闭的观察记录；没有改生成策略、模型、模拟器、默认发布配置，也没有训练。", "",
             "每盘库存来自不同整局。10 盘均有合法几何见证：8 盘直接是人类原盘，2 盘离线移位/入库得到见证，未注入搜索。", "",
             "输入去除坐标、旋转、原盘顺序、仓库归属，并拆下全部宝石。所有物品实例、宝石总量和持久效果保持。", "",
             "当前默认权重/方法：v4 Policy/Surrogate + v3 搜索 + live_deferred=False；无 active-release 清单。每次请求 28 秒，10 个模拟线程。", "",
             "`default` 是固定 CPU、Torch 1 线程的历史评测配置，每盘 3 个种子；`default-auto` 使用本机自动选择的设备及正常 Torch CPU 线程，每盘至少 1 个种子，蛇蛇战镰 3 个。两者分开报告。", "",
             "在线计时包含对手打包，不包含模型/语义目录预热；保存及所有离线诊断另计。超过 28 秒的调用如实报告，不能视为通过硬时限。", "",
             "事件检查使用独立的 3 个对手，观察前 15 秒（早死则缩短），要求 3/3 达标。胜率复核另外使用 128 场，不与搜索和事件检查共享对手组。", "",
             "神灯必须出现 DamageBuff 事件，普通周期 Activation 不算吹响。牌链检查所有库存卡牌可达、莲花和青蛙实际激活。", "",
             "线圈 miniActivate 次数和不愈转化伤害暂无法由现有日志可靠归因；工程师只验电路可达与神灯加伤，打牌只验连通与启动，不把缺失计数说成已验证。", "",
             "森林巨龙/圣矛及毒矛冰本轮只有几何断言，没有完整的动态验收；表中这两盘的“机制进池”沿用几何结果。", "",
             "火鞭库存具备供刺、转火、复制、回耐，缺国王黏黏，不考该生存分支。投石护甲来源按原版 Stoned 脚本核对，护符检查连接 Stoned 与 Hardwood。", ""]
    for arm, cases in data["arms"].items():
        lines += [f"## {arm}", "", "| 考卷 | 最低几何条件进池 | 参考关系水平进池 | 含事件条件进池 | 终盘胜率 | 人类原盘 | 诊断 |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for row in cases:
            lines.append(f"| {row['name']} | {row['geometry_recall_trials']}/{row['trials']} | {row['witness_level_geometry_trials']}/{row['trials']} | {row['complete_recall_trials']}/{row['trials']} | "
                         f"{row['returned_wr']:.2%} | {row['human_wr']:.2%} | {row['diagnosis']} |")
        walls = [v for r in cases for v in r["wall_s"]]
        overhead = [v for r in cases for v in r["copy_overhead_s"]]
        lines += ["", f"求解调用 {len(walls)} 次；实际墙钟 {min(walls):.2f}–{max(walls):.2f} 秒，超过 28 秒 {sum(v>28 for v in walls)} 次。",
                  f"候选复制计时均值 {sum(overhead)/len(overhead):.3f} 秒/次；这不是全部观测开销，也不是统计上的零影响保证。", ""]
    unavailable = output/"frozen-v3-unavailable.json"
    if unavailable.exists():
        lines += ["## 冻结 v3 对照不可用", "",
                  "旧 v3 权重与当前语义输入维度不兼容，严格加载已停止该对照，没有把启发式回退当成冻结 v3。历史 49.02% 等数字仍引用既有独立开发报告，本次没有重新测得该总体基线。", ""]
    shadow_path = output/"shadow-live-summary.json"
    if shadow_path.exists():
        shadows = read(shadow_path)["reports"]
        lines += ["## 同一批 CPU 终盘的延迟事件模式复核", "",
                  "下面只把已保存的盘重新打分，未重新搜索、未训练，不能称为搜索改进。双方使用同一份独立面板，仅切换现有 live_deferred=True。", "",
                  "| 考卷 | 已有 AI 终盘平均胜率 | 人类原盘胜率 |", "|---|---:|---:|"]
        for case in read(output/"exam.json")["cases"]:
            rows=[r for r in shadows if r["case_id"]==case["id"]]
            if rows:
                lines.append(f"| {case['name']} | {sum(r['returned']['win_rate'] for r in rows)/len(rows):.2%} | {rows[0]['human']['win_rate']:.2%} |")
        lines += ["", "默认模式和 live 模式的结果不可混作同一基线。部分有牌库存的默认模式没有翻牌，需先解决评估配置一致性，再讨论用这些胜负训练排序。", ""]
        lines += ["## 候选在哪里退出（CPU 三种子）", "",
                  "下面统一统计达到最低几何条件的提案，事件是否达标另见前表。包含重复提案；未返回不等于真实胜率更低。", "",
                  "| 考卷 | 几何达标提案 | 静态初筛淘汰 | 竞速后未返回 | 去重合并 | 最终返回 |",
                  "|---|---:|---:|---:|---:|---:|"]
        for case in read(output/"exam.json")["cases"]:
            rows=[r for r in shadows if r["case_id"]==case["id"]]
            counts=Counter()
            for row in rows:
                counts.update(row["geometry_status_counts"])
            lines.append(f"| {case['name']} | {sum(counts.values())} | {counts['static_screen_rejected']} | "
                         f"{counts['race_not_returned']} | {counts['deduplicated']} | {counts['returned']} |")
        lines += ["", "每个状态组预先按在线静态分选一个代表，再用共同的独立对局复核，逐场胜负和与终盘的配对差值保存在 report.json / shadow-live.json。没有按独立复核成绩挑最好的一盘来展示。", ""]
    oracle_path=output/"oracle-mode-control.json"
    if oracle_path.exists():
        control=read(oracle_path)
        lines += ["## 原版模式核对", "",
                  f"同一份打牌参考盘、对手和种子，在原版前 15 秒观察到 {len(control['oracle_activation_events'])} 次莲花/青蛙激活事件；"
                  f"默认 C++ 模式通过 {control['native_default']['passes']}/{control['native_default']['fights']} 场事件检查，"
                  f"live 模式通过 {control['native_live']['passes']}/{control['native_live']['fights']} 场。"
                  "这项检查只证明该用例中的模式差异，不代替全模拟器对拍。", ""]
    lines += ["参考关系水平：逐条达到合法见证的关系数量（宝石宿主仍按至少一个，不强求复制参考盘的宝石数量）。这是补充的严格几何诊断，不等于已证明候选战斗强度相同。最低门槛和严格门槛同时展示，避免把浅层联动说成已追平人类。", "",
              "## 复跑", "", "```sh", ".venv-backpack-ai/bin/python -m unittest backpack_v2.test_stage0 -v",
              ".venv-backpack-ai/bin/python -m backpack_v2.stage0_diagnose",
              ".venv-backpack-ai/bin/python -m backpack_v2.stage0_controls",
              ".venv-backpack-ai/bin/python -m backpack_v2.stage0_report", "```", "",
              "`exam.json` 保存库存、参考、见证和断言；`manifest.json` 保存权重、模拟器和代码哈希；每次运行有 `search.json` 完整提案与去向、`report.json` 机制和配对胜负。配置变化时必须使用新输出目录，防止混用旧结果。", "",
              "`diagnostic-summary.json` 包含每个单项条件的命中次数、最接近的候选以及完整候选的淘汰位置。日志范围为各生成器返回的完整提案；不含构造途中的部分摆放或返回 None 的失败尝试。", "",
              "这是挑战考卷，不代表自然库存频率，不用于估计全体后期增益。不同种子复用了同一个复核面板，不把人类原盘的重复计分当作新增独立样本。", "",
              "静态初筛还包含机制启发式、袋型多样性及操作名额。只看到候选被筛掉，不能证明神经网络排错；必须结合独立配对胜负。竞速未返回也不能直接等同于真实胜率更低。", "",
              "未开启阶段 1–4；阶段 3 的训练条件尚需数据证明。"]
    brief=["优先结论：先处理关键组合的候选缺口和评估模式一致性，当前证据不足以支持扩大网络训练。", ""]
    snake_rows=[r for cases in data["arms"].values() for r in cases if r["id"]=="01-snake-scythe"]
    if snake_rows:
        trials=sum(r["trials"] for r in snake_rows)
        recalled=sum(r["geometry_recall_trials"] for r in snake_rows)
        host_hits=sum(rule["generated_hits"] for r in snake_rows for rule in r["rule_hits"] if rule["rule"]["kind"]=="gem")
        brief += [f"- 蛇蛇战镰：默认 CPU、自动设备与现有 joint 共 {trials} 次搜索，完整预设条件进池 {recalled} 次；腐败水晶→国王黏黏宿主关系命中 {host_hits} 次。完整合法人类参考盘存在，库存不足和几何不可行不是这盘的解释。"]
    if oracle_path.exists():
        if read(oracle_path)["oracle_activation_events"]:
            brief += ["- 打牌：几何达标候选确实出现过；原版与 C++ live 模式能翻牌，当前默认延迟事件模式未通过同盘检查。先统一评估配置，避免把它误诊为纯排序或训练问题。"]
        else:
            brief += ["- 打牌：默认与 live 模式表现不同，但本次原版检查尚未确认翻牌，不能据此判定哪种模式正确。"]
    integrity_path=output/"integrity.json"
    if integrity_path.exists():
        integrity=read(integrity_path)
        brief += [f"- 完整性：{sum(integrity['searches'].values())} 次搜索、{integrity['complete_proposals_checked']:,} 个完整提案逐一通过合法性和库存守恒检查；没有将参考答案作为搜索起点。"]
    brief += ["- 没有训练、改默认发布配置或改模拟器；诊断开关默认关闭。"+
              ("旧 v3 严格加载不兼容，未伪造替代基线。" if unavailable.exists() else ""), ""]
    lines=lines[:2]+brief+lines[2:]
    (output/"report.md").write_text("\n".join(lines)+"\n")
    print(output/"report.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    render(parser.parse_args().output)
