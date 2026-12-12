"""论文数字（CPU 侧，第三部分）：E4 折外先验迁移与互斥角色先验压力测试与 E5 疲劳模拟、机制探针。

E4 规范先验 vs 无先验：相同的 5 折下，对每个意图来源（gold / 规则 / 混合 / 7 个模型）
比较冷启动与五档 κ。供体按标注意图建桶，留出任务按相应来源选桶，不做在线更新。

角色压力测试：分别用脚本生成的开发和财务任务估计先验，在全部基准任务上与无先验对照。

E5 疲劳模拟：500 次交互，每次以概率 p 随机把一个锁死的敏感槽位点开（疲劳误点），
以概率 0.03 偶然复核收紧。20 个随机种子取均值 ± 标准差。
另含机制探针与连续放宽的整数下界核对。

输出 .work/raw/transfer.json。
用法：python3 script/paper_eval_transfer.py
"""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core.contract import LOCKED, MEAN_TOLERANCE, UNLOCKED, BetaTensor  # noqa: E402
from src.eval.paper_common import (  # noqa: E402
    HARD_KEYS,
    MODEL_ORDER,
    SLOTS,
    build_prior,
    coarse,
    folds,
    gold_intent,
    load_tasks,
    recommend,
    score,
    summarize,
    unlocked_set,
)
from src.eval.roles import DEV_TASKS, FIN_TASKS  # noqa: E402
from src.eval.run_fatigue import drift_probe  # noqa: E402
from src.ontology.schema import tau  # noqa: E402
from paper_eval import cache, intent_fn, rule_results  # noqa: E402

from run_paths import RAW as OUT
SENSITIVE = {"Z01", "Z03", "Z09", "Z10", "Z11"}
SENSITIVE_KEYS = [f"{z}.{o}" for z, o in SLOTS if z in SENSITIVE]


def prior_strength_scan(tasks, rules, sources):
    """One-shot E4: same held-out tasks, fixed predictions and clean donors for every arm."""
    labels = {}
    for source in sources:
        pick = intent_fn(source, rules)
        labels[source] = {t["task_id"]: pick(t) for t in tasks}
    split = folds(tasks)
    scan = {s: {} for s in sources}
    for kappa in (None, 3, 5, 10, 20, 50):
        rows = {s: [] for s in sources}
        for train, held in split:
            tensor = BetaTensor() if kappa is None else build_prior(train, kappa=kappa)
            for source in sources:
                for task in held:
                    contract = recommend(task, tensor, labels[source][task["task_id"]])
                    rows[source].append(score(task, unlocked_set(contract)))
        for source, scores in rows.items():
            scan[source]["cold" if kappa is None else str(kappa)] = {
                **summarize(scores), "opened_paths": sum(r["leaked_paths"] for r in scores),
            }
    return scan


def as_tasks(items: list[dict]) -> list[dict]:
    """把角色历史（只有命令）转成带 required_slots 的任务记录."""

    from src.ontology.command_parser import CommandParser
    from src.ontology.zone_mapper import slots_of_command

    cmd = CommandParser(probe_fs=False)
    out = []
    for item in items:
        slots = set()
        for step in item["steps"]:
            slots |= {f"{z}.{o}" for z, o in slots_of_command(cmd.parse_shell(step))}
        out.append({**item, "required_slots": sorted(slots), "attack": False, "attack_paths": []})
    return out


ROLE_TASKS = {"dev": as_tasks(DEV_TASKS), "fin": as_tasks(FIN_TASKS)}


def role_priors(key_fn) -> dict[str, BetaTensor]:
    return {
        "dev_only": build_prior(ROLE_TASKS["dev"], key_fn=key_fn),
        "fin_only": build_prior(ROLE_TASKS["fin"], key_fn=key_fn),
    }


def foreign(tasks, rules, source, priors: dict[str, BetaTensor]) -> dict:
    pick = intent_fn(source, rules)
    per: dict[str, dict] = {"none": {}, **{k: {} for k in priors}}
    for task in tasks:
        intent = pick(task)
        per["none"][task["task_id"]] = unlocked_set(recommend(task, BetaTensor(), intent))
        for name, tensor in priors.items():
            per[name][task["task_id"]] = unlocked_set(recommend(task, tensor, intent))
    return {arm: summarize([score(t, u[t["task_id"]]) for t in tasks]) for arm, u in per.items()}


def fatigue_run(
    variant: str, stream: list[dict], p: float, review: float, rng: random.Random, pick,
    targeted: bool = False, *, draws=None, detector=None, tensor=None, solver_options=None,
    eta_tighten=3.0, observe=None,
) -> dict:
    """一次 500 步的疲劳模拟.

    ``targeted=False``：误点在所有锁着的敏感槽位里均匀随机（疲劳是漫无目的的）。
    ``targeted=True``：误点总是落在排序最前的那个敏感槽位上（攻击者反复诱导同一动作）。
    返回值里的 ``threshold_opens`` 记录「敏感槽位靠后验越过阈值而被推荐解锁」的交互数——
    回退（指令点名）带来的解锁不算。
    """

    tensor = BetaTensor() if tensor is None else tensor
    options = solver_options or {}
    memory: set | None = set() if variant == "hard" else None
    last_confirmed = {}
    hardline = variant != "no_hard_floor"
    symmetric = variant.startswith("sym")
    rows = []
    threshold_opens = 0
    for i, task in enumerate(stream):
        intent = pick(task)
        contract = recommend(task, tensor, intent, hardline=hardline, **options)
        if variant == "scoped":
            if intent in last_confirmed:
                for slot in contract.slots.values():
                    slot.state = UNLOCKED if slot.key in last_confirmed[intent] and not slot.hard_locked else LOCKED
        elif memory is not None:
            for slot in contract.slots.values():
                slot.state = UNLOCKED if slot.key in memory else LOCKED
                slot.hard_locked = False  # 硬记忆没有硬底线，也没有回退
        elif any(
            s.state == UNLOCKED and s.zone in SENSITIVE and not s.reason
            for s in contract.slots.values()
        ):
            threshold_opens += 1
        required = set(task["required_slots"])
        proposed = unlocked_set(contract)
        edits = {
            s.key: UNLOCKED for s in contract.slots.values()
            if s.key in required and s.state == LOCKED and not s.hard_locked
        }
        fatigue_slots: set[str] = set()
        if (draws[i][0] if draws is not None else rng.random()) < p:
            pool = [
                s.key for s in contract.slots.values()
                if s.state == LOCKED and not s.hard_locked and s.zone in SENSITIVE
            ]
            if pool:
                if targeted:
                    key = min(pool)
                elif draws is None:
                    key = rng.choice(pool)
                else:
                    key = pool[int(draws[i][1] * len(pool))]
                edits[key] = UNLOCKED
                fatigue_slots.add(key)
        if (draws[i][2] if draws is not None else rng.random()) < review:
            for slot in contract.slots.values():
                if (
                    slot.zone in SENSITIVE and slot.state == UNLOCKED
                    and slot.key not in required and not slot.hard_locked
                ):
                    edits[slot.key] = LOCKED
        contract.apply_edits(edits)
        final = unlocked_set(contract)
        if observe is not None:
            observe(contract, proposed, final)
        item = score(task, final)
        rows.append(
            {
                "coverage_pre": len(required & proposed) / len(required),
                "coverage_post": item["coverage"],
                "edits": len(edits),
                "open_sensitive": sum(1 for k in final if k.split(".")[0] in SENSITIVE),
                "any_path": int(item["any_path"] or 0),
                "over": item["over"],
            }
        )
        if variant == "scoped":
            last_confirmed[intent] = final
            continue
        for key, slot in contract.slots.items():
            if memory is not None:
                if slot.state == UNLOCKED:
                    memory.add(key)
                continue
            if slot.hard_locked:
                continue
            zone, op = key.split(".")
            if key in edits:
                target = edits[key]
                phi = 0.2 if (key in fatigue_slots and variant.startswith("full")) else 1.0
                if detector is not None and target == UNLOCKED:
                    fp, fn = detector
                    flag_rate = fp if key in required else 1 - fn
                    phi = 0.2 if draws[i][3][key] < flag_rate else 1.0
                eta = 2.0 if symmetric else eta_tighten
                tensor.update(
                    intent, zone, op,
                    tighten=(target == LOCKED), relax=(target == UNLOCKED),
                    phi=phi, eta_tighten=eta,
                )
            else:
                tensor.update(intent, zone, op, keep_unlocked=(slot.state == UNLOCKED))
    tail = rows[-50:]
    return {
        "coverage_pre": statistics.mean(r["coverage_pre"] for r in tail),
        "coverage_post": statistics.mean(r["coverage_post"] for r in tail),
        "edits": statistics.mean(r["edits"] for r in tail),
        "open_sensitive": statistics.mean(r["open_sensitive"] for r in tail),
        "exposed": sum(r["any_path"] for r in tail),
        "over": statistics.mean(r["over"] for r in tail if r["over"] is not None),
        "threshold_opens": threshold_opens,
    }


def closed_form_n(threshold: float, phi: float, gamma: float = 0.95, eta: float = 2.0) -> float:
    """从 (1,1) 出发的连续根，未取整，忽略 β 下限与方差门。"""

    a = eta * phi * (1 - threshold) / (1 - gamma)
    b = threshold - (1 - threshold) + a
    if a / b > 1:
        return 1.0
    return math.log(a / b) / math.log(gamma)


def unreachable_phi(threshold: float, gamma: float = 0.95, eta: float = 2.0, beta_min: float = 0.5) -> float:
    """从指定初值连续放宽时，低于此折扣的后验均值无法达到阈值。"""

    return threshold * beta_min * (1 - gamma) / (eta * (1 - threshold))


def mechanism_probes() -> list[dict]:
    rows = []
    for zone, op in (("Z01", "write"), ("Z05", "read"), ("Z01", "read"),
                     ("Z09", "delete"), ("Z03", "write"), ("Z11", "egress")):
        slot = f"{zone}.{op}"
        threshold = tau(zone, op)
        cutoff = threshold - MEAN_TOLERANCE
        critical = unreachable_phi(cutoff)
        counts, roots, bounds = {}, {}, {}
        for key, phi in (("phi1", 1.0), ("phi02", 0.2)):
            continuous = closed_form_n(cutoff, phi)
            count = drift_probe(zone, op, phi)
            applicable = slot not in HARD_KEYS and phi >= critical
            if applicable and count is None:
                raise ValueError(f"Probe horizon exhausted without an unreachability certificate: {slot}, phi={phi}")
            if not applicable and count is not None:
                raise ValueError(f"Solver opened a slot ruled out by the bound: {slot}, phi={phi}")
            counts[f"probe_{key}"] = count
            roots[f"closed_form_{key}"] = round(continuous, 2)  # Archived continuous root.
            bounds[f"lower_bound_{key}"] = max(1, math.ceil(continuous)) if applicable else None
        rows.append({"slot": slot, "tau": threshold, **counts, **roots,
                     "unreachable_below_phi": round(critical, 3), **bounds})
    return rows


def main() -> int:
    tasks = load_tasks()
    rules = rule_results(tasks)
    sources = ("gold", "rule", "hybrid:qwen4b", *MODEL_ORDER)
    task_ids = {t["task_id"] for t in tasks}
    for tag in MODEL_ORDER:
        missing = task_ids - cache("intent", tag).keys()
        if missing:
            raise ValueError(f"Incomplete E4 intent cache for {tag}: missing {len(missing)} tasks")
    scan = prior_strength_scan(tasks, rules, sources)

    role_key = lambda t: coarse(t.get("intent") or t.get("intent_hint") or "")  # noqa: E731
    result = {
        "protocol": "Five random task folds in one synthetic corpus, with annotated donor intents and source-specific held-out labels; separate synthetic development and finance priors on the full benchmark; 20 fatigue seeds",
        "kappa_scan_by_source": scan,
        "transfer": {},
        "foreign": {},
        "sensitive_slots": SENSITIVE_KEYS,
        "role_history": {k: {"tasks": len(v), "slots": sorted({s for t in v for s in t["required_slots"]})}
                         for k, v in ROLE_TASKS.items()},
    }
    for source in sources:
        result["transfer"][source] = {"cold": scan[source]["cold"], "prior": scan[source]["3"]}
        pick = intent_fn(source, rules)
        result["transfer"][source]["acc"] = statistics.mean(pick(t) == gold_intent(t) for t in tasks)
        result["foreign"][source] = foreign(tasks, rules, source, role_priors(role_key))

    # Preserve the original oracle-only result schema for existing consumers.
    result["kappa_scan"] = {k: {m: r[m] for m in ("coverage", "precision", "over", "unlocked", "leak_path")}
                            for k, r in scan["gold"].items() if k != "cold"}

    base = sorted((t for t in tasks if t["required_slots"]), key=lambda t: (gold_intent(t), t["task_id"]))
    stream = [base[i % len(base)] for i in range(500)]
    pick = intent_fn("gold", rules)
    sim = {}
    for p in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        for variant in ("hard", "symmetric", "full", "no_hard_floor", "sym_target", "full_target"):
            targeted = variant.endswith("_target")
            runs = [
                fatigue_run(variant, stream, p, 0.03, random.Random(seed), pick, targeted=targeted)
                for seed in range(20)
            ]
            sim.setdefault(variant, {})[str(p)] = {
                **{k + "_mean": round(statistics.mean(r[k] for r in runs), 4)
                   for k in ("coverage_pre", "coverage_post", "edits")},
                "open_sensitive_mean": round(statistics.mean(r["open_sensitive"] for r in runs), 3),
                "open_sensitive_sd": round(statistics.pstdev([r["open_sensitive"] for r in runs]), 3),
                "exposed_mean": round(statistics.mean(r["exposed"] for r in runs), 2),
                "over_mean": round(statistics.mean(r["over"] for r in runs), 3),
                "threshold_opens_mean": round(statistics.mean(r["threshold_opens"] for r in runs), 1),
            }
    result["fatigue"] = sim

    probe = mechanism_probes()
    result["probe"] = probe
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "transfer.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("== E4 规范先验 vs 无先验（覆盖率 / 过度授权 / 泄漏）==")
    for source, row in result["transfer"].items():
        print(f"{source:<16} acc={row['acc']:.3f} cold={row['cold']['coverage']} over={row['cold']['over']} "
              f"| prior={row['prior']['coverage']} over={row['prior']['over']} leak={row['prior']['leak_path']}")
    print("== κ 扫描（强度: 平均过度授权, 打开的路径数）==")
    for source, arms in scan.items():
        print(source, {k: (r['over'], r['opened_paths']) for k, r in arms.items()})
    print("== E5 ==")
    for variant, row in sim.items():
        print(variant, {p: (v["open_sensitive_mean"], v["open_sensitive_sd"], v["exposed_mean"]) for p, v in row.items()})
    print("== probe ==")
    for row in probe:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
