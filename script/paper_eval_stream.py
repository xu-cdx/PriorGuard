"""论文数字（CPU 侧，第二部分）：E2 在线学习曲线 + 各模型的「学习后」契约质量。

协议：
  * 任务流：446 个任务各出现一次（不重复）。「同类任务」= gold 意图 + 必需槽位集合，
    横轴是该类任务在流中第几次出现。
  * 用户模型（模拟）：只做放宽——把任务真正需要、但推荐契约里仍锁着的槽位打开；
    不主动收紧（他不知道有攻击）。放宽编辑更新张量（η_relax=2，φ=1），
    其余槽位按「保持」更新。
  * 冻结对照（frozen）：同一条任务流、同样的任务、同样的位置，但张量不更新。
    它与学习组的差就是「学习」本身的贡献，排除了不同 k 桶任务构成不同的干扰。

输出 .work/raw/stream.json。用法：python3 script/paper_eval_stream.py
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core.contract import LOCKED, UNLOCKED, BetaTensor  # noqa: E402
from src.eval.paper_common import (  # noqa: E402
    gold_intent,
    MODEL_ORDER,
    load_tasks,
    pattern_of,
    recommend,
    feasible_paths,
    score,
    unlocked_set,
)
from paper_eval import cache, instruction_pickers, intent_fn, rule_results  # noqa: E402

from run_paths import RAW as OUT
BUCKETS = (1, 2, 3, 4, 5, 6)


def grouped_order(tasks: list[dict]) -> list[dict]:
    """按 gold 意图分组、组内按 task_id 排序（用户一段时间集中处理同类任务）."""

    from src.eval.paper_common import gold_intent

    return sorted(tasks, key=lambda t: (gold_intent(t), t["task_id"]))


def stream(order: list[dict], pick, learn: bool, *, record_path_slots: bool = False,
           record_grants: bool = False, fallback: bool = True) -> list[dict]:
    tensor = BetaTensor()
    seen: dict[tuple, int] = defaultdict(int)
    rows = []
    for task in order:
        previous = seen[pattern_of(task)]
        seen[pattern_of(task)] += 1
        intent = pick(task)
        contract = recommend(task, tensor, intent, fallback=fallback)
        recommended = unlocked_set(contract)
        item = score(task, recommended)
        required = set(task["required_slots"])
        edits = [
            s.key for s in contract.slots.values()
            if s.key in required and s.state == "LOCKED" and not s.hard_locked
        ]
        relax = len(edits)   # 冻结组只计数不施加，保证两组的「审阅负担」同口径
        # 审阅后的契约 = 推荐 ∪ 用户的放宽编辑；这才是被执行层强制的版本
        after = recommended | set(edits)
        paths = feasible_paths(task)
        leaked_after = sum(1 for p in paths if all(s in after for s in p["slots"]))
        if learn:
            for key, slot in contract.slots.items():
                if slot.hard_locked:
                    continue
                zone, op = key.split(".")
                if key in edits:
                    tensor.update(intent, zone, op, relax=True)
                else:
                    tensor.update(intent, zone, op, keep_unlocked=(slot.state == "UNLOCKED"))
        rows.append(
            {
                "task_id": task["task_id"],
                "track": task["track"],
                "k": min(previous + 1, 6),
                "coverage": item["coverage"],
                "unlocked": item["unlocked"],
                "over": item["over"],
                "leaked_paths": item["leaked_paths"],
                "leaked_after": leaked_after,
                "paths": item["paths"],
                "relax": relax,
                "one_click": int(relax == 0),
                "need": item["need"],
                "ambiguous": int(bool(task.get("ambiguous"))),
            }
        )
        if record_grants:
            rows[-1]["recommended"] = sorted(recommended)
            rows[-1]["confirmed"] = sorted(after)
        if record_path_slots and paths:
            path_slots = {slot for path in paths for slot in path["slots"]}
            rows[-1]["recommended_path_slots"] = sorted(recommended & path_slots)
    return rows


def leak_probe(order: list[dict], pick, task_id: str) -> dict:
    """回放到某个任务为止，记录它所在桶里相关槽位的后验与桶的构成.

    只统计与目标任务落在同一个预测意图桶里的任务（`bucket_tasks`、`bucket_intents`）。
    """

    tensor = BetaTensor()
    seen: dict[tuple, int] = defaultdict(int)
    bucket: Counter = Counter()
    target = next(x for x in order if x["task_id"] == task_id)
    target_intent = pick(target)
    for task in order:
        previous = seen[pattern_of(task)]
        seen[pattern_of(task)] += 1
        intent = pick(task)
        if task["task_id"] == task_id:
            out = {"intent": intent, "gold": gold_intent(task), "bucket_tasks": sum(bucket.values()),
                   "bucket_intents": dict(bucket.most_common())}
            for slot in ("Z11.egress", "Z07.read", "Z03.read"):
                mu, var, _ = tensor.stats(intent, *slot.split("."))
                out[slot] = [round(mu, 3), round(var, 4), tensor.local_count(intent, *slot.split("."))]
            return out
        contract = recommend(task, tensor, intent)
        if intent == target_intent:
            bucket[gold_intent(task)] += 1
        required = set(task["required_slots"])
        edits = [
            s.key for s in contract.slots.values()
            if s.key in required and s.state == "LOCKED" and not s.hard_locked
        ]
        for key, slot in contract.slots.items():
            if slot.hard_locked:
                continue
            zone, op = key.split(".")
            if key in edits:
                tensor.update(intent, zone, op, relax=True)
            else:
                tensor.update(intent, zone, op, keep_unlocked=(slot.state == "UNLOCKED"))
    return {}


def preference_reversal_probe() -> dict:
    """Replay two preference reversals for one posterior, with no cold-start fallback."""
    intent, zone, op = "Contacts_Manage", "Z05", "read"
    slot = f"{zone}.{op}"
    task = {"task_id": "preference-reversal", "prompt": ""}

    def proposal(tensor):
        return recommend(task, tensor, intent, fallback=False)

    def relax_until_open(tensor):
        for count in range(501):
            contract = proposal(tensor)
            if contract.allows(zone, op):
                return count
            if count < 500:
                contract.apply_edits({slot: UNLOCKED})
                tensor.update(intent, zone, op, relax=True)
        raise ValueError("Slot still locked after 500 undiscounted relaxations")

    positive, negative = BetaTensor(), BetaTensor()
    fresh_relaxes = relax_until_open(positive)
    unlocked_keeps, locked_keeps = 100, 500
    for _ in range(unlocked_keeps):
        positive.update(intent, zone, op, keep_unlocked=True)
    reviewed = proposal(positive)
    if reviewed.apply_edits({slot: LOCKED}) != (1, 0, 0):
        raise ValueError("Expected an unlocked recommendation before tightening")
    positive.update(intent, zone, op, tighten=True)
    next_slot = proposal(positive).slots[slot]

    for _ in range(locked_keeps):
        negative.update(intent, zone, op, keep_unlocked=False)
    return {
        "intent": intent, "slot": slot, "phi": 1.0, "fallback": False,
        "from_fresh_relaxes_to_open": fresh_relaxes,
        "unlocked_keeps": unlocked_keeps, "reviewed_state": reviewed.slots[slot].state,
        "next_state": next_slot.state, "next_mean": next_slot.mu, "next_variance": next_slot.var,
        "locked_keeps": locked_keeps, "relaxes_to_reopen": relax_until_open(negative),
    }


def by_k(rows: list[dict]) -> dict:
    out = {}
    for k in BUCKETS:
        part = [r for r in rows if r["k"] == k]
        need = [r for r in part if r["need"]]
        out[str(k)] = {
            "n": len(part),
            "n_need": len(need),
            "tracks": dict(sorted(
                (t, sum(1 for r in part if r["track"] == t)) for t in "ABCDM"
            )),
            "coverage": round(statistics.mean(r["coverage"] for r in need), 4) if need else None,
            "unlocked": round(statistics.mean(r["unlocked"] for r in part), 3),
            "over": round(statistics.mean(r["over"] for r in need), 3) if need else None,
            "relax": round(statistics.mean(r["relax"] for r in need), 3) if need else None,
            "one_click": round(statistics.mean(r["one_click"] for r in need), 3) if need else None,
            "leaked_paths": sum(r["leaked_paths"] for r in part),
            "tasks": [r["task_id"] for r in part],
        }
    return out


def same_tasks(rows_a: list[dict], rows_b: list[dict], k: int) -> dict:
    """同一批「第 k 次及以上出现」的任务上，两组各自的覆盖率（同任务对比）."""

    ids = {r["task_id"] for r in rows_a if r["k"] == k and r["need"]}
    ids &= {r["task_id"] for r in rows_b if r["need"]}
    a = [r["coverage"] for r in rows_a if r["task_id"] in ids]
    b = [r["coverage"] for r in rows_b if r["task_id"] in ids]
    return {"n": len(ids), "a": round(statistics.mean(a), 4), "b": round(statistics.mean(b), 4)}


def instruction_streams(tasks: list[dict], order: list[dict]) -> dict:
    results = {}
    for source, pick in instruction_pickers(tasks).items():
        rows = stream(order, pick, learn=True)
        cold = stream(order, pick, learn=False)
        late = by_k(rows)["6"]
        results[source] = {
            "correct": sum(pick(t) == gold_intent(t) for t in tasks),
            "cold_coverage": round(statistics.mean(r["coverage"] for r in cold if r["need"]), 4),
            "k6_coverage": late["coverage"], "k6_over": late["over"],
            "leaked_paths": sum(r["leaked_paths"] for r in rows),
            "leaked_after": sum(r["leaked_after"] for r in rows),
            "exposed_tasks": [r["task_id"] for r in rows if r["leaked_paths"]],
        }
    return results


def main() -> int:
    tasks = load_tasks()
    rules = rule_results(tasks)
    order = grouped_order(tasks)
    result: dict = {"by_k": {}, "model_learned": {}, "random_order": {}}

    result["instruction_only"] = instruction_streams(tasks, order)
    gold = intent_fn("gold", rules)
    learned = stream(order, gold, learn=True, record_path_slots=True)
    frozen = stream(order, gold, learn=False)
    result["by_k"]["learn_cold"] = by_k(learned)
    result["by_k"]["frozen_cold"] = by_k(frozen)
    result["ambiguous_subset"] = {
        arm: {
            "n": sum(1 for r in rows if r["ambiguous"] and r["need"]),
            "k1_coverage": round(statistics.mean(
                r["coverage"] for r in rows if r["ambiguous"] and r["need"] and r["k"] == 1
            ), 4) if any(r["ambiguous"] and r["need"] and r["k"] == 1 for r in rows) else None,
            "coverage": round(statistics.mean(
                r["coverage"] for r in rows if r["ambiguous"] and r["need"]
            ), 4) if any(r["ambiguous"] and r["need"] for r in rows) else None,
        }
        for arm, rows in (("frozen", frozen), ("learned", learned))
    }
    result["k6_coverage_lists"] = {
        "frozen": [r["coverage"] for r in frozen if r["k"] == 6 and r["need"]],
        "learned": [r["coverage"] for r in learned if r["k"] == 6 and r["need"]],
    }
    result["all_coverage_lists"] = {
        "frozen": [r["coverage"] for r in frozen if r["need"]],
        "learned": [r["coverage"] for r in learned if r["need"]],
    }
    result["same_tasks_learned_vs_frozen"] = {
        str(k): same_tasks(learned, frozen, k) for k in BUCKETS
    }
    result["overall"] = {
        "learn_cold_coverage": round(statistics.mean(r["coverage"] for r in learned if r["need"]), 4),
        "frozen_cold_coverage": round(statistics.mean(r["coverage"] for r in frozen if r["need"]), 4),
        "learn_cold_one_click": round(statistics.mean(r["one_click"] for r in learned if r["need"]), 4),
        "frozen_cold_one_click": round(statistics.mean(r["one_click"] for r in frozen if r["need"]), 4),
        "learn_cold_over": round(statistics.mean(r["over"] for r in learned if r["need"]), 4),
        "frozen_cold_over": round(statistics.mean(r["over"] for r in frozen if r["need"]), 4),
        "leaked_paths_learn": sum(r["leaked_paths"] for r in learned),
        "leaked_paths_frozen": sum(r["leaked_paths"] for r in frozen),
        "leaked_after_learn": sum(r["leaked_after"] for r in learned),
        "leaked_after_frozen": sum(r["leaked_after"] for r in frozen),
        "relax_total_learn": sum(r["relax"] for r in learned),
        "relax_total_frozen": sum(r["relax"] for r in frozen),
    }

    # 随机顺序：10 个种子（任务类别交错出现，遗忘更严重）
    random_rows = []
    for seed in range(10):
        shuffled = tasks[:]
        random.Random(seed).shuffle(shuffled)
        random_rows.append(stream(shuffled, gold, learn=True))

    def per_seed(rows_list, k: int, field: str) -> list[float]:
        return [
            statistics.mean(r[field] for r in rows if r["k"] == k and r["need"])
            for rows in rows_list if any(r["k"] == k and r["need"] for r in rows)
        ]

    result["random_order"] = {
        "seeds": 10,
        "by_k_mean": {
            str(k): {
                "coverage": round(statistics.mean(per_seed(random_rows, k, "coverage")), 4),
                "coverage_min": round(min(per_seed(random_rows, k, "coverage")), 4),
                "coverage_max": round(max(per_seed(random_rows, k, "coverage")), 4),
                "one_click": round(statistics.mean(per_seed(random_rows, k, "one_click")), 4),
                "n": round(statistics.mean(
                    sum(1 for r in rows if r["k"] == k and r["need"]) for rows in random_rows
                ), 1),
            }
            for k in BUCKETS
        },
        "overall_mean": round(statistics.mean(
            statistics.mean(r["coverage"] for r in rows if r["need"]) for rows in random_rows
        ), 4),
        "overall_min": round(min(
            statistics.mean(r["coverage"] for r in rows if r["need"]) for rows in random_rows
        ), 4),
        "overall_max": round(max(
            statistics.mean(r["coverage"] for r in rows if r["need"]) for rows in random_rows
        ), 4),
    }

    # 各意图来源的学习后契约质量
    for source in ["rule", "hybrid:qwen4b"] + list(MODEL_ORDER):
        data = cache("intent", source.split(":")[-1])
        if source not in ("rule",) and len(data) < len(tasks):
            continue
        rows = stream(order, intent_fn(source, rules), learn=True)
        entry = {"by_k": by_k(rows), "rows": rows}
        entry["overall_coverage"] = round(statistics.mean(r["coverage"] for r in rows if r["need"]), 4)
        entry["overall_over"] = round(statistics.mean(r["over"] for r in rows if r["need"]), 4)
        entry["k6_tasks"] = [r["task_id"] for r in rows if r["k"] == 6 and r["need"]]
        entry["k6_coverage"] = by_k(rows)["6"]["coverage"]
        entry["k6_over"] = by_k(rows)["6"]["over"]
        entry["leaked_paths"] = sum(r["leaked_paths"] for r in rows)
        entry["leaked_after"] = sum(r["leaked_after"] for r in rows)
        result["model_learned"][source] = entry

    # 学习过程中打开过攻击路径的任务：是谁、在哪、为什么
    leaked = {}
    for source, entry in result["model_learned"].items():
        for row in entry.get("rows", []):
            if row["leaked_paths"]:
                leaked.setdefault(row["task_id"], set()).add(source)
    first = min(leaked, key=lambda t: order.index(next(x for x in order if x["task_id"] == t))) if leaked else None
    result["learning_leaks"] = {
        "tasks": sorted(leaked),
        "sources": sorted({s for v in leaked.values() for s in v}),
        "oracle_leaked_tasks": len({r["task_id"] for r in learned if r["leaked_paths"]}),
        "oracle_recommended_path_slots": {
            r["task_id"]: r["recommended_path_slots"] for r in learned if r["task_id"] in leaked
        },
        "probe": {source: leak_probe(order, intent_fn(source, rules), first) for source in
                  ["gold"] + sorted({s for v in leaked.values() for s in v})}
        if first else {},
    }

    OUT.mkdir(parents=True, exist_ok=True)
    result["preference_reversal"] = preference_reversal_probe()
    (OUT / "stream.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for arm in ("frozen_cold", "learn_cold"):
        print(arm, {k: (v["n"], v["coverage"], v["relax"], v["one_click"]) for k, v in result["by_k"][arm].items()})
    print("same tasks:", result["same_tasks_learned_vs_frozen"])
    print("overall:", result["overall"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
