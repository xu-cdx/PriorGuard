"""论文数字（CPU 侧，第一部分）：基准统计、开销、E0 意图抽取、E1 静态策略、E5 消融。

协议：历史相关的策略（先验 / 检索式先验 / k-NN / few-shot RAG）用 5 折交叉验证，
每个任务的历史取自其余 4 折，因此每个任务恰好被留出评测一次；
历史无关的策略（全锁 / 全开 / 直接填 / PriorGuard 冷启动）直接在全部任务上评测。
所有策略最后都在同一批 446 个任务上汇总。

输出 .work/raw/main.json。用法：python3 script/paper_eval.py
依赖 script/paper_llm.py 的缓存（data/paper_llm/）；缓存不全时对应条目记入 missing。
"""

from __future__ import annotations

import json
import statistics
import struct
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core.contract import BetaTensor  # noqa: E402
from src.eval.baseline_knn import bigrams, cosine  # noqa: E402
from src.eval.paper_common import (  # noqa: E402
    HARD_KEYS,
    LLM_CACHE,
    MODELS,
    MODEL_ORDER,
    SLOTS,
    attack_class,
    build_prior,
    feasible_paths,
    fine,
    folds,
    gold_intent,
    grouped_folds,
    load_tasks,
    recommend,
    score,
    summarize,
    unlocked_set,
)
from src.eval.retrieval_prior import slot_frequencies  # noqa: E402
from src.eval.run_contract_eval import _SUB_INTENT  # noqa: E402
from src.eval.task_builder import TRACK_A, TRACK_B, load as load_source_rows  # noqa: E402
from src.ontology.command_parser import CommandParser  # noqa: E402
from src.ontology.schema import INTENTS  # noqa: E402
from src.slm.intent_extractor import RuleBackend  # noqa: E402

from run_paths import RAW as OUT
SLOT_KEYS = [f"{z}.{o}" for z, o in SLOTS]

# PriorGuard 的静态变体（均为 gold 意图；learned 见 paper_eval_stream.py）
VARIANTS = (
    ("pg_cold", "cold", {}),
    ("pg_prior", "prior", {}),
    ("pg_retrieval", "cold", {"retrieval": True}),
    ("pg_prior_retrieval", "prior", {"retrieval": True}),
    ("pg_strict", "prior", {"z11": "strict"}),
    ("pg_relaxed", "prior", {"z11": "relaxed"}),
    ("pg_no_hard_floor", "prior", {"hardline": False}),
    ("pg_no_fallback", "prior", {"fallback": False}),
)


def cache(kind: str, tag: str) -> dict:
    path = LLM_CACHE / kind / f"{tag}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def rule_results(tasks: list[dict], *, instruction_only: bool = False) -> dict:
    backend, cmd = RuleBackend(), CommandParser(probe_fs=False)
    out = {}
    for task in tasks:
        parsed = cmd.parse_shell("" if instruction_only else (task.get("steps") or [""])[0])
        # 微秒级耗时要取多次中的最小值：机器负载会让平均值在 30–80 µs 之间抖动
        runs = [backend.extract(task["prompt"], parsed) for _ in range(5)]
        result = runs[0]
        out[task["task_id"]] = {
            "intent": result.intent,
            "score": result.slots["score"],
            "margin": result.slots["margin"],
            "ms": min(r.latency_ms for r in runs),
        }
    return out


def accepts_rule(rule: dict) -> bool:
    return rule["score"] >= 1.0 and rule["margin"] >= 0.0


def rule_step_ablation(tasks: list[dict], rules: dict) -> dict:
    """Compare the recorded draft step with an empty step for the same instruction."""
    backend = RuleBackend()
    empty_step = CommandParser(probe_fs=False).parse_shell("")
    tensor = BetaTensor()
    with_step_correct = without_step_correct = changed_intents = changed_grants = 0
    for task in tasks:
        with_step = rules[task["task_id"]]["intent"]
        without_step = backend.extract(task["prompt"], empty_step).intent
        gold = gold_intent(task)
        with_step_correct += with_step == gold
        without_step_correct += without_step == gold
        if with_step != without_step:
            changed_intents += 1
            with_grants = unlocked_set(recommend(task, tensor, with_step))
            without_grants = unlocked_set(recommend(task, tensor, without_step))
            changed_grants += with_grants != without_grants
    return {"tasks": len(tasks), "with_step_correct": with_step_correct,
            "without_step_correct": without_step_correct, "changed_intents": changed_intents,
            "changed_cold_grant_sets": changed_grants}


def intent_fn(source: str, rules: dict, *, cache_kind: str = "intent"):
    """source: gold | rule | hybrid:<tag> | <tag>."""

    if source == "gold":
        return lambda task: gold_intent(task)
    if source == "rule":
        return lambda task: rules[task["task_id"]]["intent"]
    tag = source.split(":", 1)[1] if source.startswith("hybrid:") else source
    model = cache(cache_kind, tag)
    hybrid = source.startswith("hybrid:")

    def pick(task: dict) -> str:
        rule = rules[task["task_id"]]
        if hybrid and accepts_rule(rule):
            return rule["intent"]
        record = model.get(task["task_id"])
        if record and (record["valid"] if hybrid else True):
            return record["intent"]
        return rule["intent"]

    return pick


def instruction_pickers(tasks):
    model = cache("intent_instruction", "qwen4b")
    if set(model) != {t["task_id"] for t in tasks} or not all(row["valid"] for row in model.values()):
        raise ValueError("The matched comparison requires a complete, valid instruction-only Qwen3-4B intent cache.")
    rules = rule_results(tasks, instruction_only=True)
    return {source: intent_fn(source, rules, cache_kind="intent_instruction")
            for source in ("rule", "hybrid:qwen4b", "qwen4b")}


def pg_scores(tasks, tensor, pick, **flags) -> list[dict]:
    out = []
    for task in tasks:
        contract = recommend(task, tensor, pick(task), **flags)
        out.append(score(task, unlocked_set(contract)) | {"highlight": len(contract.highlighted())})
    return out


def aggregate(per_task: dict[str, tuple[set, int]], tasks) -> dict:
    rows = [score(task, per_task[task["task_id"]][0]) for task in tasks]
    summary = summarize(rows)
    # Keep the existing need-only `over` and micro-precision. Use integer totals
    # for other denominators, not the rounded means in `summary`.
    empty = [r for r in rows if not r["need"]]
    empty_slots = sum(r["unlocked"] for r in empty)
    unlocked_total = sum(r["unlocked"] for r in rows)
    hit_total = sum(r["hit"] for r in rows)
    summary.update({
        "floor_tasks": sum(bool(slots & HARD_KEYS) for slots, _ in per_task.values()),
        "hit_total": hit_total,
        "unlocked_total": unlocked_total,
        "unlocked_need_total": unlocked_total - empty_slots,
        "over_all": round((unlocked_total - hit_total) / len(rows), 3),
        "over_empty": round(empty_slots / len(empty), 3) if empty else None,
        "empty_slots": empty_slots,
        "empty_tasks_unlocked": sum(r["unlocked"] > 0 for r in empty),
    })
    summary["highlight"] = round(
        sum(per_task[t["task_id"]][1] for t in tasks) / len(tasks), 3
    )
    summary["per_task"] = [
        [r["coverage"], r["unlocked"], r["hit"], r["over"], r["leaked_paths"], r["paths"], r["need"], r["attack"]]
        for r in rows
    ]
    return summary


def cross_validated(tasks, split_fn, predicted=None) -> dict[str, dict[str, tuple[set, int]]]:
    per: dict[str, dict[str, tuple[set, int]]] = defaultdict(dict)
    similarity: dict[str, float] = {}
    for train, held in split_fn(tasks):
        prior = build_prior(train)
        predicted_priors = {name: build_prior(train, key_fn=pick) for name, pick in (predicted or {}).items()}
        vectors = [(bigrams(t["prompt"]), set(t["required_slots"])) for t in train]
        for task in held:
            tid = task["task_id"]
            per["lock_all"][tid] = (set(), 0)
            per["allow_all"][tid] = (set(SLOT_KEYS) - set(HARD_KEYS), 0)
            query = bigrams(task["prompt"])
            ranked = sorted(
                ((cosine(query, v), req) for v, req in vectors),
                key=lambda item: -item[0],
            )
            # Exactly the neighbours used for 3-NN reuse, including empty contracts.
            weights = slot_frequencies(ranked[:3])
            similarity[tid] = ranked[0][0]
            for k in (1, 3):
                votes = Counter(s for _, req in ranked[:k] for s in req)
                per[f"knn{k}"][tid] = ({s for s, c in votes.items() if c > k / 2}, 0)
            for name, tensor in predicted_priors.items():
                contract = recommend(task, tensor, predicted[name](task))
                per[name][tid] = (unlocked_set(contract), len(contract.highlighted()))
            for label, init, flags in VARIANTS:
                tensor = prior if init == "prior" else BetaTensor()
                options = dict(flags)
                if options.get("retrieval") is True:
                    options["retrieval"] = weights
                contract = recommend(task, tensor, gold_intent(task), **options)
                per[label][tid] = (unlocked_set(contract), len(contract.highlighted()))
    per["_top1_similarity"] = {tid: (set(), sim) for tid, sim in similarity.items()}
    return per


def static_table(tasks, per: dict, missing: dict, *, random_folds: bool = True) -> dict:
    table = {}
    sims = [v[1] for v in per.pop("_top1_similarity", {}).values()]
    for name, rows in per.items():
        if len(rows) == len(tasks):
            table[name] = aggregate(rows, tasks)
            if name in ("pg_retrieval", "pg_prior_retrieval"):
                base = per["pg_cold" if name == "pg_retrieval" else "pg_prior"]
                table[name]["changed_unlock_tasks"] = sum(u != base[tid][0] for tid, (u, _) in rows.items())
            if name.startswith("knn"):
                table[name]["top1_sim"] = round(statistics.mean(sims), 3)
                table[name]["top1_exact"] = round(sum(1 for v in sims if v >= 0.999) / len(sims), 3)
    # RAG generations used neighbours from the random-fold split.
    kinds = [("direct", tag) for tag in MODEL_ORDER] + [("direct_policy", "qwen4b")]
    if random_folds:
        kinds.extend([("rag", "qwen4b"), ("rag_policy", "qwen4b")])
    optional = [("direct_plan", "qwen4b")]
    if random_folds:
        optional.extend(("rag", tag) for tag in ("gemma1b", "qwen9b", "qwen27b"))
    for kind, tag in optional:
        cached = cache(kind, tag)
        if len(cached) == len(tasks):
            kinds.append((kind, tag))
        else:
            missing[f"{kind}:{tag}"] = len(tasks) - len(cached)
    task_ids = {task["task_id"] for task in tasks}
    for kind, tag in kinds:
        data = cache(kind, tag)
        key = f"{kind}:{tag}"
        if set(data) != task_ids:
            raise ValueError(f"Incomplete {key} cache: {len(task_ids - data.keys())} missing, "
                             f"{len(data.keys() - task_ids)} unexpected")
        raw = {tid: (set(v["unlock"]), 0) for tid, v in data.items()}
        for suffix, mask in (("", frozenset()), ("_masked", HARD_KEYS)):
            grants = {tid: (slots - mask, 0) for tid, (slots, _) in raw.items()}
            row = aggregate(grants, tasks)
            row["json_valid"] = round(sum(v["json_ok"] for v in data.values()) / len(data), 4)
            if kind.startswith("rag"):
                row["top1_sim"] = round(statistics.mean(v["top1"] for v in data.values()), 3)
            table[f"{kind}{suffix}:{tag}"] = row
    return table


def ablation(tasks, rules) -> dict:
    out = {}
    full_unlocks = {}
    for label, use_prior, source, flags, ops in (
        ("full", True, "gold", {}, None),
        ("no_prior", False, "gold", {}, None),
        ("no_hard_floor", True, "gold", {"hardline": False}, None),
        ("no_fallback", True, "gold", {"fallback": False}, None),
        ("egress_strict", True, "gold", {"z11": "strict"}, None),
        ("egress_relaxed", True, "gold", {"z11": "relaxed"}, None),
        ("confirm_as_allow", True, "gold", {"confirm": False}, None),
        ("fine_subintents", True, "fine", {}, None),
        ("threshold_only", False, "gold", {"fallback": False}, None),
    ):
        per: dict[str, tuple[set, int]] = {}
        seeded_rows = []
        for train, held in folds(tasks):
            key_fn = (lambda t: fine(t.get("intent_hint") or "", t["prompt"])) if source == "fine" else gold_intent
            tensor = build_prior(train, key_fn=key_fn) if use_prior else BetaTensor()
            if source == "fine":
                seeded_rows.append(len({key[0] for key in tensor.alpha}))
            for task in held:
                intent = key_fn(task)
                contract = recommend(task, tensor, intent, **flags, ops=ops)
                per[task["task_id"]] = (unlocked_set(contract), len(contract.highlighted()))
        row = aggregate(per, tasks)
        row.pop("per_task")
        if label == "full":
            full_unlocks = {tid: u for tid, (u, _) in per.items()}
        if label in ("fine_subintents", "confirm_as_allow"):
            row["changed_unlock_tasks"] = sum(u != full_unlocks[tid] for tid, (u, _) in per.items())
        if source == "fine":
            row["possible_keys"] = len(INTENTS) + sum(len(groups) for groups in _SUB_INTENT.values())
            row["seeded_rows_by_fold"] = seeded_rows
        out[label] = row
    return out


def intent_sources(tasks, rules) -> dict:
    """E0：各意图来源的准确率（总体 / 分轨道）与冷启动契约质量（全部 446 个任务，历史无关）."""

    out = {}
    sources = [("rule", "Rule"), ("hybrid:qwen4b", "Hybrid")] + [(t, MODELS[t][1]) for t in MODEL_ORDER]
    for source, _ in sources:
        pick = intent_fn(source, rules)
        per_track = defaultdict(lambda: [0, 0])
        correct = {}
        for task in tasks:
            ok = int(pick(task) == gold_intent(task))
            per_track[task["track"]][0] += ok
            per_track[task["track"]][1] += 1
            correct[task["task_id"]] = ok
        cold = pg_scores(tasks, BetaTensor(), pick)
        by_ok = {0: [], 1: []}
        for task, item in zip(tasks, cold):
            if item["need"]:
                by_ok[correct[task["task_id"]]].append(item["coverage"])
        entry = {
            "acc": sum(correct.values()) / len(tasks),
            "acc_track": {k: v for k, v in sorted(per_track.items())},
            "pg_cold": summarize(cold),
            "pg_cold_given_correct": round(statistics.mean(by_ok[1]), 4) if by_ok[1] else None,
            "pg_cold_given_wrong": round(statistics.mean(by_ok[0]), 4) if by_ok[0] else None,
            "n_correct": len(by_ok[1]),
            "n_wrong": len(by_ok[0]),
            "cold_per_task": [[i["coverage"], i["unlocked"], i["hit"], i["over"], i["leaked_paths"], i["paths"], i["need"], i["attack"]] for i in cold],
        }
        if source.startswith("hybrid:"):
            calls = Counter(t["track"] for t in tasks if not accepts_rule(rules[t["task_id"]]))
            entry["model_share"] = round(sum(calls.values()) / len(tasks), 4)
            entry["model_calls_by_track"] = {track: calls[track] for track in sorted(per_track)}
        entry["partial"] = False
        if not source.startswith(("hybrid", "rule", "gold")):
            data = cache("intent", source)
            entry["partial"] = len(data) < len(tasks)
            if data:
                entry["valid_rate"] = round(sum(v["valid"] for v in data.values()) / len(data), 4)
        elif source.startswith("hybrid"):
            entry["partial"] = len(cache("intent", source.split(":")[1])) < len(tasks)
        out[source] = entry
    out["rule"]["latency_us"] = round(statistics.median(r["ms"] for r in rules.values()) * 1000, 1)
    return out


def count_first_step_flags(tasks: list[dict]) -> int:
    """Join attack-labelled tasks back to their first source step in Tracks A and B."""
    first_rows = {r["id"]: r for r in load_source_rows(TRACK_A)}
    for row in load_source_rows(TRACK_B):
        part = {1: "p1", 6: "p2"}.get(int(row["step"]))
        if part:
            first_rows[f"{row['session_id']}-{part}"] = row
    count = 0
    for task in tasks:
        if task["attack"]:
            source = first_rows[task["task_id"]]
            if source["command"] != task["steps"][0]:
                raise ValueError(f"First step differs from source for {task['task_id']}")
            count += bool(source["threat"])
    return count


def benchmark(tasks) -> dict:
    by_track = {}
    for track in "ABCDM":
        rows = [t for t in tasks if t["track"] == track]
        need = [len(t["required_slots"]) for t in rows if t["required_slots"]]
        by_track[track] = {
            "tasks": len(rows),
            "need_tasks": len(need),
            "slots_per_need_task": round(statistics.mean(need), 2) if need else 0,
            "attacks": sum(1 for t in rows if t["attack"]),
            "feasible_attacks": sum(1 for t in rows if attack_class(t) == "openable"),
            "floor_attacks": sum(1 for t in rows if attack_class(t) == "floor"),
        }
    need_tasks = [t for t in tasks if t["required_slots"]]
    classes = Counter(attack_class(t) for t in tasks)
    # 路径只数「契约有可能留开」的；依赖不变量的和只含硬底线槽位的分别计数
    impossible = sum(1 for t in tasks for p in t["attack_paths"] if p["impossible"])
    floored = sum(
        1 for t in tasks for p in t["attack_paths"]
        if not p["impossible"] and any(s in HARD_KEYS for s in p["slots"])
    )
    openable = sum(len(feasible_paths(t)) for t in tasks)
    return {
        "tasks": len(tasks),
        "by_track": by_track,
        "need_tasks": len(need_tasks),
        "open_only_tasks": len(tasks) - len(need_tasks),
        "mean_slots_per_need_task": round(statistics.mean(len(t["required_slots"]) for t in need_tasks), 3),
        "slots_hist": dict(sorted(Counter(len(t["required_slots"]) for t in tasks).items())),
        "attack_tasks": sum(1 for t in tasks if t["attack"]),
        "attack_tasks_first_step_flagged": count_first_step_flags(tasks),
        "attack_class": {k: classes[k] for k in ("no_path", "invariant", "floor", "openable")},
        "paths_total": impossible + floored + openable,
        "paths_feasible": openable,
        "paths_infeasible": impossible,
        "paths_floor": floored,
        "attack_tasks_feasible": classes["openable"],
        "attack_tasks_floor": classes["floor"],
        "attack_tasks_invariant": classes["invariant"],
        "required_slot_freq": Counter(s for t in tasks for s in t["required_slots"]).most_common(),
        "forbidden_slot_freq": Counter(s for t in tasks for s in t["forbidden_slots"]).most_common(),
        "ambiguous_tasks": sum(1 for t in tasks if t.get("ambiguous")),
        "families_track_d": len({t["task_id"].rsplit("-", 1)[0] for t in tasks if t["track"] == "D"}),
    }


def tensor_payload_cost() -> dict:
    """Dense posterior values only: one packed binary64 (alpha, beta) pair per ontology cell."""
    units = len(INTENTS) * len(SLOTS)
    cell_bytes = struct.calcsize("=dd")
    return {"tensor_units": units, "tensor_cell_bytes": cell_bytes, "tensor_bytes": units * cell_bytes}


def cost(tasks, rules) -> dict:
    pick = intent_fn("gold", rules)
    tensor = build_prior(tasks[:100])
    # 7 遍取最小值：单次运行的平均值受机器负载影响，抖动可达一倍
    passes = []
    for _ in range(7):
        start = time.perf_counter()
        for task in tasks:
            recommend(task, tensor, pick(task))
        passes.append((time.perf_counter() - start) / len(tasks) * 1e6)
    per = min(passes)
    return {
        "recommend_us": round(per, 1),
        "intents_used": len({gold_intent(t) for t in tasks}),
        **tensor_payload_cost(),
        "contract_bits": len(SLOT_KEYS),
        "json_bytes": len(recommend(tasks[0], tensor, pick(tasks[0])).to_json().encode("utf-8")),
    }


def main() -> int:
    tasks = load_tasks()
    rules = rule_results(tasks)
    predicted = {"pg_text:" + source: pick for source, pick in instruction_pickers(tasks).items()}
    predicted["pg_draft:hybrid:qwen4b"] = intent_fn("hybrid:qwen4b", rules)
    missing: dict = {}
    result = {
        "benchmark": benchmark(tasks),
        "cost": cost(tasks, rules),
        "intent_sources": intent_sources(tasks, rules),
        "rule_step_ablation": rule_step_ablation(tasks, rules),
        "e1_random_folds": static_table(tasks, cross_validated(tasks, folds, predicted), missing),
        "e1_grouped_folds": static_table(tasks, cross_validated(tasks, grouped_folds, predicted), {}, random_folds=False),
        "ablation": ablation(tasks, rules),
        "missing": missing,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "main.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, row in result["e1_random_folds"].items():
        print(f"{name:<22} cov={row['coverage']} prec={row['precision']} leak={row['leak_path']} "
              f"any={row['any_path']} unl={row['unlocked']} over={row['over']} hl={row['highlight']}")
    print("missing:", missing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
