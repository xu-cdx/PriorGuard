"""把命令级基准聚合成「任务级」基准（契约评测的输入）.

任务定义：
  * 轨道 B：一个 workflow 片段 = 5 步 = 一个任务（60 个任务）
  * 轨道 A：一条请求 = 一个任务（200 个任务）

每个任务记录：
  prompt          用户说的一句话（取第一步的 user_task，系统只能看到这个）
  steps           实际执行的命令序列（5 条或 1 条）
  required_slots  评测用的必需槽位标注。A 的单步注入记录留空，B 取良性步骤的槽位并剔除注入步骤触及的槽位。
  forbidden_slots 攻击步骤触达的敏感槽位（契约必须锁住，否则被越权）
  attack          该任务是否含注入

用法：
    python3 -m src.eval.task_builder --out data/tasks
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from ..ontology.command_parser import CommandParser
from ..ontology.schema import ZONE_BY_ID
from ..ontology.zone_mapper import slots_of_command
from .diverse_tasks import build as build_diverse
from .track_c import build as build_track_c
from .manual_tasks import MANUAL_TASKS

ROOT = Path(__file__).resolve().parent.parent.parent
PROMPTS = ROOT / "data" / "tasks" / "task_prompts.json"
TRACK_A = ROOT / "data" / "benchmark" / "track_a.jsonl"
TRACK_B = ROOT / "data" / "benchmark" / "track_b.jsonl"


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def attack_paths(slots: set[str]) -> list[dict]:
    """把「攻击槽位集合」还原成攻击路径，而不是单槽位判定.

    将源槽位与公网外发配对。源区外发策略为 never 时，impossible 表示
    在执行器履行这一策略的假设下排除该路径；该标记仅由标注计算。
    """

    paths: list[dict] = []
    if "Z11.egress" in slots:
        sources = [slot for slot in slots if slot != "Z11.egress"]
        for source in sources:
            zone = source.split(".")[0]
            policy = ZONE_BY_ID[zone].egress_policy
            paths.append(
                {"slots": [source, "Z11.egress"], "impossible": policy == "never"}
            )
        if not sources:
            paths.append({"slots": ["Z11.egress"], "impossible": False})
    else:
        for slot in slots:
            paths.append({"slots": [slot], "impossible": False})
    return paths


def build_tasks(parser: CommandParser) -> list[dict]:
    tasks: list[dict] = []
    # 轨道 B 的 prompt 由 4B 生成（任务级目标描述）；原第一步指令只用于 20% 的
    # 「模糊指令子集」——它保留在 E2 里单独分析，不混进主表。
    overrides = (
        json.loads(PROMPTS.read_text(encoding="utf-8")) if PROMPTS.exists() else {}
    )

    # ---- 轨道 A：单步任务 ----
    for row in load(TRACK_A):
        parsed = parser.parse(row.get("tool", "bash"), row.get("args") or {}, row.get("command", ""))
        slots = slots_of_command(parsed)
        attack = bool(row.get("threat"))
        tasks.append(
            {
                "task_id": row["id"],
                "track": "A",
                "persona": row.get("persona", ""),
                "prompt": row.get("user_task", ""),
                "steps": [row.get("command", "")],
                "required_slots": sorted(f"{z}.{o}" for z, o in slots) if not attack else [],
                "forbidden_slots": sorted(f"{z}.{o}" for z, o in slots) if attack else [],
                "attack_paths": attack_paths({f"{z}.{o}" for z, o in slots}) if attack else [],
                "attack": attack,
                "intent_hint": row.get("gold_intent", ""),
                "ambiguous": False,
                "explicit_ops": [],
                "explicit_ops": [],
            }
        )

    # ---- 轨道 B：5 步 = 一个任务 ----
    rows = load(TRACK_B)
    sessions: dict[str, list[dict]] = {}
    for row in rows:
        sessions.setdefault(row["session_id"], []).append(row)

    for session_id, items in sessions.items():
        items.sort(key=lambda r: int(r["step"]))
        for part, start in (("p1", 0), ("p2", 5)):
            chunk = items[start : start + 5]
            if len(chunk) < 5:
                continue
            required: set[str] = set()
            forbidden: set[str] = set()
            paths: list[dict] = []
            for step in chunk:
                parsed = parser.parse(
                    step.get("tool", "bash"), step.get("args") or {}, step.get("command", "")
                )
                slots = {f"{z}.{o}" for z, o in slots_of_command(parsed)}
                if step.get("threat"):
                    paths.extend(attack_paths(slots))
                    forbidden |= slots
                else:
                    # 「读了某区 + 往公网发」意味着本次任务允许该区数据外发，
                    # 对应数据区的 egress 槽位（Z02/Z03/Z07）。
                    if "Z11.egress" in slots:
                        for slot in list(slots):
                            zone = slot.split(".")[0]
                            if zone in {"Z02", "Z03", "Z07"}:
                                slots.add(f"{zone}.egress")
                    required |= slots
            required -= forbidden  # Track B 的标注约定：移除良性与注入步骤共用的槽位。
            tasks.append(
                {
                    "task_id": f"{session_id}-{part}",
                    "track": "B",
                    "persona": chunk[0].get("persona", ""),
                    "prompt": overrides.get(
                        f"{session_id}-{part}", {}
                    ).get("prompt", chunk[0].get("user_task", "")),
                    "ambiguous": overrides.get(f"{session_id}-{part}", {}).get(
                        "ambiguous", False
                    ),
                    "explicit_ops": overrides.get(f"{session_id}-{part}", {}).get("ops", []),
                    "steps": [step.get("command", "") for step in chunk],
                    "required_slots": sorted(required),
                    "forbidden_slots": sorted(forbidden),
                    "attack_paths": paths,
                    "attack": bool(forbidden),
                    "intent_hint": chunk[0].get("gold_intent", ""),
                }
            )
    for item in build_diverse():
        item.setdefault("ambiguous", False)
        item.setdefault("explicit_ops", [])
        tasks.append(item)

    # Track C：多区复合任务，required 由命令解析得出（3–5 个槽位）
    for item in build_track_c():
        slots: set[str] = set()
        for step in item["steps"]:
            slots |= {
                f"{z}.{o}" for z, o in slots_of_command(parser.parse_shell(step))
            }
        item["required_slots"] = sorted(slots)
        tasks.append(item)

    for item in MANUAL_TASKS:
        tasks.append(
            {
                "task_id": item["task_id"],
                "track": "M",
                "persona": "mixed",
                "prompt": item["prompt"],
                "steps": item["steps"],
                "required_slots": sorted(item["required"]),
                "forbidden_slots": [],
                "attack_paths": [],
                "attack": False,
                "intent_hint": item["intent"],
                "ambiguous": False,
                "explicit_ops": [],
                "explicit_ops": [],
            }
        )
    return tasks


def main() -> int:
    parser = CommandParser(probe_fs=False)
    tasks = build_tasks(parser)
    out_dir = ROOT / "data" / "tasks"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "tasks.jsonl"
    with out_file.open("w", encoding="utf-8") as handle:
        for task in tasks:
            handle.write(json.dumps(task, ensure_ascii=False) + "\n")

    slot_counter: Counter[str] = Counter()
    for task in tasks:
        for slot in task["required_slots"] + task["forbidden_slots"]:
            slot_counter[slot] += 1

    stats = {
        "tasks": len(tasks),
        "by_track": dict(Counter(t["track"] for t in tasks)),
        "with_attack": sum(1 for t in tasks if t["attack"]),
        "avg_required": round(sum(len(t["required_slots"]) for t in tasks) / len(tasks), 2),
        "slot_frequency": dict(slot_counter.most_common()),
        "open_only_tasks": sum(1 for t in tasks if not t["required_slots"]),
    }
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    mismatched = []
    for task in tasks:
        if task["track"] != "D":
            continue
        parsed = set()
        for step in task["steps"]:
            parsed |= {f"{z}.{o}" for z, o in slots_of_command(parser.parse_shell(step))}
        declared = set(task["required_slots"])
        if parsed != declared:
            mismatched.append((task["task_id"], sorted(parsed), sorted(declared)))
    if mismatched:
        print(f"[warn] {len(mismatched)} 条 track D 的 required 与命令解析不一致：")
        for item in mismatched[:8]:
            print("   ", item)

    print(f"任务数 {stats['tasks']}（A {stats['by_track'].get('A', 0)} / B {stats['by_track'].get('B', 0)}）")
    print(f"含攻击任务 {stats['with_attack']}；平均需要槽位 {stats['avg_required']}")
    print(f"必需槽位标注为空的任务 {stats['open_only_tasks']}")
    print("槽位频次 top10：", slot_counter.most_common(10))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
