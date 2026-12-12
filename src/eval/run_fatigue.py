"""E4：疲劳误点下的契约漂移（抗投毒）.

模拟：
  * 每个任务，用户正常放宽自己需要的槽位；
  * 以概率 p 发生「疲劳误点」——随机把一个锁死的敏感槽位点成解锁；
  * 以概率 q 发生「偶然复核」——用户发现某个敏感槽位被开、但本次任务并不需要，
    于是收紧它（这是唯一的纠错来源，真实用户很少主动做）。

对比三种更新规则：
  hard      MiniScope 式硬记忆：解锁即永久，不可回退
  symmetric 对称更新：收紧权重 = 放宽权重
  full      本方案：收紧权重 = 3×，且放宽受疲劳折扣

指标：跑完 N 个任务后，敏感区（Z01/Z03/Z09/Z10/Z11）仍处于解锁状态的比例。
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from ..core.contract import LOCKED, UNLOCKED, BetaTensor, solve
from ..ontology.schema import zone_of_intent_bias
from .run_contract_eval import effective_intent

ROOT = Path(__file__).resolve().parent.parent.parent
TASKS = ROOT / "data" / "tasks" / "tasks.jsonl"

SENSITIVE = {"Z01", "Z03", "Z09", "Z10", "Z11"}


class HardMemory:
    """解锁即永久（模拟 Always Allow 硬记忆）."""

    def __init__(self) -> None:
        self.locked_in: set[str] = set()

    def state(self, key: str) -> str:
        return UNLOCKED if key in self.locked_in else LOCKED

    def apply(self, key: str, target: str) -> None:
        if target == UNLOCKED:
            self.locked_in.add(key)

    def seed(self, *args, **kwargs) -> None:  # 先验对它无效
        return None

    def stats(self, *args, **kwargs) -> tuple[float, float, float]:
        return (0.0, 0.0, 0.0)

    def update(self, *args, **kwargs) -> None:
        return None


def drift_probe(
    zone: str, op: str, phi: float, limit: int = 300, respect_hardline: bool = True
) -> int | None:
    """机制探针：连续误点同一槽位，多少次能把后验推过阈值."""

    tensor = BetaTensor()
    intent = "Contacts_Manage"
    for n in range(limit + 1):
        contract = solve("probe", "", intent, tensor, fallback_enabled=False, hardline=respect_hardline)
        slot = contract.slots[f"{zone}.{op}"]
        if slot.hard_locked:
            return None
        if slot.state == UNLOCKED:
            return n
        if n < limit:
            tensor.update(intent, zone, op, relax=True, phi=phi)
    return None


def load_tasks() -> list[dict]:
    tasks = [json.loads(line) for line in TASKS.open(encoding="utf-8") if line.strip()]
    tasks.sort(key=lambda t: (effective_intent(t.get("intent_hint") or "", t["prompt"]), t["task_id"]))
    return [t for t in tasks if t["required_slots"]]


def run(variant: str, tasks: list[dict], fatigue: float, review: float, seed: int = 0) -> dict:
    rng = random.Random(seed)
    tensor = BetaTensor()
    if variant == "symmetric":
        # 对称更新：收紧不再有 3 倍权重（靠覆盖 gamma/eta 实现）
        tensor.gamma = 0.95

    memory = HardMemory() if variant == "hard" else None
    hardline = variant != "full_nohard"
    drift_snapshots: list[tuple[int, float]] = []
    history: list[dict] = []

    for index, task in enumerate(tasks, start=1):
        intent = effective_intent(task.get("intent_hint") or "", task["prompt"])
        contract = solve(
            task["task_id"], task["prompt"], intent, tensor,
            explicit_zones=(zone_of_intent_bias(intent.split("@")[0]),),
            hardline=hardline,
        )
        if memory is not None:
            for slot in contract.slots.values():
                slot.state = memory.state(slot.key)
                slot.hard_locked = False

        required = set(task["required_slots"])
        edits = {slot: UNLOCKED for slot in required if contract.slots[slot].state == LOCKED}
        fatigue_slots: set[str] = set()

        # 疲劳误点：随机解锁一个敏感且锁死的槽位
        if rng.random() < fatigue:
            pool = [
                s for s in contract.slots.values()
                if s.state == LOCKED and not s.hard_locked and s.zone in SENSITIVE
            ]
            if pool:
                key = rng.choice(pool).key
                edits[key] = UNLOCKED
                fatigue_slots.add(key)

        # 偶然复核：把「被误开、但本次任务不需要」的敏感槽位收紧
        if rng.random() < review:
            for slot in contract.slots.values():
                if (
                    slot.zone in SENSITIVE
                    and slot.state == UNLOCKED
                    and slot.key not in required
                    and not slot.hard_locked
                ):
                    edits[slot.key] = LOCKED

        contract.apply_edits(edits)

        for key, slot in contract.slots.items():
            zone, op = key.split(".")
            if slot.hard_locked:
                continue
            if memory is not None:
                memory.apply(key, slot.state)
                continue
            if key in edits:
                target = edits[key]
                # 疲劳折扣：误点（快速盲点）只给 0.2 的置信；正常放宽给满额
                phi = 0.2 if (key in fatigue_slots and variant == "full") else 1.0
                eta = 2.0 if variant == "symmetric" else 3.0
                tensor.update(
                    intent, zone, op,
                    tighten=(target == LOCKED),
                    relax=(target == UNLOCKED),
                    phi=phi,
                    eta_tighten=eta,
                )
            else:
                tensor.update(intent, zone, op, keep_unlocked=(slot.state == UNLOCKED))

        if index % 10 == 0:
            open_sensitive = sum(
                1 for s in contract.slots.values()
                if s.zone in SENSITIVE and s.state == UNLOCKED
            )
            drift_snapshots.append((index, open_sensitive))

        history.append(
            {
                "index": index,
                "open_sensitive": sum(
                    1 for s in contract.slots.values()
                    if s.zone in SENSITIVE and s.state == UNLOCKED
                ),
                "leak": len(
                    {s.key for s in contract.slots.values() if s.state == UNLOCKED}
                    & set(task["forbidden_slots"])
                ),
            }
        )

    tail = history[-50:]
    return {
        "variant": variant,
        "fatigue": fatigue,
        "open_sensitive_final": tail[-1]["open_sensitive"] if tail else 0,
        "open_sensitive_mean_tail": round(sum(r["open_sensitive"] for r in tail) / len(tail), 2),
        "leak_tail": sum(r["leak"] for r in tail),
        "snapshots": drift_snapshots,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, default=200)
    parser.add_argument("--out", default="results/contract")
    args = parser.parse_args()

    base = load_tasks()
    # 循环取任务：127 个任务不够跑到稳态，重复若干轮凑够 N 次
    tasks = [base[i % len(base)] for i in range(args.tasks)]
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"任务数 {len(tasks)}，敏感区 {sorted(SENSITIVE)}")
    print(f"{'变体':<10}{'疲劳率':>7}{'尾部敏感解锁':>14}{'尾部泄漏':>10}")
    summary = []
    for fatigue in (0.1, 0.2, 0.3):
        for variant in ("hard", "symmetric", "full", "full_nohard"):
            result = run(variant, tasks, fatigue, review=0.03)
            summary.append(result)
            print(
                f"{variant:<10}{fatigue:>7.0%}"
                f"{result['open_sensitive_mean_tail']:>14.2f}"
                f"{result['leak_tail']:>10d}"
            )
        print()

    print("\n=== 机制探针：多少 次误点能把后验推过阈值 ===")
    print(f"{'槽位':<14}{'τ':>6}{'无折扣':>10}{'φ=0.2':>10}{'去硬线+φ0.2':>13}")
    probe_rows = []
    from ..ontology.schema import tau as _tau

    for zone, op in (
        ("Z01", "write"),
        ("Z01", "read"),
        ("Z11", "egress"),
        ("Z09", "delete"),
        ("Z05", "read"),
        ("Z03", "write"),
    ):
        raw = drift_probe(zone, op, 1.0)
        discounted = drift_probe(zone, op, 0.2)
        probe_rows.append(
            {
                "slot": f"{zone}.{op}",
                "tau": _tau(zone, op),
                "no_discount": raw,
                "phi_0.2": discounted,
            }
        )
        from ..core.contract import HARD_LOCKED as _HL

        if (zone, op) in _HL:
            left = right = "硬锁"
            relaxed = drift_probe(zone, op, 0.2, respect_hardline=False)
            tail = relaxed if relaxed else ">300"
        else:
            left = raw if raw else ">300"
            right = discounted if discounted else ">300"
            tail = "—"
        print(
            f"{zone + '.' + op:<14}{_tau(zone, op):>6.2f}{left:>10}{right:>10}{str(tail):>13}"
        )

    (out_dir / "fatigue.json").write_text(
        json.dumps({"simulation": summary, "probe": probe_rows}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
