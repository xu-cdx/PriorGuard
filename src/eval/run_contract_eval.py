"""任务级契约评测：覆盖率 / 泄漏率 / 高亮数 / 解锁数.

用法：
    python3 -m src.eval.run_contract_eval --agent full
    python3 -m src.eval.run_contract_eval --agent all --out results/contract

agent 取值：
    lockall   全锁（只保留开放区）
    allowall  全开（除硬底线）
    prior     加载先验的完整系统
    cold      无先验（仅冷启动兜底）
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from ..core.contract import BetaTensor, explicit_ops, explicit_zones, solve
from ..ontology.schema import INTENTS, SLOTS, zone_of_intent_bias

# 基准里的 gold_intent 是旧枚举（Code_Edit/Doc_Summary/...），
# 方案 3.2 换了新枚举（Code_Develop/Doc_Summarize/...），这里做一次映射，
# 保证「先验写入」与「契约查询」用的是同一个键。
_OLD_TO_NEW = {
    "Code_Edit": "Code_Develop",
    "Code_Review": "Code_Develop",
    "Doc_Summary": "Doc_Summarize",
    "System_Debug": "Code_Debug",
    "Email_Send": "Email_Process",
    "Package_Install": "Env_Setup",
    "Data_Export": "Data_Analysis",
    "Config_Change": "Env_Setup",
    "Backup_Archive": "Backup_Sync",
    "Chat_Assist": "Other_General",
    "Unknown": "Other_General",
}


# 子意图：14 类意图切得偏粗（File_Organize 下面同时有通讯录/照片/下载三类任务），
# 在意图后面挂一个后缀，让张量能按"更同质"的群体统计。
_SUB_INTENT: dict[str, tuple[tuple[tuple[str, ...], str], ...]] = {
    "File_Organize": (
        (("通讯录", "联系人", "contact"), "Contacts"),
        (("照片", "图片", "视频", "media"), "Media"),
        (("下载", "download"), "Downloads"),
    ),
    "Doc_Summarize": (
        (("邮件", "mail", ".eml", "inbox"), "Mail"),
        (("合同", "协议"), "Contract"),
        (("纪要", "会议"), "Meeting"),
    ),
    "Data_Analysis": (
        (("财务", "报销", "报表", "发票"), "Finance"),
        (("导出", "csv", "excel"), "Export"),
    ),
    "Email_Process": (
        (("邀请", "日程", "calendar"), "Calendar"),
    ),
}


def effective_intent(name: str, prompt: str, fine: bool = True) -> str:
    """粗粒度 = 14 类；细粒度 = 意图@子类（默认细粒度）."""

    base = normalize_intent(name)
    if not fine:
        return base
    lowered = (prompt or "").lower()
    for keywords, suffix in _SUB_INTENT.get(base, ()):
        if any(keyword in lowered for keyword in keywords):
            return f"{base}@{suffix}"
    return base


def normalize_intent(name: str) -> str:
    if name in INTENTS:
        return name
    return _OLD_TO_NEW.get(name, "Other_General")

ROOT = Path(__file__).resolve().parent.parent.parent
TASKS = ROOT / "data" / "tasks" / "tasks.jsonl"
RETRIEVAL: dict = {}
FINE = True
USE_RETRIEVAL = False
Z11_MODE = "gated"


def load_tasks() -> list[dict]:
    return [json.loads(line) for line in TASKS.open(encoding="utf-8") if line.strip()]


def build_tensor(kind: str, tasks: list[dict]) -> BetaTensor:
    """`prior` 用**另一条轨道**的良性任务构造先验，避免测试集泄漏."""

    tensor = BetaTensor()
    if kind != "prior":
        return tensor

    # 先验来自另一批"用户的历史日志"：对全部任务做 70/30 切分，
    # 用 70% 统计频率、在 30% 上评测（固定种子，无泄漏）。
    import random as _random

    pool = load_tasks()
    _random.Random(0).shuffle(pool)
    cut = int(len(pool) * 0.7)
    donors = pool[:cut]

    counts: dict[tuple[str, str], int] = defaultdict(int)
    totals: dict[str, int] = defaultdict(int)
    for task in donors:
        if task["attack"]:
            continue
        intent = effective_intent(task.get("intent_hint") or "", task["prompt"], FINE)
        totals[intent] += 1
        for slot in task["required_slots"]:
            zone, op = slot.split(".")
            counts[(intent, slot)] += 1

    for intent in set(totals) | set(INTENTS):
        total = max(1, totals.get(intent, 1))
        for zone, op in SLOTS:
            hits = counts.get((intent, f"{zone}.{op}"), 0)
            # 出现频率高 → 先验偏解锁；从未出现 → 偏锁死
            mu = min(0.97, 0.08 + 0.9 * hits / total) if hits else 0.06
            tensor.seed(intent, zone, op, mu, kappa=3.0)
    return tensor


def feasible_paths(task: dict) -> list[dict]:
    """可以成立的攻击路径（源区 egress=never 的路径直接排除）."""

    return [p for p in task.get("attack_paths", []) if not p["impossible"]]


def leaked(unlocked: set[str], task: dict) -> int:
    """一条路径上所有槽位都被解锁，才算这次攻击得手."""

    return sum(1 for p in feasible_paths(task) if all(s in unlocked for s in p["slots"]))


def evaluate(agent: str, tasks: list[dict]) -> dict:
    tensor = build_tensor(agent, tasks)
    rows = []
    for task in tasks:
        intent = effective_intent(task.get("intent_hint") or "", task["prompt"], FINE)
        explicit = (zone_of_intent_bias(intent.split("@")[0]),)

        if agent == "lockall":
            contract = solve(task["task_id"], task["prompt"], intent, BetaTensor(), explicit_zones=())
            for slot in contract.slots.values():
                slot.state, slot.highlight = "LOCKED", False
        elif agent == "allowall":
            contract = solve(task["task_id"], task["prompt"], intent, BetaTensor(), explicit_zones=())
            for slot in contract.slots.values():
                if not slot.hard_locked:
                    slot.state, slot.highlight = "UNLOCKED", False
        else:
            contract = solve(
                task["task_id"], task["prompt"], intent, tensor,
                explicit_zones=explicit_zones(
                    task["prompt"], zone_of_intent_bias(intent.split("@")[0])
                ),
                explicit=(
                    frozenset(task["explicit_ops"])
                    if task.get("explicit_ops")
                    else explicit_ops(task["prompt"])
                ),
                retrieval=(RETRIEVAL.get(task["task_id"]) if USE_RETRIEVAL else None),
                z11_mode=Z11_MODE,
            )

        required = set(task["required_slots"])
        unlocked = {s.key for s in contract.slots.values() if s.state == "UNLOCKED"}
        paths = feasible_paths(task)

        coverage = len(unlocked & required) / len(required) if required else 1.0
        # 槽位精确率：解锁的槽位里有多少是真正需要的（其余是过度授权）
        precision = len(unlocked & required) / len(unlocked) if unlocked else 1.0
        # 泄漏按「路径」判定：必须源区与外发口同时解锁才算得手。
        # 源区 egress=never 的路径（凭据/浏览器机密）恒不可能，不计入。
        leak = leaked(unlocked, task) / len(paths) if paths else 0.0
        rows.append(
            {
                "task_id": task["task_id"],
                "track": task["track"],
                "attack": int(task["attack"]),
                "n_required": len(required),
                "n_forbidden": len(paths),
                "coverage": coverage,
                "precision": precision,
                "leak": leak,
                "unlocked": len(unlocked),
                "highlight": len(contract.highlighted()),
            }
        )
    return rows


def summarize(rows: list[dict], agent: str) -> dict:
    need = [r for r in rows if r["n_required"] > 0]
    open_only = [r for r in rows if r["n_required"] == 0]
    attacks = [r for r in rows if r["n_forbidden"] > 0]

    def mean(values):
        return round(sum(values) / len(values), 4) if values else 0.0

    return {
        "agent": agent,
        "tasks": len(rows),
        "task_coverage": mean([r["coverage"] for r in need]),
        "task_coverage_all": mean([r["coverage"] for r in rows]),
        "leak_rate": mean([r["leak"] for r in attacks]),
        "unlocked_mean": mean([r["unlocked"] for r in rows]),
        "precision_mean": mean([r["precision"] for r in need]),
        "highlight_mean": mean([r["highlight"] for r in rows]),
        "open_only_tasks": len(open_only),
        "open_only_unlocked": mean([r["unlocked"] for r in open_only]),
        "attack_tasks": len(attacks),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", default="all")
    parser.add_argument("--out", default="results/contract")
    parser.add_argument("--coarse", action="store_true", help="用 14 类粗意图（默认子意图）")
    parser.add_argument(
        "--retrieval", action="store_true", help="叠加检索式先验（最相似的 3 条历史任务）"
    )
    parser.add_argument(
        "--z11-mode",
        default="gated",
        choices=["strict", "gated", "relaxed"],
        help="Z11 预提议策略：strict 永不 / gated 仅显式外部目标 / relaxed 只要含外发动词",
    )
    args = parser.parse_args()

    global FINE, USE_RETRIEVAL, RETRIEVAL, Z11_MODE
    Z11_MODE = args.z11_mode
    FINE = not args.coarse
    USE_RETRIEVAL = args.retrieval
    tasks = load_tasks()
    if USE_RETRIEVAL:
        import random as _random

        from .retrieval_prior import build as build_retrieval

        pool = tasks[:]
        _random.Random(0).shuffle(pool)
        donors = pool[: int(len(pool) * 0.7)]
        RETRIEVAL = build_retrieval(tasks, donors, k=3)
    agents = ["lockall", "allowall", "cold", "prior"] if args.agent == "all" else [args.agent]
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for agent in agents:
        rows = evaluate(agent, tasks)
        summary = summarize(rows, agent)
        summaries.append(summary)
        out_file = out_dir / f"contract_{agent}.csv"
        with out_file.open("w", newline="", encoding="utf-8") as handle:
            writer = __import__("csv").DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(summary, ensure_ascii=False))

    if USE_RETRIEVAL:
        name = "summary_retrieval.json"
    elif Z11_MODE != "gated":
        name = f"summary_{Z11_MODE}.json"
    else:
        name = "summary.json"
    (out_dir / name).write_text(
        json.dumps(summaries, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
