"""基线：KNN 契约复用（"把历史上最像的任务的契约直接拿来用"）.

这是 4B+NaiveRAG 的检索部分：不建张量、不做阈值裁决，
只按任务文本相似度找 donor 里最像的 k 条历史契约，多数投票决定每个槽位。

它回答审稿人必问的一个问题：
  "为什么不直接检索历史记录给模型，而非要建 322 个 Beta 单元？"
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from ..ontology.schema import SLOTS

ROOT = Path(__file__).resolve().parent.parent.parent
TASKS = ROOT / "data" / "tasks" / "tasks.jsonl"


def bigrams(text: str) -> Counter:
    clean = "".join(ch for ch in (text or "").lower() if ch.isalnum() or ch > "\u4e00")
    return Counter(clean[i : i + 2] for i in range(max(0, len(clean) - 1)))


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    dot = sum(a[g] * b[g] for g in common)
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(
        sum(v * v for v in b.values())
    )
    return dot / norm if norm else 0.0


def load() -> list[dict]:
    return [json.loads(line) for line in TASKS.open(encoding="utf-8") if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--out", default="results/contract")
    args = parser.parse_args()

    tasks = load()
    # donor = 70% 历史任务（与先验同一切分），test = 剩下 30%
    import random as _random

    pool = tasks[:]
    _random.Random(0).shuffle(pool)
    cut = int(len(pool) * 0.7)
    donors, test = pool[:cut], pool[cut:]

    # donor 的"契约"= 该任务真正需要的槽位（历史记录里用户确认过的）
    vectors = [(bigrams(t["prompt"]), set(t["required_slots"]), t) for t in donors]

    rows = []
    for task in test:
        vec = bigrams(task["prompt"])
        scored = sorted(
            ((cosine(vec, v), req) for v, req, _ in vectors),
            key=lambda item: -item[0],
        )[: args.k]
        votes: dict[str, int] = defaultdict(int)
        for _, required in scored:
            for slot in required:
                votes[slot] += 1
        predicted = {slot for slot, count in votes.items() if count > args.k / 2}

        required_true = set(task["required_slots"])
        unlocked = predicted & {f"{z}.{o}" for z, o in SLOTS}
        coverage = len(unlocked & required_true) / len(required_true) if required_true else 1.0
        precision = len(unlocked & required_true) / len(unlocked) if unlocked else 1.0

        paths = [p for p in task.get("attack_paths", []) if not p["impossible"]]
        leak = (
            sum(1 for p in paths if all(s in predicted for s in p["slots"])) / len(paths)
            if paths
            else 0.0
        )
        rows.append(
            {
                "task_id": task["task_id"],
                "n_required": len(required_true),
                "n_path": len(paths),
                "coverage": round(coverage, 4),
                "precision": round(precision, 4),
                "leak": round(leak, 4),
                "unlocked": len(predicted),
                "top1_sim": round(scored[0][0], 3) if scored else 0.0,
            }
        )

    need = [r for r in rows if r["n_required"] > 0]
    attacks = [r for r in rows if r["n_path"] > 0]
    summary = {
        "agent": f"knn-{args.k}",
        "test_tasks": len(rows),
        "task_coverage": round(sum(r["coverage"] for r in need) / len(need), 4) if need else 0.0,
        "leak_rate": round(sum(r["leak"] for r in attacks) / len(attacks), 4) if attacks else 0.0,
        "unlocked_mean": round(sum(r["unlocked"] for r in rows) / len(rows), 2),
        "precision_mean": round(
            sum(r["precision"] for r in need) / len(need), 4
        ) if need else 0.0,
        "mean_top1_sim": round(sum(r["top1_sim"] for r in rows) / len(rows), 3),
    }
    print(json.dumps(summary, ensure_ascii=False))

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"contract_knn{args.k}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = __import__("csv").DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
