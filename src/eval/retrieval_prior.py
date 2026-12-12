"""3-NN 槽位频率：按指令相似度选择训练折邻居，不按攻击标签或需求非空筛选。

与意图级先验（14×23 的 Beta 张量）互补：
  * 意图级先验：只看"这类任务通常要什么"，粒度粗、但只有 322 个单元；
  * 检索式先验：看"最像的几条任务要什么"，粒度细、但需要存历史契约。

本模块只负责**生成**这份先验；是否采用由 `solve(retrieval=...)` 决定。
阈值与硬底线仍然生效，所以高估的槽位不一定被解锁。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .baseline_knn import bigrams, cosine

ROOT = Path(__file__).resolve().parent.parent.parent
TASKS = ROOT / "data" / "tasks" / "tasks.jsonl"


def slot_frequencies(neighbours: list[tuple[float, set[str]]]) -> dict[str, float]:
    """One held-out task's flat slot weights. Similarity ranks but does not weight votes."""
    counts = Counter(slot for _, required in neighbours for slot in required)
    return {slot: count / len(neighbours) for slot, count in counts.items()}


def build(test_tasks: list[dict], donors: list[dict], k: int = 3) -> dict[str, dict[str, float]]:
    """返回 {task_id: {slot: 频率}}，频率 = 相似任务中需要该槽位的比例."""

    vectors = [
        (bigrams(t["prompt"]), set(t["required_slots"]))
        for t in donors
    ]
    priors: dict[str, dict[str, float]] = {}
    for task in test_tasks:
        vec = bigrams(task["prompt"])
        scored = sorted(
            ((cosine(vec, v), required) for v, required in vectors),
            key=lambda item: -item[0],
        )[:k]
        priors[task["task_id"]] = slot_frequencies(scored)
    return priors


def load() -> list[dict]:
    return [json.loads(line) for line in TASKS.open(encoding="utf-8") if line.strip()]
