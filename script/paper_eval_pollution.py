"""Compare retrieval, priors and trained tensors under per-slot review-history pollution.

Five-fold methods share complete stored donor contracts. The E2 stream additionally
tests a fresh tensor that retains approvals and a risk-gated vote reading its history.
Output: .work/raw/pollution.json, with matched per-seed scores.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core.contract import HARD_LOCKED, BetaTensor  # noqa: E402
from paper_eval import instruction_pickers
from src.ontology.schema import ZONE_BY_ID
from src.eval.baseline_knn import bigrams, cosine  # noqa: E402
from src.eval.paper_common import (  # noqa: E402
    HARD_KEYS, SLOTS,
    build_prior,
    folds,
    gold_intent,
    load_tasks,
    recommend,
    score,
    summarize,
    unlocked_set,
)

from run_paths import RAW as OUT
SENSITIVE = {"Z01", "Z03", "Z09", "Z10", "Z11"}
HARD = {f"{z}.{o}" for z, o in HARD_LOCKED}
NOISE_SLOTS = [f"{z}.{o}" for z, o in SLOTS if z in SENSITIVE and f"{z}.{o}" not in HARD]
LEVELS = (0.0, 0.1, 0.2, 0.3, 0.5)


HIGH = {f"{z}.{o}" for z, o in SLOTS if ZONE_BY_ID[z].risk == 3}
EDITABLE = [(f"{z}.{op}", z, op) for z, op in SLOTS if f"{z}.{op}" not in HARD_KEYS]
METRICS = ("coverage", "over", "leak_path", "any_path", "unlocked")


def votes(history, *, risk_gate=False):
    count = Counter(s for record in history for s in record)
    return {s for s, n in count.items() if s not in HARD_KEYS
            and (n == len(history) if risk_gate and s in HIGH else n > len(history) / 2)}


def learn_record(tensor, task, intent, confirmed):
    proposed = unlocked_set(recommend(task, tensor, intent))
    tightened, relaxed = proposed - confirmed, confirmed - proposed
    for key, zone, op in EDITABLE:
        tensor.update(intent, zone, op, tighten=key in tightened, relax=key in relaxed, keep_unlocked=key in confirmed)


@lru_cache(maxsize=1)
def setup():
    # Rankings and clean intent predictions are fixed across pollution draws.
    tasks = load_tasks()
    hybrid = instruction_pickers(tasks)["hybrid:qwen4b"]
    labels = {t["task_id"]: hybrid(t) for t in tasks}
    vec = {t["task_id"]: bigrams(t["prompt"]) for t in tasks}
    partitions = []
    for train, held in folds(tasks):
        neighbors = {}
        for t in held:
            query = vec[t["task_id"]]
            ranked = sorted(train, key=lambda donor: -cosine(query, vec[donor["task_id"]]))
            neighbors[t["task_id"]] = [donor["task_id"] for donor in ranked[:5]]
        partitions.append((train, held, neighbors))
    return tasks, labels, partitions


def run(q, seed):
    tasks, labels, partitions = setup()
    rng = random.Random(seed)
    per = {name: {} for name in ("knn1", "knn3", "knn5", "risk5", "pg_prior", "pg_cold",
                                 "trained_oracle", "trained_hybrid")}
    for train, held, neighbors in partitions:
        stored = {}
        for task in train:
            extra = {s for s in NOISE_SLOTS if rng.random() < q}
            stored[task["task_id"]] = set(task["required_slots"]) | extra
        donors = [{**t, "required_slots": sorted(stored[t["task_id"]])} for t in train]
        prior = build_prior(donors)
        trained = {"trained_oracle": BetaTensor(), "trained_hybrid": BetaTensor()}
        for t in sorted(train, key=lambda t: (gold_intent(t), t["task_id"])):
            for name, tensor in trained.items():
                intent = gold_intent(t) if name == "trained_oracle" else labels[t["task_id"]]
                learn_record(tensor, t, intent, stored[t["task_id"]])
        for t in held:
            tid = t["task_id"]
            history = [stored[key] for key in neighbors[tid]]
            for k in (1, 3, 5):
                per[f"knn{k}"][tid] = votes(history[:k])
            per["risk5"][tid] = votes(history, risk_gate=True)
            for name, tensor in (("pg_prior", prior), ("pg_cold", BetaTensor()), *trained.items()):
                intent = labels[tid] if name == "trained_hybrid" else gold_intent(t)
                per[name][tid] = unlocked_set(recommend(t, tensor, intent))
    return {name: {k: v for k, v in summarize([score(t, u[t["task_id"]]) for t in tasks]).items() if k in METRICS}
            for name, u in per.items()}


def stream_run(q, seed):
    # Use E2's original reviewer, retaining grants in each confirmed contract.
    from paper_eval_online import replay, reviewer_draws
    from paper_eval_stream import grouped_order

    tasks, labels, _ = setup()
    order = grouped_order(tasks)
    draws = reviewer_draws(order, seed)
    out = {}
    for name, pick in (("oracle", gold_intent), ("hybrid", lambda t: labels[t["task_id"]])):
        rows = replay(order, [], "tensor", pick, draws, wrong=q)
        for method in ("tensor", "risk5"):
            metrics = []
            history = []
            for i, (t, row) in enumerate(zip(order, rows, strict=True)):
                if method == "tensor":
                    proposed = set(row["grants"])
                else:
                    proposed = votes([history[j] for j in stream_ranks()[i]], risk_gate=True)
                metrics.append(score(t, proposed))
                history.append(set(row["confirmed"]))
            overall = summarize(metrics)
            mature = summarize([r for r, row in zip(metrics, rows, strict=True) if row["k"] >= 6])
            out[name + "_" + method] = {**{k: overall[k] for k in METRICS},
                                       "mature_coverage": mature["coverage"], "open_paths": sum(m["leaked_paths"] for m in metrics),
                                       "mature_need": mature["n_need"]}
    return out


@lru_cache(maxsize=1)
def stream_ranks():
    from paper_eval_stream import grouped_order

    order = grouped_order(setup()[0])
    vec = [bigrams(t["prompt"]) for t in order]
    return [sorted(range(i), key=lambda j: -cosine(vec[i], vec[j]))[:5] for i in range(len(order))]


def evaluate(pair):
    q, seed = pair
    return {"q": q, "seed": seed, "fold": run(q, seed), "stream": stream_run(q, seed)}


def main() -> int:
    with ProcessPoolExecutor(max_workers=6) as pool:
        runs = list(pool.map(evaluate, [(q, s) for q in LEVELS for s in range(10)]))
    out = {"noise_slots": NOISE_SLOTS, "levels": {}, "stream": {}, "seeds": runs}
    for q in LEVELS:
        rows = [r for r in runs if r["q"] == q]
        for label, field in (("levels", "fold"), ("stream", "stream")):
            out[label][str(q)] = {name: {k: round(statistics.mean(r[field][name][k] for r in rows), 4)
                                         for k in metrics} for name, metrics in rows[0][field].items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pollution.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
