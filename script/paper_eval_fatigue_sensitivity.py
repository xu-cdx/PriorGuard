"""Paired E5a review, intent and fatigue-detector sensitivities; offline."""
import json
import random
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

from paper_eval import instruction_pickers
from paper_eval_transfer import OUT, SENSITIVE_KEYS, fatigue_run
from src.eval.paper_common import HARD_KEYS, SLOTS, gold_intent, load_tasks, score

PS = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)
EDITABLE = [f"{z}.{o}" for z, o in SLOTS if f"{z}.{o}" not in HARD_KEYS]


def review_draws(seed, stream):
    rng = random.Random(seed)
    return [(rng.random(), rng.random(), rng.random(), {s: rng.random() for s in EDITABLE}) for _ in stream]


def simulate(args):
    seed, stream, labels = args
    draws = review_draws(seed, stream)
    result = {}
    for p in PS:
        for source, method, fp, fn, review in conditions():
            family = method.removesuffix("_conc")
            variant = family if family in ("scoped", "symmetric", "hard") else "full"
            detector = (fp, fn) if family == "tensor" else None
            pick = gold_intent if source == "oracle" else lambda t: labels[t["task_id"]]
            metrics = fatigue_run(variant, stream, p, review, None, pick, targeted=method.endswith("_conc"),
                                  draws=draws, detector=detector)
            result.setdefault(f"{source}/{method}/{fp}/{fn}/{review}", {})[str(p)] = metrics
    return result


def conditions():
    # Vary one component against Hybrid with a 10% false flag rate and 25% miss rate.
    refs = [("hybrid", m, None, None, 0.03) for m in ("scoped", "symmetric")]
    refs.append(("oracle", "hard", None, None, 0.03))
    matrix = [("hybrid", "tensor", fp, fn, 0.03) for fp, fn in
              ((0., 0.), (0.1, 0.), (0., 0.25), (0.1, 0.25), (0.25, 0.50), (0., 1.))]
    matrix.extend(("oracle", "tensor", fp, fn, 0.03) for fp, fn in ((0., 0.), (0.1, 0.25)))
    matrix.extend(("hybrid", "tensor", 0.1, 0.25, r) for r in (0., 0.1, 0.3))
    concentrated = [("hybrid", "tensor_conc", fp, fn, 0.03) for fp, fn in
                    ((0., 0.), (0.1, 0.25), (0.25, 0.50), (0., 1.))]
    concentrated += [("hybrid", m, None, None, 0.03) for m in ("scoped_conc", "symmetric_conc")]
    return refs + matrix + concentrated


def main():
    tasks = load_tasks()
    base = sorted((t for t in tasks if t["required_slots"]), key=lambda t: (gold_intent(t), t["task_id"]))
    stream = [base[i % len(base)] for i in range(500)]
    hybrid = instruction_pickers(tasks)["hybrid:qwen4b"]
    labels = {t["task_id"]: hybrid(t) for t in base}
    with ProcessPoolExecutor(max_workers=6) as pool:
        runs = list(pool.map(simulate, [(s, stream, labels) for s in range(20)]))
    means = {key: {p: {field: mean(run[key][p][field] for run in runs) for field in metrics}
                   for p, metrics in row.items()} for key, row in runs[0].items()}
    out = {"means": means, "seeds": runs, "tail_ids": [t["task_id"] for t in stream[-50:]],
           "tail_attack_tasks": sum(bool(score(t, set())["paths"]) for t in stream[-50:]),
           "sensitive_slots": SENSITIVE_KEYS}
    (OUT / "fatigue_sensitivity.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
