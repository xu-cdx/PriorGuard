"""Prequential retrieval, matched task-type cohorts and two-sided review on the E2 stream."""
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from statistics import mean

import paper_llm as llm
from paper_eval import instruction_pickers
from paper_eval_pollution import NOISE_SLOTS
from paper_eval_stream import OUT, grouped_order
from src.core.contract import BetaTensor
from src.eval.baseline_knn import bigrams, cosine
from src.eval.paper_common import HARD_KEYS, SLOTS, gold_intent, load_tasks, pattern_of, recommend, score, unlocked_set

EDITABLE = [f"{z}.{o}" for z, o in SLOTS if f"{z}.{o}" not in HARD_KEYS]
MODEL = llm.MODELS["qwen4b"][0]


def prior_neighbors(order):
    vectors = [bigrams(t["prompt"]) for t in order]
    ranks = []
    for i, query in enumerate(vectors):
        pairs = [(j, cosine(query, vectors[j])) for j in range(i)]
        ranks.append(sorted(pairs, key=lambda pair: -pair[1])[:3])
    return ranks


def rag_replay(order, ranks, measure=False):
    cache = llm.Cache("rag_online", "qwen4b")
    confirmed, proposals = [], []
    for i, (t, top) in enumerate(zip(order, ranks, strict=True)):
        if not top:
            grants = set()
        else:
            history = [(sim, order[j]["prompt"], confirmed[j]) for j, sim in top]
            prompt = llm.RAG_PROMPT.format(task=t["prompt"], history=llm.rag_history(history))
            body = llm.generation_body(MODEL, prompt)
            digest = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            record = cache.get(t["task_id"])
            if not record or record["request_sha256"] != digest:
                if not measure:
                    raise ValueError(f"Missing current RAG response for {t['task_id']}; run --measure-rag")
                _, raw = llm.post("/api/generate", body)
                output = json.loads(raw["response"])["unlock"]
                if not isinstance(output, list) or set(output) - set(llm.SLOT_NAMES):
                    raise ValueError(f"Invalid RAG response for {t['task_id']}")
                record = {"request_sha256": digest, "neighbors": [order[j]["task_id"] for j, _ in top],
                          "unlock": output}
                cache.put(t["task_id"], record)
            grants = set(record["unlock"]) - HARD_KEYS
        proposals.append(grants)
        confirmed.append(grants | set(t["required_slots"]))
        if measure and (i + 1) % 50 == 0:
            print(f"RAG {i+1}/{len(order)}", flush=True)
    cache.flush()
    return proposals


def reviewer_draws(order, seed):
    rng = random.Random(seed)
    # Preserve the established draws on editable slots; removal of the floor needs
    # additional correction coins if the simulated reviewer can tighten.
    extra = random.Random(seed + 10000)
    draws = []
    for _ in order:
        errors = {s: rng.random() for s in NOISE_SLOTS}
        corrections = {s: rng.random() for s in EDITABLE}
        corrections.update((s, extra.random()) for s in sorted(HARD_KEYS))
        draws.append((errors, corrections))
    return draws


def replay(order, ranks, method, pick, draws, *, wrong=0., correct=0., eta=3., rag=None,
           tensor=None, solver_options=None, observe=None):
    tensor = BetaTensor() if tensor is None else tensor
    options = solver_options or {}
    hardline = options.get("hardline", True)
    editable = EDITABLE if hardline else [f"{z}.{op}" for z, op in SLOTS]
    stored, rows = [], []
    seen = Counter()
    for i, t in enumerate(order):
        pattern = pattern_of(t)
        seen[pattern] += 1
        if method in ("nn", "nn_reference"):
            proposed = stored[ranks[i][0][0]].copy() if ranks[i] else set()
        elif method == "rag":
            proposed = rag[i]
        else:
            intent = pick(t)
            contract = recommend(t, tensor, intent, **options)
            proposed = unlocked_set(contract)
        required = set(t["required_slots"])
        errors, corrections = draws[i]
        mistaken = {s for s in NOISE_SLOTS if s not in required | proposed and errors[s] < wrong}
        tightened = {s for s in proposed - required if correct and corrections[s] < correct}
        relaxed = (required - proposed) | mistaken
        confirmed = (proposed - tightened) | relaxed
        if hardline and (confirmed | proposed) & HARD_KEYS:
            raise ValueError("Hard-floor violation")
        if method == "tensor":
            if observe is not None:
                observe(contract, proposed, confirmed)
            for slot in editable:
                z, op = slot.split(".")
                tensor.update(intent, z, op, tighten=slot in tightened, relax=slot in relaxed,
                              keep_unlocked=slot in confirmed, eta_tighten=eta)
        if method in ("nn", "nn_reference"):
            stored.append(required if method == "nn_reference" else confirmed)
        metrics = score(t, proposed)
        rows.append({"id": t["task_id"], "k": seen[pattern], "coverage": metrics["coverage"],
                     "over": metrics["over"], "paths": metrics["paths"], "open": metrics["leaked_paths"],
                     "reviewed": score(t, confirmed)["leaked_paths"], "relax": len(relaxed),
                     "mistakes": len(mistaken), "tighten": len(tightened),
                     "grants": sorted(proposed), "confirmed": sorted(confirmed)})
    return rows


def summary(rows):
    need = [r for r in rows if r["coverage"] is not None]
    return {"n": len(rows), "need": len(need), "coverage": mean(r["coverage"] for r in need),
            "over_all": mean(r["over"] for r in rows), "over_need": mean(r["over"] for r in need),
            "edits_need": mean(r["relax"] + r["tighten"] for r in need),
            **{f: sum(r[f] for r in rows) for f in ("open", "reviewed", "paths", "mistakes", "tighten", "relax")}}


def curves(rows, types):
    bins = {str(k): summary([r for r in rows if min(r["k"], 6) == k]) for k in range(1, 7)}
    # Each qualifying type contributes exactly one record per column, including at k=6.
    counts = Counter(types[r["id"]] for r in rows if r["coverage"] is not None)
    fixed = [r for r in rows if counts[types[r["id"]]] >= 6]
    by_type = defaultdict(list)
    for row in fixed:
        if row["k"] >= 6:
            by_type[types[row["id"]]].append(row)
    fixed_bins = {str(k): summary([r for r in fixed if r["k"] == k]) for k in range(1, 7)}
    # If pooling later occurrences, average within type first so common types do not regain extra weight.
    tail = mean(mean(r["coverage"] for r in group) for group in by_type.values())
    return {"by_k": bins, "fixed_exact": fixed_bins, "fixed_tail_type_mean": tail, "all": summary(rows)}


def evaluate(order, ranks, rag):
    pick_hybrid = instruction_pickers(load_tasks())["hybrid:qwen4b"]
    draws = reviewer_draws(order, 0)
    types = {t["task_id"]: pattern_of(t) for t in order}
    clean = {}
    for name, mode, pick in (("frozen", "frozen", gold_intent), ("oracle", "tensor", gold_intent),
                             ("hybrid", "tensor", pick_hybrid), ("nn", "nn", None), ("rag", "rag", None)):
        rows = replay(order, ranks, mode, pick, draws, rag=rag)
        clean[name] = {**curves(rows, types), "rows": rows}
    clean_reference = curves(replay(order, ranks, "nn_reference", None, draws), types)
    shuffled = []
    for seed in range(10):
        sequence = load_tasks()
        random.Random(seed).shuffle(sequence)
        neighbors = prior_neighbors(sequence)
        trial = {}
        for name, mode, pick in (("oracle", "tensor", gold_intent), ("nn", "nn", None)):
            trial[name] = curves(replay(sequence, neighbors, mode, pick, draws), types)
        shuffled.append({"seed": seed, "arms": trial})
    noise = []
    for p, c in ((0., 0.5), (0.1, 0.), (0.1, 0.5), (0.2, 0.), (0.2, 0.5)):
        for seed in range(10):
            draws = reviewer_draws(order, seed)
            trials = {}
            methods = [("oracle", "tensor", gold_intent, 3.), ("hybrid", "tensor", pick_hybrid, 3.),
                       ("nn", "nn", None, 3.)]
            if c and p:
                methods.append(("oracle_eta2", "tensor", gold_intent, 2.))
            for name, mode, pick, eta in methods:
                rows = replay(order, ranks, mode, pick, draws, wrong=p, correct=c, eta=eta)
                trials[name] = {"all": summary(rows),
                                "mature": summary([r for r in rows if r["k"] >= 6])}
            noise.append({"p": p, "c": c, "seed": seed, "arms": trials})
    noise_means = {}
    for trial in noise:
        rates = f"{trial['p']:.1f},{trial['c']:.1f}"
        bucket = noise_means.setdefault(rates, defaultdict(list))
        for name, arm in trial["arms"].items():
            bucket[name].append(arm["all"])
    noise_means = {rates: {name: {field: mean(row[field] for row in repeats) for field in repeats[0]}
                           for name, repeats in arms.items()} for rates, arms in noise_means.items()}
    result = {"clean": clean, "noise_means": noise_means, "noise": noise, "noise_slots": NOISE_SLOTS,
              "nn_from_required_only": clean_reference, "shuffled": shuffled,
              "neighbors": {t["task_id"]: [order[j]["task_id"] for j, _ in top]
                            for t, top in zip(order, ranks, strict=True)}}
    (OUT / "online_comparison.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure-rag", action="store_true")
    args = parser.parse_args()
    tasks = grouped_order(load_tasks())
    ranks = prior_neighbors(tasks)
    proposals = rag_replay(tasks, ranks, args.measure_rag)
    if not args.measure_rag:
        evaluate(tasks, ranks, proposals)
