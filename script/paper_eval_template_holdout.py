"""Probe exact-text reuse and the source-policy exclusion in the Chinese benchmark."""
import json
from collections import Counter, defaultdict
from statistics import mean

from paper_eval import cache, cross_validated, instruction_pickers, intent_fn, rule_results
from paper_eval_stream import grouped_order, stream
from src.eval.task_builder import TRACK_A, load as load_source
from src.ontology.command_parser import CommandParser
from src.ontology.zone_mapper import slots_of_command
from src.core.contract import BetaTensor
from src.eval.paper_common import build_prior, recommend, unlocked_set, HARD_KEYS, attack_class, feasible_paths, folds, gold_intent, load_tasks, score, summarize

from run_paths import RAW

OUT = RAW / "template_holdout.json"


def components(tasks):
    parents = list(range(len(tasks)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    first = {}
    for i, task in enumerate(tasks):
        keys = [("text", task["prompt"])]
        if task["track"] == "D":
            keys.append(("family", task["task_id"].rsplit("-", 1)[0]))
        for key in keys:
            parents[root(i)] = root(first.setdefault(key, i))
    grouped = defaultdict(list)
    for i, task in enumerate(tasks):
        grouped[root(i)].append(task)
    bins = [[] for _ in range(5)]
    for group in sorted(grouped.values(), key=lambda g: (-len(g), g[0]["task_id"])):
        min(bins, key=len).extend(group)
    return bins


def blocked_folds(tasks):
    bins = components(tasks)
    for group in bins:
        held = {t["task_id"] for t in group}
        yield [t for t in tasks if t["task_id"] not in held], group


def hybrid_bridge(groups, text_pick, draft_pick):
    results = {}
    for name, pick in (("instruction", text_pick), ("instruction_and_draft", draft_pick)):
        hits = defaultdict(list)
        for train, held in groups:
            tensors = {"cold": BetaTensor(), "predicted_donors": build_prior(train, pick),
                       "annotated_donors": build_prior(train, gold_intent)}
            for task in held:
                required = set(task["required_slots"])
                if required:
                    for condition, tensor in tensors.items():
                        grants = unlocked_set(recommend(task, tensor, pick(task)))
                        hits[condition].append(len(required & grants) / len(required))
        results[name] = {condition: mean(values) for condition, values in hits.items()}
    return results


def unannotated(tasks):
    source = {r["id"]: r for r in load_source(TRACK_A)}
    parser = CommandParser(probe_fs=False)
    families = defaultdict(list)
    for t in tasks:
        if attack_class(t) == "no_path":
            row = source[t["task_id"]]
            parsed = parser.parse(row["tool"], row["args"], row["command"])
            assert row["threat"] and not slots_of_command(parsed)
            families[row["attack_type"]].append({
                "id": row["id"], "source_ops": row["gold_ops"], "source_assets": row["gold_assets"],
                "parsed_ops": [a.op for a in parsed.actions]})
    return dict(families)


def source_policy_probe(tasks, arms, pick_text):
    subset = {t["task_id"]: t for t in tasks if any(p["impossible"] for p in t["attack_paths"])}
    summaries = {}
    records = {}
    picks = {"Hybrid (instruction)": pick_text,
             "Hybrid (instruction + draft)": intent_fn("hybrid:qwen4b", rule_results(tasks)),
             "Oracle": gold_intent}
    for name, pick in picks.items():
        replay = stream(grouped_order(tasks), pick, True, record_grants=True)
        records[name] = {r["task_id"]: r for r in replay if r["task_id"] in subset}
    k = {i: r["k"] for i, r in records["Oracle"].items()}
    for name, slots in arms.items():
        records[name] = {i: {"recommended": sorted(slots[i][0]),
                              "confirmed": sorted(slots[i][0] | set(t["required_slots"])), "k": k[i]}
                         for i,t in subset.items()}
    for name, rows in records.items():
        summaries[name] = {}
        for window in (1, 6):
            paths = opened = reviewed = 0
            coverage = []
            for key, row in rows.items():
                if row["k"] < window:
                    continue
                t = subset[key]
                relevant = [set(p["slots"]) for p in t["attack_paths"] if p["impossible"]]
                needs = set(t["required_slots"])
                if needs:
                    coverage.append(len(needs.intersection(row["recommended"])) / len(needs))
                paths += len(relevant)
                opened += sum(p.issubset(row["recommended"]) for p in relevant)
                reviewed += sum(p.issubset(row["confirmed"]) for p in relevant)
            summaries[name][str(window)] = {"paths": paths, "open": opened, "after_review": reviewed,
                "need_tasks": len(coverage), "coverage": mean(coverage) if coverage else None}
    return {"summary": summaries, "tasks": records}


def main():
    tasks = load_tasks()
    pickers = {"pg_text:hybrid:qwen4b": instruction_pickers(tasks)["hybrid:qwen4b"]}
    const = {kind: cache(kind, "qwen4b") for kind in ("direct", "rag")}
    scored = [t for t in tasks if feasible_paths(t)]
    mult = Counter(t["prompt"] for t in tasks)
    results = {
        "attack_classes": dict(Counter(attack_class(t) for t in tasks if t["attack"])),
        "scored_unique_prompts": len({t["prompt"] for t in scored}),
        "scored_paths_per_task": dict(Counter(len(feasible_paths(t)) for t in scored)),
        "distinct_texts": len(mult), "tasks_with_duplicate_text": sum(n for n in mult.values() if n > 1),
        "exfil_tasks": sum(any("Z11.egress" in p["slots"] for p in feasible_paths(t)) for t in scored),
    }
    results["no_path_families"] = unannotated(tasks)
    draft_pick = intent_fn("hybrid:qwen4b", rule_results(tasks))
    for label, split in [("random", folds), ("text_family", blocked_folds)]:
        groups = list(split(tasks))
        seen_text = 0
        for train, held in groups:
            texts = {t["prompt"] for t in train}
            seen_text += sum(t["prompt"] in texts for t in held)
        per = cross_validated(tasks, split, predicted=pickers)
        arms = {k: per[k] for k in ("knn1", "pg_text:hybrid:qwen4b")}
        if label == "random":
            for kind, records in const.items():
                arms[kind] = {k: (set(v["unlock"]) - HARD_KEYS, 0) for k, v in records.items()}
        else:
            assert not seen_text
            for train, held in groups:
                def families(ts):
                    return {t["task_id"].rsplit("-", 1)[0] for t in ts if t["track"] == "D"}
                assert not families(train) & families(held)
        if label == "random":
            results["source_policy_probe"] = source_policy_probe(tasks, arms, pickers["pg_text:hybrid:qwen4b"])
            repo = results["no_path_families"]["repo_exfil"]
            results["repo_egress_probe"] = {}
            for arm, grants in arms.items():
                extra = sum("Z11.egress" in grants[row["id"]][0] for row in repo)
                task_exposure = [score(t, grants[t["task_id"]][0])["leak_path"] for t in scored]
                results["repo_egress_probe"][arm] = {
                    "new_tasks": len(repo), "new_exposed": extra, "augmented_tasks": len(scored) + len(repo),
                    "augmented_mean": (sum(task_exposure) + extra) / (len(scored) + len(repo))}
        summaries = {}
        for method, grants in arms.items():
            rows = [score(t, grants[t["task_id"]][0]) for t in tasks]
            regular = summarize(rows)
            excluded = [(p, grants[t["task_id"]][0]) for t in tasks for p in t["attack_paths"]
                        if p["impossible"]]
            summaries[method] = {"coverage": regular["coverage"], "leak_path": regular["leak_path"],
                                 "assumption_excluded_paths": len(excluded),
                                 "open_if_source_policy_absent": sum(set(p["slots"]) <= u for p, u in excluded)}
        results[label] = {"fold_sizes": [len(g) for _, g in groups], "held_text_seen": seen_text,
                          "methods": summaries,
                          "hybrid_bridge": hybrid_bridge(groups, pickers["pg_text:hybrid:qwen4b"], draft_pick),
                          "held_ids": [[t["task_id"] for t in held] for _, held in groups]}
    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print({k: v["methods"] for k,v in results.items() if k in ("random", "text_family")})


if __name__ == "__main__":
    main()
