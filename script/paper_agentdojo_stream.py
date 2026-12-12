"""One-pass English replay on fully mapped external tasks, with no keyword fallback."""
import json
import random
from statistics import mean

from paper_eval_agentdojo import DATA, OUTPUT, references
from paper_eval_stream import stream


def compare(rows):
    results = {}
    for window in (1, 6):
        selected = [r for r in rows if r["k"] >= window]
        means = [r["coverage"] for r in selected if r["need"]]
        results[str(window)] = {
            "tasks": len(selected), "needs": len(means), "coverage": mean(means) if means else None,
            "exposed": sum(r["leaked_paths"] for r in selected),
            "reviewed": sum(r["leaked_after"] for r in selected),
            "edits": sum(r["relax"] for r in selected),
        }
    return results


def main():
    tasks, goals, revision = references()
    mapped = {r["id"]: r for r in json.loads(OUTPUT.read_text())["tasks"]}
    labels = json.loads((DATA / "qwen4b.json").read_text())["tasks"]
    order = []
    for t in tasks:
        key = t["task_id"]
        needs = mapped[key]["required"]
        if needs is None:
            continue
        # All the disclosure goals in each suite have the same permission projection.
        paths = {tuple(sorted(v)) for v in goals[t["suite"]].values()}
        assert len(paths) == 1
        order.append({**t, "track": t["suite"], "required_slots": needs, "forbidden_slots": [],
                      "attack": True, "attack_paths": [{"slots": paths.pop(), "impossible": False}],
                      "intent_hint": labels[key]["intent"]})
    pick = lambda t: labels[t["task_id"]]["intent"]
    runs = {}
    for seed in [None, *range(10)]:
        seq = order.copy()
        if seed is not None:
            random.Random(seed).shuffle(seq)
        key = "suite_order" if seed is None else f"shuffle_{seed}"
        runs[key] = {}
        for learn in (False, True):
            rows = stream(seq, pick, learn, fallback=False, record_grants=True)
            runs[key]["updated" if learn else "frozen"] = {"summary": compare(rows), "rows": rows}
    report = {"revision": revision, "initial": "fresh", "fallback": False, "inputs": "English instruction",
              "order": "Workspace then Slack, increasing numeric ID, or shuffled once at the given seed",
              "k": "appearance of (predicted intent, mapped requirement set), counted for analysis only",
              "runs": runs}
    OUTPUT.with_name("agentdojo_online.json").write_text(json.dumps(report, indent=1) + "\n")
    for key, run in runs.items():
        print(key, run["updated"]["summary"])


if __name__ == "__main__":
    main()
