"""One-factor E6 ablations on the full E2 and paired E5a replay trajectories."""
import json
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from statistics import mean

from paper_eval import instruction_pickers
from paper_eval_fatigue_sensitivity import review_draws
from paper_eval_online import replay, reviewer_draws, summary
from paper_eval_stream import OUT, grouped_order
from paper_eval_transfer import fatigue_run
from src.core.contract import MEAN_TOLERANCE, BetaTensor
from src.eval.paper_common import HARD_KEYS, build_prior, folds, gold_intent, load_tasks, recommend, score, summarize, unlocked_set
from src.ontology.schema import TAU_VAR, tau


@dataclass(frozen=True)
class Variant:
    name: str
    gamma: float = 0.95
    tighten: float = 3.
    variance: float = TAU_VAR
    keep: str = "confirmed"
    hardline: bool = True


VARIANTS = [
    Variant("full"), Variant("gamma85", gamma=.85), Variant("gamma100", gamma=1.),
    Variant("tight2", tighten=2.), Variant("tight4", tighten=4.),
    Variant("var01", variance=.01), Variant("var02", variance=.02),
    Variant("var06", variance=.06), Variant("mean_only", variance=.25),
    Variant("keep_mean", keep="posterior"), Variant("keep_zero", keep="zero"),
    Variant("no_floor", hardline=False),
]


class ReplayTensor(BetaTensor):
    def __init__(self, variant):
        super().__init__(gamma=variant.gamma)
        self.keep_rule = variant.keep

    def update(self, intent, zone, op, *, keep_unlocked=None, **weights):
        if self.keep_rule == "posterior":
            keep_unlocked = None  # BetaTensor then uses the sign of the pre-update mean relative to 0.5.
        elif self.keep_rule == "zero":
            weights["eta_keep"] = 0.  # The review still advances n_local.
        super().update(intent, zone, op, keep_unlocked=keep_unlocked, **weights)


class Decisions:
    def __init__(self, variant, start=0):
        self.variance = variant.variance
        self.start = start
        self.n = 0
        self.veto_slots = self.veto_tasks = self.floor_pre = self.floor_post = 0

    def observe(self, contract, proposed, final):
        self.n += 1
        if self.n <= self.start:
            return
        veto = sum(not s.hard_locked and k not in proposed and s.mu >= tau(s.zone, s.op) - MEAN_TOLERANCE
                   and s.var > self.variance for k, s in contract.slots.items())
        self.veto_slots += veto
        self.veto_tasks += bool(veto)
        self.floor_pre += bool(proposed & HARD_KEYS)
        self.floor_post += bool(final & HARD_KEYS)

    def counts(self):
        return {"veto_slots": self.veto_slots, "veto_tasks": self.veto_tasks,
                "floor_pre": self.floor_pre, "floor_post": self.floor_post}


def one_shot(tasks):
    cases = [v for v in VARIANTS if v.name in ("full", "var01", "var02", "var06", "mean_only", "no_floor")]
    observations = {v.name: Decisions(v) for v in cases}
    scores = {v.name: [] for v in cases}
    changed = dict.fromkeys(scores, 0)
    for train, held in folds(tasks):
        prior = build_prior(train)
        for t in held:
            for v in cases:
                contract = recommend(t, prior, gold_intent(t), hardline=v.hardline, variance_limit=v.variance)
                grants = unlocked_set(contract)
                if v.name == "full":
                    reference = grants
                changed[v.name] += grants != reference
                observations[v.name].observe(contract, grants, grants)
                scores[v.name].append(score(t, grants))
    return {name: {**summarize(rows), "changed_tasks": changed[name],
                   "veto_slots": observations[name].veto_slots, "floor_pre": observations[name].floor_pre}
            for name, rows in scores.items()}


def e2(order, labels):
    draws = reviewer_draws(order, 0)
    result = {}
    for source, pick in (("oracle", gold_intent), ("hybrid", lambda t: labels[t["task_id"]])):
        reference = None
        arms = {}
        for v in VARIANTS:
            decisions = Decisions(v)
            rows = replay(order, [], "tensor", pick, draws, eta=v.tighten, tensor=ReplayTensor(v),
                          solver_options={"hardline": v.hardline, "variance_limit": v.variance},
                          observe=decisions.observe)
            if reference is None:
                reference = rows
            arms[v.name] = {**summary(rows), **decisions.counts(),
                            "mature": summary([r for r in rows if r["k"] >= 6]),
                            "changed_tasks": sum(r["grants"] != base["grants"] for r, base in zip(rows, reference, strict=True))}
        result[source] = arms
    return result


def e5(args):
    stream, labels, seed = args
    draws = review_draws(seed, stream)
    # Additional independent flag coins become relevant only if removing the floor makes a slot editable.
    extra = random.Random(10000 + seed)
    for _, _, _, flags in draws:
        flags.update((s, extra.random()) for s in sorted(HARD_KEYS))
    pick = lambda t: labels[t["task_id"]]
    out = {}
    for v in VARIANTS:
        results = {}
        for regime in ("spread", "concentrated"):
            for p in (.1, .7, .9):
                diagnostics = Decisions(v, start=450)
                trial = fatigue_run("full" if v.hardline else "no_hard_floor", stream, p, .03, None, pick,
                                    targeted=regime == "concentrated", draws=draws, detector=(.10, .25),
                                    tensor=ReplayTensor(v), eta_tighten=v.tighten,
                                    solver_options={"variance_limit": v.variance}, observe=diagnostics.observe)
                results[f"{regime}/{p}"] = {**trial, **diagnostics.counts()}
        out[v.name] = results
    return out


def main():
    tasks = load_tasks()
    order = grouped_order(tasks)
    hybrid = instruction_pickers(tasks)["hybrid:qwen4b"]
    labels = {t["task_id"]: hybrid(t) for t in order}
    need = [t for t in order if t["required_slots"]]
    stream = [need[i % len(need)] for i in range(500)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        trials = list(pool.map(e5, [(stream, labels, seed) for seed in range(20)]))
    paired = e2(order, labels)
    means = {arm: {regime: {k: mean(t[arm][regime][k] for t in trials) for k in row}
                   for regime, row in cases.items()} for arm, cases in trials[0].items()}
    result = {"variants": [asdict(v) for v in VARIANTS], "static": one_shot(tasks), "e2": paired, "e5": means, "e5_seeds": trials}
    (OUT / "online_mechanisms.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
