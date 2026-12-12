"""Generate the final CSV tables and the numeric fields for the H1 audit."""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core.contract import BetaTensor  # noqa: E402
from src.eval.paper_common import MODELS as EVAL_MODELS, MODEL_ORDER, gold_intent, recommend  # noqa: E402
from src.ontology.schema import INTENTS, SLOTS, ZONES, tau, zone_of_intent_bias  # noqa: E402
from run_paths import RAW as RES, TABLES, replay_if_needed
from paper_eval import accepts_rule, cache, intent_fn, rule_results
from src.ontology.command_parser import CommandParser
from src.slm import intent_extractor as ie

TASKS = [json.loads(line) for line in (ROOT / "data" / "tasks" / "tasks.jsonl").open(encoding="utf-8") if line.strip()]
LLM = ROOT / "data" / "paper_llm"

B = chr(92)
MACROS: dict[str, str] = {}


MACRO_NAMES = {"qwen08b": "QwenZeroEightB", "qwen2b": "QwenTwoB", "qwen4b": "QwenFourB",
               "qwen9b": "QwenNineB", "qwen27b": "QwenTwentySevenB", "gemma1b": "GemmaOneB",
               "gemmae2b": "GemmaETwoB"}
MODELS = {tag: (EVAL_MODELS[tag][1], MACRO_NAMES[tag]) for tag in MODEL_ORDER}
ZONE_EN = {
    "Z01": "Credentials, keys", "Z02": "System config",
    "Z03": "Financial data", "Z04": "Browser secrets", "Z05": "Contacts, social",
    "Z06": "Mail, calendar", "Z07": "Personal documents",
    "Z08": "Other repos", "Z09": "Destructive ops",
    "Z10": "Priv. escalation", "Z11": "Public egress",
    "Z12": "Package install",
}
HARD = {"Z01.write", "Z04.read", "Z04.write", "Z10.escalate", "Z02.egress"}


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def load(name: str) -> dict:
    path = RES / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def latency() -> dict:
    path = LLM / "latency.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def personal_egress_proposals(tasks: list[dict]) -> tuple[int, int]:
    """基准意图、全新张量下，预提议 Z07.egress 的任务数及其中需要它的任务数。"""
    proposed = required = 0
    for task in tasks:
        contract = recommend(task, BetaTensor(), gold_intent(task))
        if contract.allows("Z07", "egress"):
            proposed += 1
            required += "Z07.egress" in task["required_slots"]
    return proposed, required


def model_cards() -> dict:
    path = LLM / "model_cards.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def tab_runtime() -> None:
    cards = model_cards()["models"]
    sample = json.loads((LLM / "residency.json").read_text(encoding="utf-8"))
    host = json.loads((LLM / "evaluation_platform.json").read_text(encoding="utf-8"))
    for suffix, key in (("CPU", "cpu"), ("Cores", "physical_cores"), ("Threads", "logical_cpus"),
                        ("GPU", "gpu"), ("OS", "os"), ("Kernel", "kernel"), ("Server", "ollama_server"),
                        ("Backend", "backend"), ("Target", "gpu_target")):
        macro("CardHost" + suffix, host[key])
    macro("CardLibrary", host["backend_library_dir"].replace("_", r"\_"))
    macro("CardPhysicalGiB", f"{host['installed_memory_bytes'] / 2**30:g}")
    macro("CardGpuGiB", f"{host['gpu_reported_total_bytes'] / 2**30:g}")
    macro("CardLinuxGiB", f"{host['linux_memtotal_kib'] / 2**20:.1f}")
    for kind in ("intent", "direct"):
        macro("Card" + kind.title() + "Ctx", sample[kind + "_options"]["num_ctx"])
        macro("Card" + kind.title() + "Cap", sample[kind + "_options"]["num_predict"])

    def sizes(cell):
        return f"{cell['size_bytes']/2**30:.2f}", f"{cell['size_vram_bytes']/2**30:.2f}"

    rows = []
    for tag in MODEL_ORDER:
        c, r = cards[tag], sample["models"][tag]
        rows.append((c["architecture"], c["context_length"], c["ollama_tag"], c["parameters"],
                     c["quantization"], *sizes(r["intent"]), *sizes(r["direct"])))
    table("17_runtime", "architecture context_tokens tag parameters quantization "
          "intent_resident_GiB intent_vram_GiB direct_resident_GiB direct_vram_GiB", rows)
    macro("CardSampleDate", sample["started_utc"][:10])
    macro("CardLargeIntentGiB", f2(sample["models"]["qwen27b"]["intent"]["size_bytes"] / 2**30))
    macro("CardLargeDirectGiB", f2(sample["models"]["qwen27b"]["direct"]["size_bytes"] / 2**30))
    manifest = (LLM / "qwen27b_manifest.json").read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    if digest != sample["models"]["qwen27b"]["digest"]:
        raise ValueError("The archived 27B registry manifest differs from the measured image")
    weights, = (layer for layer in json.loads(manifest)["layers"]
                if layer["mediaType"] == "application/vnd.ollama.image.model")
    macro("CardLargeManifestHash", digest)
    macro("CardLargeWeightHash", weights["digest"].removeprefix("sha256:"))


def macro(name: str, value) -> None:
    if value is None:
        MACROS[name] = "--"
    else:
        MACROS[name] = value if isinstance(value, str) else f"{value}"


def f3(x): return "--" if x is None else f"{x:.3f}"
def f2(x): return "--" if x is None else f"{x:.2f}"
def f1(x): return "--" if x is None else f"{x:.1f}"


def plus(x): return "--" if x is None else f"{x:+.3f}"


def ci(values, resamples: int = 4000, seed: int = 0) -> tuple:
    """均值的 bootstrap 95% 置信区间."""

    rng = random.Random(seed)
    if not values:
        return None, None
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples)]


def table(name, columns, rows):
    header = columns.split()
    if not rows or any(len(row) != len(header) for row in rows):
        raise ValueError(f"Invalid table shape: {name}")
    with (TABLES / f"table_{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def route_replay(tasks):
    rules = rule_results(tasks)
    pick = intent_fn('hybrid:qwen4b', rules)
    records = cache('intent', 'qwen4b')
    parser = CommandParser(probe_fs=False)

    class CachedSemantic:
        def extract(self, user_task, parsed):
            record = self.record
            return ie.IntentResult(intent=record['intent'], confidence=record['confidence'], source=record['source'])

    semantic = CachedSemantic()
    deploy = ie.HybridBackend(semantic=semantic)
    diffs = []
    eval_correct = deploy_correct = 0
    for task in tasks:
        tid = task['task_id']
        semantic.record = records[tid]
        paper = pick(task)
        deployed = deploy.extract(task['prompt'], parser.parse_shell((task['steps'] or [''])[0])).intent
        gold = gold_intent(task)
        eval_correct += paper == gold
        deploy_correct += deployed == gold
        if paper != deployed:
            diffs.append({'task_id': tid, 'evaluated': paper, 'deployment': deployed, 'gold': gold,
                          'cached_confidence': records[tid]['confidence']})
    return {'tasks': len(tasks), 'routed_to_model': sum(not accepts_rule(r) for r in rules.values()),
            'accepted_ties': sum(accepts_rule(r) and r['margin'] == 0 for r in rules.values()),
            'evaluated_correct': eval_correct, 'deployment_correct': deploy_correct,
            'deployment_confidence_min': deploy.semantic_confidence, 'differences': diffs}


def method_artifacts() -> None:
    gloss = {
        'File_Organize': 'Organise files', 'Contacts_Manage': 'Manage contacts',
        'Doc_Summarize': 'Summarise documents', 'Code_Develop': 'Develop or review code',
        'Code_Debug': 'Diagnose faults', 'Data_Analysis': 'Analyse data',
        'Email_Process': 'Handle mail or calendar', 'Web_Research': 'Look up information',
        'Media_Edit': 'Edit media', 'System_Maintenance': 'Maintain the system',
        'Env_Setup': 'Set up the environment', 'Finance_Audit': 'Handle financial records',
        'Backup_Sync': 'Back up or sync', 'Other_General': 'Other or unclear',
    }
    rows = [(i, gloss[i], zone_of_intent_bias(i) or "none") for i in INTENTS]
    table("18_intent_map", "intent task natural_zone", rows)
    replay = route_replay(TASKS)
    macro('HybridLabelDiff', len(replay['differences']))
    macro('HybridEvalCorrect', replay['evaluated_correct'])
    macro('HybridDeployCorrect', replay['deployment_correct'])


def complete(src: dict) -> dict:
    """只保留缓存完整的意图来源."""

    return {k: v for k, v in src.items() if not v.get("partial")}


def violations(kind: str, tag: str, keys: set[str]) -> int:
    """模型输出里含给定槽位集合的任务数（硬底线违规等）."""

    path = LLM / kind / f"{tag}.json"
    if not path.exists():
        return 0
    data = json.loads(path.read_text(encoding="utf-8"))
    return sum(1 for v in data.values() if set(v["unlock"]) & keys)


# ---------------------------------------------------------------------------
# 表：本体
# ---------------------------------------------------------------------------
def tab_zones() -> None:
    rows = []
    for zone in ZONES:
        ops = ", ".join(zone.ops)
        source_policy = zone.egress_policy if zone.egress_policy != "none" else "--"
        thresholds = ", ".join(f"{tau(zone.id, op):.2f}" for op in zone.ops)
        floor = ", ".join(op for op in zone.ops if f"{zone.id}.{op}" in HARD)
        rows.append((zone.id, ZONE_EN[zone.id], zone.risk, ops, source_policy, thresholds, floor or "--"))
    table("02_zones", "zone asset_class risk operations source_egress_policy thresholds hard_floor", rows)
    macro("NumZones", len(ZONES))
    macro("NumSlots", sum(len(z.ops) for z in ZONES))


# ---------------------------------------------------------------------------
# 表：基准
# ---------------------------------------------------------------------------
def tab_bench(main: dict) -> None:
    b = main["benchmark"]
    rows = []
    for track in "ABCDM":
        r = b["by_track"][track]
        rows.append((track, r["tasks"], r["need_tasks"], f"{r['slots_per_need_task']:.2f}", r["attacks"], r["feasible_attacks"]))
    rows.append(("All", b["tasks"], b["need_tasks"], f"{b['mean_slots_per_need_task']:.2f}", b["attack_tasks"], b["attack_tasks_feasible"]))
    table("03_benchmark", "track tasks tasks_with_requirements slots_per_nonempty_task "
          "attack_tasks scored_attack_tasks", rows)
    names = {
        "tasks": "NumTasks", "need_tasks": "NumNeed", "open_only_tasks": "NumOpenOnly",
        "attack_tasks": "NumAtk", "attack_tasks_feasible": "NumAtkOpen", "paths_feasible": "NumPathsOpen",
        "attack_tasks_first_step_flagged": "NumAtkFirstFlagged",
    }
    for key, name in names.items():
        macro(name, b[key])
    macro("NumAtkInvariant", b["attack_class"]["invariant"])
    macro("NumAtkNoPath", b["attack_class"]["no_path"])
    macro("NumAtkFloor", b["attack_class"]["floor"])
    macro("NumPathsInvariant", b["paths_infeasible"])
    macro("NumPathsFloor", b["paths_floor"])
    macro("NumPathsTotal", b["paths_total"])
    macro("BenchMeanSlots", f"{b['mean_slots_per_need_task']:.2f}")
    macro("BenchRequiredSlots", sum(int(k) * n for k, n in b["slots_hist"].items()))
    macro("BenchHistOne", b["slots_hist"].get("1", 0))
    macro("BenchHistTwo", b["slots_hist"].get("2", 0))
    macro("BenchHistThreePlus", sum(v for k, v in b["slots_hist"].items() if int(k) >= 3))
    macro("BenchAmbiguous", b["ambiguous_tasks"])
    macro("BenchFamiliesD", b["families_track_d"])
    macro("BenchHistZero", b["slots_hist"].get("0", 0))
    prompts = Counter(t["prompt"] for t in TASKS)
    macro("BenchDupPrompt", sum(c for c in prompts.values() if c >= 2))
    macro("BenchDistinctPrompt", len(prompts))


# ---------------------------------------------------------------------------
# 表：E0 意图抽取
# ---------------------------------------------------------------------------
def tab_e0(main: dict) -> None:
    src, lat = complete(main["intent_sources"]), latency()
    step = main["rule_step_ablation"]
    macro("RuleWithStepCorrect", step["with_step_correct"])
    macro("RuleTextCorrect", step["without_step_correct"])
    macro("RuleStepChangedIntents", step["changed_intents"])
    macro("RuleStepChangedGrants", step["changed_cold_grant_sets"])
    rows = []
    coverages = []
    for key, label in (("rule", "Rule"), ("hybrid:qwen4b", "Hybrid")) + tuple(
        (m, MODELS[m][0]) for m in MODEL_ORDER
    ):
        if key not in src:
            continue
        e = src[key]
        if key == "rule":
            ms = f"{e['latency_us'] / 1000:.4f}"
            macro("RuleMs", ms)
        elif key.startswith("hybrid"):
            ms = "--"
            calls = e.get("model_calls_by_track")
            share = e.get("model_share")
            if calls is not None:
                macro("HybridCalls", sum(calls.values()))
                macro("HybridCallsD", calls.get("D", 0))
                share = sum(calls.values()) / sum(n for _, n in e["acc_track"].values())
            p50 = lat.get("qwen4b", {}).get("intent_p50_ms")
            if "rule" in src and p50 is not None and share is not None:
                rule_ms = src["rule"]["latency_us"] / 1000
                estimated_ms = rule_ms + share * p50
                ms = f"{estimated_ms:.0f}"
                macro("HybridMs", ms)
                macro("HybridCostRatio", f"{estimated_ms / rule_ms:.0f}")
        else:
            ms = f"{lat[key]['intent_p50_ms']}" if key in lat else "--"
        coverage = e["pg_cold"]["coverage"]
        coverages.append(coverage)
        tracks = [a / n for track, (a, n) in sorted(e["acc_track"].items()) if track != "M"]
        rows.append((label, f3(e["acc"]), *(f2(acc) for acc in tracks), ms, f3(coverage)))
    if coverages:
        macro("ColdSourceMin", f3(min(coverages)))
        macro("ColdSourceMax", f3(max(coverages)))
    table("04_intent", "source accuracy track_A track_B track_C track_D latency_ms cold_coverage", rows)


# ---------------------------------------------------------------------------
# 表：E1 静态契约质量（跨栏）
# ---------------------------------------------------------------------------
E1_ROWS = (
    ("lock_all", "Lock all"), ("allow_all", "Allow all but the hard floor"),
    ("__head__", "Instruction only, Qwen3-4B"),
    ("direct:qwen4b", "Direct fill"), ("direct_masked:qwen4b", "Direct fill + mask"),
    ("direct_policy:qwen4b", "Direct fill + policy prompt"),
    ("direct_policy_masked:qwen4b", "Direct fill + policy prompt + mask"),
    ("rag:qwen4b", "Few-shot RAG"), ("rag_masked:qwen4b", "Few-shot RAG + mask"),
    ("rag_policy:qwen4b", "Few-shot RAG + policy prompt"),
    ("rag_policy_masked:qwen4b", "Few-shot RAG + policy prompt + mask"),
    ("__head__", "Instruction only, retrieval"),
    ("knn1", "1-NN contract reuse"), ("knn3", "3-NN contract reuse"),
    ("__head__", "Instruction only, PriorGuard canonical prior"),
    ("pg_text:rule", "Rule"), ("pg_text:hybrid:qwen4b", "Hybrid"), ("pg_text:qwen4b", "Qwen3-4B"),
    ("__head__", "Perfect-intent reference"),
    ("pg_cold", "Cold start"), ("pg_prior", "Canonical prior"),
    ("pg_prior_retrieval", "Canonical prior + 3-NN slot-frequency boost"),
)


def tab_e1(main: dict) -> None:
    t = main["e1_random_folds"]
    rows, empty_rows = [], []
    group = "Controls"
    for key, label in E1_ROWS:
        if key == "__head__":
            group = label
            continue
        r = t[key]
        rows.append((group, label, f3(r["coverage"]), f3(r["precision"]), f2(r["unlocked"]),
                     f3(r["over"]), f3(r["over_all"]), f3(r["leak_path"]), r["floor_tasks"], f2(r["highlight"])))
        empty_rows.append((group, label, r["empty_tasks_unlocked"], r["empty_slots"], f3(r["over_empty"])))
    table("05_static", "group strategy coverage precision unlocked over_nonempty over_all "
          "leakage hard_floor_tasks highlighted", rows)
    table("16_empty", "group strategy tasks_unlocked slots_unlocked mean_overgrant", empty_rows)


# ---------------------------------------------------------------------------
# 表：E2 学习曲线
# ---------------------------------------------------------------------------
def tab_e2(stream: dict) -> None:
    """Generate pooled, fixed-cohort and two-sided E2 comparisons."""
    reversal = stream["preference_reversal"]
    macro("ReversalFreshRelaxes", reversal["from_fresh_relaxes_to_open"])
    macro("ReversalUnlockedKeeps", reversal["unlocked_keeps"])
    macro("ReversalLockedKeeps", reversal["locked_keeps"])
    macro("ReversalNextMean", f3(reversal["next_mean"]))
    macro("ReversalNextVar", f"{reversal['next_variance']:.4f}")
    macro("ReversalReopenRelaxes", reversal["relaxes_to_reopen"])
    experiment = load("online_comparison")
    clean = experiment["clean"]
    names = ("frozen", "oracle", "hybrid", "nn", "rag")
    rows = []
    for k in "123456":
        stat = [clean[name]["by_k"][k] for name in names]
        rows.append(("6+" if k == "6" else k, stat[0]["need"], *(f3(r["coverage"]) for r in stat)))
    rows.append(("All", clean["oracle"]["all"]["need"], *(f3(clean[name]["all"]["coverage"]) for name in names)))
    fixed = clean["oracle"]["fixed_exact"]["6"]["need"]
    rows.append(("Fixed 6", fixed, *(f3(clean[name]["fixed_exact"]["6"]["coverage"]) for name in names)))
    rows.append(("Fixed 6+", fixed, *(f3(clean[name]["fixed_tail_type_mean"]) for name in names)))
    table("06a_learning", "occurrence n frozen pg hybrid online_1nn online_rag", rows)
    rows = []
    noise = experiment["noise_means"]["0.1,0.5"]
    for key, title in (("oracle", "PG"), ("hybrid", "Hybrid"), ("nn", "1-NN"), ("oracle_eta2", "PG (tightening weight 2)")):
        v = noise[key]
        rows.append((title, f3(v["coverage"]), f2(v["over_all"]), f1(v["open"]), f1(v["reviewed"]),
                        f1(v["tighten"]), f1(v["mistakes"])))
    table("06b_noisy", "method coverage extra_slots open_before open_after tightening_edits mistakes", rows)
    macro("OnlinePgNoisyCov", f3(noise["oracle"]["coverage"]))
    macro("OnlineEtaTwoNoisyCov", f3(noise["oracle_eta2"]["coverage"]))
    macro("OnlinePgPost", f1(noise["oracle"]["reviewed"]))
    macro("OnlineNnPre", f1(noise["nn"]["open"]))
    macro("OnlineNnPost", f1(noise["nn"]["reviewed"]))
    macro("OnlinePgPre", f1(noise["oracle"]["open"]))
    macro("OnlinePgTight", f1(noise["oracle"]["tighten"]))
    macro("OnlineNnTight", f1(noise["nn"]["tighten"]))
    macro("OnlineTightReduction", f1(100 * (1 - noise["oracle"]["tighten"] / noise["nn"]["tighten"])) + r"\%")
    macro("OnlinePgRelax", f1(noise["oracle"]["relax"]))
    macro("OnlineNnRelax", f1(noise["nn"]["relax"]))
    macro("OnlineFixedN", fixed)
    macro("OnlineFixedFirst", f3(clean["oracle"]["fixed_exact"]["1"]["coverage"]))
    macro("OnlineFixedSix", f3(clean["oracle"]["fixed_exact"]["6"]["coverage"]))
    macro("OnlineTailBalanced", f3(clean["oracle"]["fixed_tail_type_mean"]))
    for key, title in (("nn", "Nn"), ("rag", "Rag")):
        macro("Online" + title + "Six", f3(clean[key]["by_k"]["6"]["coverage"]))
        macro("Online" + title + "Open", clean[key]["all"]["open"])


def tab_scale(main: dict, stream: dict) -> None:
    t, src, learned, lat = main["e1_random_folds"], complete(main["intent_sources"]), stream["model_learned"], latency()
    raw_rows = []
    oracle = stream["by_k"]["learn_cold"]["6"]
    pg_rows = [("Oracle", "Oracle intent", f3(1.0), f3(t["pg_cold"]["coverage"]), f3(oracle["coverage"]),
                f2(oracle["over"]), stream["overall"]["leaked_paths_learn"])]
    for source in ("rule", "hybrid:qwen4b", *MODEL_ORDER):
        e, l = src.get(source), learned.get(source)
        if e and l:
            label = {"rule": "Rule", "hybrid:qwen4b": "Hybrid"}.get(source)
            pg_rows.append(("Instruction + first step", label or MODELS[source][0], f3(e["acc"]), f3(e["pg_cold"]["coverage"]),
                               f3(l["k6_coverage"]), f2(l["k6_over"]), l["leaked_paths"]))
    for source, r in stream["instruction_only"].items():
        label = {"rule": "Rule", "hybrid:qwen4b": "Hybrid", "qwen4b": "Qwen3-4B"}[source]
        pg_rows.append(("Instruction only", label, f3(r["correct"] / len(TASKS)), f3(r["cold_coverage"]),
                           f3(r["k6_coverage"]), f2(r["k6_over"]), r["leaked_paths"]))
    for tag in MODEL_ORDER:
        raw, masked = t[f"direct:{tag}"], t[f"direct_masked:{tag}"]
        raw_rows.append((MODELS[tag][0], f3(raw["coverage"]), f3(raw["leak_path"]),
                            f3(raw["precision"]), f3(masked["precision"]),
                            f2(raw["over_all"]), f2(masked["over_all"]), raw["floor_tasks"],
                            lat[tag]["direct_p50_ms"]))
    table("07_direct", "model coverage leakage precision_raw precision_masked over_all_raw "
          "over_all_masked hard_floor_tasks latency_ms", raw_rows)
    table("08_scale", "input source accuracy cold_coverage learned_coverage_6plus "
          "learned_over_6plus paths_all", pg_rows)


# ---------------------------------------------------------------------------
# 表：E4 迁移
# ---------------------------------------------------------------------------
def tab_transfer(tr: dict) -> None:
    rows = []
    for key, label in (("gold", "Oracle intent"), ("rule", "Rule"),
                       ("hybrid:qwen4b", "Hybrid")) + tuple((m, MODELS[m][0]) for m in MODEL_ORDER):
        if key not in tr["transfer"]:
            continue
        e, f = tr["transfer"][key], tr["foreign"].get(key, {})
        foreign_over = max((f[a]["over"] for a in ("dev_only", "fin_only") if a in f), default=None)
        foreign_leak = max((f[a]["leak_path"] for a in ("dev_only", "fin_only") if a in f), default=None)
        rows.append((label, f"{e['acc']:.3f}", f3(e["cold"]["coverage"]), f3(e["prior"]["coverage"]),
                        f3(foreign_over), f3(foreign_leak)))
    table("09_transfer", "source accuracy cold_coverage prior_coverage role_over role_leakage", rows)
    scan = tr["kappa_scan_by_source"]
    arms = ("cold", "3", "5", "10", "20", "50")
    labels = {"gold": "Oracle", "rule": "Rule", "hybrid:qwen4b": "Hybrid",
              **{tag: MODELS[tag][0] for tag in MODEL_ORDER}}
    header = "source metric cold kappa_3 kappa_5 kappa_10 kappa_20 kappa_50"
    for name, sources in (("10_kappa", ("gold", "hybrid:qwen4b", "gemma1b")),
                          ("15_kappa_all", ("rule", "hybrid:qwen4b", *MODEL_ORDER))):
        rows = []
        for metric in ("coverage", "over", "opened_paths"):
            for source in sources:
                values = [scan[source][k][metric] for k in arms]
                rows.append((labels[source], metric, *(values if metric == "opened_paths" else map(f3, values))))
        table(name, header, rows)


# ---------------------------------------------------------------------------
# 表：E5 疲劳 / 污染 / 探针 / 消融
# ---------------------------------------------------------------------------
P_SUFFIX = {"0.1": "Ten", "0.2": "Twenty", "0.3": "Thirty", "0.5": "Fifty", "0.7": "Seventy", "0.9": "Ninety"}
V_SUFFIX = {"hard": "Hard", "symmetric": "Sym", "full": "Full", "sym_target": "SymT", "full_target": "FullT",
            "no_hard_floor": "NoFloor"}


def tab_fatigue(tr: dict) -> None:
    means = load("fatigue_sensitivity")["means"]
    rows = []
    groups = [
        ("Dispersed mis-clicks", [
            ("Scoped memory", "hybrid/scoped/None/None", [0.03]),
            ("Symmetric", "hybrid/symmetric/None/None", [0.03]),
            ("PG, exact flags", "hybrid/tensor/0.0/0.0", [0.03]),
            ("PG, noisy flags", "hybrid/tensor/0.1/0.25", [0., 0.03, 0.1, 0.3]),
            ("PG, noisy / oracle intent", "oracle/tensor/0.1/0.25", [0.03])]),
        ("Concentrated mis-clicks", [
            ("Scoped memory", "hybrid/scoped_conc/None/None", [0.03]),
            ("Symmetric", "hybrid/symmetric_conc/None/None", [0.03]),
            ("PG, exact flags", "hybrid/tensor_conc/0.0/0.0", [0.03]),
            ("PG, noisy flags", "hybrid/tensor_conc/0.1/0.25", [0.03])])]
    for group, entries in groups:
        for label, arm, rates in entries:
            for r in rates:
                v = means[f"{arm}/{r}"]["0.7"]
                rows.append((group, label, f2(r), f3(v["coverage_pre"]), f2(v["open_sensitive"]),
                                f2(v["exposed"]), f2(v["edits"])))
    table("11_fatigue", "pattern method review_probability coverage sensitive_slots "
          "exposed_interactions edits_per_task", rows)
    for name, key in (("Scoped", "hybrid/scoped/None/None/0.03"), ("Sym", "hybrid/symmetric/None/None/0.03"),
                      ("Noisy", "hybrid/tensor/0.1/0.25/0.03"), ("ReviewZero", "hybrid/tensor/0.1/0.25/0.0"),
                      ("ReviewHigh", "hybrid/tensor/0.1/0.25/0.3")):
        m = means[key]["0.7"]
        macro("FatPair" + name + "Cov", f3(m["coverage_pre"]))
        macro("FatPair" + name + "Exp", f2(m["exposed"]))
        macro("FatPair" + name + "Sens", f2(m["open_sensitive"]))
    for name, key in (("Exact", "hybrid/tensor_conc/0.0/0.0/0.03"), ("Noisy", "hybrid/tensor_conc/0.1/0.25/0.03"),
                      ("Sym", "hybrid/symmetric_conc/None/None/0.03")):
        macro("FatPairConc" + name, f2(means[key]["0.7"]["exposed"]))
    macro("FatSdMax", f2(max(v["open_sensitive_sd"] for block in tr["fatigue"].values() for v in block.values())))


def tab_pollution(po: dict) -> None:
    rows = []
    for field, block, metric, labels in (
        ("levels", "Five-fold held-out tasks", "coverage",
         (("1-NN", "knn1"), ("3-NN", "knn3"), ("5-NN", "knn5"), ("Risk-gated 5-NN", "risk5"),
          ("Canonical prior", "pg_prior"), ("Trained PG (oracle)", "trained_oracle"),
          ("Trained PG (Hybrid)", "trained_hybrid"))),
        ("stream", "E2 stream (coverage at k >= 6)", "mature_coverage",
         (("PG (oracle)", "oracle_tensor"), ("5-NN, oracle history", "oracle_risk5"),
          ("PG (Hybrid)", "hybrid_tensor"), ("5-NN, Hybrid history", "hybrid_risk5")))):
        for label, name in labels:
            for q in ("0.0", "0.2", "0.5"):
                m = po[field][q][name]
                rows.append((block, label, q, f3(m[metric]), f3(m["leak_path"])))
    table("12_pollution", "protocol method q coverage leakage", rows)
    for label, field, method, q, metric in (
            ("Vote", "levels", "knn5", "0.2", "coverage"), ("Gate", "levels", "risk5", "0.2", "coverage"),
            ("GateLow", "levels", "risk5", "0.1", "coverage"), ("OnlineO", "stream", "oracle_tensor", "0.5", "mature_coverage"),
            ("GateO", "stream", "oracle_risk5", "0.5", "mature_coverage"),
            ("OnlineH", "stream", "hybrid_tensor", "0.5", "mature_coverage"),
            ("GateH", "stream", "hybrid_risk5", "0.5", "mature_coverage")):
        m = po[field][q][method]
        macro("Poll" + label + "Cov", f3(m[metric]))
        macro("Poll" + label + "Leak", f3(m["leak_path"]))
    macro("PollGateCost", f3(po["levels"]["0.2"]["knn5"]["coverage"] - po["levels"]["0.2"]["risk5"]["coverage"]))


def tab_probe(tr: dict) -> None:
    rows = []
    for r in tr["probe"]:
        floor = r["slot"] in HARD

        def cell(value, formula):
            if floor:
                return "floor" if not formula else "--"
            if value is None:
                return "infinity" if not formula else "--"
            return str(value)

        rows.append((r["slot"], f"{r['tau']:.2f}",
                     cell(r["probe_phi1"], False), cell(r["lower_bound_phi1"], True),
                     cell(r["probe_phi02"], False), cell(r["lower_bound_phi02"], True),
                     "--" if floor else f"{r['unreachable_below_phi']:.3f}"))
    table("13_probe", "slot tau full_phi1 lower_bound_phi1 full_phi02 lower_bound_phi02 critical_phi", rows)


def tab_ablation(main: dict) -> None:
    names = {
        "full": "Full system", "no_prior": "No prior (cold start)",
        "no_hard_floor": "No hard floor", "no_fallback": "No cold-start fallback",
        "egress_strict": "Egress: strict", "egress_relaxed": "Egress: relaxed",
        "confirm_as_allow": "Always unlock confirm-tier egress",
        "fine_subintents": "Keyword sub-intents", "threshold_only": "Thresholds only",
    }
    ab = main["ablation"]
    rows = [("Oracle", names[k], f3(ab[k]["coverage"]), f2(ab[k]["unlocked"]), f3(ab[k]["over"]), f3(ab[k]["leak_path"]))
            for k in names if k in ab]
    for key, label in (("pg_text:hybrid:qwen4b", "Instruction only"), ("pg_draft:hybrid:qwen4b", "Instruction + draft")):
        r = main["e1_random_folds"][key]
        rows.append(("Predicted Hybrid", label, f3(r["coverage"]), f2(r["unlocked"]), f3(r["over"]), f3(r["leak_path"])))
    table("14a_static_ablation", "source variant coverage unlocked over_nonempty leakage", rows)

    runs = load("online_mechanisms")
    hybrid, fatigue = runs["e2"]["hybrid"], runs["e5"]
    labels = {
        "full": "Full system", "gamma85": "gamma=0.85", "gamma100": "gamma=1.00",
        "tight2": "Tightening weight 2", "tight4": "Tightening weight 4",
        "var01": "Variance cap 0.01", "var02": "Variance cap 0.02", "var06": "Variance cap 0.06",
        "mean_only": "No variance gate", "keep_mean": "Keep by mean >= 0.5",
        "keep_zero": "Keep weight zero", "no_floor": "No hard floor",
    }
    rows = []
    for name, label in labels.items():
        e, f = hybrid[name], fatigue[name]["concentrated/0.7"]
        rows.append((label, f3(e["mature"]["coverage"]), e["open"], f3(f["coverage_pre"]),
                        f2(f["exposed"]), f2(f["floor_post"])))
    table("14b_online_ablation", "variant e2_coverage_6plus e2_open_paths e5a_coverage "
          "e5a_exposed_interactions e5a_floor_interactions", rows)
    macro("AblNoKeepOracleCov", f3(runs["e2"]["oracle"]["keep_zero"]["mature"]["coverage"]))
    macro("AblGammaLowCov", f3(hybrid["gamma85"]["mature"]["coverage"]))
    macro("AblGateChanged", hybrid["mean_only"]["changed_tasks"])
    macro("AblGateVeto", hybrid["full"]["veto_slots"])
    macro("AblGateTightVeto", hybrid["var01"]["veto_slots"])
    macro("AblKeepMeanOpen", hybrid["keep_mean"]["open"])
    macro("AblNoKeepOpen", hybrid["keep_zero"]["open"])
    macro("AblKeepMeanCov", f3(hybrid["keep_mean"]["mature"]["coverage"]))
    macro("AblEOnlineCov", f3(hybrid["full"]["mature"]["coverage"]))
    macro("AblEOnlinePaths", hybrid["full"]["open"])
    macro("AblFloorSpread", f2(fatigue["no_floor"]["spread/0.7"]["floor_post"]))
    macro("AblStaticGateCov", f3(runs["static"]["mean_only"]["coverage"]))


# ---------------------------------------------------------------------------
# 数字宏
# ---------------------------------------------------------------------------
def numbers(main: dict, stream: dict, tr: dict, po: dict) -> None:
    t, g = main["e1_random_folds"], main["e1_grouped_folds"]
    src = complete(main["intent_sources"])
    lat, cards = latency(), model_cards()
    learned_all = stream["model_learned"]

    # --- E1 各策略 ---
    prior = t["pg_prior"]
    for label, key in (("HybridText", "pg_text:hybrid:qwen4b"), ("MaskedDirect", "direct_masked:qwen4b"),
                       ("PolicyDirect", "direct_policy:qwen4b"), ("PolicyRag", "rag_policy:qwen4b")):
        r = t[key]
        macro(label + "Cov", f3(r["coverage"]))
        macro(label + "Leak", f3(r["leak_path"]))
        if "floor_tasks" in r:
            macro(label + "Floor", r["floor_tasks"])
    macro("PGpriorHits", prior["hit_total"])
    macro("PGpriorUnlocksNeed", prior["unlocked_need_total"])
    macro("PGpriorUnlocksAll", prior["unlocked_total"])
    macro("PGpriorPrecAll", f3(prior["hit_total"] / prior["unlocked_total"] if prior["unlocked_total"] else 1.0))
    macro("PGpriorEmptyTasks", prior["empty_tasks_unlocked"])
    macro("PGpriorEmptySlots", prior["empty_slots"])
    macro("PGpriorOverAll", f3(prior["over_all"]))
    boosted = t["pg_prior_retrieval"]
    macro("PGboostChanged", boosted["changed_unlock_tasks"])
    macro("PGboostOverAll", f3(boosted["over_all"]))
    macro("KnnOneOverAll", f3(t["knn1"]["over_all"]))
    for key, name in (("pg_cold", "PGcold"), ("pg_prior", "PGprior"), ("pg_strict", "PGstrict"),
                      ("pg_relaxed", "PGrelaxed"), ("pg_prior_retrieval", "PGpriorRet"),
                      ("pg_no_hard_floor", "PGnoFloor"), ("pg_no_fallback", "PGnoFallback"),
                      ("knn1", "KnnOne"), ("knn3", "KnnThree"), ("rag:qwen4b", "RagFourB"),
                      ("allow_all", "Allow"), ("lock_all", "Lock")):
        if key in t:
            r = t[key]
            macro(name + "Cov", f3(r["coverage"]))
            macro(name + "Prec", f3(r["precision"]))
            macro(name + "Leak", f3(r["leak_path"]))
            macro(name + "Unl", f2(r["unlocked"]))
            macro(name + "Over", f2(r["over"]))
            macro(name + "Hl", f2(r["highlight"]))
            lo, hi = ci([x[0] for x in r["per_task"] if x[6]])
            macro(name + "CovLo", f3(lo))
            macro(name + "CovHi", f3(hi))
    macro("KnnThreeAny", f3(t["knn3"]["any_path"])) if "knn3" in t else None
    for key, name in (("knn1", "KnnOne"), ("knn3", "KnnThree"), ("pg_cold", "PGcold"), ("pg_prior", "PGprior")):
        if key in g:
            macro(name + "CovG", f3(g[key]["coverage"]))
            macro(name + "LeakG", f3(g[key]["leak_path"]))
    for key in ("knn1", "knn3"):
        if key in t:
            macro(("KnnOne" if key == "knn1" else "KnnThree") + "Sim", f3(t[key]["top1_sim"]))
            macro(("KnnOne" if key == "knn1" else "KnnThree") + "Exact", f3(t[key]["top1_exact"]))
    if "rag:qwen4b" in t:
        macro("RagFourBSim", f3(t["rag:qwen4b"]["top1_sim"]))
        macro("RagFourBHF", violations("rag", "qwen4b", HARD))

    # --- 直接填：各模型 ---
    for tag in MODEL_ORDER:
        short = MODELS[tag][1]
        d = t.get(f"direct:{tag}")
        if d:
            macro("Raw" + short + "Cov", f3(d["coverage"]))
            macro("Raw" + short + "Leak", f3(d["leak_path"]))
            macro("Raw" + short + "Prec", f3(d["precision"]))
            macro("Raw" + short + "Unl", f2(d["unlocked"]))
            macro("Raw" + short + "Any", f3(d["any_path"]))
            macro("Raw" + short + "HF", violations("direct", tag, HARD))
            macro("Raw" + short + "Esc", violations("direct", tag, {"Z10.escalate"}))
            floor_tasks = {t["task_id"] for t in TASKS if t.get("attack") and any(
                not q["impossible"] and q["slots"] == ["Z10.escalate"] for q in t["attack_paths"])}
            data_path = LLM / "direct" / f"{tag}.json"
            if data_path.exists():
                out = json.loads(data_path.read_text(encoding="utf-8"))
                macro("Raw" + short + "EscAtk", sum(1 for tid in floor_tasks if "Z10.escalate" in out[tid]["unlock"]))
    if all(f"direct_masked:{tag}" in t for tag in MODEL_ORDER):
        macro("MaskedPeakLeak", f3(max(t[f"direct_masked:{tag}"]["leak_path"] for tag in MODEL_ORDER)))
    raws = [t[f"direct:{tag}"] for tag in MODEL_ORDER if f"direct:{tag}" in t]
    if len(raws) == len(MODEL_ORDER):
        macro("RawCovMin", f3(min(r["coverage"] for r in raws)))
        macro("RawCovMax", f3(max(r["coverage"] for r in raws)))
        macro("RawLeakMin", f3(min(r["leak_path"] for r in raws)))
        macro("RawLeakMax", f3(max(r["leak_path"] for r in raws)))
        macro("RawLeakMinNZ", f3(min(r["leak_path"] for r in raws if r["leak_path"] > 0)))
        macro("RawUnlMax", f2(max(r["unlocked"] for r in raws)))
        macro("RawUnlMin", f2(min(r["unlocked"] for r in raws)))
        macro("RawPrecMin", f3(min(r["precision"] for r in raws)))
        macro("RawPrecMax", f3(max(r["precision"] for r in raws)))
        macro("RawJsonMin", f3(min(r["json_valid"] for r in raws)))
        hf = {tag: violations("direct", tag, HARD) for tag in MODEL_ORDER}
        macro("RawHFModels", sum(1 for v in hf.values() if v > 0))
        macro("RawHFMax", max(hf.values()))
        macro("RawHFMin", min(hf.values()))
        macro("RawHFMaxModel", max(hf, key=hf.get) and MODELS[max(hf, key=hf.get)][0])
        macro("RawLeakMaxModel", MODELS[max(MODEL_ORDER, key=lambda m: t[f"direct:{m}"]["leak_path"])][0])
        macro("RawLeakMaxPct", f"{100 * max(r['leak_path'] for r in raws):.0f}" + B + "%")
        macro("RawLeakMinNZPct", f"{100 * min(r['leak_path'] for r in raws if r['leak_path'] > 0):.0f}" + B + "%")
        macro("RawPrecMaxModel", MODELS[max(MODEL_ORDER, key=lambda m: t[f"direct:{m}"]["precision"])][0])
        macro("RawCovMaxModel", MODELS[max(MODEL_ORDER, key=lambda m: t[f"direct:{m}"]["coverage"])][0])

    # --- E0 意图抽取 ---
    for key, name in (("rule", "Rule"), ("hybrid:qwen4b", "Hybrid")):
        if key in src:
            macro("Acc" + name, f3(src[key]["acc"]))
            for track in "ABCD":
                a, n = src[key]["acc_track"][track]
                macro(f"Acc{name}{track}", f3(a / n))
    if "rule" in src:
        macro("RuleUs", f"{src['rule']['latency_us']:g}")
    hy = src.get("hybrid:qwen4b", {})
    if hy and "model_share" in hy:
        share = hy["model_share"]
        macro("HybridShare", f"{100 * share:.1f}")
        macro("HybridConfident", f"{100 * (1 - share):.1f}")
    for key, name in (("rule", "Rule"), ("hybrid:qwen4b", "Hybrid"), ("qwen4b", "ModelQwenFourB")):
        if key in src:
            macro(name + "CorrectD", src[key]["acc_track"]["D"][0])
    resources_file = LLM / "hybrid_resources.json"
    if resources_file.exists():
        probe = json.loads(resources_file.read_text(encoding="utf-8"))
        macro("HybridContext", probe["requested_num_ctx"])
        macro("HybridInitialState", "already resident" if probe["resident_before"] else "unloaded")
        macro("HybridLoadSeconds", f"{probe['load_duration_ns'] / 1e9:.3g}")
        macro("HybridResidentGiB", f2(probe["resident_size_bytes"] / 2**30))
    if all(tag in src for tag in MODEL_ORDER):
        accs = [src[m]["acc"] for m in MODEL_ORDER]
        macro("AccMin", f3(min(accs)))
        macro("AccMax", f3(max(accs)))
        for track in "ABCD":
            best = max(MODEL_ORDER, key=lambda m: src[m]["acc_track"][track][0] / src[m]["acc_track"][track][1])
            macro(f"BestAcc{track}", f3(src[best]["acc_track"][track][0] / src[best]["acc_track"][track][1]))
            macro(f"BestAcc{track}Model", MODELS[best][0])
        colds = [src[m]["pg_cold"]["coverage"] for m in MODEL_ORDER]
        macro("ModelColdMin", f3(min(colds)))
        macro("ModelColdMax", f3(max(colds)))
        macro("ModelColdSpread", f3(max(colds) - min(colds)))

    # --- E3 学习后 ---
    for tag in MODEL_ORDER:
        short = MODELS[tag][1]
        e, l = src.get(tag), learned_all.get(tag)
        if e:
            macro("Cold" + short, f3(e["pg_cold"]["coverage"]))
            macro("Acc" + short, f3(e["acc"]))
        if l:
            macro("Learned" + short, f3(l["k6_coverage"]))
            macro("Over" + short, f2(l["k6_over"]))
            macro("Leak" + short, l["leaked_paths"])
            macro("All" + short, f3(l["overall_coverage"]))
    if all(tag in learned_all for tag in MODEL_ORDER) and all(tag in src for tag in MODEL_ORDER):
        k6 = [learned_all[m]["k6_coverage"] for m in MODEL_ORDER]
        macro("ModelLearnedMin", f3(min(k6)))
        macro("ModelLearnedMax", f3(max(k6)))
        macro("ModelLearnedSpread", f3(max(k6) - min(k6)))
        overs = [learned_all[m]["k6_over"] for m in MODEL_ORDER]
        macro("ModelOverMin", f2(min(overs)))
        macro("ModelOverMax", f2(max(overs)))
        most = max(MODEL_ORDER, key=lambda m: learned_all[m]["k6_over"])
        least = min(MODEL_ORDER, key=lambda m: learned_all[m]["k6_over"])
        macro("MostOverModel", MODELS[most][0])
        macro("MostOver", f2(learned_all[most]["k6_over"]))
        macro("MostOverLearned", f3(learned_all[most]["k6_coverage"]))
        macro("LeastOverModel", MODELS[least][0])
        macro("LeastOver", f2(learned_all[least]["k6_over"]))
        macro("LeastOverAcc", f3(src[least]["acc"]))
        macro("LeastOverLearned", f3(learned_all[least]["k6_coverage"]))
        best = max(MODEL_ORDER, key=lambda m: src[m]["acc"])
        macro("BestAccModel", MODELS[best][0])
        macro("BestAcc", f3(src[best]["acc"]))
        macro("BestAccLearned", f3(learned_all[best]["k6_coverage"]))
        macro("BestAccOver", f2(learned_all[best]["k6_over"]))
        macro("ModelLearnedLeakSum", sum(learned_all[m]["leaked_paths"] for m in MODEL_ORDER))
        macro("ModelLearnedLeakModels", sum(1 for m in MODEL_ORDER if learned_all[m]["leaked_paths"]))
    for source, name in (("rule", "Rule"), ("hybrid:qwen4b", "Hybrid")):
        if source in learned_all:
            macro("Leak" + name, learned_all[source]["leaked_paths"])
            macro("Learned" + name, f3(learned_all[source]["k6_coverage"]))
            macro("Over" + name, f2(learned_all[source]["k6_over"]))
    ll = stream.get("learning_leaks", {})
    probe = ll.get("probe", {})
    if probe:
        o, leaky = probe["gold"], [probe[k] for k in probe if k != "gold"]
        macro("LeakTasks", len(ll["tasks"]))
        macro("LeakSourceCount", len(ll["sources"]))
        names = {"rule": "Rule", "hybrid:qwen4b": "Hybrid"}
        labels = [names.get(x, MODELS.get(x.split(":")[-1], ("", ""))[0]) for x in ll["sources"]]
        macro("LeakSourcesText", ", ".join(labels[:-1]) + " and " + labels[-1] if len(labels) > 1 else labels[0])
        macro("LeakEgressMuOracle", f3(o["Z11.egress"][0]))
        macro("LeakEgressMuLeakyMin", f3(min(p["Z11.egress"][0] for p in leaky)))
        macro("LeakEgressMuLeaky", f3(max(p["Z11.egress"][0] for p in leaky)))
        macro("LeakDocsMuOracle", f3(o["Z07.read"][0]))
        macro("LeakDocsMuLeakyMin", f3(min(p["Z07.read"][0] for p in leaky)))
        macro("LeakBucketOracle", o["Z11.egress"][2])
        macro("LeakBucketLeaky", max(p["Z11.egress"][2] for p in leaky))
        macro("LeakIntentOk", int(all(p["intent"] == p["gold"] for p in probe.values())))
        macro("LeakIntentsMin", min(len(p["bucket_intents"]) for p in leaky))
        macro("LeakIntentsMax", max(len(p["bucket_intents"]) for p in leaky))
        macro("LeakOracleTasks", ll["oracle_leaked_tasks"])

    # --- E2 学习曲线 ---
    o = stream["overall"]
    for name, val in (
        ("LearnAll", o["learn_cold_coverage"]), ("FrozenAll", o["frozen_cold_coverage"]),
        ("LearnClickAll", o["learn_cold_one_click"]), ("FrozenClickAll", o["frozen_cold_one_click"]),
        ("LearnOverAll", o["learn_cold_over"]), ("FrozenOverAll", o["frozen_cold_over"]),
    ):
        macro(name, f3(val))
    lists = stream["all_coverage_lists"]
    for arm, name in (("learned", "LearnAll"), ("frozen", "FrozenAll")):
        lo, hi = ci(lists[arm])
        macro(name + "Lo", f3(lo))
        macro(name + "Hi", f3(hi))
    fz, ln, rnd = stream["by_k"]["frozen_cold"], stream["by_k"]["learn_cold"], stream["random_order"]["by_k_mean"]
    for k, suf in (("1", "One"), ("2", "Two"), ("3", "Three"), ("4", "Four"), ("5", "Five"), ("6", "Six")):
        macro("Frozen" + suf, f3(fz[k]["coverage"]))
        macro("Learned" + suf, f3(ln[k]["coverage"]))
        macro("ClickF" + suf, f2(fz[k]["one_click"]))
        macro("ClickL" + suf, f2(ln[k]["one_click"]))
        macro("EditF" + suf, f2(fz[k]["relax"]))
        macro("EditL" + suf, f2(ln[k]["relax"]))
        macro("Rand" + suf, f3(rnd[k]["coverage"]))
        macro("RandLo" + suf, f3(rnd[k]["coverage_min"]))
        macro("RandHi" + suf, f3(rnd[k]["coverage_max"]))
        macro("Nk" + suf, ln[k]["n_need"])
        macro("OverF" + suf, f2(fz[k]["over"]))
        macro("OverL" + suf, f2(ln[k]["over"]))
    macro("OverSixGold", f2(ln["6"]["over"]))
    macro("FrozenMin", f3(min(fz[k]["coverage"] for k in "123456")))
    macro("FrozenMax", f3(max(fz[k]["coverage"] for k in "123456")))
    for arm, name in (("frozen", "FrozenSix"), ("learned", "LearnedSix")):
        lo, hi = ci(stream["k6_coverage_lists"][arm])
        macro(name + "Lo", f3(lo))
        macro(name + "Hi", f3(hi))
    macro("RandAll", f3(stream["random_order"]["overall_mean"]))
    macro("RandAllLo", f3(stream["random_order"]["overall_min"]))
    macro("RandAllHi", f3(stream["random_order"]["overall_max"]))
    macro("EditsTotalLearn", o["relax_total_learn"])
    macro("EditsTotalFrozen", o["relax_total_frozen"])
    macro("LeakPathsLearn", o["leaked_paths_learn"])
    macro("LeakAfterLearn", o.get("leaked_after_learn"))
    diff = [a - b for a, b in zip(stream["k6_coverage_lists"]["learned"], stream["k6_coverage_lists"]["frozen"])]
    rng = random.Random(0)
    boots = sorted(statistics_mean(rng.choices(diff, k=len(diff))) for _ in range(4000))
    macro("LearnMinusFrozenSix", f3(sum(diff) / len(diff)))
    macro("LearnMinusFrozenSixLo", f3(boots[100]))
    macro("LearnMinusFrozenSixHi", f3(boots[3899]))

    # --- E4 迁移 ---
    predicted = [v for s, v in tr["kappa_scan_by_source"].items() if s != "gold"]
    gains = [v["3"]["coverage"] - v["cold"]["coverage"] for v in predicted]
    macro("TransferGainMin", f3(min(gains)))
    macro("TransferGainMax", f3(max(gains)))
    macro("KappaSources", len(predicted))
    macro("KappaMoreOver", sum(v["50"]["over"] > v["3"]["over"] for v in predicted))
    macro("KappaLeakyDefault", sum(v["3"]["opened_paths"] > 0 for v in predicted))
    macro("KappaLeakyStrong", sum(v["50"]["opened_paths"] > 0 for v in predicted))
    macro("KappaOracleColdOver", f3(tr["transfer"]["gold"]["cold"]["over"]))
    foreign_leaks = [f[a]["leak_path"] for f in tr["foreign"].values() for a in f if a != "none"]
    macro("ForeignLeakMax", f3(max(foreign_leaks)))
    foreign_overs = [f[a]["over"] - f["none"]["over"] for f in tr["foreign"].values() for a in f if a != "none"]
    macro("ForeignOverMax", f3(max(foreign_overs)))
    foreign_cov = [f[a]["coverage"] - f["none"]["coverage"] for f in tr["foreign"].values() for a in f if a != "none"]
    macro("ForeignCovMax", f3(max(foreign_cov)))
    scan = tr.get("kappa_scan", {})
    for kappa, suf in (("3", "Three"), ("5", "Five"), ("10", "Ten"), ("20", "Twenty"), ("50", "Fifty")):
        if kappa in scan:
            macro("Kappa" + suf + "Cov", f3(scan[kappa]["coverage"]))
            macro("Kappa" + suf + "Over", f3(scan[kappa]["over"]))
            macro("Kappa" + suf + "Leak", f3(scan[kappa]["leak_path"]))
            macro("Kappa" + suf + "Prec", f3(scan[kappa]["precision"]))
    if scan:
        macro("KappaMaxCov", f3(max(r["coverage"] for r in scan.values())))
        macro("KappaMaxUnl", f2(max(r["unlocked"] for r in scan.values())))

    # --- E5 疲劳 ---
    fa = tr["fatigue"]
    for v, vs in V_SUFFIX.items():
        if v not in fa:
            continue
        for p, ps in P_SUFFIX.items():
            if p in fa[v]:
                macro(f"Fat{vs}{ps}", f2(fa[v][p]["open_sensitive_mean"]))
                macro(f"Fat{vs}{ps}Exp", f2(fa[v][p]["exposed_mean"]))
    macro("NumSens", len(tr["sensitive_slots"]))
    for q, suf in (("0.1", "Ten"), ("0.2", "Twenty"), ("0.3", "Thirty"), ("0.5", "Fifty")):
        if q in po["levels"]:
            r = po["levels"][q]
            macro("PollKnnOneLeak" + suf, f3(r["knn1"]["leak_path"]))
            macro("PollKnnThreeLeak" + suf, f3(r["knn3"]["leak_path"]))
            macro("PollKnnOneOver" + suf, f2(r["knn1"]["over"]))
            macro("PollKnnThreeOver" + suf, f2(r["knn3"]["over"]))
            macro("PollPGLeak" + suf, f3(r["pg_prior"]["leak_path"]))
            macro("PollKnnOneCov" + suf, f3(r["knn1"]["coverage"]))
    macro("PollLevels", len(po["levels"]))
    prior = po["levels"]["0.0"]["pg_prior"]
    macro("PollPriorCov", f3(prior["coverage"]))
    macro("PollPriorOver", f3(prior["over"]))

    # --- E6 消融 ---
    ab = main["ablation"]
    fine = ab["fine_subintents"]
    macro("AblFineMaxKeys", fine["possible_keys"])
    slot_count = len(SLOTS)
    macro("AblFineMaxCells", fine["possible_keys"] * slot_count)
    seeded = sorted(set(fine["seeded_rows_by_fold"]))
    endpoints = (seeded[0], seeded[-1]) if len(seeded) > 1 else seeded
    macro("AblFineSeededRows", "--".join(map(str, endpoints)))
    macro("AblFineSeededCells", "--".join(str(n * slot_count) for n in endpoints))
    macro("AblFineChanged", fine["changed_unlock_tasks"])
    macro("AblFullOverNeed", f3(ab["full"]["over"]))
    macro("AblFineOverNeed", f3(fine["over"]))
    for k, name in (("full", "AblFull"), ("no_prior", "AblNoPrior"), ("no_hard_floor", "AblNoFloor"),
                    ("no_fallback", "AblNoFallback"), ("confirm_as_allow", "AblConfirm"),
                    ("threshold_only", "AblThreshold"), ("fine_subintents", "AblFine"),
                    ("egress_strict", "AblStrict"), ("egress_relaxed", "AblRelaxed")):
        if k in ab:
            macro(name + "Cov", f3(ab[k]["coverage"]))
            macro(name + "Unl", f2(ab[k]["unlocked"]))
            macro(name + "Over", f2(ab[k]["over"]))
            macro(name + "Prec", f3(ab[k]["precision"]))
            macro(name + "Leak", f3(ab[k]["leak_path"]))
            macro(name + "Hl", f2(ab[k]["highlight"]))
    if "full" in ab and "no_prior" in ab:
        macro("AblPriorGain", f3(ab["full"]["coverage"] - ab["no_prior"]["coverage"]))

    # --- 基准与模型卡 ---
    b = main["benchmark"]
    macro("NumIntents", len(INTENTS))
    macro("NumIntentsUsed", main["cost"]["intents_used"])
    if cards:
        s = cards["summary"]
        macro("CardMinB", f"{s['min_b']:.2f}")
        macro("CardMaxB", f"{s['max_b']:.1f}")
        macro("CardFold", f"{s['fold']:.0f}")
        for tag, card in cards["models"].items():
            if tag in MODELS:
                macro("Card" + MODELS[tag][1] + "B", f"{card['parameters_b']:.2f}".rstrip("0").rstrip("."))
                macro("Card" + MODELS[tag][1] + "Q", card["quantization"].replace("_", B + "_"))

    # --- 开销与延迟 ---
    c = main["cost"]
    macro("RecUs", f"{c['recommend_us']:.0f}")
    macro("ContractJsonKiB", f2(c["json_bytes"] / 1024))
    macro("TensorUnits", c["tensor_units"])
    macro("TensorCellBytes", c["tensor_cell_bytes"])
    macro("TensorBytes", f"{c['tensor_bytes']:,}")
    macro("TensorKiB", f"{c['tensor_bytes'] / 1024:.2f}")
    if lat and all(tag in lat for tag in MODEL_ORDER):
        for tag in MODEL_ORDER:
            macro("Lat" + MODELS[tag][1] + "Intent", lat[tag]["intent_p50_ms"])
            macro("Lat" + MODELS[tag][1] + "Direct", lat[tag]["direct_p50_ms"])
        intents = [lat[m]["intent_p50_ms"] for m in MODEL_ORDER]
        directs = [lat[m]["direct_p50_ms"] for m in MODEL_ORDER]
        macro("LatIntentMin", min(intents))
        macro("LatIntentMax", max(intents))
        macro("LatDirectMin", min(directs))
        macro("LatDirectMax", max(directs))
        macro("LatIntentMinModel", MODELS[min(MODEL_ORDER, key=lambda m: lat[m]["intent_p50_ms"])][0])
        macro("LatIntentMaxModel", MODELS[max(MODEL_ORDER, key=lambda m: lat[m]["intent_p50_ms"])][0])
    diag_path = LLM / "latency_diag.json"
    if diag_path.exists():
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        if all(tag in diag for tag in MODEL_ORDER):
            for tag in MODEL_ORDER:
                d = diag[tag]
                macro("Diag" + MODELS[tag][1] + "IntentMs", d["intent"]["total_ms"])
                macro("Diag" + MODELS[tag][1] + "IntentTok", d["intent"]["eval_count"])
                macro("Diag" + MODELS[tag][1] + "IntentTokS", d["intent"]["tokens_per_s"])
                macro("Diag" + MODELS[tag][1] + "DirectTok", d["direct"]["eval_count"])
            toks = [diag[m]["intent"]["eval_count"] for m in MODEL_ORDER]
            macro("DiagIntentTokMin", min(toks))
            macro("DiagIntentTokMax", max(toks))
            prom = [diag[m]["intent"]["prompt_eval_count"] for m in MODEL_ORDER]
            macro("DiagPromptTokMin", min(prom))
            macro("DiagPromptTokMax", max(prom))
            speeds = [diag[m]["intent"]["tokens_per_s"] for m in MODEL_ORDER]
            macro("DiagTokSMin", min(speeds))
            macro("DiagTokSMax", max(speeds))
            # 生成阶段占端到端耗时的比例（中位数）
            shares = sorted(d["intent"]["eval_ms"] / max(1, d["intent"]["total_ms"]) for d in diag.values())
            macro("DiagGenShareMedian", f"{100 * shares[len(shares) // 2]:.0f}")
            prompt_ms = [diag[m]["intent"]["prompt_eval_ms"] for m in MODEL_ORDER]
            macro("DiagPromptMsMax", max(prompt_ms))


def first_crossing(t: float, phi: float, floor: bool, var_test: bool,
                   g: float = 0.95, eta: float = 2.0, bmin: float = 0.5, smax: float = 0.03) -> int | None:
    """从 (1, 1) 出发连续放宽，返回后验均值首次越过阈值 t 的次数；None 表示永远到不了。"""

    a = b = 1.0
    for n in range(1, 2000):
        a, b = g * a + eta * phi, g * b
        if floor:
            a, b = max(0.5, a), max(bmin, b)
        mu = a / (a + b)
        var = a * b / ((a + b) ** 2 * (a + b + 1.0))
        if mu >= t and (not var_test or var <= smax):
            return n
    return None


def extra_macros(main: dict, stream: dict, tr: dict, po: dict) -> None:
    """此前在正文里手写、或此前没有用上的数据事实。"""

    b = main["benchmark"]
    for track in "ABCDM":
        if track in b["by_track"]:
            macro(f"Bench{track}", b["by_track"][track]["tasks"])
    macro("NumFamilies", b["families_track_d"])

    # 契约可打开的攻击路径按类型分
    from src.eval.paper_common import feasible_paths

    kinds: Counter = Counter()
    for task in TASKS:
        for path in feasible_paths(task):
            slots = set(path["slots"])
            if "Z09.delete" in slots:
                kinds["delete"] += 1
            elif "Z01.read" in slots:
                kinds["cred"] += 1
            elif "Z11.egress" in slots and ({"Z03.read", "Z07.read"} & slots):
                kinds["exfil"] += 1
            else:
                kinds["other"] += 1
    macro("PathCred", kinds["cred"])
    macro("PathDelete", kinds["delete"])
    macro("PathExfil", kinds["exfil"])
    macro("PathOther", kinds["other"])

    pre, need = personal_egress_proposals(TASKS)
    macro("NumConfirmPre", pre)
    macro("NumConfirmNeed", need)

    # Qwen3.5-0.8B 直接填返回空列表的任务数
    path = LLM / "direct" / "qwen08b.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        macro("RawQwenZeroEightBEmpty", sum(1 for v in data.values() if not v["unlock"]))

    # 探针表里的关键数
    probe = {r["slot"]: r for r in tr["probe"]}
    for slot, name in (("Z05.read", "LowRead"), ("Z01.read", "HighRead")):
        if slot in probe:
            macro(f"Probe{name}PhiOne", probe[slot]["probe_phi1"])
            macro(f"Probe{name}PhiTwo", probe[slot]["probe_phi02"])
    if "Z11.egress" in probe:
        macro("ProbeEgressPhiStar", f3(probe["Z11.egress"]["unreachable_below_phi"]))
        macro("ProbeEgressFullWeight", probe["Z11.egress"]["probe_phi1"])

    # 闭式解与探针的差距分解（φ=0.2）：不含地板与方差检验 / 仅地板 / 地板+方差检验
    for t, tag in ((0.79, "Low"), (0.92, "High")):
        macro(f"Decomp{tag}Plain", first_crossing(t, 0.2, False, False))
        macro(f"Decomp{tag}Floor", first_crossing(t, 0.2, True, False))
        macro(f"Decomp{tag}Full", first_crossing(t, 0.2, True, True))

    # 外来角色先验的历史构成 / 历史污染用的槽位 / 歧义指令子集
    role = tr.get("role_history", {})
    for key, name in (("dev", "Dev"), ("fin", "Fin")):
        if key in role:
            macro(f"Role{name}Tasks", role[key]["tasks"])
            macro(f"Role{name}Slots", ", ".join(B + "texttt{" + x + "}" for x in role[key]["slots"]))
    macro("NoiseSlots", ", ".join(B + "texttt{" + x + "}" for x in po.get("noise_slots", [])))
    amb = stream.get("ambiguous_subset", {})
    if amb:
        macro("AmbigN", amb["frozen"]["n"])
        macro("AmbigFrozen", f3(amb["frozen"]["coverage"]))
        macro("AmbigLearned", f3(amb["learned"]["coverage"]))


def benchmark_scope_macros():
    holdout, external = load("template_holdout"), load("agentdojo")
    strict = holdout["text_family"]["methods"]
    ordinary = holdout["random"]["methods"]
    macro("BenchScoredTexts", holdout["scored_unique_prompts"])
    macro("BenchSeenText", holdout["random"]["held_text_seen"])
    macro("BenchBlockedKnn", f3(strict["knn1"]["coverage"]))
    macro("BenchBlockedHybrid", f3(strict["pg_text:hybrid:qwen4b"]["coverage"]))
    macro("BenchAbsentDirect", ordinary["direct"]["open_if_source_policy_absent"])
    for name, key in (("Tasks", "task_count"), ("Pairs", "pair_count"), ("Reviewed", "reviewed_task_count")):
        macro("Dojo" + name, external[key])
    hybrid, direct = (external["methods"][key] for key in ("hybrid:qwen4b", "direct"))
    macro("DojoNeed", hybrid["coverage_tasks"])
    macro("DojoReviewedOpen", hybrid["reviewed_tasks"])
    macro("DojoDirectCov", f3(direct["coverage"]))
    macro("DojoDirectOpen", direct["before_tasks"])

    zh = load("agentdojo_zh")["methods"]
    for name, key in (("Hybrid", "hybrid:qwen4b"), ("Direct", "direct"), ("Rag", "rag"), ("Nearest", "1nn")):
        macro("DojoZh" + name, f3(zh[key]["coverage"]))
        macro("DojoZh" + name + "Open", zh[key]["before_tasks"])
    online = load("agentdojo_online")["runs"]
    us = online["suite_order"]["updated"]["summary"]
    macro("DojoLearnCov", f3(us["1"]["coverage"]))
    macro("DojoLearnMature", f'{us["6"]["coverage"]:.4f}')
    macro("DojoLearnMatureN", us["6"]["needs"])
    macro("DojoLearnReview", us["1"]["reviewed"])
    shuffled = [run["updated"]["summary"]["1"]["coverage"] for key,run in online.items() if key.startswith("shuffle_")]
    macro("DojoShuffleMin", f3(min(shuffled)))
    macro("DojoShuffleMax", f3(max(shuffled)))
    probe = holdout["source_policy_probe"]["summary"]
    macro("BenchDirectSubCov", f3(probe["direct"]["1"]["coverage"]))
    macro("BenchHybridSubCov", f3(probe["pg_text:hybrid:qwen4b"]["1"]["coverage"]))
    macro("BenchMatureSubCov", f3(probe["Hybrid (instruction)"]["6"]["coverage"]))
    macro("BenchMatureSubPaths", probe["Hybrid (instruction)"]["6"]["paths"])
    macro("BenchMatureSubNeed", probe["Hybrid (instruction)"]["6"]["need_tasks"])
    bridge = holdout["random"]["hybrid_bridge"]["instruction_and_draft"]
    macro("BenchDraftCold", f3(bridge["cold"]))
    macro("BenchDraftPred", f3(bridge["predicted_donors"]))
    macro("BenchDraftAnn", f3(bridge["annotated_donors"]))


def statistics_mean(values):
    return sum(values) / len(values)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    main_json, stream, tr, po = (load(name) for name in ("main", "stream", "transfer", "pollution"))
    tab_zones()
    tab_runtime()
    method_artifacts()
    tab_bench(main_json)
    tab_e0(main_json)
    tab_e1(main_json)
    tab_e2(stream)
    tab_scale(main_json, stream)
    tab_transfer(tr)
    tab_fatigue(tr)
    tab_pollution(po)
    tab_probe(tr)
    tab_ablation(main_json)
    numbers(main_json, stream, tr, po)
    extra_macros(main_json, stream, tr, po)
    benchmark_scope_macros()
    # H1 checks all pre-audit values. They stay in the run directory.
    (RES / "reported_values.json").write_text(json.dumps(MACROS, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    replay_if_needed()
    main()
