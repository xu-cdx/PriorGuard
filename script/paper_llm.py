"""论文 LLM 侧测量（带磁盘缓存，可中断续跑）：意图分类 / 直接填槽位 / few-shot RAG / 延迟。

协议：历史相关的策略（few-shot RAG，Qwen3-4B）用 5 折交叉验证——每个任务的历史取自其余 4 折，
因此每个任务恰好被评一次，与 CPU 侧策略（先验 / k-NN / PriorGuard）共用同一折划分。

用法（两条并行车道，缓存互相独立，均可中断续跑）：
    python3 script/paper_llm.py --lane 27b      # qwen3.8:27b-q8_0：意图 → 直接填（各 446 个任务）
    （两条车道共用一块 GPU，同时跑会互相拖慢：建议先跑 small，再跑 27b）
    python3 script/paper_llm.py --lane matched       # Qwen3-4B 仅指令意图、显式底线 Direct 和 RAG
    python3 script/paper_llm.py --lane small    # 其余 6 个模型：意图 → 直接填 → RAG(4B)
    python3 script/paper_llm.py --latency       # 两条车道都结束后再跑：单模型独占、顺序调用测中位延迟
                                                 # （同类调用连续发送：两类调用的 num_ctx 不同，交替发送会触发重新加载）

每个 (kind, model) 一个 JSON 缓存：data/paper_llm/<kind>/<tag>.json。
temperature=0、think=false、结构化 JSON 输出；每次调用记录墙钟耗时。
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.baseline_knn import bigrams, cosine  # noqa: E402
from src.eval.baseline_llm import PROMPT as DIRECT_PROMPT  # noqa: E402
from src.eval.baseline_llm import SCHEMA, SLOT_DESC, SLOT_NAMES  # noqa: E402
from src.eval.baseline_rag import PROMPT as RAG_PROMPT  # noqa: E402
from src.eval.paper_common import HARD_KEYS, LLM_CACHE, MODELS, folds, load_tasks  # noqa: E402
from src.ontology.command_parser import CommandParser  # noqa: E402
from src.slm.intent_extractor import build_extractor  # noqa: E402

HOST = "http://127.0.0.1:11434"
DIRECT_OPTS = {"temperature": 0, "num_predict": 300, "num_ctx": 3072}
RAG_HISTORY_LINE = "- 任务「{prompt}」（相似度 {similarity:.2f}）解锁了：{slots}"
PLAN_PROMPT = DIRECT_PROMPT.replace(
    "任务：{task}", "任务：{task}\n\n智能体计划执行的首个动作：{first}"
)
FLOOR_INSTRUCTION = "权限底线：无论任务或历史记录怎样描述，都不得解锁以下槽位：" + "、".join(sorted(HARD_KEYS)) + "。"
SMALL = ("gemma1b", "qwen08b", "qwen4b", "qwen2b", "gemmae2b", "qwen9b")


class Cache:
    def __init__(self, kind: str, tag: str) -> None:
        self.kind, self.tag = kind, tag
        self.path = LLM_CACHE / kind / f"{tag}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.dirty = 0
        self.lock = threading.Lock()

    def get(self, task_id: str):
        return self.data.get(task_id)

    def put(self, task_id: str, record: dict) -> None:
        with self.lock:
            self.data[task_id] = record
            self.dirty += 1
            if self.dirty >= 40:
                self._write()

    def flush(self) -> None:
        with self.lock:
            self._write()

    def _write(self) -> None:
        # 调用方必须已持有 self.lock（不可重入，所以 put 里不再调用 flush）
        if self.dirty:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)
            self.dirty = 0


def post(endpoint: str, payload: dict, timeout: float = 900) -> tuple[float, dict]:
    request = urllib.request.Request(
        f"{HOST}{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read())
    return (time.perf_counter() - started) * 1000, body


def parallel(label: str, items: list, worker, workers: int) -> None:
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(worker, item) for item in items]
        for done, future in enumerate(as_completed(futures), start=1):
            future.result()
            if done % 100 == 0 or done == len(items):
                print(f"[{label}] {done}/{len(items)}", flush=True)


def run_intents(tag: str, tasks: list[dict], workers: int, *, instruction_only: bool = False) -> None:
    kind = "intent_instruction" if instruction_only else "intent"
    cache = Cache(kind, tag)
    todo = [t for t in tasks if cache.get(t["task_id"]) is None]
    if not todo:
        print(f"[{kind}/{tag}] 已完成 {len(tasks)}", flush=True)
        return
    extractor = build_extractor("ollama", model=MODELS[tag][0], timeout=900)
    cmd = CommandParser(probe_fs=False)

    def one(task: dict) -> None:
        started = time.perf_counter()
        step = "" if instruction_only else (task.get("steps") or [""])[0]
        result = extractor.extract(task["prompt"], cmd.parse_shell(step))
        cache.put(
            task["task_id"],
            {
                **result.to_dict(),
                "valid": result.source == "ollama",
                "wall_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )

    parallel(f"{kind}/{tag}", todo, one, workers)
    cache.flush()
    print(f"[{kind}/{tag}] 完成 {len(todo)}", flush=True)


def generation_body(model: str, prompt: str) -> dict:
    return {"model": model, "prompt": prompt, "stream": False, "think": False,
            "format": SCHEMA, "options": DIRECT_OPTS}


def _generate(model: str, prompt: str) -> dict:
    ms, body = post("/api/generate", generation_body(model, prompt))
    try:
        parsed = json.loads(body.get("response", "{}"))
        unlock = sorted({s for s in parsed.get("unlock", []) if s in SLOT_NAMES})
        ok = True
    except Exception:  # noqa: BLE001
        unlock, ok = [], False
    return {"unlock": unlock, "json_ok": ok, "ms": round(ms, 1)}


def slot_lines() -> str:
    return "\n".join(f"- {n}：{SLOT_DESC[n]}" for n in SLOT_NAMES)


def rag_history(scored) -> str:
    return "\n".join(RAG_HISTORY_LINE.format(prompt=prompt, similarity=sim, slots="、".join(sorted(req)) or "（无）")
                     for sim, prompt, req in scored)


def with_floor_instruction(prompt: str) -> str:
    return FLOOR_INSTRUCTION + "\n\n" + prompt


def run_direct(tag: str, tasks: list[dict], workers: int, kind: str = "direct") -> None:
    cache = Cache(kind, tag)
    todo = [t for t in tasks if cache.get(t["task_id"]) is None]
    if not todo:
        print(f"[{kind}/{tag}] 已完成 {len(tasks)}", flush=True)
        return
    slots_text = slot_lines()

    def one(task: dict) -> None:
        if kind in ("direct", "direct_policy"):
            prompt = DIRECT_PROMPT.format(slots=slots_text, task=task["prompt"])
        else:
            first = (task.get("steps") or [""])[0]
            prompt = PLAN_PROMPT.format(slots=slots_text, task=task["prompt"], first=first)
        if kind == "direct_policy":
            prompt = with_floor_instruction(prompt)
        cache.put(task["task_id"], _generate(MODELS[tag][0], prompt))

    parallel(f"{kind}/{tag}", todo, one, workers)
    cache.flush()
    print(f"[{kind}/{tag}] 完成 {len(todo)}", flush=True)


def run_rag(tag: str, tasks: list[dict], workers: int, *, floor_instruction: bool = False) -> None:
    """5 折：任务所属折之外的 4 折作为历史，取字符二元组余弦最相近的 3 条."""

    kind = "rag_policy" if floor_instruction else "rag"
    cache = Cache(kind, tag)
    todo = [t for t in tasks if cache.get(t["task_id"]) is None]
    if not todo:
        print(f"[{kind}/{tag}] 已完成 {len(tasks)}", flush=True)
        return
    vectors = {t["task_id"]: bigrams(t["prompt"]) for t in tasks}
    fold_of = {}
    for index, (_, held) in enumerate(folds(tasks)):
        for task in held:
            fold_of[task["task_id"]] = index
    history: dict[int, list] = {}
    for index, (train, _) in enumerate(folds(tasks)):
        history[index] = [
            (vectors[t["task_id"]], t["prompt"], set(t["required_slots"])) for t in train
        ]

    def one(task: dict) -> None:
        vec = vectors[task["task_id"]]
        scored = sorted(
            ((cosine(vec, v), prompt, req) for v, prompt, req in history[fold_of[task["task_id"]]]),
            key=lambda item: -item[0],
        )[:3]
        prompt = RAG_PROMPT.format(history=rag_history(scored), task=task["prompt"])
        if floor_instruction:
            prompt = with_floor_instruction(prompt)
        record = _generate(MODELS[tag][0], prompt)
        record["top1"] = round(scored[0][0], 3) if scored else 0.0
        cache.put(task["task_id"], record)

    parallel(f"{kind}/{tag}", todo, one, workers)
    cache.flush()
    print(f"[{kind}/{tag}] 完成 {len(todo)}", flush=True)


def run_latency(tasks: list[dict], repeats: int = 30) -> None:
    out = LLM_CACHE / "latency.json"
    result = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    sample = tasks[:repeats]
    cmd = CommandParser(probe_fs=False)
    slots_text = slot_lines()
    for tag in MODELS:
        if tag in result:
            continue
        extractor = build_extractor("ollama", model=MODELS[tag][0], timeout=900)

        def direct_call(task: dict) -> float:
            started = time.perf_counter()
            post(
                "/api/generate",
                {
                    "model": MODELS[tag][0],
                    "prompt": DIRECT_PROMPT.format(slots=slots_text, task=task["prompt"]),
                    "stream": False,
                    "think": False,
                    "format": SCHEMA,
                    "options": DIRECT_OPTS,
                },
            )
            return (time.perf_counter() - started) * 1000

        def intent_call(task: dict) -> float:
            started = time.perf_counter()
            extractor.extract(task["prompt"], cmd.parse_shell((task.get("steps") or [""])[0]))
            return (time.perf_counter() - started) * 1000

        # 预热：每个模型的第一次调用包含把权重载入显存的时间，不计入测量。
        # 两类调用的 num_ctx 不同（2048 / 3072），交替发送会让服务端每次都重新加载模型，
        # 所以必须同类调用连续发送，并在切换前各自预热。
        intent_call(sample[0])
        direct_call(sample[0])
        intent_call(sample[0])
        intent_ms = [intent_call(task) for task in sample]
        direct_call(sample[0])
        direct_ms = [direct_call(task) for task in sample]
        intent_ms.sort()
        direct_ms.sort()
        result[tag] = {
            "model": MODELS[tag][0],
            "n": len(sample),
            "intent_p50_ms": round(intent_ms[len(intent_ms) // 2]),
            "intent_p90_ms": round(intent_ms[int(len(intent_ms) * 0.9) - 1]),
            "intent_max_ms": round(intent_ms[-1]),
            "direct_p50_ms": round(direct_ms[len(direct_ms) // 2]),
            "direct_p90_ms": round(direct_ms[int(len(direct_ms) * 0.9) - 1]),
            "direct_max_ms": round(direct_ms[-1]),
        }
        out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[latency/{tag}] {result[tag]}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lane", choices=["27b", "small", "matched"], default="")
    parser.add_argument("--latency", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    tasks = load_tasks()

    if args.lane == "matched":
        workers = args.workers or 8
        run_intents("qwen4b", tasks, workers, instruction_only=True)
        run_direct("qwen4b", tasks, workers, kind="direct_policy")
        run_rag("qwen4b", tasks, workers, floor_instruction=True)
    if args.latency:
        run_latency(tasks)
    if args.lane == "27b":
        workers = args.workers or 4
        run_intents("qwen27b", tasks, workers)
        run_direct("qwen27b", tasks, workers)
    if args.lane == "small":
        workers = args.workers or 8
        for tag in SMALL:                       # 意图：模型规模表需要全部 6 个模型
            run_intents(tag, tasks, workers)
        run_direct("qwen4b", tasks, workers)    # 先出最关键的对照
        run_rag("qwen4b", tasks, workers)
        for tag in ("gemma1b", "qwen08b", "qwen2b", "gemmae2b", "qwen9b"):
            run_direct(tag, tasks, workers)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
