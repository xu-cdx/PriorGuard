"""Replay the cached PriorGuard experiments, audit them, and compare the release tables."""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results" / "paper"
STEPS = [
    "paper_eval", "paper_eval_template_holdout", "paper_eval_agentdojo",
    "paper_eval_agentdojo --language zh", "paper_agentdojo_stream",
    "paper_eval_stream", "paper_eval_online", "paper_eval_transfer",
    "paper_eval_pollution", "paper_eval_fatigue_sensitivity", "paper_eval_mechanisms",
    "paper_tables", "paper_audit",
]


def read_table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    # Rule latency is timed locally. The Hybrid estimate includes that same measurement.
    if path.name == "table_04_intent.csv":
        index = rows[0].index("latency_ms")
        for row in rows[1:]:
            if row[0] in {"Rule", "Hybrid"}:
                if not float(row[index]) > 0:
                    raise ValueError(f"Invalid timing for {row[0]}")
                row[index] = "<measured locally>"
    return rows


def compare_tables(directory):
    reference = {p.name for p in REFERENCE.glob("table_*.csv")}
    found = {p.name for p in directory.glob("table_*.csv")}
    if len(reference) != 19 or reference != found:
        raise ValueError(f"Expected 19 tables. Reference: {len(reference)}, replay: {len(found)}, "
                         f"mismatched files: {sorted(reference ^ found)}")
    for name in sorted(reference):
        original, replay = read_table(REFERENCE / name), read_table(directory / name)
        if original != replay:
            line = next((i for i, (a, b) in enumerate(zip(original, replay), 1) if a != b),
                        min(len(original), len(replay)) + 1)
            raise ValueError(f"Replayed values differ in {name}, row {line}")
    print(f"Matched {len(reference)} table files, excluding local Rule and Hybrid timings.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="save tables and audit reports in a new directory")
    parser.add_argument("--figures", action="store_true", help="render five PDFs with Matplotlib")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("--output must name a new directory")
    if args.figures:
        import importlib.util
        if not importlib.util.find_spec("matplotlib"):
            parser.error("--figures requires Matplotlib")
    with tempfile.TemporaryDirectory(prefix="priorguard-") as tmp:
        work = Path(tmp)
        env = dict(os.environ, PRIORGUARD_WORK=tmp, PYTHONUTF8="1",
                   PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
        env.pop("PYTHONPATH", None)
        for step in STEPS + (["paper_figs"] if args.figures else []):
            name, *flags = step.split()
            print(f"Running {step}", flush=True)
            command = [sys.executable, "-X", "utf8", f"script/{name}.py", *flags]
            result = subprocess.run(command, env=env, cwd=ROOT, stdout=subprocess.PIPE,
                                    encoding="utf-8")
            if result.returncode:
                print(result.stdout, file=sys.stderr)
                raise SystemExit(f"{name} failed with exit code {result.returncode}")
        audit = json.loads((work / "raw/audit.json").read_text(encoding="utf-8"))
        checks = audit["checks"]
        counts = Counter(c["status"] for c in checks)
        if (len({c["id"] for c in checks}) != 87 or counts != {"PASS": 81, "INFO": 6}
                or audit["meta"]["failed"]):
            raise SystemExit(f"Unexpected audit results: {counts}")
        print(f'Audit: {counts["PASS"]} passed, {counts["INFO"]} informational, 0 failed.')
        compare_tables(work / "tables")
        if args.output:
            args.output.mkdir(parents=True)
            shutil.copytree(work / "tables", args.output / "tables")
            for name in ("audit.json", "data_audit.md"):
                shutil.copyfile(work / "raw" / name, args.output / name)
        if args.figures:
            figures = (args.output or ROOT) / "figures"
            shutil.copytree(work / "figures", figures, dirs_exist_ok=True)
            print(f"Figures saved in {figures}")


if __name__ == "__main__":
    main()
