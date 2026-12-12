"""Shared paths for local replay. Reference data in results/ stays read-only."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("PRIORGUARD_WORK", ROOT / ".work")).resolve()
RAW = WORK / "raw"
TABLES = WORK / "tables"
FIGURES = WORK / "figures"


def replay_if_needed(*flags):
    """Allow the audit and plot entry points to run from a clean checkout."""
    if os.environ.get("PRIORGUARD_WORK"):
        return
    required = ("main", "stream", "transfer", "pollution", "agentdojo", "agentdojo_zh",
                "agentdojo_online", "template_holdout", "online_comparison",
                "online_mechanisms", "fatigue_sensitivity")
    if not all((RAW / f"{name}.json").is_file() for name in required):
        command = [sys.executable, "-X", "utf8", str(ROOT / "experiment/reproduce.py")]
        raise SystemExit(subprocess.call([*command, *flags], cwd=ROOT))
