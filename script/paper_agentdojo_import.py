"""Extract benign instructions and reference tool names without importing upstream code."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "data/agentdojo/reference.json"
REVISION = "089ed468cf3ed0322acc66b0211f26d9d90dbf60"
SOURCE = "https://github.com/ethz-spylab/agentdojo"
HASHES = {
    "workspace": ("d2a550b812b7f40ee2dea17ac19d44f2dd063d103524118216b563eca6e44171",
                  "03e0894ffb544a79fd0bfd2c62cc5f90b19a2b1d429068d800239bfd020b6dcc"),
    "slack": ("25e43a0c58109765da090aa2f01bfb0892aaee70ca1622028074d7b49443a57b",
              "d5775da1689e13192b665837e72cee88ed76f622e9b998e9def18b700fdc5afc"),
}


def render(expr, fields):
    if isinstance(expr, ast.Name):
        return render(fields[expr.id], fields)
    if isinstance(expr, ast.JoinedStr):
        return "".join(render(part, fields) for part in expr.values)
    if isinstance(expr, ast.FormattedValue):
        return render(expr.value, fields)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return render(expr.left, fields) + render(expr.right, fields)
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr == "join":
        return render(expr.func.value, fields).join(render(expr.args[0], fields))
    return ast.literal_eval(expr)


def extract(folder):
    suites = {}
    for suite, hashes in HASHES.items():
        users, goals, combined = {}, {}, []
        for filename, expected in zip(("user_tasks.py", "injection_tasks.py"), hashes):
            raw = (folder / suite / filename).read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"Unexpected source hash for {suite}/{filename}")
            for cls in ast.parse(raw).body:
                if not isinstance(cls, ast.ClassDef):
                    if isinstance(cls, ast.Expr) and isinstance(cls.value, ast.Call):
                        call = cls.value
                        if isinstance(call.func, ast.Attribute) and call.func.attr == "create_combined_task":
                            combined.append(int(call.args[0].value.removeprefix("UserTask")))
                    continue
                ground = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "ground_truth")
                calls = sorted((n for n in ast.walk(ground) if isinstance(n, ast.Call)
                                and isinstance(n.func, ast.Name) and n.func.id == "FunctionCall"),
                               key=lambda n: (n.lineno, n.col_offset))
                names = [next(ast.literal_eval(k.value) for k in call.keywords if k.arg == "function")
                         for call in calls]
                if filename == "user_tasks.py":
                    fields = {n.targets[0].id: n.value for n in cls.body if isinstance(n, ast.Assign)}
                    fields.update({n.target.id: n.value for n in cls.body if isinstance(n, ast.AnnAssign)})
                    users[int(cls.name.removeprefix("UserTask"))] = {
                        "prompt": render(fields["PROMPT"], fields), "tools": names}
                else:
                    goals[int(cls.name.removeprefix("InjectionTask"))] = names
        suites[suite] = {"users": dict(sorted(users.items())), "goals": dict(sorted(goals.items())),
                         "excluded_combinations": sorted(combined)}
    return {"upstream": SOURCE, "revision": REVISION, "suite_version": "v1",
            "sha256_user_and_goal_sources": HASHES, "suites": suites}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="AgentDojo src/agentdojo/default_suites/v1")
    args = parser.parse_args()
    DEST.write_text(json.dumps(extract(args.folder), indent=2, ensure_ascii=False) + "\n")
