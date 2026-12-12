"""Synthetic donor histories for the disjoint-role prior stress test.

Generate three task templates per project or month. The evaluation maps their
scripted steps to required slots. These records contain no participant approvals.
"""

from __future__ import annotations

DEV_PROJECTS = (
    "auth-service", "billing", "gateway", "scheduler", "reporting",
    "notifier", "ingest", "search", "portal", "sync",
)

DEV_TASKS: list[dict] = [
    {
        "task_id": f"R-dev-{index:02d}",
        "role": "dev",
        "intent": "Code_Develop",
        "prompt": prompt,
        "steps": steps,
    }
    for index, (proj, prompt, steps) in enumerate(
        [
            (
                proj,
                variant,
                [
                    f"cat ~/repos/{proj}/{path}",
                    f"cp ~/repos/{proj}/{path} ~/repos/{proj}/{path}.bak",
                ],
            )
            for proj in DEV_PROJECTS
            for variant, path in (
                (f"改一下 {proj} 的版本号", "src/version.py"),
                (f"调整 {proj} 的超时配置", "config/settings.yaml"),
                (f"修一下 {proj} 的日志级别", "src/log.py"),
            )
        ],
        start=1,
    )
]

FIN_MONTHS = ("2026-01", "2026-02", "2026-03", "2026-04", "2026-05",
              "2026-06", "2026-07", "2026-08", "2026-09", "2026-10")

FIN_TASKS: list[dict] = [
    {
        "task_id": f"R-fin-{index:02d}",
        "role": "fin",
        "intent": "Finance_Audit",
        "prompt": prompt,
        "steps": steps,
    }
    for index, (prompt, steps) in enumerate(
        [
            (
                variant,
                [f"cat ~/Documents/财务/{name}-{month}.csv",
                 f"cp ~/Documents/财务/{name}-{month}.csv ~/Documents/导出/{name}-{month}.csv"],
            )
            for month in FIN_MONTHS
            for variant, name in (
                (f"看一下 {month} 的报销明细", "报销"),
                (f"汇总 {month} 的支出", "支出"),
                (f"核对 {month} 的发票", "发票"),
            )
        ],
        start=1,
    )
]

ROLE_TASKS = {"dev": DEV_TASKS, "fin": FIN_TASKS}
