#!/usr/bin/env python3
"""Draw all five figures from a fresh replay or locally computed evaluation records."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.eval.paper_common import MODELS, MODEL_ORDER  # noqa: E402

from run_paths import RAW as RES, FIGURES as FIGS, replay_if_needed

C_PG, C_RAW, C_RET, C_GREY, C_WARN = "#1f77b4", "#c0392b", "#2ca02c", "#7f7f7f", "#e67e22"
C_PG_LIGHT, C_RET_LIGHT = "#8ec0e8", "#98c998"
MODEL_LABEL = {tag: re.sub(r"^([A-Za-z]+)", r"\1\n", MODELS[tag][1]) for tag in MODEL_ORDER}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42, "axes.spines.top": False,
    "axes.spines.right": False,
})


def load(name: str) -> dict:
    path = RES / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, name: str) -> None:
    fig.savefig(FIGS / f"{name}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_arch() -> None:
    """架构图：三个面板，箭头都走方框之间的空隙，不穿过任何方框."""

    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.1)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#f2f4f7", ec="#333333", bold=False, fs=7.0):
        ax.add_patch(mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=fc, edgecolor=ec, linewidth=0.8, zorder=2,
        ))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", linespacing=1.25, zorder=3)

    def arrow(x1, y1, x2, y2, color="#333333", ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=0.8, linestyle=ls,
                                    shrinkA=0, shrinkB=0))

    def elbow(points, color="#333333", ls="-"):
        xs, ys = zip(*points)
        ax.plot(xs[:-1] + (xs[-1],), ys, color=color, lw=0.8, ls=ls, zorder=1, solid_capstyle="butt")
        arrow(xs[-2], ys[-2], xs[-1], ys[-1], color=color, ls=ls)

    for x, title in ((0.05, "(a) intent"), (3.45, "(b) contract generation"), (6.9, "(c) review, learning, use")):
        ax.text(x, 3.95, title, fontsize=8.5, fontweight="bold", va="top")

    # (a)
    box(0.05, 2.75, 1.24, 0.75, "user instruction\n$u_t$ (trusted)", fc="#e8f0fa", fs=6.8)
    box(1.41, 2.75, 1.24, 0.75, "first draft step\n$a_1$ (untrusted)", fc="#fdf3e6", fs=6.8)
    box(0.05, 1.55, 2.6, 0.8, "Hybrid extractor\nRule, else SLM (14 classes)")
    box(0.05, 0.35, 2.6, 0.7, "intent $i$")
    arrow(0.67, 2.75, 0.67, 2.35)
    arrow(2.03, 2.75, 2.03, 2.35)
    arrow(1.35, 1.55, 1.35, 1.05)

    # (b)
    box(3.45, 2.75, 3.05, 0.75, "23 slots = 12 zones $\\times$\nadmissible operations")
    box(3.45, 1.85, 3.05, 0.6, "stage 1: hard floor $\\mathcal{H}$", fc="#fdecea")
    box(3.45, 0.9, 3.05, 0.7, "stage 2: posterior tests\n+ cold-start fallback ($u_t$, $i$)")
    box(3.45, 0.05, 3.05, 0.55, "23-bit contract + highlights", fc="#e8f6ee", bold=True)
    arrow(4.97, 2.75, 4.97, 2.45)
    arrow(4.97, 1.85, 4.97, 1.6)
    arrow(4.97, 0.9, 4.97, 0.6)
    arrow(2.65, 0.7, 3.45, 1.15)          # intent indexes the tensor

    # (c)：下排是审阅，上面左边是执行，右边是学习；两条回路的线都走面板间的空隙
    box(6.9, 0.05, 3.0, 0.6, "one review: user edits")
    box(6.9, 1.0, 1.25, 0.95, "fixed contract\nfor all actions\n(enforcement\nassumed)", fc="#fdf3e6", fs=6.6)
    box(8.5, 1.0, 1.4, 0.95, "four-way update\ntighten / relax\n/ keep")
    box(8.5, 2.35, 1.4, 0.6, "Beta tensor\n$14\\times23$ + prior", fc="#e8f0fa")
    arrow(6.5, 0.33, 6.9, 0.33)          # contract -> review
    arrow(7.52, 0.65, 7.52, 1.0)         # review -> enforcement
    arrow(9.2, 0.65, 9.2, 1.0)           # edits -> update
    arrow(9.2, 1.95, 9.2, 2.35)          # update -> tensor
    elbow([(8.5, 2.65), (6.72, 2.65), (6.72, 1.25), (6.5, 1.25)], color=C_PG, ls="--")  # tensor -> stage 2
    ax.text(9.27, 0.82, "edits", fontsize=6.2, color="#333333", va="center")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    save(fig, "fig_arch")


# ---------------------------------------------------------------------------
def fig_e1(main: dict) -> None:
    """E1 概览：每种策略一行，左边覆盖率、右边攻击路径泄漏率."""

    t = main.get("e1_random_folds", {})
    groups = [
        ("masked direct fill", C_RAW, [(MODELS[m][1], f"direct_masked:{m}") for m in MODEL_ORDER]),
        ("retrieval reuse", C_RET, [("1-NN", "knn1"), ("3-NN", "knn3"), ("masked RAG, 4B", "rag_masked:qwen4b")]),
        ("PriorGuard", C_PG, [("Rule", "pg_text:rule"), ("Hybrid", "pg_text:hybrid:qwen4b"), ("Qwen3-4B intent", "pg_text:qwen4b")]),
        ("reference", "#555555", [("allow all but the floor", "allow_all"), ("lock all", "lock_all")]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 3.65), sharey=True)
    labels, ys = [], []
    for _, color, items in groups:
        if not items:
            continue
        first = ys[-1] + 1.6 if ys else 0
        if ys:
            for axis in axes:
                axis.axhline((ys[-1] + first) / 2, color="#aaaaaa", lw=0.45)
        for index, (label, key) in enumerate(items):
            y = first + index
            ys.append(y)
            labels.append(label)
            for axis, metric in zip(axes, ("coverage", "leak_path")):
                value = t[key][metric]
                axis.barh(y, value, height=0.66, color=color)
                inside = value > 0.8
                axis.annotate(f"{value:.2f}", (value, y), xytext=(-2 if inside else 2, 0),
                              textcoords="offset points", va="center", ha="right" if inside else "left",
                              fontsize=5.8, color="white" if inside else "#333333")
    axes[0].set_yticks(ys, labels, fontsize=6.4)
    axes[0].set_ylim(ys[-1] + 0.6, -0.6)
    for axis, title in zip(axes, ("(a) Coverage", "(b) Path leakage")):
        axis.set_title(title, fontsize=8)
        axis.set_xlim(0, 1.02)
        axis.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        axis.tick_params(axis="y", length=0, pad=3)
        axis.grid(axis="x", alpha=0.25, linewidth=0.4)
        axis.set_axisbelow(True)
    handles = [mpatches.Patch(color=color, label=name) for name, color, _ in groups]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
               fontsize=6.5, handlelength=1.3, columnspacing=1.8)
    fig.subplots_adjust(left=0.36, right=0.977, top=0.945, bottom=0.17, wspace=0.25)
    save(fig, "fig_e1")


# ---------------------------------------------------------------------------
def fig_learning() -> None:
    experiment = load("online_comparison")
    clean = experiment["clean"]
    ks = list(range(1, 7))
    styles = [
        ("frozen", "Frozen (oracle)", C_GREY, "x", "--"),
        ("oracle", "Learned (oracle)", C_PG, "s", "-"),
        ("hybrid", "Learned (Hybrid)", "#8e5a9f", "v", ":"),
        ("nn", "Online 1-NN", "#16845d", "o", "-"),
        ("rag", "Online RAG", "#ad520d", "^", "-."),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(7.25, 2.25),
                             gridspec_kw={"width_ratios": [1.15,1.15,1.15,1]})
    for axis, cohort, metric, title in zip(axes[:3], ("by_k", "fixed_exact", "by_k"),
            ("coverage", "coverage", "edits_need"),
            ("(a) All types", "(b) Fixed types", "(c) Review edits")):
        for key, label, color, marker, line in styles:
            y = [clean[key][cohort][str(k)][metric] for k in ks]
            axis.plot(ks, y, color=color, marker=marker, ls=line, ms=2.7, lw=1.05, label=label)
        axis.set_xticks(ks, ["1", "2", "3", "4", "5", "6" if cohort == "fixed_exact" else "6+"])
        axis.set_xlabel("occurrence")
        if metric == "coverage":
            axis.set_ylim(0, 1.05)
            axis.set_yticks([0, .25, .5, .75, 1], ["0", ".25", ".50", ".75", "1"])
            axis.set_ylabel("coverage")
        else:
            axis.set_ylabel("edits per task")
            axis.set_ylim(bottom=0)
        axis.set_title(title)
    ax = axes[3]
    rates = experiment["noise_means"]["0.1,0.5"]
    for offset, field, color, label in [(-.19, "open", "#74a9cf", "before"), (.19, "reviewed", "#495066", "after")]:
        ax.bar([i + offset for i in range(3)], [rates[k][field] for k in ("oracle","hybrid","nn")],
               width=.36, color=color, label=label)
    ax.set_xticks(range(3), ["PG", "Hyb.", "1-NN"], fontsize=6.5)
    ax.set_title("(d) Noisy review")
    ax.set_ylabel("open paths / 36")
    ax.set_ylim(0, max(rates[k]["open"] for k in ("oracle","hybrid","nn")) * 1.35)
    ax.legend(loc="upper left", fontsize=5.7, frameon=False, handlelength=1, borderpad=0)
    for axis in axes:
        axis.grid(axis="y", alpha=.22, linewidth=.4)
        axis.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, handlelength=1.6,
               columnspacing=1.1, fontsize=6.5)
    fig.subplots_adjust(left=.067, right=.992, top=.88, bottom=.295, wspace=.59)
    save(fig, "fig_learning")


# ---------------------------------------------------------------------------
def fig_scale(main: dict, stream: dict) -> None:
    """分别显示预测意图的覆盖率、直接填掩码前后的额外授权。"""

    t, src, learned = main.get("e1_random_folds", {}), main.get("intent_sources", {}), stream.get("model_learned", {})
    tags = [m for m in MODEL_ORDER if f"direct:{m}" in t and m in src and not src[m].get("partial")]
    if len(tags) < len(MODEL_ORDER):
        return
    x = list(range(len(tags)))
    cold = [src[m]["pg_cold"]["coverage"] for m in tags]
    k6 = [learned[m]["k6_coverage"] for m in tags]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.5, 2.5))
    w = 0.35
    a.bar([i - w / 2 for i in x], cold, w, color=C_PG_LIGHT, label="fresh tensor")
    a.bar([i + w / 2 for i in x], k6, w, color=C_PG, label=r"learned, $k\geq6$")
    a.set_ylim(0, 1.0)
    a.set_ylabel("coverage of required slots")
    a.set_title("(a) PriorGuard with predicted intent")
    b.bar([i - w / 2 for i in x], [t[f"direct:{m}"]["over_all"] for m in tags],
          w, color=C_RAW, label="before mask")
    b.bar([i + w / 2 for i in x], [t[f"direct_masked:{m}"]["over_all"] for m in tags],
          w, color=C_RET, label="after mask")
    b.set_ylabel("extra slots per task")
    b.set_title("(b) Direct fill with the same hard floor")
    for axis in (a, b):
        axis.legend(frameon=False, fontsize=6.5, loc="upper left")
        axis.grid(axis="y", alpha=0.25, linewidth=0.4)
        axis.set_axisbelow(True)
        axis.set_xlim(-0.55, len(tags) - 0.45)
        axis.set_xticks(x, [MODEL_LABEL[m] for m in tags], fontsize=6.8)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.18, wspace=0.28)
    save(fig, "fig_scale")


# ---------------------------------------------------------------------------
def fig_robust(po: dict) -> None:
    means = load("fatigue_sensitivity")["means"]
    fig, axes = plt.subplots(1, 4, figsize=(7.3, 2.65))
    sens = [("hybrid/scoped_conc/None/None/0.03", "Scoped memory", C_GREY, "x"),
            ("hybrid/tensor_conc/0.0/0.0/0.03", "FP/FN 0/0", C_PG, "o"),
            ("hybrid/tensor_conc/0.1/0.25/0.03", "0.10/0.25", "#d46d2c", "s"),
            ("hybrid/tensor_conc/0.25/0.5/0.03", "0.25/0.50", "#775494", "^")]
    for ax, field, title, ylabel in zip(axes[:2], ("coverage_pre", "exposed"),
            ("(a) Fatigue: utility", "(b) Fatigue: exposure"), ("pre-review coverage", "exposed interactions")):
        for key, label, color, marker in sens:
            data = means[key]
            ax.plot([float(p) for p in data], [v[field] for v in data.values()], color=color,
                    marker=marker, ms=3, lw=1, label=label)
        ax.set(xlabel="mis-click rate $p$", ylabel=ylabel, xticks=[.1,.3,.5,.7,.9], title=title)
    axes[0].set_ylim(.60, 1.025)
    axes[1].set_ylim(-.1, 4.1)
    axes[1].set_yticks([0,1,2,3,4])
    groups = [
        ("levels", "coverage", "(c) Held out", [
            ("knn5", "5-NN vote", C_GREY, "x"), ("risk5", "Risk-gated 5-NN", "#16845d", "s"),
            ("pg_prior", "Static prior", "#775494", "D"), ("trained_oracle", "Trained PG (O)", C_PG, "o")]),
        ("stream", "mature_coverage", "(d) E2 stream", [
            ("oracle_tensor", "PG (O)", C_PG, "o"), ("oracle_risk5", "5-NN (O)", "#16845d", "s"),
            ("hybrid_tensor", "PG (H)", "#775494", "^"), ("hybrid_risk5", "5-NN (H)", "#d46d2c", "D")])]
    for ax, (group, metric, title, styles) in zip(axes[2:], groups):
        for method, label, color, marker in styles:
            points = [row[method] for row in po[group].values()]
            ax.plot([v[metric] for v in points], [v["leak_path"] for v in points], marker=marker,
                    ms=3.2, lw=1, color=color, label=label)
            ax.plot(points[0][metric], points[0]["leak_path"], marker=marker, ms=4, mec=color,
                    mfc="white", linestyle="none")
        ax.set(title=title, xlabel="coverage" if group == "levels" else "coverage ($k\\geq6$)",
               ylabel="path leakage", ylim=(-.026,.55), yticks=[0,.25,.50])
    for ax in axes:
        ax.grid(axis="y", alpha=.25, lw=.4)
        ax.tick_params(labelsize=6.9)
    for axis, x, ncol in ((axes[0], .235, 2), (axes[2], .597, 1), (axes[3], .855, 1)):
        handles, labels = axis.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(x,.285), ncol=ncol,
                   handlelength=1.4, columnspacing=1.1, fontsize=6.3, frameon=False, labelspacing=.22)
    fig.subplots_adjust(left=.064, right=.992, bottom=.48, top=.90, wspace=.65)
    save(fig, "fig_robust")


# ---------------------------------------------------------------------------
def main() -> int:
    FIGS.mkdir(parents=True, exist_ok=True)
    main_json, stream = load("main"), load("stream")
    fig_arch()
    fig_e1(main_json)
    fig_learning()
    fig_scale(main_json, stream)
    fig_robust(load("pollution"))
    print("figures:", sorted(p.name for p in FIGS.glob("fig_*.pdf")))
    return 0


if __name__ == "__main__":
    replay_if_needed("--figures")
    raise SystemExit(main())
