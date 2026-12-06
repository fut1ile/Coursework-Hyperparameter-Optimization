"""Plots for DEBUG experiments, equal-budget comparisons and simplex traces."""

from __future__ import annotations

from itertools import cycle
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

from .debug import OPTIMUM_Q, continuous_terms, discrete_penalty, optimum_point
from .experiment import read_state, research_rows
from .plots import BLUE, COMPONENTS, DPI, INK, MUTED, STYLE, TEAL, WINNER, _language, plot_history
from .run_files import run_lock
from .strategies import METHODS

LABELS = dict(zip(METHODS, ("Random Search", "Genetic Algorithm", "Hybrid Nelder–Mead")))
COLORS = dict(zip(METHODS, (BLUE, TEAL, WINNER)))
OPERATIONS = {
    "initial": ("инициализация", "initial"),
    "reflection": ("отражение", "reflection"),
    "expansion": ("растяжение", "expansion"),
    "outside_contraction": ("внешнее сжатие", "outside contraction"),
    "inside_contraction": ("внутреннее сжатие", "inside contraction"),
    "shrink": ("редукция", "shrink"),
}


def method_label(group: str) -> str:
    method, _, variant = group.partition(":")
    return f"{LABELS[method]} · {variant}" if variant else LABELS[method]


def method_color(group: str) -> str:
    method, _, variant = group.partition(":")
    return "#685b9f" if variant == "interleaved" else COLORS[method]


def _save(figure: Figure, path: Path) -> None:
    figure.savefig(path, dpi=DPI, facecolor="white")
    figure.clear()


def plot_experiment(run_dir: Path) -> Path:
    with run_lock(run_dir):
        return _plot_experiment(run_dir, read_state(run_dir))


def _plot_experiment(run_dir: Path, state: dict) -> Path:
    rows = state["evaluations"]
    if not rows:
        raise ValueError("There are no completed evaluations to plot.")
    options = state["settings"]
    directory = run_dir / "plots"
    if options["mode"] != "debug":
        return plot_history(research_rows(rows), state["reference"], options["budget"], directory,
                            profile=options["mode"])
    directory.mkdir(exist_ok=True)
    family, tr = _language()
    with mpl.rc_context({**STYLE, "font.family": family}):
        figure = Figure(figsize=(9.5, 5), layout="constrained")
        ax = figure.subplots()
        x = [row["evaluation"] for row in rows]
        ax.scatter(x, [row["q"] for row in rows], s=18, alpha=.55, color=BLUE, label=tr("Все оценки", "Evaluations"))
        ax.step(x, [row["best_q"] for row in rows], where="post", color=TEAL, lw=2, label=tr("Лучшее Q", "Best Q"))
        improvements = [row for row in rows if row["improved"]]
        ax.scatter([row["evaluation"] for row in improvements], [row["q"] for row in improvements], marker="D",
                   s=24, color=WINNER, label=tr("Улучшения", "Improvements"))
        ax.axhline(OPTIMUM_Q, ls="--", color=MUTED, label=tr("Известный минимум", "Known minimum"))
        variant = state.get("strategy", {}).get("variant")
        group = f"{options['method']}:{variant}" if variant else options["method"]
        ax.set(title=f"DEBUG · {method_label(group)} · {options['function']}", ylabel="Q_debug",
               xlabel=tr("Уникальные вычисления Q", "Unique objective evaluations"))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y")
        ax.legend(ncols=2)
        _save(figure, directory / "01_convergence.png")

        figure = Figure(figsize=(9, 5), layout="constrained")
        ax = figure.subplots()
        best = min(rows, key=lambda row: row["q"])
        scatter = ax.scatter([row["configuration"]["learning_rate"] for row in rows],
                             [row["configuration"]["dropout"] for row in rows],
                             c=[row["q"] for row in rows], cmap="viridis_r", s=32)
        ax.scatter(best["configuration"]["learning_rate"], best["configuration"]["dropout"], marker="*",
                   s=170, color=WINNER, edgecolors="white", label=tr("Лучшее найденное", "Best found"))
        ax.set(xscale="log", xlabel="learning_rate", ylabel="dropout",
               title=tr("DEBUG · Проверенные точки при разных a", "DEBUG · Evaluated points across discrete a"))
        ax.legend()
        ax.grid()
        figure.colorbar(scatter, ax=ax, label="Q_debug")
        _save(figure, directory / "02_search_space.png")

        figure = Figure(figsize=(9, 4), layout="constrained")
        ax = figure.subplots()
        rank = sorted(rows, key=lambda row: row["q"])[:5]
        keys = {
            "offset": ("Константа", "Offset"), "learning_rate": ("Вклад шага обучения", "Learning rate term"),
            "dropout": ("Вклад dropout", "Dropout term"), "discrete_penalty": ("Штраф за a", "Discrete penalty"),
            "oscillations": ("Колебания", "Oscillations"),
        }
        left = np.zeros(len(rank))
        for (key, pair), color in zip(keys.items(), cycle((*COMPONENTS, "#685b9f", "#526777"))):
            if key not in rank[0]["components"]:
                continue
            width = [row["components"][key] for row in rank]
            ax.barh([f"#{row['evaluation']}" for row in rank], width, left=left, color=color, label=tr(*pair))
            left += width
        ax.invert_yaxis()
        ax.set(xlabel="Q_debug", title=tr("DEBUG · Составляющие лучших оценок", "DEBUG · Components of top scores"))
        ax.grid(axis="x")
        ax.legend(ncols=2)
        _save(figure, directory / "03_components.png")
        simplex_plot(state, directory / "04_simplex.png", tr)
    return directory


def simplex_plot(state: dict, path: Path, tr) -> bool:
    slices = [item for item in state["trace"].get("simplices", []) if item["steps"]]
    if not slices:
        return False
    chosen = min(slices, key=lambda item: (item["best_q"], -len(item["steps"])))
    steps = chosen["steps"]
    a = tuple(chosen["a"])
    penalty = discrete_penalty(a)
    function = state["settings"]["function"]
    minimum = optimum_point(function, a)
    show = {0, len(steps) - 1}
    for operation in OPERATIONS:
        indices = [index for index, item in enumerate(steps) if item["operation"] == operation]
        if indices and not show.intersection(indices):
            show.add(indices[len(indices) // 2])
    for index in np.linspace(0, len(steps) - 1, min(7, len(steps))).round().astype(int):
        if len(show) >= 7:
            break
        show.add(index)
    show = sorted(show)
    points = [point for item in steps for point in item["vertices"]] + [minimum]
    bounds = [(max(0, min(p[i] for p in points) - .08), min(1, max(p[i] for p in points) + .08))
              for i in range(2)]
    u = np.linspace(*bounds[0], 95)
    v = np.linspace(*bounds[1], 95)
    z = [[sum(continuous_terms((x, y), function, a).values()) + penalty for x in u] for y in v]
    fig = Figure(figsize=(10.5, 6), layout="constrained")
    ax = fig.subplots()
    contours = ax.contourf(u, v, z, levels=np.linspace(OPTIMUM_Q + penalty, np.max(z), 19),
                           cmap="Greys", alpha=.32)
    fig.colorbar(contours, ax=ax, label="Q_debug", shrink=.8)
    centers = np.array([np.mean(item["vertices"], axis=0) for item in steps])
    ax.plot(*centers.T, color=MUTED, lw=1.1, alpha=.8, ls="--", label=tr("Центры симплексов", "Simplex centers"))
    palette = mpl.colormaps["plasma"](np.linspace(.08, .73, len(show)))
    for index, color in zip(show, palette):
        item = steps[index]
        vertices = np.array(item["vertices"] + [item["vertices"][0]])
        ax.plot(*vertices.T, "-o", ms=3.5, lw=1.5, color=color, alpha=.88,
                label=f"{index:02d} · {tr(*OPERATIONS[item['operation']])}")
    ax.scatter(*minimum, marker="*", color=TEAL, s=170, edgecolors="white", zorder=6,
               label=tr("Известный минимум среза", "Known slice minimum"))
    ax.set(title=f"DEBUG · {function} · a = {tuple(a)}",
           xlabel=tr("u · нормированный log(learning_rate)", "u · normalized log(learning_rate)"),
           ylabel=tr("v · нормированный dropout", "v · normalized dropout"))
    ax.set_xlim(bounds[0])
    ax.set_ylim(bounds[1])
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1), fontsize=8, facecolor="white", frameon=True,
              framealpha=.92, title=tr("Шаг · принятая операция", "Step · accepted operation"))
    fig.suptitle(tr("Гибридный Нелдер–Мид · движение симплекса", "Hybrid Nelder–Mead · simplex trajectory"),
                 weight="bold")
    _save(fig, path)
    return True


def comparison_figures(directory: Path, series: dict, target_rows: list[dict], budget: int, target: float,
                       states: list[dict]) -> None:
    family, tr = _language()
    mode = states[0]["settings"]["mode"]
    mark = f"DEBUG · {states[0]['settings']['function']}" if mode == "debug" else f"{mode.upper()} · MNIST"
    q_label = "Q_debug" if mode == "debug" else "Q"
    method_order = sorted(series, key=lambda group: (METHODS.index(group.split(":")[0]), group))
    x = np.arange(1, budget + 1)
    with mpl.rc_context({**STYLE, "font.family": family}):
        figure = Figure(figsize=(9.5, 5.3), layout="constrained")
        ax = figure.subplots()
        for method in method_order:
            array = np.array(list(series[method].values()))
            low, middle, high = np.quantile(array, [.25, .50, .75], axis=0)
            ax.step(x, middle, where="post", color=method_color(method), lw=2.2, label=method_label(method))
            ax.fill_between(x, low, high, step="post", color=method_color(method), alpha=.17)
        ax.axhline(target, ls=":", color=MUTED, label=tr("Порог", "Threshold"))
        ax.set(title=tr(f"{mark} · Сходимость: медиана и диапазон Q₁–Q₃",
                        f"{mark} · Convergence: median and interquartile range"),
               xlabel=tr("Уникальные вычисления Q", "Unique objective evaluations"), ylabel=q_label)
        if budget > 1:
            ax.set_xlim(1, budget)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y")
        ax.legend()
        _save(figure, directory / "01_convergence_comparison.png")

        seeds = sorted(next(iter(series.values())))
        figure = Figure(figsize=(max(8, 3.65 * min(3, len(seeds))), 3.6 * ((len(seeds) + 2) // 3)),
                        layout="constrained")
        axes = figure.subplots((len(seeds) + 2) // 3, min(3, len(seeds)), sharex=True, sharey=True, squeeze=False)
        for ax, seed in zip(axes.flat, seeds):
            for method in method_order:
                ax.step(x, series[method][seed], color=method_color(method), where="post", label=method_label(method))
            ax.axhline(target, ls=":", color=MUTED)
            ax.set_title(f"seed = {seed}")
            ax.grid(axis="y")
        for ax in list(axes.flat)[len(seeds):]:
            ax.set_visible(False)
        axes[0, 0].legend(fontsize=8)
        figure.supxlabel(tr("Уникальные вычисления Q", "Unique objective evaluations"))
        figure.supylabel(q_label)
        figure.suptitle(tr(f"{mark} · Результаты по seed", f"{mark} · Results by seed"), weight="bold")
        _save(figure, directory / "02_by_seed.png")

        figure = Figure(figsize=(9, 4), layout="constrained")
        ax = figure.subplots()
        for index, method in enumerate(method_order):
            items = [row for row in target_rows if row.get("group", row["method"]) == method]
            offsets = np.linspace(-.20, .20, len(items)) if len(items) > 1 else [0]
            for offset, row in zip(offsets, items):
                hits = row["evaluations_to_target"]
                ax.scatter(hits if hits is not None else budget, index + offset,
                           facecolors=method_color(method) if hits is not None else "none",
                           edgecolors=method_color(method), s=55)
        ax.set_yticks(range(len(method_order)), [method_label(method) for method in method_order])
        ax.invert_yaxis()
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set(xlim=(0, budget * 1.07), title=f"{mark} · {q_label} ≤ {target:g}",
               xlabel=tr("Уникальные вычисления до порога · пустая точка: порог не достигнут",
                         "Unique evaluations to threshold · open marker: not reached"))
        ax.grid(axis="x")
        _save(figure, directory / "03_threshold.png")
        if mode == "debug":
            eligible = [state for state in states if any(item["steps"] for item in state["trace"].get("simplices", []))]
            if eligible:
                best = min(eligible, key=lambda state: min(row["q"] for row in state["evaluations"]))
                simplex_plot(best, directory / "04_simplex.png", tr)
