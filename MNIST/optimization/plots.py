"""Rebuild standalone figures from a recorded Random Search experiment."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter

from ..objective import CONTINUOUS_BOUNDS, calculate_q
from .run_files import Evaluation, read_history, read_summary, run_lock


Translate = Callable[[str, str], str]
DPI = 240
INK = "#16283e"
MUTED = "#53667b"
BLUE = "#3e73ad"
TEAL = "#008579"
WINNER = "#bc510e"
COMPONENTS = ("#386c9e", "#147d73", "#a85719")
STYLE = {
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#a5b3c2",
    "axes.axisbelow": True,
    "grid.color": "#dfe7ef",
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
}


def _language() -> tuple[str, Translate]:
    russian_letters = set(map(ord, "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя"))
    families = ("DejaVu Sans", "Arial", "Segoe UI", "Liberation Sans")
    for family in families:
        try:
            path = font_manager.findfont(family, fallback_to_default=False)
            if russian_letters <= FT2Font(path).get_charmap().keys():
                return family, lambda russian, english: russian
        except (ValueError, RuntimeError, OSError):
            continue
    return "sans-serif", lambda russian, english: english


def _convergence(ax, rows: list[Evaluation], tr: Translate, *, compact: bool = False) -> None:
    x = [row.evaluation for row in rows]
    best = min(rows, key=lambda row: row.Q)
    improvements = [row for row in rows if row.improved]
    ax.scatter(x, [row.Q for row in rows], color=BLUE, alpha=0.72, s=28,
               label=tr("Оценки Q", "Q evaluations"), zorder=3)
    ax.step(x, [row.best_Q_so_far for row in rows], where="post", color=TEAL, lw=2.2,
            label=tr("Лучшее к этому шагу", "Best so far"), zorder=2)
    ax.scatter([row.evaluation for row in improvements], [row.Q for row in improvements],
               color=WINNER, marker="D", s=32, edgecolors="white", linewidths=0.6,
               label=tr("Новое улучшение", "New best"), zorder=4)
    ax.axhline(1, ls="--", lw=1.2, color=MUTED, label=tr("Уровень базовой модели", "Baseline level"))
    ax.set(
        title=tr("Сходимость случайного поиска", "Random Search convergence"),
        xlabel=tr("Уникальные вычисления Q", "Unique Q evaluations"),
        ylabel="Q",
    )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.margins(x=0.08, y=0.15)
    ax.grid(axis="y")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.10), ncols=2, fontsize=8 if compact else 9)
    label = tr("Минимум", "Minimum")
    align = "left" if best.evaluation <= (len(rows) + 1) / 2 else "right"
    ax.annotate(
        f"{label} {best.Q:.4f}  ·  #{best.evaluation}", (best.evaluation, best.Q),
        xytext=(8 if align == "left" else -8, -9), textcoords="offset points",
        ha=align, va="top", color=WINNER,
        fontsize=8 if compact else 9, weight="bold", zorder=5,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5, "alpha": 0.9},
    )


def _all_solutions(rows: list[Evaluation], tr: Translate) -> Figure:
    figure = Figure(figsize=(10.5, 5), layout="constrained")
    ax = figure.subplots()
    best = min(rows, key=lambda row: row.Q)
    x = [row.evaluation for row in rows]
    y = [row.Q for row in rows]
    if len(rows) <= 30:
        bars = ax.bar(x, y, color=[WINNER if row == best else BLUE for row in rows])
        if len(rows) <= 15:
            ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
        ax.set_xticks(x[::1 if len(rows) <= 15 else 2])
    else:
        ax.scatter(x, y, color=BLUE, alpha=0.75, s=18)
        ax.scatter(best.evaluation, best.Q, color=WINNER, marker="*", s=120, zorder=4)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.axhline(1, ls="--", lw=1.15, color=MUTED)
    ax.plot([], [], color=WINNER, marker="s", ls="none",
            label=tr(f"Лучшее Q · оценка №{best.evaluation}", f"Best Q · evaluation #{best.evaluation}"))
    ax.plot([], [], color=MUTED, ls="--", label=tr("Уровень базовой модели", "Baseline level"))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncols=2)
    ax.set(title=tr("Все проверенные конфигурации", "All evaluated configurations"),
           xlabel=tr("Номер оценки", "Evaluation number"), ylabel="Q")
    ax.margins(y=0.19)
    ax.grid(axis="y")
    return figure


def _component_chart(ax, ranked: list[Evaluation], reference: dict, tr: Translate, *, compact: bool = False) -> None:
    constants = reference["e0"], reference["T0"], reference["N0"]
    parts = [
        (tr("Ошибка", "Error"), [calculate_q(row.error_rate, 0, 0, *constants) for row in ranked]),
        (tr("Время", "Time"), [calculate_q(0, row.training_time, 0, *constants) for row in ranked]),
        (tr("Размер", "Size"), [calculate_q(0, 0, row.num_parameters, *constants) for row in ranked]),
    ]
    positions = range(len(ranked))
    left = [0.0] * len(ranked)
    widest = max(row.Q for row in ranked)
    for (name, values), color in zip(parts, COMPONENTS):
        ax.barh(positions, values, height=0.49, left=left, color=color, label=name)
        for pos, (offset, value) in enumerate(zip(left, values)):
            if value > 0.13 * widest:
                ax.text(offset + value / 2, pos, f"{value:.2f}", ha="center", va="center",
                        color="white", fontsize=8)
        left = [offset + value for offset, value in zip(left, values)]
    for pos, row in enumerate(ranked):
        ax.annotate(f"{row.Q:.3f}", (row.Q, pos), xytext=(5, 0), textcoords="offset points",
                    va="center", weight="bold", fontsize=9)
    ax.set_yticks(positions, [f"#{row.evaluation}" for row in ranked])
    ax.set_ylim(len(ranked) - 0.5, -0.5)
    ax.set_xlim(0, max(left) * 1.22 if max(left) else 1)
    ax.set(xlabel=tr("Взвешенный вклад в Q", "Weighted contribution to Q"))
    ax.grid(axis="x")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3, fontsize=8 if compact else 9)


def _search_space(rows: list[Evaluation], tr: Translate) -> Figure:
    best = min(rows, key=lambda row: row.Q)
    layers = sorted({row.configuration.num_layers for row in rows})
    groups = (
        [(layer, [row for row in rows if row.configuration.num_layers == layer]) for layer in layers]
        if len(rows) >= 9 and len(layers) > 1 else [(None, rows)]
    )
    figure = Figure(figsize=(6 + 2.4 * (len(groups) - 1), 5), layout="constrained")
    axes = list(figure.subplots(1, len(groups), sharex=True, sharey=True, squeeze=False)[0])
    rate_min, rate_max = CONTINUOUS_BOUNDS["learning_rate"]
    dropout_min, dropout_max = CONTINUOUS_BOUNDS["dropout"]
    lower, upper = min(row.Q for row in rows), max(row.Q for row in rows)
    norm = Normalize(lower - 0.001, upper + 0.001) if lower == upper else Normalize(lower, upper)
    for ax, (layer, group) in zip(axes, groups):
        scatter = ax.scatter(
            [row.configuration.learning_rate for row in group], [row.configuration.dropout for row in group],
            c=[row.Q for row in group], norm=norm, cmap="viridis_r", s=63, edgecolors=INK, linewidths=0.45,
        )
        if best in group:
            ax.scatter(best.configuration.learning_rate, best.configuration.dropout, c=[best.Q], norm=norm,
                       cmap="viridis_r", marker="*", s=255, edgecolors=INK, linewidths=1.1, zorder=4,
                       label=tr(f"Лучшее Q · #{best.evaluation}", f"Best Q · #{best.evaluation}"))
            ax.legend(loc="best", fontsize=8)
        if layer is not None:
            ax.set_title(tr(f"Скрытых слоёв: {layer}", f"Hidden layers: {layer}"))
        ax.set(xscale="log", xlim=(rate_min * 0.90, rate_max * 1.12),
               ylim=(dropout_min - 0.02, dropout_max + 0.02), xlabel="learning_rate")
        ax.xaxis.set_major_locator(FixedLocator([rate_min, 0.0003, 0.001, rate_max]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(True)
    axes[0].set_ylabel("dropout")
    figure.colorbar(scatter, ax=axes, label="Q", pad=0.04)
    figure.suptitle(
        tr("Проверенные точки пространства поиска\nСовместно показаны точки с разными a, без общего среза Q",
           "Evaluated points in the search space\nPoints can have different a; there is no shared Q slice"),
        fontweight="bold", fontsize=11,
    )
    return figure


def _top_models(ranked: list[Evaluation], tr: Translate) -> Figure:
    figure = Figure(figsize=(11, 4.4), layout="constrained")
    axes = figure.subplots(1, 3)
    labels = [f"#{row.evaluation}" for row in ranked]
    measures = [
        (tr("Ошибка классификации, %", "Classification error, %"),
         [row.error_rate * 100 for row in ranked], "%.2f"),
        (tr("Время обучения, с", "Training time, s"), [row.training_time for row in ranked], "%.1f"),
        (tr("Число параметров", "Parameter count"), [row.num_parameters for row in ranked], "%.0f"),
    ]
    for ax, color, (title, values, value_format) in zip(axes, COMPONENTS, measures):
        bars = ax.bar(labels, values, color=color, width=0.65)
        ax.bar_label(bars, fmt=value_format, padding=3, fontsize=8)
        ax.set(title=title, xlabel=tr("Номер оценки", "Evaluation number"))
        ax.grid(axis="y")
        ax.margins(y=0.20)
    figure.suptitle(tr("Характеристики лучших решений · по возрастанию Q",
                       "Top models · ordered by increasing Q"), fontweight="bold")
    return figure


def _dashboard(rows: list[Evaluation], reference: dict, budget: int, tr: Translate) -> Figure:
    figure = Figure(figsize=(11.7, 8.3), layout="constrained")
    grid = figure.add_gridspec(3, 2, width_ratios=(1.5, 1), height_ratios=(1.2, 1.25, 1.15))
    header = figure.add_subplot(grid[0, :])
    header.axis("off")
    winner = min(rows, key=lambda row: row.Q)
    c = winner.configuration
    header.text(0.02, 0.93, "Random Search · MNIST", fontsize=23, weight="bold", va="top")
    header.text(0.02, 0.62, r"$Q=0.6\,f_1/e_0 + 0.2\,f_2/T_0 + 0.2\,f_3/N_0$", fontsize=15, va="top")
    header.text(
        0.02, 0.33, tr("Уникальные оценки", "Unique evaluations") + f"  {len(rows)} / {budget}"
        + "    ·    " + tr("Минимальное Q", "Minimum Q") + f"  {winner.Q:.4f}  (#{winner.evaluation})",
        weight="bold", fontsize=12, va="top",
    )
    header.text(
        0.02, 0.10,
        tr("Слои / ширина / батч", "Layers / width / batch") + f"  {c.num_layers} / {c.hidden_size} / {c.batch_size}"
        + f"    ·    learning_rate  {c.learning_rate:.5g}    ·    dropout  {c.dropout:.4f}",
        color=MUTED, fontsize=10, va="top",
    )
    convergence = figure.add_subplot(grid[1:, 0])
    _convergence(convergence, rows, tr, compact=True)
    terms = figure.add_subplot(grid[1, 1])
    _component_chart(terms, [winner], reference, tr, compact=True)
    table_ax = figure.add_subplot(grid[2, 1])
    table_ax.axis("off")
    table_ax.text(0.03, 0.96, tr("Характеристики победителя", "Winning model"), weight="bold", va="top")
    table = table_ax.table(
        cellText=[
            [tr("Доля ошибок", "Error rate"), f"{winner.error_rate * 100:.2f} %"],
            [tr("Точность", "Accuracy"), f"{winner.accuracy * 100:.2f} %"],
            [tr("Время обучения", "Training time"), f"{winner.training_time:.2f} " + tr("с", "s")],
            [tr("Параметры", "Parameters"), f"{winner.num_parameters:,}".replace(",", " ")],
        ],
        colWidths=(0.68, 0.32), cellLoc="left", bbox=(0.03, 0.02, 0.94, 0.78),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, column), cell in table.get_celld().items():
        cell.set(edgecolor="white", facecolor="#e8eff6" if row % 2 == 0 else "#f4f7fa")
        cell.get_text().set_color(INK)
        if column == 1:
            cell.get_text().set_ha("right")
    return figure


def replot(run_dir: Path) -> Path:
    """Regenerate all six PNG files using the saved history and calibration."""
    with run_lock(run_dir):
        return _render_plots(run_dir)


def _render_plots(run_dir: Path) -> Path:
    rows = read_history(run_dir)
    if not rows:
        raise ValueError("There are no completed evaluations to plot.")
    summary = read_summary(run_dir)
    return plot_history(rows, summary["reference_metrics"], summary["budget"], run_dir / "plots")


def plot_history(
    rows: list[Evaluation], reference: dict, budget: int, plots_dir: Path, *, profile: str | None = None,
) -> Path:
    """Render the existing MNIST figures for real evaluations."""
    ranked = sorted(rows, key=lambda row: row.Q)[:5]
    plots_dir.mkdir(exist_ok=True)
    family, tr = _language()
    with mpl.rc_context({**STYLE, "font.family": family}):
        convergence = Figure(figsize=(9.5, 5.2), layout="constrained")
        _convergence(convergence.subplots(), rows, tr)
        components = Figure(figsize=(8, 4.5), layout="constrained")
        component_axes = components.subplots()
        _component_chart(component_axes, ranked, reference, tr)
        components.suptitle(tr("Из чего складывается Q лучших решений", "What contributes to Q for the top models"),
                           weight="bold")
        figures = {
            "01_convergence.png": convergence,
            "02_all_solutions.png": _all_solutions(rows, tr),
            "03_objective_components.png": components,
            "04_search_space.png": _search_space(rows, tr),
            "05_top_models.png": _top_models(ranked, tr),
            "06_summary_dashboard.png": _dashboard(rows, reference, budget, tr),
        }
        for filename, figure in figures.items():
            if profile == "smoke":
                figure.text(.985, .985, "SMOKE · 5 000 / 2", ha="right", va="top",
                            color=MUTED, fontsize=8)
            figure.savefig(plots_dir / filename, dpi=DPI, facecolor="white")
            figure.clear()
    return plots_dir
