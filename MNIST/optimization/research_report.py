"""Numerical comparison and A4 figures for a timed RESEARCH series."""

import csv
from datetime import datetime, timezone
from io import StringIO
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from .experiment import read_state
from .plots import DPI, INK, MUTED, STYLE, _language
from .run_files import write_json, write_text

METHODS = {
    "random_search": ("Random Search", "Random Search", "#3e73ad"),
    "genetic": ("Genetic Algorithm", "Genetic Algorithm", "#008579"),
    "nelder_mead": ("Hybrid Nelder–Mead (interleaved)", "Hybrid NM", "#bc510e"),
}
KEYS = ("num_layers", "hidden_size", "batch_size", "learning_rate", "dropout")


def collect(folder: Path, manifest: dict) -> dict:
    reference = json.loads((folder / "reference_metrics.json").read_bytes())
    states = {}
    for job in manifest["jobs"]:
        method = job["path"]
        parent = folder / method
        if (parent / "state.json").exists():
            state = read_state(parent)
            if (state["settings"] != job["settings"] or state["reference"] != reference
                    or state["strategy"] != job["strategy"]):
                raise ValueError(f"{method}: saved run does not belong to this RESEARCH series.")
            states[method] = state
    counts = {method: len(states.get(method, {}).get("evaluations", [])) for method in METHODS}
    common = min(counts.values())
    results = {}
    for method in METHODS:
        state = states.get(method, {})
        rows = state.get("evaluations", [])
        winner = min(rows[:common], key=lambda row: row["q"], default=None)
        trace = state.get("trace", {})
        operators = {}
        if method == "genetic":
            operators = {key: sum(item.get(key, 0) for item in trace.get("generations", []))
                         for key in ("tournaments", "crossovers", "mutated_genes")}
        elif method == "nelder_mead":
            operations = {}
            for stage in trace.get("simplices", []):
                for step in stage["steps"]:
                    if step["operation"] != "initial":
                        operation = step["operation"]
                        operations[operation] = operations.get(operation, 0) + 1
            operators = {"screened": len(trace.get("screening", [])), "accepted_operations": operations}
        results[method] = {
            "status": state.get("status", "not_started"), "evaluations": len(rows),
            "training_seconds": sum(row["metrics"]["training_time"] for row in rows),
            "cache_hits": state.get("cache", {}).get("hits", 0), "winner": winner,
            "full_run_winner": min(rows, key=lambda row: row["q"], default=None),
            "operators": operators, "curve": [row["best_q"] for row in rows],
        }
    best = min((method for method, result in results.items() if result["winner"] is not None),
               key=lambda method: results[method]["winner"]["q"], default=None)
    return {"series": manifest, "reference": reference, "common_budget": common,
            "methods": results, "best_method": best}


def _convergence(ax, data, tr, compact=False):
    for method, (name, short, color) in METHODS.items():
        curve = data["methods"][method]["curve"]
        if curve:
            ax.step(range(1, len(curve) + 1), curve, where="post", label=short if compact else name, color=color, lw=2)
    common = data["common_budget"]
    if common and any(len(entry["curve"]) > common for entry in data["methods"].values()):
        ax.axvline(common, color=MUTED, ls=":", lw=1.2, label=tr("Равный бюджет", "Equal budget"))
    ax.axhline(1, color=MUTED, ls="--", lw=1, label=tr("Базовая модель Q=1", "Baseline Q=1"))
    ax.set(title=tr("Сходимость", "Convergence"), ylabel=tr("Лучшее Q", "Best Q"),
           xlabel=tr("Уникальные оценки", "Unique evaluations"))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y")
    ax.legend(fontsize=8, loc="best")


def _metric_plot(data, tr, title, unit, key):
    fig = Figure(figsize=(8, 4.7), layout="constrained")
    ax = fig.subplots()
    labels, colors, values = [], [], []
    for method, (_, short, color) in METHODS.items():
        if winner := data["methods"][method]["winner"]:
            labels.append(short)
            colors.append(color)
            values.append(winner["q"] if key == "q" else winner["metrics"][key] * (100 if key == "accuracy" else 1))
    if values:
        bars = ax.bar(labels, values, color=colors, width=.57)
        decimals = {"q": ".4f", "num_parameters": ",.0f"}.get(key, ".2f")
        ax.bar_label(bars, labels=[format(value, decimals).replace(",", " ") for value in values], padding=4)
        ax.set_ylim(0, max(max(values), 1 if key == "q" else 0) * 1.20)
    else:
        ax.text(.5, .5, tr("Общих оценок пока нет", "No equal-budget results yet"), ha="center",
                va="center", transform=ax.transAxes)
        ax.set_xticks([])
    if key == "q":
        ax.axhline(1, color=MUTED, ls="--", lw=1, label=tr("Базовая модель Q=1", "Baseline Q=1"))
        ax.legend(loc="upper right", fontsize=9)
    ax.set(title=f"{title} · n={data['common_budget']}", ylabel=unit)
    ax.grid(axis="y")
    return fig


def _parts(metrics, reference):
    return (0.6 * metrics["error_rate"] / reference["e0"], 0.2 * metrics["training_time"] / reference["T0"],
            0.2 * metrics["num_parameters"] / reference["N0"])


def _contributions(data, tr):
    fig = Figure(figsize=(9, 4.6), layout="constrained")
    ax = fig.subplots()
    patterns = ("", "//", "xx")
    names = (tr("Ошибка", "Error"), tr("Время", "Time"), tr("Размер", "Size"))
    for index, (method, (_, _, color)) in enumerate(METHODS.items()):
        if winner := data["methods"][method]["winner"]:
            left = 0.
            for value, hatch in zip(_parts(winner["metrics"], data["reference"]), patterns):
                ax.barh(index, value, left=left, height=.54, color=color, hatch=hatch, edgecolor="white", lw=.65)
                if value > .12:
                    ax.text(left + value / 2, index, f"{value:.2f}", color="white", ha="center", va="center", fontsize=9)
                left += value
    ax.set_yticks(range(3), [short for _, short, _ in METHODS.values()])
    ax.set_ylim(2.5, -.5)
    ax.set(title=tr("Вклады критериев в Q победителей", "Weighted contributions to the winners' Q"), xlabel="Q")
    ax.axvline(1, color=MUTED, ls="--", lw=1)
    ax.legend(handles=[Patch(facecolor=MUTED, hatch=hatch, edgecolor="white", label=name)
                       for name, hatch in zip(names, patterns)], ncols=3, loc="lower center",
              bbox_to_anchor=(.5, -0.29))
    ax.grid(axis="x")
    return fig


def _table(ax, data, tr):
    ax.axis("off")
    values = []
    for method, (_, short, _) in METHODS.items():
        entry = data["methods"][method]
        prefix = [short, str(entry["evaluations"])]
        if winner := entry["winner"]:
            cfg, metrics = winner["configuration"], winner["metrics"]
            values.append(prefix + [
                f"{winner['q']:.4f}", f"{cfg['num_layers']}/{cfg['hidden_size']}/{cfg['batch_size']}",
                f"{cfg['learning_rate']:.6g}", f"{cfg['dropout']:.4f}", f"{metrics['accuracy'] * 100:.2f}",
                f"{metrics['training_time']:.2f}", f"{metrics['num_parameters']:,}".replace(",", " "),
            ])
        else:
            values.append(prefix + ["—"] * 7)
    labels = tr("Метод|Оценок|Q min|Сл./шир./батч|LR|Dropout|Точн., %|Время, с|Параметры",
                "Method|Evals|Min Q|Layers/width/batch|LR|Dropout|Acc., %|Time, s|Params").split("|")
    table = ax.table(cellText=values, colLabels=labels, cellLoc="center", colLoc="center", bbox=(0, 0.02, 1, .95),
                     colWidths=(.15, .075, .085, .135, .111, .088, .102, .102, .14))
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    colors = [color for _, _, color in METHODS.values()]
    for (row, column), cell in table.get_celld().items():
        cell.set(edgecolor="white", facecolor="#ebf1f8" if row % 2 else "#f5f7fa")
        if row == 0 or column == 0:
            cell.set_facecolor(INK if row == 0 else colors[row - 1])
            cell.get_text().set_color("white")


def _dashboard(data, tr):
    fig = Figure(figsize=(297 / 25.4, 210 / 25.4), layout="constrained")
    grid = fig.add_gridspec(4, 1, height_ratios=(.75, 3.2, 1.40, .40))
    head = fig.add_subplot(grid[0])
    head.axis("off")
    head.text(.01, .91, tr("Сравнение методов поиска на MNIST", "Search methods on MNIST"),
              fontsize=22, weight="bold", va="top")
    head.text(.01, .35, tr("RESEARCH · CPU · 8 эпох · seed обучения 42", "RESEARCH · CPU · 8 epochs · training seed 42")
              + f"  ·  n = {data['common_budget']}", color=MUTED, fontsize=11, va="top")
    _convergence(fig.add_subplot(grid[1]), data, tr, compact=True)
    _table(fig.add_subplot(grid[2]), data, tr)
    footer = fig.add_subplot(grid[3])
    footer.axis("off")
    winner = data["best_method"]
    result = (tr("Лучшее измеренное решение", "Best observed solution") + f" · {METHODS[winner][0]} · "
              f"Q={data['methods'][winner]['winner']['q']:.5f}" if winner else
              tr("Сравнение при равном бюджете пока недоступно", "Equal-budget comparison not yet available"))
    footer.text(.01, .55, result, color=METHODS[winner][2] if winner else MUTED, weight="bold", fontsize=11)
    return fig


def build_report(folder: Path, manifest: dict) -> dict:
    data = collect(folder, manifest)
    directory = folder / "plots"
    directory.mkdir(exist_ok=True)
    family, tr = _language()
    with mpl.rc_context({**STYLE, "font.family": family}):
        convergence = Figure(figsize=(9, 5), layout="constrained")
        _convergence(convergence.subplots(), data, tr)
        figures = {
            "01_convergence.png": convergence,
            "02_minimum_q.png": _metric_plot(data, tr, tr("Минимальные Q", "Minimum Q"), "Q", "q"),
            "03_components.png": _contributions(data, tr),
            "04_accuracy.png": _metric_plot(data, tr, tr("Точность победителей", "Winner accuracy"), "%", "accuracy"),
            "05_training_time.png": _metric_plot(data, tr, tr("Время обучения победителей", "Winner training time"),
                                                  tr("Секунды", "Seconds"), "training_time"),
            "06_parameters.png": _metric_plot(data, tr, tr("Параметры победителей", "Winner parameter counts"),
                                               tr("Параметры", "Parameters"), "num_parameters"),
        }
        table_figure = Figure(figsize=(11, 3), layout="constrained")
        table_figure.suptitle(tr("Лучшие конфигурации при равном бюджете", "Best configurations at equal budget"),
                              weight="bold")
        _table(table_figure.subplots(), data, tr)
        figures["07_hyperparameters.png"] = table_figure
        dashboard = _dashboard(data, tr)
        figures["08_dashboard_A4.png"] = dashboard
        dashboard.savefig(directory / "08_dashboard_A4.pdf")
        for filename, figure in figures.items():
            figure.savefig(directory / filename, dpi=DPI, facecolor="white")
            figure.clear()
    csv_contents = StringIO(newline="")
    writer = csv.DictWriter(csv_contents, lineterminator="\n", fieldnames=[
        "method", "status", "completed_evaluations", "common_budget", "training_seconds_total", "cache_hits",
        "winning_evaluation", "Q", *KEYS, "error_rate", "accuracy", "training_time", "num_parameters",
    ])
    writer.writeheader()
    for method, entry in data["methods"].items():
        winner = entry["winner"]
        writer.writerow({
            "method": method, "status": entry["status"], "completed_evaluations": entry["evaluations"],
            "common_budget": data["common_budget"], "training_seconds_total": entry["training_seconds"],
            "cache_hits": entry["cache_hits"],
            **({"winning_evaluation": winner["evaluation"], "Q": winner["q"], **winner["configuration"],
                **winner["metrics"]} if winner else {}),
        })
    write_text(folder / "comparison_winners.csv", csv_contents.getvalue())
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(manifest["started_utc"])).total_seconds()
    data["elapsed_through_report_seconds"] = (manifest["elapsed_seconds"] if manifest.get("report_finished_utc")
                                              else max(manifest["elapsed_seconds"], age))
    write_json(folder / "comparison_summary.json", data)
    write_text(folder / "comparison_report.md", _report_text(data))
    return data


def _report_text(data):
    series, ref = data["series"], data["reference"]
    env = series["environment"]
    common = data["common_budget"]
    lines = [
        f"# Сравнение алгоритмов на MNIST · {series['run_id']}", "",
        "Минимизируется Q(X,a) = 0.6·f₁/e₀ + 0.2·f₂/T₀ + 0.2·f₃/N₀.",
        "X = (learning_rate, dropout), a = (слои, ширина, батч). Критерии — доля ошибок на валидации, "
        "секунды обучения и число обучаемых параметров.", "",
        f"Калибровка RESEARCH: e₀={ref['e0']:.6g}, T₀={ref['T0']:.6g} с, N₀={ref['N0']:.0f}. "
        "Q=1 — ориентир базовой модели.", "",
        "## Условия и выполнение", "",
        f"- {env['train_size']:,} изображений для обучения, {env['validation_size']:,} для валидации, "
        f"{env['epochs']} эпох. Seed обучения {env['train_seed']}, seed разбиения {env['split_seed']}.",
        f"- Устройство {env['device']}, {env['cpu_threads']} потоков внутри операции и "
        f"{env['interop_threads']} между операциями. {env['os']}, {env['cpu_name']}.",
        f"- Библиотеки: {', '.join(f'{key} {value}' for key, value in env['library_versions'].items())}. "
        "Хеши данных и подробности PyTorch сохранены в series.json.",
        f"- Порядок: {' → '.join(METHODS[method][0] for method in series['method_order'])}. "
        "Обучения выполнялись последовательно. Каждый метод начинал с пустой истории и собственного кеша.",
        f"- План: {sum(item['settings']['budget'] for item in series['jobs'])} уникальных оценок. "
        f"Выполнено: {sum(item['evaluations'] for item in data['methods'].values())}. Равный бюджет: {common} на метод.",
        f"- Время серии с подготовки до отчёта: {data['elapsed_through_report_seconds']/60:.2f} мин. "
        f"Внутри циклов обучения: {sum(item['training_seconds'] for item in data['methods'].values())/60:.2f} мин.",
        f"- Начало UTC: {series['started_utc']}; конец вычислений UTC: {series.get('training_finished_utc', '—')}. "
        f"Дедлайн UTC: {series['deadline_utc']}. Резерв отчёта: {series['report_reserve_seconds']/60:g} мин.",
        "- Второй seed: дополнительная серия в этот отчёт не включена.", "", "## Методы и настройки", "",
    ]
    for job in series["jobs"]:
        s = job["settings"]
        method = s["method"]
        if method == "random_search":
            description = "Независимая выборка всех пяти координат. Learning rate выбирается логарифмически равномерно."
        elif method == "genetic":
            p = s["genetic"]
            description = (f"Популяция {p['population']}, турнир {p['tournament']}, элита {p['elite']}, "
                           f"скрещивание {p['crossover']}, мутация {p['mutation']}. "
                           f"События в трассе: {data['methods'][method]['operators']}.")
        else:
            h = s["hybrid"]
            description = (f"Вариант {h['variant']} v{job['strategy']['version']}, группа скрининга {h['screen_batch']}, "
                           f"случайных рестартов {h['restarts']}, максимум {h['local_steps']} шагов на локальный проход. "
                           f"Трасса: {data['methods'][method]['operators']}.")
        lines.append(f"- **{METHODS[method][0]}** — seed поиска {s['seed']}, бюджет {s['budget']}. {description}")
    lines += ["", "## Сравнение при равном бюджете", "",
              "| Метод | Оценок | Попадания в кеш | Время всех обучений, с | Q min | № лучшей оценки |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for method, item in data["methods"].items():
        winner = item["winner"]
        score = f"{winner['q']:.6f} | {winner['evaluation']}" if winner else "— | —"
        lines.append(f"| {METHODS[method][0]} | {item['evaluations']} | {item['cache_hits']} | "
                     f"{item['training_seconds']:.2f} | {score} |")
    lines += ["", "| Метод | Слои | Ширина | Батч | learning_rate | dropout | Точность, % | Время, с | Параметры |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for method, item in data["methods"].items():
        if winner := item["winner"]:
            cfg, metrics = winner["configuration"], winner["metrics"]
            lines.append(f"| {METHODS[method][0]} | {cfg['num_layers']} | {cfg['hidden_size']} | {cfg['batch_size']} | "
                         f"{cfg['learning_rate']:.8g} | {cfg['dropout']:.6g} | {metrics['accuracy']*100:.3f} | "
                         f"{metrics['training_time']:.3f} | {metrics['num_parameters']} |")
    lines += ["", "## Динамика и компромисс", "",
              "На [графике сходимости](plots/01_convergence.png) показан лучший измеренный Q после каждой уникальной оценки. "
              "Сравнительные диаграммы и таблица используют префиксы одного размера.", ""]
    checkpoints = sorted({1, common, *(i for i in (5, 10, 20, 30) if i <= common)}) if common else []
    for method, item in data["methods"].items():
        if checkpoints and (winner := item["winner"]):
            scores = ", ".join(f"{i}: {item['curve'][i-1]:.5f}" for i in checkpoints)
            error, timing, size = _parts(winner["metrics"], ref)
            lines.append(f"- **{METHODS[method][0]}**. Динамика (номер оценки: Q): {scores}. "
                         f"Вклады победителя: ошибка {error:.4f}, время {timing:.4f}, размер {size:.4f}.")
    if best := data["best_method"]:
        lines += ["", f"При бюджете {common} лучшее измеренное решение — **{METHODS[best][0]}**, "
                  f"Q={data['methods'][best]['winner']['q']:.6f}.", ""]
    if unfinished := [m for m, entry in data["methods"].items() if entry["status"] != "completed"]:
        lines += ["", "Незавершённые запуски: " + ", ".join(METHODS[m][0] for m in unfinished)
                  + f". Причина: {series.get('stop_reason', series.get('status', '—'))}.", ""]
        lines += ["Лучшие значения по всем сохранённым точкам каждого запуска:", ""]
        for method, entry in data["methods"].items():
            if candidate := entry["full_run_winner"]:
                lines.append(f"- {METHODS[method][0]}: Q={candidate['q']:.6f}, "
                             f"оценка №{candidate['evaluation']} из {entry['evaluations']}.")
    lines += ["", "## Ограничения", "",
              "Минимумы являются лучшими среди проверенных решений. Глобальный минимум не доказан. "
              "Время чувствительно к фоновой нагрузке и порядку запусков. "
              "Один seed не позволяет утверждать статистически значимое превосходство. "
              "Точность измерена на валидационной выборке. Проверка лимита выполняется между обучениями: "
              "длительность уже начатого обучения заранее неизвестна.", "",
              "[Dashboard A4](plots/08_dashboard_A4.pdf) · [CSV сравнения](comparison_winners.csv) · "
              "[Численные итоги JSON](comparison_summary.json)", ""]
    return "\n".join(lines)
