"""Run small, reproducible samples of the MNIST objective surface."""

from __future__ import annotations

import argparse
import csv
from io import StringIO
from itertools import accumulate, product
import json
from pathlib import Path
from typing import Protocol, TypedDict
from uuid import uuid4

from . import mnist_model as mnist
from .objective import (
    CONTINUOUS_BOUNDS,
    DISCRETE_CONFIGURATIONS,
    REFERENCE_PATH,
    EvaluationResult,
    ObjectiveEvaluator,
    ReferenceMetrics,
    calculate_q,
    current_device,
    library_versions,
)


EPOCHS = 8
TRAIN_SEED = 42
RESULTS_DIR = REFERENCE_PATH.parent / "demo"
DEMO_DISCRETE = ((1, 64, 32), (2, 128, 64), (3, 256, 128))
GRID_DISCRETE = DEMO_DISCRETE[1]
QUICK_POINTS = ((0.001, 0.2), (0.002, 0.1))
GRID_RATES = (0.0003, 0.001, 0.002)
GRID_DROPOUTS = (0.0, 0.2, 0.4)


class Configuration(TypedDict):
    num_layers: int
    hidden_size: int
    batch_size: int
    learning_rate: float
    dropout: float


class Evaluation(Configuration):
    error_rate: float
    training_time: float
    num_parameters: int
    Q: float


class Evaluator(Protocol):
    @property
    def reference(self) -> ReferenceMetrics: ...

    def evaluate(
        self, num_layers: int, hidden_size: int, learning_rate: float, batch_size: int, dropout: float,
    ) -> EvaluationResult: ...


def build_configurations(mode: str) -> list[Configuration]:
    if mode == "quick":
        points = list(product(DEMO_DISCRETE, QUICK_POINTS))
    elif mode == "grid":
        points = [(GRID_DISCRETE, pair) for pair in product(GRID_RATES, GRID_DROPOUTS)]
        points.extend((discrete, QUICK_POINTS[0]) for discrete in DEMO_DISCRETE if discrete != GRID_DISCRETE)
    else:
        raise ValueError(f"Unknown demonstration mode: {mode}")
    return [
        Configuration(num_layers=layers, hidden_size=width, batch_size=batch, learning_rate=rate, dropout=dropout)
        for (layers, width, batch), (rate, dropout) in points
    ]


def discrete_key(configuration: Configuration) -> tuple[int, int, int]:
    return configuration["num_layers"], configuration["hidden_size"], configuration["batch_size"]


def sampled_minima(evaluations: list[Evaluation]) -> list[dict]:
    groups: dict[tuple[int, int, int], list[Evaluation]] = {}
    for row in evaluations:
        groups.setdefault(discrete_key(row), []).append(row)
    minima = []
    for discrete, rows in groups.items():
        best = min(rows, key=lambda row: row["Q"])
        minima.append({"a": discrete, "evaluated_count": len(rows), "F_sampled": best["Q"], "best": best})
    return minima


def weighted_terms(row: Evaluation, reference: ReferenceMetrics) -> tuple[float, float, float]:
    constants = reference.e0, reference.T0, reference.N0
    return (
        calculate_q(row["error_rate"], 0, 0, *constants),
        calculate_q(0, row["training_time"], 0, *constants),
        calculate_q(0, 0, row["num_parameters"], *constants),
    )


def write_snapshot(path: Path, text: str) -> None:
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(text, encoding="utf-8", newline="")
    pending.replace(path)


def write_json(path: Path, payload: dict) -> None:
    write_snapshot(path, json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def run_demo(mode: str, *, results_dir: Path = RESULTS_DIR, evaluator: Evaluator | None = None) -> Path:
    configurations = build_configurations(mode)
    if evaluator is None:
        evaluator = ObjectiveEvaluator(epochs=EPOCHS, seed=TRAIN_SEED, use_cache=False)
    reference = evaluator.reference
    device = current_device()
    reference.check_compatibility(EPOCHS, device)
    if reference.seed != TRAIN_SEED:
        raise ValueError(f"Incompatible calibration seed: reference={reference.seed}, required={TRAIN_SEED}.")
    versions = library_versions()
    version_differences = {
        name: {"reference": reference.library_versions[name], "runtime": version}
        for name, version in versions.items()
        if version != reference.library_versions[name]
    }
    if version_differences:
        differences = ", ".join(
            f"{name} {values['reference']} -> {values['runtime']}"
            for name, values in version_differences.items()
        )
        print(f"Warning: library versions differ from calibration ({differences}); timings may not be comparable.", flush=True)

    run_dir = results_dir / uuid4().hex
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Results: {run_dir}", flush=True)
    summary = {
        "run_id": run_dir.name,
        "mode": mode,
        "planned_evaluations": len(configurations),
        "epochs": EPOCHS,
        "train_seed": TRAIN_SEED,
        "device": device,
        "mnist_split": {"seed": mnist.SPLIT_SEED, "train_size": mnist.TRAIN_SIZE, "validation_size": mnist.VALIDATION_SIZE},
        "reference_metrics": {
            "e0": reference.e0, "T0": reference.T0, "N0": reference.N0,
            "epochs": reference.epochs, "seed": reference.seed, "device": reference.device,
            "library_versions": dict(reference.library_versions),
        },
        "runtime_versions": versions,
        "version_differences": version_differences,
    }
    evaluations: list[Evaluation] = []
    for index, configuration in enumerate(configurations, start=1):
        print(
            f"[{index}/{len(configurations)}] a={discrete_key(configuration)}, "
            f"X=({configuration['learning_rate']:g}, {configuration['dropout']:g})",
            flush=True,
        )
        result = evaluator.evaluate(**configuration)
        metrics = result["metrics"]
        evaluations.append(Evaluation(
            **configuration, error_rate=metrics["error_rate"], training_time=metrics["training_time"],
            num_parameters=metrics["num_parameters"], Q=result["q"],
        ))
        table = StringIO(newline="")
        writer = csv.DictWriter(table, fieldnames=list(Evaluation.__annotations__), lineterminator="\n")
        writer.writeheader()
        writer.writerows(evaluations)
        write_snapshot(run_dir / "evaluations.csv", table.getvalue())
        minima = sampled_minima(evaluations)
        best = min(evaluations, key=lambda row: row["Q"])
        grid_best = next((group["best"] for group in minima if group["a"] == GRID_DISCRETE), None)
        summary.update(
            completed_evaluations=index, complete=index == len(configurations),
            F_sampled=minima, best_solution=best, grid_best=grid_best if mode == "grid" else None,
        )
        write_json(run_dir / "best_solution.json", best)
        write_json(run_dir / "summary.json", summary)
        write_snapshot(run_dir / "report.md", build_report(summary, evaluations, reference))
        print(f"  Q={result['q']:.8f}; best sampled Q={best['Q']:.8f}", flush=True)

    plot_results(run_dir, mode, evaluations)
    if mode == "grid" and grid_best is not None:
        print(
            f"Grid minimum for a={GRID_DISCRETE}: Q={grid_best['Q']:.8f}, "
            f"learning_rate={grid_best['learning_rate']:g}, dropout={grid_best['dropout']:g}",
            flush=True,
        )
    print(f"Best sampled solution: a={discrete_key(best)}, X={describe_x(best)}, Q={best['Q']:.8f}", flush=True)
    return run_dir


def describe_x(row: Configuration) -> str:
    return f"({row['learning_rate']:g}, {row['dropout']:g})"


def build_report(summary: dict, evaluations: list[Evaluation], reference: ReferenceMetrics) -> str:
    best = summary["best_solution"]
    rate_min, rate_max = CONTINUOUS_BOUNDS["learning_rate"]
    dropout_min, dropout_max = CONTINUOUS_BOUNDS["dropout"]
    status = "завершён" if summary["complete"] else "не завершён"
    lines = [
        f"# Демонстрация целевой функции Q на MNIST (`{summary['mode']}`)", "",
        "## Постановка задачи", "",
        "`Q(X,a) = 0.6·f1/e0 + 0.2·f2/T0 + 0.2·f3/N0`.",
        "Здесь f1 — доля ошибок на валидации, f2 — время обучения в секундах, "
        "f3 — число обучаемых параметров.", "",
        f"- `X = (learning_rate, dropout)` лежит в `[{rate_min:g}, {rate_max:g}] × [{dropout_min:g}, {dropout_max:g}]`.",
        f"- `a = (num_layers, hidden_size, batch_size)` принимает значения из "
        f"`{mnist.NUM_LAYERS} × {mnist.HIDDEN_SIZES} × {mnist.BATCH_SIZES}` "
        f"({len(DISCRETE_CONFIGURATIONS)} комбинаций).",
        "- Внутренняя задача: `F(a) = min_X Q(X,a)`. Внешняя задача: `min_a F(a)`.",
        "- `F_sampled(a)` — минимум только по фактически проверенным X при фиксированном a.", "",
        "## Условия эксперимента", "",
        f"- Калибровка: `e0 = {reference.e0:.10g}`, `T0 = {reference.T0:.10g} с`, `N0 = {reference.N0:g}`.",
        f"- Эпох: {summary['epochs']}; `train_seed = {summary['train_seed']}`; устройство: `{summary['device']}`.",
        f"- Фиксированное разбиение: {mnist.TRAIN_SIZE:,} для обучения и {mnist.VALIDATION_SIZE:,} для валидации "
        f"(`split_seed = {mnist.SPLIT_SEED}`). Официальная тестовая выборка не используется.",
        f"- Статус: {status}; оценено {len(evaluations)} из {summary['planned_evaluations']} точек.",
    ]
    if summary["version_differences"]:
        differences = "; ".join(
            f"{name}: {values['reference']} → {values['runtime']}"
            for name, values in summary["version_differences"].items()
        )
        lines.append(f"- Версии отличаются от калибровки ({differences}); особенно осторожно сравнивайте время обучения.")
    lines.extend([
        "", "## Оценённые конфигурации", "",
        "| № | num_layers | hidden_size | batch_size | learning_rate | dropout | error_rate | training_time, с | num_parameters | Q |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for index, row in enumerate(evaluations, start=1):
        layers, width, batch = discrete_key(row)
        lines.append(
            f"| {index} | {layers} | {width} | {batch} | {row['learning_rate']:g} | {row['dropout']:g} | "
            f"{row['error_rate']:.6f} | {row['training_time']:.3f} | {row['num_parameters']} | {row['Q']:.8f} |"
        )
    lines.extend([
        "", "## Минимумы по проверенным точкам", "",
        "| a | Проверено X | Лучшее X | F_sampled(a) |",
        "| --- | ---: | --- | ---: |",
    ])
    for group in summary["F_sampled"]:
        lines.append(f"| {group['a']} | {group['evaluated_count']} | {describe_x(group['best'])} | {group['F_sampled']:.8f} |")
    lines.extend([
        "", f"**Лучшее найденное Q = {best['Q']:.8f}** при `a = {discrete_key(best)}`, `X = {describe_x(best)}`.",
    ])
    grid_best = summary["grid_best"]
    if grid_best is not None:
        lines.append(
            f"Минимум среди проверенных узлов сетки при `a = {GRID_DISCRETE}`: "
            f"`Q = {grid_best['Q']:.8f}`, `X = {describe_x(grid_best)}`."
        )
    terms = weighted_terms(best, reference)
    lines.extend([
        "", f"Вклад ошибки, времени и числа параметров в Q победителя: "
        f"`{terms[0]:.8f} + {terms[1]:.8f} + {terms[2]:.8f}`.",
    ])
    if len(evaluations) > 1:
        runner_up = sorted(evaluations, key=lambda row: row["Q"])[1]
        if runner_up["Q"] == best["Q"]:
            lines.append("Несколько точек имеют одинаковое минимальное Q; показана первая из них по порядку оценок.")
        else:
            deltas = [term - other for term, other in zip(terms, weighted_terms(runner_up, reference))]
            lines.append(
                f"Относительно ближайшей альтернативы (`a = {discrete_key(runner_up)}`, "
                f"`X = {describe_x(runner_up)}`, `Q = {runner_up['Q']:.8f}`) выигрыш в Q равен "
                f"{runner_up['Q'] - best['Q']:.8f}. Разности взвешенных вкладов "
                f"(победитель минус альтернатива): ошибка {deltas[0]:+.8f}, время {deltas[1]:+.8f}, "
                f"параметры {deltas[2]:+.8f}. Отрицательные разности уменьшают Q, положительные — увеличивают."
            )
    lines.extend([
        "", "**Ограничение:** результат лучший только среди проверенных точек; "
        "ни точный минимум непрерывной задачи, ни глобальный минимум по всем 36 конфигурациям не установлены. "
        "Время обучения измерено один раз для каждой точки и может меняться при повторении.", "",
    ])
    return "\n".join(lines)


def plot_results(run_dir: Path, mode: str, evaluations: list[Evaluation]) -> None:
    from matplotlib.figure import Figure

    indices = list(range(1, len(evaluations) + 1))
    values = [row["Q"] for row in evaluations]
    labels = [
        f"{'ABC'[DEMO_DISCRETE.index(discrete_key(row))]}\n{row['learning_rate']:g}\n{row['dropout']:g}"
        for row in evaluations
    ]
    figure = Figure(figsize=(max(8, len(indices) * 0.85), 4.5), layout="constrained")
    axes = figure.subplots()
    bars = axes.bar(indices, values)
    axes.bar_label(bars, fmt="%.4f", padding=3)
    axes.margins(y=0.15)
    axes.set_xticks(indices, labels)
    axes.set(title="Q for each evaluation (A: 1/64/32, B: 2/128/64, C: 3/256/128)",
             xlabel="Configuration / learning_rate / dropout", ylabel="Q (lower is better)")
    figure.savefig(run_dir / "q_by_evaluation.png", dpi=150)

    figure = Figure(figsize=(7, 4), layout="constrained")
    axes = figure.subplots()
    axes.step(indices, list(accumulate(values, min)), where="post", marker="o")
    axes.set_xticks(indices)
    axes.set(title="Best sampled Q so far", xlabel="Evaluation number", ylabel="Best Q so far")
    axes.grid(alpha=0.3)
    figure.savefig(run_dir / "best_q_progress.png", dpi=150)

    if mode == "grid":
        grid = {
            (row["learning_rate"], row["dropout"]): row["Q"]
            for row in evaluations if discrete_key(row) == GRID_DISCRETE
        }
        matrix = [[grid[rate, dropout] for rate in GRID_RATES] for dropout in GRID_DROPOUTS]
        figure = Figure(figsize=(6, 4.5), layout="constrained")
        axes = figure.subplots()
        heatmap = axes.imshow(matrix, origin="lower", aspect="auto", cmap="viridis")
        axes.set_xticks(range(len(GRID_RATES)), [f"{rate:g}" for rate in GRID_RATES])
        axes.set_yticks(range(len(GRID_DROPOUTS)), [f"{dropout:.1f}" for dropout in GRID_DROPOUTS])
        axes.set(title=f"Sampled Q at a = {GRID_DISCRETE}", xlabel="learning_rate", ylabel="dropout")
        for row_index, row in enumerate(matrix):
            for column_index, value in enumerate(row):
                color = "black" if heatmap.norm(value) > 0.6 else "white"
                axes.text(column_index, row_index, f"{value:.5f}", ha="center", va="center", color=color)
        figure.colorbar(heatmap, ax=axes, label="Q")
        figure.savefig(run_dir / "q_heatmap.png", dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description="Demonstrate the MNIST objective using real training runs.")
    parser.add_argument("--mode", choices=("quick", "grid"), default="quick")
    args = parser.parse_args()
    try:
        run_demo(args.mode)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Completed evaluations remain in the run directory if created.\n")


if __name__ == "__main__":
    main()
