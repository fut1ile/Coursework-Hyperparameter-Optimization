"""Run DEBUG-only paired benchmarks or compare completed experiments."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
from io import StringIO
import math
from pathlib import Path
from uuid import uuid4

import numpy as np

from .comparison_plots import comparison_figures, method_label
from .debug import FUNCTIONS, OPTIMUM_Q
from .experiment import Experiment, RESULTS, check_calibration, read_state, run_experiment, strategy_metadata
from .run_files import read_history, read_summary, write_json, write_text
from .strategies import HYBRID_VARIANTS, METHODS, HybridSettings


def read_comparison_run(run_dir: Path) -> dict:
    if (run_dir / "state.json").exists():
        return read_state(run_dir)
    summary = read_summary(run_dir)
    original = summary["settings"]
    if summary["method"] != "random_search" or original["epochs"] != 8 or original["train_seed"] != 42:
        raise ValueError(f"Unsupported legacy research run: {run_dir}")
    rows = read_history(run_dir)
    return {
        "settings": {"method": "random_search", "mode": "research", "function": "quadratic",
                     "seed": original["search_seed"], "budget": original["budget"]},
        "status": summary["status"], "reference": summary["reference_metrics"],
        "runtime_versions": summary["runtime_versions"], "trace": {},
        "cache": {"hits": None},  # The legacy format did not record cache statistics.
        "strategy": {"method": "random_search", "version": 1},
        "evaluations": [
            {"evaluation": row.evaluation, "configuration": asdict(row.configuration),
             "q": row.Q, "best_q": row.best_Q_so_far}
            for row in rows
        ],
    }


def compare(directory: Path, run_dirs: list[Path], target: float) -> dict:
    if not math.isfinite(target) or target < 0:
        raise ValueError("The target must be finite and nonnegative.")
    if not run_dirs:
        raise ValueError("Supply completed run directories to compare.")
    states = [read_comparison_run(path) for path in run_dirs]
    original = states[0]["settings"]
    mode, function, budget = (original[key] for key in ("mode", "function", "budget"))
    series: dict[str, dict[int, list[float]]] = {}
    strategies: dict[str, dict] = {}
    rows = []
    best_configurations: dict[str, dict] = {}
    for path, state in zip(run_dirs, states):
        options = state["settings"]
        if (options["mode"], options["function"], options["budget"]) != (mode, function, budget):
            raise ValueError("Compare the same mode, objective and budget.")
        if state["reference"] != states[0]["reference"]:
            raise ValueError("Comparisons require identical reference calibration.")
        if mode == "debug":
            if state["reference"] is not None:
                raise ValueError("DEBUG cannot contain a calibration.")
        else:
            check_calibration(state["reference"], mode)
            if state["runtime_versions"] != states[0]["runtime_versions"]:
                raise ValueError("MNIST comparisons require matching Python and library versions.")
        if state["status"] != "completed" or len(state["evaluations"]) != budget:
            raise ValueError(f"Experiment is incomplete: {path}")
        method, seed = options["method"], options["seed"]
        strategy = state["strategy"] if "strategy" in state else strategy_metadata(Experiment.from_saved(options))
        group = f"{method}:{strategy['variant']}" if method == "nelder_mead" else method
        if strategies.setdefault(group, strategy) != strategy:
            raise ValueError(f"Different strategy versions or restart settings for {group}; compare separately.")
        paired = series.setdefault(group, {})
        if seed in paired:
            raise ValueError(f"Duplicate run for {method}, seed {seed}.")
        evaluations = state["evaluations"]
        paired[seed] = [row["best_q"] for row in evaluations]
        winner = min(evaluations, key=lambda row: row["q"])
        hit = next((row["evaluation"] for row in evaluations if row["best_q"] <= target), None)
        row = {
            "mode": mode.upper(), "method": method, "group": group, "seed": seed, "budget": budget, "best_q": winner["q"],
            "best_evaluation": winner["evaluation"], "evaluations_to_target": hit,
            "cache_hits": state["cache"]["hits"], **winner["configuration"],
        }
        rows.append(row)
        if group not in best_configurations or winner["q"] < best_configurations[group]["best_q"]:
            best_configurations[group] = row
    seeds = set(next(iter(series.values())))
    if len(series) < 2 or any(set(group_seeds) != seeds for group_seeds in series.values()):
        raise ValueError("Provide at least two methods or variants with the same set of seeds.")
    groups = sorted(series, key=lambda group: (METHODS.index(group.split(":")[0]), group))

    directory.mkdir(parents=True, exist_ok=False)
    stats = {}
    lines = [
        f"# {mode.upper()} · Сравнение стратегий", "",
        f"Бюджет: {budget} уникальных вычислений на метод и seed. Порог: Q ≤ {target:g}.",
        f"Seed: {', '.join(map(str, sorted(seeds)))}.", "",
    ]
    if mode == "debug":
        lines += [f"Функция: `{function}`. Известный минимум Q_debug = {OPTIMUM_Q}. "
                  "Результаты характеризуют синтетическую задачу.", ""]
    lines += [
        "| Метод | Медиана Q | Q₁–Q₃ | Достигли порога | Медиана оценок среди достигших |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for method in groups:
        group = [row for row in rows if row["group"] == method]
        q1, median, q3 = (float(value) for value in np.quantile([row["best_q"] for row in group], [.25, .5, .75]))
        hits = [row["evaluations_to_target"] for row in group if row["evaluations_to_target"] is not None]
        median_hit = float(np.median(hits)) if hits else None
        stats[method] = {"q1": q1, "median": median, "q3": q3, "hits": len(hits), "runs": len(group),
                         "median_evaluations_to_target_if_reached": median_hit}
        hit_text = f"{median_hit:g}" if median_hit is not None else "—"
        lines.append(f"| {method_label(method)} | {median:.8f} | {q1:.8f}–{q3:.8f} | {len(hits)}/{len(group)} | {hit_text} |")
    lines += ["", "## Лучшие найденные конфигурации", "",
              "| Метод | Seed | Q | Слои | Ширина | Батч | learning_rate | dropout |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for method in groups:
        best = best_configurations[method]
        lines.append(
            f"| {method_label(method)} | {best['seed']} | {best['best_q']:.8f} | {best['num_layers']} | "
            f"{best['hidden_size']} | {best['batch_size']} | {best['learning_rate']:.9g} | {best['dropout']:.7g} |"
        )
    lines += ["", "Обозначения на графиках: диапазон Q₁–Q₃ показывает разброс между seed, "
              "пустой маркер означает, что порог не достигнут в пределах бюджета.", ""]
    csv_contents = StringIO(newline="")
    writer = csv.DictWriter(csv_contents, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_text(directory / "scores.csv", csv_contents.getvalue())
    write_text(directory / "report.md", "\n".join(lines))
    summary = {"mode": mode.upper(), "function": function if mode == "debug" else None,
               "budget": budget, "target": target, "statistics": stats, "best_configurations": best_configurations,
               "strategies": strategies,
               "runs": [{"path": str(path.resolve()), **row} for path, row in zip(run_dirs, rows)]}
    write_json(directory / "summary.json", summary)
    comparison_figures(directory, series, rows, budget, target, states)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an analytic DEBUG benchmark, or compare saved runs.")
    parser.add_argument("--function", choices=(*FUNCTIONS, "all"))
    parser.add_argument("--compare", type=Path, nargs="+")
    parser.add_argument("--budget", type=int, default=150)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 42])
    parser.add_argument("--target", type=float, default=.23)
    parser.add_argument("--nm-variants", nargs="+", choices=HYBRID_VARIANTS, default=["screen_all"])
    args = parser.parse_args(argv)
    root = RESULTS / "comparisons" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8])
    try:
        if args.compare:
            if args.function is not None:
                parser.error("--compare takes the objective from the saved runs.")
            compare(root, args.compare, args.target)
            print(root)
            return 0
        if not math.isfinite(args.target) or args.target < 0:
            raise ValueError("The target must be finite and nonnegative.")
        if len(set(args.seeds)) != len(args.seeds) or len(set(args.nm_variants)) != len(args.nm_variants):
            raise ValueError("Benchmark seeds and variants must be distinct.")
        functions = FUNCTIONS if args.function == "all" else (args.function or "quadratic",)
        for function in functions:
            paths = []
            methods = [(method, variant) for method in METHODS
                       for variant in (args.nm_variants if method == "nelder_mead" else ("screen_all",))]
            for method, variant in methods:
                for seed in args.seeds:
                    options = Experiment(method, args.budget, seed, "debug", function, hybrid=HybridSettings(variant))
                    path = options.path()
                    state = run_experiment(path, options)
                    if state["status"] != "completed":
                        return 130
                    print(f"DEBUG {function} {method} {variant if method == 'nelder_mead' else ''} seed={seed}: "
                          f"Q={state['evaluations'][-1]['best_q']:.8f} · {path.name}", flush=True)
                    paths.append(path)
            compare(root / function, paths, args.target)
        print(f"Comparison: {root}", flush=True)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
