"""Shared execution, replay and CLI for all three hyperparameter search methods."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from io import StringIO
import json
import math
from pathlib import Path
import signal
import sys
from time import perf_counter
from typing import Callable, Protocol
from uuid import uuid4

from ..mnist_model import BASE_DIR
from ..objective import EvaluationResult, ObjectiveEvaluator, ReferenceMetrics, library_versions
from .debug import DebugEvaluator, FUNCTIONS, OPTIMUM, OPTIMUM_Q, DebugResult
from .profiles import PROFILES
from .run_files import Configuration, Evaluation, run_lock, write_json, write_text
from .strategies import GeneticSettings, HybridSettings, HYBRID_VARIANTS, METHODS, genetic_requests, hybrid_requests, random_requests

RESULTS = BASE_DIR / "results" / "optimization"
VERSION = 2  # The request stream must be reproducible with this version.


class Evaluator(Protocol):
    def evaluate(
        self, num_layers: int, hidden_size: int, learning_rate: float, batch_size: int, dropout: float,
    ) -> EvaluationResult | DebugResult: ...


@dataclass(frozen=True)
class Experiment:
    method: str
    budget: int
    seed: int = 42
    mode: str = "debug"
    function: str = "quadratic"
    genetic: GeneticSettings = field(default_factory=GeneticSettings)
    hybrid: HybridSettings = field(default_factory=HybridSettings)

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"Unknown method: {self.method}.")
        if type(self.budget) is not int or self.budget < 1:
            raise ValueError("Budget must be a positive integer.")
        if type(self.seed) is not int:
            raise ValueError("Seed must be an integer.")
        if self.mode not in ("debug", *PROFILES):
            raise ValueError("Supported modes are debug, smoke and research.")
        if self.function not in FUNCTIONS:
            raise ValueError(f"Unknown DEBUG function: {self.function}.")
        if self.mode != "debug" and self.function != "quadratic":
            raise ValueError("Synthetic functions can only be used in DEBUG.")
        if self.method != "nelder_mead" and self.hybrid != HybridSettings():
            raise ValueError("Hybrid settings are only applicable to Nelder–Mead.")

    @classmethod
    def from_saved(cls, data: dict) -> Experiment:
        return cls(**(data | {
            "genetic": GeneticSettings(**data["genetic"]), "hybrid": HybridSettings(**data.get("hybrid", {})),
        }))

    def path(self, root: Path = RESULTS) -> Path:
        task = root / self.mode
        if self.mode == "debug":
            task /= self.function
        identifier = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
        return task / self.method / identifier


def strategy_metadata(settings: Experiment) -> dict:
    if settings.method == "nelder_mead":
        return {"method": settings.method, **settings.hybrid.metadata()}
    if settings.method == "genetic":
        return {"method": settings.method, "version": 1, **asdict(settings.genetic)}
    return {"method": settings.method, "version": 1}


def new_state(settings: Experiment, reference_path: Path | None) -> dict:
    reference = None
    if settings.mode == "debug":
        if reference_path is not None:
            raise ValueError("DEBUG does not use a calibration file.")
    else:
        profile = PROFILES[settings.mode]
        path = reference_path if reference_path is not None else profile.reference_path
        try:
            reference = json.loads(path.read_bytes())
        except FileNotFoundError as error:
            raise FileNotFoundError(f"Calibration not found: {path}. "
                                    f"Run python -m MNIST.objective calibrate --profile {settings.mode}.") from error
        check_calibration(reference, settings.mode)
    return {
        "format_version": VERSION,
        "settings": asdict(settings),
        "runtime_versions": library_versions(),
        "strategy": strategy_metadata(settings),
        "reference": reference,
        "known_optimum": {"configuration": OPTIMUM, "q": OPTIMUM_Q} if settings.mode == "debug" else None,
        "evaluations": [],
        "status": "running",
    }


def check_calibration(reference: dict, mode: str) -> None:
    calibration = ReferenceMetrics(**reference)
    calibration.check_profile(mode)
    if calibration.epochs != PROFILES[mode].epochs:
        raise ValueError(f"{mode.upper()} requires {PROFILES[mode].epochs} epochs in its calibration.")


def read_state(run_dir: Path) -> dict:
    return json.loads((run_dir / "state.json").read_text(encoding="utf-8"))


def research_rows(rows: list[dict]) -> list[Evaluation]:
    return [
        Evaluation(row["evaluation"], Configuration(**row["configuration"]), **row["metrics"], Q=row["q"],
                   best_Q_so_far=row["best_q"], improved=row["improved"])
        for row in rows
    ]


def export_results(run_dir: Path, state: dict) -> dict[str, str]:
    settings = state["settings"]
    mode, method = settings["mode"], settings["method"]
    rows = state["evaluations"]
    winner = min(rows, key=lambda row: row["q"], default=None)
    summary = {key: value for key, value in state.items() if key != "evaluations"}
    errors = {}

    def publish(writer, name: str, content) -> None:
        try:
            writer(run_dir / name, content)
        except OSError as error:
            errors[name] = str(error)

    summary.update(
        mode=mode.upper(), run_id=run_dir.name, completed_evaluations=len(rows),
        remaining_budget=settings["budget"] - len(rows), best_solution=winner,
        improvements=[row["evaluation"] for row in rows if row["improved"]],
    )
    trace = state["trace"]
    if method == "nelder_mead":
        slices = trace["simplices"]
        summary["discrete_coverage"] = {
            "screened": len(trace["screening"]), "total_discrete": 36,
            "local_started": len({tuple(row["configuration"][key] for key in ("num_layers", "hidden_size", "batch_size"))
                                  for row in rows if "slice" in row["context"]}),
            "local_completed": len({tuple(item["a"]) for item in slices if item["complete"]}),
        }
    publish(write_json, "best_solution.json", winner)
    if method == "genetic":
        publish(write_json, "generation_history.json", {"generations": trace["generations"]})
    elif method == "nelder_mead":
        publish(write_json, "simplex_history.json", trace)

    records = StringIO(newline="")
    columns = ["mode", "evaluation", *Configuration.__dataclass_fields__, "Q", "best_Q_so_far", "improved"]
    if mode == "debug":
        metric_keys = ["offset", "learning_rate", "dropout", "discrete_penalty"]
        if settings["function"] == "multimodal":
            metric_keys.append("oscillations")
        metric_columns = {key: f"component_{key}" for key in metric_keys}
        columns += list(metric_columns.values())
    else:
        metric_columns = {key: key for key in ("error_rate", "accuracy", "training_time", "num_parameters")}
        columns += list(metric_columns.values())
    writer = csv.DictWriter(records, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        metrics = row["components"] if mode == "debug" else row["metrics"]
        writer.writerow({
            "mode": mode.upper(), "evaluation": row["evaluation"], **row["configuration"],
            "Q": row["q"], "best_Q_so_far": row["best_q"], "improved": row["improved"],
            **{column: metrics[key] for key, column in metric_columns.items()},
        })
    publish(write_text, "evaluations.csv", records.getvalue())

    labels = {"running": "выполняется", "completed": "завершён", "interrupted": "прерван", "failed": "ошибка"}
    lines = [
        f"# {mode.upper()} · {method} · {run_dir.name}", "",
        f"Статус: **{labels[state['status']]}**. Бюджет: {len(rows)} / {settings['budget']} уникальных вычислений. "
        f"Seed алгоритма: {settings['seed']}.",
        f"Попаданий в кеш: {state['cache']['hits']}. Вызовов оценщика: {len(rows)}.", "",
    ]
    if mode == "debug":
        lines += [f"Синтетическая функция: `{settings['function']}`. Известный минимум Q_debug = {OPTIMUM_Q}. "
                  "Точность и время обучения нейросети в этом режиме не измеряются.", ""]
    else:
        profile = PROFILES[mode]
        lines += [f"Оценка на валидационной выборке MNIST. Обучающих изображений: {profile.train_size}, "
                  f"seed обучения: 42, эпох: {profile.epochs}.", ""]
    if winner:
        lines += [f"Лучшее найденное **Q = {winner['q']:.8f}**, оценка №{winner['evaluation']}.",
                  f"Параметры: `{winner['configuration']}`.", ""]
    if "discrete_coverage" in summary:
        info = summary["discrete_coverage"]
        strategy = state["strategy"]
        lines += [
            f"Стратегия: `{strategy['variant']}`, версия {strategy['version']}. "
            f"Случайных повторных стартов за проход: {strategy['random_restarts']['count']}.",
            f"Проверено в центре: {info['screened']} из {info['total_discrete']} дискретных конфигураций. "
            f"Локальный поиск начат для {info['local_started']}, завершён хотя бы один локальный проход для "
            f"{info['local_completed']}. Локальный проход даёт приближение к F(a).", "",
        ]
    if "error" in state:
        lines += [f"Ошибка: {state['error']}", ""]
    publish(write_text, "report.md", "\n".join(lines))
    summary["export_errors"] = dict(errors)
    publish(write_json, "summary.json", summary)
    return errors


def run_experiment(
    run_dir: Path, settings: Experiment, *, resume: bool = False,
    evaluator: Evaluator | None = None, stop_requested: Callable[[], bool] | None = None,
    reference_path: Path | None = None,
    before_evaluation: Callable[[Configuration], bool] | None = None,
    after_evaluation: Callable[[dict, float], None] | None = None,
) -> dict:
    """Replay cached scores on resume. Only new points are sent to the evaluator."""
    if resume and reference_path is not None:
        raise ValueError("Resume uses the calibration snapshot from the original experiment.")
    if not resume:
        state = new_state(settings, reference_path)
        run_dir.mkdir(parents=True, exist_ok=False)
    with run_lock(run_dir):
        state_path = run_dir / "state.json"
        snapshot = run_dir / "reference_metrics.json"
        if resume:
            state = read_state(run_dir)
            if state["format_version"] != VERSION or Experiment.from_saved(state["settings"]) != settings:
                raise ValueError("Resume requires the original method, budget, seed and options.")
            if state.get("strategy", strategy_metadata(settings)) != strategy_metadata(settings):
                raise ValueError("The saved strategy version or restart settings differ.")
            if state["runtime_versions"] != library_versions():
                raise ValueError("Resume requires the original Python and library versions.")
            if settings.mode != "debug":
                if json.loads(snapshot.read_bytes()) != state["reference"]:
                    raise ValueError("The experiment's calibration snapshot has changed.")
                check_calibration(state["reference"], settings.mode)
            elif state["reference"] is not None or snapshot.exists():
                raise ValueError("DEBUG does not use a calibration file.")
        else:
            if settings.mode != "debug":
                write_json(snapshot, state["reference"], durable=True)
        state.update(settings=asdict(settings), strategy=strategy_metadata(settings))
        initial = list(state["evaluations"])
        if len(initial) > settings.budget:
            raise ValueError("Saved history exceeds the budget.")
        trace: dict = {}
        if settings.method == "random_search":
            stream = random_requests(settings.seed)
        elif settings.method == "genetic":
            stream = genetic_requests(settings.seed, settings.genetic, trace)
        else:
            stream = hybrid_requests(settings.seed, trace, settings.hybrid)
        request = next(stream)
        cache: dict[Configuration, float] = {}
        hits = 0
        best = math.inf

        def save(status: str, *, error: str | None = None) -> None:
            state.update(status=status, trace=trace, cache={"hits": hits, "unique": len(state["evaluations"]),
                                                           "requests": hits + len(state["evaluations"])})
            state.pop("error", None)
            if error is not None:
                state["error"] = error
            write_json(state_path, state, durable=True)
            errors = export_results(run_dir, state)
            if errors != state.get("export_errors", {}):
                state["export_errors"] = errors
                if errors:
                    print(f"Checkpoint saved in {state_path}; exports pending: {', '.join(errors)}. "
                          "Unlock the files and use --resume to regenerate them.", file=sys.stderr)
                write_json(state_path, state, durable=True)

        # Replay before mutating files, including implicit cache hits between evaluations.
        for number, row in enumerate(initial, start=1):
            while request.candidate in cache:
                hits += 1
                request = stream.send(cache[request.candidate])
            if request.candidate != Configuration(**row["configuration"]) or row["evaluation"] != number:
                raise ValueError(f"History does not match the strategy at evaluation {number}.")
            score = row["q"]
            if not math.isfinite(score) or score < 0 or row["improved"] != (score < best):
                raise ValueError(f"Invalid cached score at evaluation {number}.")
            best = min(best, score)
            if row["best_q"] != best:
                raise ValueError(f"Invalid best score at evaluation {number}.")
            cache[request.candidate] = score
            request = stream.send(score)

        if len(initial) == settings.budget:
            save("completed")
            return state
        save("running")
        try:
            if evaluator is None:
                if settings.mode == "debug":
                    evaluator = DebugEvaluator(settings.function)
                else:
                    evaluator = ObjectiveEvaluator(snapshot, epochs=PROFILES[settings.mode].epochs,
                                                   seed=42, profile=settings.mode)
            while len(cache) < settings.budget:
                if stop_requested is not None and stop_requested():
                    break
                if request.candidate in cache:
                    hits += 1
                    request = stream.send(cache[request.candidate])
                    continue
                if before_evaluation is not None and not before_evaluation(request.candidate):
                    break
                evaluation_started = perf_counter()
                score_data = evaluator.evaluate(**asdict(request.candidate))
                score = score_data["q"]
                if not math.isfinite(score) or score < 0:
                    raise ValueError("Objective returned an invalid score.")
                payload = ({"components": score_data["components"]} if settings.mode == "debug" else
                           {"metrics": score_data["metrics"]})
                improved = score < best
                best = min(best, score)
                state["evaluations"].append({
                    "evaluation": len(cache) + 1, "configuration": asdict(request.candidate), "q": score,
                    "best_q": best, "improved": improved,
                    "context": {key: list(value) if isinstance(value, tuple) else value
                                for key, value in request.context.items()},
                    **payload,
                })
                cache[request.candidate] = score
                request = stream.send(score)
                save("completed" if len(cache) == settings.budget else "running")
                if after_evaluation is not None:
                    after_evaluation(state["evaluations"][-1], perf_counter() - evaluation_started)
        except KeyboardInterrupt:
            return_state = "interrupted"
        except OSError:
            # A failed write must not mask the error or discard the last published checkpoint.
            raise
        except Exception as error:
            save("failed", error=str(error))
            raise
        else:
            return_state = "completed" if len(cache) == settings.budget else "interrupted"
        save(return_state)
        return state


def main(argv: list[str] | None = None, *, default_method: str | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run or resume an MNIST optimization experiment.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resume", type=Path)
    modes.add_argument("--replot", type=Path)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--mode", choices=("debug", *PROFILES))
    parser.add_argument("--function", choices=FUNCTIONS)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--search-seed", type=int)
    parser.add_argument("--population", type=int)
    parser.add_argument("--crossover", type=float)
    parser.add_argument("--mutation", type=float)
    parser.add_argument("--tournament", type=int)
    parser.add_argument("--elite", type=int)
    parser.add_argument("--nm-variant", choices=HYBRID_VARIANTS)
    parser.add_argument("--nm-screen-batch", type=int)
    parser.add_argument("--nm-restarts", type=int)
    parser.add_argument("--nm-local-steps", type=int)
    args = parser.parse_args(argv)
    ga_options = {key: getattr(args, key) for key in asdict(GeneticSettings()) if getattr(args, key) is not None}
    hybrid_options = {key: getattr(args, f"nm_{key}") for key in asdict(HybridSettings())
                      if getattr(args, f"nm_{key}") is not None}
    custom = (args.function, args.budget, args.search_seed, *ga_options.values(), *hybrid_options.values())
    try:
        if args.replot is not None or args.resume is not None:
            if any(value is not None for value in custom):
                parser.error("--resume and --replot use the settings stored in the experiment.")
            run_dir = args.resume or args.replot
            state = read_state(run_dir)
            settings = Experiment.from_saved(state["settings"])
            if any(method is not None and method != settings.method for method in (args.method, default_method)):
                parser.error("The requested method differs from the saved experiment.")
            if args.mode is not None and args.mode != settings.mode:
                parser.error("The requested mode differs from the saved experiment.")
        else:
            if args.budget is None or (args.method is None and default_method is None):
                parser.error("A new run requires a method and --budget.")
            method = args.method or default_method
            if ((default_method is not None and method != default_method) or (ga_options and method != "genetic")
                    or (hybrid_options and method != "nelder_mead")):
                parser.error("Method and options do not match this entry point.")
            if args.function is not None and (args.mode or "debug") != "debug":
                parser.error("--function selects a synthetic objective and is only valid in DEBUG.")
            settings = Experiment(method, args.budget, args.search_seed if args.search_seed is not None else 42,
                                  args.mode or "debug", args.function or "quadratic", GeneticSettings(**ga_options),
                                  HybridSettings(**hybrid_options))
            run_dir = settings.path()
        from .comparison_plots import plot_experiment

        if args.replot is not None:
            print(f"Plots: {plot_experiment(run_dir)}")
            return 0
        print(f"{settings.mode.upper()} · {settings.method} · {run_dir.resolve()}", flush=True)
        stop = False

        def request_stop(signum: int, frame: object) -> None:
            nonlocal stop
            stop = True

        previous = signal.signal(signal.SIGINT, request_stop)
        try:
            state = run_experiment(run_dir, settings, resume=args.resume is not None, stop_requested=lambda: stop)
        finally:
            signal.signal(signal.SIGINT, previous)
        if state["evaluations"]:
            best = min(row["q"] for row in state["evaluations"])
            print(f"Best {settings.mode.upper()} Q={best:.8f}; evaluations={len(state['evaluations'])}/{settings.budget}")
            print(f"Plots: {plot_experiment(run_dir)}")
        return 0 if state["status"] == "completed" else 130
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
