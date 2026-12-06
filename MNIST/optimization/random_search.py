"""Random Search over MNIST's mixed hyperparameter space."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import signal
import sys
from typing import Protocol
from uuid import uuid4

from .. import mnist_model as mnist
from ..objective import (
    BASELINE_HYPERPARAMETERS,
    CONTINUOUS_BOUNDS,
    REFERENCE_PATH,
    EvaluationResult,
    ObjectiveEvaluator,
    library_versions,
)
from .run_files import Configuration, Evaluation, checkpoint, read_history, read_summary, run_lock


RESULTS_DIR = REFERENCE_PATH.parent / "optimization" / "random_search"
FORMAT_VERSION = 1  # Includes the sampling order used for resuming a run.


@dataclass(frozen=True)
class SearchSettings:
    budget: int
    search_seed: int = 42
    train_seed: int = 42
    epochs: int = 8

    def __post_init__(self) -> None:
        if type(self.budget) is not int or self.budget < 1:
            raise ValueError("budget must be a positive integer.")
        if type(self.search_seed) is not int:
            raise ValueError("search_seed must be an integer.")
        if type(self.train_seed) is not int or self.train_seed != 42:
            raise ValueError("For this experiment train_seed must be 42.")
        mnist.validate_hyperparameters(
            **BASELINE_HYPERPARAMETERS, epochs=self.epochs, seed=self.train_seed,
        )


class Evaluator(Protocol):
    def evaluate(
        self, num_layers: int, hidden_size: int, learning_rate: float,
        batch_size: int, dropout: float,
    ) -> EvaluationResult: ...


def sample_configuration(rng: random.Random) -> Configuration:
    rate_min, rate_max = CONTINUOUS_BOUNDS["learning_rate"]
    layers = rng.choice(mnist.NUM_LAYERS)
    width = rng.choice(mnist.HIDDEN_SIZES)
    batch = rng.choice(mnist.BATCH_SIZES)
    rate = math.exp(rng.uniform(math.log(rate_min), math.log(rate_max)))
    return Configuration(
        num_layers=layers,
        hidden_size=width,
        batch_size=batch,
        learning_rate=max(rate_min, min(rate_max, rate)),  # Guard against float rounding at the bounds.
        dropout=rng.uniform(*CONTINUOUS_BOUNDS["dropout"]),
    )


def unique_configurations(seed: int) -> Iterator[Configuration]:
    rng = random.Random(seed)
    seen: set[Configuration] = set()
    while True:
        candidate = sample_configuration(rng)
        if candidate not in seen:
            seen.add(candidate)
            yield candidate


def new_run_directory(results_dir: Path = RESULTS_DIR) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = results_dir / f"{timestamp}_{uuid4().hex[:8]}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def run_search(
    run_dir: Path,
    settings: SearchSettings,
    *,
    resume: bool = False,
    new_budget: int | None = None,
    reference_path: Path = REFERENCE_PATH,
    evaluator: Evaluator | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> list[Evaluation]:
    """Evaluate the next unique points, optionally increasing a saved budget."""
    if new_budget is not None and not resume:
        raise ValueError("A budget increase requires an existing experiment.")
    run_dir.mkdir(parents=True, exist_ok=True)
    with run_lock(run_dir):
        snapshot = run_dir / "reference_metrics.json"
        if resume:
            saved = read_summary(run_dir)
            if saved["format_version"] != FORMAT_VERSION or saved["method"] != "random_search":
                raise ValueError("Unsupported Random Search experiment format.")
            if saved["settings"] != asdict(settings):
                raise ValueError("Resume must use the saved budget, epochs and seeds.")
            if saved["runtime_versions"] != library_versions():
                raise ValueError("Resume must use the original Python and library versions.")
            if saved["reference_metrics"] != json.loads(snapshot.read_bytes()):
                raise ValueError("The experiment's calibration snapshot has changed.")
            history = read_history(run_dir)
        else:
            reference = reference_path.read_bytes()
            with snapshot.open("xb") as handle:
                handle.write(reference)
            saved = {
                "format_version": FORMAT_VERSION,
                "method": "random_search",
                "run_id": run_dir.name,
                "settings": asdict(settings),
                "runtime_versions": library_versions(),
                "reference_metrics": json.loads(reference),
            }
            history = []
        if len(history) > settings.budget:
            raise ValueError("Saved history exceeds the saved budget.")

        budget_history = list(saved.get("budget_history", []))
        if new_budget is not None:
            extended_settings = replace(settings, budget=new_budget)
            if new_budget < len(history):
                raise ValueError("The new budget is below the number of completed evaluations.")
            if new_budget <= settings.budget:
                raise ValueError("The new budget must be greater than the saved budget.")
            budget_history.append({
                "previous_budget": settings.budget,
                "new_budget": new_budget,
                "completed_evaluations": len(history),
                "changed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })
            settings = extended_settings

        run_settings = asdict(settings)
        metadata = {key: saved[key] for key in (
            "format_version", "method", "run_id", "runtime_versions", "reference_metrics",
        )} | run_settings | {"settings": run_settings, "budget_history": budget_history}

        candidates = unique_configurations(settings.search_seed)
        best = math.inf
        for index, row in enumerate(history, start=1):
            improved = row.Q < best
            best = min(best, row.Q)
            if (
                row.configuration != next(candidates) or row.evaluation != index
                or not math.isfinite(row.Q) or row.Q < 0
                or row.best_Q_so_far != best or row.improved != improved
            ):
                raise ValueError(f"History does not match the saved search at evaluation {index}.")

        if new_budget is not None and evaluator is None:
            # Confirm runtime compatibility before committing the new budget.
            evaluator = ObjectiveEvaluator(snapshot, epochs=settings.epochs, seed=settings.train_seed)
        checkpoint(run_dir, metadata, history, "completed" if len(history) == settings.budget else "running")
        if len(history) == settings.budget:
            return history
        try:
            if evaluator is None:
                evaluator = ObjectiveEvaluator(snapshot, epochs=settings.epochs, seed=settings.train_seed)
            for index in range(len(history) + 1, settings.budget + 1):
                if stop_requested is not None and stop_requested():
                    break
                candidate = next(candidates)
                print(f"[{index}/{settings.budget}] {asdict(candidate)}", flush=True)
                result = evaluator.evaluate(**asdict(candidate))
                q = result["q"]
                if not math.isfinite(q) or q < 0:
                    raise ValueError(f"Evaluator returned an invalid Q: {q!r}.")
                improved = q < best
                best = min(best, q)
                history.append(Evaluation(
                    index, candidate, Q=q, best_Q_so_far=best, improved=improved, **result["metrics"],
                ))
                checkpoint(run_dir, metadata, history, "completed" if index == settings.budget else "running")
                print(f"  Q={q:.6f}  best={best:.6f}", flush=True)
        except KeyboardInterrupt:
            checkpoint(run_dir, metadata, history, "interrupted")
            return history
        except Exception as error:
            checkpoint(run_dir, metadata, history, "failed", error=str(error))
            raise

        if len(history) < settings.budget:
            checkpoint(run_dir, metadata, history, "interrupted")
        return history


def main() -> int:
    if any(arg == "--mode" or arg.startswith("--mode=") for arg in sys.argv[1:]):
        from .experiment import main as experiment_main

        return experiment_main(default_method="random_search")
    parser = argparse.ArgumentParser(description="Run, resume, extend or replot MNIST Random Search.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resume", type=Path, metavar="RUN_DIR")
    modes.add_argument("--extend-budget", type=Path, metavar="RUN_DIR",
                       help="Increase an experiment's total --budget and continue it.")
    modes.add_argument("--replot", type=Path, metavar="RUN_DIR")
    parser.add_argument("--budget", type=int, help="Total number of unique Q evaluations.")
    parser.add_argument("--search-seed", type=int)
    parser.add_argument("--train-seed", type=int, choices=(42,))
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()
    overrides = {
        name: getattr(args, name) for name in ("budget", "search_seed", "train_seed", "epochs")
        if getattr(args, name) is not None
    }

    try:
        if args.replot is not None:
            if overrides:
                parser.error("--replot uses settings saved in the run directory.")
            from .plots import replot

            print(f"Plots: {replot(args.replot)}")
            return 0
        if args.extend_budget is not None:
            if set(overrides) != {"budget"}:
                parser.error("--extend-budget requires --budget and keeps the original epochs and seeds.")
            run_dir = args.extend_budget
            settings = SearchSettings(**read_summary(run_dir)["settings"])
        elif args.resume is not None:
            settings = SearchSettings(**(read_summary(args.resume)["settings"] | overrides))
            run_dir = args.resume
        else:
            if args.budget is None:
                parser.error("--budget is required for a new experiment.")
            settings = SearchSettings(**overrides)
            run_dir = new_run_directory()

        new_budget = args.budget if args.extend_budget is not None else None
        target_budget = settings.budget if new_budget is None else new_budget
        stop = False

        def request_stop(signum: int, frame: object) -> None:
            nonlocal stop
            if not stop:
                stop = True
                print("\nStop requested. The current evaluation will be saved before exit.", file=sys.stderr, flush=True)

        print(f"Results: {run_dir.resolve()}", flush=True)
        previous_handler = signal.signal(signal.SIGINT, request_stop)
        try:
            history = run_search(
                run_dir, settings, resume=args.resume is not None or args.extend_budget is not None,
                new_budget=new_budget, stop_requested=lambda: stop,
            )
        finally:
            signal.signal(signal.SIGINT, previous_handler)

        if history:
            winner = min(history, key=lambda row: row.Q)
            print(f"Best Q={winner.Q:.6f} at evaluation {winner.evaluation}", flush=True)
            from .plots import replot

            print(f"Plots: {replot(run_dir)}")
        if len(history) < target_budget:
            print(f"Stopped after {len(history)}/{target_budget} evaluations.", flush=True)
            return 130
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
