"""Fixed baseline normalization and a shared scalar objective for MNIST search."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
import json
import math
from numbers import Real
from pathlib import Path
import platform
from types import MappingProxyType
from typing import TypedDict

import numpy as np
import torch
import torchvision

if __package__:
    from . import mnist_model as mnist
else:
    import mnist_model as mnist


REFERENCE_PATH = mnist.BASE_DIR / "results" / "reference_metrics.json"
CONTINUOUS_BOUNDS = MappingProxyType({
    "learning_rate": mnist.LEARNING_RATE_BOUNDS,
    "dropout": mnist.DROPOUT_BOUNDS,
})
# Tuple order: (num_layers, hidden_size, batch_size).
DISCRETE_CONFIGURATIONS = tuple(product(mnist.NUM_LAYERS, mnist.HIDDEN_SIZES, mnist.BATCH_SIZES))
BASELINE_HYPERPARAMETERS = MappingProxyType({
    "num_layers": 2,
    "hidden_size": 128,
    "learning_rate": 0.001,
    "batch_size": 64,
    "dropout": 0.2,
})


def _finite_nonnegative(name: str, value: Real, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number.")
    try:
        number = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite real number.") from error
    if not math.isfinite(number) or number < 0 or (positive and number == 0):
        requirement = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {requirement}.")
    return number


def calculate_q(
    error_rate: float,
    training_time: float,
    num_parameters: int | float,
    e0: float,
    T0: float,
    N0: float,
) -> float:
    """Return 0.6*f1/e0 + 0.2*f2/T0 + 0.2*f3/N0, to be minimized."""
    f1 = _finite_nonnegative("error_rate", error_rate)
    f2 = _finite_nonnegative("training_time", training_time)
    f3 = _finite_nonnegative("num_parameters", num_parameters)
    e0 = _finite_nonnegative("e0", e0, positive=True)
    T0 = _finite_nonnegative("T0", T0, positive=True)
    N0 = _finite_nonnegative("N0", N0, positive=True)
    q = 0.6 * (f1 / e0) + 0.2 * (f2 / T0) + 0.2 * (f3 / N0)
    if not math.isfinite(q):
        raise ValueError("Q is not finite; check metrics and normalization constants.")
    return q


def current_device() -> str:
    """Match the automatic device selection of mnist.objective_function."""
    return f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"


def library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "numpy": str(np.__version__),
    }


@dataclass(frozen=True)
class ReferenceMetrics:
    """An immutable snapshot of the calibration constants and its context."""

    e0: float
    T0: float
    N0: float
    epochs: int
    seed: int
    device: str
    library_versions: Mapping[str, str]

    def __post_init__(self) -> None:
        for name in ("e0", "T0", "N0"):
            object.__setattr__(self, name, _finite_nonnegative(name, getattr(self, name), positive=True))
        mnist.validate_hyperparameters(
            **BASELINE_HYPERPARAMETERS, epochs=self.epochs, seed=self.seed
        )
        object.__setattr__(self, "epochs", int(self.epochs))
        object.__setattr__(self, "seed", int(self.seed))
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("Calibration device must be a nonempty string.")
        required_versions = {"python", "torch", "torchvision", "numpy"}
        if (
            not isinstance(self.library_versions, Mapping)
            or not required_versions <= self.library_versions.keys()
            or any(not isinstance(value, str) or not value for value in self.library_versions.values())
        ):
            raise ValueError("Calibration must include Python, torch, torchvision and numpy versions.")
        object.__setattr__(self, "library_versions", MappingProxyType(dict(self.library_versions)))

    def check_compatibility(self, epochs: int, device: str) -> None:
        if self.epochs != epochs or self.device != device:
            raise ValueError(
                "Incompatible calibration: "
                f"reference epochs={self.epochs}, device={self.device}; "
                f"requested epochs={epochs}, device={device}. "
                "Use matching experiment settings or a separately calibrated reference file."
            )


def save_reference_metrics(
    reference: ReferenceMetrics, path: str | Path = REFERENCE_PATH
) -> None:
    """Create a reference file exclusively; never overwrite existing constants."""
    payload = {
        "e0": reference.e0,
        "T0": reference.T0,
        "N0": reference.N0,
        "epochs": reference.epochs,
        "seed": reference.seed,
        "device": reference.device,
        "library_versions": dict(reference.library_versions),
    }
    serialized = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(serialized)


def load_reference_metrics(path: str | Path = REFERENCE_PATH) -> ReferenceMetrics:
    """Read and validate a calibration; loading never triggers training."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Calibration not found: {path}. Run python -m MNIST.objective calibrate first."
        ) from error
    try:
        return ReferenceMetrics(**payload)
    except TypeError as error:
        raise ValueError("Invalid reference metrics file: missing or unexpected fields.") from error


def calibrate_reference(path: str | Path = REFERENCE_PATH) -> ReferenceMetrics:
    """Train the fixed baseline for 8 epochs with seed 42, then save once."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Calibration already exists: {path}. Choose a new --output path.")
    device = current_device()
    metrics = mnist.objective_function(**BASELINE_HYPERPARAMETERS, epochs=8, seed=42)
    reference = ReferenceMetrics(
        e0=metrics["error_rate"], T0=metrics["training_time"], N0=metrics["num_parameters"],
        epochs=8, seed=42, device=device, library_versions=library_versions(),
    )
    reference.check_compatibility(8, current_device())
    save_reference_metrics(reference, path)
    return reference


class EvaluationResult(TypedDict):
    hyperparameters: dict[str, int | float]
    metrics: mnist.ObjectiveResult
    q: float


class ObjectiveEvaluator:
    """Sequential evaluation with a fixed reference, epoch budget and seed.

    The cache belongs to this evaluator. num_trainings counts completed calls
    to objective_function, excluding cache hits and the separate calibration.
    """

    def __init__(
        self,
        reference_path: str | Path = REFERENCE_PATH,
        *,
        epochs: int = 8,
        seed: int = 42,
        use_cache: bool = True,
    ) -> None:
        mnist.validate_hyperparameters(**BASELINE_HYPERPARAMETERS, epochs=epochs, seed=seed)
        if not isinstance(use_cache, bool):
            raise ValueError("use_cache must be a bool.")
        self._reference = load_reference_metrics(reference_path)
        self._reference.check_compatibility(epochs, current_device())
        self._epochs = int(epochs)
        self._seed = int(seed)
        self._use_cache = use_cache
        self._num_trainings = 0
        self._cache: dict[tuple[int, int, str, int, str], EvaluationResult] = {}

    @property
    def reference(self) -> ReferenceMetrics:
        return self._reference

    @property
    def epochs(self) -> int:
        return self._epochs

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def num_trainings(self) -> int:
        return self._num_trainings

    def evaluate(
        self,
        num_layers: int,
        hidden_size: int,
        learning_rate: float,
        batch_size: int,
        dropout: float,
    ) -> EvaluationResult:
        mnist.validate_hyperparameters(
            num_layers, hidden_size, learning_rate, batch_size, dropout, self.epochs, self.seed
        )
        self.reference.check_compatibility(self.epochs, current_device())
        # Preserve every binary64 bit; normalize signed zero only (0.0 == -0.0).
        learning_rate = float(learning_rate)
        dropout = float(dropout) if dropout != 0 else 0.0
        parameters = {
            "num_layers": int(num_layers), "hidden_size": int(hidden_size),
            "learning_rate": learning_rate, "batch_size": int(batch_size), "dropout": dropout,
        }
        key = (int(num_layers), int(hidden_size), learning_rate.hex(), int(batch_size), dropout.hex())
        if self._use_cache and key in self._cache:
            return deepcopy(self._cache[key])

        metrics = mnist.objective_function(**parameters, epochs=self.epochs, seed=self.seed)
        self._num_trainings += 1
        q = calculate_q(
            metrics["error_rate"], metrics["training_time"], metrics["num_parameters"],
            self.reference.e0, self.reference.T0, self.reference.N0,
        )
        result: EvaluationResult = {"hyperparameters": parameters, "metrics": metrics, "q": q}
        if self._use_cache:
            self._cache[key] = deepcopy(result)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate the fixed MNIST objective reference.")
    parser.add_argument("command", choices=("calibrate",))
    parser.add_argument("--output", type=Path, default=REFERENCE_PATH)
    args = parser.parse_args()
    try:
        reference = calibrate_reference(args.output)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    print(f"Calibration saved to: {args.output}")
    print(f"e0={reference.e0}, T0={reference.T0}, N0={reference.N0}")


if __name__ == "__main__":
    main()
