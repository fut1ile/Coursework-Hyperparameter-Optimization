"""Fixed baseline normalization and a shared scalar objective for MNIST search."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
import json
import math
from numbers import Real
import os
from pathlib import Path
import platform
from statistics import mean, median
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import TypedDict

import numpy as np
import torch
import torchvision

if __package__:
    from . import mnist_model as mnist
    from .optimization.profiles import PROFILES, RESEARCH, SMOKE_SUBSET_VERSION, load_smoke_data
else:
    import mnist_model as mnist
    from optimization.profiles import PROFILES, RESEARCH, SMOKE_SUBSET_VERSION, load_smoke_data


REFERENCE_PATH = RESEARCH.reference_path
CALIBRATION_RUNS = 3
BASELINE_EPOCHS = 8
BASELINE_SEED = 42
CALIBRATION_CPU_THREADS = 6
CALIBRATION_INTEROP_THREADS = 6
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


def _configure_cpu_threads(intra_op: int, inter_op: int) -> None:
    if torch.get_num_interop_threads() != inter_op:
        try:
            torch.set_num_interop_threads(inter_op)
        except RuntimeError as error:
            raise RuntimeError(
                f"Calibration requires {inter_op} inter-op threads. "
                "Start a fresh Python process and configure the evaluator before running PyTorch work."
            ) from error
    torch.set_num_threads(intra_op)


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
    cpu_threads: int | None = None
    interop_threads: int | None = None
    training_settings: Mapping[str, str | int | float | bool | None] | None = None
    runs: tuple[Mapping[str, int | float], ...] = ()
    profile: str = "research"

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
        if (self.cpu_threads is None) != (self.interop_threads is None):
            raise ValueError("Calibration must specify both intra-op and inter-op thread counts.")
        for name in ("cpu_threads", "interop_threads"):
            count = getattr(self, name)
            if count is not None and (type(count) is not int or count < 1):
                raise ValueError(f"{name} must be a positive integer.")
        if self.training_settings is not None:
            settings = MappingProxyType(dict(self.training_settings))
            object.__setattr__(self, "training_settings", settings)
        object.__setattr__(self, "runs", tuple(MappingProxyType(dict(run)) for run in self.runs))
        if self.profile not in PROFILES:
            raise ValueError(f"Unknown calibration profile: {self.profile}.")
        settings = self.training_settings or {}
        if self.profile == "smoke":
            expected = {
                "train_size": PROFILES["smoke"].train_size, "validation_size": mnist.VALIDATION_SIZE,
                "split_seed": mnist.SPLIT_SEED, "subset_seed": mnist.SPLIT_SEED,
                "subset_version": SMOKE_SUBSET_VERSION,
            }
            if self.epochs != PROFILES["smoke"].epochs or self.seed != BASELINE_SEED or any(
                settings.get(key) != value for key, value in expected.items()
            ):
                raise ValueError("Incompatible Smoke calibration: epochs, seed or subset metadata differs.")
        elif settings.get("train_size", RESEARCH.train_size) != RESEARCH.train_size or "subset_version" in settings:
            raise ValueError("Incompatible Research calibration: unexpected training subset.")

    def check_profile(self, profile: str) -> None:
        if self.profile != profile:
            raise ValueError(f"Incompatible calibration profile: file is {self.profile!r}, requested {profile!r}.")

    def check_compatibility(self, epochs: int, device: str) -> None:
        if self.epochs != epochs or self.device != device:
            raise ValueError(
                "Incompatible calibration: "
                f"reference epochs={self.epochs}, device={self.device}; "
                f"requested epochs={epochs}, device={device}. "
                "Use matching experiment settings or a separately calibrated reference file."
            )

    def check_cpu_threads(self) -> None:
        if self.cpu_threads is None:
            return  # Early calibration files don't contain thread settings.
        actual = torch.get_num_threads(), torch.get_num_interop_threads()
        expected = self.cpu_threads, self.interop_threads
        if actual != expected:
            raise ValueError(f"Incompatible calibration: CPU threads {actual}, expected {expected} (intra-op, inter-op).")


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
        "profile": reference.profile,
    }
    if reference.cpu_threads is not None:
        payload.update(cpu_threads=reference.cpu_threads, interop_threads=reference.interop_threads)
    if reference.training_settings is not None:
        payload["training_settings"] = dict(reference.training_settings)
    if reference.runs:
        payload["runs"] = [dict(run) for run in reference.runs]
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


def _archive_reference(path: Path, contents: bytes) -> Path:
    directory = path.parent / "archive"
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup = directory / f"{path.stem}_{timestamp}{path.suffix}"
    with backup.open("xb") as handle:
        handle.write(contents)
    return backup


def calibrate_reference(
    path: str | Path | None = None, *, replace: bool = False, profile: str = "research",
) -> ReferenceMetrics:
    """Train three new baseline models and publish only a complete calibration."""
    if profile not in PROFILES:
        raise ValueError(f"Unknown calibration profile: {profile}.")
    training = PROFILES[profile]
    path = Path(path) if path is not None else training.reference_path
    if any(path.resolve() == other.reference_path.resolve() for name, other in PROFILES.items() if name != profile):
        raise ValueError("The output path is reserved for a different calibration profile.")
    previous = None
    if path.exists():
        if not replace:
            raise FileExistsError(f"Calibration already exists: {path}. Use --replace or choose a new --output path.")
        load_reference_metrics(path).check_profile(profile)
        previous = path.read_bytes()
        backup = _archive_reference(path, previous)
        print(f"Previous calibration archived at: {backup}", flush=True)

    _configure_cpu_threads(CALIBRATION_CPU_THREADS, CALIBRATION_INTEROP_THREADS)
    device = current_device()
    runs = []
    for index in range(1, CALIBRATION_RUNS + 1):
        print(f"Calibration run {index}/{CALIBRATION_RUNS} on {device}", flush=True)
        options = {"data_loader": load_smoke_data} if profile == "smoke" else {}
        metrics = mnist.objective_function(**BASELINE_HYPERPARAMETERS, epochs=training.epochs,
                                           seed=BASELINE_SEED, **options)
        runs.append(metrics)
        print(f"  error_rate={metrics['error_rate']:.6f}, training_time={metrics['training_time']:.3f}s", flush=True)

    parameters = runs[0]["num_parameters"]
    if any(run["num_parameters"] != parameters for run in runs):
        raise ValueError("Baseline parameter count changed between calibration runs.")
    reference = ReferenceMetrics(
        e0=mean(_finite_nonnegative("error_rate", run["error_rate"]) for run in runs),
        T0=median(_finite_nonnegative("training_time", run["training_time"], positive=True) for run in runs),
        N0=parameters, epochs=training.epochs, seed=BASELINE_SEED, device=device, profile=profile,
        library_versions=library_versions(),
        cpu_threads=CALIBRATION_CPU_THREADS, interop_threads=CALIBRATION_INTEROP_THREADS,
        training_settings={
            **BASELINE_HYPERPARAMETERS,
            "optimizer": "Adam",
            "loss": "CrossEntropyLoss",
            "split_seed": mnist.SPLIT_SEED,
            "train_size": training.train_size,
            "validation_size": mnist.VALIDATION_SIZE,
            **({"subset_seed": mnist.SPLIT_SEED, "subset_version": SMOKE_SUBSET_VERSION}
               if profile == "smoke" else {}),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "os": platform.platform(),
            "cpu_name": platform.processor() or platform.machine(),
            "logical_cpus": os.cpu_count(),
            "device_name": torch.cuda.get_device_name(device) if device.startswith("cuda:") else "CPU",
            "cuda_version": torch.version.cuda,
        },
        runs=tuple(runs),
    )
    reference.check_compatibility(training.epochs, current_device())
    reference.check_cpu_threads()
    if previous is None:
        save_reference_metrics(reference, path)
    else:
        with TemporaryDirectory(dir=path.parent) as temp_dir:
            pending = Path(temp_dir) / path.name
            save_reference_metrics(reference, pending)
            if path.read_bytes() != previous:
                raise FileExistsError(f"Calibration changed during training: {path}.")
            pending.replace(path)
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
        epochs: int = BASELINE_EPOCHS,
        seed: int = 42,
        use_cache: bool = True,
        profile: str = "research",
    ) -> None:
        mnist.validate_hyperparameters(**BASELINE_HYPERPARAMETERS, epochs=epochs, seed=seed)
        if not isinstance(use_cache, bool):
            raise ValueError("use_cache must be a bool.")
        self._reference = load_reference_metrics(reference_path)
        self._reference.check_profile(profile)
        self._reference.check_compatibility(epochs, current_device())
        if self._reference.cpu_threads is not None and self._reference.interop_threads is not None:
            _configure_cpu_threads(self._reference.cpu_threads, self._reference.interop_threads)
        self._epochs = int(epochs)
        self._seed = int(seed)
        self._use_cache = use_cache
        self._profile = profile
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
        self.reference.check_cpu_threads()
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

        options = {"data_loader": load_smoke_data} if self._profile == "smoke" else {}
        metrics = mnist.objective_function(**parameters, epochs=self.epochs, seed=self.seed, **options)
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
    parser.add_argument("--profile", choices=tuple(PROFILES), default="research")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replace", action="store_true", help="Archive the existing calibration and replace it on success.")
    args = parser.parse_args()
    try:
        reference = calibrate_reference(args.output, replace=args.replace, profile=args.profile)
    except (ValueError, OSError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Calibration saved to: {args.output or PROFILES[args.profile].reference_path}")
    print(f"e0={reference.e0}, T0={reference.T0}, N0={reference.N0}")


if __name__ == "__main__":
    main()
