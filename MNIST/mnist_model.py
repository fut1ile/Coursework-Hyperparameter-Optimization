"""Reproducible MNIST MLP training and independent optimization objectives."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import lru_cache
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import random
import time
from typing import TypedDict

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_PATH = BASE_DIR / "results" / "baseline_results.json"
SPLIT_SEED = 42  # Independent of the seed used to initialize/train a model.
TRAIN_SIZE = 50_000
VALIDATION_SIZE = 10_000
NUM_LAYERS = (1, 2, 3)
HIDDEN_SIZES = (32, 64, 128, 256)
LEARNING_RATE_BOUNDS = (0.0001, 0.003)
BATCH_SIZES = (32, 64, 128)
DROPOUT_BOUNDS = (0.0, 0.4)


class ObjectiveResult(TypedDict):
    error_rate: float
    accuracy: float
    training_time: float
    num_parameters: int


def _validate_integer(name: str, value: int, minimum: int, maximum: int) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not minimum <= value <= maximum
    ):
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}].")


def _validate_choice(
    name: str, value: int | float, choices: tuple[int, ...] | tuple[float, ...]
) -> None:
    expected_type = Integral if isinstance(choices[0], int) else Real
    if isinstance(value, bool) or not isinstance(value, expected_type) or value not in choices:
        raise ValueError(f"{name} must be one of {choices}; got {value!r}.")


def validate_hyperparameters(
    num_layers: int,
    hidden_size: int,
    learning_rate: float,
    batch_size: int,
    dropout: float,
    epochs: int = 8,
    seed: int = 42,
) -> None:
    """Reject unsupported configurations before loading data or training."""
    _validate_choice("num_layers", num_layers, NUM_LAYERS)
    _validate_choice("hidden_size", hidden_size, HIDDEN_SIZES)
    _validate_real_range("learning_rate", learning_rate, LEARNING_RATE_BOUNDS)
    _validate_choice("batch_size", batch_size, BATCH_SIZES)
    _validate_real_range("dropout", dropout, DROPOUT_BOUNDS)
    _validate_integer("epochs", epochs, 1, 2**31 - 1)
    _validate_integer("seed", seed, 0, 2**32 - 1)


def _validate_real_range(name: str, value: float, bounds: tuple[float, float]) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not bounds[0] <= value <= bounds[1]
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite real number in {bounds}; got {value!r}.")


def set_seed(seed: int) -> None:
    """Seed all RNGs and enable deterministic operations on the same hardware."""
    _validate_integer("seed", seed, 0, 2**32 - 1)
    seed = int(seed)
    # Configure cuBLAS before any CUDA work for deterministic matrix products.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


class MNISTModel(nn.Module):
    """MLP accepting batches of 28x28 images or flattened 784-value vectors."""

    def __init__(
        self, num_layers: int = 2, hidden_size: int = 128, dropout: float = 0.2
    ) -> None:
        super().__init__()
        _validate_choice("num_layers", num_layers, NUM_LAYERS)
        _validate_choice("hidden_size", hidden_size, HIDDEN_SIZES)
        _validate_real_range("dropout", dropout, DROPOUT_BOUNDS)

        layers: list[nn.Module] = [nn.Flatten(start_dim=1)]
        input_size = 28 * 28
        for _ in range(num_layers):
            layers.extend(
                [nn.Linear(input_size, hidden_size), nn.ReLU(), nn.Dropout(dropout)]
            )
            input_size = hidden_size
        layers.append(nn.Linear(input_size, 10))
        self.network = nn.Sequential(*layers)

    def forward(self, images: Tensor) -> Tensor:
        """Return logits; CrossEntropyLoss applies log-softmax internally."""
        return self.network(images)


@lru_cache(maxsize=1)
def load_data() -> tuple[Subset, Subset]:
    """Load MNIST once per process and cache its fixed train/validation split.

    Only the official training set is split. The official test set is not used
    for hyperparameter selection. Treat the returned subsets as read-only.
    """
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    dataset = datasets.MNIST(
        root=str(DATA_DIR), train=True, download=True, transform=transform
    )
    train_dataset, validation_dataset = random_split(
        dataset,
        [TRAIN_SIZE, VALIDATION_SIZE],
        generator=torch.Generator().manual_seed(SPLIT_SEED),
    )
    return train_dataset, validation_dataset


def create_data_loaders(
    train_dataset: Dataset,
    validation_dataset: Dataset,
    batch_size: int = 64,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Create fresh samplers for each evaluation while reusing the datasets."""
    _validate_choice("batch_size", batch_size, BATCH_SIZES)
    _validate_integer("seed", seed, 0, 2**32 - 1)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(int(seed)),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=1024,
        shuffle=False,
        num_workers=0,
        generator=torch.Generator().manual_seed(SPLIT_SEED),
    )
    return train_loader, validation_loader


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    epochs: int = 8,
    learning_rate: float = 0.001,
    device: torch.device | str | None = None,
) -> float:
    """Train for all epochs and return elapsed training time in seconds.

    Timing includes batch preparation, transfers, optimization and epoch logs.
    Dataset download, model construction and validation are outside the timer.
    """
    _validate_integer("epochs", epochs, 1, 2**31 - 1)
    _validate_real_range("learning_rate", learning_rate, LEARNING_RATE_BOUNDS)
    if len(train_loader) == 0:
        raise ValueError("train_loader must contain at least one batch.")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    criterion = nn.CrossEntropyLoss()
    model.train()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start_time = time.perf_counter()
    for epoch in range(1, epochs + 1):
        total_loss = torch.zeros((), device=device)
        total_images = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_count = labels.size(0)
            total_loss += loss.detach() * batch_count
            total_images += batch_count
        if total_images == 0:
            raise ValueError("train_loader yielded no images.")
        mean_loss = total_loss.item() / total_images
        print(f"Epoch {epoch}/{epochs} - loss: {mean_loss:.6f}", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - start_time


def evaluate_model(
    model: nn.Module, validation_loader: DataLoader, device: torch.device | str
) -> float:
    """Return validation accuracy as a fraction in [0, 1]."""
    device = torch.device(device)
    model.to(device)
    model.eval()
    correct = torch.zeros((), dtype=torch.int64, device=device)
    total = 0
    with torch.no_grad():
        for images, labels in validation_loader:
            images = images.to(device)
            labels = labels.to(device)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum()
            total += labels.size(0)
    if total == 0:
        raise ValueError("validation_loader must contain at least one image.")
    return correct.item() / total


def count_parameters(model: nn.Module) -> int:
    """Count only parameters that participate in training."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def objective_function(
    num_layers: int,
    hidden_size: int,
    learning_rate: float,
    batch_size: int,
    dropout: float,
    epochs: int = 8,
    seed: int = 42,
    *,
    data_loader: Callable[[], tuple[Subset, Subset]] | None = None,
) -> ObjectiveResult:
    """Evaluate f1=error_rate, f2=training_time, f3=num_parameters separately.

    The dataset is cached, but each call creates and trains a new model.
    No model, weights or result files are retained by this function.
    """
    validate_hyperparameters(
        num_layers, hidden_size, learning_rate, batch_size, dropout, epochs, seed
    )
    set_seed(seed)
    train_dataset, validation_dataset = (data_loader or load_data)()
    train_loader, validation_loader = create_data_loaders(
        train_dataset, validation_dataset, batch_size, seed
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MNISTModel(num_layers, hidden_size, dropout)
    training_time = train_model(model, train_loader, epochs, learning_rate, device)
    accuracy = evaluate_model(model, validation_loader, device)
    return {
        "error_rate": 1.0 - accuracy,
        "accuracy": accuracy,
        "training_time": training_time,
        "num_parameters": count_parameters(model),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate an MNIST MLP.")
    parser.add_argument("--num-layers", type=int, choices=NUM_LAYERS, default=2)
    parser.add_argument("--hidden-size", type=int, choices=HIDDEN_SIZES, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001,
                        help="Finite value in [0.0001, 0.003].")
    parser.add_argument("--batch-size", type=int, choices=BATCH_SIZES, default=64)
    parser.add_argument("--dropout", type=float, default=0.2,
                        help="Finite value in [0.0, 0.4].")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    configuration = vars(parser.parse_args())
    try:
        validate_hyperparameters(**configuration)
    except ValueError as error:
        parser.error(str(error))

    print("Loading MNIST (50,000 train / 10,000 validation)...", flush=True)
    load_data()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", flush=True)
    result = objective_function(**configuration)
    print(f"Accuracy: {result['accuracy'] * 100:.2f}%")
    print(f"Error rate: {result['error_rate']:.6f}")
    print(f"Training time: {result['training_time']:.3f} seconds")
    print(f"Number of parameters: {result['num_parameters']:,}")

    payload = {
        **result,
        "hyperparameters": {key: value for key, value in configuration.items() if key != "seed"},
        "seed": configuration["seed"],
        "split_seed": SPLIT_SEED,
        "train_size": TRAIN_SIZE,
        "validation_size": VALIDATION_SIZE,
        "device": device,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
