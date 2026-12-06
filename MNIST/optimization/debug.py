"""Analytic DEBUG objectives with a known minimum and no MNIST measurements."""

from dataclasses import dataclass
import math
from typing import TypedDict

from ..mnist_model import BATCH_SIZES, HIDDEN_SIZES, validate_hyperparameters
from .space import Discrete, Point, normalize

FUNCTIONS = ("quadratic", "multimodal", "coupled")
OPTIMUM = dict(num_layers=2, hidden_size=128, batch_size=64, learning_rate=0.0015, dropout=0.15)
OPTIMUM_A: Discrete = (2, 128, 64)
OPTIMUM_POINT = (normalize(0.0015, 0.15)[0], 0.375)
OPTIMUM_Q = 0.2


class DebugResult(TypedDict):
    q: float
    components: dict[str, float]


def optimum_point(function: str, architecture: Discrete) -> Point:
    if function != "coupled":
        return OPTIMUM_POINT
    layers, width, batch = architecture
    l = layers - 2
    w = HIDDEN_SIZES.index(width) - HIDDEN_SIZES.index(128)
    b = BATCH_SIZES.index(batch) - BATCH_SIZES.index(64)
    u, v = OPTIMUM_POINT
    return u + .055 * l - .045 * w + .035 * b, v - .075 * l + .065 * w + .070 * b


def discrete_penalty(architecture: Discrete) -> float:
    return sum(weight for actual, expected, weight in zip(architecture, OPTIMUM_A, (.12, .08, .05))
               if actual != expected)


def continuous_terms(point: Point, function: str, architecture: Discrete = OPTIMUM_A) -> dict[str, float]:
    du, dv = (value - optimum for value, optimum in zip(point, optimum_point(function, architecture)))
    terms = {"offset": OPTIMUM_Q, "learning_rate": 3 * du**2, "dropout": 2 * dv**2}
    if function == "multimodal":
        terms["oscillations"] = 0.16 * (2 - math.cos(10 * math.pi * du) - math.cos(10 * math.pi * dv))
    return terms


@dataclass(frozen=True)
class DebugEvaluator:
    function: str = "quadratic"

    def __post_init__(self) -> None:
        if self.function not in FUNCTIONS:
            raise ValueError(f"Unknown DEBUG function: {self.function}.")

    def evaluate(
        self, num_layers: int, hidden_size: int, learning_rate: float, batch_size: int, dropout: float,
    ) -> DebugResult:
        validate_hyperparameters(num_layers, hidden_size, learning_rate, batch_size, dropout)
        architecture = (num_layers, hidden_size, batch_size)
        terms = continuous_terms(normalize(learning_rate, dropout), self.function, architecture)
        terms["discrete_penalty"] = discrete_penalty(architecture)
        return {"q": math.fsum(terms.values()), "components": terms}
