"""Normalized continuous coordinates for the existing MNIST search space."""

import math
from typing import TypeAlias

from ..objective import CONTINUOUS_BOUNDS
from .run_files import Configuration

Point: TypeAlias = tuple[float, float]
Discrete: TypeAlias = tuple[int, int, int]
RATE_MIN, RATE_MAX = CONTINUOUS_BOUNDS["learning_rate"]
DROPOUT_MIN, DROPOUT_MAX = CONTINUOUS_BOUNDS["dropout"]
LOG_MIN = math.log(RATE_MIN)
LOG_SPAN = math.log(RATE_MAX) - LOG_MIN


def normalize(learning_rate: float, dropout: float) -> Point:
    return (math.log(learning_rate) - LOG_MIN) / LOG_SPAN, (dropout - DROPOUT_MIN) / (DROPOUT_MAX - DROPOUT_MIN)


def reflect_unit(value: float) -> float:
    """Mirror an overshoot at either bound; also handles overshoots > 1."""
    if 0 <= value <= 1:
        return value
    phase = value % 2
    return phase if phase <= 1 else 2 - phase


def bounded(point: Point) -> Point:
    return reflect_unit(point[0]), reflect_unit(point[1])


def configuration(discrete: Discrete, point: Point) -> Configuration:
    layers, width, batch = discrete
    u, v = bounded(point)
    rate = max(RATE_MIN, min(RATE_MAX, math.exp(LOG_MIN + LOG_SPAN * u)))
    return Configuration(layers, width, batch, rate, DROPOUT_MIN + v * (DROPOUT_MAX - DROPOUT_MIN))


def discrete_part(candidate: Configuration) -> Discrete:
    return candidate.num_layers, candidate.hidden_size, candidate.batch_size
