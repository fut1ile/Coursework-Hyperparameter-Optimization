"""Deterministic request streams for Random Search, GA, and hybrid Nelder–Mead."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import count
import math
import random
from typing import Generator

from ..mnist_model import BATCH_SIZES, HIDDEN_SIZES, NUM_LAYERS
from ..objective import DISCRETE_CONFIGURATIONS
from .random_search import sample_configuration
from .run_files import Configuration
from .space import Discrete, Point, bounded, configuration, discrete_part, normalize, reflect_unit


@dataclass(frozen=True)
class Request:
    candidate: Configuration
    context: dict = field(default_factory=dict)


Strategy = Generator[Request, float, None]
METHODS = ("random_search", "genetic", "nelder_mead")
HYBRID_VARIANTS = ("screen_all", "interleaved")


def random_requests(seed: int) -> Strategy:
    rng = random.Random(seed)
    while True:
        yield Request(sample_configuration(rng))


@dataclass(frozen=True)
class GeneticSettings:
    population: int = 20
    crossover: float = 0.85
    mutation: float = 0.20
    tournament: int = 3
    elite: int = 2

    def __post_init__(self) -> None:
        if type(self.population) is not int or self.population < 2:
            raise ValueError("GA population must be an integer >= 2.")
        if type(self.tournament) is not int or not 1 <= self.tournament <= self.population:
            raise ValueError("Tournament size must be in [1, population].")
        if type(self.elite) is not int or not 1 <= self.elite < self.population:
            raise ValueError("Elite size must be in [1, population).")
        for value in (self.crossover, self.mutation):
            if not 0 <= value <= 1:
                raise ValueError("Crossover and mutation probabilities must be in [0, 1].")


Scored = tuple[Configuration, float]
ALLELES = (NUM_LAYERS, HIDDEN_SIZES, BATCH_SIZES)


def tournament_parent(rng: random.Random, population: list[Scored], size: int) -> Configuration:
    return min(rng.sample(population, size), key=lambda member: member[1])[0]


def genetic_child(
    rng: random.Random, first: Configuration, second: Configuration, settings: GeneticSettings,
    operators: dict | None = None,
) -> Configuration:
    a = list(discrete_part(first))
    point = list(normalize(first.learning_rate, first.dropout))
    changed = False
    crossed = rng.random() < settings.crossover
    mutated_genes = 0
    if crossed:
        a = [rng.choice(pair) for pair in zip(a, discrete_part(second))]
        for index, value in enumerate(normalize(second.learning_rate, second.dropout)):
            blend = rng.random()
            point[index] = blend * point[index] + (1 - blend) * value
        changed = True
    for index, choices in enumerate(ALLELES):
        if rng.random() < settings.mutation:
            a[index] = rng.choice([value for value in choices if value != a[index]])
            changed = True
            mutated_genes += 1
    for index in range(2):
        if rng.random() < settings.mutation:
            point[index] = reflect_unit(point[index] + rng.gauss(0, 0.12))
            changed = True
            mutated_genes += 1
    if operators is not None:
        operators.update(crossover=crossed, mutated_genes=mutated_genes, tournaments=2)
    if not changed:
        return first  # Preserve the exact float coordinates of an unmodified clone.
    return configuration(tuple(a), tuple(point))


def genetic_requests(seed: int, settings: GeneticSettings, trace: dict) -> Strategy:
    rng = random.Random(seed)
    generations = trace.setdefault("generations", [])
    population: list[Scored] = []
    seen: set[Configuration] = set()
    generation = 0
    inject = False
    while True:
        ranked = sorted(population, key=lambda member: member[1])
        next_population = ranked[:settings.elite]
        previous_count = len(seen)
        snapshot = {
            "generation": generation, "evaluated_population": len(next_population),
            "unique_evaluations": 0, "complete": False,
            "tournaments": 0, "crossovers": 0, "mutated_genes": 0,
            "best_q": next_population[0][1] if next_population else None,
            "best_configuration": asdict(next_population[0][0]) if next_population else None,
            "elite": [asdict(member[0]) for member in next_population],
        }
        generations.append(snapshot)
        while len(next_population) < settings.population:
            index = len(next_population)
            operators = {}
            if not population or inject and index == settings.elite:
                candidate = sample_configuration(rng)
            else:
                first = tournament_parent(rng, population, settings.tournament)
                second = tournament_parent(rng, population, settings.tournament)
                candidate = genetic_child(rng, first, second, settings, operators)
            score = yield Request(candidate, {"generation": generation, "population_slot": index + 1, **operators})
            seen.add(candidate)
            next_population.append((candidate, score))
            leader, leader_score = min(next_population, key=lambda member: member[1])
            snapshot.update(
                evaluated_population=len(next_population), unique_evaluations=len(seen) - previous_count,
                best_q=leader_score, best_configuration=asdict(leader),
            )
            snapshot["tournaments"] += operators.get("tournaments", 0)
            snapshot["crossovers"] += operators.get("crossover", False)
            snapshot["mutated_genes"] += operators.get("mutated_genes", 0)
        snapshot["complete"] = True
        inject = len(seen) == previous_count  # One random immigrant after a generation with no new points.
        population = next_population
        generation += 1


def affine(origin: Point, other: Point, scale: float) -> Point:
    return bounded(tuple(x + scale * (y - x) for x, y in zip(origin, other)))


def simplex_centroid(first: Point, second: Point) -> Point:
    return (first[0] + second[0]) / 2, (first[1] + second[1]) / 2


def nelder_mead_slice(
    discrete: Discrete, start: Point, step: float, max_steps: int, events: list[dict], slice_id: int,
) -> Strategy:
    """Optimize one fixed discrete configuration using the classical 2-D simplex."""
    points = [start, bounded((start[0] + step, start[1])), bounded((start[0], start[1] + step))]

    def request(point: Point, operation: str) -> Request:
        return Request(configuration(discrete, point), {"slice": slice_id, "operation": operation, "point": point})

    simplex = []
    for point in points:
        score = yield request(point, "initial")
        simplex.append((point, score))

    def record(operation: str) -> None:
        events.append({"operation": operation, "vertices": [point for point, _ in simplex],
                       "values": [score for _, score in simplex]})

    record("initial")
    for _ in range(max_steps):
        simplex.sort(key=lambda member: member[1])
        (best, f_best), (second, f_second), (worst, f_worst) = simplex
        diameter = max(math.dist(p, q) for p, _ in simplex for q, _ in simplex)
        if diameter <= 1e-5 and f_worst - f_best <= 1e-8:
            return
        center = simplex_centroid(best, second)
        raw_reflected = (2 * center[0] - worst[0], 2 * center[1] - worst[1])
        reflected = bounded(raw_reflected)
        f_reflected = yield request(reflected, "reflection")
        if f_reflected < f_best:
            expanded = affine(center, raw_reflected, 2)
            f_expanded = yield request(expanded, "expansion")
            if f_expanded < f_reflected:
                simplex[-1] = expanded, f_expanded
                record("expansion")
            else:
                simplex[-1] = reflected, f_reflected
                record("reflection")
        elif f_reflected < f_second:
            simplex[-1] = reflected, f_reflected
            record("reflection")
        else:
            outside = f_reflected < f_worst
            operation = "outside_contraction" if outside else "inside_contraction"
            contracted = affine(center, raw_reflected if outside else worst, 0.5)
            f_contracted = yield request(contracted, operation)
            if (outside and f_contracted <= f_reflected) or (not outside and f_contracted < f_worst):
                simplex[-1] = contracted, f_contracted
                record(operation)
                continue
            for index in range(1, 3):
                shrunk = affine(best, simplex[index][0], 0.5)
                score = yield request(shrunk, "shrink")
                simplex[index] = shrunk, score
            record("shrink")


@dataclass(frozen=True)
class HybridSettings:
    variant: str = "screen_all"
    screen_batch: int = 1
    restarts: int = 1
    local_steps: int = 22

    def __post_init__(self) -> None:
        if self.variant not in HYBRID_VARIANTS:
            raise ValueError(f"Unknown Nelder–Mead variant: {self.variant}.")
        for value, name, minimum, maximum in (
            (self.screen_batch, "screen_batch", 1, len(DISCRETE_CONFIGURATIONS) - 1),
            (self.restarts, "restarts", 0, None),
            (self.local_steps, "local_steps", 1, None),
        ):
            if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
                raise ValueError(f"Invalid Nelder–Mead setting: {name}={value!r}.")
        if self.variant == "screen_all" and self.screen_batch != 1:
            raise ValueError("screen_batch only applies to the interleaved variant.")

    def metadata(self) -> dict:
        return {
            "version": 1, "variant": self.variant,
            "screen_batch": len(DISCRETE_CONFIGURATIONS) if self.variant == "screen_all" else self.screen_batch,
            "local_steps": self.local_steps, "initial_step": .20, "later_step": .10,
            "random_restarts": {"count": self.restarts, "distribution": "uniform_unit_square",
                                "start_bound": "clip_inward_to_fit_simplex", "step": .20},
        }


def hybrid_requests(seed: int, trace: dict, settings: HybridSettings = HybridSettings()) -> Strategy:
    rng = random.Random(seed)
    order = list(DISCRETE_CONFIGURATIONS)
    rng.shuffle(order)
    screened: list[tuple[float, Discrete]] = []
    screening = trace.setdefault("screening", [])
    slices = trace.setdefault("simplices", [])
    center = (0.5, 0.5)
    best: dict[Discrete, tuple[float, Point]] = {}

    def screen(discrete: Discrete) -> Strategy:
        score = yield Request(configuration(discrete, center), {"phase": "screening"})
        screened.append((score, discrete))
        screening.append({"a": discrete, "q": score})
        best[discrete] = (score, center)

    def refine(discrete: Discrete, sweep: int, restarts: int) -> Strategy:
        for index in range(restarts + 1):
            restart = index > 0
            start = (rng.random(), rng.random()) if restart else best[discrete][1]
            step = 0.20 if sweep <= 1 or restart else 0.10
            # Point the initial simplex inward if the start is close to the high boundary.
            start = tuple(min(value, 1 - step) for value in start)
            events: list[dict] = []
            slice_id = len(slices) + 1
            record = {
                "slice": slice_id, "sweep": sweep, "a": discrete, "restart": restart, "complete": False,
                "steps": events, "best_q": None,
            }
            slices.append(record)
            inner = nelder_mead_slice(discrete, start, step, settings.local_steps, events, slice_id)
            request = next(inner)
            while True:
                score = yield request
                if record["best_q"] is None or score < record["best_q"]:
                    record["best_q"] = score
                if score < best[discrete][0]:
                    best[discrete] = score, request.context["point"]
                try:
                    request = inner.send(score)
                except StopIteration:
                    record["complete"] = True
                    break

    if settings.variant == "interleaved":
        # Refine the best measured member of each new batch before revealing more architectures.
        for offset in range(0, len(order), settings.screen_batch):
            batch = order[offset:offset + settings.screen_batch]
            for discrete in batch:
                yield from screen(discrete)
            leader = min(batch, key=lambda discrete: best[discrete][0])
            yield from refine(leader, 0, settings.restarts)
        ranked = sorted(order, key=lambda discrete: best[discrete][0])
    else:
        for discrete in order:
            yield from screen(discrete)
        ranked = [discrete for _, discrete in sorted(screened, key=lambda item: item[0])]
    for sweep in count(1):
        for discrete in ranked:
            yield from refine(discrete, sweep, settings.restarts)
