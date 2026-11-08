import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from textwrap import fill
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm


LOGGER = logging.getLogger("nelder_mead")


def configure_logging(verbose: bool = False) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S"
    ))
    LOGGER.handlers.clear()
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.DEBUG if verbose else logging.INFO)
    LOGGER.propagate = False


def format_point(point) -> str:
    return np.array2string(np.asarray(point), precision=9, suppress_small=False)


@dataclass
class NelderMeadResult:
    best_point: np.ndarray
    best_value: float
    history: list[tuple[np.ndarray, float]]
    iterations: int
    evaluations: int
    converged: bool
    point_spread: float
    value_spread: float


def nelder_mead(
    func: Callable[[np.ndarray], float],
    x0,
    max_iter: int = 1000,
    tolerance: float = 1e-6,
    alpha: float = 1.0,
    beta: float = 0.5,
    gamma: float = 2.0,
    delta: float = 0.5,
) -> NelderMeadResult:
    x0 = np.array(x0, dtype=float, copy=True)
    if x0.ndim != 1 or x0.size == 0 or not np.all(np.isfinite(x0)):
        raise ValueError("Начальная точка должна быть непустым вектором конечных чисел.")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 0:
        raise ValueError("Число итераций должно быть целым и неотрицательным.")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Точность должна быть положительным конечным числом.")
    if not np.all(np.isfinite([alpha, beta, gamma, delta])):
        raise ValueError("Коэффициенты должны быть конечными числами.")
    if alpha <= 0 or not 0 < beta < 1 or gamma <= 1 or not 0 < delta < 1:
        raise ValueError("Требуется alpha > 0, 0 < beta < 1, gamma > 1, 0 < delta < 1.")

    evaluations = 0

    def evaluate(point):
        nonlocal evaluations
        value = float(func(point.copy()))
        evaluations += 1
        if not np.isfinite(value):
            raise ValueError(f"Функция вернула нечисловое или бесконечное значение в {point}.")
        return value

    n = x0.size
    simplex = np.tile(x0, (n + 1, 1))
    for i in range(n):
        simplex[i + 1, i] += 0.05 * max(1.0, abs(x0[i]))

    values = np.array([evaluate(point) for point in simplex])
    history = []
    operation = "начальный симплекс"

    for iteration in range(max_iter + 1):
        order = np.argsort(values)
        simplex = simplex[order]
        values = values[order]
        history.append((simplex[0].copy(), float(values[0])))

        point_spread = float(np.max(np.abs(simplex[1:] - simplex[0])))
        value_spread = float(np.max(np.abs(values[1:] - values[0])))
        if LOGGER.isEnabledFor(logging.DEBUG):
            LOGGER.debug(
                "Итерация %4d | %s | f=%.12g | разброс x=%.3e | разброс f=%.3e | x=%s",
                iteration, operation, values[0], point_spread, value_spread,
                format_point(simplex[0]),
            )
        converged = bool(point_spread <= tolerance and value_spread <= tolerance)
        if converged or iteration == max_iter:
            break

        centroid = np.mean(simplex[:-1], axis=0)
        reflected = centroid + alpha * (centroid - simplex[-1])
        reflected_value = evaluate(reflected)

        if reflected_value < values[0]:
            expanded = centroid + gamma * (reflected - centroid)
            expanded_value = evaluate(expanded)
            if expanded_value < reflected_value:
                simplex[-1], values[-1] = expanded, expanded_value
                operation = "растяжение"
            else:
                simplex[-1], values[-1] = reflected, reflected_value
                operation = "отражение"
        elif reflected_value < values[-2]:
            simplex[-1], values[-1] = reflected, reflected_value
            operation = "отражение"
        else:
            if reflected_value < values[-1]:
                contracted = centroid + beta * (reflected - centroid)
                contracted_value = evaluate(contracted)
                accepted = contracted_value <= reflected_value
                operation = "внешнее сжатие"
            else:
                contracted = centroid + beta * (simplex[-1] - centroid)
                contracted_value = evaluate(contracted)
                accepted = contracted_value < values[-1]
                operation = "внутреннее сжатие"

            if accepted:
                simplex[-1], values[-1] = contracted, contracted_value
            else:
                simplex[1:] = simplex[0] + delta * (simplex[1:] - simplex[0])
                values[1:] = [evaluate(point) for point in simplex[1:]]
                operation = "редукция"

    return NelderMeadResult(
        best_point=simplex[0].copy(),
        best_value=float(values[0]),
        history=history,
        iterations=iteration,
        evaluations=evaluations,
        converged=converged,
        point_spread=point_spread,
        value_spread=value_spread,
    )


def sphere(x):
    return np.sum(np.asarray(x) ** 2)


def shifted_sphere(x):
    return (x[0] - 2) ** 2 + (x[1] + 3) ** 2


def rosenbrock(x):
    return 100 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2


def himmelblau(x):
    return (x[0] ** 2 + x[1] - 11) ** 2 + (x[0] + x[1] ** 2 - 7) ** 2


def booth(x):
    return (x[0] + 2 * x[1] - 7) ** 2 + (2 * x[0] + x[1] - 5) ** 2


def valley(x):
    return x[0] ** 2 + 100 * x[1] ** 2


def ackley(x):
    x = np.asarray(x)
    return (
        -20 * np.exp(-0.2 * np.sqrt(np.mean(x ** 2)))
        - np.exp(np.mean(np.cos(2 * np.pi * x)))
        + 20
        + np.e
    )


@dataclass(frozen=True)
class TestFunction:
    name: str
    formula: str
    func: Callable[[np.ndarray], float]
    x0: tuple[float, ...]
    minimum: tuple[float, ...]
    alpha: float = 1.0
    beta: float = 0.5
    gamma: float = 2.0
    delta: float = 0.5
    minimum_value: float = 0.0
    other_minima: tuple[tuple[float, ...], ...] = ()
    description: str = ""

    @property
    def minima(self) -> np.ndarray:
        return np.array((self.minimum,) + self.other_minima, dtype=float)


TEST_FUNCTIONS = [
    TestFunction(
        "Сфера (простая)", "x1^2 + x2^2",
        sphere, (5, 5), (0, 0),
        description="Симметричная квадратичная функция с единственным минимумом (0, 0).",
    ),
    TestFunction(
        "Смещённая сфера", "(x1 - 2)^2 + (x2 + 3)^2",
        shifted_sphere, (0, 0), (2, -3),
        description="Проверяет поиск минимума, смещённого в точку (2, -3).",
    ),
    TestFunction(
        "Функция Розенброка", "100*(x2 - x1^2)^2 + (1 - x1)^2",
        rosenbrock, (-1.2, 1), (1, 1),
        description="Узкая изогнутая долина затрудняет движение к минимуму (1, 1).",
    ),
    TestFunction(
        "Функция Химмельблау", "(x1^2 + x2 - 11)^2 + (x1 + x2^2 - 7)^2",
        himmelblau, (0, 0), (3, 2),
        other_minima=(
            (-2.805118086952745, 3.131312518250573),
            (-3.779310253377747, -3.283185991286169),
            (3.5844283403304917, -1.8481265269644036),
        ),
        description="Четыре равноправных глобальных минимума; сравнение идёт с ближайшим.",
    ),
    TestFunction(
        "Функция Бута", "(x1 + 2*x2 - 7)^2 + (2*x1 + x2 - 5)^2",
        booth, (0, 0), (1, 3),
        description="Квадратичная функция с взаимосвязанными координатами и минимумом (1, 3).",
    ),
    TestFunction(
        "Овражная функция", "x1^2 + 100*x2^2",
        valley, (5, 1), (0, 0),
        description="Кривизна по x2 в 100 раз больше, чем по x1; минимум (0, 0).",
    ),
    TestFunction(
        "Функция Экли",
        "-20*exp(-0.2*sqrt(0.5*(x1^2 + x2^2)))"
        " - exp(0.5*(cos(2*pi*x1) + cos(2*pi*x2))) + 20 + exp(1)",
        ackley, (1, 1), (0, 0),
        description="Много локальных минимумов; результат зависит от начальной точки. "
                    "Глобальный минимум равен 0 в (0, 0).",
    ),
    TestFunction(
        "3D сфера", "x^2 + y^2 + z^2",
        sphere, (3, -2, 5), (0, 0, 0),
        description="Проверяет работу в трёх измерениях; минимум — нулевой вектор.",
    ),
    TestFunction(
        "4D сфера", "x1^2 + x2^2 + x3^2 + x4^2",
        sphere, (1, 2, 3, 4), (0, 0, 0, 0),
        description="Проверяет работу в четырёх измерениях; минимум — нулевой вектор.",
    ),
]


def reference_errors(test: TestFunction, result: NelderMeadResult):
    distances = np.max(np.abs(test.minima - result.best_point), axis=1)
    nearest_index = int(np.argmin(distances))
    return (
        test.minima[nearest_index],
        float(distances[nearest_index]),
        abs(result.best_value - test.minimum_value),
    )


def log_result(test: TestFunction, result: NelderMeadResult, tolerance: float) -> None:
    reference, point_error, value_error = reference_errors(test, result)
    matches_reference = point_error <= tolerance and value_error <= tolerance
    LOGGER.info("Найденная точка: %s", format_point(result.best_point))
    LOGGER.info("Значение функции: %.12g", result.best_value)
    LOGGER.info("Итераций: %d; вычислений функции: %d", result.iterations, result.evaluations)
    LOGGER.info(
        "Разброс координат: %.3e; разброс значений функции: %.3e; допуск: %.3e",
        result.point_spread, result.value_spread, tolerance,
    )
    if result.converged:
        LOGGER.info("Критерий остановки выполнен по координатам и значениям функции.")
    else:
        LOGGER.warning("Исчерпан лимит итераций; критерий остановки не выполнен.")
    LOGGER.info("Ближайший эталонный минимум: %s; f = %.12g",
                format_point(reference), test.minimum_value)
    LOGGER.info("Ошибка координат (максимальная норма): %.3e; ошибка функции: %.3e",
                point_error, value_error)
    LOGGER.info("Совпадение с эталоном при допуске %.3e: %s",
                tolerance, "да" if matches_reference else "нет")
    LOGGER.info("Анализ: %s", test.description)
    if result.converged and not matches_reference:
        LOGGER.info("Малый размер симплекса не гарантирует достижение глобального минимума.")


def log_summary(results, tolerance: float) -> None:
    LOGGER.info("Сводная таблица; ошибки сравниваются с ближайшим известным минимумом.")
    LOGGER.info("%-24s %13s %12s %7s %7s %10s %8s",
                "Функция", "f(x*)", "Ошибка x", "Итер.", "Выч.", "Критерий", "Эталон")
    matched = 0
    for test, result in results:
        _, point_error, value_error = reference_errors(test, result)
        matches_reference = point_error <= tolerance and value_error <= tolerance
        matched += matches_reference
        LOGGER.info("%-24s %13.5e %12.3e %7d %7d %10s %8s",
                    test.name, result.best_value, point_error, result.iterations,
                    result.evaluations, "да" if result.converged else "нет",
                    "да" if matches_reference else "нет")
    LOGGER.info("Всего примеров: %d; критерий выполнен: %d; совпали с эталоном: %d.",
                len(results), sum(result.converged for _, result in results), matched)


def contour_scale(heights):
    if not np.all(np.isfinite(heights)):
        raise ValueError("Для графика нужны конечные значения функции на всей сетке.")
    lower, upper = float(heights.min()), float(heights.max())
    scale = max(abs(lower), abs(upper))
    if upper - lower <= scale * 1e-12:
        padding = max(scale * 0.05, 1e-12)
        lower -= padding
        upper += padding
    threshold = max(max(abs(lower), abs(upper)) * 1e-5, np.finfo(float).tiny)
    norm = SymLogNorm(linthresh=threshold, vmin=lower, vmax=upper)
    levels = np.asarray(norm.inverse(np.linspace(0, 1, 32)))
    levels[0], levels[-1] = lower, upper
    return np.unique(levels), norm


def plot_result(
    test: TestFunction,
    result: NelderMeadResult,
    *,
    max_iter: int,
    tolerance: float,
):
    points = np.array([point for point, _ in result.history])
    values = np.array([value for _, value in result.history])
    iterations = np.arange(len(values))
    path = np.vstack((test.x0, points))
    dimension = len(test.x0)
    formula = fill(f"f(x) = {test.formula}", width=105, subsequent_indent="       ")
    header = "\n".join((
        f"{test.name}   |   Найденное значение f(x*) = {result.best_value:.6g}",
        formula,
        f"Начальная точка x₀ = {format_point(test.x0)}   |   Размерность n = {dimension}",
        f"Коэффициенты: α = {test.alpha:g}   β = {test.beta:g}   "
        f"γ = {test.gamma:g}   δ = {test.delta:g}",
        f"Точность ε = {tolerance:g}   |   Лимит итераций = {max_iter}",
    ))
    figure = plt.figure(figsize=(13, 6.8), layout="constrained")
    figure.suptitle(header, fontsize=11, ha="left", x=0.02, linespacing=1.5)
    trajectory = figure.add_subplot(1, 2, 1, projection="3d" if dimension == 3 else None)

    if dimension == 2:
        bounds = np.vstack((path, test.minima))
        lower, upper = bounds.min(axis=0), bounds.max(axis=0)
        margin = np.maximum((upper - lower) * 0.15, 0.5)
        grid_x, grid_y = np.meshgrid(
            np.linspace(lower[0] - margin[0], upper[0] + margin[0], 180),
            np.linspace(lower[1] - margin[1], upper[1] + margin[1], 180),
        )
        heights = np.array([
            test.func(np.array([x, y]))
            for x, y in zip(grid_x.ravel(), grid_y.ravel())
        ]).reshape(grid_x.shape)
        levels, norm = contour_scale(heights)
        contours = trajectory.contourf(
            grid_x, grid_y, heights, levels=levels,
            norm=norm,
            cmap="viridis",
        )
        figure.colorbar(contours, ax=trajectory, label="f(x1, x2)", format="%.2g")
        trajectory.plot(path[:, 0], path[:, 1], "w.-", linewidth=1, markersize=3,
                        label="Траектория лучших точек")
        trajectory.scatter(*test.x0, c="orange", s=65, edgecolors="black",
                           label="Начальная точка", zorder=4)
        trajectory.scatter(test.minima[:, 0], test.minima[:, 1], c="cyan", marker="*", s=150,
                           edgecolors="black", label="Известные минимумы", zorder=5)
        trajectory.scatter(*result.best_point, c="red", marker="x", s=70,
                           label="Найденная точка", zorder=6)
        trajectory.set(xlabel="x1", ylabel="x2", title="Линии уровня и траектория поиска")
    elif dimension == 3:
        trajectory.plot(path[:, 0], path[:, 1], path[:, 2], ".-", markersize=3,
                        label="Траектория лучших точек")
        trajectory.scatter(*test.x0, c="orange", s=60, label="Начальная точка")
        trajectory.scatter(*result.best_point, c="red", marker="x", s=70,
                           label="Найденная точка")
        trajectory.set(xlabel="x1", ylabel="x2", zlabel="x3", title="Траектория в 3D")
    else:
        for i in range(dimension):
            trajectory.plot(iterations, points[:, i], label=f"x{i + 1}")
        trajectory.set(xlabel="Итерация", ylabel="Значение координаты",
                       title="Изменение координат")
        trajectory.grid(alpha=0.3)
    trajectory.legend(fontsize=8)

    convergence = figure.add_subplot(1, 2, 2)
    convergence.plot(iterations, values, color="tab:blue")
    if np.min(np.abs(values)) < 0.01 * np.max(np.abs(values)):
        convergence.set_yscale("symlog", linthresh=1e-12)
    convergence.set(xlabel="Итерация", ylabel="Лучшее значение f(x)",
                    title="Сходимость метода")
    convergence.grid(alpha=0.3)
    return figure


def parse_args():
    parser = argparse.ArgumentParser(
        description="Метод Нелдера — Мида: тестовые функции и графики.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Тестовые функции:\n" + "\n".join(
            f"  {i}. {test.name}" for i, test in enumerate(TEST_FUNCTIONS, 1)
        ),
    )
    parser.add_argument("--functions", type=int, nargs="+", choices=range(1, len(TEST_FUNCTIONS) + 1),
                        help="Номера функций; по умолчанию запускаются все.")
    parser.add_argument("--max-iter", type=int, default=1000, help="Максимум итераций.")
    parser.add_argument("--tolerance", type=float, default=1e-6, help="Точность остановки.")
    parser.add_argument("--save-dir", type=Path,
                        default=Path(__file__).resolve().parent / "plots",
                        help="Папка для сохранения графиков PNG.")
    parser.add_argument("--no-show", action="store_true", help="Не открывать окна графиков.")
    parser.add_argument("--verbose", action="store_true",
                        help="Выводить шаг, точку и разброс симплекса на каждой итерации.")
    args = parser.parse_args()
    if args.max_iter < 0 or not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("Нужны max-iter >= 0 и положительная конечная tolerance.")

    return args


def main():
    configure_logging()
    args = parse_args()
    if args.verbose:
        LOGGER.setLevel(logging.DEBUG)

    if args.no_show:
        plt.switch_backend("Agg")

    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)

    numbers = args.functions or range(1, len(TEST_FUNCTIONS) + 1)
    results = []
    for number in numbers:
        test = TEST_FUNCTIONS[number - 1]
        LOGGER.info("%s", "=" * 80)
        LOGGER.info("%d. %s; размерность: %d", number, test.name, len(test.x0))
        LOGGER.info("f(x) = %s", test.formula)
        LOGGER.info("Начальная точка: %s; максимум итераций: %d; допуск: %.3e",
                    format_point(test.x0), args.max_iter, args.tolerance)
        LOGGER.info("Коэффициенты: alpha=%g, beta=%g, gamma=%g, delta=%g",
                    test.alpha, test.beta, test.gamma, test.delta)
        result = nelder_mead(
            test.func, test.x0, max_iter=args.max_iter, tolerance=args.tolerance,
            alpha=test.alpha, beta=test.beta, gamma=test.gamma, delta=test.delta,
        )
        results.append((test, result))
        log_result(test, result, args.tolerance)

        if not args.no_show or args.save_dir is not None:
            figure = plot_result(
                test, result, max_iter=args.max_iter, tolerance=args.tolerance,
            )
            if args.save_dir is not None:
                image_path = args.save_dir / f"{number:02d}.png"
                figure.savefig(image_path, dpi=150)
                LOGGER.info("График сохранён: %s", image_path.resolve())
            if args.no_show:
                plt.close(figure)

    log_summary(results, args.tolerance)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
