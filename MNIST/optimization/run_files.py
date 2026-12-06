"""Persistent history and reports for a Random Search experiment."""

from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass, fields
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from typing import Iterator


@dataclass(frozen=True)
class Configuration:
    num_layers: int
    hidden_size: int
    batch_size: int
    learning_rate: float
    dropout: float


@dataclass(frozen=True)
class Evaluation:
    evaluation: int
    configuration: Configuration
    error_rate: float
    accuracy: float
    training_time: float
    num_parameters: int
    Q: float
    best_Q_so_far: float
    improved: bool

    def as_row(self) -> dict:
        row = asdict(self)
        configuration = row.pop("configuration")
        return {"evaluation": row.pop("evaluation"), **configuration, **row}


COLUMNS = [
    "evaluation", *(field.name for field in fields(Configuration)),
    *(field.name for field in fields(Evaluation)[2:]),
]


@contextmanager
def run_lock(run_dir: Path) -> Iterator[None]:
    """Prevent two processes from writing the same history."""
    with (run_dir / ".lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Experiment is already open for writing: {run_dir}") from error
        yield  # Closing the file releases the OS lock, even on interruption.


def write_text(path: Path, contents: str, *, durable: bool = False) -> None:
    """Publish a complete file while leaving the previous version readable."""
    pending = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8", newline="") as temporary:
            pending = Path(temporary.name)
            temporary.write(contents)
            if durable:
                temporary.flush()
                os.fsync(temporary.fileno())
        # A Windows reader (e.g. antivirus) can briefly hold a handle during replacement.
        for attempt in range(7):
            try:
                pending.replace(path)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 6:
                    raise
                sleep(0.01 * 2**attempt)
    finally:
        if pending is not None:
            try:
                pending.unlink(missing_ok=True)
            except OSError:
                pass  # Keep the original write/replace error if the temp file is also locked.


def write_json(path: Path, payload: dict | None, *, durable: bool = False) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if durable:
        write_text(path, serialized, durable=True)
    else:
        write_text(path, serialized)


def read_summary(run_dir: Path) -> dict:
    return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))


def read_history(run_dir: Path) -> list[Evaluation]:
    with (run_dir / "evaluations.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != COLUMNS:
            raise ValueError("Unexpected columns in evaluations.csv.")
        return [
            Evaluation(
                evaluation=int(row["evaluation"]),
                configuration=Configuration(
                    int(row["num_layers"]), int(row["hidden_size"]), int(row["batch_size"]),
                    float(row["learning_rate"]), float(row["dropout"]),
                ),
                error_rate=float(row["error_rate"]),
                accuracy=float(row["accuracy"]),
                training_time=float(row["training_time"]),
                num_parameters=int(row["num_parameters"]),
                Q=float(row["Q"]),
                best_Q_so_far=float(row["best_Q_so_far"]),
                improved=row["improved"] == "True",
            )
            for row in reader
        ]


def checkpoint(
    run_dir: Path, metadata: dict, history: list[Evaluation], status: str, *, error: str | None = None,
) -> None:
    """Publish the CSV first. Resume always reads it as the source of truth."""
    csv_contents = StringIO(newline="")
    writer = csv.DictWriter(csv_contents, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(row.as_row() for row in history)
    write_text(run_dir / "evaluations.csv", csv_contents.getvalue())

    ranked = sorted(history, key=lambda row: row.Q)
    best = ranked[0].as_row() if ranked else None
    summary = {
        **metadata,
        "status": status,
        "completed_evaluations": len(history),
        "remaining_budget": metadata["budget"] - len(history),
        "total_training_time": sum(row.training_time for row in history),
        "best_solution": best,
    }
    if error is not None:
        summary["error"] = error
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "best_solution.json", best)
    write_text(run_dir / "report.md", make_report(summary, ranked))


def make_report(summary: dict, ranked: list[Evaluation]) -> str:
    reference = summary["reference_metrics"]
    status = {
        "running": "выполняется", "completed": "завершён",
        "interrupted": "прерван", "failed": "остановлен из-за ошибки",
    }[summary["status"]]
    lines = [
        "# Случайный поиск гиперпараметров MNIST", "",
        "Минимизируется `Q = 0.6·f₁/e₀ + 0.2·f₂/T₀ + 0.2·f₃/N₀`, где",
        "f₁ — доля ошибок на валидации, f₂ — время обучения, f₃ — число параметров.",
        "Параметры выбираются одновременно, learning_rate — логарифмически равномерно.", "",
        f"- Статус: {status}. Уникальных оценок: {len(ranked)} из {summary['budget']}.",
        f"- Seed поиска: {summary['search_seed']}. Seed обучения: {summary['train_seed']}. "
        f"Эпох: {summary['epochs']}. Устройство: `{reference['device']}`.",
        f"- Нормировка: e₀ = {reference['e0']:.6g}, T₀ = {reference['T0']:.4f} с, "
        f"N₀ = {reference['N0']:g}. Q = 1 — ориентир базовой модели.", "",
    ]
    if "error" in summary:
        lines += [f"Ошибка запуска: {summary['error']}", ""]
    if ranked:
        winner = ranked[0]
        lines += [
            f"Лучшее найденное **Q = {winner.Q:.6f}** на оценке №{winner.evaluation}.", "",
            "| № оценки | Слои | Ширина | Батч | learning_rate | dropout | Ошибка, % | Время, с | Параметры | Q |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in ranked[:5]:
            c = row.configuration
            lines.append(
                f"| {row.evaluation} | {c.num_layers} | {c.hidden_size} | {c.batch_size} | "
                f"{c.learning_rate:.7g} | {c.dropout:.5f} | {100 * row.error_rate:.2f} | "
                f"{row.training_time:.3f} | {row.num_parameters} | {row.Q:.6f} |"
            )
    else:
        lines.append("Завершённых оценок пока нет.")
    lines += [
        "", "Решения ранжированы по возрастанию Q. Доля ошибок рассчитана на валидационной выборке MNIST. "
        "Минимум найден среди проверенных "
        "конфигураций. Время измеряется один раз на конфигурацию и может меняться при повторении.", "",
    ]
    return "\n".join(lines)
