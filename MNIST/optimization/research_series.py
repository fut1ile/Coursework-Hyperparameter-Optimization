"""Run the independent, sequential RESEARCH comparison within a shared deadline."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import time
from uuid import uuid4

import torch

from .. import mnist_model as mnist
from .. import objective
from .experiment import Experiment, RESULTS, read_state, run_experiment, strategy_metadata
from .profiles import RESEARCH
from .run_files import run_lock, write_json
from .strategies import GeneticSettings, HybridSettings

TRAINING_ORDER = ("random_search", "genetic", "nelder_mead")
BUDGET = 30
SEED = 42
TOTAL_SECONDS = 120 * 60
REPORT_SECONDS = 12 * 60
ESTIMATE_FLOOR_SECONDS = 120


def plan() -> list[Experiment]:
    return [
        Experiment("random_search", BUDGET, SEED, "research"),
        Experiment("genetic", BUDGET, SEED, "research",
                   genetic=GeneticSettings(population=8, tournament=3, elite=1, crossover=.85, mutation=.20)),
        Experiment("nelder_mead", BUDGET, SEED, "research",
                   hybrid=HybridSettings(variant="interleaved", screen_batch=1, restarts=1, local_steps=22)),
    ]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def preflight() -> tuple[bytes, dict]:
    reference = RESEARCH.reference_path.read_bytes()
    calibration = objective.ReferenceMetrics(**json.loads(reference))
    calibration.check_profile("research")
    calibration.check_compatibility(8, objective.current_device())
    calibration.check_cpu_threads()
    training = calibration.training_settings or {}
    environment = {
        "device": objective.current_device(),
        "library_versions": objective.library_versions(),
        "os": platform.platform(),
        "cpu_name": platform.processor() or platform.machine(),
        "logical_cpus": os.cpu_count(),
        "cpu_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "cuda_version": torch.version.cuda,
        "torch_parallel_info": torch.__config__.parallel_info(),
        "train_size": mnist.TRAIN_SIZE,
        "validation_size": mnist.VALIDATION_SIZE,
        "split_seed": mnist.SPLIT_SEED,
        "train_seed": 42,
        "epochs": 8,
    }
    if calibration.seed != 42 or environment["device"] != "cpu":
        raise ValueError("This RESEARCH series requires CPU calibration with training seed 42.")
    if environment["library_versions"] != calibration.library_versions:
        raise ValueError("Installed library versions differ from the RESEARCH calibration.")
    for key in ("os", "cpu_name", "logical_cpus", "cuda_version", "train_size", "validation_size", "split_seed"):
        if training.get(key) != environment[key]:
            raise ValueError(f"{key} differs from RESEARCH calibration: {environment[key]!r} vs {training.get(key)!r}.")
    for key, expected in {
        "optimizer": "Adam", "loss": "CrossEntropyLoss", "deterministic_algorithms": True,
        "cudnn_benchmark": False, "cudnn_deterministic": True,
    }.items():
        if training.get(key) != expected:
            raise ValueError(f"RESEARCH calibration has incompatible {key}.")
    files = ("train-images-idx3-ubyte", "train-labels-idx1-ubyte",
             "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")
    environment["mnist_sha256"] = {}
    for name in files:
        path = mnist.DATA_DIR / "MNIST" / "raw" / name
        with path.open("rb") as handle:
            environment["mnist_sha256"][name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return reference, environment


def admission_seconds(wall_observations: list[float]) -> float:
    """Keep spare time for a slower architecture; this is not a hard training timeout."""
    return max(ESTIMATE_FLOOR_SECONDS, 1.4 * max(wall_observations, default=0))


def _read_manifest(folder: Path) -> dict:
    return json.loads((folder / "series.json").read_bytes())


def run_series(folder: Path, started: datetime | None, *, resume: bool = False) -> dict:
    reference, environment = preflight()
    jobs = plan()
    planned = [{"path": job.method, "settings": asdict(job),
        "strategy": strategy_metadata(job)} for job in jobs]
    if not resume:
        if started is None:
            raise ValueError("A new series needs its preparation start time.")
        if started.tzinfo is None or started > utc_now():
            raise ValueError("Supply the start of preparation with a timezone, at or before now.")
        folder.mkdir(parents=True, exist_ok=False)
    with run_lock(folder):
        manifest_path = folder / "series.json"
        snapshot = folder / "reference_metrics.json"
        if resume:
            manifest = _read_manifest(folder)
            if manifest["jobs"] != planned or manifest["environment"] != environment or snapshot.read_bytes() != reference:
                raise ValueError("Plan, environment, MNIST data or calibration changed since the series began.")
            started = datetime.fromisoformat(manifest["started_utc"])
        else:
            snapshot.write_bytes(reference)
            manifest = {
                "run_id": folder.name, "started_utc": started.isoformat(),
                "deadline_utc": (started + timedelta(seconds=TOTAL_SECONDS)).isoformat(),
                "report_reserve_seconds": REPORT_SECONDS, "jobs": planned, "environment": environment,
                "reference_sha256": hashlib.sha256(reference).hexdigest(),
                "method_order": list(TRAINING_ORDER), "observations": [],
                "status": "preparing", "resume_count": 0,
            }
        deadline = datetime.fromisoformat(manifest["deadline_utc"])
        wall_at_entry, monotonic_at_entry = utc_now(), time.perf_counter()
        elapsed_at_entry = max((wall_at_entry - started).total_seconds(), manifest.get("elapsed_seconds", 0))
        stop = False

        def elapsed() -> float:
            return max((utc_now() - started).total_seconds(),
                       elapsed_at_entry + time.perf_counter() - monotonic_at_entry)

        def save() -> None:
            manifest["elapsed_seconds"] = elapsed()
            manifest["updated_utc"] = utc_now().isoformat()
            write_json(manifest_path, manifest, durable=True)

        def request_stop(signum: int, frame: object) -> None:
            nonlocal stop
            stop = True

        def allow(candidate) -> bool:
            durations = [item["wall_seconds"] for item in manifest["observations"]]
            remaining = TOTAL_SECONDS - REPORT_SECONDS - elapsed()
            if stop or remaining < admission_seconds(durations):
                manifest["stop_reason"] = "signal" if stop else "time_guard"
                save()
                return False
            current = folder / manifest["current_method"] / "state.json"
            number = len(json.loads(current.read_bytes())["evaluations"]) + 1
            print(f"{manifest['current_method']} {number}/{BUDGET}: {candidate}; "
                  f"training time remaining {remaining/60:.1f} min", flush=True)
            return True

        def observed(row: dict, seconds: float) -> None:
            manifest["observations"].append({
                "method": manifest["current_method"], "evaluation": row["evaluation"],
                "wall_seconds": seconds, "q": row["q"], "elapsed_seconds": elapsed(),
            })
            save()
            print(f"Committed {manifest['current_method']} #{row['evaluation']} Q={row['q']:.6f}, "
                  f"wall {seconds:.1f} s", flush=True)

        print(f"SERIES: {folder.resolve()} | deadline UTC {deadline.isoformat()}", flush=True)
        if resume:
            manifest["resume_count"] += 1
        manifest.pop("stop_reason", None)
        manifest.pop("error", None)
        manifest.update(status="running")
        save()
        previous_handler = signal.signal(signal.SIGINT, request_stop)
        try:
            for job in jobs:
                destination = folder / job.method
                exists = (destination / "state.json").exists()
                if exists and not resume:
                    raise ValueError("A new series cannot reuse an existing experiment.")
                if utc_now() >= deadline or elapsed() >= TOTAL_SECONDS - REPORT_SECONDS or stop:
                    manifest.setdefault("stop_reason", "signal" if stop else "time_guard")
                    break
                manifest["current_method"] = job.method
                save()
                state = run_experiment(destination, job, resume=exists,
                                       reference_path=None if exists else snapshot,
                                       before_evaluation=allow, after_evaluation=observed)
                if state["status"] != "completed":
                    break
            complete = all((folder / method / "state.json").exists()
                           and len(read_state(folder / method)["evaluations"]) == BUDGET for method in TRAINING_ORDER)
            manifest["status"] = "completed" if complete else "incomplete"
            if not complete:
                manifest.setdefault("stop_reason", "interrupted")
        except Exception as error:
            manifest.update(status="failed", error=str(error))
            raise
        finally:
            signal.signal(signal.SIGINT, previous_handler)
            manifest["current_method"] = None
            manifest["training_finished_utc"] = utc_now().isoformat()
            save()
        from .research_report import build_report

        build_report(folder, manifest)
        manifest["report_finished_utc"] = utc_now().isoformat()
        save()
        print(f"END: {manifest['status']} in {manifest['elapsed_seconds']/60:.2f} min", flush=True)
        return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--start-utc", type=datetime.fromisoformat)
    mode.add_argument("--resume", type=Path)
    mode.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.report is not None:
            from .research_report import build_report

            with run_lock(args.report):
                build_report(args.report, _read_manifest(args.report))
            return 0
        name = utc_now().strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
        folder = args.resume or RESULTS / "research_series" / name
        result = run_series(folder, args.start_utc, resume=args.resume is not None)
        return 0 if result["status"] == "completed" else 130
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
