"""Profile isolation, hybrid variants and checkpoint recovery without model training."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from MNIST import mnist_model as mnist, objective
from MNIST.optimization import experiment, profiles, run_files
from MNIST.optimization.benchmark import compare
from MNIST.optimization.debug import DebugEvaluator, OPTIMUM, OPTIMUM_A, discrete_penalty, optimum_point
from MNIST.optimization.space import configuration
from MNIST.optimization.strategies import HybridSettings, METHODS


class InfrastructureTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_coupled_has_architecture_specific_optima_inside_the_domain(self):
        evaluator = DebugEvaluator("coupled")
        self.assertEqual(evaluator.evaluate(**OPTIMUM)["q"], .2)
        centers = set()
        for architecture in objective.DISCRETE_CONFIGURATIONS:
            point = optimum_point("coupled", architecture)
            self.assertTrue(all(0 < coordinate < 1 for coordinate in point))
            centers.add(point)
            score = evaluator.evaluate(**vars(configuration(architecture, point)))["q"]
            self.assertAlmostEqual(score, .2 + discrete_penalty(architecture))
            if architecture != OPTIMUM_A:
                self.assertGreater(score, .2)
                misplaced = evaluator.evaluate(**vars(configuration(architecture, optimum_point("coupled", OPTIMUM_A))))
                self.assertGreater(misplaced["q"], score)
        self.assertEqual(len(centers), 36)

    def test_interleaving_starts_locally_with_budget_five_and_replays(self):
        interleaved = experiment.Experiment("nelder_mead", 5, mode="debug", function="coupled",
                                            hybrid=HybridSettings("interleaved", restarts=0))
        full = replace(interleaved, hybrid=HybridSettings())
        first_dir = self.root / "interleaved"
        def stop():
            return len(experiment.read_state(first_dir)["evaluations"]) >= 3

        partial = experiment.run_experiment(first_dir, interleaved, stop_requested=stop)
        self.assertEqual(partial["status"], "interrupted")
        with self.assertRaisesRegex(ValueError, "original method"):
            experiment.run_experiment(first_dir, full, resume=True)
        result = experiment.run_experiment(first_dir, interleaved, resume=True)
        baseline = experiment.run_experiment(self.root / "screen_all", full)
        self.assertEqual(result["evaluations"][:3], partial["evaluations"])
        self.assertEqual(len(result["trace"]["screening"]), 1)
        self.assertEqual(len(result["evaluations"]), 5)
        self.assertIn("slice", result["evaluations"][1]["context"])
        self.assertEqual(len(baseline["trace"]["screening"]), 5)
        self.assertEqual(baseline["trace"]["simplices"], [])
        self.assertEqual(result["strategy"]["variant"], "interleaved")
        self.assertEqual(result["strategy"]["version"], 1)
        self.assertEqual(result["strategy"]["random_restarts"]["count"], 0)
        summary = compare(self.root / "compare", [first_dir, self.root / "screen_all"], .24)
        self.assertEqual(set(summary["statistics"]), {"nelder_mead:interleaved", "nelder_mead:screen_all"})
        changed = replace(interleaved, hybrid=HybridSettings("interleaved", restarts=2), seed=12)
        experiment.run_experiment(self.root / "changed", changed)
        with self.assertRaisesRegex(ValueError, "strategy versions or restart settings"):
            compare(self.root / "invalid", [first_dir, self.root / "changed"], .24)

    def test_smoke_calibration_and_all_algorithms_reuse_the_fixed_data(self):
        training, validation = range(50_000), range(10_000)
        calls = []

        def loaders(train_set, validation_set, batch_size, seed):
            self.assertEqual(len(train_set), 5_000)
            self.assertIs(validation_set, validation)
            self.assertEqual(seed, 42)
            calls.append(train_set)
            return "training", "validation"

        path = self.root / "reference.json"
        profiles.load_smoke_data.cache_clear()
        self.addCleanup(profiles.load_smoke_data.cache_clear)
        with (
            patch.object(mnist, "load_data", return_value=(training, validation)) as raw_data,
            patch.object(mnist, "create_data_loaders", side_effect=loaders),
            patch.object(mnist, "set_seed"),
            patch.object(mnist, "train_model", return_value=2.0) as train,
            patch.object(mnist, "evaluate_model", return_value=.94),
            patch.object(objective, "current_device", return_value="cpu"),
            patch.object(objective, "_configure_cpu_threads"),
            patch.object(objective.torch, "get_num_threads", return_value=6),
            patch.object(objective.torch, "get_num_interop_threads", return_value=6),
            redirect_stdout(StringIO()),
        ):
            reference = objective.calibrate_reference(path, profile="smoke")
            for method in METHODS:
                settings = experiment.Experiment(method, 5, mode="smoke", hybrid=(
                    HybridSettings("interleaved") if method == "nelder_mead" else HybridSettings()
                ))
                folder = self.root / method
                state = experiment.run_experiment(folder, settings, reference_path=path)
                self.assertEqual(state["reference"]["profile"], "smoke")
                self.assertEqual(len(state["evaluations"]), 5)
                self.assertTrue(all("metrics" in row for row in state["evaluations"]))
                self.assertIn("SMOKE", (folder / "evaluations.csv").read_text())
                experiment.run_experiment(folder, settings, resume=True)
            raw_data.assert_called_once()
            self.assertEqual(train.call_count, 18)
            self.assertTrue(all(call.args[2] == 2 for call in train.call_args_list))
        self.assertEqual((reference.epochs, reference.training_settings["train_size"]), (2, 5_000))
        self.assertEqual(reference.training_settings["subset_version"], profiles.SMOKE_SUBSET_VERSION)
        self.assertTrue(all(subset is calls[0] for subset in calls))
        self.assertEqual(len(set(calls[0].indices)), 5_000)
        self.assertIn("smoke", profiles.SMOKE.reference_path.parts)
        self.assertIn("smoke", experiment.Experiment("genetic", 5, mode="smoke").path().parts)

    def test_calibration_profiles_cannot_be_substituted(self):
        with self.assertRaisesRegex(ValueError, "reserved"):
            objective.calibrate_reference(profiles.RESEARCH.reference_path, profile="smoke")
        with self.assertRaisesRegex(ValueError, "Incompatible calibration profile"):
            experiment.run_experiment(self.root / "bad_smoke", experiment.Experiment("genetic", 5, mode="smoke"),
                                      reference_path=profiles.RESEARCH.reference_path)
        with self.assertRaisesRegex(ValueError, "DEBUG does not use"):
            experiment.run_experiment(self.root / "bad_debug", experiment.Experiment("genetic", 5),
                                      reference_path=profiles.RESEARCH.reference_path)
        forged = json.loads(profiles.RESEARCH.reference_path.read_bytes())
        forged.update(profile="smoke", epochs=2)
        bad = self.root / "forged.json"
        bad.write_text(json.dumps(forged))
        with self.assertRaisesRegex(ValueError, "subset metadata"):
            experiment.run_experiment(self.root / "bad_subset", experiment.Experiment("genetic", 5, mode="smoke"),
                                      reference_path=bad)

    def test_windows_transient_replace_is_retried(self):
        path = self.root / "report.md"
        path.write_text("before")
        replace_file = Path.replace
        tries = []

        def transient(source, destination):
            tries.append(destination)
            if len(tries) <= 2:
                error = PermissionError("sharing violation")
                error.winerror = 32
                raise error
            return replace_file(source, destination)

        with patch.object(Path, "replace", transient), patch.object(run_files, "sleep") as pause:
            run_files.write_text(path, "after")
        self.assertEqual(len(tries), 3)
        self.assertEqual(pause.call_count, 2)
        self.assertEqual(path.read_text(), "after")

    @unittest.skipUnless(os.name == "nt", "requires Windows share flags")
    def test_actual_windows_lock_on_report_is_recoverable_without_reevaluation(self):
        import ctypes
        from ctypes import wintypes

        directory = self.root / "locked"
        settings = experiment.Experiment("random_search", 4)
        stop = iter((False, True))
        experiment.run_experiment(directory, settings, stop_requested=lambda: next(stop))
        report = directory / "report.md"
        before = report.read_bytes()
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateFileW.argtypes = (
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        )
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.CreateFileW(str(report), 0x80000000, 0x3, None, 3, 0x80, None)  # No FILE_SHARE_DELETE.
        self.assertNotEqual(handle, ctypes.c_void_p(-1).value)
        try:
            with patch.object(run_files, "sleep"), redirect_stderr(StringIO()):
                state = experiment.run_experiment(directory, settings, resume=True)
            self.assertEqual(state["status"], "completed")
            self.assertEqual(len(state["evaluations"]), 4)
            self.assertIn("report.md", state["export_errors"])
            self.assertEqual(report.read_bytes(), before)
        finally:
            kernel.CloseHandle(handle)
        with patch.object(experiment, "DebugEvaluator", side_effect=AssertionError("Must not reevaluate")):
            recovered = experiment.run_experiment(directory, settings, resume=True)
        self.assertEqual(recovered["evaluations"], state["evaluations"])
        self.assertEqual(recovered["export_errors"], {})
        self.assertNotEqual(report.read_bytes(), before)

    def test_failed_authoritative_write_resumes_from_last_durable_evaluation(self):
        directory = self.root / "failure"
        settings = experiment.Experiment("random_search", 4)
        write = experiment.write_json

        def disk_failure(path, state, **kwargs):
            if path.name == "state.json" and len(state["evaluations"]) == 2:
                raise OSError("disk full")
            return write(path, state, **kwargs)

        with patch.object(experiment, "write_json", side_effect=disk_failure):
            with self.assertRaisesRegex(OSError, "disk full"):
                experiment.run_experiment(directory, settings)
        committed = experiment.read_state(directory)["evaluations"]
        self.assertEqual(len(committed), 1)
        with patch.object(experiment, "DebugEvaluator", wraps=DebugEvaluator) as factory:
            recovered = experiment.run_experiment(directory, settings, resume=True)
        factory.assert_called_once_with("quadratic")
        self.assertEqual(recovered["evaluations"][:1], committed)
        self.assertEqual(recovered["evaluations"], experiment.run_experiment(self.root / "fresh", settings)["evaluations"])


if __name__ == "__main__":
    unittest.main()
