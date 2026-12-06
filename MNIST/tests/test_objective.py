"""Mathematical/interface tests; MNIST training is replaced with numeric fixtures."""

from dataclasses import FrozenInstanceError
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

from MNIST import mnist_model as mnist
from MNIST import objective as obj


CONFIG = dict(num_layers=2, hidden_size=128, learning_rate=0.0017, batch_size=64, dropout=0.15)
METRICS = dict(error_rate=0.05, accuracy=0.95, training_time=20.0, num_parameters=100)
VERSIONS = {"python": "3.11", "torch": "test", "torchvision": "test", "numpy": "test"}


def reference(**overrides: object) -> obj.ReferenceMetrics:
    values = dict(e0=0.1, T0=10.0, N0=100, epochs=8, seed=42,
                  device="cpu", library_versions=VERSIONS)
    return obj.ReferenceMetrics(**(values | overrides))


class SearchSpaceTests(unittest.TestCase):
    def test_exactly_36_discrete_combinations(self) -> None:
        combinations = obj.DISCRETE_CONFIGURATIONS
        self.assertEqual(len(combinations), 36)
        self.assertEqual(len(set(combinations)), 36)
        self.assertIn((1, 32, 32), combinations)
        self.assertIn((3, 256, 128), combinations)

    def test_arbitrary_learning_rates_and_inclusive_bounds(self) -> None:
        for value in (0.0001, 0.0017, math.nextafter(0.0017, math.inf), 0.003):
            with self.subTest(value=value):
                mnist.validate_hyperparameters(**(CONFIG | {"learning_rate": value}))

    def test_arbitrary_dropout_and_inclusive_bounds(self) -> None:
        for value in (0.0, 0.15, math.nextafter(0.15, math.inf), 0.4):
            with self.subTest(value=value):
                mnist.validate_hyperparameters(**(CONFIG | {"dropout": value}))
                mnist.MNISTModel(dropout=value)

    def test_invalid_continuous_values(self) -> None:
        cases = {
            "learning_rate": (0.0, 0.00009, 0.00301, math.nan, math.inf, -math.inf, True, "0.001"),
            "dropout": (-0.01, 0.4001, math.nan, math.inf, -math.inf, False, "0.2"),
        }
        for name, values in cases.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    mnist.validate_hyperparameters(**(CONFIG | {name: value}))

    def test_discrete_variables_remain_discrete(self) -> None:
        for name, value in (("num_layers", 2.0), ("num_layers", True),
                            ("hidden_size", 33), ("batch_size", 96)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                mnist.validate_hyperparameters(**(CONFIG | {name: value}))

    def test_cli_accepts_continuous_values_without_training(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.json"
            with patch("sys.argv", ["mnist_model.py", "--learning-rate", "0.0017",
                                    "--dropout", "0.15", "--epochs", "1"]), \
                    patch.object(mnist, "load_data") as load, \
                    patch.object(mnist, "objective_function", return_value=METRICS) as train, \
                    patch.object(mnist, "RESULTS_PATH", output), patch("sys.stdout", io.StringIO()):
                mnist.main()
            load.assert_called_once()
            train.assert_called_once_with(**CONFIG, epochs=1, seed=42)
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["hyperparameters"]["dropout"], 0.15)
            self.assertEqual(payload["hyperparameters"]["epochs"], 1)


class CalculationTests(unittest.TestCase):
    def test_weighted_normalized_q(self) -> None:
        self.assertAlmostEqual(obj.calculate_q(0.05, 20, 100, 0.1, 10, 100), 0.9)

    def test_reference_has_unit_q(self) -> None:
        self.assertAlmostEqual(obj.calculate_q(0.1, 10, 100, 0.1, 10, 100), 1.0)

    def test_zero_error_is_allowed_for_candidate(self) -> None:
        self.assertAlmostEqual(obj.calculate_q(0, 10, 100, 0.1, 10, 100), 0.4)

    def test_invalid_normalization_constants(self) -> None:
        for index in (3, 4, 5):
            for value in (0, -1, math.nan, math.inf, True):
                args = [0.05, 20, 100, 0.1, 10, 100]
                args[index] = value
                with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                    obj.calculate_q(*args)

    def test_invalid_candidate_metrics(self) -> None:
        for index in (0, 1, 2):
            for value in (-1, math.nan, math.inf, True):
                args = [0.05, 20, 100, 0.1, 10, 100]
                args[index] = value
                with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                    obj.calculate_q(*args)


class ReferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "results" / "reference_metrics.json"

    def test_save_load_round_trip_with_metadata(self) -> None:
        expected = reference()
        obj.save_reference_metrics(expected, self.path)
        self.assertEqual(obj.load_reference_metrics(self.path), expected)
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(payload["epochs"], 8)
        self.assertEqual(payload["seed"], 42)
        self.assertEqual(payload["device"], "cpu")
        self.assertEqual(payload["library_versions"], VERSIONS)

    def test_existing_reference_is_never_overwritten(self) -> None:
        obj.save_reference_metrics(reference(), self.path)
        original = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            obj.save_reference_metrics(reference(T0=99), self.path)
        with patch.object(obj.mnist, "objective_function") as train:
            with self.assertRaises(FileExistsError):
                obj.calibrate_reference(self.path)
            train.assert_not_called()
        self.assertEqual(self.path.read_bytes(), original)

    def test_calibration_trains_three_times_and_aggregates_metrics(self) -> None:
        runs = [
            METRICS | {"error_rate": 0.02, "training_time": 30.0},
            METRICS | {"error_rate": 0.05, "training_time": 18.0},
            METRICS | {"error_rate": 0.03, "training_time": 20.0},
        ]
        with patch.object(obj, "current_device", return_value="cpu"), \
                patch.object(obj.mnist, "objective_function", side_effect=runs) as train, \
                patch("sys.stdout", io.StringIO()):
            actual = obj.calibrate_reference(self.path)
        expected_call = call(num_layers=2, hidden_size=128, learning_rate=0.001,
                             batch_size=64, dropout=0.2, epochs=8, seed=42)
        self.assertEqual(train.call_args_list, [expected_call] * 3)
        self.assertAlmostEqual(actual.e0, 0.10 / 3)
        self.assertEqual(actual.T0, 20.0)
        self.assertEqual(actual.N0, 100)
        self.assertEqual(actual.runs, tuple(runs))
        self.assertEqual(actual.cpu_threads, obj.CALIBRATION_CPU_THREADS)
        self.assertEqual(actual.interop_threads, obj.CALIBRATION_INTEROP_THREADS)
        self.assertEqual(obj.load_reference_metrics(self.path), actual)

    def test_explicit_replacement_archives_original_before_training(self) -> None:
        obj.save_reference_metrics(reference(), self.path)
        original = self.path.read_bytes()

        def verify_archive(**kwargs):
            backups = list((self.path.parent / "archive").glob("reference_metrics_*.json"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_bytes(), original)
            self.assertEqual(self.path.read_bytes(), original)
            return METRICS

        with patch.object(obj, "current_device", return_value="cpu"), \
                patch.object(obj.mnist, "objective_function", side_effect=verify_archive), \
                patch("sys.stdout", io.StringIO()):
            actual = obj.calibrate_reference(self.path, replace=True)
        self.assertEqual(obj.load_reference_metrics(self.path), actual)
        self.assertNotEqual(self.path.read_bytes(), original)

    def test_failed_recalibration_leaves_active_constants(self) -> None:
        obj.save_reference_metrics(reference(), self.path)
        original = self.path.read_bytes()
        with patch.object(obj, "current_device", return_value="cpu"), \
                patch.object(obj.mnist, "objective_function", side_effect=[METRICS, RuntimeError("Training failed")]), \
                patch("sys.stdout", io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "Training failed"):
                obj.calibrate_reference(self.path, replace=True)
        self.assertEqual(self.path.read_bytes(), original)

    def test_nonpositive_calibration_is_not_saved(self) -> None:
        with patch.object(obj, "current_device", return_value="cpu"), \
                patch.object(obj.mnist, "objective_function", return_value=METRICS | {"error_rate": 0}), \
                patch("sys.stdout", io.StringIO()):
            with self.assertRaises(ValueError):
                obj.calibrate_reference(self.path)
        self.assertFalse(self.path.exists())

    def test_missing_reference_does_not_trigger_training(self) -> None:
        with patch.object(obj.mnist, "objective_function") as train:
            with self.assertRaisesRegex(FileNotFoundError, "calibrate"):
                obj.ObjectiveEvaluator(self.path)
            train.assert_not_called()

    def test_invalid_reference_file(self) -> None:
        obj.save_reference_metrics(reference(), self.path)
        original = json.loads(self.path.read_text(encoding="utf-8"))
        for field, value in (("e0", 0), ("T0", -1), ("N0", math.inf),
                             ("library_versions", {}), ("epochs", 0)):
            with self.subTest(field=field):
                self.path.write_text(json.dumps(original | {field: value}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    obj.load_reference_metrics(self.path)

    def test_reference_and_version_metadata_are_immutable(self) -> None:
        versions = dict(VERSIONS)
        actual = reference(library_versions=versions)
        versions["torch"] = "changed"
        self.assertEqual(actual.library_versions["torch"], "test")
        with self.assertRaises(FrozenInstanceError):
            actual.e0 = 0.2
        with self.assertRaises(TypeError):
            actual.library_versions["torch"] = "changed"


class EvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "reference.json"
        obj.save_reference_metrics(reference(), self.path)
        device_patch = patch.object(obj, "current_device", return_value="cpu")
        self.device = device_patch.start()
        self.addCleanup(device_patch.stop)
        train_patch = patch.object(obj.mnist, "objective_function", side_effect=lambda **kw: dict(METRICS))
        self.train = train_patch.start()
        self.addCleanup(train_patch.stop)

    def test_cached_result_and_actual_training_count(self) -> None:
        evaluator = obj.ObjectiveEvaluator(self.path)
        first = evaluator.evaluate(**CONFIG)
        second = evaluator.evaluate(**CONFIG)
        self.assertEqual(first, second)
        self.assertEqual(first["hyperparameters"], CONFIG)
        self.assertEqual(first["metrics"], METRICS)
        self.assertAlmostEqual(first["q"], 0.9)
        self.assertEqual(evaluator.num_trainings, 1)
        self.train.assert_called_once_with(**CONFIG, epochs=8, seed=42)

    def test_neighbouring_float_values_are_not_rounded(self) -> None:
        evaluator = obj.ObjectiveEvaluator(self.path)
        evaluator.evaluate(**CONFIG)
        for name in ("learning_rate", "dropout"):
            changed = CONFIG | {name: math.nextafter(CONFIG[name], math.inf)}
            result = evaluator.evaluate(**changed)
            self.assertEqual(result["hyperparameters"][name], changed[name])
        self.assertEqual(evaluator.num_trainings, 3)
        self.assertEqual(self.train.call_count, 3)

    def test_signed_zero_uses_one_cache_entry(self) -> None:
        evaluator = obj.ObjectiveEvaluator(self.path)
        evaluator.evaluate(**(CONFIG | {"dropout": 0.0}))
        evaluator.evaluate(**(CONFIG | {"dropout": -0.0}))
        self.assertEqual(evaluator.num_trainings, 1)

    def test_discrete_changes_are_separate_configurations(self) -> None:
        evaluator = obj.ObjectiveEvaluator(self.path)
        evaluator.evaluate(**CONFIG)
        for name, value in (("num_layers", 1), ("hidden_size", 64), ("batch_size", 128)):
            evaluator.evaluate(**(CONFIG | {name: value}))
        self.assertEqual(evaluator.num_trainings, 4)

    def test_returned_dictionaries_cannot_corrupt_cache(self) -> None:
        evaluator = obj.ObjectiveEvaluator(self.path)
        first = evaluator.evaluate(**CONFIG)
        first["metrics"]["error_rate"] = 1.0
        first["hyperparameters"]["dropout"] = 0.4
        first["q"] = -1
        second = evaluator.evaluate(**CONFIG)
        second["metrics"]["error_rate"] = 0.9
        third = evaluator.evaluate(**CONFIG)
        self.assertEqual(third["metrics"], METRICS)
        self.assertEqual(third["hyperparameters"], CONFIG)
        self.assertAlmostEqual(third["q"], 0.9)

    def test_cache_can_be_disabled(self) -> None:
        evaluator = obj.ObjectiveEvaluator(self.path, use_cache=False)
        evaluator.evaluate(**CONFIG)
        evaluator.evaluate(**CONFIG)
        self.assertEqual(evaluator.num_trainings, 2)

    def test_incompatible_epochs_or_device_rejected_before_training(self) -> None:
        with self.assertRaisesRegex(ValueError, "Incompatible calibration"):
            obj.ObjectiveEvaluator(self.path, epochs=1)
        self.device.return_value = "cuda:0"
        with self.assertRaisesRegex(ValueError, "Incompatible calibration"):
            obj.ObjectiveEvaluator(self.path)
        self.train.assert_not_called()

    def test_device_is_checked_even_for_cache_hits(self) -> None:
        evaluator = obj.ObjectiveEvaluator(self.path)
        evaluator.evaluate(**CONFIG)
        self.device.return_value = "cuda:0"
        with self.assertRaisesRegex(ValueError, "Incompatible calibration"):
            evaluator.evaluate(**CONFIG)
        self.assertEqual(evaluator.num_trainings, 1)

    def test_evaluator_configures_and_checks_reference_threads(self) -> None:
        path = self.path.with_name("reference_with_threads.json")
        obj.save_reference_metrics(reference(cpu_threads=4, interop_threads=2), path)
        with patch.object(obj, "_configure_cpu_threads") as configure, \
                patch.object(obj.torch, "get_num_threads", return_value=4) as threads, \
                patch.object(obj.torch, "get_num_interop_threads", return_value=2):
            evaluator = obj.ObjectiveEvaluator(path)
            configure.assert_called_once_with(4, 2)
            evaluator.evaluate(**CONFIG)
            threads.return_value = 8
            with self.assertRaisesRegex(ValueError, "CPU threads"):
                evaluator.evaluate(**CONFIG)
        self.assertEqual(evaluator.num_trainings, 1)

    def test_invalid_candidate_does_not_train(self) -> None:
        evaluator = obj.ObjectiveEvaluator(self.path)
        with self.assertRaises(ValueError):
            evaluator.evaluate(**(CONFIG | {"dropout": math.nan}))
        self.train.assert_not_called()
        self.assertEqual(evaluator.num_trainings, 0)

    def test_failed_training_is_not_cached(self) -> None:
        evaluator = obj.ObjectiveEvaluator(self.path)
        self.train.side_effect = [RuntimeError("Training failed"), dict(METRICS)]
        with self.assertRaises(RuntimeError):
            evaluator.evaluate(**CONFIG)
        evaluator.evaluate(**CONFIG)
        self.assertEqual(self.train.call_count, 2)
        self.assertEqual(evaluator.num_trainings, 1)

    def test_reference_snapshot_does_not_change_during_search(self) -> None:
        evaluator = obj.ObjectiveEvaluator(self.path)
        self.path.write_text("{}", encoding="utf-8")
        result = evaluator.evaluate(**CONFIG)
        self.assertAlmostEqual(result["q"], 0.9)

    def test_seed_and_budget_are_forwarded_and_read_only(self) -> None:
        evaluator = obj.ObjectiveEvaluator(self.path, seed=17)
        evaluator.evaluate(**CONFIG)
        self.train.assert_called_once_with(**CONFIG, epochs=8, seed=17)
        with self.assertRaises(AttributeError):
            evaluator.seed = 42
        with self.assertRaises(AttributeError):
            evaluator.epochs = 1


if __name__ == "__main__":
    unittest.main()
