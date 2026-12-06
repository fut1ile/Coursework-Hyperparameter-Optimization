import csv
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from MNIST import demo, objective


VERSIONS = {"python": "3.11.0", "torch": "2.15.0+cpu", "torchvision": "0.29.2+cpu", "numpy": "2.4.6"}
QUICK_ERRORS = (0.11, 0.05, 0.07, 0.01, 0.03, 0.06)


class FakeEvaluator:
    def __init__(self, error_rates):
        self.error_rates = iter(error_rates)
        self.reference = objective.ReferenceMetrics(
            e0=0.1, T0=10, N0=100000, epochs=8, seed=42, device="cpu", library_versions=VERSIONS,
        )
        self.calls = []

    def evaluate(self, **configuration):
        self.calls.append(configuration)
        error = next(self.error_rates)
        if error is None:
            raise KeyboardInterrupt
        count = configuration["num_layers"] * 100
        metrics = {"error_rate": error, "accuracy": 1 - error, "training_time": 10.0, "num_parameters": count}
        return {"hyperparameters": configuration, "metrics": metrics, "q": objective.calculate_q(
            error, 10.0, count, self.reference.e0, self.reference.T0, self.reference.N0,
        )}


def coordinates(configuration):
    return demo.discrete_key(configuration), (float(configuration["learning_rate"]), float(configuration["dropout"]))


def read_json(run_dir, filename):
    return json.loads((run_dir / filename).read_text(encoding="utf-8"))


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.results = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(demo, "current_device", return_value="cpu"))
        self.enterContext(patch.object(demo, "library_versions", return_value=VERSIONS))
        self.output = self.enterContext(redirect_stdout(StringIO()))

    def assert_png(self, path):
        with Image.open(path) as image:
            self.assertEqual(image.format, "PNG")
            self.assertGreater(image.width, 500)
            self.assertGreater(image.height, 400)
            image.verify()

    def test_quick_configuration_order(self):
        cases = product(((1, 64, 32), (2, 128, 64), (3, 256, 128)), ((0.001, 0.2), (0.002, 0.1)))
        self.assertEqual([coordinates(row) for row in demo.build_configurations("quick")], list(cases))

    def test_grid_configurations_are_unique(self):
        cases = {((2, 128, 64), point) for point in product((0.0003, 0.001, 0.002), (0.0, 0.2, 0.4))}
        cases.update({((1, 64, 32), (0.001, 0.2)), ((3, 256, 128), (0.001, 0.2))})
        grid = [coordinates(row) for row in demo.build_configurations("grid")]
        self.assertEqual(len(grid), 11)
        self.assertEqual(set(grid), cases)

    def test_quick_artifacts_and_sampled_minima(self):
        evaluator = FakeEvaluator(QUICK_ERRORS)
        with patch.object(demo, "ObjectiveEvaluator", return_value=evaluator) as factory:
            run_dir = demo.run_demo("quick", results_dir=self.results)
        factory.assert_called_once_with(epochs=8, seed=42, use_cache=False)
        self.assertEqual(evaluator.calls, demo.build_configurations("quick"))

        with (run_dir / "evaluations.csv").open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            self.assertEqual(reader.fieldnames, [
                "num_layers", "hidden_size", "batch_size", "learning_rate", "dropout", "error_rate",
                "training_time", "num_parameters", "Q",
            ])
            rows = list(reader)
        self.assertEqual([float(row["error_rate"]) for row in rows], list(QUICK_ERRORS))
        self.assertEqual([int(row["num_layers"]) for row in rows], [1, 1, 2, 2, 3, 3])
        best = read_json(run_dir, "best_solution.json")
        self.assertEqual(coordinates(best), ((2, 128, 64), (0.002, 0.1)))
        self.assertAlmostEqual(best["Q"], 0.2604)
        self.assertEqual(best["Q"], min(float(row["Q"]) for row in rows))
        summary = read_json(run_dir, "summary.json")
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["completed_evaluations"], 6)
        self.assertEqual(summary["best_solution"], best)
        groups = {tuple(group["a"]): group for group in summary["F_sampled"]}
        self.assertEqual(set(groups), {(1, 64, 32), (2, 128, 64), (3, 256, 128)})
        for discrete, expected in {(1, 64, 32): 0.5002, (2, 128, 64): 0.2604, (3, 256, 128): 0.3806}.items():
            self.assertAlmostEqual(groups[discrete]["F_sampled"], expected)
            self.assertEqual(groups[discrete]["evaluated_count"], 2)
        report = (run_dir / "report.md").read_text(encoding="utf-8")
        for text in ("F_sampled(a)", "0.26040000", "только среди проверенных точек", "0.6·f1/e0"):
            self.assertIn(text, report)
        self.assert_png(run_dir / "q_by_evaluation.png")
        self.assert_png(run_dir / "best_q_progress.png")
        self.assertFalse((run_dir / "q_heatmap.png").exists())

    def test_grid_minimum_is_separate_from_best_overall(self):
        evaluator = FakeEvaluator((0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.02, 0.1, 0.1, 0.01, 0.08))
        run_dir = demo.run_demo("grid", results_dir=self.results, evaluator=evaluator)
        summary = read_json(run_dir, "summary.json")
        self.assertEqual(summary["completed_evaluations"], 11)
        self.assertEqual(coordinates(summary["grid_best"]), ((2, 128, 64), (0.002, 0.0)))
        self.assertAlmostEqual(summary["grid_best"]["Q"], 0.3204)
        self.assertEqual(coordinates(summary["best_solution"]), ((1, 64, 32), (0.001, 0.2)))
        self.assertIn("learning_rate=0.002, dropout=0", self.output.getvalue())
        self.assert_png(run_dir / "q_heatmap.png")

    def test_second_run_preserves_previous_files_and_records_version_difference(self):
        first = demo.run_demo("quick", results_dir=self.results, evaluator=FakeEvaluator(QUICK_ERRORS))
        original = {path.name: path.read_bytes() for path in first.iterdir()}
        with patch.object(demo, "library_versions", return_value={**VERSIONS, "python": "3.13.7"}):
            second = demo.run_demo("quick", results_dir=self.results, evaluator=FakeEvaluator(QUICK_ERRORS))
        self.assertNotEqual(first, second)
        self.assertEqual({path.name: path.read_bytes() for path in first.iterdir()}, original)
        self.assertEqual(read_json(second, "summary.json")["version_differences"], {
            "python": {"reference": "3.11.0", "runtime": "3.13.7"},
        })

    def test_interruption_preserves_evaluations_and_marks_report_partial(self):
        evaluator = FakeEvaluator((0.11, 0.05, None))
        with self.assertRaises(KeyboardInterrupt):
            demo.run_demo("quick", results_dir=self.results, evaluator=evaluator)
        run_dir, = self.results.iterdir()
        with (run_dir / "evaluations.csv").open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 2)
        summary = read_json(run_dir, "summary.json")
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["completed_evaluations"], 2)
        self.assertAlmostEqual(read_json(run_dir, "best_solution.json")["Q"], 0.5002)
        self.assertIn("не завершён", (run_dir / "report.md").read_text(encoding="utf-8"))

    def test_incompatible_calibration_stops_before_training(self):
        for change in ({"epochs": 1}, {"device": "cuda:0"}, {"seed": 7}):
            with self.subTest(change=change):
                evaluator = FakeEvaluator(QUICK_ERRORS)
                evaluator.reference = replace(evaluator.reference, **change)
                with self.assertRaisesRegex(ValueError, "Incompatible calibration"):
                    demo.run_demo("quick", results_dir=self.results, evaluator=evaluator)
                self.assertEqual(evaluator.calls, [])
                self.assertEqual(list(self.results.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
