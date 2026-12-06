"""Random Search tests with numeric fixtures in place of neural network training."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
from io import StringIO
from itertools import islice
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from MNIST import mnist_model as mnist
from MNIST.objective import calculate_q
from MNIST.optimization import random_search as rs
from MNIST.optimization.plots import replot
from MNIST.optimization.run_files import read_history, read_summary


REFERENCE = {
    "e0": 0.1, "T0": 10.0, "N0": 100, "epochs": 8, "seed": 42, "device": "cpu",
    "library_versions": {"python": "test", "torch": "test", "torchvision": "test", "numpy": "test"},
}


class FixtureEvaluator:
    def __init__(self) -> None:
        self.calls = []

    def evaluate(self, **candidate):
        self.calls.append(candidate)
        error = 0.03 + candidate["dropout"] * 0.2
        seconds = candidate["num_layers"] + 2.0
        parameters = candidate["hidden_size"] * 2
        return {
            "hyperparameters": candidate,
            "metrics": {
                "error_rate": error, "accuracy": 1 - error,
                "training_time": seconds, "num_parameters": parameters,
            },
            "q": calculate_q(error, seconds, parameters, REFERENCE["e0"], REFERENCE["T0"], REFERENCE["N0"]),
        }


class RandomSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.reference = self.root / "reference.json"
        self.reference.write_text(json.dumps(REFERENCE), encoding="utf-8")
        self.run_dir = self.root / "run"
        self.enterContext(redirect_stdout(StringIO()))

    def test_seed_controls_valid_candidates_and_log_uniform_median(self) -> None:
        rng = random.Random(42)
        samples = [rs.sample_configuration(rng) for _ in range(200)]
        other = random.Random(42)
        self.assertEqual(samples, [rs.sample_configuration(other) for _ in samples])
        self.assertNotEqual(samples[0], rs.sample_configuration(random.Random(43)))
        for sample in samples:
            mnist.validate_hyperparameters(**asdict(sample))
        # The lower half of a log-uniform interval is split by its geometric mean.
        center = math.sqrt(math.prod(mnist.LEARNING_RATE_BOUNDS))
        below = sum(sample.learning_rate < center for sample in samples)
        self.assertTrue(75 <= below <= 125, below)

    def test_duplicate_draws_do_not_consume_budget(self) -> None:
        first = rs.sample_configuration(random.Random(42))
        second = replace(first, dropout=math.nextafter(first.dropout, math.inf))
        evaluator = FixtureEvaluator()
        with patch.object(rs, "sample_configuration", side_effect=[first, first, second]):
            history = rs.run_search(
                self.run_dir, rs.SearchSettings(2), reference_path=self.reference, evaluator=evaluator,
            )
        self.assertEqual([row.configuration for row in history], [first, second])
        self.assertEqual(evaluator.calls, [asdict(first), asdict(second)])

    def test_resume_replays_seed_and_reuses_history_and_original_reference(self) -> None:
        settings = rs.SearchSettings(5)
        first = FixtureEvaluator()

        def stop() -> bool:
            # The stop flag is checked after the most recent row has been persisted.
            if first.calls:
                self.assertEqual(len(read_history(self.run_dir)), len(first.calls))
            return len(first.calls) == 2

        partial = rs.run_search(
            self.run_dir, settings, reference_path=self.reference, evaluator=first, stop_requested=stop,
        )
        self.assertEqual(len(partial), 2)
        self.assertEqual(read_summary(self.run_dir)["status"], "interrupted")
        original_snapshot = (self.run_dir / "reference_metrics.json").read_bytes()
        self.reference.write_text(json.dumps(REFERENCE | {"T0": 30}), encoding="utf-8")
        resumed = FixtureEvaluator()
        with patch.object(rs, "ObjectiveEvaluator", return_value=resumed) as factory:
            results = rs.run_search(self.run_dir, settings, resume=True, reference_path=self.reference)
        factory.assert_called_once_with(self.run_dir / "reference_metrics.json", epochs=8, seed=42)
        uninterrupted = FixtureEvaluator()
        same = rs.run_search(self.root / "same", settings, reference_path=self.reference, evaluator=uninterrupted)
        self.assertEqual(results, same)
        self.assertEqual(first.calls + resumed.calls, uninterrupted.calls)
        self.assertEqual(results, read_history(self.run_dir))
        self.assertEqual(original_snapshot, (self.run_dir / "reference_metrics.json").read_bytes())
        summary = read_summary(self.run_dir)
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["reference_metrics"], REFERENCE)
        self.assertEqual(summary["remaining_budget"], 0)
        winner = min(results, key=lambda row: row.Q)
        self.assertEqual(summary["best_solution"], winner.as_row())
        self.assertEqual(json.loads((self.run_dir / "best_solution.json").read_text(encoding="utf-8")), winner.as_row())
        for index, row in enumerate(results, start=1):
            self.assertEqual(row.best_Q_so_far, min(previous.Q for previous in results[:index]))
        with patch.object(rs, "ObjectiveEvaluator") as factory:
            rs.run_search(self.run_dir, settings, resume=True)
        factory.assert_not_called()

    def test_abort_during_an_evaluation_persists_only_completed_rows(self) -> None:
        fake = FixtureEvaluator()
        original = fake.evaluate

        def interrupted(**candidate):
            if fake.calls:
                raise KeyboardInterrupt
            return original(**candidate)

        with patch.object(fake, "evaluate", side_effect=interrupted):
            recorded = rs.run_search(
                self.run_dir, rs.SearchSettings(3), reference_path=self.reference, evaluator=fake,
            )
        self.assertEqual(recorded, read_history(self.run_dir))
        self.assertEqual(len(recorded), 1)
        self.assertEqual(read_summary(self.run_dir)["status"], "interrupted")

    def test_resume_rejects_changed_settings_or_calibration(self) -> None:
        settings = rs.SearchSettings(2)
        rs.run_search(
            self.run_dir, settings, reference_path=self.reference, evaluator=FixtureEvaluator(),
            stop_requested=lambda: True,
        )
        with self.assertRaisesRegex(ValueError, "saved budget"):
            rs.run_search(self.run_dir, rs.SearchSettings(3), resume=True)
        (self.run_dir / "reference_metrics.json").write_text(json.dumps(REFERENCE | {"e0": 0.2}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "snapshot has changed"):
            rs.run_search(self.run_dir, settings, resume=True)

    def test_cli_extends_completed_legacy_run_from_five_to_thirty(self) -> None:
        settings = rs.SearchSettings(5, search_seed=77)
        initial = rs.run_search(
            self.run_dir, settings, reference_path=self.reference, evaluator=FixtureEvaluator(),
        )
        summary_path = self.run_dir / "summary.json"
        original_summary = read_summary(self.run_dir)
        del original_summary["budget_history"]  # An experiment created before this feature.
        summary_path.write_text(json.dumps(original_summary), encoding="utf-8")
        csv_path = self.run_dir / "evaluations.csv"
        original_csv = csv_path.read_bytes()
        snapshot = self.run_dir / "reference_metrics.json"
        original_reference = snapshot.read_bytes()
        evaluator = FixtureEvaluator()
        cli = ["random_search", "--extend-budget", str(self.run_dir), "--budget", "30"]
        with patch("sys.argv", cli), patch.object(rs, "ObjectiveEvaluator", return_value=evaluator) as factory, \
                patch("MNIST.optimization.plots.replot", return_value=self.run_dir / "plots"):
            self.assertEqual(rs.main(), 0)
        factory.assert_called_once_with(snapshot, epochs=8, seed=42)
        rows = read_history(self.run_dir)
        self.assertEqual(len(rows), 30)
        self.assertEqual(rows[:5], initial)
        self.assertTrue(csv_path.read_bytes().startswith(original_csv))
        self.assertEqual(snapshot.read_bytes(), original_reference)
        expected = list(islice(rs.unique_configurations(settings.search_seed), 30))
        self.assertEqual([row.configuration for row in rows], expected)
        self.assertEqual(evaluator.calls, [asdict(point) for point in expected[5:]])
        summary = read_summary(self.run_dir)
        self.assertEqual(summary["settings"], asdict(replace(settings, budget=30)))
        self.assertEqual(summary["budget"], 30)
        self.assertEqual(summary["remaining_budget"], 0)
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(len(summary["budget_history"]), 1)
        change = summary["budget_history"][0]
        self.assertEqual((change["previous_budget"], change["new_budget"], change["completed_evaluations"]), (5, 30, 5))
        self.assertTrue(change["changed_at_utc"].endswith("+00:00"))
        report = (self.run_dir / "report.md").read_text(encoding="utf-8")
        self.assertIn("Решения ранжированы по возрастанию Q.", report)

    def test_extend_interrupted_run_and_resume_at_new_budget(self) -> None:
        settings = rs.SearchSettings(5)
        first = FixtureEvaluator()
        rs.run_search(
            self.run_dir, settings, reference_path=self.reference, evaluator=first,
            stop_requested=lambda: len(first.calls) == 2,
        )
        second = FixtureEvaluator()
        rs.run_search(
            self.run_dir, settings, resume=True, new_budget=8, evaluator=second,
            stop_requested=lambda: len(second.calls) == 1,
        )
        summary = read_summary(self.run_dir)
        self.assertEqual((summary["status"], summary["completed_evaluations"], summary["remaining_budget"]),
                         ("interrupted", 3, 5))
        old_history = summary["budget_history"]
        with self.assertRaisesRegex(ValueError, "saved budget"):
            rs.run_search(self.run_dir, settings, resume=True, evaluator=FixtureEvaluator())
        final = FixtureEvaluator()
        rs.run_search(self.run_dir, replace(settings, budget=8), resume=True, evaluator=final)
        self.assertEqual(read_summary(self.run_dir)["budget_history"], old_history)
        self.assertEqual(first.calls + second.calls + final.calls,
                         [asdict(point) for point in islice(rs.unique_configurations(settings.search_seed), 8)])
        rs.run_search(
            self.run_dir, replace(settings, budget=8), resume=True, new_budget=9, evaluator=FixtureEvaluator(),
        )
        changes = read_summary(self.run_dir)["budget_history"]
        self.assertEqual(changes[:-1], old_history)
        self.assertEqual((changes[-1]["previous_budget"], changes[-1]["new_budget"]), (8, 9))

    def test_rejected_extensions_leave_existing_files_intact(self) -> None:
        settings = rs.SearchSettings(5)
        evaluator = FixtureEvaluator()
        rs.run_search(
            self.run_dir, settings, reference_path=self.reference, evaluator=evaluator,
            stop_requested=lambda: len(evaluator.calls) == 2,
        )
        before = {path: path.read_bytes() for path in self.run_dir.iterdir() if path.name != ".lock"}
        fresh = FixtureEvaluator()
        for budget, error in ((1, "below the number"), (3, "greater than"), (5, "greater than")):
            with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, error):
                rs.run_search(self.run_dir, settings, resume=True, new_budget=budget, evaluator=fresh)
        cli = ["random_search", "--extend-budget", str(self.run_dir), "--budget", "30", "--search-seed", "9"]
        with patch("sys.argv", cli), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exit_error:
            rs.main()
        self.assertEqual(exit_error.exception.code, 2)
        with patch.object(rs, "ObjectiveEvaluator", side_effect=ValueError("Incompatible calibration")):
            with self.assertRaisesRegex(ValueError, "Incompatible calibration"):
                rs.run_search(self.run_dir, settings, resume=True, new_budget=30)
        self.assertEqual(fresh.calls, [])
        self.assertEqual({path: path.read_bytes() for path in before}, before)

    def test_replot_renders_six_high_resolution_pngs_after_extension(self) -> None:
        settings = rs.SearchSettings(5)
        rs.run_search(
            self.run_dir, settings, reference_path=self.reference, evaluator=FixtureEvaluator(),
        )
        rs.run_search(self.run_dir, settings, resume=True, new_budget=31, evaluator=FixtureEvaluator())
        summary = read_summary(self.run_dir)
        self.assertEqual((summary["completed_evaluations"], summary["budget"]), (31, 31))
        csv_before = (self.run_dir / "evaluations.csv").read_bytes()
        with patch.object(mnist, "objective_function", side_effect=AssertionError("Plotting must not train")):
            plots = replot(self.run_dir)
        names = {
            "01_convergence.png", "02_all_solutions.png", "03_objective_components.png",
            "04_search_space.png", "05_top_models.png", "06_summary_dashboard.png",
        }
        self.assertEqual({path.name for path in plots.iterdir()}, names)
        for path in plots.iterdir():
            with self.subTest(path=path.name), Image.open(path) as figure:
                self.assertEqual(figure.format, "PNG")
                self.assertGreaterEqual(figure.info["dpi"][0], 200)
                self.assertGreaterEqual(figure.width, 1000)
        self.assertEqual(csv_before, (self.run_dir / "evaluations.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
