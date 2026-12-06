"""Mathematics, replay, and plots tested with analytic scores only."""

from dataclasses import asdict, replace
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from MNIST.mnist_model import validate_hyperparameters
from MNIST.optimization.benchmark import compare
from MNIST.optimization.comparison_plots import plot_experiment
from MNIST.optimization.debug import DebugEvaluator, OPTIMUM, OPTIMUM_POINT, continuous_terms
from MNIST.optimization.experiment import Experiment, read_state, run_experiment
from MNIST.optimization.profiles import RESEARCH, SMOKE, smoke_training_subset
from MNIST.optimization.random_search import sample_configuration
from MNIST.optimization.space import configuration, normalize, reflect_unit
from MNIST.optimization.strategies import (
    GeneticSettings, METHODS, genetic_child, nelder_mead_slice, tournament_parent,
)


class MathematicsTests(unittest.TestCase):
    def test_exact_known_minimum_indicators_and_multimodality(self):
        for function in ("quadratic", "multimodal"):
            evaluator = DebugEvaluator(function)
            self.assertEqual(evaluator.evaluate(**OPTIMUM)["q"], .2)
            all_wrong = evaluator.evaluate(**(OPTIMUM | {"num_layers": 1, "hidden_size": 64, "batch_size": 128}))
            self.assertAlmostEqual(all_wrong["q"], .45)
            self.assertNotIn("metrics", all_wrong)
            with self.assertRaises(ValueError):
                evaluator.evaluate(**(OPTIMUM | {"dropout": .41}))
        point = OPTIMUM_POINT
        self.assertAlmostEqual(sum(continuous_terms((point[0] - .1, point[1] + .1), "quadratic").values()), .25)
        # A local well on the v slice between higher neighbouring peaks.
        center = sum(continuous_terms((point[0], point[1] + .2), "multimodal").values())
        self.assertGreater(center, .2)
        for distance in (.1, .3):
            self.assertGreater(sum(continuous_terms((point[0], point[1] + distance), "multimodal").values()), center)

    def test_normalization_and_mirror_bounds(self):
        self.assertEqual(normalize(.0001, 0), (0, 0))
        self.assertEqual(normalize(.003, .4), (1, 1))
        for value, expected in ((-.2, .2), (1.3, .7), (2.2, .2), (-2.2, .2), (1., 1.)):
            self.assertAlmostEqual(reflect_unit(value), expected)
        decoded = configuration((2, 128, 64), OPTIMUM_POINT)
        self.assertAlmostEqual(decoded.learning_rate, .0015)
        self.assertAlmostEqual(decoded.dropout, .15)

    def test_nelder_mead_operation_branches_and_coordinates(self):
        cases = [
            ("reflection", (1,), None, (.7, .3)),
            ("expansion", (-1, -2), (.8, .1), (.8, .1)),
            ("reflection", (-1, 0), (.8, .1), (.7, .3)),
            ("outside_contraction", (3, 2.5), (.65, .4), (.65, .4)),
            ("inside_contraction", (5, 3), (.55, .6), (.55, .6)),
            ("shrink", (5, 5, 1, 2), (.55, .6), (.5, .6)),
        ]
        for operation, scores, trial, final in cases:
            with self.subTest(operation=operation, scores=scores):
                events = []
                strategy = nelder_mead_slice((2, 128, 64), (.5, .5), .2, 1, events, 1)
                self.assertEqual(next(strategy).context["operation"], "initial")
                strategy.send(0)
                strategy.send(2)
                reflected = strategy.send(4)
                self.assertEqual(reflected.context["operation"], "reflection")
                self.assertTrue(math.dist(reflected.context["point"], (.7, .3)) < 1e-12)
                if trial is not None:
                    request = strategy.send(scores[0])
                    self.assertTrue(math.dist(request.context["point"], trial) < 1e-12)
                if operation == "shrink":
                    first = strategy.send(scores[1])
                    second = strategy.send(scores[2])
                    self.assertTrue(math.dist(first.context["point"], (.6, .5)) < 1e-12)
                    self.assertTrue(math.dist(second.context["point"], (.5, .6)) < 1e-12)
                with self.assertRaises(StopIteration):
                    strategy.send(scores[-1])
                self.assertEqual(events[-1]["operation"], operation)
                self.assertTrue(math.dist(events[-1]["vertices"][-1], final) < 1e-12)

    def test_tournament_and_mutation_keep_valid_genes(self):
        rng = random.Random(12)
        first = sample_configuration(rng)
        second = sample_configuration(rng)
        self.assertEqual(tournament_parent(rng, [(first, 1.2), (second, .9)], 2), second)
        self.assertEqual(genetic_child(rng, first, second, GeneticSettings(crossover=0, mutation=0)), first)
        for _ in range(50):
            child = genetic_child(rng, first, second, GeneticSettings(crossover=1, mutation=1))
            validate_hyperparameters(**asdict(child))

    def test_future_smoke_subset_is_fixed_and_has_its_own_reference(self):
        original = range(50_000)
        subset = smoke_training_subset(original)
        self.assertEqual(len(subset), 5_000)
        self.assertEqual(subset.indices, smoke_training_subset(original).indices)
        self.assertEqual(len(set(subset.indices)), len(subset))
        self.assertEqual((SMOKE.epochs, RESEARCH.train_size, RESEARCH.epochs), (2, 50_000, 8))
        self.assertNotEqual(SMOKE.reference_path, RESEARCH.reference_path)


class SearchExperimentsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_replay_preserves_history_and_never_reevaluates_all_three_methods(self):
        for method in METHODS:
            with self.subTest(method=method):
                run = self.root / method
                settings = Experiment(method, 75, 42)
                calls = []

                def evaluate(**configuration):
                    calls.append(configuration)
                    return self.debug_delegate(**configuration)

                with patch("MNIST.optimization.experiment.ObjectiveEvaluator", side_effect=AssertionError("MNIST training")):
                    with patch.object(DebugEvaluator, "evaluate", side_effect=evaluate) as spy:
                        first = run_experiment(run, settings, stop_requested=lambda: len(calls) == 41)
                        self.assertEqual(first["status"], "interrupted")
                        saved_csv = (run / "evaluations.csv").read_bytes()
                        first_candidates = calls.copy()
                        result = run_experiment(run, settings, resume=True)
                        self.assertEqual(len(calls), 75)
                        self.assertEqual(spy.call_count, 75)
                self.assertTrue((run / "evaluations.csv").read_bytes().startswith(saved_csv))
                self.assertEqual(len({tuple(candidate.values()) for candidate in calls}), 75)
                self.assertTrue(all(candidate not in first_candidates for candidate in calls[41:]))
                self.assertEqual(result["evaluations"][:41], first["evaluations"])
                self.assertEqual(result["status"], "completed")
                baseline = run_experiment(self.root / f"{method}_fresh", settings)
                self.assertEqual(result["evaluations"], baseline["evaluations"])
                self.assertEqual(result["cache"], baseline["cache"])
                self.assertEqual(read_state(run)["trace"], read_state(self.root / f"{method}_fresh")["trace"])
                self.assertNotIn("accuracy", (run / "evaluations.csv").read_text())
                with self.assertRaisesRegex(ValueError, "original method"):
                    run_experiment(run, replace(settings, seed=7), resume=True)

    def test_genetic_cache_hits_and_partial_generation_with_inactive_operators(self):
        options = GeneticSettings(population=6, tournament=2, elite=1, mutation=0, crossover=0)
        state = run_experiment(self.root / "ga", Experiment("genetic", 10, genetic=options))
        self.assertEqual(state["cache"]["unique"], 10)
        self.assertGreater(state["cache"]["hits"], 0)
        generations = state["trace"]["generations"]
        self.assertTrue(generations[0]["complete"])
        self.assertFalse(generations[-1]["complete"])
        self.assertTrue(1 < generations[-1]["evaluated_population"] < 6)
        self.assertLessEqual(generations[-1]["best_q"], generations[0]["best_q"])

    def test_quadratic_convergence_and_screening_coverage(self):
        for method, budget, tolerance in (("random_search", 900, .04), ("genetic", 150, .015), ("nelder_mead", 150, 1e-4)):
            # Exercise the strategy with a memory-only cache to avoid emitting 1,200 checkpoints.
            from MNIST.optimization.strategies import genetic_requests, hybrid_requests, random_requests

            trace = {}
            stream = {"random_search": lambda: random_requests(42),
                      "genetic": lambda: genetic_requests(42, GeneticSettings(), trace),
                      "nelder_mead": lambda: hybrid_requests(42, trace)}[method]()
            request = next(stream)
            scores = {}
            while len(scores) < budget:
                if request.candidate not in scores:
                    scores[request.candidate] = self.debug_delegate(**asdict(request.candidate))["q"]
                request = stream.send(scores[request.candidate])
            self.assertLess(min(scores.values()), .2 + tolerance, method)
            if method == "nelder_mead":
                self.assertEqual(len(trace["screening"]), 36)
                self.assertLess(len({tuple(item["a"]) for item in trace["simplices"]}), 36)

    def test_all_comparison_and_individual_debug_plots(self):
        runs = []
        for method in METHODS:
            for seed in (7, 42):
                directory = self.root / f"{method}_{seed}"
                run_experiment(directory, Experiment(method, 50, seed))
                runs.append(directory)
                if method == "nelder_mead" and seed == 42:
                    plots = plot_experiment(directory)
                    self.assertTrue((plots / "04_simplex.png").is_file())
                    self.assertEqual(len(list(plots.glob("*.png"))), 4)
        combined = self.root / "comparison"
        summary = compare(combined, runs, .23)
        self.assertEqual(summary["mode"], "DEBUG")
        self.assertEqual(len(summary["runs"]), 6)
        self.assertEqual(len(list(combined.glob("*.png"))), 4)
        for path in combined.glob("*.png"):
            with Image.open(path) as figure:
                self.assertGreaterEqual(figure.info["dpi"][0], 200)

    debug_delegate = staticmethod(DebugEvaluator().evaluate)


if __name__ == "__main__":
    unittest.main()
