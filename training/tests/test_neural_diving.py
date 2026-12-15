"""Run from the parent directory with unittest discovery.

    python -m unittest discover -s tests -p test_neural_diving.py -v

The module under test is neural_diving.py. Tensor and mocked-pool tests need
no Gurobi license. Real-model checks skip if a license cannot be initialized.
"""

import contextlib
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gurobipy as gp
import torch
from torch import nn
from torch.nn import functional as F

# Running this file directly puts tests/ on the import path. Add its parent
# so Python can also find the sibling neural_diving.py training module.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neural_diving import (  # noqa: E402
    NeuralDivingGNN,
    NeuralDivingTrainer,
    ScheduleMILP,
    SolutionCollector,
    main,
    save_atomic,
)


def make_graph(variable_count=4):
    """Create a small connected graph with two binary prediction targets."""
    return {
        "variables": torch.ones(variable_count, 10),
        "constraints": torch.ones(1, 5),
        "adjacency": torch.sparse_coo_tensor(
            [([0] * variable_count), list(range(variable_count))],
            torch.ones(variable_count),
            (1, variable_count),
        ).coalesce(),
        "indices": torch.tensor([0, variable_count - 1]),
    }


def make_example():
    """Provide two differently priced solutions for the same graph."""
    return {
        "graph": make_graph(),
        "assignments": torch.tensor([[0, 1], [1, 0]], dtype=torch.uint8),
        "makespans": torch.tensor([10.0, 12.0], dtype=torch.float64),
    }


class FixedLogits(nn.Module):
    """Expose known predictions so loss tests can calculate their answers."""

    def __init__(self, acceptance=0.5):
        super().__init__()
        self.values = nn.Parameter(torch.tensor([0.8, -0.6]))
        self.gates = nn.Parameter(
            torch.full((2,), math.log(acceptance / (1 - acceptance)))
        )

    def forward(self, graph):
        """Return fixed logits independently of graph structure."""
        return self.values, self.gates


class NeuralDivingUnitTests(unittest.TestCase):
    """Check learning, sampling and persistence with controlled inputs."""

    def setUp(self):
        """Preserve random state and create isolated temporary files."""
        self.random_state = torch.random.get_rng_state()
        torch.manual_seed(10)
        self.temporary = tempfile.TemporaryDirectory(
            dir=Path(__file__).resolve().parent
        )
        self.directory = Path(self.temporary.name)

    def tearDown(self):
        """Restore random state and remove this test's temporary files."""
        torch.random.set_rng_state(self.random_state)
        self.temporary.cleanup()

    def test_forward_accepts_different_graph_sizes(self):
        """One network must handle multiple graph sizes."""
        network = NeuralDivingGNN(hidden=8)
        for count in [3, 7]:
            with self.subTest(variable_count=count):
                values, gates = network(make_graph(count))
                self.assertEqual(values.shape, (2,))
                self.assertEqual(gates.shape, (2,))
                self.assertTrue(torch.isfinite(values).all())
                self.assertTrue(torch.isfinite(gates).all())

    def test_loss_matches_weighted_solution_likelihood(self):
        """Compare the loss with an explicit sum over each solver solution."""
        example = make_example()
        network = FixedLogits(acceptance=0.6)
        trainer = NeuralDivingTrainer(network, coverage=0.5)
        values, acceptance = network(example["graph"])
        gates = acceptance.sigmoid()
        weights = torch.softmax(-example["makespans"], dim=0)
        expected = sum(
            weight
            * (
                gates
                * F.binary_cross_entropy_with_logits(
                    values, labels.float(), reduction="none"
                )
            ).sum()
            / gates.sum()
            for weight, labels in zip(weights, example["assignments"])
        )
        torch.testing.assert_close(
            trainer.loss(example).double(), expected.double()
        )

    def test_cheaper_solutions_have_more_influence(self):
        """Predictions matching the cheaper solution should have lower loss."""
        network = FixedLogits()
        with torch.no_grad():
            network.values.copy_(torch.tensor([-4.0, 4.0]))
        trainer = NeuralDivingTrainer(network)
        good = make_example()
        reversed_costs = dict(good, makespans=good["makespans"].flip(0))
        self.assertLess(
            trainer.loss(good).item(), trainer.loss(reversed_costs).item()
        )

    def test_coverage_penalty_increases_below_target(self):
        """Uniform gates isolate the penalty from the prediction loss."""
        below = NeuralDivingTrainer(FixedLogits(0.25), coverage=0.75)
        at_target = NeuralDivingTrainer(FixedLogits(0.75), coverage=0.75)
        difference = below.loss(make_example()) - at_target.loss(
            make_example()
        )
        self.assertAlmostEqual(difference.item(), 32 * (0.75 - 0.25) ** 2)

    def test_both_output_heads_receive_gradients(self):
        """Training must update value predictions and the fixing decisions."""
        network = NeuralDivingGNN(hidden=8)
        with torch.no_grad():
            network.heads.bias[1] = -2
        trainer = NeuralDivingTrainer(network, coverage=0.8)
        trainer.loss(make_example()).backward()
        for row in network.heads.weight.grad:
            self.assertTrue(torch.isfinite(row).all())
            self.assertGreater(row.abs().sum().item(), 0)

    def test_invalid_coverage_is_rejected(self):
        """Reject fractions outside the supported interval (0, 1]."""
        for coverage in [0, -0.1, 1.1]:
            with (
                self.subTest(coverage=coverage),
                self.assertRaises(ValueError),
            ):
                NeuralDivingTrainer(NeuralDivingGNN(), coverage=coverage)

    def test_sampling_uses_only_accepted_target_variables(self):
        """Force sampling outcomes to check target indexing."""
        network = NeuralDivingGNN(hidden=8)
        with torch.no_grad():
            for parameter in network.parameters():
                parameter.zero_()
            network.heads.bias.copy_(torch.tensor([1000.0, 1000.0]))
        model = Mock()
        model.getVars.return_value = [
            SimpleNamespace(VarName=name)
            for name in ["A001001", "s001", "f001", "X001002"]
        ]
        with patch.object(ScheduleMILP, "graph", return_value=make_graph()):
            fixings = network.sample_fixings(model, object())
            self.assertEqual(fixings, {"A001001": 1, "X001002": 1})
            with torch.no_grad():
                network.heads.bias[1] = -1000
            self.assertEqual(network.sample_fixings(model, object()), {})

    def test_failed_save_preserves_existing_checkpoint(self):
        """A failed save must preserve the previous checkpoint."""
        destination = self.directory / "checkpoint.pt"
        save_atomic({"epoch": 3}, destination)
        with patch("torch.save", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                save_atomic({"epoch": 4}, destination)
        self.assertEqual(
            torch.load(destination, weights_only=True), {"epoch": 3}
        )
        self.assertEqual(list(self.directory.iterdir()), [destination])

    def test_fit_splits_instances_and_reloads_checkpoint(self):
        """Keep validation instances separate and reload saved weights."""
        paths = []
        for index in range(5):
            path = self.directory / f"problem_{index:05d}.pt"
            save_atomic(dict(make_example(), instance=index), path)
            paths.append(path)
        network = NeuralDivingGNN(hidden=8)
        trainer = NeuralDivingTrainer(network)
        loss_function = trainer.loss
        visited = {True: set(), False: set()}

        def record_instance(example):
            """Record instances visited during training and validation."""
            visited[network.training].add(example["instance"])
            return loss_function(example)

        checkpoint = self.directory / "last.pt"
        with patch.object(trainer, "loss", side_effect=record_instance):
            with contextlib.redirect_stdout(io.StringIO()):
                final_loss = trainer.fit(paths, checkpoint, epochs=2)
        self.assertTrue(math.isfinite(final_loss))
        self.assertTrue(visited[True].isdisjoint(visited[False]))
        self.assertEqual(len(visited[True]), 4)
        self.assertEqual(len(visited[False]), 1)
        saved = torch.load(checkpoint, weights_only=True)
        self.assertEqual(saved["epoch"], 2)
        self.assertEqual(saved["checkpoint_selection"], "last")
        loaded = NeuralDivingGNN.load(checkpoint)
        self.assertFalse(loaded.training)
        for name, tensor in loaded.state_dict().items():
            torch.testing.assert_close(tensor, saved["weights"][name])
        # Compare evaluation outputs as well as the serialized parameters.
        network.eval()
        with torch.no_grad():
            for actual, reference in zip(
                loaded(make_graph()), network(make_graph())
            ):
                torch.testing.assert_close(actual, reference)

    def test_logging_and_checkpoint_follow_final_epoch(self):
        """Save final weights even when an earlier epoch had a lower loss."""
        paths = []
        for index in range(2):
            path = self.directory / f"problem_{index:05d}.pt"
            save_atomic(make_example(), path)
            paths.append(path)
        network = NeuralDivingGNN(hidden=8)
        trainer = NeuralDivingTrainer(network)
        original_loss = trainer.loss
        validation_losses = iter([0.4, 0.2, 0.3])
        run = Mock(id="test-run")
        run.summary = {}
        writer = Mock()

        def controlled_loss(example):
            """Prescribe validation losses while training normally."""
            if network.training:
                return original_loss(example)
            return torch.tensor(next(validation_losses), dtype=torch.float64)

        checkpoint = self.directory / "last.pt"
        with patch.object(trainer, "loss", side_effect=controlled_loss):
            with contextlib.redirect_stdout(io.StringIO()):
                final_loss = trainer.fit(
                    paths,
                    checkpoint,
                    epochs=3,
                    wandb_run=run,
                    writer=writer,
                )
        saved = torch.load(checkpoint, weights_only=True)
        self.assertEqual(saved["epoch"], 3)
        self.assertAlmostEqual(saved["validation_loss"], 0.3)
        self.assertAlmostEqual(final_loss, 0.3)
        self.assertEqual(saved["checkpoint_selection"], "last")
        for name, tensor in network.state_dict().items():
            torch.testing.assert_close(saved["weights"][name], tensor)
        self.assertEqual(saved["wandb_run_id"], "test-run")
        self.assertEqual(run.summary["best_epoch"], 2)
        self.assertEqual(run.summary["checkpoint_epoch"], 3)
        self.assertAlmostEqual(run.summary["checkpoint_validation_loss"], 0.3)
        self.assertEqual(run.summary["last_checkpoint"], "last.pt")
        self.assertEqual(run.log.call_count, 3)
        self.assertEqual(writer.add_scalar.call_count, 9)
        last_log = run.log.call_args.args[0]
        self.assertEqual(last_log["steps"], 3)
        self.assertAlmostEqual(last_log["validation_loss"], 0.3)
        self.assertAlmostEqual(last_log["best_validation_loss"], 0.2)

    def test_fit_rejects_too_few_instances(self):
        """Training requires separate training and validation instances."""
        trainer = NeuralDivingTrainer(NeuralDivingGNN())
        with self.assertRaises(ValueError):
            trainer.fit([], self.directory / "best.pt")

    def test_iteration_budget_counts_updates_and_batch_samples(self):
        """Two iterations with batch size three must perform two updates."""
        paths = []
        for index in range(2):
            path = self.directory / f"problem_{index:05d}.pt"
            save_atomic(make_example(), path)
            paths.append(path)
        network = NeuralDivingGNN(hidden=8)
        trainer = NeuralDivingTrainer(network)
        original_loss = trainer.loss
        samples = []

        def count_training_samples(example):
            """Count only examples evaluated for gradient updates."""
            if network.training:
                samples.append(1)
            return original_loss(example)

        checkpoint = self.directory / "last.pt"
        with patch.object(trainer, "loss", side_effect=count_training_samples):
            with patch.object(
                trainer.optimizer, "step", wraps=trainer.optimizer.step
            ) as update:
                with contextlib.redirect_stdout(io.StringIO()):
                    trainer.fit(paths, checkpoint, iterations=2, batch_size=3)
        self.assertEqual(update.call_count, 2)
        self.assertEqual(len(samples), 6)
        saved = torch.load(checkpoint, weights_only=True)
        self.assertEqual(saved["iteration"], 2)
        self.assertEqual(saved["training_unit"], "iteration")

    def test_pg_style_cli_selects_instance_range_and_final_checkpoint(self):
        """Named PG-style arguments must reach the correct training setup."""
        paths = [Path(f"problem_{index:05d}.pt") for index in range(1, 4)]
        argv = [
            "neural_diving.py",
            "--env_location",
            "new_data/dataset",
            "--end_problem",
            "2",
            "--env_id",
            "test neural diving",
            "--save_location",
            str(self.directory),
            "--coverage",
            "0.67",
            "--seed",
            "11",
            "--num_iterations",
            "2000",
            "--batch_size",
            "32",
            "--log-dir",
            str(self.directory / "runs"),
        ]
        tensorboard = SimpleNamespace(SummaryWriter=Mock())
        with patch.dict(sys.modules, {"torch.utils.tensorboard": tensorboard, "wandb": None}):
            with patch.object(Path, "glob", return_value=iter(paths)):
                with patch.object(NeuralDivingTrainer, "fit") as fit:
                    with patch.object(sys, "argv", argv):
                        main()
        self.assertEqual(fit.call_args.args[0], paths[:2])
        self.assertEqual(fit.call_args.kwargs["iterations"], 2000)
        self.assertEqual(fit.call_args.kwargs["batch_size"], 32)
        self.assertIsNone(fit.call_args.kwargs["wandb_run"])
        checkpoint = fit.call_args.args[1]
        self.assertEqual(checkpoint.parent, self.directory)
        self.assertTrue(
            checkpoint.name.endswith("__11__bipartite_c0.67__last.pt")
        )


class SolutionPoolTests(unittest.TestCase):
    """Check pool indexing and duplicate handling without a solver license."""

    def setUp(self):
        """Model three pool entries, including two with the same decisions."""
        objective = Mock(spec=gp.LinExpr)
        objective.size.return_value = 1
        objective.getConstant.return_value = 0
        objective.getVar.return_value = SimpleNamespace(VarName="mk")
        objective.getCoeff.return_value = 1
        self.model = Mock()
        self.model.SolCount = 3
        self.model.ModelSense = gp.GRB.MINIMIZE
        self.model.NumObj = 1
        self.model.Params = SimpleNamespace(SolutionNumber=1)
        self.model.getObjective.return_value = objective
        self.model.getVars.return_value = [
            SimpleNamespace(VarName=name)
            for name in ["A001001", "s001", "f001", "X001002"]
        ]

        def read_attribute(name, variables=None):
            """Read the currently selected pool member."""
            index = self.model.Params.SolutionNumber
            if name in ("PoolNX", "Xn"):
                return [[0, 1], [1, 0], [0, 1]][index]
            if name in ("PoolNObjVal", "PoolObjVal"):
                return [12, 10, 9][index]
            raise AssertionError(f"Unexpected attribute {name}")

        self.model.getAttr.side_effect = read_attribute

    def test_pool_values_match_objectives_and_duplicates_keep_best(self):
        """Keep the best makespan for each distinct binary vector."""
        with patch.object(ScheduleMILP, "graph", return_value=make_graph()):
            example = SolutionCollector.from_solved_model(self.model, object())
        self.assertEqual(example["decision_names"], ["A001001", "X001002"])
        self.assertEqual(example["assignments"].tolist(), [[0, 1], [1, 0]])
        self.assertEqual(example["makespans"].tolist(), [9, 10])
        self.assertEqual(self.model.Params.SolutionNumber, 1)

    def test_pool_selection_restored_after_read_failure(self):
        """Failed exports must preserve the caller's selected pool solution."""
        self.model.getAttr.side_effect = RuntimeError("read failed")
        with patch.object(ScheduleMILP, "graph", return_value=make_graph()):
            with self.assertRaises(RuntimeError):
                SolutionCollector.from_solved_model(self.model, object())
        self.assertEqual(self.model.Params.SolutionNumber, 1)

    def test_empty_pool_returns_no_training_example(self):
        """An empty pool must not create fabricated training labels."""
        self.assertIsNone(
            SolutionCollector.from_solved_model(
                SimpleNamespace(SolCount=0), object()
            )
        )

    def test_feasibility_objective_is_rejected(self):
        """A constant objective does not supply the makespan training costs."""
        self.model.getObjective.return_value.size.return_value = 0
        with self.assertRaises(ValueError):
            SolutionCollector.from_solved_model(self.model, object())


class GurobiGraphTests(unittest.TestCase):
    """Check graph construction against a tiny, real linear Gurobi model."""

    @classmethod
    def setUpClass(cls):
        """Create a solver environment or skip when unlicensed."""
        cls.context = gp.Env(empty=True)
        try:
            cls.context.setParam("OutputFlag", 0)
            cls.context.start()
        except gp.GurobiError as error:
            cls.context.dispose()
            raise unittest.SkipTest(f"Gurobi license unavailable: {error}")

    @classmethod
    def tearDownClass(cls):
        """Release the solver environment used by the real-model checks."""
        cls.context.dispose()

    def test_graph_excludes_dummy_and_diagonal_decisions(self):
        """Keep dummy variables in the graph and out of prediction targets."""
        with gp.Model(env=self.context) as model:
            for agent in range(1, 3):
                for task in range(3):
                    model.addVar(vtype="B", name=f"A{agent:03d}{task:03d}")
            for first in range(3):
                for second in range(3):
                    model.addVar(vtype="B", name=f"X{first:03d}{second:03d}")
            makespan = model.addVar(name="mk")
            model.setObjective(makespan)
            model.addConstr(makespan >= 1)
            model.update()
            graph = ScheduleMILP.graph(
                model, SimpleNamespace(num_agents=2, num_tasks=2)
            )
            names = [model.getVars()[i].VarName for i in graph["indices"]]
            self.assertEqual(
                names,
                [
                    "A001001",
                    "A001002",
                    "A002001",
                    "A002002",
                    "X001002",
                    "X002001",
                ],
            )
            self.assertEqual(graph["variables"].shape, (16, 10))
            self.assertTrue(torch.isfinite(graph["variables"]).all())
            self.assertTrue(torch.isfinite(graph["adjacency"].values()).all())


if __name__ == "__main__":
    unittest.main()
