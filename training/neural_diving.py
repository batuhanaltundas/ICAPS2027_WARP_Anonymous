"""Train a solver-supervised Neural Diving model on scheduling MILPs.

Place this file in training/ alongside pg_simultaneous.py.
Collect labels once, then reuse the same files to train at different coverages.
Run this module with --help for the two commands.
"""

import argparse
import inspect
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import gurobipy as gp
import numpy as np
import torch
from gurobipy import GRB
from torch import nn
from torch.nn import functional as F

import dgl
import dgl.function as fn


# Make sibling project packages importable when executing training/ directly.
currentdir = os.path.dirname(
    os.path.abspath(inspect.getfile(inspect.currentframe()))
)
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)


def get_label_location(env_location, label_location=None):
    """Use the same label cache path for collection and training."""
    if label_location is not None:
        return Path(label_location)
    return Path("neural_diving_labels") / Path(env_location).name


def save_atomic(payload, destination):
    """Atomically publish a complete training example or checkpoint."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


class ScheduleMILP:
    """Encode the scheduling MILP as a sparse bipartite graph."""

    @staticmethod
    def build(env):
        """Build a fresh MILP with the usual makespan objective."""
        from solvers.milp_solver import get_constraints

        model, makespan = get_constraints(env, verbose=False)
        model.setObjective(makespan, GRB.MINIMIZE)
        model.update()
        return model

    @staticmethod
    def graph(model, env):
        """Encode model structure and align decision labels to columns."""
        model.update()
        if model.NumGenConstrs or model.NumQConstrs or model.NumSOS:
            raise ValueError("The encoder expects the supplied linear MILP.")
        variables = model.getVars()
        names = model.getAttr("VarName", variables)
        columns = {name: i for i, name in enumerate(names)}
        if len(columns) != len(names):
            raise ValueError("MILP variable names must be unique.")

        # Real task assignments and off-diagonal orderings are targets.
        # Timing, capacity, dummy-task and other columns still carry messages.
        tasks = range(1, env.num_tasks + 1)
        decisions = [
            f"A{agent:03d}{task:03d}"
            for agent in range(1, env.num_agents + 1)
            for task in tasks
        ]
        decisions.extend(
            f"X{first:03d}{second:03d}"
            for first in tasks
            for second in tasks
            if first != second
        )
        indices = torch.tensor([columns[name] for name in decisions])
        types = np.asarray(model.getAttr("VType"))
        if not len(decisions) or np.any(types[indices.numpy()] != GRB.BINARY):
            raise ValueError("Expected binary scheduling decisions A and X.")

        matrix = model.getA().tocoo()
        var_degree = np.bincount(matrix.col, minlength=matrix.shape[1])
        row_degree = np.bincount(matrix.row, minlength=matrix.shape[0])
        lower = np.asarray(model.getAttr("LB"))
        upper = np.asarray(model.getAttr("UB"))
        unbounded_lo = lower <= -1e20
        unbounded_hi = upper >= 1e20
        senses = np.asarray(model.getAttr("Sense"))

        def signed_log(values):
            """Compress big-M coefficients while retaining their signs."""
            return np.sign(values) * np.log1p(np.abs(values))

        variable_features = np.column_stack(
            (
                signed_log(model.getAttr("Obj")),
                signed_log(np.where(unbounded_lo, 0.0, lower)),
                signed_log(np.where(unbounded_hi, 0.0, upper)),
                unbounded_lo,
                unbounded_hi,
                types == GRB.BINARY,
                types == GRB.INTEGER,
                np.log1p(var_degree),
                [name.startswith("A") for name in names],
                [name.startswith("X") for name in names],
            )
        )
        constraint_features = np.column_stack(
            (
                signed_log(model.getAttr("RHS")),
                senses == "<",
                senses == ">",
                senses == "=",
                np.log1p(row_degree),
            )
        )
        # Normalize sparse messages by both endpoint degrees.
        degree_scale = np.sqrt(var_degree[matrix.col] * row_degree[matrix.row])
        adjacency = torch.sparse_coo_tensor(
            np.stack((matrix.row, matrix.col)),
            signed_log(matrix.data) / degree_scale,
            size=matrix.shape,
            dtype=torch.float32,
        ).coalesce()
        return {
            "variables": torch.tensor(variable_features, dtype=torch.float32),
            "constraints": torch.tensor(
                constraint_features, dtype=torch.float32
            ),
            "adjacency": adjacency,
            "indices": indices,
        }


class SolutionCollector:
    """Collect unique feasible A/X assignments and their makespans offline."""

    def __init__(self, time_limit=30.0, pool_size=32, seed=10):
        """Set the solve budget and solution pool size per instance."""
        if not math.isfinite(time_limit) or time_limit <= 0 or pool_size < 1:
            raise ValueError(
                "Collection requires positive time and pool size."
            )
        self.time_limit = time_limit
        self.pool_size = pool_size
        self.seed = seed

    def collect(self, env):
        """Solve one unrestricted MILP to obtain training labels."""
        with ScheduleMILP.build(env) as model:
            model.Params.OutputFlag = 0
            model.Params.Threads = 1
            model.Params.Seed = self.seed
            model.Params.TimeLimit = self.time_limit
            model.Params.PoolSolutions = self.pool_size
            model.Params.PoolSearchMode = 1
            model.optimize()
            return self.from_solved_model(model, env)

    @staticmethod
    def from_solved_model(model, env):
        """Extract labels, or return None if the pool is empty."""
        if not model.SolCount:
            return None
        objective = model.getObjective()
        if (
            model.ModelSense != GRB.MINIMIZE
            or model.NumObj != 1
            or not isinstance(objective, gp.LinExpr)
            or objective.size() != 1
            or objective.getConstant() != 0
            or objective.getVar(0).VarName != "mk"
            or objective.getCoeff(0) != 1
        ):
            raise ValueError(
                "Collect labels from a makespan minimization solve."
            )
        graph = ScheduleMILP.graph(model, env)
        variables = model.getVars()
        targets = [variables[i] for i in graph["indices"].tolist()]
        modern = gp.gurobi.version()[0] >= 13
        value_attr = "PoolNX" if modern else "Xn"
        objective_attr = "PoolNObjVal" if modern else "PoolObjVal"
        unique = {}
        previous_solution = model.Params.SolutionNumber
        try:
            # Read the objective and binary values from the same pool member.
            for i in range(model.SolCount):
                model.Params.SolutionNumber = i
                values = model.getAttr(value_attr, targets)
                key = np.rint(values).astype(np.uint8).tobytes()
                cost = float(model.getAttr(objective_attr))
                # Several timing completions may share the same A/X decisions.
                unique[key] = min(cost, unique.get(key, math.inf))
        finally:
            # The original solver reads Xn during its schedule extraction.
            model.Params.SolutionNumber = previous_solution

        assignments = np.stack([np.frombuffer(k, np.uint8) for k in unique])
        return {
            "graph": graph,
            "decision_names": [var.VarName for var in targets],
            "assignments": torch.from_numpy(assignments),
            "makespans": torch.tensor(
                list(unique.values()), dtype=torch.float64
            ),
        }

class NeuralDivingGNN(nn.Module):
    """Coefficient-weighted bipartite GCN for Neural Diving."""

    def __init__(self, hidden=64):
        super().__init__()
        self.hidden = hidden

        self.variable_encoder = nn.Linear(10, hidden)
        self.constraint_encoder = nn.Linear(5, hidden)

        # Two GCN layers with two 64-unit MLP hidden layers each.
        self.convolutions = nn.ModuleList()
        self.norms = nn.ModuleList()

        for layer in range(2):
            input_dim = hidden * (layer + 1)
            self.convolutions.append(
                nn.Sequential(
                    nn.Linear(input_dim, 64),
                    nn.ReLU(),
                    nn.Linear(64, 64),
                    nn.ReLU(),
                    nn.Linear(64, hidden),
                )
            )
            self.norms.append(nn.LayerNorm(hidden))

        # Concatenated embeddings from input and both GCN layers.
        output_dim = 3 * hidden

        self.value_head = nn.Sequential(
            nn.Linear(output_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.accept_head = nn.Sequential(
            nn.Linear(output_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, graph):
        """Compute assignment and acceptance logits for A/X decisions."""
        device = self.variable_encoder.weight.device

        variables = F.relu(
            self.variable_encoder(graph["variables"].to(device))
        )
        constraints = F.relu(
            self.constraint_encoder(graph["constraints"].to(device))
        )

        num_variables = variables.shape[0]
        num_constraints = constraints.shape[0]
        num_nodes = num_variables + num_constraints

        # Existing sparse adjacency: [constraint, variable].
        adjacency = graph["adjacency"].coalesce()
        rows, columns = adjacency.indices()
        weights = adjacency.values()

        # Bipartite edges in both directions, plus self-loops.
        nodes = torch.arange(num_nodes, device=rows.device)

        sources = torch.cat(
            (columns, num_variables + rows, nodes)
        )
        destinations = torch.cat(
            (num_variables + rows, columns, nodes)
        )
        edge_weights = torch.cat(
            (
                weights,
                weights,
                torch.ones(
                    num_nodes,
                    dtype=weights.dtype,
                    device=weights.device,
                ),
            )
        )

        g = dgl.graph(
            (sources, destinations),
            num_nodes=num_nodes,
        ).to(device)
        g.edata["weight"] = edge_weights.to(device).unsqueeze(-1)

        # Variables occupy [0, num_variables).
        # Constraints occupy [num_variables, num_nodes).
        embeddings = torch.cat((variables, constraints), dim=0)

        for mlp, norm in zip(self.convolutions, self.norms):
            # Apply the MLP before graph aggregation.
            g.ndata["h"] = mlp(embeddings)

            # Coefficient-weighted neighborhood aggregation.
            g.update_all(
                fn.u_mul_e("h", "weight", "message"),
                fn.sum("message", "aggregated"),
            )

            updated = norm(g.ndata["aggregated"])

            # Dense skip connections to all previous embeddings.
            embeddings = torch.cat(
                (updated, embeddings), dim=-1
            )

        indices = graph["indices"].to(device)
        decision_embeddings = embeddings[indices]

        value_logits = self.value_head(
            decision_embeddings
        ).squeeze(-1)

        accept_logits = self.accept_head(
            decision_embeddings
        ).squeeze(-1)

        return value_logits, accept_logits

    @torch.no_grad()
    def sample_fixings(self, model, env):
        """Sample one partial assignment for a fresh makespan MILP."""
        self.eval()
        graph = ScheduleMILP.graph(model, env)
        value_logits, accept_logits = self(graph)
        accepted = accept_logits.sigmoid().bernoulli().bool().cpu()
        values = value_logits.sigmoid().bernoulli().long().cpu()
        variables = model.getVars()
        return {
            variables[column].VarName: value
            for column, value in zip(
                graph["indices"][accepted].tolist(),
                values[accepted].tolist()
            )
        }

    @torch.no_grad()
    def greedy_fixings(self, model, env, coverage=0.5):
        """Fix the lowest-entropy fraction of task rows and order pairs.

        Softmax value logits within each group to measure categorical entropy.
        Fix one winner to 1 and every alternative to 0. Select floor(coverage
        * group count) separately for assignments and unordered task pairs, so
        implied zeros count within each family's binary-fixing budget. Ties
        prefer lower agent/task IDs. Acceptance logits and RNG are unused.
        """
        if not 0 < coverage <= 1:
            raise ValueError("Require 0 < coverage <= 1.")
        self.eval()
        graph = ScheduleMILP.graph(model, env)
        value_logits, _ = self(graph)
        variables = model.getVars()
        positions = {
            variables[column].VarName: index
            for index, column in enumerate(graph["indices"].tolist())
        }
        values = value_logits.cpu().double()

        def select_groups(groups):
            count = math.floor(coverage * len(groups))
            if not count:
                return {}
            indices = torch.tensor([
                [positions[name] for name in names] for names in groups
            ])
            logits = values[indices]
            log_probabilities = logits.log_softmax(dim=1)
            entropies = -(
                log_probabilities.exp() * log_probabilities
            ).sum(dim=1)
            # Python's stable sort gives deterministic task-ID tie breaking.
            entropy_values = entropies.tolist()
            selected = sorted(range(len(groups)), key=entropy_values.__getitem__)[:count]
            winners = logits.argmax(dim=1).tolist()
            return {
                name: int(index == winners[row])
                for row in selected
                for index, name in enumerate(groups[row])
            }

        assignments = [
            [
                f"A{agent:03d}{task:03d}"
                for agent in range(1, env.num_agents + 1)
            ]
            for task in range(1, env.num_tasks + 1)
        ]
        orders = [
            [f"X{first:03d}{second:03d}", f"X{second:03d}{first:03d}"]
            for first in range(1, env.num_tasks + 1)
            for second in range(first + 1, env.num_tasks + 1)
        ]
        fixings = select_groups(assignments)
        fixings.update(select_groups(orders))
        return fixings


    @classmethod
    def load(cls, checkpoint, device="cpu"):
        """Restore a saved model and switch it to evaluation mode."""
        saved = torch.load(
            checkpoint, map_location="cpu", weights_only=True
        )
        network = cls(hidden=saved["hidden"])
        network.load_state_dict(saved["weights"])
        return network.to(device).eval()


class NeuralDivingTrainer:
    """Fit the objective-weighted selective likelihood per MILP."""

    def __init__(self, network, coverage=0.5, learning_rate=0.001):
        """Set the target acceptance rate over eligible binaries."""
        if not 0 < coverage <= 1 or learning_rate <= 0:
            raise ValueError(
                "Require 0 < coverage <= 1 and learning_rate > 0."
            )
        self.network = network
        self.coverage = coverage
        self.optimizer = torch.optim.Adam(
            network.parameters(), lr=learning_rate
        )

    def loss(self, example):
        """Apply Eqs. 11-12 and 16-17 with soft acceptance during training."""
        values, accept = self.network(example["graph"])
        costs = example["makespans"].to(values.device)
        weights = torch.softmax(-(costs - costs.min()), dim=0).to(values.dtype)
        labels = example["assignments"].to(values)
        # BCE is affine in its label: this is the exact weighted solution loss.
        weighted_labels = weights @ labels
        errors = F.binary_cross_entropy_with_logits(
            values, weighted_labels, reduction="none"
        )
        gates = accept.sigmoid()
        selective_loss = (gates * errors).sum() / gates.sum().clamp_min(1e-8)
        shortfall = F.relu(self.coverage - gates.mean())
        return selective_loss + 32.0 * shortfall.square()

    def fit(
        self,
        files,
        checkpoint,
        epochs=30,
        seed=10,
        wandb_run=None,
        writer=None,
        iterations=None,
        batch_size=1,
    ):
        """Validate by MILP and save the last completed training epoch."""
        files = sorted(files)
        if (
            len(files) < 2
            or epochs < 1
            or batch_size < 1
            or (iterations is not None and iterations < 1)
        ):
            raise ValueError(
                "Provide at least two labeled MILPs and one epoch."
            )
        rng = random.Random(seed)
        training = files
        validation = []

        best_loss = math.inf
        best_epoch = None
        total_steps = epochs if iterations is None else iterations
        training_unit = "epoch" if iterations is None else "iteration"
        for epoch in range(1, total_steps + 1):
            print(f"Training {training_unit} {epoch}/{total_steps}...")
            rng.shuffle(training)
            self.network.train()
            train_total = 0.0
            # PG-style iterations perform one update over sampled MILP graphs.
            # Accumulating gradients avoids padding differently sized graphs.
            batches = (
                [[path] for path in training]
                if iterations is None
                else [rng.choices(training, k=batch_size)]
            )
            training_count = sum(len(batch) for batch in batches)
            for batch in batches:
                self.optimizer.zero_grad()
                for path in batch:
                    example = torch.load(
                        path, map_location="cpu", weights_only=True
                    )
                    loss = self.loss(example)
                    (loss / len(batch)).backward()
                    train_total += loss.item()
                self.optimizer.step()

            self.network.eval()
            with torch.no_grad():
                if len(validation) < 1:
                    # Use the last MILP in the training set for validation.
                    validation = [training[-1]]
                valid_loss = sum(
                    self.loss(torch.load(path, weights_only=True)).item()
                    for path in validation
                ) / len(validation)
            if not math.isfinite(valid_loss):
                raise FloatingPointError("Nonfinite validation loss.")
            if valid_loss < best_loss:
                best_loss = valid_loss
                best_epoch = epoch
            save_atomic(
                {
                    "weights": self.network.state_dict(),
                    "checkpoint_selection": "last",
                    "hidden": self.network.hidden,
                    "coverage": self.coverage,
                    "epoch": epoch,
                    "training_unit": training_unit,
                    "iteration": epoch if iterations is not None else None,
                    "validation_loss": valid_loss,
                    "validation_files": [path.name for path in validation],
                    "wandb_run_id": (
                        str(wandb_run.id) if wandb_run is not None else None
                    ),
                },
                checkpoint,
            )
            if wandb_run is not None:
                wandb_run.summary.update(
                    {
                        "best_validation_loss": best_loss,
                        "best_epoch": best_epoch,
                        "last_checkpoint": Path(checkpoint).name,
                        "checkpoint_epoch": epoch,
                        "checkpoint_validation_loss": valid_loss,
                        "checkpoint_selection": "last",
                    }
                )
            if wandb_run is not None:
                # One log entry per epoch keeps loss curves aligned with saves.
                wandb_run.log(
                    {
                        "steps": epoch,
                        "training_loss": train_total / training_count,
                        "validation_loss": valid_loss,
                        "best_validation_loss": best_loss,
                        "learning_rate": self.optimizer.param_groups[0]["lr"],
                        "target_coverage": self.coverage,
                    },
                )
            if writer is not None:
                # Use PG's losses/ namespace and epoch as the training step.
                writer.add_scalar(
                    "losses/training_loss", train_total / training_count, epoch
                )
                writer.add_scalar("losses/validation_loss", valid_loss, epoch)
                writer.add_scalar(
                    "losses/best_validation_loss", best_loss, epoch
                )
            print(
                f"{training_unit.capitalize()} {epoch}: "
                f"train={train_total / training_count:.5f} "
                f"validation={valid_loss:.5f}"
            )
        return valid_loss


def main():
    """Collect training examples from problem JSONs or fit a coverage model."""
    parser = argparse.ArgumentParser(description=__doc__)
    # Also accept the named-argument entry point used by the PG launcher.
    flat_training = len(sys.argv) > 1 and sys.argv[1].startswith("--")
    if flat_training:
        parser.add_argument("--env_location", type=Path, required=True)
        parser.add_argument("--end_problem", type=int, default=200)
        parser.add_argument("--env_id", required=True)
        parser.add_argument("--label_location", type=Path, default=None)
        parser.add_argument(
            "--save_location", type=Path, default=Path("final_checkpoints")
        )
        parser.add_argument("--coverage", type=float, default=0.67)
        budget = parser.add_mutually_exclusive_group()
        budget.add_argument("--epochs", type=int, default=None)
        budget.add_argument("--num_iterations", type=int, default=2000)
        parser.add_argument("--batch_size", type=int, default=32)
        parser.add_argument("--seed", type=int, default=10)
        parser.add_argument("--device", default="cpu")
        parser.add_argument("--track", dest="wandb", action="store_true")
        parser.add_argument("--log-dir", type=Path, default=Path("runs"))
        parser.add_argument(
            "--wandb-mode", default="offline", choices=("online", "offline")
        )
        parser.add_argument(
            "--wandb-project",
            default=(
                "Task Allocation and Scheduling with Path Planning using GNNs"
            ),
        )
        parser.add_argument("--wandb-entity", default=None)
        parser.add_argument("--run-name", default=None)
    commands = parser.add_subparsers(
        dest="command", required=not flat_training
    )
    collect = commands.add_parser(
        "collect", help="Solve and label training MILPs"
    )
    collect.add_argument("instances", type=Path)
    collect.add_argument("data", type=Path, nargs="?")
    collect.add_argument("--label_location", type=Path, default=None)
    collect.add_argument("--first", type=int, default=1)
    collect.add_argument("--count", type=int, required=True)
    collect.add_argument("--time-limit", type=float, default=30.0)
    collect.add_argument("--pool-size", type=int, default=32)
    collect.add_argument("--mode", default="euclidean")
    collect.add_argument("--seed", type=int, default=10)
    train = commands.add_parser(
        "train", help="Fit the value and acceptance heads"
    )
    train.add_argument("data", type=Path)
    train.add_argument("checkpoint", type=Path)
    train.add_argument("--coverage", type=float, default=0.5)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--device", default="cpu")
    train.add_argument("--seed", type=int, default=10)
    train.add_argument("--wandb", "--track", action="store_true")
    train.add_argument(
        "--wandb-mode", choices=("online", "offline"), default="offline"
    )
    train.add_argument(
        "--wandb-project",
        default="Task Allocation and Scheduling with Path Planning using GNNs",
    )
    train.add_argument("--run-name", default=None)
    train.add_argument("--env-id", default=None)
    train.add_argument("--wandb-entity", default=None)
    train.add_argument("--log-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    if flat_training:
        if args.end_problem < 1:
            parser.error("--end_problem must be positive.")
        args.command = "train"
        if args.epochs is not None:
            args.num_iterations = None
        else:
            args.epochs = 30
        # Labels have their own writable folder, separate from source data.
        args.data = get_label_location(args.env_location, args.label_location)
        env_key = "_".join(args.env_id.split())
        args.checkpoint = args.save_location / (
            f"neural_diving__{env_key}__{args.seed}"
            f"__bipartite_c{args.coverage:g}__last.pt"
        )

    if args.command == "train":
        files = list(args.data.glob("problem_*.pt"))
        if flat_training:
            files = [
                path
                for path in files
                if 1
                <= int(path.stem.removeprefix("problem_"))
                <= args.end_problem
            ]
            if len(files) < 2:
                parser.error(
                    "Run collect_neural_diving_labels.py for this dataset "
                    f"first. Expected labels in {args.data}. "
                    "At least two labeled instances are required."
                )
        torch.manual_seed(args.seed)
        network = NeuralDivingGNN().to(args.device)
        trainer = NeuralDivingTrainer(network, coverage=args.coverage)
        from torch.utils.tensorboard import SummaryWriter

        env_id = args.env_id or args.data.name
        run_name = args.run_name or (
            f"{env_id}__neural_diving__{args.seed}__{int(time.time())}"
        )
        args.log_dir.mkdir(parents=True, exist_ok=True)
        run = None
        writer = None
        try:
            # Initialize W&B before TensorBoard to capture the event stream.
            if args.wandb:
                import wandb

                run = wandb.init(
                    project=args.wandb_project,
                    entity=args.wandb_entity,
                    name=run_name,
                    mode=args.wandb_mode,
                    sync_tensorboard=True,
                    config={
                        key: str(value) if isinstance(value, Path) else value
                        for key, value in vars(args).items()
                    },
                    save_code=True,
                )
                # Save the run ID alongside checkpoints, following the PG code.
                codes = args.checkpoint.parent / "wandb_access_codes"
                codes.mkdir(parents=True, exist_ok=True)
                code_file = codes / (
                    f"neural_diving__{'_'.join(env_id.split())}__{args.seed}"
                    f"__coverage_{args.coverage:g}_code.txt"
                )
                code_file.write_text(run.id + "\n", encoding="utf-8")
            writer = SummaryWriter(str(args.log_dir / run_name))
            writer.add_text(
                "hyperparameters",
                "|param|value|\n|-|-|\n"
                + "\n".join(
                    f"|{key}|{value}|" for key, value in vars(args).items()
                ),
            )
            trainer.fit(
                files,
                args.checkpoint,
                epochs=args.epochs,
                seed=args.seed,
                wandb_run=run,
                writer=writer,
                iterations=args.num_iterations if flat_training else None,
                batch_size=args.batch_size if flat_training else 1,
            )
        finally:
            # Finalize logs on success and on interrupted or failed training.
            if writer is not None:
                writer.close()
            if run is not None:
                run.finish()
        return

    if args.count < 1 or args.first < 1:
        parser.error("--count and --first must be positive.")
    if args.data is not None and args.label_location is not None:
        parser.error(
            "Specify either the label output path or --label_location."
        )
    if args.data is None:
        args.data = get_label_location(args.instances, args.label_location)
    if args.data.resolve().is_relative_to(args.instances.resolve()):
        parser.error(
            "Label output must be outside the source dataset. "
            "Use --label_location to select a separate writable label folder."
        )
    # Check cache writability before loading environments or solving MILPs.
    try:
        args.data.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=args.data) as probe:
            probe.write(b"write check")
            probe.flush()
    except OSError as error:
        parser.error(
            f"Label folder {args.data} is not writable: {error}. "
            "Set --label_location to a writable path."
        )

    from scheduling.environment import SchedulingEnvironment

    collector = SolutionCollector(args.time_limit, args.pool_size, args.seed)
    for index in range(args.first, args.first + args.count):
        path = args.instances / f"problem_{index:05d}.json"
        output = args.data / f"{path.stem}.pt"
        # The supplied constructor generates a new instance on missing paths.
        if not path.is_file():
            raise FileNotFoundError(path)
        if output.exists():
            raise FileExistsError(
                f"{output} exists; choose a fresh range/folder"
            )
        env = SchedulingEnvironment(config_file=str(path), mode=args.mode)
        env.reset()
        example = collector.collect(env)
        if example is None:
            print(f"{path.name}: no feasible training labels within budget")
            continue
        save_atomic(example, output)
        print(f"{output}: {len(example['makespans'])} unique A/X assignments")


if __name__ == "__main__":
    main()
