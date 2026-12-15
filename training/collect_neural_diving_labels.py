"""Collect Neural Diving labels before running neural_diving.py training."""

import argparse
from pathlib import Path
import sys
import tempfile

from filelock import FileLock

# Support running this file directly from the project's training/ directory.
currentdir = Path(__file__).resolve().parent
sys.path.insert(0, str(currentdir.parent))

from neural_diving import SolutionCollector, save_atomic  # noqa: E402


class NeuralDivingLabelCollector:
    """Cache solver-generated labels for scheduling problems."""

    def __init__(
        self,
        env_location,
        label_location=None,
        time_limit=30.0,
        pool_size=32,
        seed=10,
        mode="euclidean",
    ):
        """Configure the source dataset, writable cache, and Gurobi budget."""
        self.env_location = Path(env_location)
        self.label_location = (
            Path(label_location)
            if label_location is not None
            else Path("neural_diving_labels") / self.env_location.name
        )
        self.solver = SolutionCollector(time_limit, pool_size, seed)
        self.mode = mode

    def collect(self, end_problem=200, first_problem=1):
        """Collect missing examples and return available label paths."""
        if first_problem < 1 or end_problem < first_problem:
            raise ValueError("Require 1 <= first_problem <= end_problem.")
        if not self.env_location.is_dir():
            raise FileNotFoundError(self.env_location)
        if self.label_location.resolve().is_relative_to(
            self.env_location.resolve()
        ):
            raise ValueError(
                "Label output must be outside the source dataset."
            )

        # Detect an unwritable output before loading environments or solving.
        try:
            self.label_location.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=self.label_location) as probe:
                probe.write(b"write check")
                probe.flush()
        except OSError as error:
            raise OSError(
                f"Label folder {self.label_location} is not writable. "
                "Use --label_location to choose a writable folder."
            ) from error

        available = []
        # Lock shared caches to prevent duplicate solves across processes.
        with FileLock(str(self.label_location / ".collection.lock")):
            for index in range(first_problem, end_problem + 1):
                name = f"problem_{index:05d}"
                output = self.label_location / f"{name}.pt"
                if output.is_file():
                    available.append(output)
                    print(f"Reusing {output}")
                    continue
                source = self.env_location / f"{name}.json"
                # Missing files must not trigger the environment's generator.
                if not source.is_file():
                    raise FileNotFoundError(source)

                from scheduling.environment import SchedulingEnvironment

                env = SchedulingEnvironment(
                    config_file=str(source), mode=self.mode
                )
                env.reset()
                example = self.solver.collect(env)
                if example is None:
                    print(f"{name}: no feasible solution within the budget")
                    continue
                save_atomic(example, output)
                available.append(output)
                print(f"{output}: {len(example['makespans'])} solutions")
        return available


def main():
    """Collect labels with the same dataset naming used by the training CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env_location", type=Path, required=True)
    parser.add_argument("--label_location", type=Path, default=None)
    parser.add_argument("--first_problem", type=int, default=1)
    parser.add_argument("--end_problem", type=int, default=200)
    parser.add_argument("--time_limit", type=float, default=30.0)
    parser.add_argument("--pool_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--mode", default="euclidean")
    args = parser.parse_args()
    collector = NeuralDivingLabelCollector(
        args.env_location,
        args.label_location,
        args.time_limit,
        args.pool_size,
        args.seed,
        args.mode,
    )
    collector.collect(args.end_problem, args.first_problem)


if __name__ == "__main__":
    main()
