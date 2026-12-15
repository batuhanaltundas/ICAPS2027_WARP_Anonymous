"""Canonicalize the seven evaluation CSVs without changing measurements."""

import csv
import io
from pathlib import Path

from .settings import BUDGETS, input_name


def anonymous_inputs(directory: Path):
    """Keep distinct training runs and shared identities across all files."""
    paths = [directory / input_name(scale) for scale in BUDGETS]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Expected seven CSVs in {directory}. Missing: {', '.join(missing)}")
    identifiers = set()
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            if not {"Overhead Time", "Wandb Hash"}.issubset(rows.fieldnames or []):
                raise ValueError(f"Expected Overhead Time and Wandb Hash in {path.name}.")
            identifiers.update(row["Wandb Hash"] for row in rows)
    ids = {value: f"run{i:03}" for i, value in enumerate(sorted(identifiers - {"", "-"}), 1)}
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            fields = next(reader)
            column = fields.index("Wandb Hash")
            output = io.StringIO(newline="")
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(fields)
            for row in reader:
                row[column] = ids.get(row[column], row[column])
                writer.writerow(row)
        yield path.name, output.getvalue().encode("utf-8")
