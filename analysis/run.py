"""Reproduce the warm-start paper figures and supplement from the sibling evaluation_results CSVs."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
REQUIREMENTS = ROOT / "statistical_analysis/requirements.txt"


def ensure_python():
    if sys.version_info < (3, 11):
        raise SystemExit("Use Python 3.11 or newer with venv and pip (tested with 3.13).")
    if not __debug__:
        raise SystemExit("Run without -O so numerical validation checks are enabled.")
    try:
        if all(importlib.metadata.version(name) == version for name, version in
               (line.split("==") for line in REQUIREMENTS.read_text().splitlines() if line)):
            return
    except importlib.metadata.PackageNotFoundError:
        pass
    env = ROOT / ".venv"
    if Path(sys.prefix) == env:
        raise SystemExit("The local environment is incomplete. Install statistical_analysis/requirements.txt.")
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        venv.create(env, with_pip=True)
    subprocess.run([python, "-m", "pip", "install", "-r", REQUIREMENTS], check=True)
    raise SystemExit(subprocess.call([python, "-B", "-u", ROOT / "run.py", *sys.argv[1:]]))


def verified_inputs(manifest):
    from statistical_analysis.workflow.snapshot import anonymous_inputs

    source = ROOT.parent / "evaluation_results"
    print("Reading evaluation_results/", flush=True)
    files = {}
    for name, content in anonymous_inputs(source):
        if hashlib.sha256(content).hexdigest() != manifest["inputs"][name]:
            raise ValueError(f"{name} differs from the paper snapshot. Cannot reuse published results.")
        files[name] = content
    return files


def restore_inference(run, manifest):
    for name, expected in manifest["inference"].items():
        path = ROOT / name
        dest = run / "results" / path.relative_to(ROOT / "inference")
        content = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Fit export checksum failed for {name}")
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(content)


def reproduce(run, inputs, manifest):
    import pandas as pd
    from figures import make_figures, make_hourly_640_table, make_tto_oa_heatmap
    from statistical_analysis import run_analysis as workflow
    from statistical_analysis.investigations.selected_seed_contrasts import run as selected

    print("Recomputing evaluation metrics with the published statistical estimates.", flush=True)
    restore_inference(run, manifest)
    workflow.freeze_inputs(inputs, run / "inputs")
    data = run / "data"
    workflow.prepare_primary(run / "inputs", data)
    workflow.prepare_quality(run / "inputs", data / "reference_optima.csv", data / "initial_quality")
    workflow.analyze_schedules(run / "inputs", run / "results/schedules")
    workflow.write_groups(run / "results/primary", [*workflow.METRICS, *workflow.INITIAL_METRICS])
    (run / "report").mkdir()
    make_tto_oa_heatmap.main(["--run-dir", str(run)])
    make_figures.main(["--data-dir", str(run / "inputs"), "--output-dir", str(run / "figures")])
    figure = json.loads((run / "figures/source_manifest.json").read_text(encoding="utf-8"))
    selection = json.loads((run / "figures" / figure["partial_640_selection_manifest"]).read_text(
        encoding="utf-8"))
    audit = [row for row in selection["selection_audit"] if row["Method"] in selected.METHODS.values()]
    output = run / "results/selected_seeds_from_320"
    cells = pd.read_csv(output / "cells.csv")
    selected.export_comparisons(run, output, figure["sources"], cells, selected.METRICS, audit)
    make_hourly_640_table.main(["--data-dir", str(run / "inputs"), "--output-dir", str(run / "report"),
                                "--selection-scale", "r48_t320", "--best-seed-only"])


def check_results(run):
    import numpy as np
    import pandas as pd

    data = pd.read_csv(run / "data/analysis.csv")
    curves = pd.read_csv(run / "figures/figure_run_metrics.csv")
    curves["Problem"] = curves.Environment + "::" + curves["Problem Index"].astype(str)
    curves["Method"] = curves.Method.replace({"Coded Heuristic": "Improved EDF"})
    pairs = data.merge(curves, on=["Environment", "Method", "Problem", "Seed"],
                       validate="one_to_one", suffixes=("", "_curve"))
    if len(pairs) != len(data) or len(data) != 13672 or data.OptimalReached.sum() != 9331:
        raise ValueError("The paper cohort or attainment counts changed.")
    for left, right in [("TotalTime", "CappedTime"), ("OptimalReached", "Reached"),
                        ("NormalizedPrimalIntegral", "NormalizedPrimalIntegral_curve"),
                        ("Overhead Time", "Overhead Time_curve")]:
        np.testing.assert_allclose(pairs[left], pairs[right], atol=1e-8, rtol=1e-9)
    hourly = json.loads((run / "report/hourly_640_comparison_best_seed_from_320.json").read_text(
        encoding="utf-8"))
    cells = pd.read_csv(run / "results/selected_seeds_from_320/cells.csv").set_index("Label")
    for row in hourly["results"]:
        if row["hour"] == 12:
            c = cells.loc[row["method"]]
            np.testing.assert_allclose([row[k] for k in ("seed", "evaluations", "optima_found",
                "tto_hours", "npi_percent", "ndpi_percent")],
                [c.Seed, c.Evaluations, c.Found, c.MeanCappedTTOHours, c.MeanNPI, c.MeanNDPI])
    print("Verified 13,672 matched evaluations, 9,331 attainments and hourly endpoints.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Refit all models in R (several hours).")
    parser.add_argument("--rscript", default="Rscript", help="Rscript executable for --refit.")
    args = parser.parse_args()
    if args.refit:
        args.rscript = shutil.which(args.rscript)
        if not args.rscript:
            parser.error("Install R and the packages in README.md or supply --rscript PATH.")
        subprocess.run([args.rscript, "--vanilla", ROOT / "check_packages.R"], check=True)
    ensure_python()
    from statistical_analysis import run_analysis as workflow
    from statistical_analysis.workflow.reports import write_reports
    from figures import make_integral_heatmap, make_supplement

    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    destination = ROOT / "output" / ("refit" if args.refit else "quick")
    destination.mkdir(exist_ok=True, parents=True)
    run = destination / ".in-progress"
    with workflow.default_run_lock(destination):
        if run.exists():
            raise SystemExit(f"An earlier run remains at {run.relative_to(ROOT.parent).as_posix()}. Move it aside before retrying.")
        files = verified_inputs(manifest)
        run.mkdir()
        inputs = run / "inputs"
        inputs.mkdir()
        for name, content in files.items():
            (inputs / name).write_bytes(content)
        del files
        if args.refit:
            if workflow.analyze(inputs, run, args.rscript):
                raise SystemExit(f"Fit failed. See {run.relative_to(ROOT.parent).as_posix()}/logs.")
        else:
            reproduce(run, inputs, manifest)
        make_integral_heatmap.main(["--run-dir", str(run)])
        make_supplement.render(run)
        check_results(run)
        grouped = [*workflow.METRICS, *workflow.INITIAL_METRICS]
        completed = ["initial_quality", "schedules", "figures", "selected_seeds",
                     "table1_heatmap", "integral_heatmap", "supplement_tables"]
        if not args.refit:
            completed.append("published_estimates")
        write_reports(run, "complete", grouped, completed)
        workflow.set_status(run, "complete", cox="complete", grouped=grouped, completed=completed,
                            inference="R refit" if args.refit else "verified published estimates")
        workflow.publish_completed(destination)
    print("Open", (destination / "latest/report/index.html").relative_to(ROOT.parent).as_posix())


if __name__ == "__main__":
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONUTF8"] = "1"
    sys.dont_write_bytecode = True
    main()
