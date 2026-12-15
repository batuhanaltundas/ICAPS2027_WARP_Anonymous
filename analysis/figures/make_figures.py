"""Generate every conference figure directly from the original evaluation CSVs.

From the repository root: python -m figures.make_figures
"""

import argparse
import json
from pathlib import Path
import platform
import sys

# Allow direct script execution as well as python -m figures.make_figures.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib as mpl
import numpy as np
import pandas as pd

from figures.config import (
    ABLATIONS,
    ABLATION_METHODS,
    ATOL,
    BAND_ALPHA,
    CHECKPOINT,
    COMBINED_FONT_SIZE,
    COMBINED_BLOCK_HEIGHT,
    COMBINED_HEIGHT_SCALE,
    COMBINED_PLOT_HEIGHT_SCALE,
    COMBINED_TICK_SIZE,
    COMBINED_WIDTH,
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT_DIR,
    FIGURE_WIDTH,
    INCUMBENT_Y_MAX,
    MAIN_LEGEND_LABELS,
    MAX_FIGURE_HEIGHT,
    PANEL_COLUMNS,
    PAPER_SCALES,
    PARTIAL_640_WIDTH,
    PNG_DPI,
    PLOT_STYLE,
    PUBLISHED_RUN_DIR,
    SEEDS,
    STYLES,
    SUMMARY_MODES,
    TIME_LEFT,
    TIME_RIGHT,
    X_SCALES,
)
from figures.data import export_data, prepare_data
from figures.validation import validate_data
from statistical_analysis.workflow.settings import MAX_640_PROBLEM


def render_all(data, output_dir):
    """Render the six-scale comparisons; export selected-seed 640 separately."""
    from figures.plotting import FigurePlotter

    main = FigurePlotter(data, output_dir)
    with mpl.rc_context(PLOT_STYLE):
        for mode in SUMMARY_MODES:
            for x_scale in X_SCALES:
                main.plot_time_to_optimum(mode, x_scale)
                main.plot_incumbent_gap(mode, x_scale)
                main.plot_combined(mode, x_scale)
                for name in ABLATIONS:
                    main.plot_ablation(name, "incumbent", mode, x_scale)
                    main.plot_ablation(name, "time_to_optimum", mode, x_scale)
    return [main]


def finish_exports(data, plotters, checks, output_dir, selected_640):
    """Save the plotted coordinates, source manifest, and figure validation."""
    output_dir = Path(output_dir)
    saved_files = [name for plotter in plotters for name in plotter.saved_files]
    coordinates = [frame for plotter in plotters for frame in plotter.coordinates]
    assert selected_640["sources"] == data.sources, "640 figure uses different inputs."
    saved_files.extend(selected_640["files"])
    coordinates.append(pd.read_csv(output_dir / f"{selected_640['figure']}_coordinates.csv"))
    pd.concat(coordinates, ignore_index=True).to_csv(
        output_dir / "plot_coordinates.csv",
        index=False,
    )
    checks = dict(checks)
    checks["figure_layout_checks"] = {}
    checks["time_display_limits"] = {}
    for plotter in plotters:
        checks["figure_layout_checks"].update(plotter.validation["figure_layout_checks"])
        checks["time_display_limits"].update(plotter.validation["time_display_limits"])
    for key in ("figure_layout_checks", "time_display_limits"):
        checks[key].update(selected_640["validation"][key])

    manifest = dict(
        basis="figures.make_figures; original evaluation CSVs only",
        sources=data.sources,
        paper_scales=PAPER_SCALES,
        seeds=list(SEEDS),
        checkpoint=CHECKPOINT,
        partial_640_separate=True,
        partial_640_selection="Each method's best seed selected at 320 tasks by capped elapsed proof time",
        partial_640_fixed_seeds=selected_640["fixed_seeds"],
        partial_640_selection_manifest=f"{selected_640['figure']}_manifest.json",
        main_combined_layout="4 rows x 3 columns; first two rows incumbent gap, last two rows attainment; y-axis shared within each metric and one legend",
        incumbent_y_max=INCUMBENT_Y_MAX,
        partial_640_incumbent_y_max=100,
        main_combined_reference_metric_block_height_mm=COMBINED_BLOCK_HEIGHT * 25.4,
        main_combined_height_scale=COMBINED_HEIGHT_SCALE,
        main_combined_plot_height_scale=COMBINED_PLOT_HEIGHT_SCALE,
        main_combined_width_mm=COMBINED_WIDTH * 25.4,
        main_combined_tick_size_pt=COMBINED_TICK_SIZE,
        main_combined_footer="shared time label, legend, and notes add height below the plotting grids",
        main_combined_font_size_pt=COMBINED_FONT_SIZE,
        main_combined_legend_columns=len(data.main_methods),
        partial_640_layout="2 rows x 1 column; incumbent gap above time-to-optimum CDF",
        partial_640_width_mm=PARTIAL_640_WIDTH * 25.4,
        main_legend_labels=MAIN_LEGEND_LABELS,
        main_methods=data.main_methods,
        ablation_methods=ABLATION_METHODS,
        ablations=ABLATIONS,
        ablation_metrics=["RelativePrimalGap", "HitTime"],
        available_methods=data.available_methods,
        coverage_file="run_coverage.csv",
        styles=STYLES,
        summary_modes=list(SUMMARY_MODES),
        x_scales=list(X_SCALES),
        band_alpha=BAND_ALPHA,
        summary_unit="seed-level curves; observed problems per seed; absent runs excluded",
        standard_deviation_ddof=0,
        quartile_method="linear",
        time_left_limits=TIME_LEFT,
        time_right_limits=TIME_RIGHT,
        figure_width_inches=FIGURE_WIDTH,
        max_figure_height_inches=MAX_FIGURE_HEIGHT,
        a4_width_mm=210,
        max_figure_height_mm=297 / 4,
        panel_columns=PANEL_COLUMNS,
        legend_location="below x-axis label; measured footer",
        png_dpi=PNG_DPI,
        optimum_tolerance=ATOL,
        cdf_denominator="actual observed evaluations within each present seed; mean/median across present seeds",
        time_definition="first known-optimum point on the unified generation+overhead+solver curve; an optimal initial schedule attains at generation end; failures censored at the unchanged budget",
        gap_definition="100 * max(P-f*, 0)/P; a run with no feasible incumbent within budget has constant 100% gap and NPI=100%",
        max_640_problem=MAX_640_PROBLEM,
        prioritized_640_methods=["CP-SAT", "GRB", "WARP"],
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            pandas=pd.__version__,
            matplotlib=mpl.__version__,
        ),
        figures=saved_files,
    )
    expected_figures = (3 + 2 * len(ABLATIONS)) * len(SUMMARY_MODES) * len(X_SCALES) + 1
    assert len(saved_files) == 2 * expected_figures
    assert all((output_dir / name).stat().st_size > 1000 for name in saved_files)
    (output_dir / "source_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    (output_dir / "validation.json").write_text(
        json.dumps(checks, indent=2),
        encoding="utf-8",
    )
    return saved_files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Directory containing the seven evaluation CSVs. Defaults to the published "
             "snapshot for report exports or evaluation_results for custom destinations.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination for figures and numeric exports (default: output/analysis/latest/figures).",
    )
    args = parser.parse_args(argv)
    if args.data_dir is None:
        args.data_dir = (
            PUBLISHED_RUN_DIR / "inputs"
            if args.output_dir.resolve() == DEFAULT_OUTPUT_DIR
            else DEFAULT_DATA_DIR
        )

    # Use a noninteractive backend so the command also works without Jupyter/GUI.
    mpl.use("Agg")
    print("Preparing figures from the seven evaluation files.", flush=True)
    data = prepare_data(args.data_dir)
    checks = validate_data(data)
    print(f"Validated {len(data.runs):,} observations.", flush=True)
    export_data(data, args.output_dir)
    plotters = render_all(data, args.output_dir)
    from figures.make_selected_seed_640 import main as selected_seed_640
    selected = selected_seed_640([
        "--seeds-from-320", "--data-dir", str(args.data_dir), "--output-dir", str(args.output_dir),
    ])
    saved_files = finish_exports(data, plotters, checks, args.output_dir, selected)
    # Retire only the superseded all-seed 640 exports after replacement succeeds.
    for mode in SUMMARY_MODES:
        for x_scale in X_SCALES:
            stem = f"partial_640_results_{mode}" + ("_log" if x_scale == "log" else "")
            for extension in ("pdf", "png"):
                (args.output_dir / f"{stem}.{extension}").unlink(missing_ok=True)
    print(f"Completed: {len(saved_files) // 2} figures, {len(saved_files)} image files, numeric exports and checks.")


if __name__ == "__main__":
    main()
