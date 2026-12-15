"""Plot 640-task performance for a specified WARP seed and comparison methods."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

from .config import (
    DEFAULT_OUTPUT_DIR, MAIN_LEGEND_LABELS, PLOT_STYLE, PUBLISHED_RUN_DIR, SEEDS, STYLES,
)
from .data import prepare_data
from .make_hourly_640_table import METHODS, rank_seeds_by_tto
from .metrics import empirical_cdf
from .validation import validate_data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=11)
    selection_options = parser.add_mutually_exclusive_group()
    selection_options.add_argument("--comparators-from-320", action="store_true",
                        help="Compare the specified WARP seed with GRB, CP-SAT, CA-EDF, and Neural Diving "
                             "using each comparator's lowest mean capped proof time seed at 320 tasks.")
    selection_options.add_argument("--seeds-from-320", action="store_true",
                        help="Select every method's seed by lowest mean capped "
                             "elapsed proof time (generation, overhead and solver) at 320 tasks.")
    parser.add_argument("--data-dir", type=Path, default=PUBLISHED_RUN_DIR / "inputs")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    mpl.use("Agg")
    from .plotting import FigurePlotter

    data = prepare_data(args.data_dir)
    validate_data(data)
    environment, warp = "r96_t640", "GNN (Warmstart)"
    use_320 = args.comparators_from_320 or args.seeds_from_320
    if args.seeds_from_320:
        methods = list(dict.fromkeys([*data.main_methods, *METHODS.values()]))
    else:
        methods = data.main_methods
    unavailable_methods = [method for method in methods if method not in data.available_methods[environment]]
    methods = [method for method in methods if method not in unavailable_methods]
    display_labels = {
        **MAIN_LEGEND_LABELS,
        **{method: name for name, method in METHODS.items()},
        warp: STYLES[warp]["label"],
    }
    scope = data.runs.loc[data.runs.Environment.eq(environment)
                          & data.runs.Method.isin(methods)].copy()
    seed_summary = scope.groupby(["Method", "Seed"]).agg(
        Evaluations=("Reached", "size"),
        OptimaReached=("Reached", "sum"),
        OptimaReachedPercent=("Reached", lambda x: 100 * x.mean()),
        LastOptimumSeconds=("HitTime", "max"),
    ).reset_index()
    fixed_seeds = {warp: args.seed}
    stem = f"partial_640_results_median_iqr_log_warp_seed_{args.seed}"
    labels = {warp: f"{STYLES[warp]['label']}\nseed {args.seed}"}
    comparator_description = "All observed configured seeds; pointwise median and interquartile range of seed curves"
    selection_audit = []
    if use_320:
        selection = data.runs.loc[data.runs.Environment.eq("r48_t320")]
        for method in methods:
            if method != warp or args.seeds_from_320:
                ranking = rank_seeds_by_tto(selection.loc[selection.Method.eq(method)])
                fixed_seeds[method] = int(ranking.iloc[0].Seed)
                selection_audit.extend(ranking.assign(Method=method).to_dict("records"))
        if args.seeds_from_320:
            labels = {
                method: f"{display_labels.get(method, STYLES[method]['label'])} · seed {fixed_seeds[method]}"
                for method in methods
            }
            stem = "partial_640_results_median_iqr_log_best_seeds_from_320"
        else:
            labels = {
                method: f"{display_labels.get(method, STYLES[method]['label'])}\nseed {fixed_seeds[method]}"
                for method in methods
            }
            stem += "_comparators_from_320"
        comparator_description = "Lowest mean capped elapsed proof time (generation, overhead and solver) at 320 tasks, then lowest seed label"

    requested_seeds = scope.Method.map(fixed_seeds)
    runs = scope.loc[requested_seeds.isna() | scope.Seed.eq(requested_seeds)].copy()
    for method, seed in fixed_seeds.items():
        if set(runs.loc[runs.Method.eq(method), "Seed"]) != {seed}:
            raise ValueError(f"No 640-task evaluations for {method} seed {seed}.")
    selected = runs.loc[runs.Method.eq(warp)]
    plotter = FigurePlotter(replace(data, runs=runs, main_methods=methods), args.output_dir,
                            scales=[environment])
    with mpl.rc_context(PLOT_STYLE):
        plotter.plot_partial_640(
            "median_iqr", "log", stem=stem,
            legend_labels=labels, note="",
            incumbent_label="Incumbent gap\n(%) ↓",
        )
    coordinates = pd.concat(plotter.coordinates, ignore_index=True)
    for method in fixed_seeds:
        curve = coordinates.loc[coordinates.Method.eq(method)]
        np.testing.assert_allclose(curve.Y, curve.Lower)
        np.testing.assert_allclose(curve.Y, curve.Upper)
        cdf = curve.loc[curve.Metric.eq("HitTime")]
        np.testing.assert_allclose(cdf.Y, empirical_cdf(runs.loc[runs.Method.eq(method), "HitTime"], cdf.X))
    unfixed = ~scope.Method.isin(fixed_seeds)
    pd.testing.assert_frame_equal(scope.loc[unfixed], runs.loc[~runs.Method.isin(fixed_seeds)])
    for source in data.sources:
        actual_hash = hashlib.sha256((args.data_dir / source["file"]).read_bytes()).hexdigest()
        assert actual_hash == source["sha256"], "Inputs changed during export."
    output = args.output_dir
    coordinates.to_csv(output / f"{stem}_coordinates.csv", index=False)
    metrics = data.exported_runs.loc[runs.index]
    metrics.to_csv(output / f"{stem}_runs.csv", index=False)
    seed_summary.to_csv(output / f"{stem}_all_seed_summary.csv", index=False)
    manifest = dict(
        sources=data.sources, input_directory=args.data_dir.name,
        figure=stem, files=plotter.saved_files, environment=environment,
        warp_seed=fixed_seeds[warp], warp_evaluations=len(selected),
        warp_optima_reached=int(selected.Reached.sum()),
        selection=(comparator_description if args.seeds_from_320 else
                   "WARP seed explicitly specified; exploratory selected-seed comparison"),
        selection_audit=selection_audit,
        fixed_seeds=fixed_seeds, other_methods=comparator_description,
        unavailable_methods=unavailable_methods,
        legend_order=methods, footer_notes=False,
        warp_summary="Selected-seed curve across observed problems; no between-seed uncertainty band",
        validation=plotter.validation,
        selected_seed_cdf_checked=True, comparator_evaluations_preserved=True,
    )
    (output / f"{stem}_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(seed_summary.to_string(index=False))
    print(f"Exported {stem}.pdf")
    return manifest


if __name__ == "__main__":
    main()
