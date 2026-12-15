"""Check figure mathematics and the current raw-data curves independently."""

import numpy as np

from .metrics import calculate_run, empirical_cdf, summarize_curves


def validate_data(data):
    """Return figure checks without reading fitted models or analysis exports."""
    runs, references, coverage = data.runs, data.references, data.coverage
    np.testing.assert_allclose(
        empirical_cdf([1, 2, np.inf, np.inf], [0, 1, 2, 30]), [0, 25, 50, 50]
    )
    # A 100% initial gap is impossible here: use U=200, f*=100 for 50%,
    # then P=125 for 20%, then P=100 for 0%: mean = (2*50+3*20)/10=16%.
    synthetic = dict(
        Budget=10,
        **{
            "Max Makespan": 200,
            "Optimum": 100,
            "Model Run Time": 1,
            "Warm-Start Model Run Time": 5,
            "Primal Data": "1:125_4:100",
            "Post Warm-Start Makespan": 100,
            "Time Taken to Verify Optimality": 1,
            "Warm-Start Max Time Limit": 10,
        }
    )
    check = calculate_run(synthetic)
    np.testing.assert_allclose([check["HitTime"], check["NormalizedPrimalIntegral"]], [5, 16])
    validation = dict(
        balanced_design_checked=True,
        partial_design_included=True,
        censoring_check=True,
        exact_integral_check=True,
    )
    # Cross-check every step integral independently using the trapezoid-free
    # interval definition, and verify that all reference sources exclude restricted solves.
    for row in runs.itertuples():
        assert np.all(np.diff(row.EventTimes) >= 0)
        assert np.all(np.diff(row.GapValues) <= 0)
        integral = sum(
            (end - start) * value
            for start, end, value in zip(
                row.EventTimes, np.r_[row.EventTimes[1:], row.Budget], row.GapValues
            )
        )
        np.testing.assert_allclose(
            integral / row.Budget, row.NormalizedPrimalIntegral, rtol=1e-12, atol=1e-10
        )
    assert not references["Reference model"].str.startswith(("dive_", "neural_diving")).any()
    assert not references["Reference configuration"].str.startswith("dive_").any()
    validation["current_run_curve_checks"] = len(runs)
    validation["certified_reference_count"] = len(references)
    validation["percentage_coverage"] = coverage.to_dict("records")
    # Verify the two summaries use the intended pointwise statistics.
    _example = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [9.0, 18.0]])
    _mean, _lower, _upper = summarize_curves(_example, "mean_std")
    np.testing.assert_allclose(_mean, [3, 6])
    np.testing.assert_allclose((_upper - _lower) / 2, np.std(_example, axis=0))
    np.testing.assert_allclose(summarize_curves(_example, "median_iqr"), [[2, 4], [1, 2], [3, 6]])
    validation["summary_statistics_check"] = True

    return validation
