"""Protect failure penalties, dual progress, reference checks and cohort selection."""

import unittest

import numpy as np

from figures.metrics import calculate_run
from statistical_analysis.workflow.primary_data import calculate_metrics
from statistical_analysis.workflow.settings import METRICS, included_problem


class NoFeasibleMetricsTests(unittest.TestCase):
    def row(self, **changes):
        row = {
            "Budget": 10, "TimeLimit": 10, "Max Makespan": 200, "Optimum": 100,
            "Model Run Time": 1, "Warm-Start Model Run Time": 9,
            "Model Name": "CP-SAT", "Configuration": "10", "Primal Data": "",
            "Dual Data": "1:80", "Post Warm-Start Makespan": np.nan,
            "Lower Bound from Gurobi After Warm-Start": 80,
            "Warm-Start Max Time Limit": 10, "Time Taken to Verify Optimality": np.nan,
        }
        return {**row, **changes}

    def test_failure_with_known_or_unknown_reference(self):
        for optimum in (100, np.nan):
            with self.subTest(optimum=optimum):
                row = self.row(Optimum=optimum)
                metrics = calculate_metrics(row)
                curve = calculate_run(row)
                # Dual bound improves at end-to-end t=2: NPDI=(2*200+8*120)/2000.
                np.testing.assert_allclose([metrics[0], metrics[2], metrics[4], metrics[5]],
                                           [10, 68, 100, 0])
                self.assertFalse(curve["Reached"])
                self.assertFalse(curve["HasFeasibleIncumbent"])
                np.testing.assert_allclose(curve["GapValues"], 100)
                self.assertEqual(curve["NormalizedPrimalIntegral"], 100)

    def test_success_preserves_existing_integral(self):
        row = self.row(**{"Primal Data": "1:125_4:100", "Post Warm-Start Makespan": 100})
        metrics = calculate_metrics(row)
        curve = calculate_run(row)
        np.testing.assert_allclose([metrics[0], metrics[4], metrics[5]], [5, 16, 1])
        self.assertEqual(curve["NormalizedPrimalIntegral"], 16)

    def test_unknown_reference_with_incumbent_is_rejected(self):
        row = self.row(Optimum=np.nan, **{"Primal Data": "1:125"})
        for function in (calculate_metrics, calculate_run):
            with self.assertRaises(ValueError):
                function(row)

    def test_incumbent_after_budget_does_not_remove_penalty(self):
        row = self.row(**{"Primal Data": "10:100", "Post Warm-Start Makespan": 100,
                          "Warm-Start Model Run Time": 11})
        self.assertEqual(calculate_metrics(row)[4], 100)
        self.assertFalse(calculate_run(row)["Reached"])

    def test_incumbent_at_upper_proxy_is_still_a_feasible_solution(self):
        row = self.row(**{"Primal Data": "1:200"})
        self.assertEqual(calculate_metrics(row)[4], 50)
        self.assertTrue(calculate_run(row)["HasFeasibleIncumbent"])

    def test_cohort_and_reported_endpoints(self):
        self.assertTrue(included_problem("r96_t640", 15))
        self.assertFalse(included_problem("r96_t640", 16))
        self.assertTrue(included_problem("r48_t320", 50))
        self.assertEqual(set(METRICS), {"time", "pdi_normalized", "primal", "optima"})

    def overhead_row(self, **changes):
        return self.row(**{"Overhead Time": 2, "Total Task Count": 10,
                           "Feasible Task Count": 10, "Makespan": 150,
                           "Primal Data": "1:125_4:100", **changes})

    def test_overhead_holds_initial_quality_and_shifts_both_traces(self):
        row = self.overhead_row()
        metrics = calculate_metrics(row)
        curve = calculate_run(row)
        # P: 200 at t=0; initial 150 at t=1; solver 125 at t=4, 100 at t=7.
        # D: 0 until t=4, then 80. Raw primal=325; raw PDI=845.
        np.testing.assert_allclose(metrics, [7, 845, 42.25, 325, 21, 1])
        np.testing.assert_allclose(curve["EventTimes"], [0, 1, 4, 7])
        np.testing.assert_allclose(curve["NormalizedPrimalIntegral"], 21)

    def test_initial_optimum_attains_before_overhead(self):
        row = self.overhead_row(Makespan=100)
        metrics = calculate_metrics(row)
        curve = calculate_run(row)
        np.testing.assert_allclose([metrics[0], metrics[4], metrics[5]], [1, 5, 1])
        self.assertEqual(curve["HitTime"], 1)
        self.assertEqual(curve["NormalizedPrimalIntegral"], 5)

    def test_partial_start_retains_upper_fallback_during_overhead(self):
        row = self.overhead_row(**{"Feasible Task Count": 5})
        metrics = calculate_metrics(row)
        curve = calculate_run(row)
        np.testing.assert_allclose(metrics, [7, 995, 49.75, 475, 26, 1])
        np.testing.assert_allclose(curve["EventTimes"], [0, 4, 7])

    def test_overhead_consumes_budget_and_can_censor_attainment(self):
        row = self.overhead_row(**{"Primal Data": "1:125_8:100"})
        metrics = calculate_metrics(row)
        self.assertEqual(metrics[0], 10)
        self.assertEqual(metrics[5], 0)
        self.assertFalse(calculate_run(row)["Reached"])

    def test_overhead_failure_retains_dual_progress(self):
        row = self.overhead_row(**{"Feasible Task Count": 5, "Primal Data": ""})
        metrics = calculate_metrics(row)
        np.testing.assert_allclose([metrics[0], metrics[2], metrics[4], metrics[5]],
                                   [10, 76, 100, 0])

    def test_invalid_measured_overhead_is_rejected(self):
        for value in (np.nan, np.inf, -1):
            for function in (calculate_metrics, calculate_run):
                with self.subTest(value=value, function=function.__name__):
                    with self.assertRaises(ValueError):
                        function(self.overhead_row(**{"Overhead Time": value}))

    def test_initial_quality_is_available_at_cutoff_inside_overhead(self):
        row = self.overhead_row(Budget=2, TimeLimit=2)
        metrics = calculate_metrics(row)
        np.testing.assert_allclose([metrics[0], metrics[1], metrics[2], metrics[3], metrics[4], metrics[5]],
                                   [2, 350, 87.5, 150, 100 * (0.5 + 1 / 3) / 2, 0])
        self.assertTrue(calculate_run(row)["HasFeasibleIncumbent"])

    def test_initial_optimum_is_not_censored_by_long_overhead(self):
        row = self.overhead_row(Makespan=100, **{"Overhead Time": 20})
        metrics = calculate_metrics(row)
        np.testing.assert_allclose([metrics[0], metrics[2], metrics[4], metrics[5]], [1, 55, 5, 1])
        self.assertEqual(calculate_run(row)["HitTime"], 1)


if __name__ == "__main__":
    unittest.main()
