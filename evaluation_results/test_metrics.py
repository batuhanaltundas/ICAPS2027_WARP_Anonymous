import unittest
import numpy as np
import pandas as pd

from metrics import (
    parse_solver_trace,
    preprocess_primal_trace,
    preprocess_dual_trace,
    normalized_incumbent_improvement,
    primal_dual_integral,
    range_normalized_pdi,
)

class TestSolverMetrics(unittest.TestCase):

    def setUp(self):
        """
        Common test parameters:

            U = 100
            L = 0
            T = 10
        """
        self.U = 100.0
        self.L = 0.0
        self.T = 10.0

    def make_row(
        self,
        primal="",
        dual="",
        upper_bound=None,
        time_limit=None,
    ):
        """Construct a dataframe row compatible with the metric functions."""
        return pd.Series({
            "Primal Data": primal,
            "Dual Data": dual,
            "Max Makespan": (
                self.U if upper_bound is None else upper_bound
            ),
            "Model Time Limit": (
                self.T if time_limit is None else time_limit
            ),
        })

    # ========================================================
    # Trace parsing
    # ========================================================

    def test_parse_solver_trace(self):
        trace = "5:80_2:90_8:70"

        result = parse_solver_trace(trace)

        self.assertEqual(
            result,
            [
                (2.0, 90.0),
                (5.0, 80.0),
                (8.0, 70.0),
            ]
        )

    def test_parse_empty_trace(self):
        self.assertEqual(parse_solver_trace(""), [])
        self.assertEqual(parse_solver_trace(None), [])
        self.assertEqual(parse_solver_trace(np.nan), [])

    def test_parse_malformed_entries(self):
        trace = "2:90_bad_5:80_invalid:data"

        result = parse_solver_trace(trace)

        self.assertEqual(
            result,
            [
                (2.0, 90.0),
                (5.0, 80.0),
            ]
        )

    # ========================================================
    # Primal preprocessing
    # ========================================================

    def test_primal_cumulative_minimum(self):
        """
        90 -> 95 -> 70

        95 is worse than the current incumbent and should
        therefore be ignored.
        """
        result = preprocess_primal_trace(
            "2:90_4:95_6:70",
            upper_bound=100,
            lower_bound=0,
            time_budget=10,
        )

        self.assertEqual(
            result,
            [
                (2.0, 90.0),
                (6.0, 70.0),
            ]
        )

    def test_primal_above_upper_bound_is_ignored(self):
        result = preprocess_primal_trace(
            "1:120_4:80",
            upper_bound=100,
            lower_bound=0,
            time_budget=10,
        )

        self.assertEqual(
            result,
            [(4.0, 80.0)]
        )

    def test_primal_after_time_limit_is_ignored(self):
        result = preprocess_primal_trace(
            "5:90_11:50",
            upper_bound=100,
            lower_bound=0,
            time_budget=10,
        )

        self.assertEqual(
            result,
            [(5.0, 90.0)]
        )

    def test_negative_primal_is_ignored(self):
        result = preprocess_primal_trace(
            "2:-5_4:80",
            upper_bound=100,
            lower_bound=0,
            time_budget=10,
        )

        self.assertEqual(
            result,
            [(4.0, 80.0)]
        )

    # ========================================================
    # Dual preprocessing
    # ========================================================

    def test_dual_cumulative_maximum(self):
        """
        20 -> 15 -> 50

        15 is weaker than current dual bound and should
        therefore be ignored.
        """
        result = preprocess_dual_trace(
            "2:20_4:15_7:50",
            lower_bound=0,
            time_budget=10,
        )

        self.assertEqual(
            result,
            [
                (2.0, 20.0),
                (7.0, 50.0),
            ]
        )

    def test_invalid_dual_placeholder_is_ignored(self):
        result = preprocess_dual_trace(
            "0:-1e100_2:-1e100_3:20",
            lower_bound=0,
            time_budget=10,
        )

        self.assertEqual(
            result,
            [(3.0, 20.0)]
        )

    def test_dual_below_analytical_lower_bound_is_ignored(self):
        result = preprocess_dual_trace(
            "2:-10_4:20",
            lower_bound=0,
            time_budget=10,
        )

        self.assertEqual(
            result,
            [(4.0, 20.0)]
        )

    # ========================================================
    # NII
    # ========================================================

    def test_nii_no_improvement(self):
        """
        P(t) = 100 for all t.

        Improvement area = 0

        NII = 0
        """
        row = self.make_row()

        result = normalized_incumbent_improvement(
            row,
            lower_bound=self.L,
        )

        self.assertAlmostEqual(result, 0.0)

    def test_nii_immediate_improvement(self):
        """
        At t=0:
            P = 80

        Improvement:
            U - P = 20

        Area:
            20 * 10 = 200

        NII:
            200 / (10 * 100) = 0.2
        """
        row = self.make_row(
            primal="0:80"
        )

        result = normalized_incumbent_improvement(
            row,
            lower_bound=self.L,
        )

        self.assertAlmostEqual(result, 0.2)

    def test_nii_delayed_improvement(self):
        """
        [0,5):  P = 100
        [5,10]: P = 80

        Improvement area:
            0*5 + 20*5 = 100

        NII:
            100 / 1000 = 0.1
        """
        row = self.make_row(
            primal="5:80"
        )

        result = normalized_incumbent_improvement(
            row,
            lower_bound=self.L,
        )

        self.assertAlmostEqual(result, 0.1)

    def test_nii_multiple_improvements(self):
        """
        [0,2):  P = 100
        [2,6):  P = 90
        [6,10]: P = 70

        Improvement area:
            0*2 + 10*4 + 30*4
            = 160

        NII:
            160 / 1000
            = 0.16
        """
        row = self.make_row(
            primal="2:90_4:95_6:70"
        )

        result = normalized_incumbent_improvement(
            row,
            lower_bound=self.L,
        )

        self.assertAlmostEqual(result, 0.16)

    # ========================================================
    # PDI
    # ========================================================

    def test_pdi_no_progress(self):
        """
        P(t) = 100
        D(t) = 0

        PDI:
            100 * 10 = 1000
        """
        row = self.make_row()

        result = primal_dual_integral(
            row,
            lower_bound=self.L,
        )

        self.assertAlmostEqual(result, 1000.0)

    def test_pdi_primal_only_progress(self):
        """
        P improves to 80 at t=5.

        [0,5):
            gap = 100

        [5,10]:
            gap = 80

        PDI:
            100*5 + 80*5
            = 900
        """
        row = self.make_row(
            primal="5:80"
        )

        result = primal_dual_integral(
            row,
            lower_bound=self.L,
        )

        self.assertAlmostEqual(result, 900.0)

    def test_pdi_primal_and_dual_progress(self):
        """
        Primal:
            t=5 -> 80

        Dual:
            t=2 -> 20
            t=7 -> 50

        Intervals:

        [0,2):
            P=100, D=0
            100 * 2 = 200

        [2,5):
            P=100, D=20
            80 * 3 = 240

        [5,7):
            P=80, D=20
            60 * 2 = 120

        [7,10]:
            P=80, D=50
            30 * 3 = 90

        Total:
            650
        """
        row = self.make_row(
            primal="5:80",
            dual="2:20_7:50",
        )

        result = primal_dual_integral(
            row,
            lower_bound=self.L,
        )

        self.assertAlmostEqual(result, 650.0)

    def test_pdi_complex_trajectory(self):
        """
        Primal:
            t=2 -> 90
            t=6 -> 70

        Dual:
            t=4 -> 30
            t=8 -> 60

        [0,2):
            gap=100 -> 200

        [2,4):
            gap=90 -> 180

        [4,6):
            gap=60 -> 120

        [6,8):
            gap=40 -> 80

        [8,10]:
            gap=10 -> 20

        Total = 600
        """
        row = self.make_row(
            primal="2:90_6:70",
            dual="4:30_8:60",
        )

        result = primal_dual_integral(
            row,
            lower_bound=self.L,
        )

        self.assertAlmostEqual(result, 600.0)

    # ========================================================
    # Range-normalized PDI
    # ========================================================

    def test_rn_pdi_no_progress(self):
        """
        PDI = 1000

        denominator:
            T(U-L)
            = 10(100)
            = 1000

        RN-PDI = 1
        """
        row = self.make_row()

        result = range_normalized_pdi(
            row,
            lower_bound=self.L,
        )

        self.assertAlmostEqual(result, 1.0)

    def test_rn_pdi_primal_improvement(self):
        """
        PDI = 900

        RN-PDI:
            900 / 1000 = 0.9
        """
        row = self.make_row(
            primal="5:80"
        )

        result = range_normalized_pdi(
            row,
            lower_bound=self.L,
        )

        self.assertAlmostEqual(result, 0.9)

    def test_rn_pdi_primal_and_dual_progress(self):
        """
        PDI = 650

        RN-PDI:
            650 / 1000 = 0.65
        """
        row = self.make_row(
            primal="5:80",
            dual="2:20_7:50",
        )

        result = range_normalized_pdi(
            row,
            lower_bound=self.L,
        )

        self.assertAlmostEqual(result, 0.65)

    # ========================================================
    # Time-limit behavior
    # ========================================================

    def test_events_after_time_limit_do_not_count(self):
        row = self.make_row(
            primal="11:50",
            dual="12:90",
        )

        nii = normalized_incumbent_improvement(row)
        pdi = primal_dual_integral(row)
        rn_pdi = range_normalized_pdi(row)

        self.assertAlmostEqual(nii, 0.0)
        self.assertAlmostEqual(pdi, 1000.0)
        self.assertAlmostEqual(rn_pdi, 1.0)

    def test_custom_time_limit(self):
        """
        U = 100
        T = 20

        At t=10, incumbent becomes 80.

        NII:
            improvement area = 20 * 10 = 200

            denominator = 20 * 100 = 2000

            NII = 0.1

        PDI:
            100*10 + 80*10
            = 1800

        RN-PDI:
            1800 / 2000 = 0.9
        """
        row = self.make_row(
            primal="10:80",
            time_limit=20,
        )

        nii = normalized_incumbent_improvement(row)
        pdi = primal_dual_integral(row)
        rn_pdi = range_normalized_pdi(row)

        self.assertAlmostEqual(nii, 0.1)
        self.assertAlmostEqual(pdi, 1800.0)
        self.assertAlmostEqual(rn_pdi, 0.9)

    # ========================================================
    # Error handling
    # ========================================================

    def test_zero_time_budget_raises(self):
        row = self.make_row(
            time_limit=0,
        )

        with self.assertRaises(ValueError):
            normalized_incumbent_improvement(row)

        with self.assertRaises(ValueError):
            primal_dual_integral(row)

        with self.assertRaises(ValueError):
            range_normalized_pdi(row)

    def test_upper_bound_equal_lower_bound_raises(self):
        row = self.make_row(
            upper_bound=0,
        )

        with self.assertRaises(ValueError):
            primal_dual_integral(
                row,
                lower_bound=0,
            )

    # ========================================================
    # Combined consistency check
    # ========================================================

    def test_known_example_all_metrics(self):
        """
        Complete hand-calculated example.

        U = 100
        L = 0
        T = 10

        Primal:
            t=2 -> 90
            t=6 -> 70

        Dual:
            t=4 -> 30
            t=8 -> 60

        NII:
            0.16

        PDI:
            600

        RN-PDI:
            0.60
        """
        row = self.make_row(
            primal="2:90_6:70",
            dual="4:30_8:60",
        )

        nii = normalized_incumbent_improvement(row)
        pdi = primal_dual_integral(row)
        rn_pdi = range_normalized_pdi(row)

        self.assertAlmostEqual(nii, 0.16)
        self.assertAlmostEqual(pdi, 600.0)
        self.assertAlmostEqual(rn_pdi, 0.60)

    def test_big_real_row(self):
        row = self.make_row(
            primal="0.004658937454223633:1615.0_0.00503993034362793:1615.0_29.70137204194907:1615.0",
            dual="0.004658937454223633:-1e+100_0.00503993034362793:-1e+100",
            time_limit=30,
            upper_bound=3312.194591626433,
        )
        nii_1 = normalized_incumbent_improvement(row)
        pdi_1 = primal_dual_integral(row)
        rn_pdi_1 = range_normalized_pdi(row)

        self.assertIsInstance(nii_1, float)
        self.assertIsInstance(pdi_1, float)
        self.assertIsInstance(rn_pdi_1, float)
        self.assertGreaterEqual(nii_1, 0.0)
        self.assertGreaterEqual(pdi_1, 0.0)
        self.assertGreaterEqual(rn_pdi_1, 0.0)
        self.assertLessEqual(nii_1, 1.0)
        self.assertLessEqual(rn_pdi_1, 1.0)

        print(f"\nTesting big real row: NII={nii_1}, PDI={pdi_1}, RN-PDI={rn_pdi_1}")


        row = self.make_row(
            primal="0.004658937454223633:3000.0_0.00503993034362793:3000.0_15.0:3000.0_29.70137204194907:1615.0",
            dual="0.004658937454223633:-1e+100_0.00503993034362793:-1e+100",
            time_limit=30,
            upper_bound=3312.194591626433,
        )
        nii_2 = normalized_incumbent_improvement(row)
        pdi_2 = primal_dual_integral(row)
        rn_pdi_2 = range_normalized_pdi(row)

        self.assertIsInstance(nii_2, float)
        self.assertIsInstance(pdi_2, float)
        self.assertIsInstance(rn_pdi_2, float)
        self.assertGreaterEqual(nii_2, 0.0)
        self.assertGreaterEqual(pdi_2, 0.0)
        self.assertGreaterEqual(rn_pdi_2, 0.0)
        self.assertLessEqual(nii_2, 1.0)
        self.assertLessEqual(rn_pdi_2, 1.0)

        print(f"\nTesting big real row: NII={nii_2}, PDI={pdi_2}, RN-PDI={rn_pdi_2}")

        self.assertLess(nii_2, nii_1)
        self.assertLess(pdi_1, pdi_2)
        self.assertLess(rn_pdi_1, rn_pdi_2)

if __name__ == "__main__":
    unittest.main()