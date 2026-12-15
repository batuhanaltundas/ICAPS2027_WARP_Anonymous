"""Ensure paper headings stay aligned with the numerical method keys."""

import unittest

import pandas as pd

from figures import make_integral_heatmap, make_tto_oa_heatmap
from statistical_analysis.workflow.settings import FOLLOWUP_BUDGETS, METHODS


class HeatmapTests(unittest.TestCase):
    def test_gurobi_rows_match_their_heuristic_settings(self):
        for exporter in (make_tto_oa_heatmap, make_integral_heatmap):
            with self.subTest(exporter=exporter.__name__):
                rows = []
                for method in METHODS:
                    value = {"Gurobi Empty w/ Heuristics": 12.34,
                             "Gurobi Empty w/o Heuristics": 56.78}.get(method, 1.0)
                    for scale in FOLLOWUP_BUDGETS:
                        for metric in exporter.METRICS:
                            rows.append(dict(Method=method, Environment=scale, Metric=metric,
                                             Mean=value, SD=0, Color="FFFFFF", Rank=3,
                                             Group="a", Evaluations=250))
                tex = exporter.latex_table(pd.DataFrame(rows))
                for label, value in (("GRB", "12.34"), ("GRB/H", "56.78")):
                    section = tex.split(r"\methodcell{" + label + "}", 1)[1].split(r"\midrule", 1)[0]
                    self.assertEqual(section.count("{" + value + "}"), 12)
