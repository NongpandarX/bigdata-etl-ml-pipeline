"""Automated test suite for ETL, Star Schema Warehouse, MapReduce, and ML models."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from run_pipeline import run_end_to_end
from src.pipeline.ml_models import LinearRegressionGD, LogisticRegressionGD, standardize


class TestBigDataPipeline(unittest.TestCase):
    def test_end_to_end_etl_warehouse_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            result = run_end_to_end(rows=1200, output_dir=out_dir)

            audit = result["audit"]
            self.assertGreater(audit["accepted_rows"], 1000)
            self.assertGreater(audit["rejected_duplicates"], 0)
            self.assertGreater(audit["rejected_invalid_values"], 0)
            self.assertTrue((out_dir / "analytics_dashboard.html").exists())

            # Verify Star Schema warehouse integrity
            conn = sqlite3.connect(out_dir / "warehouse.sqlite")
            try:
                fact_count = conn.execute("SELECT COUNT(*) FROM fact_sales").fetchone()[0]
                monthly_rows = conn.execute("SELECT COUNT(*) FROM vw_monthly_revenue").fetchone()[0]
                self.assertEqual(fact_count, audit["accepted_rows"])
                self.assertGreaterEqual(monthly_rows, 1)
            finally:
                conn.close()

            # Verify ML models achieved strong accuracy on RFM features
            self.assertGreater(result["ml_metrics"]["vip_classifier"]["accuracy"], 0.80)
            self.assertGreater(result["ml_metrics"]["spend_regressor"]["r2"], 0.70)

    def test_linear_regression_exact_fit(self):
        X = [[float(i), float(i * 2)] for i in range(1, 21)]
        y = [3.0 * x[0] + 1.5 * x[1] + 5.0 for x in X]
        Xs, _, _ = standardize(X)
        model = LinearRegressionGD(lr=0.1, epochs=600).fit(Xs, y)
        metrics = model.evaluate(Xs, y)
        self.assertGreater(metrics["r2"], 0.99)

    def test_logistic_regression_separable_data(self):
        X = [[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]]
        y = [0, 0, 0, 1, 1, 1]
        model = LogisticRegressionGD(lr=0.2, epochs=400).fit(X, y)
        metrics = model.evaluate(X, y)
        self.assertEqual(metrics["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
