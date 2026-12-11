"""CLI Runner for the End-to-End Big Data ETL, Star Schema Warehouse & ML Pipeline."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.pipeline.analytics import compute_category_kpis, compute_rfm_features
from src.pipeline.etl import extract_and_clean, load_star_schema
from src.pipeline.generator import generate_raw_transactions
from src.pipeline.ml_models import (
    LinearRegressionGD,
    LogisticRegressionGD,
    kmeans_cluster,
    standardize,
)
from src.pipeline.report import generate_html_report


def run_end_to_end(rows: int, output_dir: Path) -> dict:
    raw_csv = output_dir / "raw_transactions.csv"
    warehouse_db = output_dir / "warehouse.sqlite"
    report_html = output_dir / "analytics_dashboard.html"

    gen_summary = generate_raw_transactions(raw_csv, num_rows=rows, seed=42)
    records, audit = extract_and_clean(raw_csv)
    load_star_schema(records, warehouse_db)

    category_kpis = compute_category_kpis(records)
    rfm = compute_rfm_features(records)

    # Train/test split (80/20) on customer RFM features
    raw_X = [[c["recency_days"], c["frequency"], c["avg_basket"], c["total_units"]] for c in rfm]
    scaled_X, _, _ = standardize(raw_X)
    y_spend = [c["monetary"] for c in rfm]
    median_spend = sorted(y_spend)[len(y_spend) // 2]
    y_vip = [1 if s >= median_spend else 0 for s in y_spend]

    split = max(1, int(len(rfm) * 0.8))
    X_train, X_test = scaled_X[:split], scaled_X[split:]
    ys_train, ys_test = y_spend[:split], y_spend[split:]
    yv_train, yv_test = y_vip[:split], y_vip[split:]

    reg = LinearRegressionGD(lr=0.05, epochs=400).fit(X_train, ys_train)
    clf = LogisticRegressionGD(lr=0.1, epochs=500).fit(X_train, yv_train)
    assignments, _ = kmeans_cluster(scaled_X, k=3, seed=42)

    ml_metrics = {
        "spend_regressor": reg.evaluate(X_test, ys_test),
        "vip_classifier": clf.evaluate(X_test, yv_test),
    }
    cluster_counts = dict(sorted(Counter(assignments).items()))

    generate_html_report(report_html, audit, category_kpis, ml_metrics, cluster_counts)
    return {
        "generator": gen_summary,
        "audit": audit,
        "categories": category_kpis,
        "ml_metrics": ml_metrics,
        "clusters": cluster_counts,
        "artifacts": {
            "warehouse_db": str(warehouse_db),
            "report_html": str(report_html),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Big Data ETL & AI Analytics Pipeline")
    parser.add_argument("--rows", type=int, default=3000, help="Number of synthetic orders to generate")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="Output directory")
    args = parser.parse_args()

    summary = run_end_to_end(args.rows, args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
