"""ETL Engine: Extract CSV -> Validate & Clean -> Load into SQLite Star Schema."""

from __future__ import annotations

import csv
import datetime as dt
import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CleanOrder:
    order_id: str
    customer_id: str
    product_id: str
    category: str
    region: str
    quantity: int
    unit_price: float
    total_amount: float
    order_date: str


def extract_and_clean(csv_path: Path) -> tuple[list[CleanOrder], dict]:
    """Reads raw CSV rows, enforces schema constraints, deduplicates, and audits rejects."""
    seen_ids: set[str] = set()
    clean_records: list[CleanOrder] = []
    audit = {
        "raw_rows": 0,
        "accepted_rows": 0,
        "rejected_duplicates": 0,
        "rejected_missing_fields": 0,
        "rejected_invalid_values": 0,
        "rejected_invalid_dates": 0,
    }

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            audit["raw_rows"] += 1
            order_id = (row.get("order_id") or "").strip()
            customer_id = (row.get("customer_id") or "").strip()
            product_id = (row.get("product_id") or "").strip()
            category = (row.get("category") or "").strip()
            region = (row.get("region") or "").strip()
            raw_date = (row.get("order_date") or "").strip()

            if not order_id or not customer_id or not product_id or not category:
                audit["rejected_missing_fields"] += 1
                continue

            if order_id in seen_ids:
                audit["rejected_duplicates"] += 1
                continue

            try:
                dt.date.fromisoformat(raw_date)
            except ValueError:
                audit["rejected_invalid_dates"] += 1
                continue

            try:
                quantity = int(row["quantity"])
                unit_price = float(row["unit_price"])
            except (TypeError, ValueError):
                audit["rejected_invalid_values"] += 1
                continue

            if quantity <= 0 or unit_price <= 0:
                audit["rejected_invalid_values"] += 1
                continue

            seen_ids.add(order_id)
            clean_records.append(
                CleanOrder(
                    order_id=order_id,
                    customer_id=customer_id,
                    product_id=product_id,
                    category=category,
                    region=region or "Unknown",
                    quantity=quantity,
                    unit_price=round(unit_price, 2),
                    total_amount=round(quantity * unit_price, 2),
                    order_date=raw_date,
                )
            )

    audit["accepted_rows"] = len(clean_records)
    audit["data_quality_score_pct"] = (
        round((audit["accepted_rows"] / audit["raw_rows"]) * 100, 2) if audit["raw_rows"] else 100.0
    )
    return clean_records, audit


def load_star_schema(records: list[CleanOrder], db_path: Path) -> None:
    """Loads validated orders into a Star-Schema SQLite Data Warehouse."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE dim_customer (
                customer_id TEXT PRIMARY KEY,
                primary_region TEXT NOT NULL
            );

            CREATE TABLE dim_product (
                product_id TEXT PRIMARY KEY,
                category TEXT NOT NULL
            );

            CREATE TABLE dim_date (
                date_key TEXT PRIMARY KEY,
                year INTEGER NOT NULL,
                month INTEGER NOT NULL,
                quarter INTEGER NOT NULL
            );

            CREATE TABLE fact_sales (
                order_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                product_id TEXT NOT NULL,
                date_key TEXT NOT NULL,
                region TEXT NOT NULL,
                quantity INTEGER NOT NULL,
                unit_price REAL NOT NULL,
                total_amount REAL NOT NULL,
                FOREIGN KEY (customer_id) REFERENCES dim_customer(customer_id),
                FOREIGN KEY (product_id) REFERENCES dim_product(product_id),
                FOREIGN KEY (date_key) REFERENCES dim_date(date_key)
            );

            CREATE INDEX idx_fact_customer ON fact_sales(customer_id);
            CREATE INDEX idx_fact_date ON fact_sales(date_key);

            CREATE VIEW vw_monthly_revenue AS
            SELECT d.year, d.month, COUNT(f.order_id) AS order_count,
                   ROUND(SUM(f.total_amount), 2) AS total_revenue
            FROM fact_sales f
            JOIN dim_date d ON d.date_key = f.date_key
            GROUP BY d.year, d.month
            ORDER BY d.year, d.month;
            """
        )

        customers = {r.customer_id: r.region for r in records}
        products = {r.product_id: r.category for r in records}
        dates = {}
        for r in records:
            if r.order_date not in dates:
                parsed = dt.date.fromisoformat(r.order_date)
                quarter = (parsed.month - 1) // 3 + 1
                dates[r.order_date] = (r.order_date, parsed.year, parsed.month, quarter)

        cur.executemany(
            "INSERT INTO dim_customer (customer_id, primary_region) VALUES (?, ?)",
            list(customers.items()),
        )
        cur.executemany(
            "INSERT INTO dim_product (product_id, category) VALUES (?, ?)",
            list(products.items()),
        )
        cur.executemany(
            "INSERT INTO dim_date (date_key, year, month, quarter) VALUES (?, ?, ?, ?)",
            list(dates.values()),
        )
        cur.executemany(
            """
            INSERT INTO fact_sales
                (order_id, customer_id, product_id, date_key, region, quantity, unit_price, total_amount)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r.order_id,
                    r.customer_id,
                    r.product_id,
                    r.order_date,
                    r.region,
                    r.quantity,
                    r.unit_price,
                    r.total_amount,
                )
                for r in records
            ],
        )
        conn.commit()
    finally:
        conn.close()
