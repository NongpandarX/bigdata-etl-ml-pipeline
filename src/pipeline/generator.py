"""Synthetic raw transaction dataset generator with controlled data-quality defects."""

from __future__ import annotations

import csv
import datetime as dt
import random
from pathlib import Path

CATEGORIES = [
    ("Electronics", 1200.0, 25000.0),
    ("Books & Education", 180.0, 1800.0),
    ("Home & Living", 350.0, 6500.0),
    ("Sports & Fitness", 400.0, 8500.0),
    ("Fashion", 250.0, 4200.0),
]

REGIONS = ["Khon Kaen", "Bangkok", "Chiang Mai", "Phuket", "Chonburi", "Nakhon Ratchasima"]


def generate_raw_transactions(output_csv: Path, num_rows: int = 2000, seed: int = 42) -> dict:
    """Generates a raw CSV dataset containing ~5% dirty records to test ETL validation."""
    rng = random.Random(seed)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    start_date = dt.date(2026, 1, 1)
    num_customers = max(60, num_rows // 12)
    customer_tiers = {
        f"CUST-{i:04d}": ("vip" if rng.random() < 0.25 else "regular")
        for i in range(1, num_customers + 1)
    }

    injected_defects = {"duplicate": 0, "negative_price": 0, "missing_customer": 0, "bad_date": 0}
    rows = []

    for idx in range(1, num_rows + 1):
        order_id = f"ORD-{idx:06d}"
        customer_id = f"CUST-{rng.randint(1, num_customers):04d}"
        tier = customer_tiers[customer_id]
        cat_name, low, high = rng.choice(CATEGORIES)
        product_id = f"PROD-{cat_name[:3].upper()}-{rng.randint(1, 25):02d}"

        qty = rng.randint(1, 5) if tier == "vip" else rng.randint(1, 3)
        unit_price = round(rng.uniform(low, high) * (1.25 if tier == "vip" else 0.85), 2)
        order_date = (start_date + dt.timedelta(days=rng.randint(0, 330))).isoformat()
        region = rng.choice(REGIONS)

        # Inject realistic data quality defects
        roll = rng.random()
        if roll < 0.015:
            customer_id = ""
            injected_defects["missing_customer"] += 1
        elif roll < 0.03:
            unit_price = -abs(unit_price)
            injected_defects["negative_price"] += 1
        elif roll < 0.04:
            order_date = "2026-13-45"
            injected_defects["bad_date"] += 1

        row = {
            "order_id": order_id,
            "customer_id": customer_id,
            "product_id": product_id,
            "category": cat_name,
            "region": region,
            "quantity": qty,
            "unit_price": unit_price,
            "order_date": order_date,
        }
        rows.append(row)

        if rng.random() < 0.015:
            rows.append(dict(row))
            injected_defects["duplicate"] += 1

    fieldnames = [
        "order_id",
        "customer_id",
        "product_id",
        "category",
        "region",
        "quantity",
        "unit_price",
        "order_date",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {"total_written": len(rows), "injected_defects": injected_defects}
