"""Big Data MapReduce-style Parallel Aggregation & RFM Customer Analytics."""

from __future__ import annotations

import datetime as dt
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, TypeVar

from .etl import CleanOrder

K = TypeVar("K")
V = TypeVar("V")


def parallel_mapreduce(
    items: list[CleanOrder],
    mapper: Callable[[CleanOrder], list[tuple[K, V]]],
    reducer: Callable[[K, list[V]], object],
    num_chunks: int = 4,
) -> dict[K, object]:
    """Executes chunked Map -> Shuffle -> Reduce using a worker pool."""
    if not items:
        return {}
    chunk_size = max(1, (len(items) + num_chunks - 1) // num_chunks)
    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]

    def map_chunk(chunk: list[CleanOrder]) -> list[tuple[K, V]]:
        out: list[tuple[K, V]] = []
        for item in chunk:
            out.extend(mapper(item))
        return out

    grouped: dict[K, list[V]] = defaultdict(list)
    with ThreadPoolExecutor(max_workers=min(num_chunks, len(chunks))) as pool:
        for pairs in pool.map(map_chunk, chunks):
            for k, v in pairs:
                grouped[k].append(v)

    return {k: reducer(k, vals) for k, vals in grouped.items()}


def compute_category_kpis(records: list[CleanOrder]) -> dict[str, dict]:
    """Aggregates revenue, order count, and average order value per category via MapReduce."""
    return parallel_mapreduce(
        records,
        mapper=lambda r: [(r.category, (r.total_amount, r.quantity))],
        reducer=lambda _k, vals: {
            "orders": len(vals),
            "units_sold": sum(q for _, q in vals),
            "revenue": round(sum(amt for amt, _ in vals), 2),
            "avg_order_value": round(sum(amt for amt, _ in vals) / len(vals), 2),
        },
    )


def compute_rfm_features(records: list[CleanOrder], reference_date: dt.date | None = None) -> list[dict]:
    """Builds Recency-Frequency-Monetary (RFM) customer feature vectors."""
    if not records:
        return []
    ref = reference_date or max(dt.date.fromisoformat(r.order_date) for r in records) + dt.timedelta(days=1)

    by_customer: dict[str, list[CleanOrder]] = defaultdict(list)
    for r in records:
        by_customer[r.customer_id].append(r)

    features = []
    for cid, orders in sorted(by_customer.items()):
        last_order = max(dt.date.fromisoformat(o.order_date) for o in orders)
        recency_days = (ref - last_order).days
        frequency = len(orders)
        monetary = round(sum(o.total_amount for o in orders), 2)
        avg_basket = round(monetary / frequency, 2)
        total_units = sum(o.quantity for o in orders)
        features.append(
            {
                "customer_id": cid,
                "recency_days": recency_days,
                "frequency": frequency,
                "monetary": monetary,
                "avg_basket": avg_basket,
                "total_units": total_units,
            }
        )
    return features
