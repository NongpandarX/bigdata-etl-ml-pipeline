"""Apriori Frequent Itemset & Association Rule Mining (Big Data Analytics CP353112)."""

from __future__ import annotations

from collections import Counter
from itertools import combinations


def find_frequent_itemsets(
    transactions: list[set[str]],
    min_support: float = 0.3,
) -> dict[frozenset[str], float]:
    """Discovers all frequent itemsets meeting min_support using the Apriori principle."""
    n = len(transactions)
    if n == 0:
        return {}

    item_counts = Counter(item for tx in transactions for item in tx)
    frequent: dict[frozenset[str], float] = {
        frozenset([item]): count / n
        for item, count in item_counts.items()
        if count / n >= min_support
    }

    current_level = list(frequent.keys())
    k = 2
    while current_level:
        union_items = sorted({item for itemset in current_level for item in itemset})
        candidates = [
            frozenset(comb)
            for comb in combinations(union_items, k)
            if all(frozenset(sub) in frequent for sub in combinations(comb, k - 1))
        ]
        next_level = []
        for cand in candidates:
            support = sum(1 for tx in transactions if cand.issubset(tx)) / n
            if support >= min_support:
                frequent[cand] = round(support, 4)
                next_level.append(cand)
        current_level = next_level
        k += 1

    return frequent


def generate_association_rules(
    transactions: list[set[str]],
    min_support: float = 0.3,
    min_confidence: float = 0.6,
) -> list[dict]:
    """Generates association rules (A -> B) with support, confidence, and lift."""
    frequent = find_frequent_itemsets(transactions, min_support=min_support)
    rules = []

    for itemset, support_ab in frequent.items():
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for antecedent_tuple in combinations(sorted(itemset), r):
                antecedent = frozenset(antecedent_tuple)
                consequent = itemset - antecedent
                support_a = frequent[antecedent]
                support_b = frequent[consequent]
                confidence = support_ab / support_a
                if confidence >= min_confidence:
                    lift = confidence / support_b
                    rules.append(
                        {
                            "antecedent": sorted(antecedent),
                            "consequent": sorted(consequent),
                            "support": round(support_ab, 4),
                            "confidence": round(confidence, 4),
                            "lift": round(lift, 4),
                        }
                    )

    return sorted(rules, key=lambda r: (-r["lift"], -r["confidence"]))
