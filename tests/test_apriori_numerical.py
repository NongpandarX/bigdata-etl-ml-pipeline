"""Unit tests for Apriori association rule mining and numerical methods."""

from __future__ import annotations

import math
import unittest

from src.pipeline.apriori import find_frequent_itemsets, generate_association_rules
from src.pipeline.numerical import estimate_pi_monte_carlo, newton_raphson, solve_ode_rk4


class TestAprioriAndNumerical(unittest.TestCase):
    def test_apriori_frequent_itemsets_and_rules(self):
        baskets = [
            {"milk", "bread", "eggs"},
            {"milk", "bread"},
            {"milk", "bread", "butter"},
            {"bread", "eggs"},
            {"milk", "bread", "eggs", "butter"},
        ]
        freq = find_frequent_itemsets(baskets, min_support=0.6)
        self.assertIn(frozenset(["milk", "bread"]), freq)

        rules = generate_association_rules(baskets, min_support=0.6, min_confidence=0.8)
        self.assertTrue(any(r["antecedent"] == ["milk"] and r["consequent"] == ["bread"] for r in rules))

    def test_monte_carlo_pi_estimation(self):
        pi_est = estimate_pi_monte_carlo(samples=30000, seed=42)
        self.assertAlmostEqual(pi_est, math.pi, delta=0.05)

    def test_newton_raphson_sqrt2(self):
        root = newton_raphson(lambda x: x * x - 2.0, lambda x: 2.0 * x, x0=1.5)
        self.assertAlmostEqual(root, math.sqrt(2.0), places=6)

    def test_rk4_exponential_growth_ode(self):
        # dy/dt = y, y(0) = 1 => y(1) = e
        traj = solve_ode_rk4(lambda _t, y: y, t0=0.0, y0=1.0, t_end=1.0, steps=100)
        self.assertAlmostEqual(traj[-1][1], math.e, places=5)


if __name__ == "__main__":
    unittest.main()
