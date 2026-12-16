"""Numerical Methods & Computational Science (CP351101 / SC403602):
Monte Carlo estimation, Newton-Raphson root finding, and Euler / RK4 ODE solvers.
"""

from __future__ import annotations

import random
from typing import Callable


def estimate_pi_monte_carlo(samples: int = 20000, seed: int = 42) -> float:
    """Estimates pi by uniform random sampling inside the unit square."""
    if samples <= 0:
        raise ValueError("samples must be positive")
    rng = random.Random(seed)
    inside = 0
    for _ in range(samples):
        x = rng.random()
        y = rng.random()
        if x * x + y * y <= 1.0:
            inside += 1
    return 4.0 * inside / samples


def newton_raphson(
    f: Callable[[float], float],
    df: Callable[[float], float],
    x0: float,
    tol: float = 1e-8,
    max_iter: int = 100,
) -> float:
    """Finds a root of f(x) = 0 using Newton-Raphson iteration."""
    x = x0
    for _ in range(max_iter):
        fx = f(x)
        if abs(fx) < tol:
            return x
        dfx = df(x)
        if dfx == 0:
            raise ZeroDivisionError("Derivative vanished during Newton-Raphson iteration")
        x = x - fx / dfx
    return x


def solve_ode_rk4(
    dydt: Callable[[float, float], float],
    t0: float,
    y0: float,
    t_end: float,
    steps: int = 100,
) -> list[tuple[float, float]]:
    """4th-order Runge-Kutta (RK4) solver for dy/dt = f(t, y)."""
    h = (t_end - t0) / steps
    t, y = t0, y0
    trajectory = [(t, y)]
    for _ in range(steps):
        k1 = dydt(t, y)
        k2 = dydt(t + h / 2, y + (h / 2) * k1)
        k3 = dydt(t + h / 2, y + (h / 2) * k2)
        k4 = dydt(t + h, y + h * k3)
        y = y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        t = t + h
        trajectory.append((t, y))
    return trajectory
