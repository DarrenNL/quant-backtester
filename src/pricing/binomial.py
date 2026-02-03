"""
Cox-Ross-Rubinstein binomial tree for European and American options.
Reference: Hull, Options, Futures, and Other Derivatives.
"""
import numpy as np


def binomial_european_call(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    steps: int = 100,
) -> float:
    """European call via CRR binomial tree."""
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    q = (np.exp(r * dt) - d) / (u - d)
    # Terminal payoffs
    prices = S * np.array([u ** (steps - j) * d ** j for j in range(steps + 1)])
    payoffs = np.maximum(prices - K, 0)
    # Backward induction
    for _ in range(steps):
        payoffs = np.exp(-r * dt) * (q * payoffs[:-1] + (1 - q) * payoffs[1:])
    return float(payoffs[0])


def binomial_american_put(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    steps: int = 100,
) -> float:
    """American put via CRR binomial tree (early exercise at each node)."""
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    q = (np.exp(r * dt) - d) / (u - d)
    # Terminal payoffs
    prices = S * np.array([u ** (steps - j) * d ** j for j in range(steps + 1)])
    payoffs = np.maximum(K - prices, 0)
    # Backward induction with early exercise
    for i in range(steps - 1, -1, -1):
        hold = np.exp(-r * dt) * (q * payoffs[:-1] + (1 - q) * payoffs[1:])
        prices_i = S * np.array([u ** (i - j) * d ** j for j in range(i + 1)])
        intrinsic = np.maximum(K - prices_i, 0)
        payoffs = np.maximum(hold, intrinsic)
    return float(payoffs[0])
