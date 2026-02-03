"""Unit tests for option pricing (Black-Scholes, binomial)."""
import numpy as np
import pytest
from src.pricing.black_scholes import black_scholes_call, black_scholes_put
from src.pricing.binomial import binomial_european_call, binomial_american_put


def test_black_scholes_call_at_the_money():
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
    c = black_scholes_call(S, K, T, r, sigma)
    assert 8.0 < c < 15.0


def test_black_scholes_put_call_parity():
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
    c = black_scholes_call(S, K, T, r, sigma)
    p = black_scholes_put(S, K, T, r, sigma)
    # C - P = S - K*exp(-r*T)
    assert abs(c - p - (S - K * np.exp(-r * T))) < 1e-10


def test_binomial_converges_to_bs():
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
    bs = black_scholes_call(S, K, T, r, sigma)
    tree = binomial_european_call(S, K, T, r, sigma, steps=200)
    assert abs(tree - bs) < 0.1


def test_binomial_american_put_positive():
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
    p = binomial_american_put(S, K, T, r, sigma, steps=100)
    assert p > 0
