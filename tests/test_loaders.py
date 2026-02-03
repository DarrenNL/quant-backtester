"""Unit tests for data loaders (Excel factor/industry)."""
from pathlib import Path

import pandas as pd
import pytest

from src.data.loaders import load_ff_factors, load_industry_returns, load_bab_qmj


def test_load_ff_factors_from_temp_excel(tmp_path):
    """load_ff_factors reads a minimal Excel file and returns DatetimeIndex DataFrame."""
    path = tmp_path / "ff.xlsx"
    df = pd.DataFrame({
        "date": [202001, 202002, 202003],
        "Mkt_RF": [0.01, -0.005, 0.02],
        "SMB": [0.002, 0.001, -0.001],
    })
    df.to_excel(path, index=False)
    out = load_ff_factors(path, sheet_name=0, skiprows=0, date_col=0, date_format="%Y%m")
    assert out.shape[0] == 3
    assert out.shape[1] >= 2
    assert hasattr(out.index, "month")
    assert isinstance(out.index, pd.DatetimeIndex)


def test_load_industry_returns_from_temp_excel(tmp_path):
    """load_industry_returns reads Excel and replaces sentinel NaNs."""
    path = tmp_path / "ind.xlsx"
    df = pd.DataFrame({
        "date": [202001, 202002, 202003],
        "Ind1": [0.01, -99.99, 0.02],
        "Ind2": [0.005, 0.003, -999],
    })
    df.to_excel(path, index=False)
    out = load_industry_returns(path, sheet_name=0, skiprows=0, date_col=0, date_format="%Y%m")
    assert out.shape[0] == 3
    assert out.shape[1] >= 2
    assert out.isna().any().any()
    assert isinstance(out.index, pd.DatetimeIndex)


def test_load_bab_qmj_from_temp_excel(tmp_path):
    """load_bab_qmj reads Excel and returns DatetimeIndex DataFrame."""
    path = tmp_path / "bab.xlsx"
    df = pd.DataFrame({
        "date": [202001, 202002, 202003],
        "BAB": [0.005, 0.01, -0.002],
        "QMJ": [0.002, 0.003, 0.001],
    })
    df.to_excel(path, index=False)
    out = load_bab_qmj(path, sheet_name=0, skiprows=0, date_col=0, date_format="%Y%m")
    assert out.shape[0] == 3
    assert out.shape[1] >= 2
    assert isinstance(out.index, pd.DatetimeIndex)
