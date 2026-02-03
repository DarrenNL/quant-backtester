"""
Path-based loaders for Excel factor and portfolio data.
Compatible with Fama-French, industry returns, and BAB/QMJ-style spreadsheets.
"""
from pathlib import Path
from typing import Optional, Union

import pandas as pd


def _read_excel(path: Union[str, Path], sheet_name=0, skiprows: int = 0, **kwargs) -> pd.DataFrame:
    """Read Excel file; pandas picks engine from extension."""
    path = Path(path)
    return pd.read_excel(path, sheet_name=sheet_name, skiprows=skiprows, **kwargs)


def _set_date_index(
    df: pd.DataFrame,
    date_col: Union[int, str] = 0,
    date_format: str = "%Y%m",
) -> pd.DataFrame:
    """Parse date column and set as index; normalize to month-end."""
    if isinstance(date_col, int):
        col = df.columns[date_col]
    else:
        col = date_col
    # Handle common unnamed first column
    if df.columns[0] == "Unnamed: 0" or (col == df.columns[0] and col != "date"):
        df = df.rename(columns={df.columns[0]: "date"})
        col = "date"
    df["date"] = pd.to_datetime(df[col], format=date_format, errors="coerce")
    df = df.dropna(subset=["date"])
    df = df.set_index("date")
    if col != "date":
        df = df.drop(columns=[col], errors="ignore")
    df.index = df.index.to_period("M").to_timestamp("M")
    return df


def load_ff_factors(
    path: Union[str, Path],
    sheet_name: int = 0,
    skiprows: int = 2,
    date_col: int = 0,
    date_format: str = "%Y%m",
) -> pd.DataFrame:
    """
    Load Fama-French factors from Excel. Returns DataFrame with DatetimeIndex
    and columns such as Mkt-RF (or Mkt_RF), SMB, HML, RF, etc.
    """
    df = _read_excel(path, sheet_name=sheet_name, skiprows=skiprows)
    # Normalize Mkt-RF column name for formula use (optional)
    if "Mkt-RF" in df.columns:
        df = df.rename(columns={"Mkt-RF": "Mkt_RF"})
    df = _set_date_index(df, date_col=date_col, date_format=date_format)
    return df


def load_industry_returns(
    path: Union[str, Path],
    sheet_name: int = 0,
    skiprows: int = 11,
    date_col: int = 0,
    date_format: str = "%Y%m",
) -> pd.DataFrame:
    """
    Load industry returns from Excel. Returns DataFrame with DatetimeIndex
    and industry columns. Replaces -99.99 and -999 with NaN.
    """
    df = _read_excel(path, sheet_name=sheet_name, skiprows=skiprows)
    df = df.replace(-99.99, float("nan")).replace(-999, float("nan"))
    df.columns = [c.strip() if isinstance(c, str) else c for c in df.columns]
    df = _set_date_index(df, date_col=date_col, date_format=date_format)
    return df


def load_bab_qmj(
    path: Union[str, Path],
    sheet_name: int = 1,
    skiprows: int = 0,
    date_col: int = 0,
    date_format: str = "%Y%m",
) -> pd.DataFrame:
    """
    Load BAB/QMJ (or similar) factor data from Excel. Returns DataFrame
    with DatetimeIndex and factor columns (e.g. BAB, QMJ).
    """
    df = _read_excel(path, sheet_name=sheet_name, skiprows=skiprows)
    df = _set_date_index(df, date_col=date_col, date_format=date_format)
    return df.dropna(how="all")
