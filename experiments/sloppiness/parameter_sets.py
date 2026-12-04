"""Reference parameters transcribed from Table 1 of Kurth et al. (2026)."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PARAMETERS = ("kappa", "beta", "gamma", "alpha", "sigma_N", "sigma_V")
CLASSES = ("Stock indices", "Commodities", "Bonds", "Currencies")


@dataclass(frozen=True)
class Asset:
    symbol: str
    asset_class: str
    theta: np.ndarray
    table_v0: float


def load_assets(symbols=None):
    with Path(__file__).with_name("table1.csv").open(newline="", encoding="utf-8") as file:
        assets = [
            Asset(row["asset"], row["asset_class"],
                  np.array([float(row[name]) for name in PARAMETERS], dtype=np.float64),
                  float(row["table_v0"]))
            for row in csv.DictReader(file)
        ]
    if symbols is None:
        return assets
    by_symbol = {asset.symbol: asset for asset in assets}
    if not symbols or len(set(symbols)) != len(symbols) or set(symbols) - by_symbol.keys():
        raise ValueError(f"Select distinct assets from {', '.join(by_symbol)}")
    return [by_symbol[symbol] for symbol in symbols]
