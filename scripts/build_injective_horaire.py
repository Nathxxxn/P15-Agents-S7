#!/usr/bin/env python3
"""Exporte les données horaires BTC/USDT PERP du 8 novembre 2021 au 19 mai 2026.

Aucune nouvelle collecte : le script relit les exécutions enregistrées dans les
bases SQLite par build_injective_btc_usdt.py et produit trois fichiers.

- BTC_Prices_horaire_2021_2026.csv : une ligne par heure UTC, avec les colonnes
  des CSV journaliers. Une heure sans exécution reprend la clôture précédente
  (ouverture, plus haut et plus bas égaux à cette clôture) avec un volume nul.
- BTC_Deltas_horaire_2021_2026.parquet : variation nette de position de chaque
  wallet pour chaque heure, seulement lorsqu'elle est non nulle. Le panel complet
  (wallets × heures) ferait environ 250 millions de lignes.
- BTC_Deltas_taker_horaire_2021_2026.parquet : même format, en ne gardant que les
  exécutions côté taker (ordres envoyés par le wallet lui-même).

Avant d'écrire, le script vérifie que les heures regroupées par jour redonnent
exactement les prix et les variations de position des CSV journaliers, et que les
variations taker et maker s'additionnent pour redonner les variations totales.
"""

import csv
import sqlite3
from collections import defaultdict
from collections.abc import Iterator
from contextlib import closing
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pandas as pd

from build_injective_btc_usdt import (
    CLEAN_DIR, FIRST_DAY, LAST_DAY, MARKET_ID, ROOT, number, write_csv,
)

RAW_DIR = ROOT / "data/raw/injective"
PRICES_PATH = CLEAN_DIR / "BTC_Prices_horaire_2021_2026.csv"
DELTAS_PATH = CLEAN_DIR / "BTC_Deltas_horaire_2021_2026.parquet"
TAKER_DELTAS_PATH = CLEAN_DIR / "BTC_Deltas_taker_horaire_2021_2026.parquet"
DAILY_PRICES = CLEAN_DIR / "BTC_Prices_2021_2026.csv"
DAILY_INVESTORS = CLEAN_DIR / "BTC_Investors_2021_2026.csv"
PRICE_SCALE = Decimal(10) ** 6  # oracleScaleFactor du marché ; contrôlé par les prix journaliers
HOUR_MS = 3_600_000
PRICE_FIELDS = ["id_price", "date", "close", "open", "max", "min", "volume"]

HourlyPrices = dict[int, dict[str, Decimal]]   # heure (depuis 1970) -> OHLC et volume
HourlyChanges = dict[tuple[str, int], Decimal]  # (wallet, heure) -> variation nette


def hour_start(hour: int) -> datetime:
    return datetime.fromtimestamp(hour * HOUR_MS / 1000, tz=timezone.utc)


def all_hours() -> range:
    first = datetime.combine(FIRST_DAY, time(), tzinfo=timezone.utc)
    last = datetime.combine(LAST_DAY + timedelta(days=1), time(), tzinfo=timezone.utc)
    return range(int(first.timestamp() * 1000) // HOUR_MS, int(last.timestamp() * 1000) // HOUR_MS)


def check_collection_complete(conn: sqlite3.Connection, year: int) -> None:
    first = max(FIRST_DAY, FIRST_DAY.replace(year=year, month=1, day=1))
    last = min(LAST_DAY, LAST_DAY.replace(year=year, month=12, day=31))
    expected = (last - first).days + 1
    completed = conn.execute(
        "SELECT COUNT(*) FROM completed_days WHERE market_id=? AND day BETWEEN ? AND ?",
        (MARKET_ID, first.isoformat(), last.isoformat()),
    ).fetchone()[0]
    if completed != expected:
        raise RuntimeError(f"Collecte {year} incomplète : {completed}/{expected} jours")


def nonzero(changes: HourlyChanges) -> HourlyChanges:
    return {key: value for key, value in changes.items() if value != 0}


def read_executions() -> tuple[HourlyPrices, HourlyChanges, HourlyChanges]:
    """Agrège les exécutions par heure : prix OHLC, volume taker et variations par wallet.

    Renvoie les variations totales et celles des seules exécutions taker.
    """
    prices = {}
    changes = defaultdict(Decimal)
    by_side = {"maker": defaultdict(Decimal), "taker": defaultdict(Decimal)}
    records = 0
    for year in range(FIRST_DAY.year, LAST_DAY.year + 1):
        with closing(sqlite3.connect(RAW_DIR / f"BTC_USDT_PERP_{year}.sqlite")) as conn:
            check_collection_complete(conn, year)
            cursor = conn.execute("""
                SELECT executed_at, wallet_id, direction, execution_side, price_raw, quantity
                FROM trades WHERE market_id=? ORDER BY executed_at, trade_id
            """, (MARKET_ID,))
            for stamp, wallet, direction, side, raw_price, raw_quantity in cursor:
                hour = stamp // HOUR_MS
                price = Decimal(raw_price) / PRICE_SCALE
                quantity = Decimal(raw_quantity)
                if price <= 0 or quantity <= 0:
                    raise ValueError(f"Prix ou quantité invalide à {stamp}")
                if side not in by_side:
                    raise ValueError(f"Côté d'exécution inconnu à {stamp} : {side}")
                signed = quantity if direction == "buy" else -quantity
                changes[(wallet, hour)] += signed
                by_side[side][(wallet, hour)] += signed
                current = prices.get(hour)
                if current is None:
                    current = {"open": price, "max": price, "min": price,
                               "close": price, "volume": Decimal(0)}
                    prices[hour] = current
                current["max"] = max(current["max"], price)
                current["min"] = min(current["min"], price)
                current["close"] = price
                if side == "taker":
                    current["volume"] += quantity
                records += 1
    print(f"{records:,} exécutions lues, {len(prices):,} heures avec au moins une exécution", flush=True)
    for key, total in changes.items():
        if by_side["maker"].get(key, 0) + by_side["taker"].get(key, 0) != total:
            raise ValueError(f"Variations maker + taker différentes du total pour {key}")
    return prices, nonzero(changes), nonzero(by_side["taker"])


def check_daily_prices(prices: HourlyPrices) -> None:
    """Les heures regroupées par jour doivent redonner exactement les prix journaliers."""
    daily = {}
    for hour in sorted(prices):
        p = prices[hour]
        day = hour_start(hour).date().isoformat()
        current = daily.get(day)
        if current is None:
            daily[day] = dict(p)
            continue
        current["max"] = max(current["max"], p["max"])
        current["min"] = min(current["min"], p["min"])
        current["close"] = p["close"]
        current["volume"] += p["volume"]
    with DAILY_PRICES.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != len(daily):
        raise ValueError(f"Jours de prix : {len(daily)} en horaire, {len(rows)} en journalier")
    for row in rows:
        computed = daily.get(row["date"])
        if computed is None:
            raise ValueError(f"Jour absent des données horaires : {row['date']}")
        for field in ("open", "max", "min", "close", "volume"):
            if computed[field] != Decimal(row[field]):
                raise ValueError(f"{field} différent le {row['date']} : {computed[field]} != {row[field]}")
    print(f"Prix : les {len(rows)} jours sont identiques au CSV journalier", flush=True)


def daily_panel_changes() -> dict[tuple[str, str], Decimal]:
    """Variations journalières non nulles du panel journalier, en valeurs exactes."""
    changes = {}
    with DAILY_INVESTORS.open(newline="", encoding="utf-8") as source:
        wallet, previous = None, "0"
        for row in csv.DictReader(source):
            if row["investor_id"] != wallet:
                wallet, previous = row["investor_id"], "0"  # positions relatives au 8 novembre 2021
            if row["position"] != previous:
                delta = Decimal(row["position"]) - Decimal(previous)
                if delta != 0:
                    changes[(wallet, row["date"])] = delta
                previous = row["position"]
    return changes


def check_daily_changes(changes: HourlyChanges) -> None:
    """Les variations horaires sommées par jour doivent redonner exactement le panel journalier."""
    by_day = defaultdict(Decimal)
    for (wallet, hour), delta in changes.items():
        by_day[(wallet, hour_start(hour).date().isoformat())] += delta
    by_day = {key: value for key, value in by_day.items() if value != 0}
    expected = daily_panel_changes()
    if by_day != expected:
        missing = len(expected.keys() - by_day.keys())
        extra = len(by_day.keys() - expected.keys())
        different = sum(by_day[k] != expected[k] for k in by_day.keys() & expected.keys())
        raise ValueError(f"Variations journalières incohérentes : {missing} manquantes, "
                         f"{extra} en trop, {different} différentes")
    active_days = defaultdict(int)
    for wallet, _ in by_day:
        active_days[wallet] += 1
    print(f"Positions : les {len(by_day):,} variations journalières sont identiques au panel ; "
          f"{sum(n >= 20 for n in active_days.values())} wallets actifs au moins 20 jours", flush=True)


def price_rows(prices: HourlyPrices) -> Iterator[dict[str, int | str]]:
    hours = all_hours()
    if hours[0] not in prices:
        raise ValueError("Aucune exécution pendant la première heure : pas de prix de départ")
    previous_close = None
    for ordinal, hour in enumerate(hours, start=1):
        p = prices.get(hour)
        if p is None:  # heure sans exécution : clôture précédente, volume nul
            p = {"open": previous_close, "max": previous_close, "min": previous_close,
                 "close": previous_close, "volume": Decimal(0)}
        previous_close = p["close"]
        yield {"id_price": ordinal, "date": hour_start(hour).strftime("%Y-%m-%d %H:%M:%S"),
               **{field: number(p[field]) for field in ("close", "open", "max", "min", "volume")}}


def write_deltas(changes: HourlyChanges, path: Path) -> None:
    hours = all_hours()
    frame = pd.DataFrame(
        [(wallet, hour, float(delta)) for (wallet, hour), delta in changes.items()],
        columns=["investor_id", "hour", "delta_pos"],
    )
    if not frame["hour"].between(hours[0], hours[-1]).all():
        raise ValueError("Des variations tombent hors de la période")
    frame["date"] = pd.to_datetime(frame.pop("hour") * HOUR_MS, unit="ms")
    frame = frame[["investor_id", "date", "delta_pos"]].sort_values(["investor_id", "date"])
    temporary = path.with_name(path.name + ".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)
    print(f"{path}: {len(frame):,} variations non nulles, "
          f"{frame['investor_id'].nunique()} wallets", flush=True)


def main() -> None:
    prices, changes, taker_changes = read_executions()
    check_daily_prices(prices)
    check_daily_changes(changes)
    hours = all_hours()
    write_csv(PRICES_PATH, PRICE_FIELDS, price_rows(prices))
    print(f"{PRICES_PATH}: {len(hours):,} heures dont {len(hours) - len(prices):,} sans exécution", flush=True)
    write_deltas(changes, DELTAS_PATH)
    write_deltas(taker_changes, TAKER_DELTAS_PATH)


if __name__ == "__main__":
    main()
