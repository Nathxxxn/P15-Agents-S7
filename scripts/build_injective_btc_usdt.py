#!/usr/bin/env python3
"""Collecte BTC/USDT PERP du 8 novembre 2021 au 19 mai 2026.

Deux CSV sont produits par année et deux autres pour la période entière.
Les positions sont des variations cumulées depuis le début de chaque année
dans les fichiers annuels, et depuis le 8 novembre 2021 dans le panel continu.
Ce ne sont pas des avoirs absolus.
"""

import argparse
import csv
import heapq
import itertools
import shutil
import sqlite3
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data/clean/injective"
ANNUAL_DIR = CLEAN_DIR / "annuel"
API = "https://sentry.exchange.grpc-web.injective.network/api/exchange/derivative"
MARKET_ID = "0x4ca0f92fc28be0c9761326016b5a1a2177dd6375558365116b5bdda9abc229ce"
MARKET = "BTC/USDT PERP"
PAGE_SIZE = 1000
FIRST_DAY = date(2021, 11, 8)
LAST_DAY = date(2026, 5, 19)
MIN_FREE_BYTES = 750_000_000


def days_between(first, last):
    day = first
    while day <= last:
        yield day
        day += timedelta(days=1)


def request_json(session, path, params=None):
    for attempt in range(6):
        try:
            response = session.get(f"{API}/{path}", params=params, timeout=30)
            if response.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(2 ** attempt, 16))
                continue
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 16))
    raise RuntimeError(f"API indisponible : {path}")


def init_db(conn):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS trades (
            market_id TEXT NOT NULL,
            trade_id TEXT NOT NULL,
            day TEXT NOT NULL,
            executed_at INTEGER NOT NULL,
            wallet_id TEXT NOT NULL,
            subaccount_id TEXT NOT NULL,
            direction TEXT NOT NULL,
            execution_side TEXT NOT NULL,
            price_raw TEXT NOT NULL,
            quantity TEXT NOT NULL,
            PRIMARY KEY (market_id, trade_id)
        );
        CREATE INDEX IF NOT EXISTS trades_day ON trades(day, executed_at, trade_id);
        CREATE TABLE IF NOT EXISTS completed_days (
            market_id TEXT NOT NULL,
            day TEXT NOT NULL,
            records INTEGER NOT NULL,
            PRIMARY KEY (market_id, day)
        );
    """)


def collect_day(conn, session, day):
    day_text = day.isoformat()
    cached = conn.execute(
        "SELECT records FROM completed_days WHERE market_id=? AND day=?",
        (MARKET_ID, day_text),
    ).fetchone()
    if cached is not None:
        print(f"{day_text}: {cached[0]} exécutions (déjà collectées)", flush=True)
        return

    free = shutil.disk_usage(ROOT).free
    if free < MIN_FREE_BYTES:
        raise RuntimeError(
            f"Espace disque insuffisant ({free / 1e9:.2f} Go libres). "
            "La collecte peut être reprise après libération d'espace."
        )

    start = int(datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc).timestamp() * 1000)
    skip = 0
    with conn:
        while True:
            data = request_json(session, "v2/trades", {
                "marketId": MARKET_ID, "startTime": start,
                "endTime": start + 86_400_000 - 1,
                "limit": PAGE_SIZE, "skip": skip,
            })
            batch = data.get("trades")
            if batch is None:
                if "paging" in data:
                    batch = []  # Une page vide peut suivre exactement 1000 exécutions.
                else:
                    raise RuntimeError(f"Réponse API inattendue : {data}")
            for trade in batch:
                stamp = int(trade["executedAt"])
                if not start <= stamp < start + 86_400_000:
                    raise ValueError(f"Exécution hors du {day_text} : {stamp}")
                subaccount_id = trade["subaccountId"].lower()
                if len(subaccount_id) != 66 or not subaccount_id.startswith("0x"):
                    raise ValueError(f"subaccountId invalide : {subaccount_id}")
                delta = trade["positionDelta"]
                direction = delta["tradeDirection"].lower()
                if direction not in ("buy", "sell"):
                    raise ValueError(f"Sens inconnu : {direction}")
                conn.execute("""
                    INSERT INTO trades VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    MARKET_ID, trade["tradeId"], day_text, stamp,
                    subaccount_id[:42], subaccount_id, direction,
                    trade["executionSide"].lower(),
                    delta["executionPrice"], delta["executionQuantity"],
                ))
            skip += len(batch)
            if len(batch) < PAGE_SIZE:
                break
        conn.execute(
            "INSERT INTO completed_days VALUES (?, ?, ?)",
            (MARKET_ID, day_text, skip),
        )
    print(f"{day_text}: {skip} exécutions", flush=True)


def number(value):
    return format(value, "f")


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def export_csvs(conn, first, last, scale, output_dir):
    daily_prices = {}
    daily_changes = defaultdict(lambda: Decimal(0))
    wallets = set()
    records = 0
    cursor = conn.execute("""
        SELECT day, executed_at, wallet_id, direction, execution_side, price_raw, quantity
        FROM trades WHERE market_id=? AND day BETWEEN ? AND ?
        ORDER BY day, executed_at, trade_id
    """, (MARKET_ID, first.isoformat(), last.isoformat()))
    for day, _, wallet, direction, execution_side, raw_price, raw_quantity in cursor:
        price = Decimal(raw_price) / scale
        quantity = Decimal(raw_quantity)
        if price <= 0 or quantity <= 0:
            raise ValueError(f"Prix ou quantité invalide le {day}")
        wallets.add(wallet)
        daily_changes[(wallet, day)] += quantity if direction == "buy" else -quantity
        current = daily_prices.get(day)
        if current is None:
            current = {"open": price, "max": price, "min": price,
                       "close": price, "volume": Decimal(0)}
            daily_prices[day] = current
        current["max"] = max(current["max"], price)
        current["min"] = min(current["min"], price)
        current["close"] = price
        if execution_side == "taker":
            current["volume"] += quantity
        records += 1

    all_days = [day.isoformat() for day in days_between(first, last)]
    completed = conn.execute(
        "SELECT COUNT(*) FROM completed_days WHERE market_id=? AND day BETWEEN ? AND ?",
        (MARKET_ID, first.isoformat(), last.isoformat()),
    ).fetchone()[0]
    if completed != len(all_days):
        raise RuntimeError(f"Collecte incomplète : {completed}/{len(all_days)} jours")
    expected_records = conn.execute(
        "SELECT SUM(records) FROM completed_days WHERE market_id=? AND day BETWEEN ? AND ?",
        (MARKET_ID, first.isoformat(), last.isoformat()),
    ).fetchone()[0]
    if records != expected_records:
        raise RuntimeError(f"Nombre d'exécutions incohérent : {records} != {expected_records}")
    suffix = str(first.year)

    prices_path = output_dir / f"BTC_Prices_{suffix}.csv"
    investors_path = output_dir / f"BTC_Investors_{suffix}.csv"
    price_rows = []
    for i, day in enumerate(all_days, start=1):
        p = daily_prices.get(day)
        price_rows.append({
            "id_price": i, "date": day,
            "close": number(p["close"]) if p else "",
            "open": number(p["open"]) if p else "",
            "max": number(p["max"]) if p else "",
            "min": number(p["min"]) if p else "",
            "volume": number(p["volume"]) if p else "0",
        })
    write_csv(prices_path, ["id_price", "date", "close", "open", "max", "min", "volume"], price_rows)

    def investor_rows():
        for wallet in sorted(wallets):
            position = Decimal(0)  # Variation cumulée depuis le premier jour, pas position absolue.
            for day in all_days:
                position += daily_changes[(wallet, day)]
                yield {"investor_id": wallet, "date": day, "position": number(position)}

    write_csv(investors_path, ["investor_id", "date", "position"], investor_rows())
    print(f"{prices_path}: {len(all_days)} jours", flush=True)
    print(f"{investors_path}: {len(wallets)} wallets × {len(all_days)} jours", flush=True)
    print(f"{records} exécutions utilisées ; positions relatives au premier jour.", flush=True)


def annual_wallet_groups(year):
    path = ANNUAL_DIR / f"BTC_Investors_{year}.csv"
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        for wallet, rows in itertools.groupby(reader, lambda row: row["investor_id"]):
            yield wallet, year, list(rows)


def export_combined():
    """Assemble les CSV annuels sans charger le panel complet en mémoire."""
    years = range(FIRST_DAY.year, LAST_DAY.year + 1)
    price_path = CLEAN_DIR / "BTC_Prices_2021_2026.csv"
    investor_path = CLEAN_DIR / "BTC_Investors_2021_2026.csv"
    price_fields = ["id_price", "date", "close", "open", "max", "min", "volume"]
    investor_fields = ["investor_id", "date", "position"]
    all_days = {
        year: [day.isoformat() for day in days_between(
            max(FIRST_DAY, date(year, 1, 1)), min(LAST_DAY, date(year, 12, 31))
        )]
        for year in years
    }

    def price_rows():
        ordinal = 0
        for year in years:
            with (ANNUAL_DIR / f"BTC_Prices_{year}.csv").open(newline="", encoding="utf-8") as source:
                rows = csv.DictReader(source)
                if rows.fieldnames != price_fields:
                    raise ValueError(f"Colonnes de prix inattendues pour {year}")
                for expected_day in all_days[year]:
                    row = next(rows, None)
                    if row is None or row["date"] != expected_day:
                        raise ValueError(f"Jour de prix manquant ou désordonné : {expected_day}")
                    ordinal += 1
                    row["id_price"] = ordinal
                    yield row
                if next(rows, None) is not None:
                    raise ValueError(f"Jours de prix supplémentaires pour {year}")

    write_csv(price_path, price_fields, price_rows())

    def investor_rows():
        nonlocal wallet_count
        streams = [annual_wallet_groups(year) for year in years]
        merged = heapq.merge(*streams)
        for wallet, groups in itertools.groupby(merged, lambda item: item[0]):
            wallet_count += 1
            annual = {year: rows for _, year, rows in groups}
            offset = Decimal(0)
            for year in years:
                rows = annual.get(year)
                if rows is None:
                    for day in all_days[year]:
                        yield {"investor_id": wallet, "date": day, "position": number(offset)}
                    continue
                if len(rows) != len(all_days[year]):
                    raise ValueError(f"Panel incomplet pour {wallet} en {year}")
                for row, day in zip(rows, all_days[year]):
                    if row["date"] != day:
                        raise ValueError(f"Jour inattendu pour {wallet} : {row['date']}")
                    yield {
                        "investor_id": wallet, "date": day,
                        "position": number(offset + Decimal(row["position"])),
                    }
                offset += Decimal(rows[-1]["position"])

    wallet_count = 0
    write_csv(investor_path, investor_fields, investor_rows())
    print(f"{price_path}: {sum(map(len, all_days.values()))} jours", flush=True)
    print(f"{investor_path}: {wallet_count} wallets, positions cumulées sur toute la période", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--years", nargs="+", type=int, choices=range(2021, 2027),
        default=list(range(2021, 2027)), metavar="YEAR",
        help="Années à collecter (2021 à 2026 ; toutes par défaut).",
    )
    parser.add_argument(
        "--combine-only", action="store_true",
        help="Reconstitue seulement les deux CSV continus à partir des CSV annuels.",
    )
    args = parser.parse_args()
    if args.combine_only:
        export_combined()
        return
    with requests.Session() as session:
        market = request_json(session, f"v1/markets/{MARKET_ID}")["market"]
        if market["ticker"] != MARKET:
            raise ValueError(f"Marché inattendu : {market['ticker']}")
        scale = Decimal(10) ** int(market["oracleScaleFactor"])
        for year in sorted(set(args.years)):
            first = max(FIRST_DAY, date(year, 1, 1))
            last = min(LAST_DAY, date(year, 12, 31))
            db_path = ROOT / f"data/raw/injective/BTC_USDT_PERP_{year}.sqlite"
            db_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"\n{year} : {first} au {last}", flush=True)
            with sqlite3.connect(db_path) as conn:
                init_db(conn)
                for day in days_between(first, last):
                    collect_day(conn, session, day)
                export_csvs(conn, first, last, scale, ANNUAL_DIR)
    if set(args.years) == set(range(FIRST_DAY.year, LAST_DAY.year + 1)):
        export_combined()


if __name__ == "__main__":
    main()
