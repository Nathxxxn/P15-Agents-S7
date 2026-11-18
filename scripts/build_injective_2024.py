#!/usr/bin/env python3
"""Collecte BTC/USDT PERP Injective et exporte deux tables journalières façon TEF."""

import csv
import sqlite3
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
API = "https://sentry.exchange.grpc-web.injective.network/api/exchange/derivative"
MARKET_ID = "0x4ca0f92fc28be0c9761326016b5a1a2177dd6375558365116b5bdda9abc229ce"
MARKET = "BTC/USDT PERP"
PAGE_SIZE = 1000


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


def main():
    first, last = date(2024, 1, 1), date(2024, 12, 31)

    db_path = ROOT / "data/raw/injective/BTC_USDT_PERP_2024.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        market = request_json(session, f"v1/markets/{MARKET_ID}")["market"]
        if market["ticker"] != MARKET:
            raise ValueError(f"Marché inattendu : {market['ticker']}")
        scale = Decimal(10) ** int(market["oracleScaleFactor"])
        with sqlite3.connect(db_path) as conn:
            init_db(conn)
            for day in days_between(first, last):
                collect_day(conn, session, day)
            export_csvs(conn, first, last, scale, ROOT)


if __name__ == "__main__":
    main()
