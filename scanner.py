import requests
import pandas as pd
import time
from datetime import datetime
from zoneinfo import ZoneInfo

BASE = "https://api.upbit.com/v1"
MA_PERIODS = [5, 10, 15, 20, 25, 60, 120, 200]
TZ = ZoneInfo("Asia/Tokyo")


def get_markets():
    r = requests.get(
        f"{BASE}/market/all",
        params={"isDetails": "false"},
        timeout=20
    )
    r.raise_for_status()
    return [
        x["market"] for x in r.json()
        if x["market"].startswith("KRW-")
    ]


def get_candles(market):
    r = requests.get(
        f"{BASE}/candles/days",
        params={"market": market, "count": 200},
        timeout=20
    )
    r.raise_for_status()

    df = pd.DataFrame(r.json())

    if len(df) < 200:
        return None

    return df.sort_values(
        "candle_date_time_kst"
    ).reset_index(drop=True)


def calculate_rsi(close):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain > 0), 100
    )
    rsi = rsi.mask(
        (avg_gain == 0) & (avg_loss > 0), 0
    )

    return rsi


def scan(market):
    df = get_candles(market)

    if df is None:
        return None

    close = df["trade_price"]
    volume = df["candle_acc_trade_volume"]

    ma = {
        p: close.rolling(p).mean()
        for p in MA_PERIODS
    }

    rsi = calculate_rsi(close)
    price = close.iloc[-1]
    rsi_now = rsi.iloc[-1]

    avg_volume = volume.iloc[-21:-1].mean()

    if pd.isna(avg_volume) or avg_volume <= 0:
        return None

    volume_ratio = volume.iloc[-1] / avg_volume

    ma_values = {
        p: ma[p].iloc[-1]
        for p in MA_PERIODS
    }

    ma_status = {
        p: "위" if price > ma_values[p] else "아래"
        for p in MA_PERIODS
    }

    ma5_rising = ma[5].iloc[-1] > ma[5].iloc[-2]

    grade = None

    if (
        price > ma_values[5] > ma_values[20]
        and volume_ratio >= 2
        and 50 <= rsi_now <= 65
    ):
        grade = "A"
    elif (
        price > ma_values[5]
        and ma5_rising
        and volume_ratio >= 1.5
    ):
        grade = "B"
    elif price > ma_values[5] and volume_ratio >= 1.5:
        grade = "C"

    return {
        "market": market,
        "grade": grade,
        "price": int(price),
        "MA": ma_values,
        "MA_status": ma_status,
        "volume_ratio": round(volume_ratio, 2),
        "RSI": round(rsi_now, 1),
        "oversold": rsi_now <= 30
    }


def main():
    now = datetime.now(TZ)

    print("=" * 55)
    print("UPBIT COIN SCANNER")
    print("Japan time:", now.strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 55)

    results = []
    oversold = []

    markets = get_markets()
    print("검색 대상:", len(markets))

    for market in markets:
        try:
            result = scan(market)

            if result:
                if result["grade"]:
                    results.append(result)

                if result["oversold"]:
                    oversold.append(result)

        except Exception as e:
            print(market, "오류:", e)

        time.sleep(0.12)

    results.sort(
        key=lambda x: (
            {"A": 0, "B": 1, "C": 2}[x["grade"]],
            -x["volume_ratio"]
        )
    )

    print("\n========== MA 조건 검색 ==========")

    for x in results:
        print(
            f'\n{x["grade"]} | {x["market"]} | '
            f'가격 {x["price"]:,} | '
            f'거래량 {x["volume_ratio"]}배 | '
            f'RSI {x["RSI"]}'
        )

        for p in MA_PERIODS:
            print(
                f'MA{p}: {x["MA"][p]:.2f}'
                f'({x["MA_status"][p]})',
                end=" | "
            )
        print()

    print("\n========== RSI 30 이하 ==========")

    for x in sorted(oversold, key=lambda x: x["RSI"]):
        print(
            f'\n{x["market"]} | 가격 {x["price"]:,} | '
            f'RSI {x["RSI"]} | 거래량 {x["volume_ratio"]}배'
        )

        for p in MA_PERIODS:
            print(
                f'MA{p}: {x["MA"][p]:.2f}'
                f'({x["MA_status"][p]})',
                end=" | "
            )
        print()

    print("\n검색 완료!")


if __name__ == "__main__":
    main()
