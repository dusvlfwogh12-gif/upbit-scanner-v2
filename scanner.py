
import requests
import pandas as pd
import time
from datetime import datetime
from zoneinfo import ZoneInfo

# ==========================================
# UPBIT COMPREHENSIVE COIN SCANNER V2
# ==========================================

BASE = "https://api.upbit.com/v1"
TZ = ZoneInfo("Asia/Seoul")

MA_PERIODS = [5, 10, 15, 20, 25, 60, 120, 200]
TOP_N = 5

session = requests.Session()


def api_get(url, params):
    for attempt in range(4):
        try:
            r = session.get(url, params=params, timeout=20)

            if r.status_code == 429:
                time.sleep(2 + attempt * 2)
                continue

            r.raise_for_status()
            return r.json()

        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2)

    return []


def get_markets():
    data = api_get(
        f"{BASE}/market/all",
        {"isDetails": "false"}
    )

    return [
        x["market"] for x in data
        if x["market"].startswith("KRW-")
    ]


def get_candles(market):
    data = api_get(
        f"{BASE}/candles/days",
        {"market": market, "count": 200}
    )

    df = pd.DataFrame(data)

    if len(df) < 200:
        return None

    return df.sort_values(
        "candle_date_time_kst"
    ).reset_index(drop=True)


def calculate_rsi(close, period=14):
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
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


def calculate_adx(high, low, close, period=14):
    up = high.diff()
    down = -low.diff()

    plus_dm = up.where(
        (up > down) & (up > 0), 0
    )

    minus_dm = down.where(
        (down > up) & (down > 0), 0
    )

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)

    atr = tr.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    plus_di = 100 * plus_dm.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean() / atr

    minus_di = 100 * minus_dm.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean() / atr

    dx = (
        100 * (plus_di - minus_di).abs()
        / (plus_di + minus_di).replace(0, float("nan"))
    )

    adx = dx.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    return adx, plus_di, minus_di


def calculate_obv(close, volume):
    direction = close.diff().apply(
        lambda x: 1 if x > 0 else (-1 if x < 0 else 0)
    )

    return (direction * volume).cumsum()


def analyze(market):
    df = get_candles(market)

    if df is None:
        return None

    close = df["trade_price"].astype(float)
    high = df["high_price"].astype(float)
    low = df["low_price"].astype(float)
    volume = df["candle_acc_trade_volume"].astype(float)

    price = close.iloc[-1]

    # 이동평균선
    ma = {
        p: close.rolling(p).mean()
        for p in MA_PERIODS
    }

    # RSI
    rsi = calculate_rsi(close)
    rsi_now = rsi.iloc[-1]

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    histogram = macd - signal

    # 거래량: 이전 20일 평균 대비
    avg_volume = volume.iloc[-21:-1].mean()

    if pd.isna(avg_volume) or avg_volume <= 0:
        return None

    volume_ratio = volume.iloc[-1] / avg_volume

    # OBV
    obv = calculate_obv(close, volume)

    # ADX
    adx, plus_di, minus_di = calculate_adx(
        high, low, close
    )

    adx_now = adx.iloc[-1]
    plus_now = plus_di.iloc[-1]
    minus_now = minus_di.iloc[-1]

    if pd.isna(rsi_now) or pd.isna(adx_now):
        return None

    # 볼린저 밴드
    middle = close.rolling(20).mean()
    std = close.rolling(20).std()

    upper = middle + 2 * std
    lower = middle - 2 * std

    band_width = (
        (upper - lower) /
        middle.replace(0, float("nan"))
    )

    width_avg = band_width.iloc[-20:-1].mean()

    # 20일 고점: 현재 봉 제외
    previous_high = high.iloc[-21:-1].max()
    breakout = price > previous_high

    # ======================================
    # 종합 점수: 100점
    # ======================================

    score = 0
    details = {}

    # 1. 이동평균선: 20점
    ma_score = sum(
        2 for p in MA_PERIODS
        if price > ma[p].iloc[-1]
    )

    if (
        ma[5].iloc[-1] > ma[20].iloc[-1]
        and ma[20].iloc[-1] > ma[60].iloc[-1]
    ):
        ma_score += 2

    if ma[5].iloc[-1] > ma[5].iloc[-2]:
        ma_score += 1

    if ma[20].iloc[-1] > ma[20].iloc[-2]:
        ma_score += 1

    ma_score = min(ma_score, 20)
    score += ma_score
    details["MA"] = ma_score

    # 2. MACD: 15점
    macd_score = 0

    if macd.iloc[-1] > signal.iloc[-1]:
        macd_score += 7

    if histogram.iloc[-1] > histogram.iloc[-2]:
        macd_score += 4

    if macd.iloc[-1] > 0:
        macd_score += 4

    score += macd_score
    details["MACD"] = macd_score

    # 3. RSI: 10점
    if 50 <= rsi_now <= 65:
        rsi_score = 10
    elif 45 <= rsi_now < 50 or 65 < rsi_now <= 70:
        rsi_score = 7
    elif 40 <= rsi_now < 45 or 70 < rsi_now <= 75:
        rsi_score = 4
    else:
        rsi_score = 0

    score += rsi_score
    details["RSI"] = rsi_score

    # 4. 거래량: 15점
    if volume_ratio >= 3:
        volume_score = 15
    elif volume_ratio >= 2:
        volume_score = 12
    elif volume_ratio >= 1.5:
        volume_score = 9
    elif volume_ratio >= 1.2:
        volume_score = 5
    else:
        volume_score = 0

    score += volume_score
    details["거래량"] = volume_score

    # 5. OBV: 10점
    obv_score = 0

    if obv.iloc[-1] > obv.iloc[-6]:
        obv_score += 5

    if obv.iloc[-1] > obv.iloc[-21:-1].mean():
        obv_score += 5

    score += obv_score
    details["OBV"] = obv_score

    # 6. ADX: 10점
    adx_score = 0

    if adx_now >= 25:
        adx_score += 6
    elif adx_now >= 20:
        adx_score += 3

    if plus_now > minus_now:
        adx_score += 4

    score += adx_score
    details["ADX"] = adx_score

    # 7. 볼린저 밴드: 10점
    bb_score = 0

    if (
        pd.notna(width_avg)
        and band_width.iloc[-1] < width_avg * 0.8
    ):
        bb_score += 5

    if price > upper.iloc[-1]:
        bb_score += 5

    score += bb_score
    details["BB"] = bb_score

    # 8. 20일 고점 돌파: 10점
    breakout_score = 10 if breakout else 0

    score += breakout_score
    details["돌파"] = breakout_score

    # 등급
    if score >= 80:
        grade = "A"
    elif score >= 70:
        grade = "B"
    elif score >= 60:
        grade = "C"
    else:
        grade = None

    # ======================================
    # 매수 타이밍 참고 분류
    # ======================================

    ma5 = ma[5].iloc[-1]
    ma20 = ma[20].iloc[-1]

    extension = (price / ma5 - 1) * 100

    if rsi_now >= 70 or extension >= 8:
        entry = "추격 주의"

    elif (
        grade in ["A", "B"]
        and price > ma20
        and macd.iloc[-1] > signal.iloc[-1]
        and volume_ratio >= 1.2
        and 40 <= rsi_now < 70
        and extension <= 5
    ):
        entry = "진입 후보"

    else:
        entry = "관찰"

    return {
        "market": market,
        "price": int(price),
        "score": score,
        "grade": grade,
        "entry": entry,
        "rsi": round(float(rsi_now), 1),
        "adx": round(float(adx_now), 1),
        "volume": round(float(volume_ratio), 2),
        "extension": round(float(extension), 1),
        "breakout": breakout,
        "ma": ma,
        "details": details,
        "oversold": rsi_now <= 30
    }


def main():
    now = datetime.now(TZ)

    print("=" * 60)
    print("UPBIT COMPREHENSIVE COIN SCANNER V2")
    print("실행 시간:", now.strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 60)

    markets = get_markets()

    print("검색 대상:", len(markets))

    results = []
    oversold = []
    errors = 0

    for i, market in enumerate(markets, 1):
        try:
            result = analyze(market)

            if result:
                if result["grade"]:
                    results.append(result)

                if result["oversold"]:
                    oversold.append(result)

        except Exception as e:
            errors += 1
            print(market, "오류:", str(e))

        time.sleep(0.15)

        if i % 20 == 0:
            print(f"진행 상황: {i}/{len(markets)}")

    results.sort(
        key=lambda x: (-x["score"], -x["volume"])
    )

    # 등급별 상위 5개
    for grade in ["A", "B", "C"]:
        print(f"\n========== {grade}등급 ==========")

        selected = [
            x for x in results
            if x["grade"] == grade
        ][:TOP_N]

        if not selected:
            print("조건에 맞는 종목 없음")
            continue

        for x in selected:
            print(
                f'\n{x["market"]} | {x["score"]}점 | '
                f'{x["entry"]} | 가격 {x["price"]:,}원'
            )

            print(
                f'RSI {x["rsi"]} | ADX {x["adx"]} | '
                f'거래량 {x["volume"]}배 | '
                f'MA5 대비 {x["extension"]}% | '
                f'20일 고점 돌파: {x["breakout"]}'
            )

            print(
                "세부 점수:",
                " / ".join(
                    f"{k} {v}"
                    for k, v in x["details"].items()
                )
            )

    # 과매도 별도 표시
    print("\n========== RSI 30 이하 과매도 ==========")

    for x in sorted(
        oversold, key=lambda x: x["rsi"]
    )[:10]:

        print(
            f'{x["market"]} | RSI {x["rsi"]} | '
            f'가격 {x["price"]:,}원 | '
            f'거래량 {x["volume"]}배'
        )

    print("\n========== 검색 요약 ==========")
    print("전체 검색:", len(markets))
    print("등급 부여:", len(results))
    print("A등급:", sum(x["grade"] == "A" for x in results))
    print("B등급:", sum(x["grade"] == "B" for x in results))
    print("C등급:", sum(x["grade"] == "C" for x in results))
    print("오류:", errors)

    print("\n검색 완료!")


if __name__ == "__main__":
    main()
