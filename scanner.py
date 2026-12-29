
import requests
import pandas as pd
import time
from datetime import datetime
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Seoul")
BASE_URL = "https://api.upbit.com/v1"


# 업비트 KRW 마켓 전체 조회
def get_markets():
    r = requests.get(
        f"{BASE_URL}/market/all",
        timeout=15
    )
    r.raise_for_status()

    return [
        x["market"]
        for x in r.json()
        if x["market"].startswith("KRW-")
    ]


# 일봉 데이터 조회 및 오늘 진행 중인 일봉 제외
def get_candles(market):
    r = requests.get(
        f"{BASE_URL}/candles/days",
        params={
            "market": market,
            "count": 200
        },
        timeout=15
    )
    r.raise_for_status()

    data = r.json()

    if not data:
        return None

    df = pd.DataFrame(data)

    df = df.sort_values(
        "candle_date_time_kst"
    ).reset_index(drop=True)

    # 한국 시간 기준 오늘 날짜
    today = datetime.now(TZ).strftime("%Y-%m-%d")

    # 오늘 진행 중인 일봉 제외
    df = df[
        df["candle_date_time_kst"].str[:10] < today
    ].copy()

    df = df.reset_index(drop=True)

    # 기본 지표 계산을 위한 최소 데이터
    if len(df) < 120:
        return None

    return df


# RSI 계산
def calculate_rsi(series, period=14):
    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(
        0,
        float("nan")
    )

    return 100 - (100 / (1 + rs))


# ADX 계산
def calculate_adx(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    up = high.diff()
    down = -low.diff()

    plus_dm = up.where(
        (up > down) & (up > 0),
        0
    )

    minus_dm = down.where(
        (down > up) & (down > 0),
        0
    )

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)

    atr = tr.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    plus_di = (
        100 * plus_dm.ewm(
            alpha=1 / period,
            adjust=False
        ).mean() / atr
    )

    minus_di = (
        100 * minus_dm.ewm(
            alpha=1 / period,
            adjust=False
        ).mean() / atr
    )

    dx = (
        100 * (plus_di - minus_di).abs()
        / (plus_di + minus_di).replace(
            0,
            float("nan")
        )
    )

    adx = dx.ewm(
        alpha=1 / period,
        adjust=False
    ).mean()

    return adx, plus_di, minus_di


# 종목별 종합 분석
def analyze(market, df):

    close = df["trade_price"].astype(float)
    high = df["high_price"].astype(float)
    low = df["low_price"].astype(float)
    volume = df["candle_acc_trade_volume"].astype(float)

    price = float(close.iloc[-1])

    if price <= 0:
        return None

    # 이동평균선
    ma = {
        n: close.rolling(n).mean()
        for n in [5, 10, 15, 20, 25, 60, 120, 200]
    }

    # RSI
    rsi = calculate_rsi(close)

    # MACD
    ema12 = close.ewm(
        span=12,
        adjust=False
    ).mean()

    ema26 = close.ewm(
        span=26,
        adjust=False
    ).mean()

    macd = ema12 - ema26

    signal = macd.ewm(
        span=9,
        adjust=False
    ).mean()

    hist = macd - signal

    # OBV
    direction = close.diff().apply(
        lambda x: 1 if x > 0 else (
            -1 if x < 0 else 0
        )
    )

    obv = (
        volume * direction
    ).cumsum()

    # ADX
    adx, plus_di, minus_di = calculate_adx(
        df.rename(
            columns={
                "high_price": "high",
                "low_price": "low",
                "trade_price": "close"
            }
        )
    )

    # 볼린저밴드
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()

    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std

    bb_width = (
        (bb_upper - bb_lower) / bb_mid
    )

    # 현재 지표값
    current_rsi = float(rsi.iloc[-1])
    current_macd = float(macd.iloc[-1])
    current_signal = float(signal.iloc[-1])
    current_adx = float(adx.iloc[-1])

    current_plus = float(plus_di.iloc[-1])
    current_minus = float(minus_di.iloc[-1])

    # 거래량: 직전 20일 평균과 비교
    volume_avg = float(
        volume.iloc[-21:-1].mean()
    )

    volume_ratio = (
        float(volume.iloc[-1] / volume_avg)
        if volume_avg > 0 else 0
    )

    score = 0

    # --------------------------------
    # 1. 이동평균선: 최대 20점
    # --------------------------------
    ma_score = sum(
        2
        for n in ma
        if pd.notna(ma[n].iloc[-1])
        and price > ma[n].iloc[-1]
    )

    if (
        pd.notna(ma[20].iloc[-1])
        and pd.notna(ma[60].iloc[-1])
        and price > ma[20].iloc[-1] > ma[60].iloc[-1]
    ):
        ma_score += 2

    if ma[5].iloc[-1] > ma[5].iloc[-2]:
        ma_score += 1

    if ma[20].iloc[-1] > ma[20].iloc[-2]:
        ma_score += 1

    score += min(ma_score, 20)

    # --------------------------------
    # 2. MACD: 최대 15점
    # --------------------------------
    macd_score = 0

    if current_macd > current_signal:
        macd_score += 7

    if hist.iloc[-1] > hist.iloc[-2]:
        macd_score += 4

    if current_macd > 0:
        macd_score += 4

    score += macd_score

    # --------------------------------
    # 3. RSI: 최대 10점
    # --------------------------------
    if 50 <= current_rsi <= 65:
        score += 10

    elif 45 <= current_rsi < 50 or 65 < current_rsi <= 70:
        score += 7

    elif 40 <= current_rsi < 45 or 70 < current_rsi <= 75:
        score += 4

    # --------------------------------
    # 4. 거래량: 최대 15점
    # --------------------------------
    if volume_ratio >= 3:
        score += 15

    elif volume_ratio >= 2:
        score += 12

    elif volume_ratio >= 1.5:
        score += 9

    elif volume_ratio >= 1.2:
        score += 5

    # --------------------------------
    # 5. OBV: 최대 10점
    # --------------------------------
    obv_up = obv.iloc[-1] > obv.iloc[-6]

    if obv_up:
        score += 5

    if obv.iloc[-1] > obv.iloc[-21:-1].mean():
        score += 5

    # --------------------------------
    # 6. ADX: 최대 10점
    # --------------------------------
    if current_adx >= 25:
        score += 6

    elif current_adx >= 20:
        score += 3

    if current_plus > current_minus:
        score += 4

    # --------------------------------
    # 7. 볼린저밴드: 최대 10점
    # --------------------------------
    if (
        bb_width.iloc[-1]
        < bb_width.iloc[-21:-1].mean() * 0.8
    ):
        score += 5

    if price > bb_upper.iloc[-1]:
        score += 5

    # --------------------------------
    # 8. 20일 고점 돌파: 최대 10점
    # --------------------------------
    previous_high = high.iloc[-21:-1].max()

    breakout = price > previous_high

    if breakout:
        score += 10

    # 최종 점수
    score = min(score, 100)

    # 등급
    grade = (
        "A" if score >= 80 else
        "B" if score >= 70 else
        "C" if score >= 60 else
        "-"
    )

    # MA5 대비 이격도
    ma5 = ma[5].iloc[-1]

    extension = (
        (price / ma5 - 1) * 100
        if ma5 > 0 else 0
    )

    # 진입 상태
    if current_rsi >= 70 or extension >= 8:
        entry = "추격 주의"

    elif (
        grade in ["A", "B"]
        and price > ma[20].iloc[-1]
        and current_macd > current_signal
        and volume_ratio >= 1.2
        and 40 <= current_rsi < 70
        and extension <= 5
    ):
        entry = "진입 후보"

    else:
        entry = "관찰"

    return {
        "market": market,
        "price": price,
        "score": score,
        "grade": grade,
        "entry": entry,
        "rsi": current_rsi,
        "volume_ratio": volume_ratio,
        "macd": current_macd,
        "signal": current_signal,
        "adx": current_adx,
        "obv_up": obv_up,
        "breakout": breakout,
        "ma20": float(ma[20].iloc[-1]),
        "ma60": float(ma[60].iloc[-1])
    }


# 전체 스캐너 실행
def main():

    now = datetime.now(TZ)

    print("=" * 60)
    print("UPBIT COMPREHENSIVE COIN SCANNER V3")
    print("실행 시간:", now.strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 60)

    markets = get_markets()

    print("검색 대상:", len(markets))

    results = []
    oversold = []
    errors = 0

    for i, market in enumerate(markets, 1):

        try:
            df = get_candles(market)

            if df is not None:
                result = analyze(market, df)

                if result:
                    results.append(result)

                    if result["rsi"] <= 30:
                        oversold.append(result)

        except Exception as e:
            errors += 1
            print(f"오류 {market}: {e}")

        if i % 30 == 0:
            print(f"진행: {i}/{len(markets)}")

        time.sleep(0.15)

    # 등급별 TOP 5
    print("\n========== 종합 등급 결과 ==========")

    for grade in ["A", "B", "C"]:

        group = sorted(
            [
                x for x in results
                if x["grade"] == grade
            ],
            key=lambda x: (
                x["score"],
                x["volume_ratio"]
            ),
            reverse=True
        )[:5]

        print(f"\n--- {grade} 등급 TOP {len(group)} ---")

        for x in group:

            print(
                f'{x["grade"]} | {x["market"]} | '
                f'점수 {x["score"]}/100 | '
                f'가격 {x["price"]:,.0f} | '
                f'RSI {x["rsi"]:.1f} | '
                f'거래량 {x["volume_ratio"]:.2f}배 | '
                f'ADX {x["adx"]:.1f} | '
                f'{x["entry"]}'
            )

            print(
                f'  MACD {x["macd"]:.4f} / '
                f'Signal {x["signal"]:.4f} | '
                f'OBV 상승 {"예" if x["obv_up"] else "아니오"} | '
                f'20일 고점 돌파 {"예" if x["breakout"] else "아니오"}'
            )

    # 과매도 종목
    print("\n========== RSI 30 이하 과매도 ==========")

    for x in sorted(
        oversold,
        key=lambda x: x["rsi"]
    )[:10]:

        print(
            f'{x["market"]} | '
            f'가격 {x["price"]:,.0f} | '
            f'RSI {x["rsi"]:.1f} | '
            f'거래량 {x["volume_ratio"]:.2f}배'
        )

    print("\n검색 완료!")
    print("분석 성공:", len(results))
    print("오류:", errors)


if __name__ == "__main__":
    main()
