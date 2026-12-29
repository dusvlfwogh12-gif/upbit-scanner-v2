
import requests
import pandas as pd
import json
import os
import time
from datetime import datetime, timezone, timedelta

# ============================================================
# UPBIT COMPREHENSIVE COIN SCANNER V6
# 전체 코인 분석 + 등급 변동 추적 + 이력 저장
# ============================================================

KST = timezone(timedelta(hours=9))
NOW = datetime.now(KST)
TODAY_START = NOW.replace(hour=0, minute=0, second=0, microsecond=0)

HISTORY_FILE = "scan_history.json"
BASE_URL = "https://api.upbit.com/v1"

HEADERS = {"Accept": "application/json"}


def get_markets():
    url = f"{BASE_URL}/market/all"
    response = requests.get(
        url, params={"isDetails": "false"},
        headers=HEADERS, timeout=15
    )
    response.raise_for_status()

    markets = response.json()
    return [
        m["market"] for m in markets
        if m["market"].startswith("KRW-")
    ]


def get_candles(market):
    url = f"{BASE_URL}/candles/days"

    params = {
        "market": market,
        "count": 200,
        "to": TODAY_START.astimezone(timezone.utc).isoformat()
    }

    response = requests.get(
        url, params=params, headers=HEADERS, timeout=15
    )
    response.raise_for_status()

    data = response.json()

    if not data:
        return None

    df = pd.DataFrame(data)
    df = df.sort_values("candle_date_time_utc").reset_index(drop=True)

    df["close"] = df["trade_price"].astype(float)
    df["high"] = df["high_price"].astype(float)
    df["low"] = df["low_price"].astype(float)
    df["volume"] = df["candle_acc_trade_volume"].astype(float)
    df["turnover"] = df["candle_acc_trade_price"].astype(float)

    return df


def calculate_indicators(df):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    for period in [5, 10, 15, 20, 25, 60, 120, 200]:
        df[f"MA{period}"] = close.rolling(period).mean()

    # RSI
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1/14, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    df["RSI"] = 100 - (100 / (1 + rs))
    df["RSI"] = df["RSI"].fillna(100)

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    df["MACD"] = ema12 - ema26
    df["SIGNAL"] = df["MACD"].ewm(
        span=9, adjust=False
    ).mean()
    df["HIST"] = df["MACD"] - df["SIGNAL"]

    # OBV
    direction = close.diff().fillna(0)
    obv_change = volume.where(
        direction > 0,
        -volume.where(direction < 0, 0)
    )
    df["OBV"] = obv_change.cumsum()
    df["OBV_MA"] = df["OBV"].rolling(20).mean()

    # ADX / ATR
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = up_move.where(
        (up_move > down_move) & (up_move > 0), 0
    )
    minus_dm = down_move.where(
        (down_move > up_move) & (down_move > 0), 0
    )

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1/14, min_periods=14).mean()
    plus_di = 100 * plus_dm.ewm(
        alpha=1/14, min_periods=14
    ).mean() / atr.replace(0, float("nan"))

    minus_di = 100 * minus_dm.ewm(
        alpha=1/14, min_periods=14
    ).mean() / atr.replace(0, float("nan"))

    dx = 100 * (plus_di - minus_di).abs() / (
        plus_di + minus_di
    ).replace(0, float("nan"))

    df["ADX"] = dx.ewm(
        alpha=1/14, min_periods=14
    ).mean()

    df["ATR"] = atr

    # Bollinger Bands
    df["BB_MID"] = close.rolling(20).mean()
    bb_std = close.rolling(20).std()

    df["BB_UPPER"] = df["BB_MID"] + 2 * bb_std
    df["BB_LOWER"] = df["BB_MID"] - 2 * bb_std

    df["BB_WIDTH"] = (
        (df["BB_UPPER"] - df["BB_LOWER"])
        / df["BB_MID"].replace(0, float("nan"))
    )

    # Volume and turnover
    df["VOL_MA20"] = volume.rolling(20).mean()
    df["VOL_RATIO"] = (
        volume / df["VOL_MA20"].replace(0, float("nan"))
    )

    df["TURNOVER_MA20"] = df["turnover"].rolling(20).mean()

    # Recent high
    df["HIGH20"] = high.shift(1).rolling(20).max()

    return df


def safe_value(value, default=0):
    if pd.isna(value):
        return default
    return float(value)


def format_price(price):
    if price >= 1000:
        return f"{price:,.0f}"
    elif price >= 1:
        return f"{price:,.2f}"
    elif price >= 0.01:
        return f"{price:.4f}"
    else:
        return f"{price:.8f}".rstrip("0").rstrip(".")


def analyze_market(market):
    df = get_candles(market)

    if df is None or len(df) < 60:
        return None

    df = calculate_indicators(df)
    last = df.iloc[-1]
    prev = df.iloc[-2]

    price = safe_value(last["close"])
    rsi = safe_value(last["RSI"], 50)
    macd = safe_value(last["MACD"])
    signal = safe_value(last["SIGNAL"])
    adx = safe_value(last["ADX"])
    atr = safe_value(last["ATR"])
    vol_ratio = safe_value(last["VOL_RATIO"], 0)
    turnover = safe_value(last["TURNOVER_MA20"])
    obv = safe_value(last["OBV"])
    obv_ma = safe_value(last["OBV_MA"])

    score = 0
    reasons = []

    # 1. Trend: 25 points
    ma5 = safe_value(last["MA5"])
    ma10 = safe_value(last["MA10"])
    ma20 = safe_value(last["MA20"])
    ma25 = safe_value(last["MA25"])
    ma60 = safe_value(last["MA60"])
    ma120 = safe_value(last["MA120"])
    ma200 = safe_value(last["MA200"])

    if price > ma20:
        score += 5
        reasons.append("20일선 위")

    if ma5 > ma10 > ma20:
        score += 5
        reasons.append("단기 정배열")

    if ma20 > ma60:
        score += 5
        reasons.append("중기 상승추세")

    if ma60 > ma120:
        score += 5
        reasons.append("중장기 상승추세")

    if ma120 > ma200 and ma200 > 0:
        score += 5
        reasons.append("장기 정배열")

    # 2. Momentum: 20 points
    if 45 <= rsi <= 65:
        score += 10
        reasons.append("RSI 양호")
    elif 35 <= rsi < 45 or 65 < rsi <= 75:
        score += 5

    if macd > signal:
        score += 10
        reasons.append("MACD 상승")

    # 3. Volume / turnover: 15 points
    if vol_ratio >= 3:
        score += 10
        reasons.append("거래량 급증")
    elif vol_ratio >= 2:
        score += 8
    elif vol_ratio >= 1.5:
        score += 6
    elif vol_ratio >= 1.2:
        score += 4

    if turnover >= 1_000_000_000:
        score += 5
        reasons.append("평균 거래대금 10억 이상")
    elif turnover >= 300_000_000:
        score += 3

    # 4. OBV: 10 points
    if obv > obv_ma:
        score += 10
        reasons.append("OBV 상승")

    # 5. ADX: 10 points
    if adx >= 30:
        score += 10
        reasons.append("강한 추세")
    elif adx >= 25:
        score += 8
    elif adx >= 20:
        score += 5

    # 6. Bollinger: 5 points
    bb_upper = safe_value(last["BB_UPPER"])
    bb_width = safe_value(last["BB_WIDTH"])

    if bb_upper > 0 and price > safe_value(last["BB_MID"]) and price < bb_upper:
        score += 3

    if bb_width > 0 and bb_width < 0.12:
        score += 2
        reasons.append("볼린저밴드 수축")

    # 7. Trading pattern: 15 points
    high20 = safe_value(last["HIGH20"])

    breakout = high20 > 0 and price > high20
    if breakout:
        score += 8
        reasons.append("20일 고점 돌파")

    ma20_prev = safe_value(prev["MA20"])
    ma20_rising = ma20 > ma20_prev

    ma20_distance = (
        (price - ma20) / ma20 * 100 if ma20 > 0 else 999
    )

    pullback = (
        price > ma60
        and ma20_rising
        and -2 <= ma20_distance <= 3
        and 40 <= rsi <= 65
    )

    if pullback:
        score += 7
        reasons.append("눌림목 조건")

    score = min(score, 100)

    if score >= 80:
        grade = "A"
    elif score >= 65:
        grade = "B"
    else:
        grade = "C"

    if breakout:
        entry_type = "돌파형"
    elif pullback:
        entry_type = "눌림목형"
    elif rsi >= 75:
        entry_type = "과열주의"
    else:
        entry_type = "일반"

    extension = ma20_distance

    if rsi >= 75 or extension >= 10:
        risk = "높음"
    elif rsi >= 65 or extension >= 5:
        risk = "주의"
    else:
        risk = "보통"

    stop_price = price - (atr * 2) if atr > 0 else 0

    entry = (
        grade in ["A", "B"]
        and pullback
        and macd > signal
        and vol_ratio >= 1.2
        and extension <= 5
    ) or (
        grade in ["A", "B"]
        and breakout
        and macd > signal
        and vol_ratio >= 1.5
        and rsi < 75
    )

    return {
        "market": market,
        "price": price,
        "score": score,
        "grade": grade,
        "rsi": round(rsi, 1),
        "volume_ratio": round(vol_ratio, 2),
        "adx": round(adx, 1),
        "macd": round(macd, 6),
        "signal": round(signal, 6),
        "obv_up": obv > obv_ma,
        "breakout": breakout,
        "pullback": pullback,
        "entry": entry,
        "entry_type": entry_type,
        "risk": risk,
        "stop_price": round(stop_price, 8),
        "turnover_20d": round(turnover),
        "ma200_available": ma200 > 0,
        "reasons": reasons
    }


# ============================================================
# HISTORY / GRADE CHANGE TRACKING
# ============================================================

def load_history():
    if not os.path.exists(HISTORY_FILE):
        return {"last_snapshot": {}, "events": []}

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        data.setdefault("last_snapshot", {})
        data.setdefault("events", [])
        return data

    except (json.JSONDecodeError, OSError):
        return {"last_snapshot": {}, "events": []}


def compare_and_save(results):
    history = load_history()
    previous = history["last_snapshot"]

    current = {}

    for coin in results:
        current[coin["market"]] = {
            "grade": coin["grade"],
            "score": coin["score"],
            "price": coin["price"]
        }

    new_a = []
    dropped_a = []
    grade_changes = []

    for market, data in current.items():
        old = previous.get(market)

        if old is None:
            if data["grade"] == "A":
                new_a.append(market)
            continue

        old_grade = old.get("grade")
        new_grade = data["grade"]

        if old_grade != new_grade:
            grade_changes.append(
                (market, old_grade, new_grade,
                 old.get("score", 0), data["score"])
            )

            if old_grade != "A" and new_grade == "A":
                new_a.append(market)

    for market, old in previous.items():
        if old.get("grade") == "A":
            if market not in current or current[market]["grade"] != "A":
                dropped_a.append(market)

    changed = current != previous

    if changed:
        timestamp = NOW.strftime("%Y-%m-%d %H:%M:%S")

        history["events"].append({
            "time": timestamp,
            "new_a": new_a,
            "dropped_a": dropped_a,
            "grade_changes": [
                {
                    "market": item[0],
                    "from": item[1],
                    "to": item[2],
                    "old_score": item[3],
                    "new_score": item[4]
                }
                for item in grade_changes
            ]
        })

        history["events"] = history["events"][-100:]
        history["last_snapshot"] = current
        history["last_updated"] = timestamp

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    print("\n========== A등급 변동 ==========")

    if not previous:
        print("첫 실행입니다. 다음 실행부터 등급 변동을 비교합니다.")

    if new_a:
        print("\n[신규 A등급 진입]")
        for market in new_a:
            print(f"+ {market}")

    if dropped_a:
        print("\n[A등급 이탈]")
        for market in dropped_a:
            print(f"- {market}")

    if grade_changes:
        print("\n[등급 변경]")
        for market, old, new, old_score, new_score in grade_changes:
            print(
                f"{market}: {old}({old_score}) → "
                f"{new}({new_score})"
            )

    if previous and not new_a and not dropped_a and not grade_changes:
        print("등급 변동 없음")

    if changed:
        print("\n이력 파일 업데이트 완료")
    else:
        print("\n이전 결과와 동일하여 이력 업데이트 생략")


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 65)
    print("UPBIT COMPREHENSIVE COIN SCANNER V6")
    print("실행 시간:", NOW.strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 65)

    markets = get_markets()
    print(f"검색 대상: {len(markets)}")

    results = []
    errors = 0

    for i, market in enumerate(markets, 1):
        try:
            result = analyze_market(market)

            if result:
                results.append(result)
        except Exception as e:
            errors += 1
            print(f"[오류] {market}: {str(e)[:100]}")

        if i % 30 == 0:
            print(f"진행: {i}/{len(markets)}")

        time.sleep(0.08)

    results.sort(key=lambda x: x["score"], reverse=True)

    a_list = [x for x in results if x["grade"] == "A"]
    b_list = [x for x in results if x["grade"] == "B"]
    c_list = [x for x in results if x["grade"] == "C"]

    print("\n" + "=" * 65)
    print("========== A등급 TOP 5 ==========")

    for coin in a_list[:5]:
        print(
            f"{coin['market']:14} "
            f"점수 {coin['score']:3}/100 | "
            f"가격 {format_price(coin['price'])} | "
            f"RSI {coin['rsi']} | "
            f"거래량 {coin['volume_ratio']}배 | "
            f"ADX {coin['adx']} | "
            f"{coin['risk']}"
        )

    print("\n========== B등급 TOP 5 ==========")

    for coin in b_list[:5]:
        print(
            f"{coin['market']:14} "
            f"점수 {coin['score']:3}/100 | "
            f"RSI {coin['rsi']} | "
            f"거래량 {coin['volume_ratio']}배"
        )

    print("\n========== C등급 TOP 5 ==========")

    for coin in c_list[:5]:
        print(
            f"{coin['market']:14} "
            f"점수 {coin['score']:3}/100"
        )

    print("\n========== 진입 조건 후보 TOP 10 ==========")

    entry_list = [x for x in results if x["entry"]]

    for coin in entry_list[:10]:
        print(
            f"{coin['market']:14} "
            f"{coin['grade']}등급 | "
            f"{coin['score']}점 | "
            f"{coin['entry_type']} | "
            f"위험도 {coin['risk']}"
        )

    print("\n========== RSI 과매도 TOP 10 ==========")

    oversold = [x for x in results if x["rsi"] <= 30]
    oversold.sort(key=lambda x: x["rsi"])

    for coin in oversold[:10]:
        print(
            f"{coin['market']:14} "
            f"RSI {coin['rsi']} | "
            f"{coin['grade']}등급 | "
            f"{coin['score']}점"
        )

    print("\n========== 분석 통계 ==========")
    print(f"분석 성공: {len(results)}")
    print(f"오류: {errors}")
    print(f"A등급: {len(a_list)}")
    print(f"B등급: {len(b_list)}")
    print(f"C등급: {len(c_list)}")
    print(f"진입 조건 후보: {len(entry_list)}")
    print(f"RSI 과매도: {len(oversold)}")
    print(
        "MA200 계산 가능:",
        sum(1 for x in results if x["ma200_available"])
    )

    # 마지막에 이력 비교 및 저장
    compare_and_save(results)

    print("\nV6 분석 완료")
    print("=" * 65)


if __name__ == "__main__":
    main()
