import requests
import pandas as pd
import time
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Seoul")
BASE_URL = "https://api.upbit.com/v1"

# ==============================
# 기본 설정
# ==============================

REQUEST_DELAY = 0.15
MIN_CANDLES = 60
TOP_COUNT = 5
CANDIDATE_COUNT = 10
HISTORY_FILE = "scan_history.json"


# ==============================
# 업비트 마켓 조회
# ==============================

def get_markets():
    r = requests.get(f"{BASE_URL}/market/all", timeout=15)
    r.raise_for_status()
    return [
        x["market"]
        for x in r.json()
        if x["market"].startswith("KRW-")
    ]


# ==============================
# 완성된 일봉 조회
# ==============================

def get_candles(market):
    today_start = datetime.now(TZ).replace(
        hour=0, minute=0, second=0, microsecond=0
    )

    r = requests.get(
        f"{BASE_URL}/candles/days",
        params={
            "market": market,
            "count": 200,
            "to": today_start.isoformat()
        },
        timeout=15
    )
    r.raise_for_status()

    data = r.json()
    if not data:
        return None

    df = pd.DataFrame(data)
    df = df.sort_values("candle_date_time_kst").reset_index(drop=True)

    if len(df) < MIN_CANDLES:
        return None

    return df


# ==============================
# RSI
# ==============================

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    return 100 - (100 / (1 + rs))


# ==============================
# ADX
# ==============================

def calculate_adx(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    up = high.diff()
    down = -low.diff()

    plus_dm = up.where((up > down) & (up > 0), 0)
    minus_dm = down.where((down > up) & (down > 0), 0)

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1 / period, adjust=False).mean()

    plus_di = (
        100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr
    )
    minus_di = (
        100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr
    )

    dx = (
        100 * (plus_di - minus_di).abs()
        / (plus_di + minus_di).replace(0, float("nan"))
    )

    adx = dx.ewm(alpha=1 / period, adjust=False).mean()
    return adx, plus_di, minus_di, atr


# ==============================
# 가격 표시
# ==============================

def format_price(price):
    if price >= 1000:
        return f"{price:,.0f}"
    elif price >= 1:
        return f"{price:,.2f}"
    elif price >= 0.01:
        return f"{price:.4f}"
    else:
        return f"{price:.8f}"


# ==============================
# 종합 분석 - V5 점수 계산식 유지
# ==============================

def analyze(market, df):
    close = df["trade_price"].astype(float)
    high = df["high_price"].astype(float)
    low = df["low_price"].astype(float)
    volume = df["candle_acc_trade_volume"].astype(float)
    turnover = df["candle_acc_trade_price"].astype(float)

    price = float(close.iloc[-1])
    if price <= 0:
        return None

    # 1. 이동평균선
    periods = [5, 10, 15, 20, 25, 60, 120, 200]
    ma = {n: close.rolling(n).mean() for n in periods}
    ma200_available = pd.notna(ma[200].iloc[-1])

    # 2. RSI
    rsi = calculate_rsi(close)
    current_rsi = float(rsi.iloc[-1])

    # 3. MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal

    current_macd = float(macd.iloc[-1])
    current_signal = float(signal.iloc[-1])

    # 4. OBV
    direction = close.diff().apply(
        lambda x: 1 if x > 0 else (-1 if x < 0 else 0)
    )
    obv = (volume * direction).cumsum()
    obv_up = obv.iloc[-1] > obv.iloc[-6]

    # 5. ADX / ATR
    renamed = df.rename(columns={
        "high_price": "high",
        "low_price": "low",
        "trade_price": "close"
    })
    adx, plus_di, minus_di, atr = calculate_adx(renamed)

    current_adx = float(adx.iloc[-1])
    current_plus = float(plus_di.iloc[-1])
    current_minus = float(minus_di.iloc[-1])
    current_atr = float(atr.iloc[-1])

    # 6. 볼린저밴드
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std
    bb_width = (bb_upper - bb_lower) / bb_mid

    bb_squeeze = (
        bb_width.iloc[-1]
        < bb_width.iloc[-21:-1].mean() * 0.8
    )
    bb_breakout = price > bb_upper.iloc[-1]

    # 7. 거래량 / 거래대금
    volume_avg = float(volume.iloc[-21:-1].mean())
    volume_ratio = (
        float(volume.iloc[-1] / volume_avg)
        if volume_avg > 0 else 0
    )
    avg_turnover = float(turnover.iloc[-20:].mean())

    # 8. 추세 방향
    ma5 = ma[5].iloc[-1]
    ma20 = ma[20].iloc[-1]
    ma60 = ma[60].iloc[-1]
    ma120 = ma[120].iloc[-1]
    ma200 = ma[200].iloc[-1]

    ma20_rising = ma[20].iloc[-1] > ma[20].iloc[-2]
    ma60_rising = ma[60].iloc[-1] > ma[60].iloc[-2]

    full_alignment = (
        ma200_available and ma5 > ma20 > ma60 > ma120 > ma200
    )
    partial_alignment = ma5 > ma20 > ma60

    extension = (price / ma5 - 1) * 100 if ma5 > 0 else 0
    ma20_distance = (price / ma20 - 1) * 100 if ma20 > 0 else 0

    # 9. 신고가 / 눌림목
    previous_high = high.iloc[-21:-1].max()
    breakout = price > previous_high

    pullback = (
        price > ma60
        and ma20_rising
        and -2 <= ma20_distance <= 3
        and 40 <= current_rsi <= 65
    )

    # 10. V5 종합 점수 (최대 100점)
    score = 0

    # A. 추세: 25점
    if price > ma20:
        score += 4
    if price > ma60:
        score += 3
    if price > ma120:
        score += 2
    if ma200_available and price > ma200:
        score += 2
    if ma5 > ma20:
        score += 4
    if ma20 > ma60:
        score += 4
    if ma60 > ma120:
        score += 2
    if ma20_rising:
        score += 2
    if ma60_rising:
        score += 2

    # B. 모멘텀: 20점
    if current_macd > current_signal:
        score += 7
    if hist.iloc[-1] > hist.iloc[-2]:
        score += 4
    if current_macd > 0:
        score += 3
    if 45 <= current_rsi <= 65:
        score += 6
    elif 40 <= current_rsi < 45 or 65 < current_rsi <= 70:
        score += 3

    # C. 거래량 + 거래대금: 15점
    if volume_ratio >= 3:
        score += 7
    elif volume_ratio >= 2:
        score += 5
    elif volume_ratio >= 1.5:
        score += 3
    elif volume_ratio >= 1.2:
        score += 2

    if avg_turnover >= 5_000_000_000:
        score += 8
    elif avg_turnover >= 1_000_000_000:
        score += 7
    elif avg_turnover >= 500_000_000:
        score += 6
    elif avg_turnover >= 100_000_000:
        score += 4
    elif avg_turnover >= 30_000_000:
        score += 2

    # D. OBV: 10점
    if obv_up:
        score += 5
    if obv.iloc[-1] > obv.iloc[-21:-1].mean():
        score += 5

    # E. ADX: 10점
    if current_adx >= 25:
        score += 6
    elif current_adx >= 20:
        score += 3
    if current_plus > current_minus:
        score += 4

    # F. 볼린저밴드: 5점
    if bb_squeeze:
        score += 2
    if bb_breakout:
        score += 3

    # G. 매매 패턴: 15점
    if breakout:
        score += 10
    elif pullback:
        score += 8
    if partial_alignment and -2 <= ma20_distance <= 3:
        score += 5

    score = min(score, 100)

    # 11. 등급
    grade = (
        "A" if score >= 80 else
        "B" if score >= 70 else
        "C" if score >= 60 else
        "-"
    )

    # 12. 진입 유형
    if current_rsi >= 70 or extension >= 8:
        entry = "추격 주의"
        setup = "과열"
    elif (
        grade in ["A", "B"]
        and breakout
        and current_macd > current_signal
        and volume_ratio >= 1.2
        and current_rsi < 70
    ):
        entry = "진입 후보"
        setup = "돌파형"
    elif (
        grade in ["A", "B"]
        and pullback
        and current_macd > current_signal
        and volume_ratio >= 1.2
        and extension <= 5
    ):
        entry = "진입 후보"
        setup = "눌림목형"
    else:
        entry = "관찰"
        setup = "일반"

    # 13. 손절 참고선 / 위험도
    stop_price = max(price - (2 * current_atr), 0)
    stop_percent = (
        (price - stop_price) / price * 100 if price > 0 else 0
    )

    if stop_percent >= 8:
        risk = "높음"
    elif stop_percent >= 5:
        risk = "보통"
    else:
        risk = "낮음"

    return {
        "market": market,
        "price": price,
        "score": score,
        "grade": grade,
        "entry": entry,
        "setup": setup,
        "risk": risk,
        "rsi": current_rsi,
        "volume_ratio": volume_ratio,
        "avg_turnover": avg_turnover,
        "macd": current_macd,
        "signal": current_signal,
        "adx": current_adx,
        "obv_up": bool(obv_up),
        "breakout": bool(breakout),
        "pullback": bool(pullback),
        "full_alignment": bool(full_alignment),
        "extension": extension,
        "ma20_distance": ma20_distance,
        "ma20": float(ma20),
        "ma60": float(ma60),
        "atr": current_atr,
        "stop_price": stop_price,
        "stop_percent": stop_percent,
        "ma200_available": bool(ma200_available)
    }


# ==============================
# 결과 출력
# ==============================

def print_result(x):
    print(
        f'{x["grade"]} | {x["market"]} | '
        f'{x["score"]}/100 | '
        f'가격 {format_price(x["price"])} | '
        f'RSI {x["rsi"]:.1f} | '
        f'거래량 {x["volume_ratio"]:.2f}배 | '
        f'ADX {x["adx"]:.1f} | '
        f'{x["entry"]}'
    )
    print(
        f'  유형 {x["setup"]} | '
        f'위험도 {x["risk"]} | '
        f'MA20 이격 {x["ma20_distance"]:.1f}% | '
        f'MA5 이격 {x["extension"]:.1f}%'
    )
    print(
        f'  손절 참고 {format_price(x["stop_price"])} '
        f'(-{x["stop_percent"]:.1f}%) | '
        f'평균 거래대금 {x["avg_turnover"] / 100_000_000:.1f}억원'
    )
    print(
        f'  MACD {x["macd"]:.4f} / '
        f'Signal {x["signal"]:.4f} | '
        f'OBV {"상승" if x["obv_up"] else "하락"} | '
        f'20일 고점 돌파 {"예" if x["breakout"] else "아니오"} | '
        f'눌림목 {"예" if x["pullback"] else "아니오"}'
    )


# ==============================
# V7 이력 저장 / 등급 변화 추적
# ==============================

def load_history():
    if not os.path.exists(HISTORY_FILE):
        return {"latest": {}, "updated_at": None}

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict) and "latest" in data:
            return data

        # 예전 형식의 파일이면 새 형식으로 안전하게 초기화
        return {"latest": {}, "updated_at": None}
    except (json.JSONDecodeError, OSError):
        print("이전 이력 파일을 읽지 못해 새 이력으로 시작합니다.")
        return {"latest": {}, "updated_at": None}


def compare_and_save_history(results, now):
    history = load_history()
    previous = history.get("latest", {})

    current = {}
    for x in results:
        current[x["market"]] = {
            "grade": x["grade"],
            "score": int(x["score"]),
            "price": float(x["price"])
        }

    print("\n========== 이전 스캔 대비 변화 ==========")

    if not previous:
        print("첫 이력 저장입니다. 다음 실행부터 등급 변화를 비교합니다.")
    else:
        previous_a = {
            market for market, item in previous.items()
            if item.get("grade") == "A"
        }
        current_a = {
            market for market, item in current.items()
            if item.get("grade") == "A"
        }

        new_a = sorted(current_a - previous_a)
        dropped_a = sorted(previous_a - current_a)

        if new_a:
            print("새로운 A등급:", ", ".join(new_a))
        else:
            print("새로운 A등급: 없음")

        if dropped_a:
            print("A등급 이탈:", ", ".join(dropped_a))
        else:
            print("A등급 이탈: 없음")

        changed = []
        for market in sorted(set(previous) & set(current)):
            old_grade = previous[market].get("grade", "-")
            new_grade = current[market].get("grade", "-")
            old_score = previous[market].get("score", 0)
            new_score = current[market].get("score", 0)

            if old_grade != new_grade:
                changed.append(
                    f"{market}: {old_grade}({old_score}) → "
                    f"{new_grade}({new_score})"
                )

        print("등급 변경:")
        if changed:
            for item in changed:
                print(" ", item)
        else:
            print("  등급 변경 없음")

    history["latest"] = current
    history["updated_at"] = now.isoformat()

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    print("이력 파일 저장 완료:", HISTORY_FILE)


# ==============================
# 메인 실행
# ==============================

def main():
    now = datetime.now(TZ)

    print("=" * 65)
    print("UPBIT COMPREHENSIVE COIN SCANNER V7")
    print("실행 시간:", now.strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 65)

    markets = get_markets()
    print("검색 대상:", len(markets))

    results = []
    oversold = []
    candidates = []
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

                    if result["entry"] == "진입 후보":
                        candidates.append(result)

        except Exception as e:
            errors += 1
            print(f"오류 {market}: {e}")

        if i % 30 == 0:
            print(f"진행: {i}/{len(markets)}")
        time.sleep(REQUEST_DELAY)

    # 등급별 TOP 5
    print("\n========== 종합 등급 결과 ==========")

    for grade in ["A", "B", "C"]:
        group = sorted(
            [x for x in results if x["grade"] == grade],
            key=lambda x: (x["score"], x["volume_ratio"]),
            reverse=True
        )[:TOP_COUNT]

        print(f"\n--- {grade} 등급 TOP {len(group)} ---")
        for x in group:
            print_result(x)

    # 진입 후보
    print("\n========== 진입 후보 TOP 10 ==========")
    candidates = sorted(
        candidates,
        key=lambda x: (x["score"], x["volume_ratio"]),
        reverse=True
    )[:CANDIDATE_COUNT]

    if candidates:
        for x in candidates:
            print_result(x)
    else:
        print("현재 진입 조건을 충족하는 종목이 없습니다.")

    # 과매도 종목
    print("\n========== RSI 30 이하 과매도 TOP 10 ==========")
    oversold = sorted(oversold, key=lambda x: x["rsi"])[:10]

    if oversold:
        for x in oversold:
            print(
                f'{x["market"]} | '
                f'가격 {format_price(x["price"])} | '
                f'RSI {x["rsi"]:.1f} | '
                f'거래량 {x["volume_ratio"]:.2f}배'
            )
    else:
        print("과매도 종목이 없습니다.")

    # 통계
    ma200_count = sum(1 for x in results if x["ma200_available"])

    print("\n========== 최종 통계 ==========")
    print("검색 대상:", len(markets))
    print("분석 성공:", len(results))
    print("분석 오류:", errors)
    print("A 등급:", sum(1 for x in results if x["grade"] == "A"))
    print("B 등급:", sum(1 for x in results if x["grade"] == "B"))
    print("C 등급:", sum(1 for x in results if x["grade"] == "C"))
    print("진입 후보:", len(candidates))
    print("과매도 종목:", len(oversold))
    print("MA200 계산 가능:", ma200_count)

    # 스캔 완료 후 현재 결과를 이력 파일에 저장
    compare_and_save_history(results, now)

    print("\n스캔 완료!")


if __name__ == "__main__":
    main()
try:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if token and chat_id:
        response = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={
                "chat_id": chat_id,
                "text": "업비트 V7 스캐너 텔레그램 연결 성공!"
            },
            timeout=15
        )
        print("텔레그램 전송 결과:", response.status_code)
    else:
        print("텔레그램 비밀키 설정 확인 필요")

except Exception:
    print("텔레그램 전송 오류")
