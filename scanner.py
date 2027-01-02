#!/usr/bin/env python3
# UPBIT PRO SCANNER V10.8.1 | V10.8 전략 유지 / 가상 알림 가격·순손익률 표시 개선
import argparse
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone, timedelta
from decimal import Decimal, ROUND_HALF_UP, localcontext
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError, URLError
from zoneinfo import ZoneInfo
import pandas as pd

TZ = ZoneInfo("Asia/Seoul")
BASE_URL = "https://api.upbit.com/v1"
HISTORY_FILE = Path("scan_history.json")
REQUEST_DELAY = 0.16
MIN_CANDLES = 60
SHORTLIST = 40
MICRO_LIMIT = 10
MIN_TURNOVER = 100_000_000  # 20일 평균 거래대금 1억원
LAST_REQUEST = 0.0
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
    v7_parts={}
    mark=0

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

    v7_parts["trend"]=score-mark; mark=score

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

    v7_parts["momentum"]=score-mark; mark=score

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

    v7_parts["volume_turnover"]=score-mark; mark=score

    # D. OBV: 10점
    if obv_up:
        score += 5
    if obv.iloc[-1] > obv.iloc[-21:-1].mean():
        score += 5

    v7_parts["obv"]=score-mark; mark=score

    # E. ADX: 10점
    if current_adx >= 25:
        score += 6
    elif current_adx >= 20:
        score += 3
    if current_plus > current_minus:
        score += 4

    v7_parts["adx"]=score-mark; mark=score

    # F. 볼린저밴드: 5점
    if bb_squeeze:
        score += 2
    if bb_breakout:
        score += 3

    v7_parts["bollinger"]=score-mark; mark=score

    # G. 매매 패턴: 15점
    if breakout:
        score += 10
    elif pullback:
        score += 8
    if partial_alignment and -2 <= ma20_distance <= 3:
        score += 5

    v7_parts["pattern"]=score-mark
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
        "v7_score_parts":v7_parts,
        "v7_grade_type":"일봉 관찰 점수 (진입 신호 아님)",
        "v7_returns_pct":{str(n):float(100*(price/close.iloc[-n-1]-1)) for n in (1,3,7,20) if len(close)>n},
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



# ---- API: 일정한 호출 간격, 일시 장애 재시도, 오류 메시지에 비밀키 미포함 ----
class APIError(RuntimeError):
    pass


def api(path, params=None):
    global LAST_REQUEST
    url = BASE_URL + path
    if params:
        url += "?" + urlencode(params)
    for attempt in range(4):
        time.sleep(max(0, REQUEST_DELAY - (time.monotonic() - LAST_REQUEST)))
        LAST_REQUEST = time.monotonic()
        try:
            with urlopen(Request(url, headers={"Accept": "application/json"}), timeout=20) as r:
                return json.load(r)
        except HTTPError as e:
            if e.code == 418:
                raise APIError("업비트 요청 제한(IP 차단): 실행 중단") from None
            if e.code != 429 and e.code < 500:
                raise APIError(f"업비트 HTTP {e.code}") from None
            delay = min(60, max(2 ** attempt, 1))
            try:
                delay = max(delay, float(e.headers.get("Retry-After", 0)))
            except (TypeError, ValueError):
                pass
            if attempt < 3:
                time.sleep(min(delay, 120))
        except (URLError, TimeoutError, ValueError, OSError):
            if attempt < 3:
                time.sleep(2 ** attempt)
    raise APIError("업비트 API 응답 실패(재시도 완료)")


def day_boundary(now):
    return pd.Timestamp(now).tz_convert("UTC").floor("D")


def candle_frame(rows, cutoff):
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["candle_date_time_utc"], utc=True)
    for col in ("opening_price", "high_price", "low_price", "trade_price",
                "candle_acc_trade_volume", "candle_acc_trade_price"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["ts", "opening_price", "high_price", "low_price",
                           "trade_price", "candle_acc_trade_volume", "candle_acc_trade_price"])
    df = df[(df.ts < cutoff) & (df.trade_price > 0) &
            (df.opening_price > 0) & (df.low_price > 0) &
            (df.high_price >= df.low_price) & (df.candle_acc_trade_volume >= 0)]
    return df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)


def candles(market, cutoff, unit=None, extra=False):
    path = "/candles/days" if unit is None else f"/candles/minutes/{unit}"
    df = candle_frame(api(path, {"market": market, "count": 200,
                                 "to": cutoff.isoformat()}), cutoff)
    if extra and len(df) == 200:
        older_cut = df.ts.iloc[0]
        older = candle_frame(api(path, {"market": market, "count": 200,
                                       "to": older_cut.isoformat()}), older_cut)
        df = pd.concat([older, df], ignore_index=True).sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    return df


def markets_and_warnings():
    rows = api("/market/all", {"is_details": "true"})
    markets, warnings = [], {}
    for row in rows:
        market = row["market"]
        if not market.startswith("KRW-"):
            continue
        markets.append(market)
        event = row.get("market_event") or {}
        caution = event.get("caution") or {}
        # Missing modern details must not silently permit a new paper entry.
        missing=not isinstance(event.get("warning"),bool) or not isinstance(event.get("caution"),dict)
        if missing or row.get("market_warning") == "CAUTION" or event.get("warning") or any(caution.values()):
            warnings[market] = True
    return sorted(set(markets)), warnings


def ticker_map(markets):
    out = {}
    for i in range(0, len(markets), 80):
        rows = api("/ticker", {"markets": ",".join(markets[i:i+80])})
        out.update({r["market"]: r for r in rows})
    return out


def finite(value, default=None):
    try:
        x = float(value)
        return x if math.isfinite(x) else default
    except (ValueError, TypeError):
        return default


def fnum(value, digits=1, suffix=""):
    x = finite(value)
    return "N/A" if x is None else f"{x:.{digits}f}{suffix}"


def positive(value):
    return finite(value, 0) > 0


def pct(a, b):
    return (a / b - 1) * 100 if b > 0 else math.nan


def ratio(a, b):
    return a / b if b > 0 else math.nan


def corrected_rsi(close, period=14):
    # V7 RSI는 보존하고, 고급 분석에서만 0손실/횡보 예외 보정
    d = close.diff()
    g = d.clip(lower=0).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    result = 100 - 100/(1 + g/l.replace(0, math.nan))
    return result.mask((l == 0) & (g > 0), 100).mask((l == 0) & (g == 0), 50)


def pivot_divergence(low, osc, lookback=45, wing=3):
    # 양쪽 3개 확정 일봉으로 확인된 피벗만 비교(미래 봉 참조 금지).
    pivots = []
    for i in range(max(wing, len(low)-lookback), len(low)-wing):
        if low.iloc[i] == low.iloc[i-wing:i+wing+1].min() and low.iloc[i] < low.iloc[i-1]:
            pivots.append(i)
    if len(pivots) < 2:
        return False
    a, b = pivots[-2:]
    return bool(b-a >= 4 and low.iloc[b] < low.iloc[a] and osc.iloc[b] > osc.iloc[a]
                and len(low)-1-b <= 12)


def supertrend(h, l, c, atr, multiplier=3):
    mid = (h+l)/2
    upper, lower = mid+multiplier*atr, mid-multiplier*atr
    up = False
    u, d = float(upper.iloc[0]), float(lower.iloc[0])
    for i in range(1, len(c)):
        bu, bl = float(upper.iloc[i]), float(lower.iloc[i])
        u = bu if bu < u or c.iloc[i-1] > u else u
        d = bl if bl > d or c.iloc[i-1] < d else d
        if up and c.iloc[i] < d:
            up = False
        elif not up and c.iloc[i] > u:
            up = True
    return up, d if up else u


def weekly_trend(df, cutoff):
    # UTC 월요일 시작 주봉. 진행 중인 주 및 불완전 주 제외.
    daily = df.set_index("ts").trade_price
    group = daily.resample("W-MON", closed="left", label="left")
    close = group.last()
    count = group.count()
    close = close[(close.index + pd.Timedelta(days=7) <= cutoff) & (count == 7)]
    if len(close) < 10:
        return None
    ma = close.rolling(10).mean().iloc[-1]
    return bool(close.iloc[-1] > ma and close.iloc[-1] > close.iloc[-2])


def relative_strength(df, btc, days):
    if btc is None or btc.empty:
        return None
    # 동일 UTC 날짜 가격끼리 비교, 결측일을 다른 날짜로 대체하지 않음.
    t = df.ts.iloc[-1]
    p = df.set_index("ts").trade_price
    b = btc.set_index("ts").trade_price
    prior = t - pd.Timedelta(days=days)
    if t not in b.index or prior not in b.index or prior not in p.index:
        return None
    return 100 * ((p.loc[t]/p.loc[prior])/(b.loc[t]/b.loc[prior])-1)


def market_context(btc):
    if btc is None or len(btc) < 61:
        return "미확인", 0, None
    c = btc.trade_price
    ma20, ma60 = c.rolling(20).mean(), c.rolling(60).mean()
    bullish = c.iloc[-1] > ma20.iloc[-1] > ma60.iloc[-1]
    bearish = c.iloc[-1] < ma20.iloc[-1] < ma60.iloc[-1]
    return ("강세" if bullish else "약세" if bearish else "혼조",
            5 if bullish else 0 if bearish else 2,
            pct(c.iloc[-1], c.iloc[-2]))


def advanced(df, base, btc, context, cutoff):
    c = df.trade_price
    h, l, v = df.high_price, df.low_price, df.candle_acc_trade_volume
    p = float(c.iloc[-1])
    rsi = corrected_rsi(c)
    r = float(rsi.iloc[-1])
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    typical = (h+l+c)/3
    flow = typical*v
    change = typical.diff()
    pm = flow.where(change > 0, 0).rolling(14).sum()
    nm = flow.where(change < 0, 0).rolling(14).sum()
    mfi = 100 - 100/(1+pm/nm.replace(0, math.nan))
    mfi = mfi.mask((nm == 0) & (pm > 0), 100).mask((nm == 0) & (pm == 0), 50)
    m = float(mfi.iloc[-1])
    multiplier = ((2*c-h-l)/(h-l).replace(0, math.nan)).fillna(0)
    cmf = (multiplier*v).rolling(20).sum()/v.rolling(20).sum().replace(0, math.nan)
    cm = float(cmf.iloc[-1])
    rlo, rhi = rsi.rolling(14).min(), rsi.rolling(14).max()
    stoch = 100*(rsi-rlo)/(rhi-rlo).replace(0, math.nan)
    k = stoch.rolling(3).mean()
    d = k.rolling(3).mean()
    stoch_up = bool(k.iloc[-1] > d.iloc[-1] and k.iloc[-1] > k.iloc[-2])
    tr = pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, adjust=False).mean()
    atrpct = 100*atr.iloc[-1]/p
    st_up, st_line = supertrend(h,l,c,atr)
    mid, std = c.rolling(20).mean(), c.rolling(20).std(ddof=0)
    bbhi, bblo = mid+2*std, mid-2*std
    kc_atr = tr.ewm(span=20,adjust=False).mean()
    sq = (bbhi < ema20+1.5*kc_atr) & (bblo > ema20-1.5*kc_atr)
    squeeze = bool(sq.iloc[-1])
    released = bool(sq.iloc[-2] and not sq.iloc[-1] and hist.iloc[-1] > hist.iloc[-2])
    # 일목균형표: 현재 시점에 보이는 선행 스팬은 26봉 이전 계산값
    tenkan = (h.rolling(9).max()+l.rolling(9).min())/2
    kijun = (h.rolling(26).max()+l.rolling(26).min())/2
    span_a = ((tenkan+kijun)/2).shift(26)
    span_b = ((h.rolling(52).max()+l.rolling(52).min())/2).shift(26)
    cloud_top = finite(max(span_a.iloc[-1], span_b.iloc[-1])) if pd.notna(span_a.iloc[-1]) and pd.notna(span_b.iloc[-1]) else None
    cloud_up = None if cloud_top is None else bool(p > cloud_top and tenkan.iloc[-1] > kijun.iloc[-1])
    # 롤링 거래량 가중 평균 체결가: 거래대금 / 거래량
    vwap20 = ratio(df.candle_acc_trade_price.iloc[-20:].sum(),v.iloc[-20:].sum())
    donchian_hi = float(h.iloc[-21:-1].max())
    donchian_lo = float(l.iloc[-21:-1].min())
    roc10 = pct(p,c.iloc[-11])
    mad = typical.rolling(20).apply(lambda a: abs(a-a.mean()).mean(),raw=True)
    cci = (typical-typical.rolling(20).mean())/(0.015*mad.replace(0,math.nan))
    hh,ll = h.rolling(14).max(),l.rolling(14).min()
    will = -100*(hh-c)/(hh-ll).replace(0,math.nan)
    swing_high, swing_low = float(h.iloc[-61:-1].max()), float(l.iloc[-61:-1].min())
    fib50 = swing_high-(swing_high-swing_low)*0.5
    fib618 = swing_high-(swing_high-swing_low)*0.618
    rdiv = pivot_divergence(l,rsi)
    mdiv = pivot_divergence(l,macd)
    rs7,rs20 = relative_strength(df,btc,7),relative_strength(df,btc,20)
    week = weekly_trend(df,cutoff)
    # 보수적 저항: 이전 60봉 중 현재가 위의 고가 가운데 가장 가까운 값
    resistance = min((float(z) for z in h.iloc[-61:-1] if z>p),default=None)
    stop = p-2*float(atr.iloc[-1])
    rr = ratio(resistance-p,p-stop) if resistance is not None and 0<stop<p else None
    liq = base["avg_turnover"]
    overheat = r>=70 or base["extension"]>=8 or base["ma20_distance"]>=15
    risk_ok = 0<stop<p and 100*(p-stop)/p<=8

    # 85점 공통 일봉 평가. 같은 계열 지표들의 중복 가산을 묶어서 제한.
    trend = (6*int(p>ema20.iloc[-1]>ema50.iloc[-1]) +
             4*int(ema20.iloc[-1]>ema20.iloc[-4]) +
             4*int(st_up) + 3*int(cloud_up is True) +
             3*int(p>base["ma60"] and base["ma20"]>base["ma60"]))
    flow_score = (5*int(positive(cm)) + 5*int(50<=m<=80) +
                  5*int(base["volume_ratio"]>=1.5 and c.iloc[-1]>c.iloc[-2]) +
                  5*int(liq>=MIN_TURNOVER))
    momentum = (5*int(45<=r<=65) + 4*int(hist.iloc[-1]>hist.iloc[-2]) +
                3*int(stoch_up and k.iloc[-1]<85) + 3*int(rdiv or mdiv))
    rs_score = 5*int(positive(rs7))+5*int(positive(rs20))
    pattern = (5*int(base["breakout"] or base["pullback"]) +
               3*int(released) + 2*int(finite(vwap20,math.inf)<p))
    market_score = context[1]
    risk_score = 3*int(risk_ok and not overheat)+2*int(finite(rr,0)>=2)
    daily_score = trend+flow_score+momentum+rs_score+pattern+market_score+risk_score
    return {**base, "daily_score": int(daily_score), "pro_score": None,
            "mfi": finite(m), "cmf": finite(cm), "rsi_advanced":finite(r),
            "stoch_k": finite(k.iloc[-1]), "stoch_d": finite(d.iloc[-1]),
            "supertrend":st_up, "supertrend_line":finite(st_line),
            "cloud_up":cloud_up, "squeeze":squeeze, "squeeze_release":released,
            "vwap20":finite(vwap20), "roc10":finite(roc10), "cci":finite(cci.iloc[-1]),
            "williams_r":finite(will.iloc[-1]), "donchian_high":donchian_hi,
            "donchian_low":donchian_lo, "fib50":fib50, "fib618":fib618,
            "rsi_div":rdiv, "macd_div":mdiv, "rs7":finite(rs7), "rs20":finite(rs20),
            "week_up":week, "atr_pct":finite(atrpct), "risk_ok":risk_ok,
            "overheat":overheat, "resistance":resistance, "rr":finite(rr),
            "liquid":bool(liq>=MIN_TURNOVER), "avg_volume":finite(v.iloc[-20:].mean(),0),
            "asof":df.ts.iloc[-1].isoformat(),
            "rising_early": bool(hist.iloc[-1]>hist.iloc[-2] and cm>0 and 45<=r<=65 and p>ema20.iloc[-1] and base["volume_ratio"]>=1.2 and not overheat),
            "oversold_rebound": bool((rsi.iloc[-6:-1]<=30).any() and r>rsi.iloc[-2] and hist.iloc[-1]>hist.iloc[-2]),
            "score_parts": {"trend":trend,"flow":flow_score,"momentum":momentum,
                            "rs":rs_score,"pattern":pattern,"market":market_score,"risk":risk_score}}


def normalize_intraday(rows,cut,unit):
    df=candle_frame(rows,cut)
    if df.empty: return df
    if len(df)!=len(rows) or not ((df.low_price<=df.opening_price)&(df.opening_price<=df.high_price)&
                                (df.low_price<=df.trade_price)&(df.trade_price<=df.high_price)).all():
        df.attrs["data_error"]="응답 행 손실/가격 검증 실패"
        return df
    interval=pd.Timedelta(minutes=unit)
    if any(t.floor(f"{unit}min")!=t for t in df.ts):
        df.attrs["data_error"]="봉 시각 정렬 오류"
        return df
    # 성공한 API 응답의 범위 안에서만 내부 무체결 봉을 이전 종가/0거래량으로 채움.
    # 가장 최근 봉이 없거나 연속 공백이 있으면 절대 보간하지 않는다.
    idx=pd.date_range(df.ts.iloc[0],df.ts.iloc[-1],freq=interval)
    inserted=~idx.isin(df.ts)
    if inserted.sum()>max(2,len(idx)//10) or (inserted[:-1]&inserted[1:]).any():
        df.attrs["data_error"]="내부 무체결/시간 공백 과다"
        return df
    df=df.set_index("ts").reindex(idx)
    df["synthetic"]=inserted
    close=df.trade_price.ffill()
    for field in ("opening_price","high_price","low_price","trade_price"):
        df.loc[inserted,field]=close[inserted]
    for field in ("candle_acc_trade_volume","candle_acc_trade_price"):
        df.loc[inserted,field]=0.
    return df.rename_axis("ts").reset_index()


def timeframe(market, now, unit):
    cut=pd.Timestamp(now).tz_convert("UTC").floor(f"{unit}min")
    rows=api(f"/candles/minutes/{unit}",{"market":market,"count":200,"to":cut.isoformat()})
    df=normalize_intraday(rows,cut,unit)
    df.attrs["query_cut"]=cut.isoformat()
    if pattern_frames_reason(df,now,unit,51):
        return None,df
    c=df.trade_price
    e20,e50=c.ewm(span=20,adjust=False).mean(),c.ewm(span=50,adjust=False).mean()
    up=bool(c.iloc[-1]>e20.iloc[-1]>e50.iloc[-1] and e20.iloc[-1]>e20.iloc[-3])
    return up,df

def refresh_crossed_frames(market,df4,df1,now):
    updated={}
    for unit,df in ((240,df4),(60,df1)):
        cut=pd.Timestamp(now).tz_convert("UTC").floor(f"{unit}min")
        query=df.attrs.get("query_cut") if df is not None else None
        if query and pd.Timestamp(query)!=cut:
            updated[unit]=timeframe(market,now,unit)
    return updated


def volume_profile_approx(df):
    # 4시간봉 대표 가격에 거래량을 배분한 근사 매물대; 실제 체결별 매물대 아님.
    if df is None or len(df)<30:
        return None
    chunk = df.tail(120)
    typical = (chunk.high_price+chunk.low_price+chunk.trade_price)/3
    lo,hi = typical.min(),typical.max()
    if hi<=lo:
        return float(lo)
    bins = pd.cut(typical,bins=24,include_lowest=True)
    weights = chunk.groupby(bins,observed=True).candle_acc_trade_volume.sum()
    return float(weights.idxmax().mid)


def enrich_mtf(row, now, include_h1=False):
    h1,df1 = timeframe(row["market"],now,60)
    h4,df4 = timeframe(row["market"],now,240)
    row.update(h1_up=h1,h4_up=h4,profile_poc=volume_profile_approx(df4))
    if h1 is None or h4 is None or row["week_up"] is None or row["rs7"] is None or row["rs20"] is None:
        return (df4,df1) if include_h1 else df4
    row["pro_score"]=int(row["daily_score"]+5*int(h1)+7*int(h4)+3*int(row["week_up"] is True))
    row["pro_grade"]="S" if row["pro_score"]>=90 else "A" if row["pro_score"]>=80 else "B" if row["pro_score"]>=70 else "C" if row["pro_score"]>=60 else "-"
    return (df4,df1) if include_h1 else df4


# ---- V8.1: 구조적 손익비 검색 (기존 V7/PRO 점수와 독립) ----
# 수수료, 슬리피지는 실제 계좌 요율이 아닌 계산용 가정값.
RR_MIN = 2.0
RR_RISK_MIN = 0.01
RR_RISK_MAX = 0.05
RR_FEE = 0.0005
RR_SLIPPAGE = 0.0005
RR_BUY = (1 + RR_FEE) * (1 + RR_SLIPPAGE)
RR_SELL = (1 - RR_FEE) * (1 - RR_SLIPPAGE)
RR_MAX_TICK_AGE = 600


def rr_daily_pass(row):
    rsi = finite(row.get("rsi_advanced"))
    return bool(not row.get("warning") and row.get("liquid")
                and not row.get("overheat") and rsi is not None and 45 <= rsi <= 65
                and finite(row.get("volume_ratio"), 0) >= 1.5
                and positive(row.get("cmf"))
                and finite(row.get("macd"), -math.inf) > finite(row.get("signal"), math.inf)
                and positive(row.get("rr_ma5")) and positive(row.get("ma20"))
                and row["price"] > max(row["rr_ma5"], row["ma20"]))


def confirmed_pivots(df, window=2, lookback=90, support=False):
    """양쪽 window개 확정 캔들이 있는 국소 저/고점. 마지막 미확정 피벗 제외."""
    if df is None or len(df) < 2 * window + 1:
        return []
    s = df.low_price if support else df.high_price
    values = s.to_numpy(dtype=float)
    pivots = []
    for i in range(max(window, len(values)-lookback), len(values)-window):
        if "synthetic" in df and df.synthetic.iloc[i-window:i+window+1].any():
            continue
        v = values[i]
        left, right = values[i-window:i], values[i+1:i+window+1]
        if not math.isfinite(v) or v <= 0:
            continue
        if support:
            is_pivot = v <= min(left) and v <= min(right) and v < max(left) and v < max(right)
        else:
            is_pivot = v >= max(left) and v >= max(right) and v > min(left) and v > min(right)
        if is_pivot:
            pivots.append((i, float(v)))
    return pivots


def rr_atr4(df):
    c, h, l = df.trade_price, df.high_price, df.low_price
    tr = pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    return finite(tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean().iloc[-1])


def rr_net(entry, stop, target):
    if not 0 < stop < entry < target:
        return None, None
    cost = entry * RR_BUY
    loss = cost - stop * RR_SELL
    gain = target * RR_SELL - cost
    return gain / loss, loss / cost


def rr_max_entry(stop, target, r=RR_MIN):
    return RR_SELL * (target + r * stop) / ((1+r)*RR_BUY)


def rr_price_text(x):
    # 스캐너 표시용 추정 가격. 거래소 주문 호가 단위로 제출하지 않음.
    x = finite(x)
    if x is None:
        return "N/A"
    if x >= 1:
        return f"{x:,.4f}".rstrip("0").rstrip(".")
    return f"{x:.12f}".rstrip("0").rstrip(".")


def target_levels(levels, entry, atr4):
    # 가까운 고점끼리 하나의 저항 구간으로 묶고, 구간의 낮은 쪽에서
    # 4시간 ATR의 0.1배 앞 가격을 목표로 가정. 가까운 저항을 건너뛰지 않음.
    above = sorted({float(x) for x in levels if math.isfinite(x) and x > entry})
    if not above:
        return []
    clusters = []
    for level in above:
        if not clusters or level - clusters[-1][0] > max(entry*0.002, atr4*0.20):
            clusters.append([level])
        else:
            clusters[-1].append(level)
    return [group[0] - atr4*0.10 for group in clusters]


def rr_price_snapshot(ticker, now_utc, boundary):
    if not ticker:
        return None, "현재가 조회 실패"
    stamp = finite(ticker.get("timestamp"))
    trade_stamp = finite(ticker.get("trade_timestamp"))
    p = finite(ticker.get("trade_price"))
    if stamp is None or trade_stamp is None or p is None or p <= 0:
        return None, "현재가 데이터 불완전"
    ts = pd.to_datetime(stamp, unit="ms", utc=True)
    trade_ts = pd.to_datetime(trade_stamp, unit="ms", utc=True)
    if ts.floor("D") != boundary or trade_ts.floor("D") != boundary or now_utc.floor("D") != boundary:
        return None, "일봉 경계 변경"
    age = (now_utc-trade_ts).total_seconds()
    quote_age = (now_utc-ts).total_seconds()
    if age < -30 or age > RR_MAX_TICK_AGE or quote_age < -30 or quote_age > RR_MAX_TICK_AGE:
        return None, "최근 체결 시각 경과"
    return {"price":p,"timestamp":trade_ts.isoformat()}, None


def rr_plan(row, df4, ticker, checked_at, boundary, gate=rr_daily_pass, pattern=None, min_rr=RR_MIN, df1=None):
    """구조 지지, 가장 가까운 저항, 비용 포함 손절폭 1~5%의 관찰 계획."""
    result = {"status":"excluded", "reason":None, "current":None, "waiting":None}
    def reject(reason):
        result["reason"] = reason
        return result
    if not gate(row):
        return reject("손익비 선별 미충족")
    if row.get("h4_up") is not True or df4 is None or len(df4) < 51:
        return reject("4시간봉 상승/데이터 조건 미충족")
    utc_now = pd.Timestamp(checked_at).tz_convert("UTC")
    if df4.ts.iloc[-1] != utc_now.floor("240min") - pd.Timedelta(hours=4):
        return reject("4시간봉 경계 변경 또는 최신 봉 누락")
    if (df4.ts.diff().dropna() != pd.Timedelta(hours=4)).tail(60).any():
        return reject("최근 4시간봉 시간 간격 누락")
    snapshot, why = rr_price_snapshot(ticker, utc_now, boundary)
    if snapshot is None:
        return reject(why)
    p = snapshot["price"]
    result["live_price"] = p
    result["live_timestamp"] = snapshot["timestamp"]
    if pattern is not None:
        ma_floor=pattern["floor"]
        if not ma_floor < p <= pattern["max_price"]:
            return reject("지지 이탈 또는 반등 추격 주의")
    else:
        ma_floor = max(row["rr_ma5"],row["ma20"],
                       row.get("live_ma5",0),row.get("live_ma20",0))
        if p <= ma_floor:
            return reject("현재가 MA5/MA20 하회")
        if p / row["rr_ma5"] - 1 >= 0.08 or p / row["ma20"] - 1 >= 0.15:
            return reject("장중 이격 과열")
    atr4 = rr_atr4(df4)
    if atr4 is None or atr4 <= 0:
        return reject("4시간 ATR 부족")
    # 최근 60개 4H 봉(약 10일)의 확인된 저점 중 이후 종가로 깨지지 않은
    # 가장 가까운 지지점 하나만 사용. 손익비 때문에 더 편리한 손절점을 고르지 않음.
    lows = confirmed_pivots(df4, window=2, lookback=60, support=True)
    supports = [v for i,v in lows if v < p and (df4.trade_price.iloc[i+1:] >= v).all()]
    # 확인된 1H 저점이 패턴 지지선 근처인 경우에만 더 국소적인 구조 지지로 사용.
    # 손익비를 맞추기 위해 손절 위치를 임의로 이동하지 않는다.
    structural=[(v,atr4) for v in supports]
    if pattern is not None and df1 is not None and len(df1)>=25:
        atr1=rr_atr4(df1)
        if positive(atr1):
            for i,v in confirmed_pivots(df1,window=2,lookback=24,support=True):
                if v<p and abs(v/pattern["level"]-1)<=.025 and (df1.trade_price.iloc[i+1:]>=v).all():
                    structural.append((v,atr1))
    if pattern is not None and pattern.get("early_probe") and df1 is not None:
        observed_low=finite(pattern.get("observed_low")); atr1=rr_atr4(df1)
        if positive(observed_low) and observed_low<p and positive(atr1):
            structural.append((observed_low,atr1))
    if not structural:
        return reject("유효 1H/4H 지지 피벗 없음")
    support,support_atr=max(structural,key=lambda item:item[0])
    stop = support - support_atr * 0.25
    if not 0 < stop < support < p:
        return reject("지지/손절 구조 부적합")
    levels = [v for _,v in confirmed_pivots(df4, window=2, lookback=180)]
    levels += row.get("rr_daily_resistances", [])
    result.update(support=support, stop=stop, atr4=atr4)
    # 현재가 계획과 대기 가격 계획에서 각자의 가장 가까운 저항만 사용.
    def plan_at(entry, targets):
        if not targets or targets[0] <= entry:
            return None
        t1 = targets[0]
        r, loss_pct = rr_net(entry,stop,t1)
        if r is None:
            return None
        t2 = targets[1] if len(targets)>1 and targets[1]>t1 else None
        r2 = rr_net(entry,stop,t2)[0] if t2 is not None else None
        return {"entry":entry, "stop":stop,"target1":t1,"target2":t2,
                "rr":r,"rr_quality":rr_quality(r),"rr2":r2,"risk_pct":100*loss_pct,
                "reward_pct":100*(t1*RR_SELL/(entry*RR_BUY)-1),
                "max_entry_2r":rr_max_entry(stop,t1,2),
                "max_entry_3r":rr_max_entry(stop,t1,3)}
    current = plan_at(p,target_levels(levels,p,atr4))
    result["current"] = current
    if current and current["rr"] >= min_rr and RR_RISK_MIN*100 <= current["risk_pct"] <= RR_RISK_MAX*100:
        result["status"] = "current"
        return result
    # 유효 지지 위에서 최소 1% / 최대 5% 순손실폭을 갖는 가격대와
    # MA5/20 위 조건을 모두 만족하는 구간. 목표가를 고정한 뒤 최대 진입가 역산.
    min_entry = max(support+atr4*0.05, ma_floor*(1+1e-8),
                    stop*RR_SELL/(RR_BUY*(1-RR_RISK_MIN)))
    max_risk_entry = stop*RR_SELL/(RR_BUY*(1-RR_RISK_MAX))
    if min_entry >= p:
        return reject("대기 가격 조건 없음: 최소 손절폭 또는 지지/MA 충돌")
    wait_targets = target_levels(levels,min_entry,atr4)
    if not wait_targets or wait_targets[0] <= min_entry:
        return reject("대기 구간 첫 저항까지 공간 부족")
    t1 = wait_targets[0]
    max_entry = min(rr_max_entry(stop,t1,min_rr),max_risk_entry,p*(1-1e-6))
    if max_entry < min_entry:
        return reject("최소 손익비와 손절폭 1~5% 동시 충족 구간 없음")
    waiting = plan_at(max_entry,wait_targets)
    # 수치 오차 허용. 1차 목표는 항상 실제 피벗 저항에서만 산출.
    if waiting is None or waiting["rr"] < min_rr-1e-9 or not RR_RISK_MIN*100-1e-7 <= waiting["risk_pct"] <= RR_RISK_MAX*100+1e-7:
        return reject("검증 가능한 대기 계획 없음")
    waiting["entry_min"] = min_entry
    waiting["entry_max"] = max_entry
    result["waiting"] = waiting
    result["status"] = "waiting"
    result["reason"] = "현재가 조건 미충족, 후보 가격대 도달 시 재검증 필요"
    return result



# ---- V10: 전략별 후보/확인 신호와 데이터 진단 ----
PATTERN_MAS = (20, 25, 60)
PATTERN_MIN_RR = 1.5
PATTERN_NAMES={"pullback":"이평선 눌림목","breakout":"전고점 돌파",
               "vcp":"VCP 수렴 돌파","relative":"BTC 상대강도","reversal":"추세 전환"}


def pattern_levels(df, periods=PATTERN_MAS):
    c=df.trade_price.astype(float)
    levels={}
    for n in periods:
        if len(c)<n+3: continue
        ma=c.rolling(n).mean()
        a,b=finite(ma.iloc[-1]),finite(ma.iloc[-4])
        # 상승, 횡보, 또는 하락폭이 둔화된 MA. 급경사 하락 제외.
        if a is not None and b is not None and a>=b*0.995>0:
            levels[str(n)]=a
    return levels


def pattern_daily(df, btc=None):
    c,h,l,v=(df[k].astype(float) for k in ("trade_price","high_price","low_price","candle_acc_trade_volume"))
    r=corrected_rsi(c)
    recent=(h.iloc[-5:].max()-l.iloc[-5:].min())/c.iloc[-5:].mean()
    older=(h.iloc[-15:-5].max()-l.iloc[-15:-5].min())/c.iloc[-15:-5].mean()
    vcp=bool(len(c)>=30 and older>0 and recent<=older*.70 and
             v.iloc[-5:].mean()<=v.iloc[-15:-5].mean()*.85 and c.iloc[-1]>c.rolling(25).mean().iloc[-1])
    rev=bool(len(c)>=30 and finite(r.iloc[-10:-1].min(),100)<=35 and
             finite(r.iloc[-1],0)>=finite(r.iloc[-2],100)+2 and c.iloc[-1]>c.iloc[-2])
    rs7=relative_strength(df,btc,7)
    rs20=relative_strength(df,btc,20)
    strong=bool(finite(rs7,0)>=2 and finite(rs20,0)>0 and c.iloc[-1]>c.rolling(20).mean().iloc[-1])
    return {"pattern_levels":pattern_levels(df),"pattern_short_levels":pattern_levels(df,(10,15)),"pattern_vcp":vcp,"pattern_vcp_level":float(h.iloc[-5:].max()),
            "pattern_reversal":rev,"pattern_relative":strong,"pattern_rs7":finite(rs7),
            "pattern_rs20":finite(rs20),"pattern_ma20":float(c.rolling(20).mean().iloc[-1])}


def pattern_pre(row):
    if row.get("warning") or not row.get("liquid"):
        return False
    p=finite(row.get("live_price"),finite(row.get("price")))
    if not positive(p): return False
    near=any(positive(v) and .955<=p/v<=1.12 for v in {**row.get("pattern_levels",{}),**row.get("pattern_short_levels",{})}.values())
    ma20=finite(row.get("pattern_ma20"))
    extra=bool((row.get("pattern_vcp") or row.get("pattern_relative") or row.get("pattern_reversal"))
               and positive(ma20) and .88<=p/ma20<=1.15)
    return near or extra


def pattern_frames_reason(df, now, unit, minimum):
    tag="1H" if unit==60 else "4H"
    if df is None or df.empty: return tag+" 캔들 조회 실패/없음"
    if df.attrs.get("data_error"): return tag+" "+df.attrs["data_error"]
    cut=pd.Timestamp(now).tz_convert("UTC").floor(f"{unit}min")
    if df.ts.iloc[-1]!=cut-pd.Timedelta(minutes=unit): return tag+" 최신 확정봉 없음/시간 경계"
    if len(df)<minimum: return tag+" 확정봉 수 부족"
    if (df.ts.diff().dropna().tail(minimum-1)!=pd.Timedelta(minutes=unit)).any():
        return tag+" 시간 간격 누락"
    if "synthetic" in df and (bool(df.synthetic.iloc[-1]) or int(df.synthetic.tail(minimum).sum())>max(1,minimum//10)):
        return tag+" 무체결 봉 과다/최신 무체결"
    return None


def pattern_frames_fresh(df,now,unit,minimum):
    return pattern_frames_reason(df,now,unit,minimum) is None


def pattern_evaluate(row,df4,df1,checked_at,p):
    why=pattern_frames_reason(df4,checked_at,240,60) or pattern_frames_reason(df1,checked_at,60,25)
    if why: return [],[],why,True
    c1,h1,l1,o1,v1=(df1[x].astype(float) for x in ("trade_price","high_price","low_price","opening_price","candle_acc_trade_volume"))
    c4,h4,l4,v4=(df4[x].astype(float) for x in ("trade_price","high_price","low_price","candle_acc_trade_volume"))
    e20,e50=c4.ewm(span=20,adjust=False).mean(),c4.ewm(span=50,adjust=False).mean()
    up=bool(row.get("h4_up") is True)
    # 장기 정배열 전에도 EMA20 회복 + 상승 전환을 허용. 급락 추세는 관찰만.
    recovering=bool(c4.iloc[-1]>e20.iloc[-1] and c4.iloc[-1]>c4.iloc[-2] and
                    (e20.iloc[-1]>=e20.iloc[-3] or l4.iloc[-3:].min()>l4.iloc[-6:-3].min()) and
                    c4.iloc[-1]>=e50.iloc[-1]*.96)
    trend=up or recovering
    c=float(c1.iloc[-1])
    vol=finite(ratio(v1.iloc[-1],v1.iloc[-21:-1].mean()),0)
    ema=c1.ewm(span=10,adjust=False).mean()
    bull=bool(c1.iloc[-1]>o1.iloc[-1] and c1.iloc[-1]>c1.iloc[-2])
    high_break=bool(c1.iloc[-1]>h1.iloc[-2])
    reclaim=bool(high_break or (c1.iloc[-1]>ema.iloc[-1] and c1.iloc[-2]<=ema.iloc[-2]))
    momentum=bool(bull and reclaim and (vol>=.85 or (vol>=.65 and high_break)))
    tr=pd.concat([h1-l1,(h1-c1.shift()).abs(),(l1-c1.shift()).abs()],axis=1).max(axis=1)
    atr=finite(tr.ewm(alpha=1/14,adjust=False).mean().iloc[-1],0)
    stamp=(df1.ts.iloc[-1]+pd.Timedelta(hours=1)).isoformat()
    confirmed=[]; forming=[]
    def add(kind,name,level,max_price,ok,reason, floor=None,**extra):
        if not positive(level): return
        floor=float(level if floor is None else floor)
        # 관찰은 반등 또는 재돌파를 기다리는 구간; 과도한 추격/깊은 이탈은 제외.
        if not .955<=p/level<=1.10: return
        plan={"name":name,"type":kind,"level":float(level),"floor":floor,
              "max_price":float(max_price),"rvol_1h":float(vol),"confirmed_at":stamp,
              "trend":"상승" if up else "회복 초기" if recovering else "확인 전",**extra}
        if ok and floor<p<=max_price:
            plan["confirmed"]=True
            confirmed.append(plan)
        else:
            plan["confirmed"]=False
            plan["reason"]=reason if floor<p<=max_price else "지지 회복/추격 완화 대기"
            forming.append(plan)
    # 이평선 눌림목: 실제 최근 저점이 MA 부근에 접근했거나 현재가 지지선에 근접.
    for n,level in row.get("pattern_levels",{}).items():
        if not positive(level): continue
        tol=min(level*.02,max(level*.006,atr*.45))
        touched=bool(((l1.tail(8)>=level-tol)&(l1.tail(8)<=level+tol)).any())
        preserved=float(l1.tail(3).min())>=level*.955
        near=abs(p/level-1)<=.035
        if touched or near:
            add("pullback",f"MA{n} 눌림목",level,min(c*1.025,level*1.065),
                trend and touched and preserved and momentum and c>level,
                "4H 추세/1H 반등 대기",floor=max(level,float(l1.iloc[-1])*.998))
    # 최근 4H 전고점 돌파/유지 또는 이전 고점 접근 관찰.
    for i in range(len(df4)-1,max(19,len(df4)-4),-1):
        if "synthetic" in df4 and bool(df4.synthetic.iloc[i]): continue
        level=float(h4.iloc[i-20:i].max())
        rv=finite(ratio(v4.iloc[i],v4.iloc[i-20:i].mean()),0)
        if c4.iloc[i]>level and (c4.iloc[i:]>=level).all():
            add("breakout","4H 전고점 돌파",level,min(c*1.025,level*1.06),
                trend and c>=level and (rv>=1.05 or (rv>=.8 and momentum)) and vol>=.65,
                "돌파 유지/거래량 확인 대기",floor=max(level,float(l1.iloc[-1])*.998),rvol_4h=rv)
            break
    if not any(x["type"]=="breakout" for x in confirmed+forming):
        level=float(h4.iloc[-21:-1].max())
        if .975<=p/level<=1.02:
            add("breakout","4H 전고점 접근",level,min(c*1.025,level*1.06),False,"전고점 확정 돌파 대기")
    if row.get("pattern_vcp") and positive(row.get("pattern_vcp_level")):
        level=row["pattern_vcp_level"]
        add("vcp","VCP 수렴 돌파",level,min(c*1.025,level*1.06),
            trend and c>level and momentum,"수렴 후 거래량/돌파 대기",floor=max(level,float(l1.iloc[-1])*.998))
    if row.get("pattern_relative"):
        level=float(e20.iloc[-1])
        add("relative","BTC 상대강도",level,min(c*1.025,level*1.07),
            trend and momentum and c>level,"상대강도 우위 · 반등 대기",floor=max(level,float(l1.iloc[-1])*.998))
    if row.get("pattern_reversal"):
        level=float(e20.iloc[-1])
        add("reversal","과매도 추세 전환",level,min(c*1.025,level*1.07),
            trend and momentum and c>level,"4H EMA20 회복/1H 반등 대기",floor=max(level,float(l1.iloc[-1])*.998))
    # 하나의 전략에서 여러 MA가 포착된 경우 가장 가까운 실제 지지를 선택.
    def unique(items):
        ordered=sorted(items,key=lambda x:abs(p/x["level"]-1))
        return list({x["type"]:x for x in reversed(ordered)}.values())
    reason=None if confirmed else "4H 상승/초기 회복 확인 전" if not trend else "1H 반등·돌파 확인 대기"
    return unique(confirmed),unique(forming),reason,False


def pattern_confirm(row,df4,df1,checked_at,p):
    confirmed,_,why,_=pattern_evaluate(row,df4,df1,checked_at,p)
    return (confirmed[0],None) if confirmed else (None,why)


def swing_early_probe(row,df4,df1,checked_at,p):
    """B 실험 관찰: 4H 급락이 아닌 안정 + 실제 1H 이평 지지 반등. 확정 전략과 분리."""
    if row.get("warning") or not row.get("liquid") or row.get("overheat"):
        return None
    if pattern_frames_reason(df4,checked_at,240,60) or pattern_frames_reason(df1,checked_at,60,25):
        return None
    c4=df4.trade_price.astype(float); e4=c4.ewm(span=20,adjust=False).mean()
    if not (c4.iloc[-1]>=e4.iloc[-1]*.985 and e4.iloc[-1]>=e4.iloc[-4]*.99
            and c4.iloc[-1]>=c4.iloc[-4]*.97): return None
    c,h,l,o,v=(df1[k].astype(float) for k in ("trade_price","high_price","low_price","opening_price","candle_acc_trade_volume"))
    if "synthetic" in df1 and df1.synthetic.tail(3).any(): return None
    e=c.ewm(span=10,adjust=False).mean()
    vol=finite(ratio(v.iloc[-1],v.iloc[-21:-1].mean()),0)
    # 일반 추세 신호보다 앞선 1H 회복: 최근 3봉 중 2회 상승, EMA10 위, 실제 반등 거래량.
    if not (c.iloc[-1]>e.iloc[-1] and c.iloc[-1]>o.iloc[-1] and (c.diff().tail(3)>0).sum()>=2
            and vol>=.65 and p>=c.iloc[-1]*.99 and p<=c.iloc[-1]*1.015): return None
    levels={**row.get("pattern_levels",{}),**row.get("pattern_short_levels",{})}
    options=[]
    for n,level in levels.items():
        if not positive(level) or not 1<p/level<=1.035: continue
        low=float(l.tail(4).min())
        if not level*.98<=low<=level*1.012 or not low<p: continue
        if c.iloc[-1]<=level or l.iloc[-1]<low: continue
        options.append((abs(p/level-1),n,float(level),low))
    if not options: return None
    _,n,level,low=min(options)
    return {"name":f"MA{n} 초기 반등(실험)","type":"pullback","level":level,"floor":level,
            "max_price":min(float(c.iloc[-1])*1.015,level*1.035),"confirmed":False,
            "confirmed_at":(df1.ts.iloc[-1]+pd.Timedelta(hours=1)).isoformat(),"trend":"초기 안정",
            "early_probe":True,"observed_low":low,"rvol_1h":float(vol)}


def pattern_rr(row,df4,df1,ticker,checked_at,boundary):
    snap,why=rr_price_snapshot(ticker,pd.Timestamp(checked_at).tz_convert("UTC"),boundary)
    if snap is None:
        return {"status":"unverified","reason":why}
    decision={**row,"live_price":snap["price"]}
    if not pattern_pre(decision):
        return {"status":"excluded","reason":"패턴 1차 선별 미충족"}
    confirmed,forming,why,unknown=pattern_evaluate(decision,df4,df1,checked_at,snap["price"])
    if unknown: return {"status":"unverified","reason":why}
    plans={}
    observed=[]
    def graded(pat, confirm):
        # 관찰도 구조 수치가 나오면 표시. 확인 전에는 절대 현재가 신호로 분류하지 않음.
        decision2={**decision,"h4_up":True}
        result=rr_plan(decision2,df4,ticker,checked_at,boundary,gate=pattern_pre,pattern=pat,
                       min_rr=PATTERN_MIN_RR,df1=df1)
        result["pattern"]=pat
        old=result["status"]
        if old in ("current","waiting"):
            plan=result[old]
            if confirm and plan["rr"]>=2-1e-9:
                result["signal_grade"]="S" if plan["rr"]>=3-1e-9 else "A"
            else:
                result["status"]="watch" if confirm and old=="current" else "forming"
                result[result["status"]]=plan
                result["signal_grade"]="B"
                result["reason"]="1.5~2R 관찰" if confirm else pat.get("reason","반등 확인 전")
        else:
            result["status"]="forming"
            result["signal_grade"]="B"
            result["reason"]=result.get("reason") or pat.get("reason") or "구조 손익비 미충족"
        return result
    for pat in confirmed:
        result=graded(pat,True)
        plans[pat["type"]]=result
        observed.append(result)
    for pat in forming:
        if pat["type"] not in plans:
            observed.append(graded(pat,False))
    # 기존 S/A 또는 확정 B/대기보다 우선하지 않는 초기 반등 B 관찰.
    if not any(x.get("status") in ("current","waiting","watch") for x in observed):
        probe=swing_early_probe(decision,df4,df1,checked_at,snap["price"])
        if probe:
            experimental=rr_plan({**decision,"h4_up":True},df4,ticker,checked_at,boundary,
                                 gate=pattern_pre,pattern=probe,min_rr=PATTERN_MIN_RR,df1=df1)
            if experimental.get("status")=="current":
                experimental.update(status="watch",watch=experimental["current"],pattern=probe,signal_grade="B",
                                    reason="초기 반등 실험 관찰 · 4H/1H 확정 신호 아님")
                observed.append(experimental)
    if not observed: return {"status":"excluded","reason":why}
    priority={"current":4,"waiting":3,"watch":2,"forming":1}
    def key(r):
        plan=r.get(r["status"]) or {}
        return (priority.get(r["status"],0),finite(plan.get("rr"),0),-abs(snap["price"]/r["pattern"]["level"]-1))
    best=dict(max(observed,key=key))
    # 전략 검증용 독립 확인 계획. 관찰/대기 종목은 가상 진입 대상이 아님.
    best["strategy_plans"]=plans
    return best


def rr_rank(results, status):
    rows = [r for r in results if r.get("rr_strategy",{}).get("status") == status]
    key = "current" if status == "current" else "waiting"
    if status == "waiting":
        # 최대 허용 진입가에 얼마나 가까운지 우선. RR 역산 값의 부동소수점 오차로 순위 결정하지 않음.
        return sorted(rows,key=lambda r:(1-r["rr_strategy"]["waiting"]["entry_max"]/r["rr_strategy"]["live_price"],
                                         -r["daily_score"],-r["score"],r["market"]))
    return sorted(rows,key=lambda r:(r["rr_strategy"][key]["rr"],r["daily_score"],r["score"]),reverse=True)


def rr_line(row, status):
    data = row["rr_strategy"]
    key = "current" if status == "current" else "waiting"
    plan = data[key]
    label = ("관찰 현재가 ★ 3R 이상" if plan["rr"]>=3 else "관찰 현재가") if key == "current" else "눌림목 재검증 구간"
    entry = rr_price_text(plan["entry"]) if key == "current" else (
        rr_price_text(plan["entry_min"])+"~"+rr_price_text(plan["entry_max"]))
    local_time=pd.Timestamp(data["live_timestamp"]).tz_convert(TZ).strftime("%m/%d %H:%M KST")
    return (f'{row["market"]} | V7 {row["grade"]} {row["score"]}점 | PRO {row["pro_score"] if row["pro_score"] is not None else "N/A"}\n'
            f'  {label} {entry}원 | 조회 {rr_price_text(data["live_price"])}원'
            f' | 지지 {rr_price_text(data["support"])}원 | 손절 참고 {rr_price_text(plan["stop"])}원\n'
            f'  1차 저항 앞 {rr_price_text(plan["target1"])}원 | 2차 {rr_price_text(plan["target2"])}원'
            f' | 순손익비 1:{plan["rr"]:.2f} ({rr_quality(plan["rr"])}) | 가정 손실폭 {plan["risk_pct"]:.2f}% | 가정 수익폭 {plan["reward_pct"]:.2f}%\n'
            f'  이론 최대 진입가(손익비만) 2R {rr_price_text(plan["max_entry_2r"])}원 / 3R {rr_price_text(plan["max_entry_3r"])}원'
            f' | 체결 시각 {local_time}')


def rr_report(results, telegram=False):
    current,waiting = rr_rank(results,"current"),rr_rank(results,"waiting")
    scanned = sum(pattern_pre(r) for r in results)
    failed = {}
    for r in results:
        strategy = r.get("rr_strategy",{})
        if strategy.get("status") in ("excluded","unverified","forming") and pattern_pre(r):
            reason = strategy.get("reason") or "미확인"
            failed[reason] = failed.get(reason,0)+1
    lines = [f'패턴 1차 통과 {scanned}/{len(results)}개 | 현재가 {len(current)}개 / 대기 {len(waiting)}개',
             "순손익비 2R+ 확인 / 1.5~2R 관찰, 손절폭 1~5%; 수수료·슬리피지 각각 편도 0.05% 가정."]
    for label,rows,status in [("현재가 손익비 TOP 10",current,"current"),
                             ("눌림목 대기 TOP 10 (현재 매수 신호 아님)",waiting,"waiting")]:
        lines.append("\n"+label)
        if not rows:
            lines.append("조건 충족 없음")
        else:
            lines.extend(rr_line(r,status) for r in rows[:10])
    b=sum(r.get("rr_strategy",{}).get("status")=="watch" for r in results)
    forming=sum(r.get("rr_strategy",{}).get("status")=="forming" for r in results)
    lines.append(f"B 관찰 {b}개 / 확인 전 {forming}개")
    if failed:
        lines.append("제외 이유: "+", ".join(f"{k} {v}개" for k,v in sorted(failed.items(),key=lambda x:-x[1])))
    lines.append("목표가·손절가는 참고 구조이며 실제 체결/도달을 보장하지 않음. 대기 구간은 도달 시 재검증.")
    return "\n".join(lines)


def microstructure(row):
    market=row["market"]
    ob=api("/orderbook",{"markets":market})
    if ob:
        levels=ob[0].get("orderbook_units",[])[:5]
        if levels:
            bid=sum(z["bid_price"]*z["bid_size"] for z in levels)
            ask=sum(z["ask_price"]*z["ask_size"] for z in levels)
            row["book_bid_share"]=finite(ratio(bid,bid+ask)*100)
            b,a=levels[0]["bid_price"],levels[0]["ask_price"]
            row["spread_pct"]=finite(100*(a-b)/((a+b)/2))
    trades=api("/trades/ticks",{"market":market,"count":100})
    bid=sum(t["trade_price"]*t["trade_volume"] for t in trades if t.get("ask_bid")=="BID")
    ask=sum(t["trade_price"]*t["trade_volume"] for t in trades if t.get("ask_bid")=="ASK")
    row["recent_buy_share"]=finite(ratio(bid,bid+ask)*100)


def live_fields(row,ticker,boundary):
    if not ticker:
        return
    stamp=finite(ticker.get("timestamp"))
    if stamp is None:
        return
    t=pd.to_datetime(stamp,unit="ms",utc=True)
    trade_stamp=finite(ticker.get("trade_timestamp"),stamp)
    trade_time=pd.to_datetime(trade_stamp,unit="ms",utc=True)
    if t.floor("D")!=boundary or trade_time.floor("D")!=boundary:
        return  # 일봉 경계를 넘은 실시간 데이터는 다음 실행에서 처리
    elapsed=(t-boundary).total_seconds()/3600
    p=finite(ticker.get("trade_price"))
    volume=finite(ticker.get("acc_trade_volume"))
    expected=row["avg_volume"]*elapsed/24
    row["live_price"]=p
    row["live_change"]=finite(pct(p,row["price"])) if p and row["price"]>0 else None
    # 적어도 2시간 진행 후, 균일 시간분포 가정으로 계산하는 참고용 속도
    row["live_pace"]=finite(ratio(volume,expected)) if elapsed>=2 and volume is not None and expected>0 else None
    row["live_volume_ratio"]=finite(ratio(volume,row["avg_volume"])) if volume is not None and row["avg_volume"]>0 else None
    row["live_hours"]=round(elapsed,2)
    row["live_timestamp"]=t.isoformat()


def clean_json(value):
    if isinstance(value,dict):
        return {str(k):clean_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [clean_json(v) for v in value]
    if hasattr(value,"item"):
        return clean_json(value.item())
    if isinstance(value,float) and not math.isfinite(value):
        return None
    return value


def atomic_json(path,obj):
    path=Path(path)
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        json.dump(clean_json(obj),f,ensure_ascii=False,indent=2,allow_nan=False)
    os.replace(tmp,path)


def load_history():
    if not HISTORY_FILE.exists():
        return {}
    with HISTORY_FILE.open(encoding="utf-8") as f:
        h=json.load(f)
    if not isinstance(h,dict):
        raise ValueError("이력 파일 형식 오류: 기존 파일을 덮어쓰지 않음")
    return h


def update_history(history,results,markets,now,boundary,healthy):
    if not healthy:
        return {"first":False,"new_a":[],"dropped_a":[],"grade_changes":[],"removed":[],
                "daily_updated":False,"warning":"일부 데이터 누락으로 이력 갱신 보류"}
    baseline=history.get("v8_boundary")
    current={r["market"]:{"grade":r["grade"],"score":int(r["score"]),
                          "price":r["price"],"daily_score":r["daily_score"],
                          "asof":r["asof"]} for r in results}
    previous=history.get("latest",{}) if baseline else {}
    active=set(markets)
    # 분석 실패/누락은 A등급 이탈로 오인하지 않음. 실제 상장폐지는 별도 표시.
    new_a=sorted(m for m,r in current.items() if r["grade"]=="A" and
                 previous.get(m,{}).get("grade")!="A") if baseline else []
    dropped=sorted(m for m,r in current.items() if r["grade"]!="A" and
                   previous.get(m,{}).get("grade")=="A")
    removed=sorted(set(previous)-active)
    transitions=[]
    score_changes=[]
    for m,r in sorted(current.items()):
        old=previous.get(m)
        if old and (old.get("grade")!=r["grade"] or old.get("score")!=r["score"]):
            item={"market":m,"from":old.get("grade"),"to":r["grade"],
                  "old_score":old.get("score"),"new_score":r["score"]}
            score_changes.append(item)
            if item["from"]!=item["to"]:
                transitions.append(item)
    if not baseline and history.get("latest"):
        history["v7_snapshot"]=history["latest"]
    merged={m:r for m,r in previous.items() if m in active}
    merged.update(current)
    changed=not baseline or baseline!=boundary.isoformat() or merged!=previous
    if changed:
        record={"time":now.isoformat(),"boundary":boundary.isoformat(),"new_a":new_a,
                "dropped_a":dropped,"grade_changes":transitions,"score_changes":score_changes,
                "removed":removed}
        history["v8_events"]=(history.get("v8_events",[])+[record])[-180:]
        history["latest"]=merged
        history["v8_boundary"]=boundary.isoformat()
        history["updated_at"]=now.isoformat()
    return {"first":not baseline,"new_a":new_a,"dropped_a":dropped,
            "grade_changes":transitions,"removed":removed,"daily_updated":changed,"warning":None}


def tag(flag):
    return "N/A" if flag is None else "상승" if flag else "비상승"


def rank_key(x):
    return (x["daily_score"],x["score"],x["volume_ratio"],x["market"])


def clean_candidate(r):
    return (r["liquid"] and not r["overheat"] and r["risk_ok"]
            and not r["warning"] and r.get("h1_up") is True and r.get("h4_up") is True
            and r["pro_score"] is not None and r["pro_score"]>=70)


def row_line(r):
    pr="N/A" if r.get("pro_score") is None else f'{r["pro_score"]}/100 {r["pro_grade"]}'
    flags=[]
    if r.get("warning"): flags.append("거래소 주의")
    if not r["liquid"]: flags.append("저유동성")
    if r["overheat"]: flags.append("추격 주의")
    if not r["risk_ok"]: flags.append("변동성/손절폭 주의")
    return (f'{r["market"]} | V7 {r["grade"]} {r["score"]}점 | 일봉 {r["daily_score"]}/85 | PRO {pr}'
            + (" | "+", ".join(flags) if flags else ""))


def details(r):
    price=f'{format_price(r["price"])}원'
    live=r.get("live_price")
    if live is not None:
        price+=f' / 장중 {format_price(live)}원 ({fnum(r.get("live_change"),1,"%")})'
    return (f'{row_line(r)}\n  가격 {price} | RSI {fnum(r["rsi_advanced"])} | MFI {fnum(r["mfi"])} | CMF {fnum(r["cmf"],3)}'
            f' | 거래량 {fnum(r["volume_ratio"],2,"배")} | 장중 거래량 속도 {fnum(r.get("live_pace"),2,"배")}\n'
            f'  1H {tag(r.get("h1_up"))} / 4H {tag(r.get("h4_up"))} / 주봉 {tag(r["week_up"])}'
            f' | BTC 상대강도 7일 {fnum(r["rs7"],1,"%")} / 20일 {fnum(r["rs20"],1,"%")} | ADX {fnum(r["adx"])}\n'
            f'  Supertrend {tag(r["supertrend"])} | 일목 {tag(r["cloud_up"])} | 수렴 {"예" if r["squeeze"] else "아니오"}'
            f' | RSI/MACD 다이버전스 {r["rsi_div"]}/{r["macd_div"]} | StochRSI {fnum(r["stoch_k"])}\n'
            f'  VWAP20 {fnum(r["vwap20"],4)} | CCI {fnum(r["cci"])} | ROC10 {fnum(r["roc10"],1,"%")} | Williams %R {fnum(r["williams_r"])}'
            f' | 피보나치 50/61.8% {fnum(r["fib50"],4)}/{fnum(r["fib618"],4)}\n'
            f'  ATR 손절 참고 {format_price(r["stop_price"])}원 (-{fnum(r["stop_percent"],1,"%")})'
            f' | 이전 고가 저항 {fnum(r["resistance"],4)} | 기존 일봉 참고 손익비 {fnum(r["rr"],2)}'
            f' | 4H 근사 매물대 {fnum(r.get("profile_poc"),4)}\n'
            f'  호가 매수잔량 비중 {fnum(r.get("book_bid_share"),1,"%")} | 최근 100체결 매수대금비중 {fnum(r.get("recent_buy_share"),1,"%")} | 스프레드 {fnum(r.get("spread_pct"),3,"%")}')


def telegram_text(now,boundary,context,results,change,coverage):
    order=sorted(results,key=rank_key,reverse=True)
    a=sorted([r for r in order if r["grade"]=="A"],key=lambda r:r["score"],reverse=True)
    pros=sorted([r for r in order if r["pro_score"] is not None],key=lambda r:r["pro_score"],reverse=True)
    eligible=[r for r in pros if clean_candidate(r)]
    oversold=sorted([r for r in order if finite(r["rsi_advanced"],100)<=30],key=lambda r:r["rsi_advanced"])
    def short(r):
        return (f'{r["market"][4:]} V7 {r["score"]} / PRO {r["pro_score"] if r["pro_score"] is not None else "N/A"}'
                f' | RSI {fnum(r["rsi_advanced"])} | RVOL {fnum(r["volume_ratio"],1,"x")}'
                + (" | 과열" if r["overheat"] else "") + (" | 주의" if r["warning"] else ""))
    def section(name,items):
        return [name,*([short(r) for r in items[:5]] or ["없음"])]
    lines=["📡 UPBIT PRO SCANNER V10",now.strftime("%m/%d %H:%M KST"),
           f'확정 기준: {boundary.tz_convert(TZ).strftime("%m/%d %H:%M")} 마감',
           f'BTC {context[0]} | {coverage} | PRO 확인 {len(pros)}개',
           f'A등급 {len(a)}개 | 진입 조건 확인 {len(eligible)}개']
    if change["warning"]:
        lines.append("⚠️ "+change["warning"])
    elif change["first"]:
        lines.append("V8 기준점 저장(V7 이력 보존)")
    else:
        lines.extend(["신규 A: "+(", ".join(change["new_a"][:12]) or "없음"),
                      "A 이탈: "+(", ".join(change["dropped_a"][:12]) or "없음"),
                      "등급 변경: "+str(len(change["grade_changes"]))+"개"])
        lines.extend(f'{z["market"][4:]} {z["from"]}({z["old_score"]})→{z["to"]}({z["new_score"]})' for z in change["grade_changes"][:8])
    lines.extend(section("\n🏆 V7 A등급 TOP 5",a))
    lines.extend(section("\n⭐ PRO TOP 5 (확인된 종목만)",pros))
    for r in pros[:5]:
        lines.append(f'{r["market"][4:]} 상세: {format_price(r["price"])}원 | MFI {fnum(r["mfi"])} | CMF {fnum(r["cmf"],2)}'
                     f' | 1H {tag(r.get("h1_up"))} / 4H {tag(r.get("h4_up"))} | RS7 {fnum(r["rs7"],1,"%")}'
                     f' | 손절 참고 {format_price(r["stop_price"])}원(-{fnum(r["stop_percent"],1,"%")}) | 기존 일봉 손익비 {fnum(r["rr"],2)}')

    lines.extend(section("\n🔎 고급 진입 관찰 후보",eligible))
    lines.extend(section("\n📈 상승 초기", [r for r in eligible if r["rising_early"]]))
    lines.extend(section("\n돌파 관찰", [r for r in eligible if r["breakout"]]))
    lines.extend(section("\n눌림목 관찰", [r for r in eligible if r["pullback"]]))
    lines.extend(section("\n📉 과매도 반등 의심", [r for r in order if r["oversold_rebound"]]))
    lines.extend(section("\nRSI 30 이하",oversold))
    live=sorted([r for r in order if finite(r.get("live_pace"),0)>=2],key=lambda r:r["live_pace"],reverse=True)
    lines.append("\n⚡ 장중 거래량 속도 (추정)")
    lines.extend([f'{r["market"][4:]} {fnum(r["live_pace"],1,"x")} | 장중변동 {fnum(r.get("live_change"),1,"%")}' for r in live[:5]] or ["없음/2시간 미경과"])
    lines.append("\n참고용 신호이며 매수 추천 아님. 장중 거래량 속도는 시간 균등 가정.")
    return "\n".join(lines)


def compact_report(now, boundary, context, results, change, coverage, mtf_total, mtf_errors):
    """1회 알림에 필요한 핵심 지표만. 모든 지표/전체 종목은 scan_latest.json에 유지."""
    def ticker(r):
        return r["market"].removeprefix("KRW-")
    def fmt_names(names, limit=5):
        names=[s.removeprefix("KRW-") for s in names]
        if not names:
            return "없음"
        return ", ".join(names[:limit])+(f" 외 {len(names)-limit}개" if len(names)>limit else "")
    order=sorted(results,key=rank_key,reverse=True)
    a=sorted([r for r in order if r["grade"]=="A"],key=lambda r:r["score"],reverse=True)
    b=sorted([r for r in order if r["grade"]=="B"],key=lambda r:r["score"],reverse=True)
    c=sum(r["grade"]=="C" for r in order)
    pros=sorted([r for r in order if r["pro_score"] is not None],key=lambda r:r["pro_score"],reverse=True)
    current,waiting=rr_rank(order,"current"),rr_rank(order,"waiting")
    rr_pass=sum(pattern_pre(r) for r in order)
    lines=[f'📡 UPBIT V10.6 | {now.strftime("%m/%d %H:%M")} KST',
           f'일봉 마감 {boundary.tz_convert(TZ).strftime("%m/%d %H:%M")} | BTC {context[0]}',
           f'{coverage} | PRO {len(pros)}/{mtf_total} | 상세 오류 {mtf_errors}',
           f'A {len(a)} / B {len(b)} / C {c}']
    if change.get("warning"):
        lines.append("⚠️ "+change["warning"])
    elif change.get("first"):
        lines.append("이력 기준점 저장")
    else:
        lines.append(f'신규 A: {fmt_names(change["new_a"])} | 이탈: {fmt_names(change["dropped_a"])}')
        lines.append(f'등급 변경 {len(change["grade_changes"])}개 | 거래지원 종료/목록 제외 {len(change["removed"])}개')
    lines.append("")
    b_watch=sorted([r for r in order if r.get("rr_strategy",{}).get("status")=="watch"],
                   key=lambda r:finite(r["rr_strategy"]["watch"].get("rr"),0),reverse=True)
    forming=[r for r in order if r.get("rr_strategy",{}).get("status")=="forming"]
    s_count=sum(r["rr_strategy"].get("signal_grade")=="S" for r in current)
    lines.append(f'🎯 손절폭 1~5% | 선별 {rr_pass}개 | S {s_count} / A {len(current)-s_count} / B {len(b_watch)} / 대기 {len(waiting)} / 추가관찰 {len(forming)}')
    def rr_short(r,status):
        strategy=r["rr_strategy"]
        plan=strategy[status]
        entry=rr_price_text(plan["entry"]) if status in ("current","watch") else (
            rr_price_text(plan["entry_min"])+"~"+rr_price_text(plan["entry_max"]))
        wait_note="(상단 기준)" if status=="waiting" else ""
        return (f'{ticker(r)} | {strategy.get("signal_grade","-")} {strategy.get("pattern",{}).get("name","구조 확인")} | 현재 {rr_price_text(strategy["live_price"])}원'
                f' | 진입가 {entry}원 | 손절가 {rr_price_text(plan["stop"])}원'
                f' | 목표가 {rr_price_text(plan["target1"])}원 | 손절폭 -{fnum(plan["risk_pct"],2,"%")}{wait_note}'
                f' | RR 1:{plan["rr"]:.2f} ({rr_quality(plan["rr"])})'
                + (" | 초기 반등 실험·추가 확인" if strategy.get("pattern",{}).get("early_probe") else ""))
    if not current and not waiting:
        lines.append("S/A 현재가 확인 신호 없음 (2R+)")
        if not rr_pass:
            lines.append("패턴 1차 선별 통과 없음")
    else:
        lines.append("현재가 TOP 3 (참고 진입가):")
        lines.extend([rr_short(r,"current") for r in current[:3]] or ["없음"])
        lines.append("눌림목 대기 TOP 3 (재검증 필요):")
        lines.extend([rr_short(r,"waiting") for r in waiting[:3]] or ["없음"])
    if b_watch:
        lines.append("B 관찰 (1.5R+ / 초기 반등 실험 포함, S/A 아님):")
        lines.extend(rr_short(r,"watch") for r in b_watch[:3])
    if forming:
        forming.sort(key=lambda r: abs(finite(r.get("live_price"),r["price"])/max(finite(r["rr_strategy"].get("pattern",{}).get("level"),r["price"]),1e-20)-1))
        lines.append("추가 관찰 TOP 3 (지지/돌파 기준 근접순):")
        for r in forming[:3]:
            st=r["rr_strategy"]; pat=st.get("pattern",{})
            pl=st.get("forming")
            rowtext=f'{ticker(r)} | {pat.get("name","패턴")} | 지지/기준 {rr_price_text(pat.get("level"))}원'
            if pl:
                rowtext+=f' | 참고 진입 {rr_price_text(pl.get("entry"))} / 손절 {rr_price_text(pl.get("stop"))} | RR {pl["rr"]:.2f}'
            lines.append(rowtext+f' | {st.get("reason","확인 대기")}')
    if rr_pass:
        failed={}
        for r in order:
            strategy=r.get("rr_strategy",{})
            if strategy.get("status") in ("excluded","unverified","forming") and pattern_pre(r):
                why=strategy.get("reason") or "미확인"
                failed[why]=failed.get(why,0)+1
        if failed:
            lines.append("주요 제외: "+", ".join(f"{k}({v})" for k,v in sorted(failed.items(),key=lambda x:-x[1])[:4]))
    lines.extend(["","⭐ 주요 관찰 종목 (A/B + PRO 상위, 중복 제외)"])
    # A 최대 3, PRO 최대 3, B 최대 3을 순서대로 합치되 종목당 1회만 출력.
    seen=set()
    rr_displayed={r["market"] for r in current[:3]+waiting[:3]+b_watch[:3]+forming[:3]}
    shown=[]
    for r in a[:3]+pros[:3]+b[:3]:
        if r["market"] in seen or r["market"] in rr_displayed:
            continue
        seen.add(r["market"])
        shown.append(r)
        if len(shown)>=6:
            break
    for r in shown:
        pr=r.get("pro_score")
        flags=[]
        if r.get("warning"): flags.append("거래소 주의")
        if r.get("overheat"): flags.append("추격 주의")
        if not r.get("risk_ok",False): flags.append("일봉 ATR 주의")
        if not r.get("liquid",False): flags.append("저유동성")
        live=finite(r.get("live_price"))
        price=rr_price_text(live if live is not None and live>0 else r["price"])
        time_label="장중" if live is not None and live>0 else "종가"
        strategy=r.get("rr_strategy",{})
        status=strategy.get("status")
        plan=strategy.get(status) if status in ("current","waiting","watch") else None
        if plan:
            entry=rr_price_text(plan["entry"]) if status in ("current","watch") else rr_price_text(plan["entry_min"])+"~"+rr_price_text(plan["entry_max"])
            plan_text=f' | {"대기 진입가" if status=="waiting" else "참고 진입가"} {entry}원 | 손절가 {rr_price_text(plan["stop"])}원 | -{fnum(plan["risk_pct"],2,"%")}{"(상단)" if status=="waiting" else ""} | RR 1:{plan["rr"]:.2f} ({rr_quality(plan["rr"])})'
        else:
            plan_text=" | 진입가·손절가: 조건 미충족"
        lines.append(f'{ticker(r)} | V7 {r["grade"]}{r["score"]} / PRO {pr if pr is not None else "N/A"}'
                     f' | {time_label} {price}원 | RSI {fnum(r["rsi_advanced"])} | 거래량 {fnum(r["volume_ratio"],1,"x")}'
                     + (" | "+", ".join(flags) if flags else "")+plan_text)
    if not shown:
        lines.append("별도 후보 없음" if not rr_displayed else "손익비 목록에 표시")
    live_a=sorted([r for r in order if r.get("live_grade")=="A"],key=lambda r:r["live_score"],reverse=True)
    oversold=sorted([r for r in order if finite(r["rsi_advanced"],100)<=30],key=lambda r:r["rsi_advanced"])
    candidates=[r for r in pros if clean_candidate(r)]
    lines.extend(["",f'고급 관찰 {len(candidates)}개: {fmt_names([r["market"] for r in candidates],3)}'])
    if live_a:
        lines.append("잠정 A(미확정): "+fmt_names([r["market"] for r in live_a],4))
    try:
        saved=watch_state_load().get("radar",{}).get("performance",{}).get("summary",{})
        parts=[]
        for k,label in (("prep","준비"),("early","초기"),("strong","강한")):
            item=saved.get(k,{})
            h=item.get("horizons",{}).get("60",{})
            if item.get("signals"):
                parts.append(f'{label} {h.get("positive",0)}/{h.get("measured",0)}(평균 {fnum(h.get("mean_net_pct"),2,"%")} / 대기 {h.get("pending",0)})')
        if parts: lines.append("급등 60분 비용후 상승 표본: "+" | ".join(parts)+" (가상 승률과 별도)")
    except Exception:
        pass
    lines.append("순손절폭은 비용 가정 포함. 가격·손익비 참고용; 대기 구간 재검증. 상세: scan_latest.json")
    return "\n".join(lines)


def send_telegram(message):
    token=os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id=os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("텔레그램 비밀키 미설정: 전송 생략")
        return False
    # Telegram 4096자 제한보다 작게 줄 단위 분할. 비밀키/URL 절대 출력하지 않음.
    parts=[]
    current=""
    for line in message.splitlines():
        if len(current)+len(line)+1>3500:
            parts.append(current)
            current=""
        current+=line+"\n"
    if current:
        parts.append(current)
    for i,part in enumerate(parts):
        try:
            data=urlencode({"chat_id":chat_id,"text":part,"disable_web_page_preview":"true"}).encode()
            req=Request(f"https://api.telegram.org/bot{token}/sendMessage",data=data,method="POST")
            with urlopen(req,timeout=20) as r:
                if not json.load(r).get("ok"):
                    print("텔레그램 응답 실패")
                    return False
            if i+1<len(parts):
                time.sleep(1)
        except Exception:
            print("텔레그램 전송 실패: 비밀키/채팅방 설정 또는 네트워크 확인")
            return False
    print("텔레그램 전송 성공")
    return True

def provisional(row,df,ticker,boundary):
    # 장중 캔들로 계산한 V7 참고 점수. 시간 보정 거래량은 별도로만 사용.
    if not ticker or row.get("live_price") is None or row.get("live_hours",0)<2:
        return
    fields={"opening_price":"opening_price","high_price":"high_price","low_price":"low_price",
            "trade_price":"trade_price","candle_acc_trade_volume":"acc_trade_volume",
            "candle_acc_trade_price":"acc_trade_price"}
    partial={k:finite(ticker.get(v)) for k,v in fields.items()}
    if any(v is None for v in partial.values()) or partial["trade_price"]<=0 or partial["low_price"]<=0:
        return
    partial["ts"]=boundary
    frame=pd.concat([df.tail(199),pd.DataFrame([partial])],ignore_index=True)
    result=analyze(row["market"],frame)
    if result:
        row["live_score"]=int(result["score"])
        row["live_grade"]=result["grade"]


def replay(frames,days,boundary):
    # 현 KRW 마켓 표본의 과거 확정 일봉 리플레이. 신호일 종가 평가, 다음날 시가 진입.
    # 겹치는 신호를 독립 표본으로 계산: 포트폴리오 수익률은 아님.
    horizons=(1,3,7,14)
    strategies=("V7_A","V7_진입후보","V7_기타")
    returns={s:{h:[] for h in horizons} for s in strategies}
    signals={s:0 for s in strategies}
    start=boundary-pd.Timedelta(days=days)
    used_markets=0
    for market,df in frames.items():
        if len(df)<201:
            continue
        used_markets+=1
        indexed=df.set_index("ts")
        for i in range(199,len(df)):
            t=df.ts.iloc[i]
            if t<start:
                continue
            # 200개 연속 일봉을 요구하여 MA200 산정과 실제 날짜를 일치시킴.
            hist=df.iloc[i-199:i+1]
            if hist.ts.iloc[-1]-hist.ts.iloc[0]!=pd.Timedelta(days=199):
                continue
            result=analyze(market,hist)
            if result is None:
                continue
            groups=[]
            if result["grade"]=="A":
                groups.append("V7_A")
            if result["entry"]=="진입 후보":
                groups.append("V7_진입후보")
            if result["grade"]!="A" and result["entry"]!="진입 후보":
                groups.append("V7_기타")
            entry=t+pd.Timedelta(days=1)
            if entry not in indexed.index:
                continue
            entry_price=float(indexed.loc[entry,"opening_price"])
            for s in groups:
                signals[s]+=1
                for h in horizons:
                    end=t+pd.Timedelta(days=h)
                    if end not in indexed.index:
                        continue
                    exit_price=float(indexed.loc[end,"trade_price"])
                    # 양방향 수수료/마찰 비용을 각각 0.05%로 가정.
                    ret=100*((exit_price*(1-0.0005))/(entry_price*(1+0.0005))-1)
                    returns[s][h].append(ret)
    report={"lookback_days":days,"market_count":used_markets,
            "note":"현재 상장 마켓만 사용(생존편향), 200개 연속 일봉 필요. 다음 일봉 시가→해당 일봉 종가, 왕복 가정 비용 약 0.1%, 슬리피지 미반영. PRO/장중/호가/V8.1 손익비 전략 검증 아님. 표본은 서로 중첩될 수 있음.",
            "results":{}}
    for s,by_h in returns.items():
        report["results"][s]={"signals_with_entry":signals[s],"horizons":{}}
        for h,vals in by_h.items():
            report["results"][s]["horizons"][h]={"n":len(vals),
                "avg_return_pct":sum(vals)/len(vals) if vals else None,
                "median_return_pct":float(pd.Series(vals).median()) if vals else None,
                "positive_pct":100*sum(x>0 for x in vals)/len(vals) if vals else None}
    return report


def report_backtest(report):
    print("\n========== 과거 일봉 검증 ==========")
    print(report["note"])
    for s,group in report["results"].items():
        print(s,"다음날 진입 가능 신호:",group["signals_with_entry"])
        for h,stats in group["horizons"].items():
            print(f'  {h}일 | 표본 {stats["n"]} | 평균 {fnum(stats["avg_return_pct"],2,"%")} | 중앙값 {fnum(stats["median_return_pct"],2,"%")} | 플러스 비중 {fnum(stats["positive_pct"],1,"%")}')
    atomic_json("backtest_report.json",report)


def run(backtest_days=0, no_telegram=False, verbose=False):
    now=datetime.now(TZ)
    boundary=day_boundary(now)
    print("="*65)
    print("UPBIT PRO SCANNER V10.6")
    print("실행:",now.isoformat(),"| 확정 일봉 마감:",boundary.tz_convert(TZ).isoformat(),flush=True)
    history=load_history()  # 손상된 JSON은 중단하고 원본을 보존
    markets,warnings=markets_and_warnings()
    if not markets:
        raise APIError("KRW 마켓 없음")
    print("검색 대상:",len(markets),flush=True)
    try:
        ticker=ticker_map(markets)
    except APIError as e:
        if "IP 차단" in str(e): raise
        ticker={}
        print("장중 시세 조회 실패: 확정 일봉 분석만 계속")
    try:
        btc=candles("KRW-BTC",boundary,extra=bool(backtest_days))
        if btc.empty or btc.ts.iloc[-1]!=boundary-pd.Timedelta(days=1):
            btc=None
    except APIError as e:
        if "IP 차단" in str(e): raise
        btc=None
    context=market_context(btc)
    frames={}
    results=[]
    errors=short=stale=0
    for i,market in enumerate(markets,1):
        try:
            full=btc if market=="KRW-BTC" and btc is not None else candles(market,boundary,extra=bool(backtest_days))
            if len(full)<MIN_CANDLES:
                short+=1
            elif full.ts.iloc[-1]!=boundary-pd.Timedelta(days=1):
                stale+=1
                print("최신 확정 일봉 없음:",market)
            else:
                if backtest_days:
                    frames[market]=full
                df=full.tail(200).reset_index(drop=True)
                base=analyze(market,df)
                if base is None:
                    raise ValueError("가격 오류")
                row=advanced(df,base,btc,context,boundary)
                row["warning"]=bool(warnings.get(market,False))
                row.update(pattern_daily(df,btc))
                row["rr_ma5"]=float(df.trade_price.rolling(5).mean().iloc[-1])
                row["rr_daily_resistances"]=[v for _,v in confirmed_pivots(df,window=3,lookback=90)]
                row["rr_strategy"]={"status":"excluded","reason":"패턴 1차 선별 미충족"}
                live_fields(row,ticker.get(market),boundary)
                # 장중 계산은 별도 열; 확정 등급/점수/이력에는 미반영.
                provisional(row,df,ticker.get(market),boundary)
                results.append(row)
        except APIError as e:
            if "IP 차단" in str(e): raise
            errors+=1
            print("일봉 조회 오류:",market,str(e))
        except Exception as e:
            errors+=1
            print("분석 오류:",market,type(e).__name__)
        if i%(30 if verbose else 100)==0 or i==len(markets):
            print(f"일봉 진행 {i}/{len(markets)}",flush=True)
    if not results:
        raise RuntimeError("분석 성공 0건: 기존 이력 보존")
    order=sorted(results,key=rank_key,reverse=True)
    # 전체 일봉 공통 85점; 상위 40개 + V7 A 및 주요 장중/패턴 후보 일부 추가 확인.
    extra_candidates=(
        [r for r in order if r["grade"]=="A"]+
        [r for r in order if r["rising_early"]][:5]+
        [r for r in order if r["oversold_rebound"]][:5]+
        sorted([r for r in order if finite(r.get("live_pace"),0)>=2 and finite(r.get("live_change"),0)>0],
               key=lambda r:r["live_pace"],reverse=True)[:5]+
        [r for r in order if r["breakout"] or r["pullback"]][:5])
    # 손익비용 일봉 기준은 전체 분석 대상에 적용하고,
    # 통과한 종목은 PRO 순위와 무관하게 전부 4H 상세 확인.
    rr_candidates=[r for r in order if pattern_pre(r)]
    rr_candidates_set={r["market"] for r in rr_candidates}
    shortlist=list({r["market"]:r for r in order[:SHORTLIST]+extra_candidates+rr_candidates}.values())
    rr_frames={}; all_mtf={}
    print("상승 MA 패턴 1차 선별 통과:",len(rr_candidates),flush=True)
    print("다중시간봉 상세 확인:",len(shortlist),flush=True)
    mtf_errors=0
    for i,row in enumerate(shortlist,1):
        try:
            frame4,frame1=enrich_mtf(row,datetime.now(TZ),include_h1=True)
            all_mtf[row["market"]]=(frame4,frame1)
            if row["market"] in rr_candidates_set:
                rr_frames[row["market"]]=(frame4,frame1)
        except APIError as e:
            if "IP 차단" in str(e): raise
            mtf_errors+=1
        except Exception:
            mtf_errors+=1
        if i%(10 if verbose else 20)==0 or i==len(shortlist):
            print(f"상세 진행 {i}/{len(shortlist)}",flush=True)
    pros=sorted([r for r in order if r["pro_score"] is not None],key=lambda r:r["pro_score"],reverse=True)
    for row in pros[:MICRO_LIMIT]:
        try:
            microstructure(row)
        except APIError as e:
            if "IP 차단" in str(e): raise
            print("호가/체결 조회 실패:",row["market"])
        except Exception:
            print("호가/체결 조회 실패:",row["market"])
    # 최신 체결 기준으로 손익비 재평가. 확정 일봉 또는 4H 경계를
    # 넘어갔으면 다음 스캔으로 미뤄 서로 다른 시점의 지표를 섞지 않음.
    refresh_now=datetime.now(TZ)
    for row in rr_candidates:
        if row["market"] not in rr_frames: continue
        frame4,frame1=rr_frames[row["market"]]
        try:
            updated=refresh_crossed_frames(row["market"],frame4,frame1,refresh_now)
            if 240 in updated: row["h4_up"],frame4=updated[240]
            if 60 in updated: row["h1_up"],frame1=updated[60]
            rr_frames[row["market"]]=(frame4,frame1)
            all_mtf[row["market"]]=(frame4,frame1)
        except APIError as e:
            if "IP 차단" in str(e): raise
            print("시간 경계 재조회 실패:",row["market"])
    rr_ticks={}
    if rr_candidates:
        try:
            rr_ticks=ticker_map([r["market"] for r in rr_candidates])
        except APIError as e:
            if "IP 차단" in str(e): raise
            print("손익비 현재가 재조회 실패: 손익비 알림 보류")
    rr_checked_at=datetime.now(TZ)
    for row in rr_candidates:
        try:
            frame4,frame1=rr_frames.get(row["market"],(None,None))
            row["rr_strategy"]=pattern_rr(row,frame4,frame1,rr_ticks.get(row["market"]),rr_checked_at,boundary)
        except Exception as e:
            row["rr_strategy"]={"status":"excluded","reason":"손익비 계산 오류"}
            print("손익비 계산 오류:",row["market"],type(e).__name__)
    healthy=(len(results)/len(markets)>=0.85 and (errors+stale)/len(markets)<=0.05)
    change=update_history(history,results,markets,now,boundary,healthy)
    if not healthy:
        print("경고:",change["warning"])
    if not healthy:
        # 전체 분석 신뢰도 낮으면 현재/대기 후보를 알림에서 제외.
        for row in rr_candidates:
            row["rr_strategy"]={"status":"excluded","reason":"전체 스캔 데이터 부족"}
    coverage=f"{len(results)}/{len(markets)}개 일봉 (오류 {errors}, 부족 {short}, 누락 {stale})"
    try:
        short4h=s10_run(no_telegram,all_mtf,(markets,warnings),results,notify=False)
    except APIError as e:
        if "IP 차단" in str(e): raise
        short4h=None; print("V10 단기 스윙 조회 보류")
    except Exception as e:
        short4h=None; print("V10 단기 스윙 확인 보류:",type(e).__name__)
    legacy=compact_report(now,boundary,context,results,change,coverage,len(shortlist),mtf_errors)
    summary=s10_summary(short4h,limit=3)+"\n\n--- 기존 일봉/다중시간봉 전략 (내부 기록) ---\n"+legacy
    print("\n"+summary)
    if verbose:
        print("\n========== 분석 통계 ==========")
        print(coverage,"| BTC 시장:",context[0],"| 상세 오류:",mtf_errors)
        print("V7 등급:",{g:sum(r["grade"]==g for r in results) for g in ("A","B","C","-")})
        print("PRO 점수 계산:",len(pros),"개 / 상세 대상",len(shortlist),"개")
        print("A등급 변화:",change)
        print("\n========== V8.1 구조적 손익비 검색 ==========")
        print(rr_report(results))
        sections=[
            ("V7 A등급",sorted([r for r in order if r["grade"]=="A"],key=lambda r:r["score"],reverse=True),10),
            ("V7 B등급",sorted([r for r in order if r["grade"]=="B"],key=lambda r:r["score"],reverse=True),5),
            ("V7 C등급",sorted([r for r in order if r["grade"]=="C"],key=lambda r:r["score"],reverse=True),5),
            ("PRO TOP",pros,10),
            ("고급 진입 관찰 후보",[r for r in pros if clean_candidate(r)],10),
            ("상승 초기",[r for r in order if r["rising_early"]],5),
            ("돌파",[r for r in order if r["breakout"]],5),
            ("눌림목",[r for r in order if r["pullback"]],5),
            ("매수 압력 증가",[r for r in order if positive(r["cmf"]) and finite(r["mfi"],0)>50 and r["volume_ratio"]>=1.2],5),
            ("과매도 반등",[r for r in order if r["oversold_rebound"]],5),
            ("RSI 30 이하",sorted([r for r in order if finite(r["rsi_advanced"],100)<=30],key=lambda r:r["rsi_advanced"]),10),
            ("추격 주의",[r for r in order if r["overheat"]],5),
            ("위험 경고",[r for r in order if r["warning"] or not r["risk_ok"] or not r["liquid"]],5)]
        for name,items,n in sections:
            print(f"\n========== {name} ({len(items)}개) ==========")
            for row in items[:n]:
                print(details(row))
            if not items:
                print("없음")
        live_a=sorted([r for r in order if r.get("live_grade")=="A"],key=lambda r:r["live_score"],reverse=True)
        print("\n========== 장중 잠정 A (확정 아님) ==========")
        for r in live_a[:10]:
            print(r["market"],r["live_score"],"점 | 장중 거래량 속도",fnum(r.get("live_pace"),2,"배"))
        if not live_a:
            print("없음/2시간 미경과")
    if backtest_days:
        report_backtest(replay(frames,backtest_days,boundary))
    if healthy and not no_telegram:
        try:
            paper_v93_enqueue(results,rr_checked_at)
        except Exception as e:
            print("가상검증 신호 기록 보류:",type(e).__name__)
    # 최신 전체 분석표: 확정 및 장중 지표를 구분된 키로 저장.
    atomic_json("scan_latest.json",{"version":"V10.6","published_at":datetime.now(TZ).isoformat(),"healthy":healthy,"main_alert_policy":{"grade":"S","net_rr_min":V105_MIN_RR,"risk_pct":[1,5],"confirmed_only":True,"observed_target_only":True},"rr_rules":{"min_ratio":RR_MIN,"observation_min_ratio":PATTERN_MIN_RR,"risk_min_pct":RR_RISK_MIN*100,"risk_max_pct":RR_RISK_MAX*100,"fee_per_side":RR_FEE,"slippage_per_side":RR_SLIPPAGE},"rr_checked_at":rr_checked_at.isoformat(),"run_at":now.isoformat(),
                "completed_day_end":boundary.isoformat(),"coverage":coverage,
                "market_context":context[0],"history_change":change,"short4h":short4h,"results":order})
    # 매 예약 실행에서 요약 전송, 같은 예약 slot 재실행만 생략. 수동 실행은 항상 전송.
    is_manual=os.getenv("GITHUB_EVENT_NAME","workflow_dispatch")!="schedule"
    # KST 09:10, 13:10, 19:10, 22:10 슬롯. 연속 실행/재시도로 중복 발송 방지.
    slot=f'{now.date()}-{max([h for h in (9,13,19,22) if h<=now.hour],default=0)}'
    # Main channel never receives the old comprehensive A/B/RSi output.
    # The legacy telegram_slot is ALSO the completed scheduled-scan checkpoint used by YAML recovery.
    # On a healthy no-signal scan mark complete without sending to avoid a full scan every 5 minutes.
    if no_telegram:
        print("텔레그램 생략 옵션")
    else:
        alert_state=watch_state_load()
        outcome=v105_daily_alerts(results if healthy else [],alert_state,datetime.now(TZ))
        swing_out=(short4h or {}).get("main_s_alerts",{})
        sent=outcome["sent"]+swing_out.get("sent",0)
        failed=outcome["failed"]+swing_out.get("failed",0)
        print(f"메인 S 알림 | 신규 전송 {sent} | 실패 {failed} | 재검증 제외 {outcome['stale']}",flush=True)
        if is_manual and not sent and not failed:
            # A deliberate /scan or Actions manual execution gets a short response, never old rankings.
            send_telegram(v105_report_note(datetime.now(TZ),healthy and short4h is not None,sent,failed))
        if v105_finish_slot(history,slot,healthy,is_manual,failed):
            print("정기 분석 완료 슬롯 기록 (신규 S가 없으면 무음)",flush=True)
    if healthy:
        atomic_json(HISTORY_FILE,history)
        print("이력 저장 완료:",HISTORY_FILE)
    elif HISTORY_FILE.exists():
        print("이전 이력 유지")
    else:
        raise RuntimeError("첫 스캔 데이터 부족: 기준점 저장 보류")
    print("\nV10.6 스캔 완료!")


# ============================================================
# V9 가상 자동매매: 공용 시세 조회만 사용, 실제 주문/API 키 없음.
# ============================================================
PAPER_STATE = Path("paper_state.json")
PAPER_REPORT = Path("paper_report.json")
PAPER_CAPITAL = 10_000_000
PAPER_NOTIONAL = 1_000_000
PAPER_MAX_POSITIONS = 5
PAPER_HOLD_DAYS = 7
PAPER_SIGNAL_AGE_MIN = 60
PAPER_STRATEGIES = {"A":"V7 A등급", "PRO":"PRO 70점 이상",
                    "RR2":"구조 손익비 2R+", "RR3":"구조 손익비 3R+"}


def rr_quality(r):
    v=finite(r)
    if v is None:
        return "미산정"
    return "최우수" if v>=4 else "매우 좋음" if v>=3 else "좋음" if v>=2 else "보통" if v>=1.5 else "나쁨"


def paper_new_state():
    return {"schema":1,"accounts":{
        key:{"cash":PAPER_CAPITAL,"positions":{},"closed":[],"day_key":None,
             "entered_today":[],"peak":PAPER_CAPITAL,"max_drawdown_pct":0.0}
        for key in PAPER_STRATEGIES},
        "last_signal":None,"last_report_day":None,"pending_alerts":[],"daily_equity":[],
        "notification_schema":1,"sent_alerts":{},"archived_legacy_alerts":[]}


def paper_load():
    if not PAPER_STATE.exists():
        return paper_new_state()
    data=json.loads(PAPER_STATE.read_text(encoding="utf-8"))
    if data.get("schema")!=1 or set(data.get("accounts",{}))!=set(PAPER_STRATEGIES):
        raise ValueError("가상계좌 이력 형식 오류: 기존 파일 보존")
    for a in data["accounts"].values():
        if not math.isfinite(a["cash"]) or a["cash"]< -1e-6:
            raise ValueError("가상계좌 현금 오류")
    return data


def paper_minute_bars(market, start, cutoff):
    # API 최대 200봉: 페이지를 역방향으로 조회하여 누락된 예약 실행도 복원.
    # 최대 12페이지를 넘는 공백은 임의로 건너뛰지 않고 해당 포지션 보류.
    before=cutoff
    frames=[]
    covered=False
    for _ in range(12):
        data=api("/candles/minutes/1",{"market":market,"count":200,"to":before.isoformat()})
        if not data:
            covered=bool(frames)
            break
        frame=candle_frame(data,before)
        if frame.empty or len(frame)!=len(data):
            raise APIError("분봉 응답 불완전")
        oldest=frame.ts.iloc[0]
        frames.append(frame)
        if oldest<=start or len(data)<200:
            covered=True
            break
        if oldest>=before:
            break
        before=oldest
    if not covered:
        raise APIError("분봉 조회 공백 또는 페이지 한도")
    combined=pd.concat(frames,ignore_index=True).sort_values("ts").drop_duplicates("ts")
    return combined[(combined.ts>=start)&(combined.ts<cutoff)].reset_index(drop=True)


def paper_candidates(snapshot, strategy):
    # 거래소 경보 / 유동성 부족 제외. A/PRO 기준 계좌는 지표 자체의 성과를 실험하기 위해
    # 과열을 별도로 거르지 않고, 순손실 3% 고정 비교용 가상 브래킷을 적용한다.
    rows=[r for r in snapshot.get("results",[]) if r.get("liquid") and not r.get("warning")
          and positive(r.get("live_price"))]
    if strategy=="A":
        return sorted([r for r in rows if r.get("grade")=="A"],key=lambda r:r["score"],reverse=True)[:5]
    if strategy=="PRO":
        return sorted([r for r in rows if finite(r.get("pro_score"),0)>=70],
                      key=lambda r:r["pro_score"],reverse=True)[:5]
    minimum=2 if strategy=="RR2" else 3
    selected=[]
    for r in rows:
        setup=r.get("rr_strategy",{})
        plan=setup.get("current")
        if setup.get("status")=="current" and plan and finite(plan.get("rr"),0)>=minimum:
            selected.append(r)
    return sorted(selected,key=lambda r:r["rr_strategy"]["current"]["rr"],reverse=True)[:5]


def paper_bracket(row,strategy,entry):
    # 실제 주문 신호가 아니라 비교를 위한 가상 가격 규칙.
    # A/PRO는 동일 3% 비용 포함 손실 기준과 2R/3R 목표,
    # RR2/RR3는 V8.3 구조적 목표/손절을 새 분봉 종가에서 재검증.
    if strategy in PAPER_V93_STRATEGIES:
        return paper_v93_bracket(row,entry)
    if not positive(entry):
        return None
    reference=finite(row.get("live_price"))
    if strategy in ("RR2","RR3"):
        reference=finite(row["rr_strategy"].get("live_price"))
    if not reference or abs(entry/reference-1)>0.02:
        return None # 스캔 이후 2% 이상 가격이 달라졌으면 다음 스캔까지 대기
    if strategy in ("A","PRO"):
        stop=entry*RR_BUY*(1-0.03)/RR_SELL
        target1=entry*RR_BUY*(1+0.06)/RR_SELL
        target2=entry*RR_BUY*(1+0.09)/RR_SELL
        return stop,target1,target2
    setup=row["rr_strategy"]
    plan=setup["current"]
    stop=finite(plan.get("stop"))
    target1=finite(plan.get("target1"))
    target2=finite(plan.get("target2"))
    if stop is None or target1 is None or not 0<stop<entry<target1:
        return None
    if entry<=max(finite(setup.get("support"),math.inf),finite(row.get("rr_ma5"),math.inf),finite(row.get("ma20"),math.inf)):
        return None
    rr,risk=rr_net(entry,stop,target1)
    required=2 if strategy=="RR2" else 3
    if rr is None or rr<required-1e-9 or not RR_RISK_MIN-1e-9<=risk<=RR_RISK_MAX+1e-9:
        return None
    if target2 is not None and target2<=target1:
        target2=None
    return stop,target1,target2


# ---- V10.6.1: 알림 전송과 가상매매 장부는 별개 ----
# 기존 저장 경로 및 schema=1 그대로. 전송 결과는 동일 장부에 보존한다.
PAPER_ALERT_DELAY_MIN=10
PAPER_ALERT_MAX_BATCH=10
PAPER_ALERT_BATCH_LIMIT=3200
PAPER_NOTICE_VERSION="V10.8.1"


def paper_alert_id(*parts):
    return hashlib.sha256(json.dumps(parts,ensure_ascii=False,separators=(",",":"),
                                    default=str).encode("utf-8")).hexdigest()[:32]


def paper_alert_stamp(value):
    t=pd.Timestamp(value)
    if pd.isna(t) or t.tzinfo is None:
        raise ValueError("가상알림 시간대/시각 없음")
    return t.tz_convert("UTC").isoformat()


def paper_prepare_alerts(state):
    """기존 문자열 대기열은 실제 전송 여부/고유 체결 ID 판별 불가.
    오래된 알림 재발송을 막기 위해 원문만 보관. 계좌·거래·큐는 절대 삭제하지 않음.
    신규 구조에서 이미 성공한 ID 및 대기 중 중복 ID 제거."""
    old=state.setdefault("pending_alerts",[])
    sent=state.setdefault("sent_alerts",{})
    archive=state.setdefault("archived_legacy_alerts",[])
    if not isinstance(old,list) or not isinstance(sent,dict) or not isinstance(archive,list):
        raise ValueError("가상매매 알림 장부 형식 오류: 기존 파일 보존")
    if state.get("notification_schema",1)!=1:
        raise ValueError("지원하지 않는 가상알림 형식: 기존 파일 보존")
    known={z["id"] for z in archive}
    seen=set(); pending=[]; count=0
    for z in old:
        if isinstance(z,str):
            aid=paper_alert_id("legacy",z)
            if aid not in known:
                archive.append({"id":aid,"body":z,"archived_at":paper_alert_stamp(datetime.now(TZ)),
                                "reason":"이전 문자열 형식, 발송 여부/체결 ID 미확인"})
                known.add(aid); count+=1
            continue
        if (not isinstance(z,dict) or any(k not in z for k in
            ("id","kind","body","occurred_at","observed_at","attempts")) or
            not isinstance(z["id"],str) or not isinstance(z["body"],str) or
            z["kind"] not in ("entry","exit","partial","decision") or
            not isinstance(z["attempts"],int) or z["attempts"]<0):
            raise ValueError("가상알림 대기 항목 오류: 기존 파일 보존")
        paper_alert_stamp(z["occurred_at"]); paper_alert_stamp(z["observed_at"])
        if z["id"] in sent or z["id"] in seen: continue
        seen.add(z["id"]); pending.append(z)
    state["pending_alerts"]=pending
    state["notification_schema"]=1
    if count: print(f"V10.6.1 이전 알림 {count}건 원문 보관 (중복 방지: 재전송하지 않음)",flush=True)
    return count


def paper_event(state,text,*,key,kind,occurred_at):
    aid=paper_alert_id(*key)
    pending=state.setdefault("pending_alerts",[])
    if aid in state.setdefault("sent_alerts",{}) or any(
            isinstance(z,dict) and z.get("id")==aid for z in pending):
        return False
    pending.append({"id":aid,"kind":kind,"body":text,"occurred_at":paper_alert_stamp(occurred_at),
                    "observed_at":paper_alert_stamp(datetime.now(TZ)),"attempts":0})
    return True


def paper_alert_render(z,now):
    t=pd.Timestamp(z["occurred_at"]); observed=pd.Timestamp(z["observed_at"])
    n=pd.Timestamp(now)
    if z["kind"] in ("exit","partial"):
        # 청산 기록은 분봉 시작 시각. 정확한 분 내 체결시각은 알 수 없으므로 구간으로 표시.
        confirmed=t+pd.Timedelta(minutes=1)
        when=f"청산 추정 분봉 {paper_report_time(t)}~{confirmed.tz_convert(TZ).strftime('%H:%M')} KST"
    elif z["kind"]=="entry":
        confirmed=t
        when=f"가상체결 {paper_report_time(t)} KST (완료 1분봉 종가)"
    else:
        confirmed=t
        when=f"판정 {paper_report_time(t)} KST"
    gap=max(0,int((n-confirmed).total_seconds()//60))
    found=max(0,int((observed-confirmed).total_seconds()//60))
    queued=max(0,int((n-observed).total_seconds()//60))
    notes=[]
    if gap>=PAPER_ALERT_DELAY_MIN:
        duration=(f"{gap//60}시간 {gap%60}분" if gap>=60 else f"{gap}분")
        reason=("과거 분봉 확인" if found>=PAPER_ALERT_DELAY_MIN and z["kind"] in ("exit","partial")
                else "발송 대기" if queued>=PAPER_ALERT_DELAY_MIN else "이전 처리 알림")
        notes.append(f"⏱ 지연 {duration} · "+reason)
    if found>=PAPER_ALERT_DELAY_MIN and queued>=PAPER_ALERT_DELAY_MIN:
        notes.append(f"확인 지연 {found}분 / 발송 대기 {queued}분")
    if z["attempts"]>0: notes.append(f"전송 재시도 #{z['attempts']}")
    return (z["body"]+"\n"+when+f" | 확인 {paper_report_time(observed)} KST"
            +("\n"+" · ".join(notes) if notes else ""))


def paper_flush_alerts(state,path):
    """각 전송은 한 Telegram 메시지 길이 이내. 성공 배치만 제거/ID 기록.
    GitHub 저장 전 중단이나 응답 유실은 완전한 exactly-once 보장을 할 수 없다."""
    for batch in range(3):
        if not state["pending_alerts"]: return True
        now=datetime.now(TZ)
        header=f"⚡ 가상매매 알림 {PAPER_NOTICE_VERSION} | 발송 {paper_report_time(now)} KST"
        chosen=[]; blocks=[]
        for z in state["pending_alerts"][:PAPER_ALERT_MAX_BATCH]:
            block=paper_alert_render(z,now)
            text=header+"\n\n"+"\n\n".join([*blocks,block])
            if len(text.encode("utf-16-le"))//2>PAPER_ALERT_BATCH_LIMIT:
                if not chosen:
                    print("가상 알림 한 건 길이 초과: 장부 보존, 발송 보류",flush=True)
                    return False
                break
            chosen.append(z); blocks.append(block)
        if not chosen: return True
        text=header+"\n\n"+"\n\n".join(blocks)
        # 전송 시도 자체도 먼저 저장. 전송 후 응답/저장 유실 가능성은 재시도 표시로 구분.
        for z in chosen:
            z["attempts"]+=1
            z["last_attempt_at"]=paper_alert_stamp(now)
        atomic_json(path,state)
        if not paper_send(text):
            print("가상매매 알림 전송 실패: 다음 실행에 지연/재시도 표시",flush=True)
            return False
        sent_at=paper_alert_stamp(datetime.now(TZ))
        for z in chosen: state["sent_alerts"][z["id"]]=sent_at
        del state["pending_alerts"][:len(chosen)]
        atomic_json(path,state)
        if state["pending_alerts"]: time.sleep(1.1)
    return not state["pending_alerts"]


def paper_display_price(value):
    """Display only, never change the exact stored entry, stop, target or fill.
    >=1 KRW: two decimals; sub-won assets: at least four decimals and four
    significant figures, preserving tiny nonzero prices instead of showing zero."""
    v=finite(value)
    if not positive(v): return "미확인"
    d=Decimal(str(v))
    if d.adjusted()<-12: return f"{v:.4g}"
    places=2 if v>=1 else max(4,3-d.adjusted())
    with localcontext() as ctx:
        ctx.prec=max(28,d.adjusted()+places+5)
        rounded=d.quantize(Decimal(1).scaleb(-places),rounding=ROUND_HALF_UP)
    return f"{rounded:,.{places}f}".rstrip("0").rstrip(".")


def paper_reference_return(entry,level):
    """Net return relative to the original reference entry, after both modeled costs."""
    entry=finite(entry); level=finite(level)
    if not positive(entry) or not positive(level): return None
    return 100*(level*RR_SELL/(entry*RR_BUY)-1)


def paper_plan_level(label,entry,level):
    ret=paper_reference_return(entry,level)
    p=paper_display_price(level)
    return f'{label} {p}'+("원" if p!="미확인" else "")+(f" ({ret:+.2f}%)" if ret is not None else "")


def paper_plan_text(entry,stop,target1,target2=None):
    label="1차 익절 목표" if positive(finite(target2)) else "익절 목표"
    lines=[paper_plan_level("손절",entry,stop),paper_plan_level(label,entry,target1)]
    if positive(finite(target2)): lines.append(paper_plan_level("2차 익절 목표",entry,target2))
    return " | ".join(lines)


def paper_open(state,strategy,row,entry,cutoff,signal_id,day):
    a=state["accounts"][strategy]
    market=row["market"]
    if market in a["positions"] or market in a["entered_today"] or len(a["positions"])>=PAPER_MAX_POSITIONS:
        return False
    bracket=paper_bracket(row,strategy,entry)
    if bracket is None or a["cash"]<PAPER_NOTIONAL:
        return False
    stop,t1,t2=bracket
    qty=PAPER_NOTIONAL/(entry*RR_BUY)
    a["cash"]-=PAPER_NOTIONAL
    a["entered_today"].append(market)
    a["positions"][market]={"market":market,"entry":entry,"stop":stop,"target1":t1,"target2":t2,
                            "qty":qty,"qty_initial":qty,"cost":PAPER_NOTIONAL,"proceeds":0.0,
                            "entry_at":cutoff.isoformat(),"cursor":cutoff.isoformat(),"mark":entry,
                            "mark_at":cutoff.isoformat(),"target1_hit":False,"signal":signal_id,
                            "fills":[]}
    pat=row.get("rr_strategy",{}).get("pattern",{})
    if strategy in V104_MODES or strategy in V106_MODES or strategy in V107_MODES or strategy in V108_MODES:
        a["positions"][market].update(pattern_type=pat.get("type"),pattern_name=pat.get("name"),
                                      signal_grade=pat.get("grade"),signal_score=pat.get("score"),comparison_id=pat.get("comparison_id"))
    rr,_=rr_net(entry,stop,t1)
    paper_event(state,f'🟢 가상매수 | {market[4:]} · {PAPER_V93_STRATEGIES.get(strategy,strategy)}'+(f' · {pat.get("name")} {pat.get("grade")}' if strategy in V104_MODES or strategy in V106_MODES or strategy in V107_MODES or strategy in V108_MODES else "")+'\n'
                      f'진입 {paper_display_price(entry)}원 | 투입 {PAPER_NOTIONAL:,.0f}원\n'
                      f'{paper_plan_text(entry,stop,t1,t2)}\n순손익비 1:{rr:.2f} (비용 포함 · 표시가 반올림)',
                      key=("entry",strategy,market,signal_id,paper_alert_stamp(cutoff)),kind="entry",occurred_at=cutoff)
    return True


def paper_sell(state,strategy,pos,quantity,price,reason,ts):
    a=state["accounts"][strategy]
    quantity=min(pos["qty"],quantity)
    if quantity<=0:
        return
    amount=quantity*price*RR_SELL
    a["cash"]+=amount
    pos["proceeds"]+=amount
    pos["qty"]-=quantity
    pos["fills"].append({"reason":reason,"reference_price":price,"qty":quantity,"net_proceeds":amount,"bar_at":ts.isoformat()})
    if pos["qty"]>pos["qty_initial"]*1e-10:
        paper_event(state,f'🟡 가상 부분청산 | {pos["market"][4:]} · {PAPER_V93_STRATEGIES.get(strategy,strategy)}\n'
                          f'{reason} | 청산 {paper_display_price(price)}원 | 수량 {quantity:,.8g} | 순수령 {amount:,.0f}원',
                          key=("fill",strategy,pos["market"],pos["signal"],paper_alert_stamp(pos["entry_at"]),len(pos["fills"])),
                          kind="partial",occurred_at=ts)
        return
    pos["qty"]=0.0
    pnl=pos["proceeds"]-pos["cost"]
    record={"market":pos["market"],"entry_at":pos["entry_at"],"exit_bar_at":ts.isoformat(),
            "entry":pos["entry"],"stop":pos["stop"],"target1":pos["target1"],"target2":pos["target2"],
            "cost":pos["cost"],"proceeds":pos["proceeds"],"pnl":pnl,
            "return_pct":100*pnl/pos["cost"],"exit_reason":reason,
            "target1_hit":pos["target1_hit"],"fills":pos["fills"],"signal":pos["signal"]}
    if strategy in V104_MODES or strategy in V106_MODES or strategy in V107_MODES or strategy in V108_MODES:
        record.update({k:pos.get(k) for k in ("pattern_type","pattern_name","signal_grade","signal_score","comparison_id")})
    if strategy in V107_MODES:
        record.update({k:pos.get(k) for k in ("fast_source_id","entry_observed_at","fast_signal_at","fast_target_close","fast_delay_sec")})
    planned_risk=pos["cost"]-pos["qty_initial"]*pos["stop"]*RR_SELL
    record["r_multiple"]=pnl/planned_risk if planned_risk>0 else None
    a["closed"].append(record)
    del a["positions"][pos["market"]]
    label="🔴 가상손절" if "손절" in reason else "🟢 가상익절" if pnl>0 else "⚪ 가상청산"
    paper_event(state,f'{label} | {pos["market"][4:]} · {PAPER_V93_STRATEGIES.get(strategy,strategy)}'+(f' · {pos.get("pattern_name")}' if strategy in V104_MODES or strategy in V106_MODES or strategy in V107_MODES or strategy in V108_MODES else "")+'\n'
                      f'진입 {paper_display_price(pos["entry"])}원 → 최종 청산 {paper_display_price(price)}원 ({reason})\n'
                      f'순손익 {pnl:+,.0f}원 ({record["return_pct"]:+.2f}%)',
                      key=("fill",strategy,pos["market"],pos["signal"],paper_alert_stamp(pos["entry_at"]),len(pos["fills"])),
                      kind="exit",occurred_at=ts)


def paper_walk(state,strategy,market,bars,cutoff):
    a=state["accounts"][strategy]
    if market not in a["positions"]:
        return
    pos=a["positions"][market]
    if bars.empty:
        # 오래된 시세를 신선한 가격으로 간주하지 않음. 커서는 유지.
        pos["stale"]=True
        return
    for bar in bars.itertuples(index=False):
        if market not in a["positions"]:
            break
        if bar.ts<pd.Timestamp(pos["cursor"]) or bar.ts>=cutoff:
            continue
        h,l,o,c=map(float,(bar.high_price,bar.low_price,bar.opening_price,bar.trade_price))
        if not 0<l<=o<=h or not l<=c<=h:
            pos["stale"]=True
            return
        pos["mark"]=c
        pos["mark_at"]=(bar.ts+pd.Timedelta(minutes=1)).isoformat()
        pos["cursor"]=(bar.ts+pd.Timedelta(minutes=1)).isoformat()
        pos["stale"]=False
        # 분봉 내 순서는 알 수 없으므로 목표가와 손절가 동시 터치 시 손절 우선.
        # 갭 하락은 손절선보다 나쁜 시가를 반영.
        if l<=pos["stop"]:
            paper_sell(state,strategy,pos,pos["qty"],min(o,pos["stop"]),"손절",bar.ts)
            continue
        if not pos["target1_hit"] and h>=pos["target1"]:
            pos["target1_hit"]=True
            q=pos["qty"] if pos["target2"] is None else pos["qty_initial"]*0.5
            paper_sell(state,strategy,pos,q,pos["target1"],"1차 목표",bar.ts)
        if market in a["positions"] and pos["target1_hit"] and pos["target2"] is not None and h>=pos["target2"]:
            paper_sell(state,strategy,pos,pos["qty"],pos["target2"],"2차 목표",bar.ts)
        if market in a["positions"] and bar.ts+pd.Timedelta(minutes=1)>=pd.Timestamp(pos["entry_at"])+(pd.Timedelta(minutes=RADAR_PAPER_HOLD_MIN) if strategy=="radar" or strategy in V104_MODES or strategy in V106_MODES or strategy in V107_MODES or strategy in V108_MODES else pd.Timedelta(hours=S10_PAPER_HOLD_HOURS) if strategy=="short4h" else pd.Timedelta(days=PAPER_HOLD_DAYS)):
            paper_sell(state,strategy,pos,pos["qty"],c,"90분 만기" if strategy=="radar" or strategy in V104_MODES or strategy in V106_MODES or strategy in V107_MODES or strategy in V108_MODES else "24시간 만기" if strategy=="short4h" else "7일 만기",bar.ts)
    if market in a["positions"]:
        # 조회 범위가 완전하면 거래가 없어 생략된 분봉도 재조회할 필요 없음.
        pos["cursor"]=cutoff.isoformat()
        pos["stale"]=pd.Timestamp(pos["mark_at"])<cutoff-pd.Timedelta(minutes=2)


def paper_stats(state,strategy_names=PAPER_STRATEGIES):
    out={}
    for key,a in state["accounts"].items():
        realized=sum(z["pnl"] for z in a["closed"])
        closed=len(a["closed"])
        wins=sum(z["pnl"]>0 for z in a["closed"])
        losses=sum(z["pnl"]<0 for z in a["closed"])
        gross_gain=sum(max(0,z["pnl"]) for z in a["closed"])
        gross_loss=sum(max(0,-z["pnl"]) for z in a["closed"])
        equity=a["cash"]+sum(p["qty"]*p["mark"]*RR_SELL for p in a["positions"].values())
        stale=sum(bool(p.get("stale")) for p in a["positions"].values())
        # 최신 마크가 누락된 경우 고점/낙폭을 갱신하지 않음.
        if not stale:
            a["peak"]=max(a["peak"],equity)
            a["max_drawdown_pct"]=max(a["max_drawdown_pct"],100*(1-equity/a["peak"]))
        streak=longest=0
        for z in a["closed"]:
            streak=streak+1 if z["pnl"]<0 else 0
            longest=max(longest,streak)
        r_values=[z["r_multiple"] for z in a["closed"] if finite(z.get("r_multiple")) is not None]
        out[key]={"strategy":strategy_names[key],"started_at":a.get("started_at"),"equity":equity,"cash":a["cash"],
                  "return_pct":100*(equity/PAPER_CAPITAL-1),"realized_pnl":realized,
                  "closed_trades":closed,"wins":wins,"losses":losses,
                  "flat":closed-wins-losses,"win_rate_pct":100*wins/closed if closed else None,
                  "profit_factor":gross_gain/gross_loss if gross_loss else None,
                  "max_drawdown_pct_sampled":a["max_drawdown_pct"],"open_positions":len(a["positions"]),
                  "stale_positions":stale,"max_consecutive_losses":longest,
                  "mean_win_pct":sum(z["return_pct"] for z in a["closed"] if z["pnl"]>0)/wins if wins else None,
                  "mean_loss_pct":sum(z["return_pct"] for z in a["closed"] if z["pnl"]<0)/losses if losses else None,
                  "mean_r":sum(r_values)/len(r_values) if r_values else None}
    return out


def paper_summary(now,state,stats):
    lines=[f'🧪 V9 가상매매 | {now.strftime("%m/%d %H:%M")} KST',
           "각 1천만원 / 실제 돈·주문 없음", "승률: 종료한 가상 거래 기준"]
    for key,x in stats.items():
        win="표본 없음" if x["win_rate_pct"] is None else f'{x["win_rate_pct"]:.1f}%'
        lines.append(f'{key} {x["strategy"]} | {x["equity"]:,.0f}원 ({x["return_pct"]:+.2f}%)'
                     f' | 승률 {win} ({x["wins"]}/{x["closed_trades"]}) | 보유 {x["open_positions"]} | MDD {x["max_drawdown_pct_sampled"]:.2f}%'
                     +(f' | 시세 보류 {x["stale_positions"]}' if x["stale_positions"] else ""))
    lines.append("비용·분봉 체결 가정; 실거래 성과와 다를 수 있음")
    return "\n".join(lines)


def paper_report_time(value):
    """시각은 UTC 원본도 KST로 표시. 누락된 과거 필드는 추정하지 않는다."""
    try:
        ts=pd.Timestamp(value)
        if pd.isna(ts) or ts.tzinfo is None: return "시각 미확인"
        return ts.tz_convert(TZ).strftime("%m/%d %H:%M")
    except (TypeError,ValueError,OverflowError): return "시각 미확인"


def paper_report_price(value):
    v=finite(value)
    return paper_display_price(v)+"원" if v is not None and v>0 else "미확인"


def paper_report_closed(key,z):
    """청산 체결가를 목표가로 대체하지 않는다. 여러 번 청산한 경우 수량가중 평균."""
    fills=[f for f in z.get("fills",[]) if positive(f.get("qty")) and positive(f.get("reference_price"))]
    qty=sum(float(f["qty"]) for f in fills)
    exit_price=sum(float(f["qty"])*float(f["reference_price"]) for f in fills)/qty if qty>0 else None
    pnl=float(z["pnl"]); marker="🟢" if pnl>0 else "🔴" if pnl<0 else "⚪"
    name=PAPER_V93_STRATEGIES.get(key,key)+(f' · {z["pattern_name"]}' if z.get("pattern_name") else "")
    exit_label="평균 청산" if len(fills)>1 else "청산"
    exit_stamp=paper_report_time(z.get("exit_bar_at"))
    if exit_stamp!="시각 미확인":
        exit_stamp+="~"+(pd.Timestamp(z["exit_bar_at"])+pd.Timedelta(minutes=1)).tz_convert(TZ).strftime("%H:%M")
    lines=[f'{marker} {z["market"].removeprefix("KRW-")} · {name} · {z.get("exit_reason","사유 미확인")}',
           f'진입 {paper_report_price(z.get("entry"))} → {exit_label} {paper_report_price(exit_price)}',
           f'순손익 {pnl:+,.0f}원 ({float(z["return_pct"]):+.2f}%) | 투입 {float(z["cost"]):,.0f}원',
           f'진입 {paper_report_time(z.get("entry_at"))} → 청산 분봉 {exit_stamp} KST']
    if key in V107_MODES and finite(z.get("fast_delay_sec")) is not None:
        lines.append(f'빠른 확인 {paper_report_time(z.get("entry_observed_at"))} KST | 신호 후 {z["fast_delay_sec"]:.0f}초')
    if len(fills)>1:
        lines.append("분할 청산: "+" / ".join(f'{f.get("reason","청산")} {paper_report_price(f["reference_price"])}' for f in fills))
    return "\n".join(lines)


def paper_report_open(key,pos):
    name=PAPER_V93_STRATEGIES.get(key,key)+(f' · {pos["pattern_name"]}' if pos.get("pattern_name") else "")
    cost=float(pos["cost"]); mark=finite(pos.get("mark")); stale=bool(pos.get("stale")) or not positive(mark)
    pnl=float(pos.get("proceeds",0))+float(pos["qty"])*mark*RR_SELL-cost if positive(mark) else None
    result=f'평가손익 {pnl:+,.0f}원 ({100*pnl/cost:+.2f}%)' if pnl is not None and cost>0 else "평가손익 미확인"
    return "\n".join([f'🔵 {pos["market"].removeprefix("KRW-")} · {name}',
                       f'진입 {paper_report_price(pos.get("entry"))} → 평가가 {paper_report_price(mark)}',
                       paper_plan_text(pos.get("entry"),pos.get("stop"),pos.get("target1"),pos.get("target2")),
                       result+(" · 시세 지연" if stale else "")+f' | 투입 {cost:,.0f}원',
                       f'진입 {paper_report_time(pos.get("entry_at"))} | 시세 {paper_report_time(pos.get("mark_at"))}']
                       +([f'빠른 확인 {paper_report_time(pos.get("entry_observed_at"))} KST | 신호 후 {pos["fast_delay_sec"]:.0f}초'] if key in V107_MODES and finite(pos.get("fast_delay_sec")) is not None else []))


def paper_detailed_summary(now,state,stats,limit=12,audit=None):
    """전략별 누적 성과 + 전체 보유 + 최신 종료 거래. 실거래/추천 아님."""
    initial=PAPER_CAPITAL*len(stats); equity=sum(float(x["equity"]) for x in stats.values())
    count=sum(int(x["closed_trades"]) for x in stats.values()); wins=sum(int(x["wins"]) for x in stats.values())
    realized=sum(float(x["realized_pnl"]) for x in stats.values())
    open_count=sum(int(x["open_positions"]) for x in stats.values())
    stale_count=sum(int(x.get("stale_positions",0)) for x in stats.values())
    win=f'{100*wins/count:.1f}% ({wins}/{count})' if count else "표본 없음"
    lines=[f'🧪 UPBIT {PAPER_NOTICE_VERSION} 가상매매 성적표 | {paper_report_time(now)} KST',
           f'합계 평가금 {equity:,.0f}원 | {100*(equity/initial-1):+.2f}%' if initial else "계좌 없음",
           f'누적 실현손익 {realized:+,.0f}원 | 승률 {win}',
           f'종료 {count}건 · 보유 {open_count}건'+(f" · 시세 지연 {stale_count}건" if stale_count else ""),
           "━━━━━━━━━━━━━━",
           f'📊 전략별 누적 성적 (각 {PAPER_CAPITAL:,.0f}원 시작)']
    ranked=sorted(stats.items(),key=lambda kv:float(kv[1]["return_pct"]),reverse=True)
    for key,x in ranked:
        ret=float(x["return_pct"])
        flag="🟩" if ret>0 else "🟥" if ret<0 else "⬜"
        n=int(x["closed_trades"])
        wr=f'{float(x["win_rate_pct"]):.0f}%({x["wins"]}/{n})' if n and x.get("win_rate_pct") is not None else "미검증"
        average=f' | 평균 {x["mean_r"]:+.2f}R' if finite(x.get("mean_r")) is not None else ""
        lines.append(f'{flag} {x["strategy"]} {ret:+.2f}% ({x["equity"]:,.0f}원)\n   승률 {wr} | 보유 {x["open_positions"]} | MDD {x["max_drawdown_pct_sampled"]:.2f}%'+average)
    closed=[]; positions=[]
    for key,a in state["accounts"].items():
        for z in a.get("closed",[]):
            try:
                ts=pd.Timestamp(z.get("exit_bar_at")); sort_time=ts.value if not pd.isna(ts) else -1
            except (TypeError,ValueError,OverflowError): sort_time=-1
            closed.append((sort_time,key,z))
        for pos in a.get("positions",{}).values():
            positions.append((key,pos))
    closed.sort(key=lambda x:x[0],reverse=True)
    lines.extend(["━━━━━━━━━━━━━━",f"📋 최근 종료 거래 {min(limit,len(closed))}/{len(closed)}건"])
    if not closed: lines.append("아직 종료된 거래 없음")
    for _,key,z in closed[:limit]:
        lines.append(paper_report_closed(key,z))
    if len(closed)>limit: lines.append("이전 거래는 paper_v93_state.json에 보관")
    lines.extend(["━━━━━━━━━━━━━━",f"📌 보유 중 {len(positions)}건"])
    if not positions: lines.append("보유 종목 없음")
    for key,pos in positions: lines.append(paper_report_open(key,pos))
    if any(k in state["accounts"] for k in V104_MODES):
        lines.extend(["━━━━━━━━━━━━━━",v104_pattern_report(state)])
    if all(k in state["accounts"] for k in V106_MODES):
        lines.extend(["━━━━━━━━━━━━━━",v106_comparison_report(state)])
    if all(k in state["accounts"] for k in V107_MODES):
        lines.extend(["━━━━━━━━━━━━━━",v107_fast_report(state)])
    if all(k in state["accounts"] for k in V108_MODES):
        lines.extend(["━━━━━━━━━━━━━━",v108_comparison_report(state,audit)])
    if audit is not None:
        lines.extend(["━━━━━━━━━━━━━━",paper_audit_summary(audit)])
    if state.get("archived_legacy_alerts"):
        lines.append(f'이전 형식 알림 {len(state["archived_legacy_alerts"])}건 보관 · 중복 방지로 재전송하지 않음')
    lines.append("※ 표시가 반올림 · 손절/목표 및 순손익률은 비용 포함 원본 가격 계산 · KST · 실제 돈/주문 없음")
    head=6+len(ranked)
    return "\n".join(lines[:head])+"\n\n"+"\n\n".join(lines[head:])


def paper_message_chunks(message,limit=3400):
    """Telegram 최대 길이 안전 여유. 이모지 포함 UTF-16 기준, 긴 줄도 분할."""
    chunks=[]; current=""
    def length(text): return len(text.encode("utf-16-le"))//2
    for line in message.splitlines():
        while length(line)>limit:
            i=min(len(line),limit)
            while length(line[:i])>limit: i-=1
            if current: chunks.append(current); current=""
            chunks.append(line[:i]); line=line[i:]
        candidate=f"{current}\n{line}" if current else line
        if length(candidate)>limit:
            chunks.append(current); current=line
        else: current=candidate
    if current: chunks.append(current)
    return chunks


def paper_saved_report(no_telegram=False):
    """수동 조회: 저장된 결과/장부만 읽으며 거래·스캔·저장·정기 보고 상태 변경 없음."""
    if not PAPER_V93_STATE.exists() or not PAPER_V93_REPORT.exists():
        raise SystemExit("저장된 가상계좌 장부/보고서 없음: 정기 가상매매 실행을 먼저 확인")
    state=json.loads(PAPER_V93_STATE.read_text(encoding="utf-8"))
    report=json.loads(PAPER_V93_REPORT.read_text(encoding="utf-8"))
    stats=report["accounts"]
    if state.get("schema")!=1 or report.get("virtual_only") is not True or set(stats)!=set(state["accounts"]):
        raise SystemExit("가상계좌 장부/보고서 불일치: 기록 보존, 다음 정상 갱신 후 재조회")
    for key,x in stats.items():
        a=state["accounts"][key]
        if len(a["closed"])!=x["closed_trades"] or len(a["positions"])!=x["open_positions"]:
            raise SystemExit("가상계좌 거래 건수 불일치: 다음 정상 갱신 후 재조회")
    ts=pd.Timestamp(report["generated_at"])
    if ts.tzinfo is None or pd.isna(ts): raise SystemExit("저장 시각 오류")
    audit=paper_v93_queue_load().get("audit",{})
    msg=paper_detailed_summary(ts.to_pydatetime(),state,stats,audit=audit)
    print("저장된 보고서 (실시간 분석 아님)\n"+msg,flush=True)
    if not no_telegram and not paper_send("📥 저장된 성적표 수동 조회\n"+msg):
        raise SystemExit("가상매매 성적표 전송 실패")
    return msg


def paper_send(message):
    token=os.getenv("TELEGRAM_BOT_TOKEN")
    chat=os.getenv("TELEGRAM_PAPER_CHAT_ID")
    if not token or not chat:
        print("가상매매 전용 TELEGRAM_PAPER_CHAT_ID 미설정: 가상 기록만 저장")
        return False
    if chat==os.getenv("TELEGRAM_CHAT_ID"):
        print("가상매매 채팅방 ID가 기존 알림과 같아 전송 생략")
        return False
    # 별도 수신자만. 장문 보고서는 안전한 길이로 분할.
    parts=paper_message_chunks(message)
    if not parts: return False
    try:
        for i,part in enumerate(parts):
            if i: time.sleep(1.1)
            payload=urlencode({"chat_id":chat,"text":part,"disable_web_page_preview":"true"}).encode()
            req=Request(f"https://api.telegram.org/bot{token}/sendMessage",data=payload,method="POST")
            with urlopen(req,timeout=20) as r:
                if not json.load(r).get("ok"):
                    print("가상매매 텔레그램 전송 실패"); return False
        print(f"가상매매 텔레그램 전송 성공 ({len(parts)}개 메시지)")
        return True
    except Exception:
        print("가상매매 텔레그램 전송 실패: 그룹 ID/봇 초대 확인")
        return False


def paper_run(no_telegram=False):
    now=datetime.now(TZ)
    cutoff=pd.Timestamp(now).tz_convert("UTC").floor("min")
    state=paper_load()
    initial=json.dumps(state,ensure_ascii=False,sort_keys=True)
    paper_prepare_alerts(state)
    new_file=not PAPER_STATE.exists()
    print("V9 가상 계좌 모니터링",now.isoformat(),flush=True)
    # 먼저 기존 포지션의 진입 이후 확정 분봉을 chronological replay.
    # 여러 계좌가 같은 종목을 보유하면 시세를 한 번만 조회.
    earliest={}
    for a in state["accounts"].values():
        for market,p in a["positions"].items():
            ts=pd.Timestamp(p["cursor"])
            earliest[market]=min(earliest.get(market,ts),ts)
    for market,start in earliest.items():
        if start>=cutoff:
            continue
        try:
            bars=paper_minute_bars(market,start,cutoff)
            for strategy,a in state["accounts"].items():
                if market in a["positions"]:
                    paper_walk(state,strategy,market,bars,cutoff)
        except Exception as e:
            if isinstance(e,APIError) and "IP 차단" in str(e):
                raise
            print("가상 포지션 분봉 확인 보류:",market,type(e).__name__)
            for a in state["accounts"].values():
                if market in a["positions"]:
                    a["positions"][market]["stale"]=True
    # 신호 파일은 V9 스캐너가 전체 분석 후 발행. 다음 확정 1분봉 종가부터 가상 체결.
    snapshot_path=Path("scan_latest.json")
    if snapshot_path.exists():
        snap=json.loads(snapshot_path.read_text(encoding="utf-8"))
        published=snap.get("published_at")
        if published and snap.get("version") in ("V9","V9.1","V9.2","V9.3","V9.4","V9.4.1","V9.5","V10") and snap.get("healthy") is True and published!=state.get("last_signal"):
            published_ts=pd.Timestamp(published)
            age=(cutoff-published_ts).total_seconds()/60
            if age>PAPER_SIGNAL_AGE_MIN:
                print("오래된 신호: 가상 신규 진입하지 않음")
                state["last_signal"]=published
            elif age>=1 and cutoff-pd.Timedelta(minutes=1)>=published_ts:
                # 진입 시점이 신호 발행보다 뒤이며, 해당 1분봉 종가가 확정된 경우만.
                day=snap["completed_day_end"]
                candidate_map={s:paper_candidates(snap,s) for s in PAPER_STRATEGIES}
                targets={r["market"] for rows in candidate_map.values() for r in rows}
                marks={}
                retry=False
                if targets:
                    try:
                        active,warning=markets_and_warnings()
                        active=set(active)
                        for market in sorted(targets):
                            if market not in active or warning.get(market):
                                continue
                            try:
                                bars=paper_minute_bars(market,cutoff-pd.Timedelta(minutes=1),cutoff)
                                if not bars.empty and bars.ts.iloc[-1]==cutoff-pd.Timedelta(minutes=1):
                                    marks[market]=float(bars.trade_price.iloc[-1])
                            except APIError as e:
                                if "IP 차단" in str(e): raise
                                retry=True
                    except APIError as e:
                        if "IP 차단" in str(e): raise
                        retry=True
                if not retry:
                    for strategy,rows in candidate_map.items():
                        a=state["accounts"][strategy]
                        if a["day_key"]!=day:
                            a["day_key"]=day
                            a["entered_today"]=[]
                        # 청산 데이터를 확인하지 못한 계좌는 신규 매매 보류.
                        if any(p.get("stale") for p in a["positions"].values()):
                            continue
                        for r in rows:
                            if r["market"] in marks:
                                paper_open(state,strategy,r,marks[r["market"]],cutoff,published,day)
                    state["last_signal"]=published
                    print("최신 V9 신호 확인 완료: 중복 진입 방지")
                else:
                    print("진입 시세 일부 실패: 신규 진입 보류, 다음 실행 재시도")
            else:
                print("스캔 발행 후 완성된 1분봉 대기")
        elif not published:
            print("V9 발행 신호 대기")
    stats=paper_stats(state)
    summary=paper_summary(now,state,stats)
    print(summary)
    manual=os.getenv("GITHUB_EVENT_NAME","workflow_dispatch")!="schedule"
    need_report=now.hour>=22 and state.get("last_report_day")!=str(now.date())
    # 일별 장부: 늦은 시간 첫 점검 시 저장, 알림 성공 여부와 독립적.
    daily=state.setdefault("daily_equity",[])
    if now.hour>=22 and not any(x["date"]==str(now.date()) for x in daily[-2:]):
        daily.append({"date":str(now.date()),"checked_at":now.isoformat(),"accounts":stats})
        state["daily_equity"]=daily[-400:]
    # 장부를 알림보다 먼저 저장하고, 가상 체결과 정기 성적표는 독립 전송.
    changed=new_file or json.dumps(state,ensure_ascii=False,sort_keys=True)!=initial
    if changed:
        atomic_json(PAPER_STATE,state)
        atomic_json(PAPER_REPORT,{"generated_at":now.isoformat(),"virtual_only":True,
                    "strategy_rules":PAPER_STRATEGIES,"initial_capital_each":PAPER_CAPITAL,
                    "note":"A/PRO: 비용 포함 고정 3% 손절, 2R·3R 분할목표. RR2/RR3: 구조 손익비 재검증. 확정 1분 종가 가상진입, 편도 수수료 및 슬리피지 각각 0.05%, 양쪽 터치 시 손절 우선. 대기 후보 미진입. 미체결/체결 순서/실제 호가/시장 충격은 근사. MDD는 점검 시점 기준.",
                    "accounts":stats,"daily_equity":state.get("daily_equity",[]),"positions":{k:a["positions"] for k,a in state["accounts"].items()}})
        print("가상계좌 이력 저장 완료")
    else:
        print("가상계좌 변경 없음")
    if not no_telegram and os.getenv("TELEGRAM_PAPER_CHAT_ID"):
        ok=paper_flush_alerts(state,PAPER_STATE)
        if ok and (need_report or manual or new_file) and paper_send(summary) and need_report:
            state["last_report_day"]=str(now.date())
            atomic_json(PAPER_STATE,state)


# ---- V10 전략별 공개 시세 가상 검증 (선택 활성화) ----
# 기존 paper_state.json과도 분리한다. 실제 주문, 계좌 조회, API 키 사용 없음.
PAPER_V93_STATE=Path("paper_v93_state.json")
PAPER_V93_QUEUE=Path("paper_v93_queue.json")
PAPER_V93_REPORT=Path("paper_v93_report.json")
V104_MODES={"early1":"급등 공격형 1m","early5":"급등 균형형 5m+1m","early15":"급등 안정형 15m+5m"}
V106_RATIOS={"flow15":1.5,"flow2":2.,"flow3":3.}
V106_MODES={k:f"수급 비교 {r:g}R" for k,r in V106_RATIOS.items()}
V107_TO_FLOW={"fast15":"flow15","fast2":"flow2","fast3":"flow3"}
V107_FROM_FLOW={v:k for k,v in V107_TO_FLOW.items()}
V107_MODES={k:f"빠른 1m {V106_RATIOS[v]:g}R" for k,v in V107_TO_FLOW.items()}
V107_WINDOW_SEC=20
V108_RULES={
    "relax15":{"rr":1.5,"amount":12_000_000,"risk_min":.01},
    "relax2":{"rr":2.,"amount":12_000_000,"risk_min":.01},
    "lowvol2":{"rr":2.,"amount":8_000_000,"risk_min":.01},
    "tightstop2":{"rr":2.,"amount":12_000_000,"risk_min":.007}}
V108_MODES={"relax15":"완화형 1.5R","relax2":"완화형 2R","lowvol2":"저거래대금 2R","tightstop2":"짧은 손절 2R"}
PAPER_V93_STRATEGIES={**PATTERN_NAMES,"radar":"기존 급등 레이더","short4h":"4H 단기 스윙",**V104_MODES,**V106_MODES,**V107_MODES,**V108_MODES}


def paper_v93_enabled():
    return os.getenv("PAPER_V93_ENABLED","").lower() in ("1","true","yes")


PAPER_AUDIT_LIMIT=5000


def paper_v93_queue_load():
    if not PAPER_V93_QUEUE.exists(): return {"schema":1,"pending":[],"seen":[],"audit":{}}
    obj=json.loads(PAPER_V93_QUEUE.read_text(encoding="utf-8"))
    if obj.get("schema")!=1 or not isinstance(obj.get("pending"),list) or not isinstance(obj.get("seen"),list):
        raise ValueError("V10 신호 장부 오류: 기존 파일 보존")
    if not isinstance(obj.get("audit",{}),dict):
        raise ValueError("V10.3 미체결 장부 오류: 기존 파일 보존")
    obj.setdefault("audit",{})
    return obj


def paper_audit_register(queue,x):
    """신호 원본과 처리 내역을 분리 저장. 기존 과거 종료 거래를 추정해 만들지 않음."""
    audit=queue.setdefault("audit",{})
    if x["id"] in audit: return audit[x["id"]]
    st=x["row"]["rr_strategy"]; pl=st["current"]; rr=finite(pl.get("rr"))
    label=("S" if rr>=3-1e-9 else "A" if rr>=2-1e-9 else "B") if x["kind"]=="short4h" and rr is not None else ("레이더" if x["kind"]=="radar" else "확인")
    if x["kind"] in V104_MODES or x["kind"] in V106_MODES or x["kind"] in V107_MODES or x["kind"] in V108_MODES: label=st.get("pattern",{}).get("grade","확인")
    rec={"id":x["id"],"strategy":x["kind"],"market":x["row"]["market"],
         "pattern_type":st.get("pattern",{}).get("type"),"pattern_name":st.get("pattern",{}).get("name"),
         "grade":label,"first_grade":label,"comparison_id":st.get("pattern",{}).get("comparison_id"),"signal_at":x["signal_at"],"confirmed_at":st.get("pattern",{}).get("confirmed_at"),
         "reference_price":finite(st.get("live_price")),"stop":finite(pl.get("stop")),
         "target":finite(pl.get("target1")),"signal_rr":rr,"signal_risk_pct":finite(pl.get("risk_pct")),
         "status":"pending","reason":"신호 접수 · 가상매수 검증 대기","checked_at":None,
         "observed_price":None,"observed_at":None,"observed_rr":None,"observed_risk_pct":None,
         "last_wait_reason":None}
    audit[x["id"]]=rec
    return rec


def paper_audit_duplicate(queue,item):
    """같은 확정봉의 등급 상승도 기록하되 기존 매수/중복 제어는 유지."""
    if item["kind"]!="short4h": return False
    st=item["row"]["rr_strategy"]; rr=finite(st["current"].get("rr"),0)
    grade="S" if rr>=3-1e-9 else "A" if rr>=2-1e-9 else "B"
    key=item["id"]; rec=queue["audit"].get(key); changed=False
    if rec is None:
        prior=next((x for x in queue["pending"] if x["id"]==key),None)
        if prior is not None:
            rec=paper_audit_register(queue,prior); changed=True
        elif grade in ("S","A"):
            rec=paper_audit_register(queue,item)
            rec.update(status="unknown",reason="동일 확정봉 이전 등록: 기존 미체결 사유 확인 불가",checked_at=item["signal_at"])
            changed=True
        else: return False
    rank={"B":1,"A":2,"S":3}
    if rank[grade]>rank.get(rec.get("grade"),0):
        rec.setdefault("first_grade",rec.get("grade"))
        rec.update(grade=grade,highest_grade_at=item["signal_at"],
                   highest_grade_price=finite(st.get("live_price")),highest_grade_rr=rr)
        # Original pending plan/observed price remain untouched, no additional trade.
        if rec["status"] in ("rejected","expired","unknown"):
            rec["upgrade_notice_pending"]=True
        changed=True
    return changed


def paper_audit_trim(queue):
    # 최근 5,000개를 유지. 아직 처리 중인 신호는 삭제하지 않음.
    audit=queue.get("audit",{})
    excess=len(audit)-PAPER_AUDIT_LIMIT
    if excess>0:
        terminal=sorted((k for k,r in audit.items() if r.get("status")!="pending"),
                        key=lambda k:audit[k].get("signal_at") or "")
        for k in terminal[:excess]: del audit[k]


def paper_audit_update(queue,x,state,now,status,reason,price=None,observed_at=None):
    rec=paper_audit_register(queue,x)
    if rec["status"]!="pending": return rec
    rec.update(status=status,reason=reason,checked_at=now.isoformat())
    if status=="pending": rec["last_wait_reason"]=reason
    if positive(price):
        rec["observed_price"]=float(price)
        rec["observed_at"]=(observed_at or now).isoformat()
        stop,target=rec.get("stop"),rec.get("target")
        if positive(stop) and positive(target) and stop<price<target:
            rr,risk=rr_net(float(price),stop,target)
            rec.update(observed_rr=rr,observed_risk_pct=100*risk)
        else: rec.update(observed_rr=None,observed_risk_pct=None)
    if status in ("rejected","expired"):
        print(f'V10.3 가상 미체결 {rec["market"]} | {rec["strategy"]} {rec["grade"]} | {reason} | 기준 {rec["reference_price"]} / 확인 {rec["observed_price"]}',flush=True)
        # 핵심 4H S/A만 방에 즉시 통지. 다른 미체결은 성적표/장부에서 확인.
        if rec["strategy"]=="short4h" and rec["grade"] in ("S","A"):
            paper_event(state,f'⚠️ 가상매수 미체결 | {rec["market"].removeprefix("KRW-")} {rec["grade"]} · 4H 단기 스윙\n'
                              f'{reason}\n신호가 {paper_report_price(rec["reference_price"])} | 확인가 {paper_report_price(rec["observed_price"])}\n'
                              f'신호 {paper_report_time(rec["signal_at"])} KST',
                              key=("decision",x["id"],status),kind="decision",occurred_at=now)
    return rec


def paper_audit_summary(audit):
    rows=list(audit.values())
    if not rows: return "🎯 가상 체결 추적: V10.3 이후 기록 대기 (과거 미체결 이유는 복원하지 않음)"
    def count(rs):
        n=len(rs); filled=sum(r.get("status")=="filled" for r in rs)
        waiting=sum(r.get("status")=="pending" for r in rs)
        rejected=sum(r.get("status")=="rejected" for r in rs)
        expired=sum(r.get("status")=="expired" for r in rs)
        other=n-filled-waiting-rejected-expired
        return n,filled,waiting,rejected,expired,other
    n,f,w,r,e,o=count(rows)
    latest=max((v for x in rows for v in (x.get("checked_at") or "",x.get("signal_at") or "",x.get("highest_grade_at") or "")),default="")
    lines=[f"🎯 신호 대비 가상 체결 (V10.3 기록·최대 {PAPER_AUDIT_LIMIT:,}건)",
           f"신호 {n} | 매수 {f} ({100*f/n:.1f}%) | 보류 {w} | 미체결 {r} | 만료 {e}"+(f" | 복구 미확인 {o}" if o else ""),
           f"기록 최신 {paper_report_time(latest)} KST"]
    lines.append("4H 등급별(동일 확정봉 1건, 최고 도달 등급 기준)")
    for grade in ("S","A","B"):
        subset=[x for x in rows if x.get("strategy")=="short4h" and x.get("grade")==grade]
        if subset:
            gn,gf,gw,gr,ge,go=count(subset)
            lines.append(f"4H {grade} | 매수 {gf}/{gn} ({100*gf/gn:.0f}%) | 보류 {gw} | 제외/만료 {gr+ge}"+(f" | 미확인 {go}" if go else ""))
    for kind,name in {**V104_MODES,**V106_MODES,**V107_MODES,**V108_MODES}.items():
        subset=[x for x in rows if x.get("strategy")==kind]
        if subset:
            gn,gf,gw,gr,ge,go=count(subset)
            lines.append(f"{name} | 매수 {gf}/{gn} ({100*gf/gn:.0f}%) | 보류 {gw} | 제외/만료 {gr+ge}")
    missed=sorted((x for x in rows if x.get("status") in ("rejected","expired","unknown")),
                  key=lambda x:x.get("checked_at") or "",reverse=True)
    if missed:
        lines.append(f"⚠️ 최근 미체결 {min(5,len(missed))}/{len(missed)}건")
        for x in missed[:5]:
            name="4H "+x["grade"] if x["strategy"]=="short4h" else PAPER_V93_STRATEGIES.get(x["strategy"],x["strategy"])
            upgrade=f' (최초 {x["first_grade"]}, 동일 봉 중복매수 제외)' if x.get("first_grade") and x["first_grade"]!=x["grade"] else ""
            lines.append(f'{paper_report_time(x.get("checked_at"))} {x["market"].removeprefix("KRW-")} · {name}{upgrade} | {x["reason"]}\n'
                         f'  최초 기준 {paper_report_price(x.get("reference_price"))} → 확인 {paper_report_price(x.get("observed_price"))}')
    return "\n".join(lines)


def paper_v93_enqueue(rows,now,fast=False):
    if not paper_v93_enabled(): return
    queue=paper_v93_queue_load()
    count=0; upgraded=0; fast_count=0
    seen=set(queue["seen"])
    for row in rows:
        for kind,st in row.get("rr_strategy",{}).get("strategy_plans",{}).items():
            if kind not in PAPER_V93_STRATEGIES or kind in V107_MODES or st.get("status") not in ("current","watch"): continue
            pat=st.get("pattern") or {}
            plan=st.get(st["status"]) or {}
            if not pat.get("confirmed") or finite(plan.get("rr"),0)<PATTERN_MIN_RR: continue
            key=f'{kind}:{row["market"]}:{pat["confirmed_at"]}'
            # 가격 참조와 구조적 손절·목표만 저장. API나 사용자 인증 정보 없음.
            snap={"market":row["market"],"live_price":st["live_price"],"liquid":True,"warning":False,
                  "rr_strategy":{"status":"current","pattern":pat,"live_price":st["live_price"],
                                 "support":st["support"],"current":plan}}
            item={"id":key,"kind":kind,"signal_at":now.isoformat(),"row":snap}
            if key in seen:
                if paper_audit_duplicate(queue,item): upgraded+=1
                continue
            if kind in V108_MODES:
                item["baseline_not_before"]=(pd.Timestamp(now)+pd.Timedelta(minutes=5)).isoformat()
            queue["pending"].append(item)
            rec=paper_audit_register(queue,item)
            if kind in V108_MODES: rec["baseline_not_before"]=item["baseline_not_before"]
            queue["seen"].append(key); seen.add(key); count+=1
            if fast and kind in V107_FROM_FLOW:
                fast_kind=V107_FROM_FLOW[kind]
                fast_key=f'{fast_kind}:{row["market"]}:{pat["confirmed_at"]}'
                if fast_key not in seen and fast_key not in queue["audit"]:
                    target=v107_target_close(now)
                    quick={**item,"id":fast_key,"kind":fast_kind,"fast_source_id":key,"target_close_at":target.isoformat()}
                    # A paired control must not enter earlier merely because this
                    # workflow waited for the fast arm. Only newly paired sources.
                    item["baseline_not_before"]=(pd.Timestamp(now)+pd.Timedelta(minutes=5)).isoformat()
                    queue["audit"][key]["baseline_not_before"]=item["baseline_not_before"]
                    queue["pending"].append(quick)
                    rec=paper_audit_register(queue,quick)
                    rec.update(target_close_at=target.isoformat(),source_signal_id=key)
                    queue["seen"].append(fast_key); seen.add(fast_key); fast_count+=1
    # 기존 신호 이력은 시간별 키. 미처리 신호는 paper 실행에서 유효기간 검사.
    if count or upgraded:
        # 장시간 중단 시 낡은 키는 유지하지 않고, 60분 이상은 신규 진입 금지.
        queue["seen"]=queue["seen"][-5000:]
        paper_audit_trim(queue)
        atomic_json(PAPER_V93_QUEUE,queue)
    print(f"V10.3 신규 가상검증 신호 {count}개 | 같은 봉 등급/이력 추가 {upgraded}개 | 빠른 1m {fast_count}개",flush=True)


def paper_v93_new_state():
    state=paper_new_state()
    state["accounts"]={k:{"cash":PAPER_CAPITAL,"positions":{},"closed":[],"day_key":None,
                          "entered_today":[],"peak":PAPER_CAPITAL,"max_drawdown_pct":0.}
                       for k in PAPER_V93_STRATEGIES}
    for k in ("short4h",*V104_MODES,*V106_MODES,*V107_MODES,*V108_MODES): state["accounts"][k]["started_at"]=datetime.now(TZ).isoformat()
    state["processed"]=[]
    return state


def paper_v93_load():
    if not PAPER_V93_STATE.exists(): return paper_v93_new_state()
    state=json.loads(PAPER_V93_STATE.read_text(encoding="utf-8"))
    if state.get("schema")!=1 or not isinstance(state.get("accounts"),dict):
        raise ValueError("V10 가상계좌 이력 오류: 기존 파일 보존")
    keys=set(state["accounts"])
    allowed=set(PAPER_V93_STRATEGIES); legacy=set(PATTERN_NAMES)
    v107_full=allowed-set(V108_MODES)
    old_current=v107_full-set(V107_MODES)
    old_full=old_current-set(V106_MODES)
    if keys in (legacy,legacy|{"radar"},legacy|{"radar","short4h"},old_full,old_current,v107_full,allowed):
        missing=allowed-keys
        if missing:
            fresh=paper_v93_new_state()["accounts"]
            for k in missing: state["accounts"][k]=fresh[k]
            state["_radar_migration_pending"]=True
    else:
        raise ValueError("V10 가상계좌 구성 오류: 기존 파일 보존")
    if any(not math.isfinite(a["cash"]) or a["cash"]< -1e-6 for a in state["accounts"].values()):
        raise ValueError("V10 가상계좌 현금 오류")
    return state


def paper_v93_bracket_check(row,entry):
    st=row.get("rr_strategy",{})
    pat=st.get("pattern",{})
    if pat.get("mode") in V106_MODES: return v106_bracket_check(row,entry)
    if pat.get("mode") in V108_MODES: return v108_bracket_check(row,entry)
    plan=st.get("current",{})
    ref=finite(st.get("live_price"))
    stop=finite(plan.get("stop"))
    target=finite(plan.get("target1"))
    if not pat.get("confirmed"): return None,"확정 반등/돌파 신호 아님"
    if not positive(ref) or not positive(entry): return None,"신호가 또는 최신 체결가 부족"
    if abs(entry/ref-1)>.02: return None,f"신호가 대비 가격변동 {100*(entry/ref-1):+.2f}% (±2% 초과)"
    if not positive(stop) or not positive(target): return None,"손절/목표 가격 미확인"
    if entry<=stop: return None,"손절선 이하로 하락"
    if entry>=target: return None,"목표가 도달/초과"
    floor=max(finite(pat.get("floor"),math.inf),finite(st.get("support"),math.inf))
    cap=finite(pat.get("max_price"),0)
    if not floor<entry<=cap:
        if entry<=floor: return None,"지지/돌파 기준선 미유지"
        return None,"패턴 허용 진입 상한 초과"
    r,risk=rr_net(entry,stop,target)
    if r is None: return None,"순손익비 계산 불가"
    min_rr=max(PATTERN_MIN_RR,finite(pat.get("min_rr"),PATTERN_MIN_RR))
    if r<min_rr-1e-9: return None,f"순손익비 {r:.2f}R ({min_rr:g}R 미만)"
    if risk<RR_RISK_MIN-1e-9: return None,f"순손절폭 {100*risk:.2f}% (1% 미만)"
    if risk>RR_RISK_MAX+1e-9: return None,f"순손절폭 {100*risk:.2f}% (5% 초과)"
    return (stop,target,None),None


def paper_v93_bracket(row,entry):
    return paper_v93_bracket_check(row,entry)[0]


def paper_v93_open_reason(state,kind,row,entry):
    a=state["accounts"][kind]; market=row["market"]
    if market in a["positions"]: return "동일 전략에서 이미 보유 중"
    if market in a["entered_today"]: return "동일 전략 당일 재진입 제한"
    if len(a["positions"])>=PAPER_MAX_POSITIONS: return f"전략 최대 보유 {PAPER_MAX_POSITIONS}종목 도달"
    bracket,why=paper_v93_bracket_check(row,entry)
    if bracket is None: return why
    if a["cash"]<PAPER_NOTIONAL: return "가상계좌 매수 가능 현금 부족"
    return None


def paper_v93_save_report(now,state,stats,audit=None):
    atomic_json(PAPER_V93_REPORT,{"version":"V10.6","fast_version":"V10.7","experiment_version":"V10.8","notification_version":PAPER_NOTICE_VERSION,"generated_at":now.isoformat(),"virtual_only":True,
                "strategy_rules":PAPER_V93_STRATEGIES,"initial_capital_each":PAPER_CAPITAL,
                "note":"확인 완료 1.5R+만 가상진입. 1~5% 순손절폭과 최신 가격 재검증. 스윙 1차 저항 전량 청산·7일 만기, 급등 레이더 실험 2R 목표 전량 청산·90분 만기·신호 유효 10분. 4H 단기 스윙은 1차 저항 전량 청산·24시간 만기·신호 유효 20분. 수수료·슬리피지 편도 각 0.05%. 실제 주문 없음. 신호 이후 완료 1분봉 종가 진입, 같은 봉 손절 우선, 지연 중 기존 보유 종목 재생, 늦은 신규 진입 소급 없음. MDD는 점검 시점 기준. V10.4 1m/5m+1m/15m+5m 비교형은 각각 1천만원 독립 계좌, 순 2R+ 및 1~5% 손절, 15분 신호 유효, 90분 만기, 구조 저항 또는 관측 저항 없는 경우 실험 2.5R 목표, 패턴별 거래 분류. V10.6 수급비교 1.5/2/3R 세 계좌: 실제 저항 앞에서 순 R 재계산, 신호 후 완료 1분봉 종가 진입, ±0.5% 가격 재검증, 15분 유효/90분 만기. REST 표본, 연속 CVD 아님. V10.7 빠른 계좌 3개: 첫 완전 1분봉 종가 20초 내 확인만, 지연 시 미체결; 새로 짝지은 기존 계좌는 신호 +5분 이후 완료봉부터 검증; 기존 S 조건과 과거 계좌 보존. V10.8 완화 계좌 4개: 진입 5분 이후, 15분 신호 유효/90분 보유, 동일 구조 및 호가 조건. 가상 전용.",
                "accounts":stats,"daily_equity":state.get("daily_equity",[]),"comparison106":v106_comparison_report(state),"comparison107":v107_fast_report(state)+"\n\n"+v108_comparison_report(state,audit),"comparison108":v108_comparison_report(state,audit),"comparison107_includes108":True,
                "positions":{k:a["positions"] for k,a in state["accounts"].items()}})


def v107_target_close(signal_at):
    """First entire minute starting no earlier than publication; never the partial signal minute."""
    stamp=pd.Timestamp(signal_at)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("신호 시각 오류")
    return stamp.tz_convert("UTC").ceil("min")+pd.Timedelta(minutes=1)


def v107_fast_target(item):
    source=item["kind"]
    if source not in V107_MODES: raise ValueError("빠른 계좌 키 오류")
    t=v107_target_close(item["signal_at"])
    if pd.Timestamp(item["target_close_at"])!=t: raise ValueError("목표 분봉 불일치")
    pat=item["row"]["rr_strategy"]["pattern"]
    if pat.get("mode")!=V107_TO_FLOW[source]: raise ValueError("원본 전략 불일치")
    if item.get("fast_source_id")!=f'{pat["mode"]}:{item["row"]["market"]}:{pat["confirmed_at"]}':
        raise ValueError("원본 신호 ID 불일치")
    return t


def v107_now():
    return pd.Timestamp(datetime.now(TZ)).tz_convert("UTC")


def v107_fast_walk(state,target):
    """Replay only already-open fast positions; no backdated new entries."""
    earliest={}
    for kind in V107_MODES:
        for m,p in state["accounts"][kind]["positions"].items():
            start=pd.Timestamp(p["cursor"])
            earliest[m]=min(earliest.get(m,start),start)
    for m,start in earliest.items():
        if start>=target: continue
        try:
            bars=paper_minute_bars(m,start,target)
            for kind in V107_MODES:
                if m in state["accounts"][kind]["positions"]:
                    paper_walk(state,kind,m,bars,target)
        except Exception as e:
            if isinstance(e,APIError) and "IP 차단" in str(e): raise
            for kind in V107_MODES:
                p=state["accounts"][kind]["positions"].get(m)
                if p is not None: p["stale"]=True


def v107_fast_report(state):
    lines=["⏱ V10.7 빠른 1m vs 기존 수급계좌 (동일 원본 신호·양쪽 종료만 비교)"]
    for quick,slow in V107_TO_FLOW.items():
        qa=state["accounts"].get(quick,{}); sa=state["accounts"].get(slow,{})
        q={z["fast_source_id"]:z for z in qa.get("closed",[]) if z.get("fast_source_id")}
        s={z["signal"]:z for z in sa.get("closed",[]) if z.get("signal")}
        pairs=sorted(set(q)&set(s))
        if pairs:
            qp=sum(q[k]["pnl"] for k in pairs); sp=sum(s[k]["pnl"] for k in pairs)
            qw=sum(q[k]["pnl"]>0 for k in pairs); sw=sum(s[k]["pnl"]>0 for k in pairs)
            lines.append(f'{V106_RATIOS[slow]:g}R | 공통 {len(pairs)}건 | 빠른 {qw}/{len(pairs)}승 {qp:+,.0f}원 / 기존 {sw}/{len(pairs)}승 {sp:+,.0f}원')
        else:
            lines.append(f'{V106_RATIOS[slow]:g}R | 공통 종료 표본 없음')
        n=len(qa.get("closed",[]))
        lines.append(f'  빠른 종료 {n}건'+(" · 비교 표본 부족(50건 미만)" if n<50 or len(pairs)<50 else " · 추가 검증 필요"))
    lines.append("빠른 계좌는 신호 뒤 첫 완전 1m 종가를 20초 내 조회, 늦으면 만료. 비교용 신규 기존계좌는 신호 +5분 이후 완료봉부터 검증. 가격·체결 여부 별도 기록; 실제 거래 아님.")
    return "\n".join(lines)


def v107_fast_pass(wait=False,no_telegram=False):
    """At most 121s waiting on a new signal, independent paper accounts only.
    Exact target bar and actual API-observation deadline; never backfill entry."""
    queue=paper_v93_queue_load()
    items=[x for x in queue["pending"] if x.get("kind") in V107_MODES]
    if not items: return 0
    state=paper_v93_load()
    state.pop("_radar_migration_pending",None)
    paper_prepare_alerts(state)
    processed=set(state.get("processed",[]))
    finished=set()
    groups={}
    fills=0
    def finish(x,status,reason,price=None,at=None):
        at=at or v107_now()
        paper_audit_update(queue,x,state,at,status,reason,price,at)
        finished.add(x["id"])
        processed.add(x["id"])
    for x in items:
        rec=paper_audit_register(queue,x)
        a=state["accounts"][x["kind"]]
        prior=next((p for p in list(a["positions"].values())+a["closed"] if p.get("signal")==x["id"]),None)
        if prior or x["id"] in processed or rec["status"]!="pending":
            if rec["status"]=="pending":
                finish(x,"filled" if prior else "unknown","기존 가상매수 장부 확인" if prior else "이전 처리 기록 사유 미확인",(prior or {}).get("entry"))
            finished.add(x["id"]); processed.add(x["id"])
            continue
        try: target=v107_fast_target(x)
        except (ValueError,TypeError,KeyError,OverflowError):
            finish(x,"rejected","빠른 진입 시각/원본 신호 불일치"); continue
        rec.update(target_close_at=target.isoformat(),source_signal_id=x["fast_source_id"])
        groups.setdefault(target,[]).append(x)
    window=pd.Timedelta(seconds=V107_WINDOW_SEC)
    wait_budget=125.0
    for target,group in sorted(groups.items()):
        now=v107_now()
        if now>target+window:
            for x in group: finish(x,"expired","첫 완료 1분봉 확인 기한 초과 · 소급 진입 금지")
            continue
        if now<target:
            if not wait: continue
            # Open positions can be caught up during otherwise idle time.
            v107_fast_walk(state,now.floor("min"))
            now=v107_now()
            delay=max(0.,(target-now).total_seconds()+1.)
            if delay>wait_budget:
                for x in group: finish(x,"expired","같은 실행 대기 한도 초과")
                continue
            if delay:
                print(f"V10.7 빠른 가상진입: {len(group)}계좌 신호 · 다음 완료봉까지 {delay:.0f}초 대기",flush=True)
                time.sleep(delay); wait_budget-=delay
            now=v107_now()
            if now<target: continue
        if now>target+window:
            for x in group: finish(x,"expired","첫 완료 1분봉 확인 기한 초과 · 소급 진입 금지")
            continue
        # Recheck current exchange status and available cash after existing exits.
        v107_fast_walk(state,target)
        try:
            active=set(v104_market_list()[0])
        except Exception as e:
            if isinstance(e,APIError) and "IP 차단" in str(e): raise
            for x in group: finish(x,"rejected","거래소 최신 정상 목록 조회 실패")
            continue
        by_market={}
        for x in sorted(group,key=lambda y:(-finite(y["row"]["rr_strategy"]["current"].get("rr"),0),y["row"]["market"])):
            m=x["row"]["market"]
            now=v107_now()
            if now>target+window:
                finish(x,"expired","첫 완료 1분봉 처리 기한 초과 · 소급 진입 금지"); continue
            if m not in active:
                finish(x,"rejected","거래소 정상 거래 목록 제외/주의"); continue
            if m not in by_market:
                try:
                    bars=paper_minute_bars(m,target-pd.Timedelta(minutes=1),target)
                    px=float(bars.trade_price.iloc[-1]) if len(bars)==1 and bars.ts.iloc[-1]==target-pd.Timedelta(minutes=1) else None
                    observed=v107_now()
                    by_market[m]=(px,observed)
                except Exception as e:
                    if isinstance(e,APIError) and "IP 차단" in str(e): raise
                    by_market[m]=(None,v107_now())
            px,observed=by_market[m]
            if observed>target+window or v107_now()>target+window:
                finish(x,"expired","첫 완료 1분봉 조회 지연 · 소급 진입 금지",px,observed); continue
            if observed<target or not positive(px):
                finish(x,"rejected","지정 완료 1분봉 실제 체결 없음/조회 실패"); continue
            kind=x["kind"]; a=state["accounts"][kind]
            day=str(target.tz_convert(TZ).date())
            if a["day_key"]!=day: a["day_key"]=day; a["entered_today"]=[]
            if any(p.get("stale") or pd.Timestamp(p["cursor"])<target for p in a["positions"].values()):
                finish(x,"rejected","기존 빠른 계좌 보유 시세 지연",px,observed); continue
            why=paper_v93_open_reason(state,kind,x["row"],px)
            if why is not None:
                finish(x,"rejected",why,px,observed); continue
            if not paper_open(state,kind,x["row"],px,target,x["id"],day):
                finish(x,"rejected","빠른 가상진입 재검증 실패",px,observed); continue
            p=a["positions"][m]
            p.update(fast_source_id=x["fast_source_id"],entry_observed_at=observed.isoformat(),
                     fast_signal_at=x["signal_at"],fast_target_close=target.isoformat(),
                     fast_delay_sec=(observed-pd.Timestamp(x["signal_at"])).total_seconds())
            finish(x,"filled","첫 완전 1분봉 종가 가상매수",px,observed)
            queue["audit"][x["id"]].update(filled_stop=p["stop"],filled_target=p["target1"],
                filled_rr=rr_net(px,p["stop"],p["target1"])[0],fast_delay_sec=p["fast_delay_sec"])
            fills+=1
    if finished:
        state["processed"]=sorted(processed)[-6000:]
        queue["pending"]=[x for x in queue["pending"] if x["id"] not in finished]
        paper_audit_trim(queue)
        stats=paper_stats(state,PAPER_V93_STRATEGIES)
        now=datetime.now(TZ)
        atomic_json(PAPER_V93_STATE,state)
        paper_v93_save_report(now,state,stats,queue["audit"])
        atomic_json(PAPER_V93_QUEUE,queue)
        print(f"V10.7 빠른 가상진입 {fills}/{len(finished)}건 | 전체 {len(V107_MODES)}개 빠른 계좌",flush=True)
        if not no_telegram and os.getenv("TELEGRAM_PAPER_CHAT_ID"):
            paper_flush_alerts(state,PAPER_V93_STATE)
    return fills



def paper_v93_run(no_telegram=False):
    now=datetime.now(TZ)
    cutoff=pd.Timestamp(now).tz_convert("UTC").floor("min")
    state=paper_v93_load()
    migrated=state.pop("_radar_migration_pending",False)
    queue=paper_v93_queue_load()
    initial=json.dumps(state,sort_keys=True,ensure_ascii=False)
    paper_prepare_alerts(state)
    initial_queue=json.dumps(queue,sort_keys=True,ensure_ascii=False)
    new_file=not PAPER_V93_STATE.exists()
    # 지연된 실행 중 이미 확정된 1분봉을 순서대로 재생하여 보유 포지션 청산 처리.
    earliest={}
    for a in state["accounts"].values():
        for market,p in a["positions"].items():
            ts=pd.Timestamp(p["cursor"])
            earliest[market]=min(earliest.get(market,ts),ts)
    for market,start in earliest.items():
        if start>=cutoff: continue
        try:
            bars=paper_minute_bars(market,start,cutoff)
            for kind,a in state["accounts"].items():
                if market in a["positions"]: paper_walk(state,kind,market,bars,cutoff)
        except Exception as e:
            if isinstance(e,APIError) and "IP 차단" in str(e): raise
            print("V10 가상 포지션 확인 보류:",market,type(e).__name__)
            for a in state["accounts"].values():
                if market in a["positions"]: a["positions"][market]["stale"]=True
    processed=set(state.get("processed",[]))
    pending=[]
    eligible=[]
    for x in queue["pending"]:
        rec=paper_audit_register(queue,x)
        if x["id"] in processed:
            # 상태/큐 저장 사이 중단 후 복구: 실제 매수 기록이 있는 경우에만 복원.
            a=state["accounts"][x["kind"]]
            filled=next((p for p in list(a["positions"].values())+a["closed"] if p.get("signal")==x["id"]),None)
            if rec["status"]=="pending":
                paper_audit_update(queue,x,state,now,"filled" if filled else "unknown",
                                   "기존 가상매수 장부 확인" if filled else "이전 처리 기록 있으나 사유 미확인",
                                   (filled or {}).get("entry"))
            continue
        if x["kind"] in V107_MODES:
            # Fast entries are exclusively processed by the deadline-aware path.
            if rec["status"]!="pending":
                processed.add(x["id"]); continue
            try: target=v107_fast_target(x)
            except (ValueError,TypeError,KeyError,OverflowError):
                paper_audit_update(queue,x,state,now,"rejected","빠른 진입 시각/원본 신호 불일치")
                processed.add(x["id"]); continue
            if pd.Timestamp(now)>target+pd.Timedelta(seconds=V107_WINDOW_SEC):
                paper_audit_update(queue,x,state,now,"expired","첫 완료 1분봉 확인 기한 초과 · 소급 진입 금지")
                processed.add(x["id"])
            else: pending.append(x)
            continue
        signal=pd.Timestamp(x["signal_at"])
        age=(cutoff-signal).total_seconds()/60
        ttl=V104_PAPER_TTL if x["kind"] in V104_MODES or x["kind"] in V106_MODES or x["kind"] in V108_MODES else RADAR_PAPER_AGE_MIN if x["kind"]=="radar" else S10_PAPER_AGE_MIN if x["kind"]=="short4h" else PAPER_SIGNAL_AGE_MIN
        if age>ttl:
            why=f"신호 유효시간 {ttl}분 초과 ({age:.1f}분)"
            if rec.get("last_wait_reason"): why+=" · 직전 "+rec["last_wait_reason"]
            paper_audit_update(queue,x,state,now,"expired",why)
            processed.add(x["id"])
        elif x.get("baseline_not_before") and cutoff<pd.Timestamp(x["baseline_not_before"]):
            paper_audit_update(queue,x,state,now,"pending","비교용 5분 이상 가격 재확인 대기")
            pending.append(x)
        elif cutoff-pd.Timedelta(minutes=1)>=signal:
            eligible.append(x)
        else:
            paper_audit_update(queue,x,state,now,"pending","신호 이후 완료된 1분봉 대기")
            pending.append(x)
    # 신호가 발행된 이후의 가장 최근 완료분봉 종가에서만 신규 가상진입.
    # 예약 실행 공백 동안의 진입은 소급하지 않고, 60분 이상 오래된 신호는 폐기.
    if eligible:
        try:
            active,warnings=markets_and_warnings()
            active=set(active)
        except APIError as e:
            if "IP 차단" in str(e): raise
            active=None; warnings={}
        # Refresh the complete modern warning/caution list only when new V10.8 entries are due.
        # This does not change the legacy account checks or the main alert condition.
        relaxed_clean=None
        if active is not None and any(x["kind"] in V108_MODES for x in eligible):
            try: relaxed_clean=set(v104_market_list()[0])
            except APIError as e:
                if "IP 차단" in str(e): raise
                print("V10.8 정상 종목 목록 재확인 보류",flush=True)
        marks={}
        if active is not None:
            for market in {x["row"]["market"] for x in eligible}:
                if market not in active or warnings.get(market): continue
                try:
                    bars=paper_minute_bars(market,cutoff-pd.Timedelta(minutes=1),cutoff)
                    if not bars.empty and bars.ts.iloc[-1]==cutoff-pd.Timedelta(minutes=1):
                        marks[market]=float(bars.trade_price.iloc[-1])
                except APIError as e:
                    if "IP 차단" in str(e): raise
                    print("V10 가상 진입가 보류:",market)
        # 전략별 동일 1천만원, 1건당 1백만원, 최대 5개. 동시 신호는 RR 높은 순서.
        for x in sorted(eligible,key=lambda y:finite(y["row"]["rr_strategy"]["current"].get("rr"),0),reverse=True):
            market=x["row"]["market"]; kind=x["kind"]
            if kind in V108_MODES:
                if relaxed_clean is None:
                    paper_audit_update(queue,x,state,now,"pending","정상 거래 목록 재확인 대기")
                    pending.append(x); continue
                if market not in relaxed_clean:
                    paper_audit_update(queue,x,state,now,"rejected","거래소 정상 목록 제외/주의·경보")
                    processed.add(x["id"]); continue
            if active is None or (market in active and not warnings.get(market) and market not in marks):
                paper_audit_update(queue,x,state,now,"pending","거래 가능 목록 조회 실패" if active is None else "최신 완료 1분봉 없음/조회 실패")
                pending.append(x); continue
            if market not in active or warnings.get(market):
                paper_audit_update(queue,x,state,now,"rejected","거래지원 목록 제외 또는 거래소 주의/경보")
                processed.add(x["id"]); continue
            a=state["accounts"][kind]
            day=str(now.date())
            if a["day_key"]!=day:
                a["day_key"]=day; a["entered_today"]=[]
            if any(p.get("stale") for p in a["positions"].values()):
                paper_audit_update(queue,x,state,now,"pending","기존 보유 종목 시세 지연",marks[market],cutoff)
                pending.append(x); continue
            why=paper_v93_open_reason(state,kind,x["row"],marks[market])
            if why is None and paper_open(state,kind,x["row"],marks[market],cutoff,x["id"],day):
                rec=paper_audit_update(queue,x,state,now,"filled","신호 이후 완료 1분봉 가상매수",marks[market],cutoff)
                if kind in V106_MODES or kind in V108_MODES:
                    filled=a["positions"][market]
                    rec.update(filled_stop=filled["stop"],filled_target=filled["target1"],filled_rr=rr_net(filled["entry"],filled["stop"],filled["target1"])[0])
            else:
                paper_audit_update(queue,x,state,now,"rejected",why or "가상매수 재검증 실패",marks[market],cutoff)
            processed.add(x["id"])
    state["processed"]=sorted(processed)[-6000:]
    queue["pending"]=pending
    for rec in queue["audit"].values():
        if rec.pop("upgrade_notice_pending",False):
            paper_event(state,f'⚠️ 동일 봉 등급 상승 | {rec["market"].removeprefix("KRW-")} {rec.get("first_grade")}→{rec["grade"]} · 4H\n'
                              f'이전 가격 검증 결과: {rec["reason"]}\n동일 확정봉 재매수하지 않음 | 새 신호가 {paper_report_price(rec.get("highest_grade_price"))}',
                              key=("grade",rec["strategy"],rec["market"],rec["signal_at"],rec.get("grade")),
                              kind="decision",occurred_at=now)
    paper_audit_trim(queue)
    stats=paper_stats(state,PAPER_V93_STRATEGIES)
    summary=paper_detailed_summary(now,state,stats,audit=queue["audit"])
    print(summary,flush=True)
    due=now.hour>=22 and state.get("last_report_day")!=str(now.date())
    daily=state.setdefault("daily_equity",[])
    if now.hour>=22 and not any(x["date"]==str(now.date()) for x in daily[-2:]):
        daily.append({"date":str(now.date()),"checked_at":now.isoformat(),"accounts":stats})
        state["daily_equity"]=daily[-400:]
    # Persist before notification; no trade/diagnostic is removed simply because Telegram failed.
    queue_changed=json.dumps(queue,sort_keys=True,ensure_ascii=False)!=initial_queue
    if new_file or migrated or json.dumps(state,sort_keys=True,ensure_ascii=False)!=initial or queue_changed or not PAPER_V93_REPORT.exists():
        atomic_json(PAPER_V93_STATE,state)
        paper_v93_save_report(now,state,stats,queue["audit"])
        print("V10 독립 가상계좌/성적표 저장 완료")
    if queue_changed:
        atomic_json(PAPER_V93_QUEUE,queue)
    # Per-execution buy/exit/important rejection events; never wait for 22:00.
    # A failed batch stays queued. Daily report is a separate message.
    if not no_telegram and os.getenv("TELEGRAM_PAPER_CHAT_ID"):
        ok=paper_flush_alerts(state,PAPER_V93_STATE)
        if ok and (due or new_file):
            time.sleep(1.1)
            if paper_send(summary):
                if due:
                    state["last_report_day"]=str(now.date())
                    atomic_json(PAPER_V93_STATE,state)


def paper_audit_self_test():
    import tempfile
    from unittest.mock import patch
    now=datetime(2027,1,2,12,11,tzinfo=TZ)
    stamp=pd.Timestamp(now).tz_convert("UTC")
    def candidate(m,signal):
        pat={"confirmed":True,"confirmed_at":signal.isoformat(),"floor":56.,"max_price":57.45}
        plan={"entry":56.4,"stop":55.7571,"target1":60.3786,"rr":5.11,"risk_pct":1.34}
        return {"id":f"short4h:{m}:{signal.isoformat()}","kind":"short4h","signal_at":signal.isoformat(),
                "row":{"market":m,"live_price":56.4,"rr_strategy":{"status":"current","pattern":pat,"live_price":56.4,"support":56.,"current":plan}}}
    a=candidate("KRW-FILL",stamp-pd.Timedelta(minutes=3))
    b=candidate("KRW-LOW",stamp-pd.Timedelta(minutes=3))
    c=candidate("KRW-EXPIRE",stamp-pd.Timedelta(minutes=25))
    d=candidate("KRW-WAIT",stamp)
    assert paper_v93_bracket_check(b["row"],56.2)[1].startswith("순손절폭")
    assert "±2%" in paper_v93_bracket_check(b["row"],58.0)[1]
    assert "상한" in paper_v93_bracket_check(b["row"],57.5)[1]
    assert paper_v93_bracket_check(a["row"],56.4)[0] is not None
    import copy
    grade_queue={"audit":{},"pending":[]}
    low=copy.deepcopy(a); low["row"]["rr_strategy"]["current"]["rr"]=1.9
    grade_rec=paper_audit_register(grade_queue,low)
    grade_rec.update(status="rejected",reason="이전 검증 실패")
    assert paper_audit_duplicate(grade_queue,a)
    assert grade_rec["first_grade"]=="B" and grade_rec["grade"]=="S" and grade_rec["status"]=="rejected"
    assert grade_rec["signal_rr"]==1.9 and grade_rec["highest_grade_rr"]==5.11 and grade_rec["upgrade_notice_pending"]
    assert not paper_audit_duplicate(grade_queue,a)
    assert grade_queue["pending"]==[]
    with tempfile.TemporaryDirectory() as tmp:
        st=Path(tmp)/"state.json"; qp=Path(tmp)/"queue.json"; rp=Path(tmp)/"report.json"
        initial={"schema":1,"pending":[a,b,c,d],"seen":[x["id"] for x in (a,b,c,d)]}
        atomic_json(st,paper_v93_new_state()); atomic_json(qp,initial)
        clock=[now]; messages=[]; fail=[True]
        class FixedDate(datetime):
            @classmethod
            def now(cls,tz=None): return clock[0].astimezone(tz)
        def fake_bars(m,start,finish):
            p=56.2 if m=="KRW-LOW" else 56.4
            if clock[0]>now and m=="KRW-FILL":
                return pd.DataFrame([dict(ts=finish-pd.Timedelta(minutes=1),opening_price=56.4,high_price=56.5,low_price=55.,trade_price=55.5)])
            return pd.DataFrame([dict(ts=finish-pd.Timedelta(minutes=1),opening_price=p,high_price=p,low_price=p,trade_price=p)])
        def send(msg):
            messages.append(msg); return not fail[0]
        with patch.dict(os.environ,{"TELEGRAM_PAPER_CHAT_ID":"test"}),patch.dict(globals(),{
            "PAPER_V93_STATE":st,"PAPER_V93_QUEUE":qp,"PAPER_V93_REPORT":rp,
            "datetime":FixedDate,"paper_minute_bars":fake_bars,
            "markets_and_warnings":lambda:(["KRW-FILL","KRW-LOW","KRW-EXPIRE","KRW-WAIT"],{}),
            "paper_send":send}):
            paper_v93_run(False)
            q=paper_v93_queue_load(); x=q["audit"]
            assert x[a["id"]]["status"]=="filled"
            assert x[b["id"]]["status"]=="rejected" and "1% 미만" in x[b["id"]]["reason"] and x[b["id"]]["observed_price"]==56.2
            assert x[c["id"]]["status"]=="expired" and "20분 초과" in x[c["id"]]["reason"] and x[c["id"]]["observed_price"] is None
            assert x[d["id"]]["status"]=="pending"
            saved=paper_v93_load()
            assert len(saved["pending_alerts"])==3 and "가상매수" in messages[-1]
            fail[0]=False; clock[0]=now+timedelta(minutes=3)
            paper_v93_run(False)
            q=paper_v93_queue_load()
            assert q["audit"][d["id"]]["status"]=="filled"
            assert "가상손절" in messages[-1] and "가상매수" in messages[-1]
            assert paper_v93_load()["pending_alerts"]==[]
            assert len(paper_v93_load()["accounts"]["short4h"]["closed"])==1
            n=len(messages); paper_v93_run(False); assert len(messages)==n
            assert "매수 2 (50.0%)" in paper_audit_summary(q["audit"])
            before=(st.read_bytes(),qp.read_bytes(),rp.read_bytes())
            assert "최근 미체결" in paper_saved_report(True)
            assert before==(st.read_bytes(),qp.read_bytes(),rp.read_bytes())
    print("V10.3 AUDIT SELF-TEST PASS: 등급 추적, 실제 가격, 미체결 사유, 만료, 대기, 매수/손절, 실패 재발송, 수동 조회 보존")


def paper_report_self_test():
    import tempfile
    from unittest.mock import patch
    now=datetime(2027,1,2,6,5,tzinfo=TZ)
    state=paper_v93_new_state()
    t=now.isoformat(); a=state["accounts"]["short4h"]
    record={"market":"KRW-TEST","entry":100.,"stop":96.,"target1":105.,"target2":110.,
            "cost":1000000.,"pnl":75000.,"return_pct":7.5,"proceeds":1075000.,
            "entry_at":t,"exit_bar_at":t,"exit_reason":"2차 목표","r_multiple":1.5,
            "fills":[{"qty":10.,"reference_price":105.,"reason":"1차 목표"},{"qty":20.,"reference_price":108.,"reason":"2차 목표"}]}
    a["closed"].append(record); a["cash"]+=75000
    b=state["accounts"]["radar"]
    b["cash"]-=1000000
    b["positions"]["KRW-OPEN"]={"market":"KRW-OPEN","entry":100.,"mark":99.,"mark_at":t,
                               "entry_at":t,"cost":1000000.,"qty":9990.,"proceeds":0.,
                               "stop":96.,"target1":108.,"target2":None,"stale":True}
    stats=paper_stats(state,PAPER_V93_STRATEGIES)
    before=json.dumps(state,sort_keys=True)
    msg=paper_detailed_summary(now,state,stats)
    assert "평균 청산 107원" in msg and "1차 목표 105원" in msg and "+75,000원" in msg and "시세 지연" in msg,msg
    assert "TEST" in msg and "OPEN" in msg and "06:05" in msg and json.dumps(state,sort_keys=True)==before
    no_fill={**record,"fills":[]}
    assert "청산 미확인" in paper_report_closed("short4h",no_fill)
    assert len(paper_message_chunks("😀"*4000))>1
    assert all(len(p.encode("utf-16-le"))//2<=3400 for p in paper_message_chunks("😀"*4000))
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"state.json"; q=Path(tmp)/"report.json"
        atomic_json(p,state); atomic_json(q,{"virtual_only":True,"generated_at":t,"accounts":stats})
        original=(p.read_bytes(),q.read_bytes())
        sent=[]
        with patch.dict(globals(),{"PAPER_V93_STATE":p,"PAPER_V93_REPORT":q,"paper_send":lambda text:sent.append(text) or True}):
            paper_saved_report(True); assert not sent
            paper_saved_report(False); assert len(sent)==1 and "수동 조회" in sent[0]
        assert original==(p.read_bytes(),q.read_bytes())
    larger={**state,"accounts":{**state["accounts"],"short4h":{**a,"closed":[record.copy() for _ in range(20)]}}}
    assert "최근 종료 거래 12/20건" in paper_detailed_summary(now,larger,stats)
    print("V10.2 PAPER REPORT SELF-TEST PASS: 실제 장부 체결가, 분할 청산, 순손익, 보유 시세 지연, 길이, 읽기 전용")


def paper_self_test():
    state=paper_new_state()
    cut=pd.Timestamp("2026-12-30T03:00:00Z")
    row={"market":"KRW-TEST","live_price":100,"liquid":True,"warning":False,"grade":"A","score":85}
    assert paper_open(state,"A",row,100,cut,"signal1","day1")
    assert not paper_open(state,"A",row,100,cut,"signal1","day1")
    pos=state["accounts"]["A"]["positions"]["KRW-TEST"]
    assert abs(state["accounts"]["A"]["cash"]-9_000_000)<1e-6
    assert not state["accounts"]["PRO"]["positions"]
    # 같은 봉에서 목표/손절 동시 터치 -> 손절 우선.
    both=pd.DataFrame([dict(ts=cut,opening_price=100,high_price=120,low_price=90,trade_price=103)])
    paper_walk(state,"A","KRW-TEST",both,cut+pd.Timedelta(minutes=1))
    st=paper_stats(state)["A"]
    assert st["closed_trades"]==1 and st["losses"]==1 and abs(st["realized_pnl"]+30000)<1e-6
    assert not paper_open(state,"A",row,100,cut+pd.Timedelta(minutes=2),"signal2","day1")
    # 부분익절 후 2차 도달 시 종료 수익률은 비용 포함 7.5%.
    assert paper_open(state,"PRO",row,100,cut,"signal1","day1")
    p=state["accounts"]["PRO"]["positions"]["KRW-TEST"]
    bar=pd.DataFrame([dict(ts=cut,opening_price=100,high_price=p["target1"]+0.01,low_price=99,trade_price=p["target1"])])
    paper_walk(state,"PRO","KRW-TEST",bar,cut+pd.Timedelta(minutes=1))
    assert abs(p["qty"]-p["qty_initial"]/2)<1e-8
    t=cut+pd.Timedelta(minutes=1)
    bp=pd.DataFrame([dict(ts=t,opening_price=p["target1"],high_price=p["target2"]+0.01,low_price=100,trade_price=p["target2"])])
    paper_walk(state,"PRO","KRW-TEST",bp,t+pd.Timedelta(minutes=1))
    assert abs(paper_stats(state)["PRO"]["realized_pnl"]-75000)<1e-6
    for r,expected in [(1.4,"나쁨"),(1.5,"보통"),(2,"좋음"),(3,"매우 좋음"),(4,"최우수")]:
        assert rr_quality(r)==expected
    # 실제 가상 체결가가 달라져 RR 기준 미달이면 RR 계좌 신규 진입 배제.
    r={**row,"rr_ma5":96,"ma20":95,
       "rr_strategy":{"status":"current","live_price":100,"support":97,
                      "current":{"stop":96.9,"target1":110,"target2":120,"rr":3.0}}}
    assert paper_bracket(r,"RR2",100) is not None
    assert paper_bracket(r,"RR3",102) is None
    assert paper_bracket(r,"RR2",104) is None
    assert paper_stats(state)["RR2"]["win_rate_pct"] is None
    assert "표본 없음" in paper_summary(datetime.now(TZ),state,paper_stats(state))
    print("PAPER SELF-TEST PASS: 독립 계좌, 중복방지, 손절 우선, 분할익절, 비용, 승률")


def rr_self_test():
    import numpy as np
    checked=datetime(2026,12,30,12,15,tzinfo=TZ)
    bd=day_boundary(checked)
    cut=pd.Timestamp(checked).tz_convert("UTC").floor("240min")
    c=np.linspace(95,99.5,80)
    lows=c-0.8
    lows[70]=96.6
    df=pd.DataFrame({"ts":pd.date_range(end=cut-pd.Timedelta(hours=4),periods=len(c),freq="4h"),
                     "trade_price":c,"high_price":c+0.9,"low_price":lows})
    row={"market":"KRW-TEST","score":74,"grade":"B","pro_score":None,"daily_score":58,
         "rsi_advanced":56,"volume_ratio":1.8,"cmf":0.15,"macd":1,"signal":0.8,
         "price":100,"rr_ma5":99,"ma20":98,"warning":False,"liquid":True,"overheat":False,
         "h4_up":True,"rr_daily_resistances":[110,120]}
    ms=int(checked.timestamp()*1000)
    def t(price, timestamp=ms):
        return {"trade_price":price,"timestamp":ms,"trade_timestamp":timestamp}
    current=rr_plan(row,df,t(100),checked,bd)
    assert current["status"]=="current",current
    assert 1<=current["current"]["risk_pct"]<=5
    assert current["current"]["rr"]>=2
    assert current["current"]["target2"]>current["current"]["target1"]
    waiting=rr_plan(row,df,t(104),checked,bd)
    assert waiting["status"]=="waiting",waiting
    plan=waiting["waiting"]
    assert plan["entry_min"]<=plan["entry_max"]<104
    assert plan["rr"]>=2-1e-9 and plan["entry_max"]<=plan["max_entry_2r"]+1e-8
    assert 1-1e-7<=plan["risk_pct"]<=5+1e-7
    tight=rr_plan({**row,"rr_ma5":96.5,"ma20":96},df,t(97.5),checked,bd)
    assert tight["status"]=="current" and 1<=tight["current"]["risk_pct"]<3,tight
    wide=rr_plan(row,df,t(102),checked,bd)
    assert wide["status"]!="current" and wide["current"]["risk_pct"]>5,wide
    assert wide["current"]["stop"]==current["current"]["stop"] # 구조적 손절가를 강제로 당기지 않음
    blocked=rr_plan({**row,"rr_daily_resistances":[101,110,120]},df,t(100),checked,bd)
    assert blocked["status"]=="excluded",blocked # nearer resistance can't be skipped
    assert rr_plan({**row,"warning":True},df,t(100),checked,bd)["status"]=="excluded"
    assert rr_plan({**row,"rr_daily_resistances":[]},df,t(100),checked,bd)["status"]=="excluded"
    assert rr_plan(row,df,t(100,ms-700000),checked,bd)["status"]=="excluded"
    assert rr_plan(row,df,t(100),checked+timedelta(hours=4),bd)["status"]=="excluded"
    assert rr_plan(row,df.drop(index=60),t(100),checked,bd)["status"]=="excluded"
    net,_=rr_net(100,95,110)
    assert 0<net<2
    e=rr_max_entry(95,110,2)
    assert abs(rr_net(e,95,110)[0]-2)<1e-9
    sample=[{**row,"rr_strategy":current},{**row,"market":"KRW-WAIT","rr_strategy":waiting}]
    assert len(rr_rank(sample,"current"))==1 and len(rr_rank(sample,"waiting"))==1
    assert "1차 저항" in rr_report(sample)
    print("RR SELF-TEST PASS: 실제 구조 손익비/대기 구간/비용/근거리 저항/누락·경보 제외")


def self_test():
    import numpy as np
    import tempfile
    # 외부 API나 실제 텔레그램에 접속하지 않는 합성 데이터 테스트
    global HISTORY_FILE
    now=datetime(2026,12,30,8,30,tzinfo=TZ)
    cutoff=day_boundary(now)
    assert cutoff.tz_convert(TZ).hour==9 and cutoff.tz_convert(TZ).day==29
    assert day_boundary(now+timedelta(hours=1)).tz_convert(TZ).day==30
    n=240
    rng=np.random.default_rng(27)
    c=100+np.cumsum(rng.normal(0.25,1,n))
    idx=pd.date_range(end=cutoff-pd.Timedelta(days=1),periods=n,freq="D")
    df=pd.DataFrame({"ts":idx,"trade_price":c,"opening_price":c*.997,"high_price":c*1.03,
                     "low_price":c*.97,"candle_acc_trade_volume":rng.uniform(100000,900000,n),
                     "candle_acc_trade_price":c*1_000_000})
    core=analyze("KRW-TEST",df.tail(200))
    adv=advanced(df.tail(200),core,df,market_context(df),cutoff)
    adv["warning"]=False
    assert core["score"]==adv["score"] and core["grade"]==adv["grade"]
    assert min(sum(core["v7_score_parts"].values()),100)==core["score"] and "7" in core["v7_returns_pct"]
    assert 0<=adv["daily_score"]<=85
    assert adv["rs7"]==0 and adv["rs20"]==0
    assert len(corrected_rsi(pd.Series(np.arange(40))))==40
    assert corrected_rsi(pd.Series(np.arange(40))).iloc[-1]==100
    assert corrected_rsi(pd.Series(np.ones(40))).iloc[-1]==50
    t={"timestamp":int((cutoff+pd.Timedelta(hours=6)).timestamp()*1000),
       "trade_price":float(c[-1]*1.02),"opening_price":float(c[-1]),
       "high_price":float(c[-1]*1.03),"low_price":float(c[-1]*.98),
       "acc_trade_volume":float(adv["avg_volume"]),"acc_trade_price":float(c[-1]*adv["avg_volume"])}
    live_fields(adv,t,cutoff)
    assert abs(adv["live_pace"]-4)<1e-6
    provisional(adv,df,t,cutoff)
    assert adv.get("live_score") is not None
    assert adv["grade"]==core["grade"]
    with tempfile.TemporaryDirectory() as d:
        old=HISTORY_FILE
        HISTORY_FILE=Path(d)/"scan_history.json"
        try:
            h={"latest":{"KRW-V7":{"grade":"A","score":88,"price":10}},"events":[{"old":True}]}
            first=update_history(h,[adv],["KRW-TEST"],now,cutoff,True)
            assert first["first"] and "v7_snapshot" in h and h["events"]==[{"old":True}]
            adv2={**adv,"grade":"A","score":85}
            prev=h["latest"]["KRW-TEST"]["grade"]
            second=update_history(h,[adv2],["KRW-TEST"],now,cutoff+pd.Timedelta(days=1),True)
            assert bool(second["new_a"])==(prev!="A")
            no_data=update_history(h,[],["KRW-TEST"],now,cutoff+pd.Timedelta(days=2),True)
            assert not no_data["dropped_a"] and h["latest"]["KRW-TEST"]["grade"]=="A"
            changed=update_history(h,[{**adv2,"grade":"B","score":75}],["KRW-TEST"],now,cutoff+pd.Timedelta(days=3),True)
            assert changed["dropped_a"]==["KRW-TEST"]
            atomic_json(HISTORY_FILE,h)
            assert load_history()["latest"]["KRW-TEST"]["grade"]=="B"
        finally:
            HISTORY_FILE=old
    rep=replay({"KRW-TEST":df},20,cutoff)
    assert rep["market_count"]==1 and sum(v["signals_with_entry"] for v in rep["results"].values())>0
    assert isinstance(telegram_text(now,cutoff,market_context(df),[adv],first,"1/1"),str)
    rr_self_test()
    paper_self_test()
    compact=compact_report(now,cutoff,market_context(df),[adv],first,"1/1",1,0)
    assert "UPBIT V10" in compact and "손익비" in compact and "scan_latest.json" in compact
    assert len(compact.splitlines())<=36 and len(compact)<3500
    print("COMPACT REPORT SELF-TEST PASS")
    print("SELF-TEST PASS: 일봉 경계, V7 보존, 지표, 장중 분리, 이력, 백테스트, 알림 문자열")



# ============================================================
# V10 장중 경량 감시: 확정 일봉 캐시 + 실시간 ticker + 확정 4H
# ============================================================
WATCH_CACHE = Path("watch_daily_cache.json.gz")
WATCH_STATE = Path("watch_state.json")
WATCH_MIN_HOURS = 0.5
WATCH_COOLDOWN = 30 * 60
WATCH_COLUMNS = ["opening_price", "high_price", "low_price", "trade_price",
                 "candle_acc_trade_volume", "candle_acc_trade_price"]


def watch_cache_load(boundary, markets):
    import gzip
    if not WATCH_CACHE.exists():
        return None
    try:
        with gzip.open(WATCH_CACHE, "rt", encoding="utf-8") as f:
            obj = json.load(f)
        if obj.get("schema") != 1 or obj.get("boundary") != boundary.isoformat():
            return None
        if not isinstance(obj.get("rows"), dict):
            return None
        if sum(m in obj["rows"] for m in markets) < 0.85 * len(markets):
            return None
        return obj["rows"]
    except (OSError, ValueError, TypeError):
        return None


def watch_cache_build(boundary, markets):
    import gzip
    rows = {}
    errors = 0
    for i, market in enumerate(markets, 1):
        try:
            df = candles(market, boundary)
            if len(df) >= MIN_CANDLES and df.ts.iloc[-1] == boundary - pd.Timedelta(days=1):
                base = analyze(market, df)
                if base is not None:
                    rows[market] = {
                        "grade": base["grade"],
                        "avg_volume": finite(df.candle_acc_trade_volume.tail(20).mean(), 0),
                        "avg_turnover": finite(df.candle_acc_trade_price.tail(20).mean(), 0),
                        "ma5": float(df.trade_price.tail(5).mean()),
                        "ma20":float(df.trade_price.tail(20).mean()),
                        "resistances":[v for _,v in confirmed_pivots(df,window=3,lookback=90)],
                        "bars":[[t.isoformat(), *vals] for t, *vals in df[["ts", *WATCH_COLUMNS]].itertuples(index=False,name=None)],
                    }
        except APIError as e:
            if "IP 차단" in str(e):
                raise
            errors += 1
        except Exception:
            errors += 1
        if i % 100 == 0 or i == len(markets):
            print(f"일봉 캐시 준비 {i}/{len(markets)}",flush=True)
    if len(rows) < 0.85 * len(markets) or errors > 0.05 * len(markets):
        raise RuntimeError(f"일봉 캐시 데이터 부족: {len(rows)}/{len(markets)}, 오류 {errors}; 기존 상태 보존")
    if day_boundary(datetime.now(TZ)) != boundary:
        raise RuntimeError("일봉 마감 경계 변경: 다음 점검에 재시도")
    tmp = WATCH_CACHE.with_name(WATCH_CACHE.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=5) as f:
        json.dump(clean_json({"schema":1,"boundary":boundary.isoformat(),"rows":rows}),
                  f, ensure_ascii=False, allow_nan=False, separators=(",",":"))
    os.replace(tmp, WATCH_CACHE)
    return rows


def watch_partial(market, cached, tick, now, boundary, warning, btc=None):
    """현재가/당일 누적 OHLCV로 미확정 일봉 구성. 확정 등급 파일에는 쓰지 않음."""
    snapshot, _ = rr_price_snapshot(tick, pd.Timestamp(now).tz_convert("UTC"), boundary)
    if snapshot is None:
        return None
    stamp = pd.to_datetime(tick["timestamp"],unit="ms",utc=True)
    hours = (stamp - boundary).total_seconds()/3600
    if hours < WATCH_MIN_HOURS:
        return None
    src = ("opening_price","high_price","low_price","trade_price","acc_trade_volume","acc_trade_price")
    vals = [finite(tick.get(k)) for k in src]
    if any(v is None for v in vals):
        return None
    o,h,l,p,v,turn = vals
    if not (0 < l <= min(o,p) <= max(o,p) <= h and v >= 0 and turn >= 0):
        return None
    frame = pd.DataFrame(cached["bars"][-199:],columns=["ts",*WATCH_COLUMNS])
    frame["ts"] = pd.to_datetime(frame.ts,utc=True)
    frame[WATCH_COLUMNS] = frame[WATCH_COLUMNS].astype(float)
    if len(frame)<MIN_CANDLES or frame.ts.iloc[-1] != boundary-pd.Timedelta(days=1):
        return None
    daily_patterns=pattern_daily(frame,btc)
    frame.loc[len(frame)] = [boundary,*vals]
    row = analyze(market,frame)
    if row is None:
        return None
    c,h,l,v = frame.trade_price,frame.high_price,frame.low_price,frame.candle_acc_trade_volume
    cmf = ratio((((2*c-h-l)/(h-l).replace(0,math.nan)).fillna(0)*v).tail(20).sum(),
                v.tail(20).sum())
    rsi = finite(corrected_rsi(c).iloc[-1])
    pace = finite(ratio(vals[-2], cached["avg_volume"]*hours/24),0)
    row.update(confirmed_grade=cached["grade"], rsi_advanced=rsi, cmf=finite(cmf), **daily_patterns,
               live_pace=pace, warning=bool(warning), live_price=p,
               liquid=bool(cached["avg_turnover"]>=MIN_TURNOVER),
               overheat=bool(rsi is None or rsi>=70 or row["extension"]>=8 or row["ma20_distance"]>=15),
               live_ma5=float(c.tail(5).mean()), live_ma20=float(c.tail(20).mean()),
               rr_ma5=cached["ma5"], ma20=cached["ma20"],
               rr_daily_resistances=cached["resistances"])
    return row


def rr_live_pass(row):
    """장중 독립 선별. 거래량은 24시간 균등 속도 가정(참고)으로 평가."""
    rsi=finite(row.get("rsi_advanced"))
    return bool(not row.get("warning") and row.get("liquid") and not row.get("overheat")
                and rsi is not None and 45<=rsi<=65
                and finite(row.get("live_pace"),0)>=1.5 and positive(row.get("cmf"))
                and finite(row.get("macd"),-math.inf)>finite(row.get("signal"),math.inf)
                and row["price"]>max(row["rr_ma5"],row["ma20"],row["live_ma5"],row["live_ma20"]))


def watch_state_load():
    if not WATCH_STATE.exists():
        return {"schema":1,"markets":{}}
    with WATCH_STATE.open(encoding="utf-8") as f:
        state=json.load(f)
    if state.get("schema")!=1 or not isinstance(state.get("markets"),dict):
        raise ValueError("장중 알림 이력 이상: 기존 상태 보존")
    return state


def watch_tier(plan):
    r=finite(plan.get("rr"),0) if plan else 0
    return 4 if r>=4-1e-9 else 3 if r>=3-1e-9 else 2 if r>=2-1e-9 else 1 if r>=1.5-1e-9 else 0


def watch_transition(previous,row,strategy,now):
    """신규 상태/등급 상승만 발송. 미확인 RR(None)은 이전 상태 유지."""
    before = previous or {}
    after = dict(before)
    events = []
    epoch = int(now.timestamp())
    a = bool(row["grade"]=="A" and row["confirmed_grade"]!="A" and row["liquid"] and not row["warning"])
    was_a = bool(before.get("a"))
    if a and not was_a and epoch-before.get("last_a",0)>=WATCH_COOLDOWN:
        events.append("a")
        after["last_a"]=epoch
    if a or "a" in before:
        after["a"]=a
    if strategy is not None:
        status = strategy.get("status")
        status = status if status in ("current","waiting","watch") else "none"
        plan = strategy.get(status)
        tier = watch_tier(plan)
        if not tier:
            status="none"
        old_status,old_tier=before.get("rr_status","none"),before.get("rr_tier",0)
        # 기존 알림의 대기 가격 범위 안에서 새 현재가 계획이 확인된 경우에만 도달로 표기.
        old_band=before.get("wait_band")
        reached=bool(status=="current" and old_status=="waiting" and old_band
                     and old_band[0]<=row["live_price"]<=old_band[1])
        upgraded=status==old_status and tier>old_tier
        changed=status!="none" and status!=old_status
        # 2R→3R→4R 또는 대기→현재가 진입은 즉시. 같은 단계 재출현만 30분 제한.
        last_key=f"last_{status}_{tier}"
        signature_recent=epoch-before.get(last_key,0)<WATCH_COOLDOWN
        pat_stamp=(strategy.get("pattern") or {}).get("confirmed_at")
        stamp_key=f"last_pattern_{status}_{tier}"
        same_confirmation=bool(pat_stamp and before.get(stamp_key)==pat_stamp)
        if (changed or upgraded) and (not signature_recent or upgraded or reached) and (not same_confirmation or upgraded or reached):
            if pat_stamp:
                after[stamp_key]=pat_stamp
            events.append("arrival" if reached else ("upgrade" if upgraded else status))
            after[last_key]=epoch
            if status=="waiting":
                after["wait_band"]=[plan["entry_min"],plan["entry_max"]]
        if status!="waiting":
            after.pop("wait_band",None)
        if status!="none" or "rr_status" in before:
            after["rr_status"],after["rr_tier"]=status,tier
    return after,events


def watch_event_text(row,strategy,events):
    market=row["market"]
    p=rr_price_text(row["live_price"])
    lines=[]
    if "a" in events:
        lines.append(f"⭐ {market} | 신규 잠정 A {row['score']}점 (확정 {row['confirmed_grade']}, 추세 관찰)")
        lines.append(f"현재 {p}원 | RSI {fnum(row['rsi_advanced'])} | 거래량 속도 {fnum(row['live_pace'],1,'x')}"
                     + (" | 추격 주의" if row["overheat"] else ""))
    for e in events:
        if e=="a":
            continue
        status=strategy["status"]; plan=strategy[status]
        label={"arrival":"대기 진입가 도달·재검증 통과","upgrade":"손익비 등급 상승",
               "current":"신규 반등 확인","waiting":"신규 눌림목 대기","watch":"B 관찰 (1.5~2R)"}[e]
        entry=rr_price_text(plan["entry"]) if status in ("current","watch") else f"{rr_price_text(plan['entry_min'])}~{rr_price_text(plan['entry_max'])}"
        pattern_name=(strategy.get("pattern") or {}).get("name")
        if pattern_name:
            label=f"{pattern_name} · {label}"
        if (strategy.get("pattern") or {}).get("early_probe"):
            label=f"{pattern_name} · B 초기 반등 실험 (S/A 아님)"
        lines += [f"🎯 {market} | {label} | {rr_quality(plan['rr'])}",
                  f"현재 {p}원 | {'관찰 가격' if status=='watch' else '진입 참고' if status=='current' else '대기 진입'} {entry}원",
                  f"손절 {rr_price_text(plan['stop'])}원 (-{plan['risk_pct']:.2f}%) | 목표 {rr_price_text(plan['target1'])}원 (+{plan['reward_pct']:.2f}%)",
                  f"순손익비 1:{plan['rr']:.2f}"+(" (대기 상단 기준)" if status=="waiting" else ""),
                  "해석: "+("지지 부근 초기 반등 확인, 확정 전략은 추가 검증 필요" if (strategy.get("pattern") or {}).get("early_probe") else "지지·저항 기반 구조 계획, 대기 가격 도달 시 재검증" if status=="waiting" else "확정 봉 기반 구조 손익비 조건 충족 (승률 보장 아님)")]
    return "\n".join(lines)


def watch_run(no_telegram=False):
    now=datetime.now(TZ)
    boundary=day_boundary(now)
    print("UPBIT V10 기존 일봉 장중 감시",now.isoformat(),flush=True)
    state=watch_state_load()
    # 최초 30분은 당일 거래량 속도 왜곡 방지. 경계 갱신은 30분 뒤 첫 점검에서 수행.
    if (pd.Timestamp(now).tz_convert("UTC")-boundary).total_seconds()/3600 < WATCH_MIN_HOURS:
        print("일봉 마감 직후 30분: 장중 신호 판정 대기")
        return
    markets,warnings=markets_and_warnings()
    if not markets:
        raise APIError("KRW 마켓 없음")
    cache=watch_cache_load(boundary,markets)
    if cache is None:
        print("확정 일봉 캐시 초기화(하루 1회, 또는 캐시 유실 시)",flush=True)
        cache=watch_cache_build(boundary,markets)
    # 캐시 생성 후 새 ticker를 조회하여 오래된 현재가 사용 방지.
    ticks=ticker_map(markets)
    checked=datetime.now(TZ)
    if day_boundary(checked)!=boundary or len(ticks)<0.85*len(markets):
        raise RuntimeError("스냅샷 누락/일봉 경계 변경: 기존 알림 상태 보존")
    btc_frame=None
    if "KRW-BTC" in cache:
        btc_frame=pd.DataFrame(cache["KRW-BTC"]["bars"],columns=["ts",*WATCH_COLUMNS])
        btc_frame["ts"]=pd.to_datetime(btc_frame.ts,utc=True)
        btc_frame[WATCH_COLUMNS]=btc_frame[WATCH_COLUMNS].astype(float)
    rows={}
    skipped=0
    initial_diagnostics={}
    for market in markets:
        if market not in cache:
            initial_diagnostics["확정 일봉 부족"]=initial_diagnostics.get("확정 일봉 부족",0)+1
            continue
        try:
            row=watch_partial(market,cache[market],ticks.get(market),checked,boundary,warnings.get(market,False),btc_frame)
            if row is not None:
                rows[market]=row
            else:
                _,reason=rr_price_snapshot(ticks.get(market),pd.Timestamp(checked).tz_convert("UTC"),boundary)
                reason=reason or "장중 OHLCV/일봉 검증 실패"
                initial_diagnostics[reason]=initial_diagnostics.get(reason,0)+1
        except Exception as e:
            skipped+=1
            print("장중 분석 제외:",market,type(e).__name__)
    eligible=[m for m,r in rows.items() if pattern_pre(r)]
    print(f"장중 분석 {len(rows)}/{len(markets)} | 패턴 장중 선별 {len(eligible)} | 계산 오류 {skipped}",flush=True)
    if initial_diagnostics:
        print("장중 1차 미분석:",", ".join(f"{k}({v})" for k,v in sorted(initial_diagnostics.items(),key=lambda x:-x[1])),flush=True)
    if skipped>0.05*len(markets):
        raise RuntimeError("장중 분석 데이터 부족: 알림 보류")
    # 통과 종목만 4H 캔들 조회; 4H 미확인/조회 실패 종목은 이전 RR 상태 보존.
    frames4={}
    for market in eligible:
        try:
            up,df4=timeframe(market,datetime.now(TZ),240)
            if df4 is not None:
                _,df1=timeframe(market,datetime.now(TZ),60)
                frames4[market]=(up,df4,df1)
        except APIError as e:
            if "IP 차단" in str(e):
                raise
            print("4H 조회 실패:",market)
        except Exception:
            print("4H 계산 실패:",market)
    refresh_now=datetime.now(TZ)
    for market,(up,df4,df1) in list(frames4.items()):
        try:
            updated=refresh_crossed_frames(market,df4,df1,refresh_now)
            if 240 in updated: up,df4=updated[240]
            if 60 in updated: _,df1=updated[60]
            frames4[market]=(up,df4,df1)
        except APIError as e:
            if "IP 차단" in str(e): raise
            print("시간 경계 재조회 실패:",market)
    rr_ticks={}
    if eligible:
        try:
            rr_ticks=ticker_map(eligible)
        except APIError as e:
            if "IP 차단" in str(e):
                raise
            print("RR 최신가 조회 실패: 기존 RR 상태 보존")
    final_now=datetime.now(TZ)
    if day_boundary(final_now)!=boundary:
        print("일봉 경계 통과: 알림 보류")
        return
    old=state["markets"]
    next_states={}
    notices=[]
    diagnostics={}
    evaluated=[]
    for market,row in rows.items():
        strategy={"status":"excluded"} if market not in eligible else None
        if market in frames4 and market in rr_ticks:
            up,df4,df1=frames4[market]
            # 상세 조회 동안 시세가 바뀌었을 수 있어 잠정 지표 또한 다시 계산.
            try:
                latest=watch_partial(market,cache[market],rr_ticks[market],final_now,boundary,warnings.get(market,False),btc_frame)
                if latest is not None:
                    row=latest
                    row["h4_up"]=up
                    if not pattern_pre(row):
                        strategy={"status":"excluded"}
                    else:
                        strategy=pattern_rr(row,df4,df1,rr_ticks[market],final_now,boundary)
            except Exception as e:
                print("RR 실시간 재검증 실패:",market,type(e).__name__)
                strategy=None
        if strategy is None and market in eligible:
            reason="4H/1H 상세 조회 실패" if market not in frames4 else "최신가/장중 데이터 재확인 실패"
            diagnostics[reason]=diagnostics.get(reason,0)+1
        if strategy is not None and strategy.get("status")=="unverified":
            diagnostics[strategy.get("reason","미확인")]=diagnostics.get(strategy.get("reason","미확인"),0)+1
            strategy=None  # 데이터 미확인일 때 이전 알림 상태 보존
        elif strategy is not None and strategy.get("reason"):
            reason=strategy["reason"]
            diagnostics[reason]=diagnostics.get(reason,0)+1
        if strategy is not None:
            evaluated.append({**row,"rr_strategy":strategy})
        after,events=watch_transition(old.get(market),row,strategy,final_now)
        # Preserve every intermediate transition as internal evidence, not a Telegram send.
        if events:
            print("내부 상태 변경:",market,",".join(events),flush=True)
        if after!=old.get(market,{}):
            next_states[market]=after
    # 가격/반등 조건이 아직 미충족이어도 기준선에 가까운 종목을 최대 3개만 알림.
    near=[]
    for r in evaluated:
        st=r["rr_strategy"]; pat=st.get("pattern") or {}; level=finite(pat.get("level")); p=finite(r.get("live_price"))
        if st.get("status")!="forming" or not positive(level) or not positive(p) or r.get("overheat") or r.get("warning") or not r.get("liquid"): continue
        dist=100*(p/level-1)
        if abs(dist)>1.5 or pat.get("trend")=="확인 전": continue
        if pat.get("type")=="pullback" and dist<-.5: continue
        key=r["market"]
        last=old.get(key,{}).get("last_near",0)
        if int(final_now.timestamp())-last<6*3600 or any(m==key for m,_,_ in notices): continue
        near.append((abs(dist),key,p,level,st,pat,dist))
    for _,market,p,level,st,pat,dist in sorted(near,key=lambda x:x[0])[:3]:
        aft=dict(next_states.pop(market,old.get(market,{})))
        aft["last_near"]=int(final_now.timestamp())
        body=(f"👀 {market} | 기준선 접근 (미확정 관찰)\n"
              f"{pat.get('name','패턴')} | 현재 {rr_price_text(p)}원 / 기준 {rr_price_text(level)}원 ({dist:+.2f}%)\n"
              f"보류 이유: {st.get('reason') or '반등 확인 대기'}\n진입·손절·목표가 미확정: 추후 조건 충족 시 재알림")
        next_states[market]=aft
        print(body.replace("추후 조건 충족 시 재알림","조건 확인 시만 알림 (내부 관찰)"),flush=True)
    if diagnostics:
        print("장중 제외/관찰 원인:",", ".join(f"{k}({v})" for k,v in sorted(diagnostics.items(),key=lambda x:-x[1])[:8]),flush=True)
    print("장중 확인:",sum(r["rr_strategy"].get("status")=="current" for r in evaluated),
          "| B관찰:",sum(r["rr_strategy"].get("status") in ("watch","forming") for r in evaluated),flush=True)
    # 조건 해제 등 조용한 변경부터 저장; 전송 실패 신규 알림은 이전 상태로 남겨 재시도.
    if no_telegram:
        potential=sum(v105_daily_candidate(r,final_now) is not None for r in evaluated)
        print(f"테스트 모드: S 후보 {potential}종목, Telegram 및 상태 저장 생략")
        return {m:(x[1],x[2]) for m,x in frames4.items()}
    try:
        paper_v93_enqueue(evaluated,final_now)
    except Exception as e:
        print("가상검증 신호 기록 보류:",type(e).__name__)
    dirty=False
    for market,after in next_states.items():
        old[market]=after
        dirty=True
    # 상장 종료 마켓은 제거하되 일시적인 누락 시장 전체 결과는 위에서 거름.
    if len(markets)>=0.85*max(1,len(cache)):
        for market in list(old):
            if market not in markets:
                del old[market]
                dirty=True
    # Store all evaluated intermediate rows (including reasons and approximate plans) as last scan evidence.
    state["daily_watch_last"]={"checked_at":final_now.isoformat(),"diagnostics":diagnostics,
        "rows":[{"market":r["market"],"price":r.get("live_price"),"confirmed_grade":r.get("confirmed_grade"),
                 "provisional_grade":r.get("grade"),"score":r.get("score"),"warning":r.get("warning"),
                 "rr_strategy":{k:v for k,v in r["rr_strategy"].items() if k in
                     ("status","signal_grade","reason","pattern","support","live_price","live_timestamp",
                      "current","waiting","watch","forming")}} for r in evaluated]}
    atomic_json(WATCH_STATE,state)
    outcome=v105_daily_alerts(evaluated,state,datetime.now(TZ))
    state["daily_watch_last"]["main_s_alerts"]=outcome
    atomic_json(WATCH_STATE,state)
    print(f"신규 S 알림 {outcome['sent']}종목 | 전송 실패 {outcome['failed']} | 최신가 제외 {outcome['stale']} | 나머지 내부 기록",flush=True)
    if outcome["failed"]:
        raise RuntimeError("일부 S 알림 전송/조회 실패: 다음 실행에서 재검증")
    return {m:(x[1],x[2]) for m,x in frames4.items()}


def watch_self_test():
    import numpy as np
    now=datetime(2026,12,30,12,0,tzinfo=TZ)
    row={"market":"KRW-TEST","grade":"A","confirmed_grade":"B","score":82,"liquid":True,
         "warning":False,"live_price":100,"rsi_advanced":56,"live_pace":2,"overheat":False}
    plan={"entry":100,"stop":97,"target1":110,"risk_pct":3.2,"reward_pct":9.8,"rr":3.06}
    cur={"status":"current","current":plan}
    state,events=watch_transition({},row,cur,now)
    assert events==["a","current"]
    assert "손절 97원" in watch_event_text(row,cur,events)
    assert watch_transition(state,row,cur,now+timedelta(minutes=5))[1]==[]
    better={"status":"current","current":{**plan,"rr":4.1}}
    new,events=watch_transition(state,row,better,now+timedelta(minutes=5))
    assert events==["upgrade"]
    unchanged,events=watch_transition(new,row,None,now+timedelta(minutes=10))
    assert unchanged["rr_tier"]==4 and not events
    waiting={"status":"waiting","waiting":{**plan,"rr":2.4,"entry_min":99,"entry_max":101}}
    s,events=watch_transition({},row,waiting,now)
    assert "waiting" in events
    assert watch_transition(s,row,cur,now+timedelta(minutes=5))[1]==["arrival"]
    a_off={**row,"grade":"B"}
    s,_=watch_transition(state,a_off,{"status":"excluded"},now+timedelta(minutes=5))
    assert watch_transition(s,row,cur,now+timedelta(minutes=10))[1]==[]
    assert watch_transition(s,row,cur,now+timedelta(minutes=35))[1]==["a","current"]
    assert watch_transition({}, {**row,"confirmed_grade":"A"}, None,now)[1]==[]
    assert watch_transition({}, {**row,"warning":True}, None,now)[1]==[]
    # 장중 거래량/RSI/MA 및 확정 일봉 경계, 오래된 체결 거부.
    bd=day_boundary(now)
    c=np.linspace(90,100,100)
    bars=[[t.isoformat(),float(p),float(p*1.01),float(p*.99),float(p),1_000_000,float(p*1_000_000)]
          for t,p in zip(pd.date_range(end=bd-pd.Timedelta(days=1),periods=100,freq="D"),c)]
    cached={"grade":"B","avg_volume":1_000_000,"avg_turnover":150_000_000,
            "ma5":99,"ma20":98,"resistances":[110],"bars":bars}
    ms=int(now.timestamp()*1000)
    tick={"timestamp":ms,"trade_timestamp":ms,"opening_price":100,"high_price":102,
          "low_price":99,"trade_price":101,"acc_trade_volume":250000,"acc_trade_price":25000000}
    result=watch_partial("KRW-TEST",cached,tick,now,bd,False)
    assert result and abs(result["live_pace"]-2)<1e-8 and result["confirmed_grade"]=="B"
    assert watch_partial("KRW-TEST",cached,{**tick,"trade_timestamp":ms-700000},now,bd,False) is None
    print("WATCH SELF-TEST PASS: 장중 분리/손익비 상승/대기 가격 도달/중복 방지/오래된 데이터")




def pattern_self_test():
    import numpy as np
    checked=datetime(2026,12,30,12,15,tzinfo=TZ)
    bd=day_boundary(checked)
    cut=pd.Timestamp(checked).tz_convert("UTC")
    c4=np.linspace(95,99.5,80); lows=c4-.8;lows[70]=96.6
    df4=pd.DataFrame({"ts": pd.date_range(end=cut.floor("240min")-pd.Timedelta(hours=4),periods=80,freq="4h"),"trade_price":c4,"high_price":c4+.9,"low_price":lows,"opening_price":c4-.1,"candle_acc_trade_volume":1e6})
    c1=np.linspace(97.5,99.4,60);c1[-2]=99.;c1[-1]=100
    df1=pd.DataFrame({"ts":pd.date_range(end=cut.floor("60min")-pd.Timedelta(hours=1),periods=60,freq="h"),"trade_price":c1,"opening_price":c1-.1,"high_price":c1+.2,"low_price":c1-.3,"candle_acc_trade_volume":1e6})
    df1.loc[59,"low_price"]=99.1
    row={"market":"KRW-TEST","warning":False,"liquid":True,"h4_up":True,"price":100,"live_price":100,"pattern_levels":{"20":99},"rr_daily_resistances":[110,120],"rr_ma5":99,"ma20":98}
    ms=int(checked.timestamp()*1000)
    tick={"trade_price":100,"timestamp":ms,"trade_timestamp":ms}
    pat,why=pattern_confirm(row,df4,df1,checked,100)
    assert pat and pat["type"]=="pullback",why
    assert pattern_pre(row)
    assert not pattern_pre({**row,"warning":True})
    assert not pattern_pre({**row,"liquid":False})
    assert pattern_levels(pd.DataFrame({"trade_price":np.arange(1.,100.)}))
    assert not pattern_levels(pd.DataFrame({"trade_price":np.arange(100.,1.,-1.)}))
    assert pattern_confirm({**row,"h4_up":False},df4,df1,checked,100)[0] is not None # 초기 회복 허용
    assert pattern_confirm(row,df4,df1,checked,98.9)[0] is None
    assert pattern_confirm(row,df4,df1,checked,103)[0] is None
    assert pattern_confirm(row,df4,df1.drop(index=55),checked,100)[0] is None
    assert pattern_confirm(row,df4,df1,checked+timedelta(hours=1),100)[0] is None
    lowvol=df1.copy()
    lowvol.loc[59,"candle_acc_trade_volume"]=100
    assert pattern_confirm(row,df4,lowvol,checked,100)[0] is None
    negative=df1.copy()
    negative.loc[59,"opening_price"]=100.1
    assert pattern_confirm(row,df4,negative,checked,100)[0] is None
    plan=pattern_rr(row,df4,df1,tick,checked,bd)
    assert plan["status"]=="current" and plan["current"]["rr"]>=2,plan
    assert 1<=plan["current"]["risk_pct"]<=5
    shortrow={**row,"pattern_levels":{},"pattern_short_levels":{"10":99.0}}
    assert pattern_pre(shortrow)
    probe=swing_early_probe(shortrow,df4,df1,checked,100)
    assert probe and probe["early_probe"] and not probe["confirmed"],probe
    experiment=pattern_rr(shortrow,df4,df1,tick,checked,bd)
    assert experiment["status"]=="watch" and experiment["signal_grade"]=="B" and experiment["pattern"]["early_probe"],experiment
    assert experiment["watch"]["rr"]>=1.5 and 1<=experiment["watch"]["risk_pct"]<=5
    assert not experiment["strategy_plans"] # no old strategy account pollution
    assert not swing_early_probe({**shortrow,"overheat":True},df4,df1,checked,100)
    assert pattern_rr(row,df4,df1,{**tick,"trade_timestamp":ms-700000},checked,bd)["status"]=="unverified"
    b4=df4.copy()
    b4.loc[79,["trade_price","opening_price","high_price","low_price","candle_acc_trade_volume"]]=[102,99.4,103,99.3,2e6]
    b1=df1.copy()
    for i,x in enumerate(np.linspace(101,102.1,60)):
      b1.loc[i,["trade_price","opening_price","high_price","low_price"]]=[x,x-.1,x+.2,x-.3]
    brow={**row,"pattern_levels":{"20":98}}
    pat,why=pattern_confirm(brow,b4,b1,checked,102.1)
    assert pat and pat["type"]=="breakout",why
    b4.loc[79,"candle_acc_trade_volume"]=1e5
    assert pattern_confirm(brow,b4,b1,checked,102.1)[0] is None
    print("PATTERN SELF-TEST PASS: 상승 MA, 1H 반등, 4H 돌파, 추격/이탈/거래량/누락 방지")


def v93_self_test():
    import tempfile
    import numpy as np
    from unittest.mock import patch
    # 성공한 캔들 응답 내 1개 무체결 봉만 보정, 최근 봉/연속 공백은 보류.
    cut=pd.Timestamp("2026-12-30T03:00:00Z")
    raw=[]
    for ts in pd.date_range(end=cut-pd.Timedelta(hours=1),periods=80,freq="h"):
        raw.append({"candle_date_time_utc":ts.isoformat(),"opening_price":100,"high_price":101,
                    "low_price":99,"trade_price":100,"candle_acc_trade_volume":1e6,
                    "candle_acc_trade_price":1e8})
    sparse=normalize_intraday(raw[:70]+raw[71:],cut,60)
    assert len(sparse)==80 and int(sparse.synthetic.sum())==1 and sparse.candle_acc_trade_volume.iloc[70]==0
    assert pattern_frames_reason(sparse,cut,60,25) is None
    old=normalize_intraday(raw[:-1],cut,60)
    assert "최신" in pattern_frames_reason(old,cut,60,25)
    gap=normalize_intraday(raw[:70]+raw[72:],cut,60)
    assert "공백" in pattern_frames_reason(gap,cut,60,25)
    # A/B/S 별도 기준과 B 신호 중복 방지 / 확인 전 신호 미전송.
    row={"market":"KRW-TEST","grade":"B","confirmed_grade":"B","score":74,"liquid":True,
         "warning":False,"live_price":100,"rsi_advanced":54,"live_pace":1.2,"overheat":False}
    sample={"entry":100,"stop":97,"target1":106,"target2":None,"rr":1.8,"risk_pct":3.2,"reward_pct":5.8}
    pat={"name":"MA20 눌림목","type":"pullback","level":99,"floor":99,"max_price":102,
         "confirmed":True,"confirmed_at":cut.isoformat()}
    setup={"status":"watch","watch":sample,"pattern":pat,"signal_grade":"B","live_price":100,"support":97.2}
    first,events=watch_transition({},row,setup,cut.to_pydatetime())
    assert events==["watch"] and "B 관찰" in watch_event_text(row,setup,events)
    assert watch_transition(first,row,setup,(cut+pd.Timedelta(minutes=5)).to_pydatetime())[1]==[]
    assert watch_transition({},row,{"status":"forming"},cut.to_pydatetime())[1]==[]
    # 신규 5전략은 별도 계좌, B 관찰은 확인/가격 양쪽 만족하는 것만 가상진입.
    valid={**setup,"status":"current","current":sample}
    paperrow={**row,"rr_strategy":valid}
    assert paper_v93_bracket(paperrow,100) is not None
    assert paper_v93_bracket(paperrow,102) is None
    assert paper_v93_bracket({**paperrow,"rr_strategy":{**valid,"pattern":{**pat,"confirmed":False}}},100) is None
    state=paper_v93_new_state()
    assert len(state["accounts"])==len(PAPER_V93_STRATEGIES)
    assert paper_open(state,"pullback",paperrow,100,cut,"x","d")
    assert paper_open(state,"relative",paperrow,100,cut,"y","d")
    assert not paper_open(state,"pullback",paperrow,100,cut,"x","d")
    assert state["accounts"]["breakout"]["cash"]==PAPER_CAPITAL
    bar=pd.DataFrame([dict(ts=cut,opening_price=100,high_price=107,low_price=96,trade_price=101)])
    paper_walk(state,"pullback","KRW-TEST",bar,cut+pd.Timedelta(minutes=1))
    assert paper_stats(state,PAPER_V93_STRATEGIES)["pullback"]["losses"]==1
    bar.low_price=99
    paper_walk(state,"relative","KRW-TEST",bar,cut+pd.Timedelta(minutes=1))
    assert paper_stats(state,PAPER_V93_STRATEGIES)["relative"]["wins"]==1
    # 큐는 같은 전략/종목/확정봉의 중복 신호를 추가하지 않음.
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/"queue.json"
        with patch.dict(os.environ,{"PAPER_V93_ENABLED":"1"}),patch.dict(globals(),{"PAPER_V93_QUEUE":path}):
            record={**row,"rr_strategy":{**setup,"strategy_plans":{"pullback":setup,"relative":{**setup,"pattern":{**pat,"type":"relative"}},
                   "breakout":{**setup,"status":"forming"}}}}
            paper_v93_enqueue([record],cut.to_pydatetime())
            paper_v93_enqueue([record],cut.to_pydatetime())
            q=paper_v93_queue_load()
            assert len(q["pending"])==2
            assert {x["kind"] for x in q["pending"]}=={"pullback","relative"}
            # workflow equivalent: completed minute after signal, then position and report persistence.
            class FixedDate(datetime):
                @classmethod
                def now(cls,tz=None):
                    return (cut+pd.Timedelta(minutes=3)).to_pydatetime().astimezone(tz)
            statepath=Path(directory)/"state.json"
            report=Path(directory)/"report.json"
            def fake_bars(m,start,finish):
                return pd.DataFrame([dict(ts=finish-pd.Timedelta(minutes=1),opening_price=100,
                                          high_price=100,low_price=100,trade_price=100)])
            with patch.dict(globals(),{"PAPER_V93_STATE":statepath,"PAPER_V93_REPORT":report,
                    "datetime":FixedDate,"markets_and_warnings":lambda:(["KRW-TEST"],{}),
                    "paper_minute_bars":fake_bars}):
                paper_v93_run(True)
                persisted=paper_v93_load()
                assert persisted["accounts"]["pullback"]["positions"]["KRW-TEST"]["entry"]==100
                assert len(persisted["accounts"]["relative"]["positions"])==1 and report.exists()
                assert paper_v93_queue_load()["pending"]==[]
                paper_v93_run(True)
                assert len(paper_v93_load()["accounts"]["relative"]["positions"])==1
    print("V10 SELF-TEST PASS: 무체결 진단, B 등급, 7전략 독립 가상계좌, 큐 중복방지/저장/재시작")


# ============================================================
# V10 단기 급등 레이더: 공개 5분봉 + 최근 체결 + 호가.
# 스윙 분석과 독립, 주문하지 않음. 예약 실행 지연 시 알림도 지연될 수 있음.
# 아래 수치들은 검증할 초기 가설이지 실제 수익률/승률의 보장이 아님.
# ============================================================
RADAR_BASE_MIN_KRW=1_000_000
RADAR_MIN_ACTIVE_BASE_BARS=6   # 20개 직전 슬롯 중 최소 실제 거래 봉 수 (나머지 무체결)
RADAR_AMOUNT_MIN_KRW=20_000_000
RADAR_FLOW_RATIO=1.8
RADAR_EARLY_RATIO=2.5
RADAR_BOOK_SPREAD_MAX=.6
RADAR_BUY_SHARE_MIN=.60
RADAR_PREP_MIN_KRW=30_000_000
RADAR_CONFIRM_MIN_KRW=50_000_000
RADAR_FLOW_MIN_COUNT=10
RADAR_LABEL={"flow":"이상 거래(내부 기록)","prep":"급등 준비","early":"급등 초기 확인","strong":"강한 돌파","hot":"과열·추격 주의"}
RADAR_MAX_SIGNAL_AGE=8*60
RADAR_SCAN_BUDGET=150
RADAR_DETAIL_LIMIT=25
RADAR_ALERT_LIMIT=6
RADAR_COOLDOWN=45*60
RADAR_PAPER_AGE_MIN=10
RADAR_PAPER_HOLD_MIN=90



def radar_normalize_window(rows,cut,unit,slots):
    """급등 레이더 전용 고정 시간창: API가 누락하는 내부 무체결 슬롯을 표시한다.
    성공한 완전 응답과 시계열 시작값이 있을 때만 이전 종가/거래량 0을 채운다.
    최신 봉은 실제 체결이 있어야 신호에 사용. 스윙의 1H/4H 정책은 그대로 유지.
    """
    def invalid(message):
        df=pd.DataFrame()
        df.attrs["data_error"]=message
        return df
    if not isinstance(rows,list) or not rows:
        return invalid("캔들 응답 없음")
    interval=pd.Timedelta(minutes=unit)
    earliest=cut-slots*interval
    latest=cut-interval
    try:
        df=candle_frame(rows,cut)
        if df.empty or len(df)!=len(rows):
            return invalid("응답 행 누락/중복/검증 실패")
        cols=["opening_price","high_price","low_price","trade_price",
              "candle_acc_trade_volume","candle_acc_trade_price"]
        if not all(math.isfinite(float(v)) for col in cols for v in df[col]):
            return invalid("숫자 데이터 이상")
        if not ((df.low_price<=df.opening_price)&(df.opening_price<=df.high_price)&
                (df.low_price<=df.trade_price)&(df.trade_price<=df.high_price)&
                (df.candle_acc_trade_volume>0)&(df.candle_acc_trade_price>0)).all():
            return invalid("가격/거래량·거래대금 검증 실패")
        if any(t.floor(f"{unit}min")!=t for t in df.ts):
            return invalid("봉 시각 정렬 오류")
        if df.ts.iloc[0]>earliest:
            return invalid("기초 시간창 부족")
        # to=cut보다 이전의 최신 실제 봉이 없다면 거래 없음 또는 API 지연으로 보류.
        # 최근 미거래 구간을 실제 체결로 합성해 급등 신호를 생성하지 않는다.
        if df.ts.iloc[-1]!=latest:
            return invalid("최신 완료봉 없음(무체결/지연)")
        idx=pd.date_range(earliest,latest,freq=interval)
        prior=df[df.ts<earliest]
        actual=df[df.ts>=earliest].set_index("ts")
        known=idx.isin(actual.index)
        z=actual.reindex(idx)
        z["synthetic"]=~known
        # 이전 실제 종가로만 채움: 이후 봉의 시가/종가를 과거에 복사하지 않는다.
        close=z.trade_price.copy()
        if pd.isna(close.iloc[0]):
            if prior.empty: return invalid("시작 기준가격 없음")
            close.iloc[0]=float(prior.trade_price.iloc[-1])
        close=close.ffill()
        if close.isna().any(): return invalid("기준가격 누락")
        for field in cols[:4]:
            z.loc[~known,field]=close[~known]
        for field in cols[4:]:
            z.loc[~known,field]=0.
        z=z.rename_axis("ts").reset_index()
        z.attrs["radar_filled"]=int((~known).sum())
        z.attrs["radar_covered"]=True
        return z
    except Exception as e:
        return invalid("응답 구조/값 검증 실패 "+type(e).__name__)


def radar_candles(market,cut):
    rows=api("/candles/minutes/5",{"market":market,"count":26,"to":cut.isoformat()})
    return radar_normalize_window(rows,cut,5,21)


def radar_features(df,cut):
    """완료봉과 직전 100분 시간창을 비교. 무체결 구간은 거래량 0, 기준값은 보수적으로 산정."""
    if df is not None and df.attrs.get("data_error"): return None,"5분봉 "+df.attrs["data_error"]
    if df is None or df.empty: return None,"5분봉 없음"
    if len(df)<21 or df.ts.iloc[-1]!=cut-pd.Timedelta(minutes=5):
        return None,"최신 5분봉/기초 봉 부족"
    z=df.tail(21)
    if not (z.ts.diff().dropna()==pd.Timedelta(minutes=5)).all():
        return None,"5분봉 시각 간격 누락"
    if "synthetic" in z and bool(z.synthetic.iloc[-1]):
        return None,"최근 완료 5분봉 무체결"
    if not all(math.isfinite(float(v)) and v>0 for v in z.trade_price):
        return None,"5분봉 가격 이상"
    c=z.trade_price.astype(float); h=z.high_price.astype(float); l=z.low_price.astype(float)
    v=z.candle_acc_trade_volume.astype(float); a=z.candle_acc_trade_price.astype(float)
    # 실제 체결이 있는 과거 슬롯만 비교 기준 산정: 무체결 0을 중앙값에 넣어
    # 0 또는 비현실적으로 작은 분모로 거래량 급증 배수를 부풀리지 않는다.
    active=(a.iloc[:-1]>0)&(v.iloc[:-1]>0)
    active_count=int(active.sum())
    if active_count<RADAR_MIN_ACTIVE_BASE_BARS:
        return None,"기준 거래 부족(직전 20봉 중 6봉 미만)"
    base=float(a.iloc[:-1][active].median()); vbase=float(v.iloc[:-1][active].median())
    if active_count<20:
        # 저유동 구간은 활성 봉 중앙값과 전체 시간창 평균 중 큰 값을 사용.
        base=max(base,float(a.iloc[:-1].mean()))
        vbase=max(vbase,float(v.iloc[:-1].mean()))
    p=float(c.iloc[-1]); op=float(z.opening_price.iloc[-1])
    if not positive(base) or not positive(vbase): return None,"거래대금 기준 부족"
    r5=100*(p/c.iloc[-2]-1); r15=100*(p/c.iloc[-4]-1); r60=100*(p/c.iloc[-13]-1)
    level15=float(h.iloc[-4:-1].max()); level60=float(h.iloc[-13:-1].max())
    # 이전 봉의 변동폭 수렴: 최근 6봉 / 이보다 앞선 6봉, 현재 급등 봉 제외.
    range_late=float(h.iloc[-7:-1].max()-l.iloc[-7:-1].min())
    range_early=float(h.iloc[-13:-7].max()-l.iloc[-13:-7].min())
    compressed=bool(range_early>0 and range_late<=.65*range_early)
    upper=max(0,float(h.iloc[-1])-max(p,op))
    wick=upper/max(float(h.iloc[-1]-l.iloc[-1]),1e-12)
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    # 0범위 무체결 봉이 ATR을 지나치게 축소해 손절폭을 좁히지 않도록 실제 봉 기준 보수적 추정.
    tr14=tr.iloc[:-1].tail(14)
    actual_tr=tr14[active.tail(14)]
    atr5=max(finite(tr14.mean(),0),finite(actual_tr.mean(),0))
    f={"active_base_bars":active_count,"filled_base_bars":20-active_count,
       "prior15_active":int(active.tail(3).sum()),"close":p,"base":base,"amount":float(a.iloc[-1]),"amount_ratio":float(a.iloc[-1]/base),
       "volume_ratio":float(v.iloc[-1]/vbase),"ret5":float(r5),"ret15":float(r15),"ret60":float(r60),
       "break15":bool(p>level15),"break60":bool(p>level60),
       "level15":level15,"level60":level60,"low":float(l.iloc[-1]),"close15ago":float(c.iloc[-4]),
       "close60ago":float(c.iloc[-13]),"atr5":atr5,"wick":float(wick),"compressed":compressed,
       "candle_end":cut.isoformat(),"bull":bool(p>op),
       "vwap60":finite(ratio(a.tail(12).sum(),v.tail(12).sum()))}
    return f,None


def radar_pre_stage(f):
    if f["base"]<RADAR_BASE_MIN_KRW or f["amount"]<RADAR_AMOUNT_MIN_KRW:
        return None
    # 급등 후 고점 되돌림까지 포함해 경고. 추격 신호로 쓰지 않는다.
    hot=(f["ret5"]>=5 or f["ret15"]>=8 or f["ret60"]>=12 or
         (f["wick"]>=.55 and max(f["ret5"],f["ret15"])>=2))
    if hot and f["amount_ratio"]>=1.5: return "hot"
    if f["amount"]>=RADAR_CONFIRM_MIN_KRW and f["amount_ratio"]>=RADAR_EARLY_RATIO and f["volume_ratio"]>=1.8 and .7<=f["ret5"]<5 and f["break15"] and f["bull"] and f.get("prior15_active",0)>=1:
        return "early"
    if (f["amount"]>=RADAR_PREP_MIN_KRW and f["amount_ratio"]>=2 and f["volume_ratio"]>=1.8
        and .25<=f["ret5"]<3 and f["ret15"]>=0 and f["bull"] and f.get("prior15_active",0)>=1
        and .99<=f["close"]/f["level15"]<=1.02
        and (f["compressed"] or f["ret5"]>=.45)):
        return "prep"
    if f["amount_ratio"]>=RADAR_FLOW_RATIO and f["volume_ratio"]>=1.5 and -.5<=f["ret5"]<5:
        return "flow"
    return None


def radar_trade_flow(rows,now,market=None):
    """최근 60초 내 원화 체결액 비중. API 표본 한도면 '이상' 횟수로 표시."""
    if not isinstance(rows,list) or not rows: return None
    end=pd.Timestamp(now).timestamp()*1000
    trades=[]; seen=set()
    for r in rows:
        if not isinstance(r,dict) or (market and r.get("market",market)!=market): continue
        stamp,p,q=finite(r.get("timestamp")),finite(r.get("trade_price")),finite(r.get("trade_volume"))
        side=r.get("ask_bid")
        if stamp is None or not positive(p) or not positive(q) or side not in ("ASK","BID") or stamp>end:
            continue
        identity=r.get("sequential_id")
        if identity is not None:
            if identity in seen: continue
            seen.add(identity)
        trades.append((stamp,p*q,side))
    if not trades or end-max(t[0] for t in trades)>30_000: return None
    recent=[t for t in trades if end-60_000<=t[0]<=end]
    if not recent: return None
    total=sum(t[1] for t in recent)
    if not positive(total): return None
    buy=sum(t[1] for t in recent if t[2]=="BID")
    oldest=min(t[0] for t in trades)
    full60=oldest<=end-60_000
    speed=None
    if oldest<=end-300_000:
        prior=sum(end-300_000<=t[0]<end-60_000 for t in trades)
        if prior>0: speed=len(recent)/(prior/4)
    return {"buy_share":buy/total,"count60":len(recent),"sample_full60":full60,
            "recent_krw":total,"speed_ratio":speed,"raw_count":len(rows),"valid_count":len(trades),
            "coverage_sec":max(0,(end-oldest)/1000),"latest_age_sec":max(0,(end-max(t[0] for t in trades))/1000),
            "sample_reliable":bool(len(recent)>=RADAR_FLOW_MIN_COUNT and len(trades)>=.95*len(rows) and (full60 or (len(rows)>=200 and len(recent)>=20)))}


def radar_book(book,now):
    if not book or not book.get("orderbook_units"): return None
    stamp=finite(book.get("timestamp"))
    if stamp is None or not -5<=pd.Timestamp(now).timestamp()-stamp/1000<=30: return None
    pair=book["orderbook_units"][0]
    ask,bid=finite(pair.get("ask_price")),finite(pair.get("bid_price"))
    if not positive(ask) or not positive(bid) or ask<bid: return None
    spread=100*(ask-bid)/((ask+bid)/2)
    # 표시용 호가 잔량(실제 체결 보장 아님); 같은 0.5% 가격 범위 원화 환산.
    asks=bids=0.
    for u in book["orderbook_units"]:
        ap,bp,aq,bq=map(finite,(u.get("ask_price"),u.get("bid_price"),u.get("ask_size"),u.get("bid_size")))
        if positive(ap) and positive(aq) and ap<=ask*1.005: asks+=ap*aq
        if positive(bp) and positive(bq) and bp>=bid*.995: bids+=bp*bq
    return {"spread_pct":spread,"ask_depth":asks,"bid_depth":bids}


def radar_live_price(tick,now):
    if not tick: return None
    p=finite(tick.get("trade_price")); stamp=finite(tick.get("trade_timestamp"))
    quote=finite(tick.get("timestamp"))
    if not positive(p) or stamp is None or quote is None: return None
    end=pd.Timestamp(now).timestamp()
    if not (-5<=end-stamp/1000<=90 and -5<=end-quote/1000<=90): return None
    return p


def radar_minute_features(market,now):
    cut=pd.Timestamp(now).tz_convert("UTC").floor("min")
    raw=api("/candles/minutes/1",{"market":market,"count":7,"to":cut.isoformat()})
    df=radar_normalize_window(raw,cut,1,6)
    if df.empty or df.attrs.get("data_error") or len(df)<6 or df.ts.iloc[-1]!=cut-pd.Timedelta(minutes=1):
        return None
    z=df.tail(6)
    if not (z.ts.diff().dropna()==pd.Timedelta(minutes=1)).all(): return None
    c=z.trade_price
    amount=z.candle_acc_trade_price
    active=amount.iloc[:-1]>0
    baseline=finite(amount.iloc[:-1][active].median(),0)
    return {"ret1":float(100*(c.iloc[-1]/c.iloc[-2]-1)),
            "amount1_ratio":float(amount.iloc[-1]/baseline) if baseline>0 else None,
            "close1":float(c.iloc[-1]),"candle_end":cut.isoformat()}


def radar_finalize(market,f,stage,tick,flow,book,now,minute=None):
    """최근 거래/호가가 확인되어야 초기 급등으로 확정. 오류는 관찰에만 남김."""
    p=radar_live_price(tick,now)
    age=(pd.Timestamp(now)-pd.Timestamp(f["candle_end"])).total_seconds()
    if p is None or age<0 or age>RADAR_MAX_SIGNAL_AGE:
        return None
    # 확정 5분봉 조회 후 현재 가격 변화를 추가 검증.
    live15=100*(p/f["close15ago"]-1); live60=100*(p/f["close60ago"]-1)
    note=""
    if minute and (pd.Timestamp(now)-pd.Timestamp(minute["candle_end"])).total_seconds()>120:
        minute=None
    if stage=="hot" or live15>=8 or live60>=12 or p>f["close"]*1.025 or (minute and minute["ret1"]>=3):
        stage="hot"; note="상승폭/추격 과열"
    elif stage=="early" and p<f["close"]*.985:
        stage="hot"; note="급등 후 되돌림 경고"
    elif stage in ("flow","prep") and p<f["close"]*.985:
        return None
    elif stage in ("early","prep"):
        enough_sample=bool(flow and flow.get("sample_reliable") and flow["recent_krw"]>=2_000_000)
        enough_book=bool(book and book["spread_pct"]<=RADAR_BOOK_SPREAD_MAX and book["ask_depth"]>=1_000_000)
        speed=flow.get("speed_ratio") if flow else None
        # 200건 한도에 도달한 활발한 거래는 속도 비교가 불가능할 수 있음. 미확인을 0으로 취급하지 않음.
        speed_ok=speed is None or speed>=.8
        relative=finite(f.get("relative5"))
        prep_ok=(enough_sample and enough_book and flow["buy_share"]>=.55 and speed_ok and
                 .99<=p/f["level15"]<=1.02 and (relative is None or relative>=0) and
                 (not positive(f.get("vwap60")) or p>=f["vwap60"]))
        early_ok=(stage=="early" and enough_sample and enough_book and flow["buy_share"]>=RADAR_BUY_SHARE_MIN
                  and speed_ok and p>f["level15"] and p>=f["close"]*.99 and (relative is None or relative>=.1))
        if early_ok:
            if (f["break60"] and p>f["level60"] and f["amount"]>=100_000_000 and f["volume_ratio"]>=3
                    and flow["buy_share"]>=.65 and speed is not None and speed>=1.5 and relative is not None and relative>=.5):
                stage="strong"; note="15·60분 돌파 유지 + 거래대금/매수 주도/체결 가속"
            else:
                note="15분 돌파 유지 + 거래대금/매수 주도 확인"
        elif prep_ok:
            stage="prep"; note="고점 근접·VWAP/매수 주도 확인, 돌파 추가 확인"
        else:
            stage="flow"; note="체결 표본/매수세/호가 또는 돌파 유지 재확인 필요"
    if not note: note="조건 확인" if stage=="early" else "거래대금/거래량 증가 관찰"
    result={**f,"market":market,"stage":stage,"price":p,"live15":live15,"live60":live60,
            "flow":flow,"book":book,"minute":minute,"note":note,"checked_at":now.isoformat()}
    # 가상 검증 계획: 15분 전고점/실제 돌파봉 저점 아래 구조적 손절.
    # 고정 2R 목표는 실험용 산식이며 실제 저항/예측 가격 아님.
    if stage in ("early","strong"):
        support=min(f["level15"],f["low"])
        stop=support-f["atr5"]*.2
        if positive(stop) and 0<stop<support<=p:
            loss=1-stop*RR_SELL/(p*RR_BUY)
            if RR_RISK_MIN<=loss<=RR_RISK_MAX:
                target=p*RR_BUY*(1+2*loss)/RR_SELL
                rr,risk=rr_net(p,stop,target)
                max_price=min(f["close"]*1.02,f["level15"]*1.045,rr_max_entry(stop,target,PATTERN_MIN_RR))
                if p<=max_price:
                    plan={"entry":p,"stop":stop,"target1":target,"target2":None,"rr":rr,
                          "risk_pct":100*risk,"reward_pct":100*(target*RR_SELL/(p*RR_BUY)-1)}
                    pattern={"name":"5분 급등 초기","type":"radar","confirmed":True,
                             "confirmed_at":f["candle_end"],"level":f["level15"],
                             "floor":f["level15"],"max_price":max_price}
                    result["paper_setup"]={"status":"current","current":plan,"pattern":pattern,
                                           "support":support,"live_price":p}
    return result


def radar_new_alert(previous,row,now):
    stage=row["stage"]; now_epoch=int(now.timestamp())
    stamp=row["candle_end"]; last=previous.get(stage,{})
    if last.get("candle")==stamp: return False
    # 단계별 중복 방지, 거래 급증→초기→과열로 바뀌면 즉시 표시.
    return now_epoch-int(last.get("at",0))>=RADAR_COOLDOWN


def radar_message(rows,now):
    lines=[f"🚀 UPBIT V10 급등 레이더 | {now.strftime('%m/%d %H:%M')} KST"]
    for r in rows:
        f=r["flow"]; b=r["book"]; stage=r["stage"]
        trades=(f'{f["count60"]}회'+("" if f["sample_full60"] else " 이상")) if f else "미확인"
        reliable=bool(f and f.get("sample_reliable"))
        buy=f'{100*f["buy_share"]:.0f}%'+("(부분표본)" if not f["sample_full60"] else "") if reliable else "판단 보류(표본 부족)"
        spread=f'{b["spread_pct"]:.2f}%' if b else "미확인"
        speed=fnum(f.get("speed_ratio") if f else None,1,"x")
        icon={"prep":"🔍","early":"🚀","strong":"🔥","hot":"⚠️","flow":"👀"}[stage]
        lines += ["",f'{icon} {r["market"][4:]} | {RADAR_LABEL[stage]} | {rr_price_text(r["price"])}원',
                  f'1분 {fnum((r.get("minute") or {}).get("ret1"),2,"%")} / 5분 {r["ret5"]:+.2f}% / 15분 {r["live15"]:+.2f}%',
                  f'거래량 {r["volume_ratio"]:.1f}x | 5분 거래대금 {r["amount"]/1e8:.2f}억({r["amount_ratio"]:.1f}x) | BTC대비 {fnum(r.get("relative5"),2,"%p")}',
                  f'매수 체결액 {buy} | 체결 {trades}/60초 | 속도 {speed} | 호가차 {spread}',
                  f'15분 기준 {rr_price_text(r["level15"])}원 | 60분 기준 {rr_price_text(r["level60"])}원 | 60분 VWAP {rr_price_text(r.get("vwap60"))}원',
                  "해석: "+r["note"]]
        if stage=="prep": lines.append("아직 확정 전: 기준선 돌파·유지 관찰 (가상 진입 없음)")
        if stage=="hot": lines.append("위험: 상승폭 확대 또는 되돌림. 신규 가상진입 없음")
        if r.get("paper_setup"):
            pl=r["paper_setup"]["current"]
            lines.append(f'가상검증 진입 {rr_price_text(pl["entry"])}원 | 손절 {rr_price_text(pl["stop"])}원(-{pl["risk_pct"]:.2f}%) | 목표 {rr_price_text(pl["target1"])}원(+{pl["reward_pct"]:.2f}%) | 순 {pl["rr"]:.2f}R')
            lines.append("목표는 실험용 2R 산식 (실제 저항/예측 가격 아님)")
        elif stage in ("early","strong"):
            lines.append("가상진입 미충족: 구조 손절폭 1~5%/가격 재검증 실패")
    lines.append("\n완료봉+체결 표본 기반 · 5분 단위 감시, 실시간 보장 아님 · 실제 주문 없음")
    return "\n".join(lines)


RADAR_HORIZONS=(5,15,30,60)
RADAR_PERF_KEEP=1500
RADAR_PERF_BUDGET=25


def radar_perf_init(radar):
    perf=radar.setdefault("performance",{"schema":1,"signals":[],"archived":0})
    if perf.get("schema")!=1 or not isinstance(perf.get("signals"),list):
        raise ValueError("급등 성과 기록 구조 이상: 기존 장부 보존")
    return perf


def radar_perf_add(perf,rows,now):
    seen={x.get("id") for x in perf["signals"]}
    for r in rows:
        if r["stage"] not in ("prep","early","strong","hot"): continue
        key=f'{r["market"]}:{r["stage"]}:{r["candle_end"]}'
        if key in seen: continue
        at=pd.Timestamp(r.get("checked_at",now)).tz_convert("UTC")
        perf["signals"].append({"id":key,"market":r["market"],"stage":r["stage"],"at":at.isoformat(),
            "price":float(r["price"]),"delivered":False,"measurements":{},
            "targets":{str(n):(at+pd.Timedelta(minutes=n)).ceil("min").isoformat() for n in RADAR_HORIZONS}})
        seen.add(key)


def radar_perf_update(perf,now):
    """조회 시점이 아니라 신호 시각+5/15/30/60분의 실제 완료 1분봉 종가 기록.
    늦게 실행돼도 과거 목표시각을 조회. 무체결/자료 없는 목표봉은 수익률로 계산하지 않음."""
    cut=pd.Timestamp(now).tz_convert("UTC").floor("min")
    calls=0; t0=time.monotonic()
    for rec in perf["signals"]:
        if calls>=12 or time.monotonic()-t0>RADAR_PERF_BUDGET: break
        meas=rec["measurements"]
        due={k:pd.Timestamp(v) for k,v in rec["targets"].items() if k not in meas and pd.Timestamp(v)<=cut-pd.Timedelta(minutes=1)}
        if not due: continue
        anchor=max(due.values()); calls+=1
        try:
            raw=api("/candles/minutes/1",{"market":rec["market"],"count":70,"to":anchor.isoformat()})
            if not isinstance(raw,list): raise ValueError("잘못된 봉 응답")
            frame=candle_frame(raw,anchor)
            if len(frame)!=len(raw): raise ValueError("봉 응답 불완전")
            for k,target in due.items():
                exact=frame[frame.ts==target-pd.Timedelta(minutes=1)] if not frame.empty else frame
                if not exact.empty and positive(exact.trade_price.iloc[0]) and positive(exact.candle_acc_trade_volume.iloc[0]):
                    px=float(exact.trade_price.iloc[0]); gross=100*(px/rec["price"]-1)
                    net=100*(px*RR_SELL/(rec["price"]*RR_BUY)-1)
                    meas[k]={"status":"ok","end":target.isoformat(),"close":px,"gross_pct":gross,"net_pct":net}
                elif cut-target>=pd.Timedelta(minutes=15):
                    # API 지연에 대한 유예 뒤에도 목표 1분봉이 없으면 자료 없음. 임의 보간 금지.
                    meas[k]={"status":"missing","end":target.isoformat(),"reason":"목표 1분봉 없음/무체결"}
        except APIError as e:
            if "IP 차단" in str(e): raise
            for k,target in due.items():
                if cut-target>pd.Timedelta(hours=24): meas[k]={"status":"missing","end":target.isoformat(),"reason":"조회 실패 24시간 경과"}
        except Exception:
            for k,target in due.items():
                if cut-target>pd.Timedelta(hours=24): meas[k]={"status":"missing","end":target.isoformat(),"reason":"데이터 검증 실패 24시간 경과"}
    # 완료 기록만 오래된 순서로 정리, 미완료 기록은 보존.
    overflow=max(0,len(perf["signals"])-RADAR_PERF_KEEP)
    if overflow:
        kept=[]
        for rec in perf["signals"]:
            if overflow and len(rec["measurements"])==len(RADAR_HORIZONS):
                overflow-=1; perf["archived"]=int(perf.get("archived",0))+1
            else: kept.append(rec)
        perf["signals"]=kept
    summary={}
    for stage in ("prep","early","strong","hot"):
        group=[x for x in perf["signals"] if x["stage"]==stage]
        out={"signals":len(group),"delivered":sum(bool(x.get("delivered")) for x in group),"horizons":{}}
        for n in RADAR_HORIZONS:
            items=[x["measurements"].get(str(n),{}) for x in group]
            values=[x["net_pct"] for x in items if x.get("status")=="ok"]
            out["horizons"][str(n)]={"measured":len(values),"missing":sum(x.get("status")=="missing" for x in items),
                "pending":sum(not x for x in items),"positive":sum(v>0 for v in values),
                "positive_pct":100*sum(v>0 for v in values)/len(values) if values else None,
                "mean_net_pct":sum(values)/len(values) if values else None}
        summary[stage]=out
    perf["summary"]=summary
    perf["updated_at"]=cut.isoformat()
    return calls


def radar_run(no_telegram=False):
    now=datetime.now(TZ)
    cut=pd.Timestamp(now).tz_convert("UTC").floor("5min")
    state=watch_state_load()
    radar=state.get("radar",{"alerts":{}})
    if not isinstance(radar,dict) or not isinstance(radar.get("alerts"),dict):
        raise ValueError("급등 레이더 이력 오류")
    alerts=radar["alerts"]
    perf=radar_perf_init(radar)
    markets,warnings=markets_and_warnings()
    eligible=[m for m in markets if not warnings.get(m)]
    if not eligible: raise APIError("급등 레이더 대상 없음")
    print(f"🚀 UPBIT V10 급등 레이더 | {now.isoformat()} | 대상 {len(eligible)}",flush=True)
    # 앞선 실행에서 시간 한도로 스캔하지 못한 시장부터 시작; BTC 기준은 우선 조회.
    last=radar.get("last_examined")
    if last in eligible:
        k=eligible.index(last)+1
        eligible=eligible[k:]+eligible[:k]
    if "KRW-BTC" in eligible:
        eligible.remove("KRW-BTC"); eligible.insert(0,"KRW-BTC")
    t0=time.monotonic()
    features=[]; reasons={}; examined=0; valid=0; covered=0; filled=0; btc5=None; consecutive_errors=0; last_examined=None
    for m in eligible:
        if time.monotonic()-t0>RADAR_SCAN_BUDGET or consecutive_errors>=5:
            print("급등 레이더 시간/연속오류 한도, 다음 감시로 이어서 조회",flush=True)
            break
        examined+=1
        if m!="KRW-BTC": last_examined=m
        try:
            series=radar_candles(m,cut)
            if series is not None and not series.empty and not series.attrs.get("data_error") and len(series)>=21:
                covered+=1
                if series.attrs.get("radar_filled",0)>0: filled+=1
            f,why=radar_features(series,cut)
            consecutive_errors=0
            if f is None:
                reasons[why]=reasons.get(why,0)+1
                continue
            valid+=1
            if m=="KRW-BTC": btc5=f["ret5"]
            stage=radar_pre_stage(f)
            if stage: features.append((m,f,stage))
        except Exception as e:
            if isinstance(e,APIError) and "IP 차단" in str(e): raise
            consecutive_errors+=1
            reasons["REST 조회/검증 오류"]=reasons.get("REST 조회/검증 오류",0)+1
        if examined%100==0: print(f"레이더 진행 {examined}/{len(eligible)}",flush=True)
    print(f"레이더 조회 {examined}/{len(eligible)} | 시간창 확보 {covered} | 무체결 보정 {filled} | 유효 5분봉 {valid} | 급증 후보 {len(features)} | 제외 "+str(reasons),flush=True)
    # 초기 후보 우선, 과열 경고, 이상 거래. 거래대금 기준으로 실제 유동성을 함께 고려.
    priority={"strong":5,"early":4,"prep":3,"hot":2,"flow":1}
    selected=sorted(features,key=lambda x:(priority[x[2]],min(x[1]["amount_ratio"],30)*math.log10(max(10,x[1]["amount"]))),reverse=True)[:RADAR_DETAIL_LIMIT]
    print(f"체결·호가 상세 확인 {len(selected)}/{len(features)}",flush=True)
    results=[]; flow_diagnostics={"sample_short":0,"missing":0,"reliable":0,"recent_counts":{},"raw_counts":{}}
    if selected:
        for m,f,stage in selected:
            # 빠른 최신성 검사: 각 후보별 갱신 체결 및 현재 호가.
            if (pd.Timestamp(datetime.now(TZ))-cut).total_seconds()>RADAR_MAX_SIGNAL_AGE:
                print("레이더 완료봉 유효시간 경과: 나머지는 다음 실행",flush=True); break
            try:
                # 1분봉은 보조 데이터. 무체결로 생략돼도 5분봉 관찰은 유지.
                try: minute=radar_minute_features(m,datetime.now(TZ))
                except APIError as e:
                    if "IP 차단" in str(e): raise
                    minute=None
                trades=api("/trades/ticks",{"market":m,"count":200})
                trades_at=datetime.now(TZ)
                flow=radar_trade_flow(trades,trades_at,m)
                raw_n=str(len(trades)) if isinstance(trades,list) else "invalid"
                flow_diagnostics["raw_counts"][raw_n]=flow_diagnostics["raw_counts"].get(raw_n,0)+1
                if flow:
                    n=str(flow["count60"]); flow_diagnostics["recent_counts"][n]=flow_diagnostics["recent_counts"].get(n,0)+1
                    flow_diagnostics["reliable" if flow["sample_reliable"] else "sample_short"]+=1
                else: flow_diagnostics["missing"]+=1
                ob=api("/orderbook",{"markets":m,"count":10})
                ticks=ticker_map([m])
                checked=datetime.now(TZ)
                if (checked-trades_at).total_seconds()>20: flow=None
                book=radar_book(ob[0] if ob else None,checked)
                result=radar_finalize(m,{**f,"relative5":f["ret5"]-btc5 if btc5 is not None else None},stage,ticks.get(m),flow,book,checked,minute)
                if result: results.append(result)
            except Exception as e:
                if isinstance(e,APIError) and "IP 차단" in str(e): raise
                print("레이더 상세 확인 보류:",m,type(e).__name__)
    final=datetime.now(TZ)
    # 상세조회 직후에도 유효시간이 지난 후보는 새 알림/가상진입에 사용하지 않는다.
    results=[r for r in results if (pd.Timestamp(final)-pd.Timestamp(r["checked_at"])).total_seconds()<=90
             and (pd.Timestamp(final)-pd.Timestamp(r["candle_end"])).total_seconds()<=RADAR_MAX_SIGNAL_AGE]
    results.sort(key=lambda x:(priority[x["stage"]],x["amount_ratio"],x["amount"]),reverse=True)
    tally={k:sum(x["stage"]==k for x in results) for k in RADAR_LABEL}
    print("레이더 결과:", " / ".join(f"{RADAR_LABEL[k]} {v}" for k,v in tally.items()),flush=True)
    print("체결 데이터 진단:",flow_diagnostics,flush=True)
    # 완료봉 검증을 통과한 초기 신호만 독립 가상계좌용 큐에 저장.
    rows=[{"market":r["market"],"rr_strategy":{"strategy_plans":{"radar":r["paper_setup"]}}}
          for r in results if r.get("paper_setup")]
    if not no_telegram:
        # 승인된 현재 워크플로에서만 가상계좌 활성화, 기존 종합계좌와 분리.
        try: paper_v93_enqueue(rows,final)
        except Exception as e: print("레이더 가상검증 신호 기록 보류:",type(e).__name__)
    # 단순 이상 거래는 내부 기록만. 후보/확인/과열의 신규 상태만 발송.
    pending=[r for r in results if r["stage"]!="flow" and radar_new_alert(alerts.get(r["market"],{}),r,final)][:RADAR_ALERT_LIMIT]
    if not no_telegram:
        radar_perf_add(perf,pending,final)
    if pending:
        msg=radar_message(pending,final)
        print(msg,flush=True)
        if not no_telegram and send_telegram(msg):
            for r in pending:
                alerts.setdefault(r["market"],{})[r["stage"]]={"candle":r["candle_end"],"at":int(final.timestamp())}
                key=f'{r["market"]}:{r["stage"]}:{r["candle_end"]}'
                for rec in perf["signals"]:
                    if rec["id"]==key: rec["delivered"]=True
        elif not no_telegram:
            print("급등 레이더 텔레그램 실패: 다음 실행 시 조건 유지/재확인")
    else:
        print("급등 레이더 신규 알림 없음 (미확인·중복·조건 미충족)",flush=True)
    if not no_telegram:
        # 기존 워크플로가 이미 저장하는 watch_state.json 안에 레이더 상태만 추가.
        # 기존 시장별 스윙 감시 이력은 변경하지 않음.
        if last_examined: radar["last_examined"]=last_examined
        radar["alerts"]={m:a for m,a in alerts.items() if m in markets}
        radar["last_scan"]={"checked_at":final.isoformat(),"candle_end":cut.isoformat(),"examined":examined,
                            "target_count":len(eligible),"time_window_covered":covered,"gap_filled_markets":filled,"valid":valid,"candidates":len(features),
                            "detailed":len(selected),"results":tally,"top":results[:8],"flow_diagnostics":flow_diagnostics}
        state["radar"]=radar
        atomic_json(WATCH_STATE,state) # 신규 알림/기록 먼저 보존, 추적 조회 실패와 분리
        try:
            calls=radar_perf_update(perf,datetime.now(TZ))
            atomic_json(WATCH_STATE,state)
            print(f"급등 신호 사후검증: {len(perf['signals'])}건 | 목표봉 조회 {calls}회 | watch_state.json",flush=True)
            for stage,summary in perf["summary"].items():
                h=summary["horizons"]["60"]
                if summary["signals"]: print(f"  {RADAR_LABEL[stage]} {summary['signals']}건 | 60분 순상승 {h['positive']}/{h['measured']} | 평균 {fnum(h['mean_net_pct'],2,'%')} | 자료없음 {h['missing']}",flush=True)
        except APIError as e:
            if "IP 차단" in str(e): raise
            print("급등 사후검증 보류: 다음 감시에서 재시도",flush=True)
        except Exception as e:
            print("급등 사후검증 보류:",type(e).__name__,flush=True)
    return results




def v94_self_test():
    import tempfile
    from unittest.mock import patch
    import numpy as np
    cut=pd.Timestamp("2026-12-31T00:10:00Z")
    now=(cut+pd.Timedelta(seconds=20)).tz_convert(TZ).to_pydatetime()
    n=21
    c=np.array([100.+.1*(i%3) for i in range(n)]); c[-1]=102.
    z=pd.DataFrame({"ts":pd.date_range(end=cut-pd.Timedelta(minutes=5),periods=n,freq="5min"),
                    "trade_price":c,"opening_price":np.r_[c[:-1],100.],
                    "high_price":np.r_[c[:-1]+.25,102.2],"low_price":np.r_[c[:-1]-.25,99.7],
                    "candle_acc_trade_volume":np.r_[np.repeat(100000.,20),600000.],
                    "candle_acc_trade_price":np.r_[np.repeat(10_000_000.,20),60_000_000.]})
    f,why=radar_features(z,cut)
    assert f and radar_pre_stage(f)=="early",(f,why)
    assert abs(f["amount_ratio"]-6)<1e-9
    assert radar_features(z.iloc[:-1],cut)[0] is None
    assert radar_features(z.drop(index=10),cut)[0] is None
    flowf={**f,"ret5":.3,"break15":False}
    assert radar_pre_stage(flowf)=="flow"
    assert radar_pre_stage({**f,"ret15":9})=="hot"
    assert radar_pre_stage({**f,"amount":10000}) is None
    t=int(now.timestamp()*1000)
    ticks={"trade_price":102.,"timestamp":t,"trade_timestamp":t}
    trade=[{"timestamp":t-i*1000,"trade_price":102.,"trade_volume":5000.,
            "ask_bid":"BID" if i<48 else "ASK","sequential_id":i} for i in range(80)]
    flow=radar_trade_flow(trade,now)
    assert flow and flow["count60"]==61 and flow["buy_share"]>.7 and flow["sample_full60"] and flow["sample_reliable"]
    ob={"timestamp":t,"orderbook_units":[{"ask_price":102.1,"bid_price":102.,
                                          "ask_size":30000.,"bid_size":30000.}]}
    book=radar_book(ob,now)
    assert book and book["spread_pct"]<.2
    r=radar_finalize("KRW-TEST",f,"early",ticks,flow,book,now)
    assert r and r["stage"]=="early" and r.get("paper_setup"),r
    st=r["paper_setup"]
    assert 1<=st["current"]["risk_pct"]<=5 and abs(st["current"]["rr"]-2)<1e-8
    assert radar_finalize("KRW-TEST",f,"early",ticks,None,book,now)["stage"]=="flow"
    assert radar_finalize("KRW-TEST",f,"early",ticks,flow,None,now)["stage"]=="flow"
    assert radar_finalize("KRW-TEST",f,"early",{**ticks,"trade_price":106},flow,book,now)["stage"]=="hot"
    assert radar_finalize("KRW-TEST",f,"early",{**ticks,"trade_timestamp":t-200_000},flow,book,now) is None
    assert radar_new_alert({},r,now)
    assert not radar_new_alert({"early":{"candle":r["candle_end"],"at":int(now.timestamp())}},r,now)
    assert radar_new_alert({"flow":{"candle":r["candle_end"],"at":int(now.timestamp())}},r,now)
    assert "급등 초기 확인" in radar_message([r],now)
    thin=radar_trade_flow(trade[:3]+trade[-1:],now)
    assert thin and thin["count60"]==3 and not thin["sample_reliable"]
    noise=radar_finalize("KRW-TEST",f,"early",ticks,thin,book,now)
    assert noise["stage"]=="flow" and not noise.get("paper_setup")
    assert "판단 보류" in radar_message([noise],now)
    fast={**flow,"speed_ratio":1.8,"buy_share":.72}
    strong=radar_finalize("KRW-TEST",{**f,"amount":120_000_000,"relative5":1.2},"early",ticks,fast,book,now)
    assert strong["stage"]=="strong" and strong.get("paper_setup")
    prep_f={**f,"ret5":.5,"ret15":.55,"break15":False,"break60":False,"close":100.3,"level15":100.5,"vwap60":99.8}
    prep=radar_finalize("KRW-TEST",prep_f,"prep",{**ticks,"trade_price":100.3},fast,book,now)
    assert prep and prep["stage"]=="prep" and not prep.get("paper_setup")
    # Forward record only new stages, exact post-signal close, no future observation or fill.
    ledger=radar_perf_init({})
    radar_perf_add(ledger,[r,noise],now); radar_perf_add(ledger,[r],now)
    assert len(ledger["signals"])==1
    rec=ledger["signals"][0]
    target=pd.Timestamp(rec["targets"]["5"])
    assert target>=pd.Timestamp(now)+pd.Timedelta(minutes=5)
    closebar={"candle_date_time_utc":(target-pd.Timedelta(minutes=1)).isoformat(),"opening_price":102.,"high_price":105.,"low_price":101.,"trade_price":104.,"candle_acc_trade_volume":100.,"candle_acc_trade_price":10400.}
    with patch.dict(globals(),{"api":lambda endpoint,args:[closebar]}):
        assert radar_perf_update(ledger,now)==0 and not rec["measurements"]
        assert radar_perf_update(ledger,target+pd.Timedelta(minutes=1))==1
        assert rec["measurements"]["5"]["status"]=="ok" and rec["measurements"]["5"]["close"]==104.
        assert 0<rec["measurements"]["5"]["net_pct"]<rec["measurements"]["5"]["gross_pct"]
        assert "15" not in rec["measurements"]
        radar_perf_update(ledger,target+pd.Timedelta(minutes=30))
        assert rec["measurements"]["15"]["status"]=="missing" and "net_pct" not in rec["measurements"]["15"]
    assert ledger["summary"]["early"]["horizons"]["5"]["positive"]==1
    # 과거 5개 계좌를 유지하면서 여섯 번째만 생성 및 저장
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"paper_v93_state.json"
        queue=Path(tmp)/"paper_v93_queue.json"
        report=Path(tmp)/"paper_v93_report.json"
        watch=Path(tmp)/"watch_state.json"
        old=paper_v93_new_state()
        for k in (*V104_MODES,*V106_MODES,*V107_MODES,*V108_MODES): old["accounts"].pop(k)
        old["accounts"].pop("radar")
        old["accounts"].pop("short4h")
        old["accounts"]["vcp"]["cash"]=9_999_999.
        atomic_json(path,old)
        atomic_json(watch,{"schema":1,"markets":{"KRW-OLD":{"a":True}}})
        class FixedDate(datetime):
            @classmethod
            def now(cls,tz=None): return now.astimezone(tz)
        # 가상 거래 6번째 계좌 저장과 기존 잔고 보존. 실제 네트워크/텔레그램 없음.
        with patch.dict(globals(),{"PAPER_V93_STATE":path,"PAPER_V93_QUEUE":queue,
                "PAPER_V93_REPORT":report,"WATCH_STATE":watch,"datetime":FixedDate,
                "markets_and_warnings":lambda:(["KRW-TEST","KRW-BTC"],{}),
                "radar_candles":lambda m,c:z.copy() if m=="KRW-TEST" else z.assign(trade_price=100.,opening_price=100.,high_price=100.2,low_price=99.8),
                "radar_minute_features":lambda m,dt:{"ret1":.5,"close1":102.,"candle_end":cut.isoformat()},
                "ticker_map":lambda codes:{m:ticks for m in codes},
                "api":lambda endpoint,args:trade if endpoint=="/trades/ticks" else [ob],
                "send_telegram":lambda msg:True}),patch.dict(os.environ,{"PAPER_V93_ENABLED":"1"}):
            paper_v93_run(True)
            persisted=json.loads(path.read_text())
            assert len(persisted["accounts"])==len(PAPER_V93_STRATEGIES) and persisted["accounts"]["vcp"]["cash"]==9_999_999.
            assert "_radar_migration_pending" not in persisted and report.exists()
            first=radar_run(False)
            assert len(first)==2 and sum(bool(x.get("paper_setup")) for x in first)==1
            w=watch_state_load()
            assert w["markets"]["KRW-OLD"]["a"] and w["radar"]["last_scan"]["results"]["early"]==1
            assert len(paper_v93_queue_load()["pending"])==1
            radar_run(False)
            assert len(paper_v93_queue_load()["pending"])==1
            # 완료 1분장이 신호보다 뒤일 때만 가상 진입. 90분 만기 확인.
            paperrow=paper_v93_queue_load()["pending"][0]["row"]
            acct=paper_v93_load()
            at=cut+pd.Timedelta(minutes=2)
            assert paper_open(acct,"radar",paperrow,102.,at,"test","day")
            market=paperrow["market"]
            expiry=at+pd.Timedelta(minutes=89)
            bars=pd.DataFrame([dict(ts=expiry,opening_price=102.,high_price=103.,low_price=101.,trade_price=102.)])
            paper_walk(acct,"radar",market,bars,expiry+pd.Timedelta(minutes=1))
            assert acct["accounts"]["radar"]["closed"][0]["exit_reason"]=="90분 만기"
    print("V10 RADAR SELF-TEST PASS: 급등/과열/이상거래, 체결·호가·시세 검증, 중복방지, 기존 5계좌 보존, 레이더 큐/90분 만기")


def v941_self_test():
    """업비트가 무체결 봉을 생략하는 상황 재현. 과거 가격으로만 채우는지 검증."""
    cut=pd.Timestamp("2026-12-31T00:10:00Z")
    ts=pd.date_range(end=cut-pd.Timedelta(minutes=5),periods=26,freq="5min")
    rows=[]
    for i,t in enumerate(ts):
        close=100. if i<25 else 102.
        rows.append(dict(candle_date_time_utc=t.isoformat(),opening_price=100.,
                         high_price=close+.2,low_price=99.8,trade_price=close,
                         candle_acc_trade_volume=100000. if i<25 else 400000.,
                         candle_acc_trade_price=10_000_000. if i<25 else 60_000_000.))
    # 이전 구현이 제외하던 연속/산발 공백: 100분 내 실제 11봉 (마지막 별도).
    drop={5,6,8,10,11,14,16,17,19}
    sparse=[r for i,r in enumerate(rows) if i not in drop]
    old=normalize_intraday(sparse,cut,5)
    assert old.attrs.get("data_error"),"기존의 과도한 간격 검사 재현"
    new=radar_normalize_window(sparse,cut,5,21)
    assert len(new)==21 and new.attrs["radar_filled"]==9
    assert new.synthetic.iloc[0] and new.trade_price.iloc[0]==100.
    assert (new.loc[new.synthetic,"candle_acc_trade_volume"]==0).all()
    assert (new.loc[new.synthetic,"candle_acc_trade_price"]==0).all()
    f,reason=radar_features(new,cut)
    assert f and f["active_base_bars"]==11 and f["amount_ratio"]==6.0,(f,reason)
    assert radar_pre_stage(f)=="early"
    # 시간창 마지막 실제 봉이 없으면 무체결/지연로 별도 제외
    last_missing=radar_normalize_window(sparse[:-1],cut,5,21)
    assert "최신" in radar_features(last_missing,cut)[1]
    newer_only=radar_normalize_window(rows[-15:],cut,5,21)
    assert "기초 시간창 부족" in radar_features(newer_only,cut)[1]
    # 공백을 임의 거래량으로 채우거나 극소 분모를 써서 급등 신호를 만들지 않음.
    few=[rows[i] for i in (0,4,6,10,17,20,25)]
    too_thin=radar_normalize_window(few,cut,5,21)
    assert "기준 거래 부족" in radar_features(too_thin,cut)[1]
    bad=[dict(r) for r in sparse]
    bad[4]["candle_acc_trade_volume"]=-1
    assert "검증 실패" in radar_features(radar_normalize_window(bad,cut,5,21),cut)[1]
    # 이후봉을 과거에 복사하지 않음: 앞선 체결 가격 99, 뒤쪽 실제 체결 105.
    sample=[dict(r) for r in rows]
    for field in ("opening_price","trade_price","low_price","high_price"):
        sample[4][field]=99.
        sample[7][field]=105.
    gap=radar_normalize_window([r for i,r in enumerate(sample) if i not in (5,6)],cut,5,21)
    assert gap.trade_price.iloc[:3].tolist()==[99.,99.,105.]
    # 실체결이 없던 직전 15분의 허술한 돌파는 초기 확인 대신 이상거래 관찰.
    no15=radar_normalize_window([r for i,r in enumerate(rows) if i not in (22,23,24)],cut,5,21)
    f2,_=radar_features(no15,cut)
    assert f2 and f2["prior15_active"]==0 and radar_pre_stage(f2)=="flow"
    print("V10 GAP SELF-TEST PASS: 고정 시간창, 0거래량 보정, 실제 기준봉, 최신 무체결, 유동성 부족, 손상 응답, 미래정보 차단")


# ============================================================
# V10 독립 단기 스윙: 일봉 미참조 선별 / 4H 추세 / 1H 패턴 / 15m 구조.
# 실제 주문 없음. 기존 전략은 변경하지 않으며 새 가상계좌를 별도로 비교.
# ============================================================
S10_MIN_24H_KRW=100_000_000
S10_MAX_TICK_AGE=120
S10_PAPER_AGE_MIN=20
S10_PAPER_HOLD_HOURS=24
S10_STAGE_BUDGET=100  # 기존 감시와 같은 workflow에서 추가 조회를 제한
S10_DETAIL_LIMIT=45
S10_ALERT_LIMIT=5  # A 일반 알림만 제한. 신규 S는 전부 개별 발송.
S10_COOLDOWN=90*60
S10_SLOTS={240:60,60:40,15:40}


def s10_frame_from_raw(raw,now,unit):
    cut=pd.Timestamp(now).tz_convert("UTC").floor(f"{unit}min")
    df=radar_normalize_window(raw,cut,unit,S10_SLOTS[unit])
    if df.empty or df.attrs.get("data_error"):
        return None,df.attrs.get("data_error","확정 봉 부족")
    # 최근 필요한 구간만 평가. 실제 체결 봉 비율 80%+, 최신 3봉은 실체결.
    if int(df.synthetic.sum())>len(df)//5 or df.synthetic.tail(3).any():
        return None,"최근 무체결 비율/연속 최근 실체결 부족"
    return df,None


def s10_frame(market,now,unit,shared=None):
    # 기존 200봉 분석에서 오래된 공백 때문에 탈락해도, 실제 최근 원본 봉으로 다시 검증.
    # 원본 형식 오류 또는 최신 경계 불일치라면 새 조회.
    if shared is not None and not shared.empty and shared.attrs.get("data_error") in (None,"내부 무체결/시간 공백 과다"):
        cut=pd.Timestamp(now).tz_convert("UTC").floor(f"{unit}min")
        if shared.ts.iloc[-1]==cut-pd.Timedelta(minutes=unit):
            actual=shared[~shared.synthetic] if "synthetic" in shared else shared
            raw=[]
            for _,r in actual.iterrows():
                raw.append({"candle_date_time_utc":r.ts.isoformat(),**{k:r[k] for k in
                    ("opening_price","high_price","low_price","trade_price","candle_acc_trade_volume","candle_acc_trade_price")}})
            return s10_frame_from_raw(raw,now,unit)
    cut=pd.Timestamp(now).tz_convert("UTC").floor(f"{unit}min")
    raw=api(f"/candles/minutes/{unit}",{"market":market,"count":S10_SLOTS[unit]+30,"to":cut.isoformat()})
    return s10_frame_from_raw(raw,now,unit)


def s10_ticker(tick,now):
    if not tick: return None
    p=finite(tick.get("trade_price")); trade=finite(tick.get("trade_timestamp")); quote=finite(tick.get("timestamp"))
    t=pd.Timestamp(now).timestamp()*1000
    if not positive(p) or trade is None or quote is None: return None
    if not all(-5000<=t-x<=S10_MAX_TICK_AGE*1000 for x in (trade,quote)): return None
    if finite(tick.get("acc_trade_price_24h"),0)<S10_MIN_24H_KRW: return None
    return p


def s10_trend(df):
    c,l=df.trade_price.astype(float),df.low_price.astype(float)
    e20=c.ewm(span=20,adjust=False).mean(); e50=c.ewm(span=50,adjust=False).mean()
    p=float(c.iloc[-1]); ema=float(e20.iloc[-1]); slope=float(e20.iloc[-1]/e20.iloc[-4]-1)
    if not .985<=p/ema<=1.09 or p<c.iloc[-4]*.965: return None,"4H 급락/EMA20 이격 과다"
    up=p>ema and ema>=e50.iloc[-1]*.995 and slope>=-.002
    recovering=p>=ema*.99 and slope>=-.008 and (c.iloc[-1]>c.iloc[-2] or l.tail(3).min()>l.iloc[-6:-3].min())
    if not (up or recovering): return None,"4H 상승/회복 전"
    return {"trend":"상승" if up else "초기 회복","ema20":ema,"ema50":float(e50.iloc[-1]),"slope_pct":100*slope,
            "trend_score":3 if up else 1},None


def s10_patterns(df,trend):
    c,h,l,o,v,a=(df[k].astype(float) for k in ("trade_price","high_price","low_price","opening_price","candle_acc_trade_volume","candle_acc_trade_price"))
    p=float(c.iloc[-1]); e10=c.ewm(span=10,adjust=False).mean(); e20=c.ewm(span=20,adjust=False).mean()
    rv=finite(ratio(v.iloc[-1],v.iloc[-21:-1].mean()),0)
    vw=finite(ratio(a.tail(24).sum(),v.tail(24).sum()))
    recent_low=float(l.tail(4).min()); bullish=bool(c.iloc[-1]>=c.iloc[-2] and c.iloc[-1]>=o.iloc[-1])
    out=[]
    # 돌파/재돌파: 최근 12개 완료 1H 고점. 저항에 근접한 경우도 15분봉 검증 대상으로.
    level=float(h.iloc[-13:-1].max())
    if .99<=p/level<=1.035 and (bullish or p>=level):
        out.append({"kind":"breakout","name":"1H 전고점 돌파/재돌파","level":level,"rank":3 if p>level else 2})
    for name,e in (("EMA10",e10),("EMA20",e20)):
        level=float(e.iloc[-1]); near_low=level*.98<=recent_low<=level*1.015
        stable=e.iloc[-1]>=e.iloc[-4]*.995
        if near_low and stable and .995<=p/level<=1.035 and (bullish or p>=level):
            out.append({"kind":"pullback","name":f"1H {name} 눌림목","level":level,"rank":2})
    if p>=e10.iloc[-1] and bullish and c.iloc[-2]<=e10.iloc[-2] and recent_low>=e20.iloc[-1]*.97:
        out.append({"kind":"reversal","name":"1H EMA10 초기 회복","level":float(e10.iloc[-1]),"rank":1})
    for x in out: x.update(rvol=rv,vwap=vw,**trend)
    return sorted(out,key=lambda x:(x["rank"],-abs(p/x["level"]-1)),reverse=True)


def s10_plan(df4,df1,df15,pat,p,now):
    c,h,l,o,v=(df15[k].astype(float) for k in ("trade_price","high_price","low_price","opening_price","candle_acc_trade_volume"))
    level=pat["level"]; close=float(c.iloc[-1]); stamp=(df15.ts.iloc[-1]+pd.Timedelta(minutes=15)).isoformat()
    result={"status":"forming","pattern":{**pat,"confirmed_at":stamp},"price":p,"reason":"15분 반등/돌파 확인 대기"}
    if not .985<=p/level<=1.05 or p>close*1.018 or p<close*.985:
        result["reason"]="기준선 이탈/급등 추격 또는 최신가 불일치"; return result
    # 15m 실제봉: 1H 지지/저항 부근 반등 또는 단기 고점 재돌파. 거래량은 완화된 확인 조건.
    rv=finite(ratio(v.iloc[-1],v.iloc[-21:-1].mean()),0)
    bullish=bool(close>o.iloc[-1] and close>c.iloc[-2]); reclaim=bool(close>=level and p>level)
    prev_high=float(h.iloc[-4:-1].max()); break3=close>prev_high
    vol_ok=rv>=.65 or (rv>=.45 and break3)
    # 최근 4 실제 15분봉 중 가격 구조: 최저점 이탈 방지 및 레벨 근처 접촉.
    actual=df15.tail(6)
    if "synthetic" in actual: actual=actual[~actual.synthetic]
    if len(actual)<4: result["reason"]="최근 15m 실제 저점 부족"; return result
    low=float(actual.low_price.min())
    if low>=p or low<level*.965 or low>level*1.015:
        result["reason"]="15m 지지 저점 불명확/깊은 이탈"; return result
    atr=rr_atr4(df15)
    if not positive(atr): result["reason"]="15m ATR 부족"; return result
    stop=low-atr*.20
    if not 0<stop<low<p: result["reason"]="구조 손절 기준 불명확"; return result
    # 실제 확정 15m/1H/4H 피벗 저항을 사용, 가장 가까운 확인 저항을 건너뛰지 않는다.
    levels=[v for _,v in confirmed_pivots(df15,window=2,lookback=32)]
    levels += [v for _,v in confirmed_pivots(df1,window=2,lookback=40)]
    levels += [v for _,v in confirmed_pivots(df4,window=2,lookback=60)]
    # 최근 4H 전고점도 구조 저항으로 포함. 이미 돌파한 수준은 제외된다.
    for frame in (df1,df4):
        recent=frame.iloc[-21:-1]
        if "synthetic" in recent: recent=recent[~recent.synthetic]
        if not recent.empty: levels.append(float(recent.high_price.max()))
    def make(entry):
        targets=target_levels(levels,entry,atr)
        if not targets or targets[0]<=entry: return None
        target=targets[0]; rr,risk=rr_net(entry,stop,target)
        if rr is None: return None
        return {"entry":entry,"stop":stop,"target1":target,"target2":None,"rr":rr,"risk_pct":100*risk,
                "reward_pct":100*(target*RR_SELL/(entry*RR_BUY)-1)}
    pl=make(p)
    result.update(support=low,rvol15=rv,raw_rr=finite((pl or {}).get("rr")),raw_risk=finite((pl or {}).get("risk_pct")))
    valid=bool(pl and pl["rr"]>=1.5-1e-9 and 1-1e-7<=pl["risk_pct"]<=5+1e-7)
    confirmed=bool(bullish and reclaim and vol_ok and (break3 or (close>=level and float(l.iloc[-3:].min())<=level*1.01)))
    if valid and confirmed:
        grade="S" if pl["rr"]>=3-1e-9 else "A" if pl["rr"]>=2-1e-9 else "B"
        result.update(status="current" if grade in ("S","A") else "watch",grade=grade,plan=pl,
                      reason="4H 방향 + 1H 패턴 + 15m 확정 반등/돌파")
        result["pattern"].update(type="short4h",confirmed=True,floor=max(low,level),max_price=min(close*1.018,level*1.05,rr_max_entry(stop,pl["target1"],1.5),stop*RR_SELL/(RR_BUY*(1-RR_RISK_MAX))))
        return result
    # 구조적 손절을 유지한 채 낮은 가격에서 가능한 1.5R+ 구간. 현재가 신호 아님.
    min_entry=max(level*(1+1e-8),low+atr*.05,stop*RR_SELL/(RR_BUY*(1-RR_RISK_MIN)))
    if min_entry<p:
        base=make(min_entry)
        if base and base["rr"]>=1.5-1e-9:
            max_entry=min(rr_max_entry(stop,base["target1"],1.5),stop*RR_SELL/(RR_BUY*(1-RR_RISK_MAX)),p*.999999,level*1.05)
            if max_entry>=min_entry:
                wait=make(max_entry)
                if wait and wait["rr"]>=1.5-1e-8 and 1-1e-7<=wait["risk_pct"]<=5+1e-7:
                    wait.update(entry_min=min_entry,entry_max=max_entry)
                    result.update(status="waiting",grade="대기",plan=wait,reason="가격대 도달 후 15m 반등 재확인 필요")
                    return result
    if not confirmed: result["reason"]="15m 반등/돌파 또는 거래량 확인 대기"
    elif not pl: result["reason"]="가장 가까운 실제 저항/목표 미확인"
    else: result["reason"]="1.5R 이상과 1~5% 손절폭 동시 충족 실패"
    return result


def s10_line(r):
    pat=r["pattern"]; plan=r.get("plan"); status=r["status"]
    label={"current":r.get("grade"),"watch":"B 실험 관찰","waiting":"가격 대기","forming":"패턴 관찰"}.get(status,status)
    lines=[f'{r["market"][4:]} | {label} | {pat["name"]} | 현재 {rr_price_text(r["price"])}원',
           f'4H {pat["trend"]} | 1H 거래량 {pat["rvol"]:.1f}x | 15m 거래량 {fnum(r.get("rvol15"),1,"x")} | 기준 {rr_price_text(pat["level"])}원']
    if plan:
        entry=f'{rr_price_text(plan["entry_min"])}~{rr_price_text(plan["entry_max"])}' if status=="waiting" else rr_price_text(plan["entry"])
        lines.append(f'진입 기준 {entry}원 | 손절 {rr_price_text(plan["stop"])}원(-{plan["risk_pct"]:.2f}%) | 목표 {rr_price_text(plan["target1"])}원(+{plan["reward_pct"]:.2f}%) | 순 {plan["rr"]:.2f}R')
    else: lines.append("진입·손절·목표 미확정")
    lines.append("해석: "+r["reason"]+(" (관찰용, 실제 주문 없음)" if status!="current" else " (검증된 가격 구조, 성과 보장 아님)"))
    if r.get("daily_context"): lines.append("일봉 참고: "+r["daily_context"]+" (선별 조건 아님)")
    return "\n".join(lines)


def s10_summary(report,limit=3):
    if not report: return "🎯 V10.1 4H 단기 스윙: 조회 보류"
    counts=report["counts"]
    lines=[f'🎯 V10.1 4H 단기 스윙 | 유동성·최신시세 {report["eligible"]}/{report["markets_total"]} | 4H 검사 {report["checked4"]}/{report["eligible"]} (유효 {report["valid4"]}) | 1H 검사 {report["checked1"]}/{report["trend_pass"]} | 패턴 {report["patterns"]} | 15m 평가 {report["detailed"]}',
           f'S {counts["S"]} / A {counts["A"]} / B {counts["B"]} / 대기 {counts["waiting"]} / 관찰 {counts["forming"]}']
    if report.get("rows"):
        lines.extend(s10_line(r) for r in report["rows"][:limit])
    else: lines.append("현재 확인 가능한 후보 없음")
    if report.get("reasons"):
        lines.append("보류: "+", ".join(f"{k}({v})" for k,v in sorted(report["reasons"].items(),key=lambda x:-x[1])[:3]))
    return "\n\n".join(lines)


def s10_should_alert(previous,r,now):
    """S: 새 확정 15m 봉마다 한 번. A: 신규/상승 또는 새 봉 + 기존 90분 제한."""
    stamp=r["pattern"]["confirmed_at"]
    label=r.get("grade")
    if r["status"]!="current" or not r["pattern"].get("confirmed") or label not in ("S","A"):
        return False
    # 기존 V10의 stamp/label 이력도 그대로 인식. A가 도중에 발송되어도 S 이력은 유지.
    last_s=previous.get("s_stamp") or (previous.get("stamp") if previous.get("label")=="S" else None)
    if label=="S":
        return stamp!=last_s
    if stamp==last_s or (previous.get("stamp")==stamp and previous.get("label")=="A"):
        return False
    return previous.get("label") not in ("A","S") or int(now.timestamp())-previous.get("sent",0)>=S10_COOLDOWN


def s10_mark_alert(previous,r,now):
    stamp=r["pattern"]["confirmed_at"]; label=r["grade"]
    saved=dict(previous)
    if previous.get("label")=="S" and not saved.get("s_stamp"):
        saved["s_stamp"]=previous.get("stamp")
    if label=="S":
        saved["s_stamp"]=stamp
    saved.update(stamp=stamp,label=label,sent=int(now.timestamp()))
    return saved


def s10_priority_alerts(rows,alerts,now,checkpoint,notify=True,ticks=None):
    """Only best current S candidate. A and B stay in report and paper; no main message."""
    s_rows=[r for r in rows if v105_swing_candidate(r,now) and s10_should_alert(alerts.get(r["market"],{}),r,now)]
    s_rows.sort(key=lambda r:r["plan"]["rr"],reverse=True)
    sent_s=failed=0
    if s_rows and ticks is None:
        try: ticks=ticker_map([r["market"] for r in s_rows])
        except APIError as e:
            if "IP 차단" in str(e): raise
            return 0,0,len(s_rows)
    start=time.monotonic()
    for r in s_rows:
        clock=now+timedelta(seconds=time.monotonic()-start)
        px=radar_live_price((ticks or {}).get(r["market"]),clock)
        plan=v105_swing_candidate(r,clock,px) if positive(px) else None
        if not plan: continue
        pat=r["pattern"]
        msg=v105_s_message(r["market"],"4H 단기 스윙",pat["name"],plan,clock,
                           f'4H {pat["trend"]} | 1H 거래량 {pat["rvol"]:.1f}x | 15m 거래량 {r["rvol15"]:.1f}x')
        print(msg,flush=True)
        if send_telegram(msg):
            alerts[r["market"]]=s10_mark_alert(alerts.get(r["market"],{}),r,clock)
            sent_s+=1; checkpoint()
        else: failed+=1
    print(f"V10.5 단기 스윙 | 신규 S {sent_s} | 전송 실패 {failed} | A/B/대기 관찰 내부 기록",flush=True)
    return sent_s,0,failed


def s10_run(no_telegram=False,shared=None,markets_info=None,daily_rows=None,notify=True):
    """일봉 조건과 무관한 유동 KRW 전체 대상. 제한시간 초과 시 다음 실행 순환."""
    shared=shared or {}; now=datetime.now(TZ); start=time.monotonic(); state=watch_state_load()
    saved=state.get("swing10",{})
    if not isinstance(saved,dict): raise ValueError("V10 단기 스윙 이력 손상")
    alerts=saved.get("alerts",{})
    if not isinstance(alerts,dict): raise ValueError("V10 단기 스윙 알림 이력 손상")
    markets,warnings=markets_info or markets_and_warnings(); ticks=ticker_map(markets); checked=datetime.now(TZ)
    if len(ticks)<.85*len(markets): raise APIError("V10 전체 ticker 조회 부족")
    eligible=sorted([m for m in markets if m not in V104_STABLE and not warnings.get(m) and s10_ticker(ticks.get(m),checked) is not None])
    last=saved.get("cursor")
    if last in eligible:
        i=eligible.index(last)+1; eligible=eligible[i:]+eligible[:i]
    diag={}; trend_candidates=[]; examined=0; valid4=0; cursor=last
    def fail(tag): diag[tag]=diag.get(tag,0)+1
    # 재사용 가능한 기존 4H/1H 자료도 일봉 통과 여부와 상관없이 동일 자격으로 평가.
    for m in eligible:
        if time.monotonic()-start>S10_STAGE_BUDGET*.55: break
        examined+=1; cursor=m
        try:
            raw4,raw1=shared.get(m,(None,None)); stamp=datetime.now(TZ)
            df4,why=s10_frame(m,stamp,240,raw4)
            if df4 is None: fail("4H "+why); continue
            valid4+=1; trend,why=s10_trend(df4)
            if not trend: fail(why); continue
            trend_candidates.append((m,df4,raw1,trend))
        except APIError as e:
            if "IP 차단" in str(e): raise
            fail("4H API 조회 실패")
        except Exception: fail("4H 구조 검증 실패")
    # 이미 검증된 상승 후보를 우선, 동급은 순환 순서 유지.
    trend_candidates.sort(key=lambda x:x[3]["trend_score"],reverse=True)
    cursor1=saved.get("cursor1"); ids=[x[0] for x in trend_candidates]
    if cursor1 in ids:
        i=ids.index(cursor1)+1; trend_candidates=trend_candidates[i:]+trend_candidates[:i]
    patterns=[]; checked1=0
    for m,df4,raw1,trend in trend_candidates:
        if time.monotonic()-start>S10_STAGE_BUDGET*.77: break
        cursor1=m; checked1+=1
        try:
            stamp=datetime.now(TZ); df1,why=s10_frame(m,stamp,60,raw1)
            if df1 is None: fail("1H "+why); continue
            pats=s10_patterns(df1,trend)
            if not pats: fail("1H 눌림목/돌파/회복 패턴 전"); continue
            patterns.append((m,df4,df1,pats))
        except APIError as e:
            if "IP 차단" in str(e): raise
            fail("1H API 조회 실패")
        except Exception: fail("1H 구조 검증 실패")
    patterns.sort(key=lambda x:(x[3][0]["rank"],x[3][0]["trend_score"],min(x[3][0]["rvol"],4)),reverse=True)
    cursor15=saved.get("cursor15"); ids=[x[0] for x in patterns]
    if cursor15 in ids:
        i=ids.index(cursor15)+1; patterns=patterns[i:]+patterns[:i]
    candidates=[]; detailed=0; checked15=0
    # 15분봉을 우선 후보에만 조회. 현재가 묶음 재조회 후 평가.
    for m,df4,df1,pats in patterns[:S10_DETAIL_LIMIT]:
        if time.monotonic()-start>S10_STAGE_BUDGET: break
        cursor15=m; checked15+=1
        try:
            stamp=datetime.now(TZ); df15,why=s10_frame(m,stamp,15)
            if df15 is None: fail("15m "+why); continue
            detailed+=1; candidates.append((m,df4,df1,df15,pats))
        except APIError as e:
            if "IP 차단" in str(e): raise
            fail("15m API 조회 실패")
        except Exception: fail("15m 구조 검증 실패")
    daily_map={r["market"]:r for r in (daily_rows or [])}
    if not daily_map and Path("scan_latest.json").exists():
        try:
            snap=json.loads(Path("scan_latest.json").read_text(encoding="utf-8"))
            if snap.get("completed_day_end")==day_boundary(datetime.now(TZ)).isoformat():
                daily_map={r["market"]:r for r in snap.get("results",[])}
        except Exception: pass
    current=ticker_map([x[0] for x in candidates]) if candidates else {}; finish=datetime.now(TZ)
    rows=[]; priority={"current":4,"watch":3,"waiting":2,"forming":1}
    for m,df4,df1,df15,pats in candidates:
        try:
            p=s10_ticker(current.get(m),finish)
            if p is None: fail("최신 체결/유동성 재확인 실패"); continue
            if any(frame.ts.iloc[-1]!=pd.Timestamp(finish).tz_convert("UTC").floor(f"{unit}min")-pd.Timedelta(minutes=unit) for frame,unit in ((df4,240),(df1,60),(df15,15))):
                fail("확정봉 시간 경계 통과"); continue
            evaluations=[s10_plan(df4,df1,df15,pat,p,finish) for pat in pats]
            best=max(evaluations,key=lambda r:(priority[r["status"]],finite((r.get("plan") or {}).get("rr"),0),-abs(p/r["pattern"]["level"]-1)))
            best["market"]=m
            if m in daily_map: best["daily_context"]=f"V7 {daily_map[m].get('grade','-')} · RSI {fnum(daily_map[m].get('rsi_advanced'))}"
            if best["status"]=="forming": fail(best["reason"])
            rows.append(best)
        except Exception: fail("15m 손익비 계산 오류")
    rows.sort(key=lambda r:(priority[r["status"]],finite((r.get("plan") or {}).get("rr"),0),-abs(r["price"]/r["pattern"]["level"]-1)),reverse=True)
    counts={k:sum((r.get("grade")==k if k in ("S","A","B") else r["status"]==k) for r in rows) for k in ("S","A","B","waiting","forming")}
    if examined<len(eligible): diag["4H 순환 대기"]=len(eligible)-examined
    if checked1<len(trend_candidates): diag["1H 순환 대기"]=len(trend_candidates)-checked1
    if checked15<len(patterns): diag["15m 순환 대기"]=len(patterns)-checked15
    report={"checked_at":finish.isoformat(),"markets_total":len(markets),"eligible":len(eligible),"checked4":examined,"valid4":valid4,"trend_pass":len(trend_candidates),"checked1":checked1,"patterns":len(patterns),"detailed":detailed,"counts":counts,"reasons":diag,"rows":rows}
    print(s10_summary(report),flush=True)
    if not no_telegram:
        # 기존 이력/커서는 유지. S 성공 건마다 체크포인트를 먼저 저장한다.
        def checkpoint():
            state["swing10"]={**saved,"cursor":cursor,"cursor1":cursor1,"cursor15":cursor15,
                              "alerts":{m:a for m,a in alerts.items() if m in markets},"last_scan":report}
            atomic_json(WATCH_STATE,state)
        sent,_,failed=s10_priority_alerts(rows,alerts,finish,checkpoint,notify,ticks=current)
        report["main_s_alerts"]={"sent":sent,"failed":failed}
        paper=[]
        for r in rows:
            if r["status"] not in ("current","watch") or not r["pattern"].get("confirmed"): continue
            st={"status":r["status"],r["status"]:r["plan"],"pattern":r["pattern"],"support":r["support"],"live_price":r["price"]}
            paper.append({"market":r["market"],"rr_strategy":{"strategy_plans":{"short4h":st}}})
        try: paper_v93_enqueue(paper,finish)
        except Exception as e: print("V10 단기 스윙 가상신호 저장 보류:",type(e).__name__)
        checkpoint()
    return report



def s10_self_test():
    import numpy as np
    import tempfile
    from unittest.mock import patch
    now=datetime(2026,12,31,15,20,tzinfo=TZ)
    cut=pd.Timestamp(now).tz_convert("UTC")
    def raw(unit,closes):
        stamps=pd.date_range(end=cut.floor(f"{unit}min")-pd.Timedelta(minutes=unit),periods=len(closes),freq=f"{unit}min")
        return [dict(candle_date_time_utc=t.isoformat(),opening_price=float(c-.1),high_price=float(c+.2),low_price=float(c-.35),trade_price=float(c),candle_acc_trade_volume=100000.,candle_acc_trade_price=float(c*100000)) for t,c in zip(stamps,closes)]
    c4=np.linspace(92,99.5,75); z4=raw(240,c4); z4[40]["high_price"]=110.
    c1=np.linspace(99.2,100.05,55); c1[-1]=100.6; z1=raw(60,c1)
    c15=np.linspace(99.6,100.15,55); c15[-1]=101.; z15=raw(15,c15); z15[-1]["opening_price"]=100.0; z15[-1]["low_price"]=99.95
    # Recent required time window allows older gaps but never newest missing/forged.
    df4,why=s10_frame_from_raw(z4,now,240); assert df4 is not None,why
    sparse=z1[:32]+z1[34:]
    d1,why=s10_frame_from_raw(sparse,now,60); assert d1 is not None and d1.synthetic.sum()==2,why
    assert s10_frame_from_raw(z1[:-1],now,60)[0] is None
    assert s10_frame_from_raw(z1[:20]+z1[35:],now,60)[0] is None
    df1,_=s10_frame_from_raw(z1,now,60); df15,_=s10_frame_from_raw(z15,now,15)
    trend,why=s10_trend(df4); assert trend,why
    pats=s10_patterns(df1,trend); assert pats,pats
    # Daily fields absent entirely. Full strategy uses actual 15m support, real resistance; no fake target.
    evals=[s10_plan(df4,df1,df15,pat,101.,now) for pat in pats]
    good=[r for r in evals if r["status"] in ("current","watch")]
    assert good,evals
    r=good[0]; pl=r["plan"]
    assert 0<pl["stop"]<pl["entry"]<pl["target1"] and 1<=pl["risk_pct"]<=5 and pl["rr"]>=1.5
    assert r["pattern"]["confirmed"] and not any(s10_plan(df4,df1,df15,pat,107.,now)["status"]=="current" for pat in pats)
    smaller=df4.copy(); smaller.loc[smaller.high_price.idxmax(),"high_price"]=104.0
    b=s10_plan(smaller,df1,df15,r["pattern"],101.,now)
    assert b["status"]=="watch" and b["grade"]=="B" and 1.5<=b["plan"]["rr"]<2,b
    wait=s10_plan(smaller,df1,df15,r["pattern"],102.1,now)
    assert wait["status"]=="waiting" and wait["plan"]["entry_max"]<102.1,wait
    t=int(now.timestamp()*1000)
    tick={"trade_price":101.,"timestamp":t,"trade_timestamp":t,"acc_trade_price_24h":300_000_000.}
    assert s10_ticker(tick,now)==101. and s10_ticker({**tick,"trade_timestamp":t-121000},now) is None
    assert s10_ticker({**tick,"acc_trade_price_24h":1000},now) is None
    assert r["grade"] in ("S","A") and s10_should_alert({},r,now)
    assert not s10_should_alert({"stamp":r["pattern"]["confirmed_at"],"label":r["grade"],"sent":int(now.timestamp())},r,now)
    # V10.1: tests on simulated confirmed signals (not fabricated live market data).
    s_sig={**r,"market":"KRW-S","status":"current","grade":"S"}
    a_sig={**r,"market":"KRW-A","status":"current","grade":"A"}
    b_sig={**b,"market":"KRW-B"}; w_sig={**wait,"market":"KRW-W"}
    old_s={"stamp":s_sig["pattern"]["confirmed_at"],"label":"S","sent":int(now.timestamp())}
    assert not s10_should_alert(old_s,s_sig,now)
    next_s={**s_sig,"pattern":{**s_sig["pattern"],"confirmed_at":(pd.Timestamp(s_sig["pattern"]["confirmed_at"])+pd.Timedelta(minutes=15)).isoformat()}}
    assert s10_should_alert(old_s,next_s,now+timedelta(minutes=15)) # no 90-minute S restriction
    assert not s10_should_alert({},b_sig,now) and not s10_should_alert({},w_sig,now)
    assert not s10_should_alert(old_s,{**s_sig,"grade":"A"},now)
    assert not s10_should_alert({}, {**s_sig,"pattern":{**s_sig["pattern"],"confirmed":False}},now)
    a_saved=s10_mark_alert({},a_sig,now)
    assert not s10_should_alert(a_saved,a_sig,now+timedelta(minutes=90))
    assert s10_should_alert(a_saved,{**a_sig,"grade":"S"},now)
    assert not s10_should_alert(a_saved,{**a_sig,"pattern":next_s["pattern"]},now+timedelta(minutes=15))
    sent_priority=[]; checkpoints=[]; history={}
    many_s=[{**s_sig,"market":f"KRW-S{i}"} for i in range(7)]
    with patch.dict(globals(),{"send_telegram":lambda msg:sent_priority.append(msg) or True,"ticker_map":lambda codes:{m:tick for m in codes}}):
        assert s10_priority_alerts([a_sig,b_sig,w_sig,*many_s],history,now,lambda:checkpoints.append(1))==(7,0,0)
        assert len(sent_priority)==7 and all("S등급 포착" in x for x in sent_priority)
        assert len(checkpoints)==7
        assert s10_priority_alerts([a_sig,b_sig,w_sig,*many_s],history,now,lambda:None)==(0,0,0)
        assert s10_priority_alerts([s_sig,a_sig],{},now,lambda:None,notify=False)==(1,0,0)
    failed_history={}
    with patch.dict(globals(),{"send_telegram":lambda msg:False,"ticker_map":lambda codes:{m:tick for m in codes}}):
        assert s10_priority_alerts([s_sig],failed_history,now,lambda:None)==(0,0,1)
        assert failed_history=={}
    with patch.dict(globals(),{"send_telegram":lambda msg:True,"ticker_map":lambda codes:{m:tick for m in codes}}):
        assert s10_priority_alerts([s_sig],failed_history,now,lambda:None)==(1,0,0)
    print("V10.5 S PRIORITY ALERT SELF-TEST PASS: S 단독, 5개 제한 제외, 신규 15m, 중복 차단, 실패 재검증, A/B/대기 제외")
    # Workflow-like roundtrip without network; validate account migration and independent queue/duplicate control.
    with tempfile.TemporaryDirectory() as tmp:
        w=Path(tmp)/"watch_state.json"; statefile=Path(tmp)/"paper_v93_state.json"; queue=Path(tmp)/"paper_v93_queue.json"
        initial=paper_v93_new_state(); [initial["accounts"].pop(k) for k in (*V104_MODES,*V106_MODES,*V107_MODES,*V108_MODES)]; initial["accounts"].pop("short4h"); initial["accounts"]["radar"]["cash"]=9_999_777.
        atomic_json(statefile,initial); atomic_json(w,{"schema":1,"markets":{"KRW-OLD":{"a":True}},"radar":{"alerts":{}}})
        sent=[]
        class FixedDate(datetime):
            @classmethod
            def now(cls,tz=None): return now.astimezone(tz)
        def mock_api(endpoint,args): return {"/candles/minutes/240":z4,"/candles/minutes/60":z1,"/candles/minutes/15":z15}[endpoint]
        with patch.dict(globals(),{"WATCH_STATE":w,"PAPER_V93_STATE":statefile,"PAPER_V93_QUEUE":queue,"datetime":FixedDate,
              "markets_and_warnings":lambda:(["KRW-TEST","KRW-WARN"],{"KRW-WARN":True}),
              "ticker_map":lambda codes:{m:tick for m in codes},"api":mock_api,"send_telegram":lambda msg:sent.append(msg) or True}),patch.dict(os.environ,{"PAPER_V93_ENABLED":"1"}):
            report=s10_run(False)
            assert report["eligible"]==1 and report["checked4"]==1 and report["detailed"]==1 and len(report["rows"])==1,report
            assert len(sent)==1 and "4H 단기 스윙" in sent[0]
            saved=watch_state_load(); assert saved["markets"]["KRW-OLD"]["a"] and "radar" in saved and saved["swing10"]["last_scan"]["eligible"]==1
            assert len(paper_v93_queue_load()["pending"])==1 and paper_v93_queue_load()["pending"][0]["kind"]=="short4h"
            s10_run(False); assert len(sent)==1 and len(paper_v93_queue_load()["pending"])==1
            migrated=paper_v93_load(); assert migrated["accounts"]["radar"]["cash"]==9_999_777 and migrated["accounts"]["short4h"]["cash"]==PAPER_CAPITAL
            pending=paper_v93_queue_load()["pending"][0]
            at=pd.Timestamp(now)+pd.Timedelta(minutes=2)
            assert paper_open(migrated,"short4h",pending["row"],101.,at,"s10-test","day")
            barat=at+pd.Timedelta(hours=24)-pd.Timedelta(minutes=1)
            bar=pd.DataFrame([dict(ts=barat,opening_price=101.,high_price=101.1,low_price=100.9,trade_price=101.)])
            paper_walk(migrated,"short4h","KRW-TEST",bar,barat+pd.Timedelta(minutes=1))
            assert migrated["accounts"]["short4h"]["closed"][0]["exit_reason"]=="24시간 만기"
    print("V10 4H SWING SELF-TEST PASS: 일봉 독립, 최신 구간 검증, 4H/1H/15m 계획, 중복 억제, 새 계좌/만기, 기존 상태 보존")


# ---- V10.4 unified early-pattern radar (public data; no orders) ----
V104_PATTERNS={"squeeze":"횡보 수렴", "recovery":"급락 후 반등", "pullback":"상승 눌림목",
               "rebreak":"전고점 돌파/재돌파", "flow":"수급 선행"}
V104_STABLE={"KRW-USDT","KRW-USDC","KRW-DAI","KRW-USDS","KRW-USD1","KRW-TUSD","KRW-FDUSD"}
V104_SCAN_BUDGET=130
V104_DETAIL_BUDGET=95
V104_DETAIL_LIMIT=25
V104_LATEST_AGE=120
V104_PAPER_TTL=15
V104_PAPER_HOLD=90
V104_RR=2.0
V104_ALERT_COOLDOWN=45*60
V104_PAPER_COOLDOWN=20*60

def v104_market_list():
    """Only volume-surge caution is observable, never eligible for alert/fill.
    API does not distinguish caution severity levels; unknown/warning is blocked."""
    raw=api("/market/all",{"is_details":"true"})
    if not isinstance(raw,list): raise APIError("시장 목록 응답 이상")
    clean=[]; volume_only=[]; blocked=[]
    for r in raw:
        m=r.get("market","")
        if not m.startswith("KRW-") or m in V104_STABLE: continue
        ev=r.get("market_event")
        caution=ev.get("caution") if isinstance(ev,dict) else None
        if not isinstance(ev,dict) or not isinstance(caution,dict) or not isinstance(ev.get("warning"),bool):
            # Missing modern caution fields: do not assume unreported flags are false.
            blocked.append(m); continue
        flags={str(k).upper() for k,v in caution.items() if v is True}
        if ev["warning"] or r.get("market_warning")=="CAUTION" or any(not isinstance(v,bool) for v in caution.values()):
            blocked.append(m)
        elif flags=={"TRADING_VOLUME_SOARING"}: volume_only.append(m)
        elif flags: blocked.append(m)
        else: clean.append(m)
    return sorted(set(clean)),sorted(set(volume_only)),sorted(set(blocked))

def v104_frame(m,cut,unit,slots):
    # one public request per market/timeframe; no incomplete candles.
    raw=api(f"/candles/minutes/{unit}",{"market":m,"count":min(200,slots+12),"to":cut.isoformat()})
    long=radar_normalize_window(raw,cut,unit,slots)
    # Preserve old baseline computation even if longer history cannot be built.
    short=radar_normalize_window(raw,cut,unit,21) if unit==5 and long.empty else long
    return long,short

def v104_resample(df,cut,unit):
    if df is None or df.empty: return pd.DataFrame()
    # Only complete 15m/60m groups assembled from 5m bars; no forward fill of incomplete buckets.
    q=df.copy()
    q["actual"]=(q.candle_acc_trade_price>0).astype(int)
    q=q.set_index("ts")
    g=q.resample(f"{unit}min",label="left",closed="left")
    z=g.agg({"opening_price":"first","high_price":"max","low_price":"min","trade_price":"last",
             "candle_acc_trade_volume":"sum","candle_acc_trade_price":"sum","actual":"sum"})
    sizes=g.size()
    z=z[(sizes==unit//5)&(z.index+pd.Timedelta(minutes=unit)<=cut)].copy()
    z["synthetic"]=z["actual"]==0
    return z.reset_index()

def v104_features(df,unit):
    if df is None or len(df)<30 or df.attrs.get("data_error"): return None
    d=df.copy()
    if not (d.ts.diff().dropna()==pd.Timedelta(minutes=unit)).all(): return None
    c=d.trade_price.astype(float); h=d.high_price.astype(float); l=d.low_price.astype(float)
    v=d.candle_acc_trade_volume.astype(float); a=d.candle_acc_trade_price.astype(float)
    p=float(c.iloc[-1])
    active=(a>0)&(v>0)
    if not positive(p) or not active.iloc[-1] or active.tail(20).sum()<12 or active.tail(5).sum()<3: return None
    # 20 prior active slots; robust denominator, no synthetic volume spikes.
    prev=active.iloc[-21:-1]
    if prev.sum()<10: return None
    av=max(float(a.iloc[-21:-1][prev].median()),float(a.iloc[-21:-1].mean()))
    vv=max(float(v.iloc[-21:-1][prev].median()),float(v.iloc[-21:-1].mean()))
    if not positive(av) or not positive(vv) or av<100_000*unit: return None
    e={k:c.ewm(span=k,adjust=False,min_periods=min(k,30)).mean() for k in (5,10,20,60)}
    # EMA60 only with 60+ observations (no pretending a truncated EMA is a long MA).
    ma60=float(e[60].iloc[-1]) if len(d)>=60 else None
    macd=c.ewm(span=12,adjust=False).mean()-c.ewm(span=26,adjust=False).mean()
    hist=macd-macd.ewm(span=9,adjust=False).mean()
    change=c.diff()
    gain=change.clip(lower=0).ewm(alpha=1/14,adjust=False).mean().iloc[-1]
    loss=(-change.clip(upper=0)).ewm(alpha=1/14,adjust=False).mean().iloc[-1]
    rsi=100. if loss==0 and gain>0 else 50. if loss==0 else 100-100/(1+gain/loss)
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    atr=max(float(tr.tail(14).mean()),finite(tr.tail(14)[active.tail(14)].mean(),0))
    # Relative value of the prior three bars, not only the final spike.
    ratio_a=max(float(a.iloc[-1]/av),float(a.tail(3).mean()/av))
    ratio_v=max(float(v.iloc[-1]/vv),float(v.tail(3).mean()/vv))
    e5,e10,e20=(float(e[k].iloc[-1]) for k in (5,10,20))
    spread=(max(e5,e10,e20)-min(e5,e10,e20))/p*100
    full_spread=(max(e5,e10,e20,ma60)-min(e5,e10,e20,ma60))/p*100 if ma60 is not None else spread
    upper=max(0.,float(h.iloc[-1])-max(p,float(d.opening_price.iloc[-1])))
    wick=upper/max(float(h.iloc[-1]-l.iloc[-1]),1e-12)
    vw=finite(ratio(a.tail(min(12,len(a))).sum(),v.tail(min(12,len(v))).sum()))
    return {"df":d,"unit":unit,"close":p,"ema5":e5,"ema10":e10,"ema20":e20,"ema60":ma60,
            "ema5_up":bool(e[5].iloc[-1]>e[5].iloc[-3]),"ema20_up":bool(e[20].iloc[-1]>=e[20].iloc[-4]),
            "ema_spread":spread,"full_spread":full_spread,"upper_wick":wick,"rsi":float(rsi),"macd_up":bool(hist.iloc[-1]>hist.iloc[-2] and hist.iloc[-1]>hist.iloc[-4]),
            "ratio_a":ratio_a,"ratio_v":ratio_v,"amount":float(a.iloc[-1]),"atr":atr,"vwap":vw,
            "ret":float(100*(p/c.iloc[-2]-1)),"ret3":float(100*(p/c.iloc[-4]-1)),
            "ret12":float(100*(p/c.iloc[-13]-1)), "end":(d.ts.iloc[-1]+pd.Timedelta(minutes=unit)).isoformat()}

def v104_patterns(f):
    """Each pattern has its own causal prerequisite; no future-bar labels or shared daily veto."""
    if f is None: return []
    d=f["df"]; c=d.trade_price; h=d.high_price; l=d.low_price
    p=f["close"]; atr=f["atr"]; u=f["unit"]
    # Nearby pivot, prior range and confirmed higher lows, all strictly before/at the signal.
    recent_low=float(l.iloc[-4:-1].min()); early_low=float(l.iloc[-8:-4].min())
    hl=recent_low>=early_low*.999 and float(l.iloc[-1])>=recent_low*.997
    prior_high=float(h.iloc[-7:-1].max()); local_high=float(h.iloc[-4:-1].max())
    prior_range=100*(prior_high/float(l.iloc[-7:-1].min())-1)
    past_peak=float(h.iloc[-24:-7].max()); base_low=float(l.iloc[-13:-3].min())
    dd=100*(1-base_low/past_peak)
    near_ema=(min(float(l.iloc[-4:-1].min()),p)<=f["ema20"]*1.009 and p>=f["ema10"]*.998)
    # Initial impulse/EMA recovery is required; not a volume-only alert.
    rising=bool(p>float(c.iloc[-2]) and f["ema5_up"] and p>=f["ema10"])
    micro=bool(p>=float(c.iloc[-4:-1].max()) and p>=float(d.opening_price.iloc[-1]))
    if not (rising and micro and hl and positive(atr)): return []
    out=[]
    def add(kind,level,extra):
        # Structural recent low, not a manufactured minimum 1% stop.
        lo=min(float(l.iloc[-3:].min()),recent_low)
        if lo<=0 or level<=0: return
        support=max(lo,min(level,p*.9995))
        if support>=p: return
        out.append({"type":kind,"name":V104_PATTERNS[kind],"level":float(level),
                    "floor":float(support),"low":lo,"strength":25+int(extra),"higher_low":hl})
    # Price is close to the compressed range high, even before a full high break.
    if prior_range<= (2.8 if u<=5 else 4.0) and f["ema_spread"]<=1.6 and f["full_spread"]<=2.2 and .988<=p/prior_high<=1.018:
        add("squeeze",min(prior_high,f["ema10"]),5 if f["ema_spread"]<=.9 else 2)
    # Deep rebound after an earlier selloff: rising lows, short EMA recovery, no need to regain the old peak yet.
    if dd>=(2.0 if u<=5 else 3.0) and p/base_low<=1.075 and p<past_peak*1.005 and f["ema5"]>=f["ema10"]*.997:
        add("recovery",f["ema10"],5 if p>=f["ema20"] else 2)
    # Rising trend, controlled pullback to EMA area and subsequent higher low.
    if f["ema20_up"] and float(c.iloc[-20])<p and near_ema and p/f["ema20"]<=1.025:
        add("pullback",f["ema10"],5 if f["ema5"]>=f["ema10"]>=f["ema20"] else 2)
    # Prior high is broken/reclaimed but price is still close to the breakout level.
    pivot=float(h.iloc[-13:-2].max())
    if p>pivot and p/pivot<=1.018 and float(c.iloc[-2])<=pivot:
        add("rebreak",pivot,5)
    # Buy-pressure precursor requires real price structure and ongoing volume, not a single random tick.
    if f["ratio_a"]>=1.8 and f["ratio_v"]>=1.5 and f["ret3"]>0 and p/f["ema20"]<=1.025 and p>=local_high*.992:
        add("flow",f["ema10"],5 if f["ratio_a"]>=2.5 else 2)
    return out

def v104_context(d5,cut):
    d15=v104_resample(d5,cut,15); d60=v104_resample(d5,cut,60)
    f15=v104_features(d15,15)
    if len(d60)<4 or not (d60.ts.diff().dropna()==pd.Timedelta(hours=1)).all(): return f15,None
    if d60.actual.tail(4).sum()<24 or int(d60.actual.iloc[-1])<4: return f15,None
    c=d60.trade_price
    return f15,{"ret3h":float(100*(c.iloc[-1]/c.iloc[-4]-1)),
                "rising":bool(c.iloc[-1]>=c.iloc[-2]),"last_end":(d60.ts.iloc[-1]+pd.Timedelta(hours=1)).isoformat()}

def v104_pre(f5,f15):
    """Broad candidate selection; no requirement for a large completed 5m spike."""
    if f5 is None: return 0.
    p=f5["close"]
    if f5["ret"]>=3.0 or f5["ret3"]>=5 or f5["ret12"]>=10 or p/f5["ema20"]>1.035: return 0.
    patterns=v104_patterns(f5); slow=v104_patterns(f15)
    # A near-base/EMA setup can reach detailed 1m inspection before a full 5m breakout.
    near=p>=f5["ema10"]*.991 and f5["ema_spread"]<=2.2 and f5["ret3"]>=-.4
    if not pats_any(patterns,slow) and not (near and (f5["ratio_a"]>=1.1 or f5["macd_up"])): return 0.
    return 2*bool(patterns)+bool(slow)+min(3.,f5["ratio_a"])+int(f5["macd_up"])+int(f5["ema5_up"])+max(0,1-f5["ema_spread"]/2.2)

def pats_any(*groups):
    return any(bool(g) for g in groups)

def v104_turn(f):
    # completed lower timeframe confirms momentum; no need to chase a large reversal candle.
    return bool(f and f["ret"]>0 and f["ret"]<= (1.6 if f["unit"]==1 else 2.8)
                and f["close"]>=f["ema5"]*.998 and f["ema5_up"] and f["rsi"]<78
                and (f["macd_up"] or f["close"]>float(f["df"].high_price.iloc[-4:-1].max())))

def v104_score(f,pat,flow,book,relative,f15,ctx,p):
    r_a=f["ratio_a"]; r_v=f["ratio_v"]
    vol=(10 if r_a>=2.5 else 8 if r_a>=1.8 else 5 if r_a>=1.3 else 2)+(10 if r_v>=2.5 else 8 if r_v>=1.8 else 5 if r_v>=1.3 else 2)
    ma=5*int(f["ema5_up"])+5*int(p>=f["ema10"] and f["ema5"]>=f["ema10"]*.998)+5*int(p>=f["ema20"] and (f["ema20_up"] or f["ema_spread"]<=1.2))
    tape=5*int(bool(flow and flow.get("sample_reliable")))+5*int(bool(flow and flow.get("buy_share",0)>=.58))+5*int(bool(book and book["spread_pct"]<=.4 and book["ask_depth"]>=1_000_000))
    momentum=5*int(f["macd_up"])+5*int(43<=f["rsi"]<=70)
    # 5m BTC relative strength, with 15m/1H context as separate hard gates below.
    rel=10 if relative is not None and relative>=.5 else 8 if relative is not None and relative>=.1 else 5 if relative is not None and relative>=0 else 0
    parts={"structure":pat["strength"],"volume":vol,"ema":ma,"flow":tape,"momentum":momentum,"relative":rel}
    return sum(parts.values()),parts

def v104_plan(f,pat,f5,p):
    # Stop below actual setup lows; 1m method may use the contemporaneous nearby 5m low,
    # but does not force the stop to a desired percentage.
    lo=pat["low"]; atr=f["atr"]
    if f["unit"]==1:
        low5=float(f5["df"].low_price.iloc[-3:].min())
        if 0<low5<p: lo=min(lo,low5)
    stop=lo-max(atr*.2,p*.0005)
    floor=pat["floor"]
    if not 0<stop<floor<p: return None,"구조 지지/손절 충돌"
    if not .994<=p/f["close"]<=1.008: return None,"최신 종가 대비 진입가 이격"
    risk=1-stop*RR_SELL/(p*RR_BUY)
    if not RR_RISK_MIN<=risk<=RR_RISK_MAX: return None,"순손절폭 1~5% 범위 밖"
    # First observed local pivot resistance across setup and higher 5m history.
    resistance=[]
    for frame in (f["df"],f5["df"]):
        hs=list(map(float,frame.high_price.iloc[-65:-1]))
        for i in range(1,len(hs)-1):
            if hs[i]>=hs[i-1] and hs[i]>hs[i+1] and hs[i]>p:
                resistance.append(hs[i])
    if resistance:
        target=min(resistance)-atr*.10
        basis="관측 첫 저항 앞"
    else:
        target=p*RR_BUY*(1+2.5*risk)/RR_SELL
        basis="관측 상단 저항 없음 · 실험 2.5R 산식"
    rr,loss=rr_net(p,stop,target)
    if rr is None or rr<V104_RR: return None,"첫 저항까지 순손익비 2R 미만"
    cap=min(f["close"]*1.008,floor*1.024,rr_max_entry(stop,target,V104_RR),
            stop*RR_SELL/((1-RR_RISK_MAX)*RR_BUY))
    if p>cap+1e-10: return None,"신호 기준 진입 상한 초과"
    # Lower valid entry bound includes cost-adjusted minimum stop width and structural support.
    minimum=max(floor,stop*RR_SELL/((1-RR_RISK_MIN)*RR_BUY))
    if p<minimum-1e-10: return None,"최소 손절폭/지지선 불충족"
    plan={"entry":float(p),"stop":float(stop),"target1":float(target),"target2":None,
          "rr":float(rr),"risk_pct":100*loss,"reward_pct":100*(target*RR_SELL/(p*RR_BUY)-1),
          "target_basis":basis,"entry_max":float(cap),"entry_min":float(minimum)}
    return {"status":"current","current":plan,"support":float(floor),
            "live_price":float(p),"pattern":{"name":pat["name"],"type":pat["type"],
            "confirmed":True,"confirmed_at":f["end"],"level":pat["level"],"floor":float(floor),
            "max_price":float(cap),"min_rr":V104_RR}},None

def v104_evaluate(m,f1,f5,f15,ctx,tick,flow,book,btc5,now):
    """Three modes use identical fee/risk/target rules, but different pattern/confirmation timeframes."""
    result={}; reasons={}
    p=radar_live_price(tick,now)
    if p is None or f5 is None or f15 is None or ctx is None: return result,{"최신/상위봉 부족":1}
    n=pd.Timestamp(now)
    if (n-pd.Timestamp(f5["end"])).total_seconds()>RADAR_MAX_SIGNAL_AGE or (n-pd.Timestamp(f15["end"])).total_seconds()>18*60:
        return result,{"완료봉 유효시간 경과":1}
    if f1 and (n-pd.Timestamp(f1["end"])).total_seconds()>V104_LATEST_AGE: f1=None
    if f5["ret"]>=3 or f5["ret3"]>=5 or f5["ret12"]>=10 or p/f5["ema20"]>1.035 or not .994<=p/f5["close"]<=1.012 or (f5["upper_wick"]>.55 and f5["ret"]>=.8) or (f1 and (f1["ret"]>=1.8 or p/f1["ema20"]>1.028 or (f1["upper_wick"]>.55 and f1["ret"]>=.45))):
        return result,{"과열/추격 방지":1}
    if ctx["ret3h"]<-8 or (ctx["ret3h"]<-4 and not ctx["rising"]) or (f15["ret3"]<-2.5 and not f15["ema5_up"]):
        return result,{"상위시간봉 급락 진행":1}
    if not (flow and flow.get("sample_reliable") and flow["buy_share"]>=.55 and flow["recent_krw"]>=1_000_000
            and book and book["spread_pct"]<=.6 and book["ask_depth"]>=1_000_000 and book["bid_depth"]>=500_000):
        return result,{"체결/호가 실확인 부족":1}
    # Avoid tiny, illiquid comparisons even if a ratio is very high.
    if f5["amount"]<12_000_000: return result,{"5분 거래대금 부족":1}
    relative=f5["ret"]-btc5 if btc5 is not None else None
    if relative is None: return result,{"BTC 비교 미확인":1}
    for key,f,confirm in (("early1",f1,f1),("early5",f5,f1),("early15",f15,f5)):
        if f is None or not v104_turn(confirm):
            reasons[key+" 타이밍 미확인"]=1; continue
        if f["ratio_a"]<1.15 or f["ratio_v"]<1.1 or f["rsi"]>75 or not positive(f["vwap"]) or p<f["vwap"]*.997:
            reasons[key+" 거래량/RSI 미충족"]=1; continue
        pats=v104_patterns(f)
        if not pats:
            reasons[key+" 패턴 미확정"]=1; continue
        options=[]
        for pat in pats:
            score,parts=v104_score(f,pat,flow,book,relative,f15,ctx,p)
            if score<75: continue
            setup,why=v104_plan(f,pat,f5,p)
            if setup is None:
                reasons[key+" "+why]=1; continue
            grade="S" if score>=85 else "A"
            setup["pattern"].update({"grade":grade,"score":int(score),"mode":key})
            options.append({"market":m,"mode":key,"grade":grade,"score":int(score),"parts":parts,
                            "pattern":pat["name"],"pattern_type":pat["type"],"setup":setup,
                            "patterns":[x["name"] for x in pats],
                            "relative":relative,"ret5":f5["ret"],"ret1":f1["ret"] if f1 else None,
                            "vol_ratio":f["ratio_v"],"amount5":f5["amount"],"rsi":f["rsi"],
                            "buy_share":flow["buy_share"],"spread":book["spread_pct"],
                            "context":"1H 회복/상승" if ctx["rising"] else "1H 혼조/조정",
                            "confirmed_at":f["end"],"checked_at":now.isoformat(),
                            "base5_end":f5["end"],"timing_end":confirm["end"],"timing_unit":confirm["unit"]})
        if options:
            order={"recovery":5,"rebreak":4,"squeeze":3,"pullback":2,"flow":1}
            result[key]=max(options,key=lambda x:(x["score"],order[x["pattern_type"]],x["setup"]["current"]["rr"]))
        elif not any(k.startswith(key+" ") for k in reasons): reasons[key+" 점수 미달"]=1
    return result,reasons

def v104_is_new(old,row,now,paper=False):
    if old.get("stamp")==row["confirmed_at"]: return not paper and old.get("grade")=="A" and row["grade"]=="S"
    if old.get("grade")=="A" and row["grade"]=="S": return True
    cooldown=V104_PAPER_COOLDOWN if paper else V104_ALERT_COOLDOWN
    return int(now.timestamp())-int(old.get("at",0))>=cooldown

def v104_mark(row,now):
    return {"stamp":row["confirmed_at"],"grade":row["grade"],"at":int(now.timestamp()),"pattern":row["pattern"]}

def v104_message(row,siblings,now):
    pl=row["setup"]["current"]
    label="🔥" if row["grade"]=="S" else "🎯"
    mode_text=" / ".join(V104_MODES[k].split(" ")[1] for k in siblings if k!="early5")
    lines=[f'{label} UPBIT V10.4 | {row["grade"]}등급 {row["score"]}/100 | {now.strftime("%m/%d %H:%M")} KST',
           f'{row["market"][4:]} · {row["pattern"]} | 5m 구조 + 1m 타이밍',
           f'1분 {fnum(row["ret1"],2,"%")} / 5분 {row["ret5"]:+.2f}% | {row["context"]}',
           f'거래량 {row["vol_ratio"]:.1f}x · 5분 거래대금 {row["amount5"]/1e8:.2f}억 · 매수체결액 {100*row["buy_share"]:.0f}%',
           f'진입 참고 {rr_price_text(pl["entry"])}원 | 허용 상한 {rr_price_text(pl["entry_max"])}원',
           f'손절 {rr_price_text(pl["stop"])}원 (-{pl["risk_pct"]:.2f}%)',
           f'목표 {rr_price_text(pl["target1"])}원 (+{pl["reward_pct"]:.2f}%) | 순 {pl["rr"]:.2f}R',
           f'목표 기준: {pl["target_basis"]}']
    if mode_text: lines.append("다른 가상전략 동시 확인: "+mode_text)
    lines.append("점수는 확률 아님 · 가상검증 · 5분 감시/조회 지연 가능")
    return "\n".join(lines)


# ---- V10.6 REST snapshot research: no continuous tape, no new server ----
# Uses exactly the same 5m/1m candles, 200 trades and orderbook already fetched
# by the V10.5 rotating scanner. Thresholds are hypotheses for forward paper tests.

def v106_flow_sample(rows,now,market):
    """Actual signed KRW trade amount inside a KNOWN sampled interval.
    Never interpolate missing CVD or treat capped 200 trades as a full 60s/5m tape."""
    if not isinstance(rows,list) or not rows: return None
    end=pd.Timestamp(now).timestamp()*1000
    tape=[]; seen=set(); invalid=0
    for r in rows:
        if not isinstance(r,dict) or r.get("market",market)!=market:
            invalid+=1; continue
        ts,p,q=map(finite,(r.get("timestamp"),r.get("trade_price"),r.get("trade_volume")))
        side=r.get("ask_bid"); sid=r.get("sequential_id")
        if ts is None or not positive(p) or not positive(q) or side not in ("BID","ASK") or ts>end or sid is None:
            invalid+=1; continue
        if sid in seen: continue
        seen.add(sid); tape.append((ts,p*q,side))
    if not tape or invalid or end-max(x[0] for x in tape)>30_000: return None
    span=(end-min(x[0] for x in tape))/1000
    full60=span>=60
    recent=[x for x in tape if end-60_000<=x[0]<=end]
    # Capped high velocity tape can be used ONLY as a short sample (not a full minute).
    if len(recent)<10 or (not full60 and not (len(rows)>=200 and len(recent)>=30 and span>=15)): return None
    amount=sum(x[1] for x in recent); buys=sum(x[1] for x in recent if x[2]=="BID")
    if not positive(amount): return None
    full5=span>=300
    prev=[x for x in tape if end-300_000<=x[0]<end-60_000]
    prior_delta=sum(x[1] if x[2]=="BID" else -x[1] for x in prev) if full5 else None
    prior_total=sum(x[1] for x in prev) if full5 else None
    return {"buy_share":buys/amount,"cvd_krw":2*buys-amount,"amount":amount,"count":len(recent),
            "coverage_sec":min(60.,span),"full60":full60,"full5":full5,
            "prior_delta":prior_delta,"prior_total":prior_total,
            "label":"최근 60초" if full60 else f"최근 {span:.0f}초 표본",
            "checked_at":pd.Timestamp(now).isoformat()}


def v106_regime(btc_f5,returns,checked_count):
    """Completed 5m bars -> BTC 15m/60m and sampled altcoin breadth, not market-wide certainty."""
    n=len(returns); minimum=max(20,math.ceil(checked_count*.25))
    if not btc_f5 or n<minimum:
        return {"name":"표본 부족","sample":n,"checked":checked_count,"breadth":None,"btc15":None,"btc60":None}
    r15=finite(btc_f5.get("ret3")); r60=finite(btc_f5.get("ret12"))
    if r15 is None or r60 is None:
        return {"name":"BTC 기준 부족","sample":n,"checked":checked_count,"breadth":None,"btc15":None,"btc60":None}
    breadth=sum(x>0 for x in returns)/n
    if r15<=-.6 or r60<=-1.5 or (r15<=-.15 and breadth<.30): name="하락 경계"
    elif r15>=.25 and r60>=0 and breadth>=.55: name="상승 우세"
    else: name="혼조"
    return {"name":name,"sample":n,"checked":checked_count,"breadth":breadth,"btc15":r15,"btc60":r60}


def v106_vwap(d):
    v=float(d.candle_acc_trade_volume.sum()); a=float(d.candle_acc_trade_price.sum())
    return a/v if positive(v) and positive(a) else None


def v106_patterns(f,flow=None):
    """Closed 1m or 5m structures, actual trade bars only.
    VWAP is rolling 30m (1m bars) / 150m (5m bars), not session VWAP."""
    if not f or len(f["df"])<32: return []
    d=f["df"]; z=d.iloc[-30:]; active=z.candle_acc_trade_price>0
    if int(active.sum())<24 or not bool(active.iloc[-5:].all()): return []
    c=z.trade_price; h=z.high_price; l=z.low_price
    p=float(c.iloc[-1]); o=float(z.opening_price.iloc[-1])
    if not p>float(c.iloc[-2]) or p<=o: return []
    out=[]
    def add(kind,name,level,low,points):
        if 0<low<p and 0<level<=p:
            out.append({"type":kind,"name":name,"floor":float(level),"low":float(low),
                        "strength":points,"confirmed_at":f["end"]})
    # Prior low established before the latest four bars. A wick through it followed by recovery.
    baseline=float(l.iloc[-23:-4][active.iloc[-23:-4]].min())
    swept=float(l.iloc[-4:].min())
    if positive(baseline) and swept<baseline*.9985 and 1.0005<=p/baseline<=1.02 and p/swept<=1.045:
        add("sweep106","전저점 스윕 회복",baseline,swept,4)
    vw=v106_vwap(z); prev=v106_vwap(z.iloc[:-1])
    if positive(vw) and positive(prev) and float(c.iloc[-5:-1].min())<prev*.999 and 1.0005<=p/vw<=1.02:
        add("vwap106","VWAP 회복",vw,float(l.iloc[-6:].min()),3)
    # A real CVD divergence needs both endpoints of the preceding four-minute
    # sample; capped tape is confirmation only, never labeled divergence.
    if f["unit"]==1 and flow and flow.get("full5") and positive(flow.get("prior_total")):
        pressure=flow["prior_delta"]/flow["prior_total"]
        prev_ret=100*(float(c.iloc[-2])/float(z.opening_price.iloc[-5])-1)
        micro=float(h.iloc[-4:-1].max())
        if -.03*100<=prev_ret<=.30 and pressure>=.10 and p>micro and p/micro<=1.012:
            add("cvd106","CVD 수급 괴리 회복",micro,float(l.iloc[-6:].min()),3)
    # Ordinary squeeze/retest are independent of guessed volume direction.
    prior=z.iloc[-16:-1]; top=float(prior.high_price.max()); low=float(prior.low_price.min())
    if top/low<=1.025 and 1<p/top<=1.012:
        add("squeeze106","변동폭 수렴 돌파",top,low,2)
    top=float(h.iloc[-26:-8].max())
    if any(c.iloc[-8:-3]>top*1.001) and any((l.iloc[-3:]>=top*.995)&(l.iloc[-3:]<=top*1.005)) and 1.001<=p/top<=1.02:
        add("retest106","전고점 재지지",top,float(l.iloc[-4:].min()),2)
    return out


def v106_pre(f5):
    if not f5 or f5["ret"]>=3 or f5["ret3"]>=5 or f5["ret12"]>=10: return 0.
    v=v106_vwap(f5["df"].iloc[-30:]); p=f5["close"]
    if not positive(v): return 0.
    pats=v106_patterns(f5)
    # 5m near-VWAP or emerging rebound can reach the 1m pass even when old
    # V10.4 MA/RSI prefilter failed. Still prefer real liquidity and no chase.
    near=.985<=p/v<=1.02 and f5["ret3"]>=-.7 and (f5["ratio_a"]>=1.1 or f5["ema5_up"])
    if not pats and not near: return 0.
    if f5["amount"]<5_000_000: return 0.
    return 2*bool(pats)+min(3.,f5["ratio_a"])+int(f5["ema5_up"])+int(near)


def v106_resistance(f1,f5,p):
    levels=[]
    for f in (f1,f5):
        if not f: continue
        d=f["df"].iloc[-100:]
        h=list(map(float,d.high_price)); act=list(d.candle_acc_trade_price>0)
        # Wing=2, confirmed with actual bars; no look-ahead past the last closed bar.
        for i in range(2,len(h)-2):
            if all(act[i-2:i+3]) and h[i]>p and h[i]>=max(h[i-2:i+3]) and h[i]>max(h[i-2],h[i+2]):
                levels.append(h[i])
    return min(levels) if levels else None


def v106_setup(f1,f5,pat,p):
    floor=pat["floor"]; stop=pat["low"]-max(pat["low"]*.0015,f1["atr"]*.15)
    if not 0<stop<floor<p or not .995<=p/f1["close"]<=1.005:
        return {}, "지지/최신 가격 구조 미충족"
    first=v106_resistance(f1,f5,p)
    if not positive(first): return {}, "실제 관측 저항 없음"
    ceiling=first-max(f1["atr"]*.10,first*.001)
    maxrr,risk=rr_net(p,stop,ceiling)
    if maxrr is None or not RR_RISK_MIN<=risk<=RR_RISK_MAX: return {}, "순손절폭 1~5% 미충족 또는 저항 근접"
    plans={}
    for kind,r in V106_RATIOS.items():
        target=(p*RR_BUY+r*(p*RR_BUY-stop*RR_SELL))/RR_SELL
        if target>ceiling+1e-10: continue
        cap=min(f1["close"]*1.005,floor*1.025,rr_max_entry(stop,ceiling,r),stop*RR_SELL/((1-RR_RISK_MAX)*RR_BUY),p*1.005)
        lower=max(floor,stop*RR_SELL/((1-RR_RISK_MIN)*RR_BUY),p*.995)
        if not lower<=p<=cap: continue
        grade="S" if kind=="flow3" else "A" if kind=="flow2" else "B"
        plan={"entry":p,"stop":stop,"target1":target,"target2":None,"rr":r,
              "risk_pct":100*risk,"reward_pct":100*(target*RR_SELL/(p*RR_BUY)-1),
              "entry_max":cap,"entry_min":lower,"target_basis":"관측 첫 저항 앞",
              "resistance":first,"target_cap":ceiling,"space_rr":maxrr}
        plans[kind]={"status":"current","current":plan,"support":floor,"live_price":p,
                     "pattern":{**pat,"confirmed":True,"max_price":cap,"min_rr":r,"grade":grade,
                                "mode":kind,"comparison_id":pat["confirmed_at"]}}
    return plans, None if plans else "첫 저항까지 순 1.5R 공간 부족"


def v106_evaluate(m,f1,f5,f15,ctx,tick,sample,book,regime,now):
    """Independent new setup; old radar still tested under its original rules."""
    p=radar_live_price(tick,now)
    if m in V104_STABLE or p is None or not f1 or not f5 or not f15 or not ctx:
        return None,"최신/상위봉 부족"
    n=pd.Timestamp(now)
    if not (0<=(n-pd.Timestamp(f1["end"])).total_seconds()<=V104_LATEST_AGE and
            0<=(n-pd.Timestamp(f5["end"])).total_seconds()<=RADAR_MAX_SIGNAL_AGE):
        return None,"완료봉 유효시간 경과"
    pats=v106_patterns(f1,sample)
    diagnostic={"market":m,"patterns":[x["name"] for x in pats],
                "checked_at":now.isoformat(),"regime":regime.get("name")}
    if not pats: return diagnostic,"확정 1분 구조 없음"
    if regime.get("name") not in ("상승 우세","혼조"): return diagnostic,"시장 국면 보류"
    if (f5["ret"]>=3 or f5["ret3"]>=5 or f5["ret12"]>=10 or f1["ret"]>=1.8
            or p/f5["ema20"]>1.035 or p/f1["ema20"]>1.028 or not .995<=p/f1["close"]<=1.005
            or f1["upper_wick"]>.55 or (ctx["ret3h"]<-4 and not ctx["rising"])):
        return diagnostic,"과열/상위 급락 추격 방지"
    if not (sample and sample["buy_share"]>=.60 and sample["cvd_krw"]>0 and sample["amount"]>=1_000_000):
        return diagnostic,"CVD/매수 체결 표본 부족"
    if not book or book["spread_pct"]>.5 or min(book["bid_depth"],book["ask_depth"])<1_000_000:
        return diagnostic,"최신 호가/잔량 부족"
    if f5["amount"]<12_000_000 or f5["ratio_a"]<1.2 or f1["ratio_a"]<1.1:
        return diagnostic,"거래대금 증가 부족"
    relative=f5["ret3"]-regime["btc15"]
    if relative<0: return diagnostic,"BTC 대비 상대강도 부족"
    opts=[]
    for pat in pats:
        # During mixed market prefer recovery setups; trend entries require positive local return.
        if regime["name"]=="혼조" and pat["type"] in ("squeeze106","retest106") and f5["ret3"]<0:
            continue
        plans,why=v106_setup(f1,f5,pat,p)
        if plans:
            opts.append((len(plans),pat["strength"],max(s["current"]["space_rr"] for s in plans.values()),pat,plans))
    if not opts: return diagnostic,"관측 저항/손절폭 1~5%/1.5R 동시 미충족"
    _,_,_,pat,plans=max(opts,key=lambda x:x[:3])
    for st in plans.values():
        st["pattern"]["comparison_id"]=f'{m}:{pat["confirmed_at"]}:{pat["type"]}'
    return {**diagnostic,"pattern":pat["name"],"pattern_type":pat["type"],"plans":plans,
            "grade":"S" if "flow3" in plans else "A" if "flow2" in plans else "B",
            "confirmed_at":pat["confirmed_at"],"base5_end":f5["end"],"timing_end":f1["end"],"timing_unit":1,
            "relative":relative,"sample":sample,"spread":book["spread_pct"],"rvol":f5["ratio_a"]},None


def v106_bracket_check(row,entry):
    """At the actual later simulated 1m close, keep stop and observed ceiling
    fixed and recompute EXACT 1.5/2/3R target. No backfilled entry."""
    st=row.get("rr_strategy") or {}; pat=st.get("pattern") or {}; plan=st.get("current") or {}
    mode=pat.get("mode"); r=V106_RATIOS.get(mode)
    ref=finite(st.get("live_price")); floor=finite(st.get("support")); stop=finite(plan.get("stop"))
    ceiling=finite(plan.get("target_cap")); first=finite(plan.get("resistance")); cap=finite(pat.get("max_price"))
    if (r is None or not pat.get("confirmed") or plan.get("target_basis")!="관측 첫 저항 앞"
            or not all(positive(x) for x in (entry,ref,floor,stop,ceiling,first,cap)) or ceiling>=first):
        return None,"실제 저항/확정 구조 미확인"
    if abs(entry/ref-1)>.005+1e-10 or not floor<entry<=cap+1e-10 or stop>=floor:
        return None,"신호가 ±0.5%/지지·상한 미충족"
    rr,risk=rr_net(entry,stop,ceiling)
    if rr is None or rr<r-1e-9 or not RR_RISK_MIN-1e-9<=risk<=RR_RISK_MAX+1e-9:
        return None,"순손절폭/관측 저항 손익비 재검증 실패"
    target=(entry*RR_BUY+r*(entry*RR_BUY-stop*RR_SELL))/RR_SELL
    if target>ceiling+1e-9: return None,"목표가 첫 저항 초과"
    return (stop,target,None),None


def v106_main_plan(row,px):
    if row.get("grade")!="S" or not positive(px): return None
    st=row.get("plans",{}).get("flow3")
    if not st: return None
    bracket,_=v106_bracket_check({"rr_strategy":st},px)
    if not bracket: return None
    stop,target,_=bracket; rr,risk=rr_net(px,stop,target)
    p=st["current"]
    return {**p,"entry":px,"stop":stop,"target1":target,"rr":rr,"risk_pct":100*risk,
            "reward_pct":100*(target*RR_SELL/(px*RR_BUY)-1)}


def v106_comparison_report(state):
    """Matched CLOSED cohort only: same candidate, same fill time and price in all three arms."""
    groups={}
    for k in V106_RATIOS:
        rows=state.get("accounts",{}).get(k,{}).get("closed",[])
        groups[k]={(z.get("comparison_id"),z.get("entry_at"),z.get("entry")):z
                   for z in rows if z.get("comparison_id")}
    shared=set.intersection(*(set(x) for x in groups.values()))
    lines=[f"🔬 순손익비 비교 | 동일 진입·3계좌 모두 종료 {len(shared)}건"]
    for k,r in V106_RATIOS.items():
        rows=[groups[k][x] for x in shared]
        if not rows: lines.append(f"{r:g}R | 공통 종료 표본 없음"); continue
        pnl=sum(x["pnl"] for x in rows); wins=sum(x["pnl"]>0 for x in rows)
        rv=[finite(x.get("r_multiple")) for x in rows]; rv=[x for x in rv if x is not None]
        lines.append(f"{r:g}R | 승률 {100*wins/len(rows):.1f}% | 순 {pnl:+,.0f}원 | 거래당 {pnl/len(rows):+,.0f}원"+(f" | 평균 {sum(rv)/len(rv):+.2f}R" if rv else ""))
    lines.append("개별 계좌는 1.5/2R만 가능한 후보도 포함. 공통 표본은 모두 종료한 동일 진입만 비교(미종료 제외).")
    return "\n".join(lines)



# V10.8: paper-only experiments, sharing exactly the existing REST sample/detail budget.
# All four arms use one chosen price structure; only the declared factors differ.
def v108_setup(f1,f5,pat,p):
    floor=pat["floor"]; stop=pat["low"]-max(pat["low"]*.0015,f1["atr"]*.15)
    if not 0<stop<floor<p or not .995<=p/f1["close"]<=1.005:
        return {},"지지/최신 가격 구조 미충족",{k:"지지/최신 가격 구조 미충족" for k in V108_MODES}
    first=v106_resistance(f1,f5,p)
    if not positive(first): return {},"실제 관측 저항 없음",{k:"실제 관측 저항 없음" for k in V108_MODES}
    ceiling=first-max(f1["atr"]*.10,first*.001)
    maxrr,risk=rr_net(p,stop,ceiling)
    if maxrr is None: return {},"관측 저항 근접",{k:"관측 저항 근접" for k in V108_MODES}
    plans={}; reasons={}
    for kind,rule in V108_RULES.items():
        r,amount,risk_min=rule["rr"],rule["amount"],rule["risk_min"]
        if f5["amount"]<amount:
            reasons[kind]="5분 거래대금 부족"; continue
        if not risk_min-1e-9<=risk<=RR_RISK_MAX+1e-9:
            reasons[kind]=f"순손절폭 {risk_min*100:g}~5% 미충족"; continue
        target=(p*RR_BUY+r*(p*RR_BUY-stop*RR_SELL))/RR_SELL
        if target>ceiling+1e-10: reasons[kind]="첫 저항까지 순손익비 부족"; continue
        cap=min(f1["close"]*1.005,floor*1.025,rr_max_entry(stop,ceiling,r),stop*RR_SELL/((1-RR_RISK_MAX)*RR_BUY),p*1.005)
        lower=max(floor,stop*RR_SELL/((1-risk_min)*RR_BUY),p*.995)
        if not lower-1e-9<=p<=cap+1e-9: reasons[kind]="진입 허용 범위 미충족"; continue
        grade="A" if r>=2 else "B"
        plan={"entry":p,"stop":stop,"target1":target,"target2":None,"rr":r,
              "risk_pct":100*risk,"reward_pct":100*(target*RR_SELL/(p*RR_BUY)-1),
              "entry_max":cap,"entry_min":lower,"target_basis":"관측 첫 저항 앞",
              "resistance":first,"target_cap":ceiling,"space_rr":maxrr}
        plans[kind]={"status":"current","current":plan,"support":floor,"live_price":p,
                     "pattern":{**pat,"confirmed":True,"max_price":cap,"min_rr":r,"grade":grade,
                                "mode":kind,"comparison_id":pat["confirmed_at"]}}
        reasons[kind]="통과"
    return plans,None if plans else "관측 저항/손절폭/거래대금 동시 미충족",reasons


def v108_evaluate(m,f1,f5,f15,ctx,tick,sample,book,regime,now):
    """Same market/structure guards as V10.6; ONLY experimental thresholds differ."""
    p=radar_live_price(tick,now)
    if m in V104_STABLE or p is None or not f1 or not f5 or not f15 or not ctx:
        return None,"최신/상위봉 부족"
    n=pd.Timestamp(now)
    if not (0<=(n-pd.Timestamp(f1["end"])).total_seconds()<=V104_LATEST_AGE and
            0<=(n-pd.Timestamp(f5["end"])).total_seconds()<=RADAR_MAX_SIGNAL_AGE):
        return None,"완료봉 유효시간 경과"
    pats=v106_patterns(f1,sample)
    diagnostic={"market":m,"patterns":[x["name"] for x in pats],"checked_at":now.isoformat(),"regime":regime.get("name")}
    if not pats: return diagnostic,"확정 1분 구조 없음"
    if regime.get("name") not in ("상승 우세","혼조"): return diagnostic,"시장 국면 보류"
    if (f5["ret"]>=3 or f5["ret3"]>=5 or f5["ret12"]>=10 or f1["ret"]>=1.8
            or p/f5["ema20"]>1.035 or p/f1["ema20"]>1.028 or not .995<=p/f1["close"]<=1.005
            or f1["upper_wick"]>.55 or (ctx["ret3h"]<-4 and not ctx["rising"])):
        return diagnostic,"과열/상위 급락 추격 방지"
    if not (sample and sample["buy_share"]>=.55 and sample["cvd_krw"]>0 and sample["amount"]>=1_000_000):
        return diagnostic,"CVD/매수 체결 표본 부족"
    if not book or book["spread_pct"]>.5 or min(book["bid_depth"],book["ask_depth"])<1_000_000:
        return diagnostic,"최신 호가/잔량 부족"
    if f5["amount"]<8_000_000 or f5["ratio_a"]<1.1 or f1["ratio_a"]<1.0:
        return diagnostic,"거래대금 증가 부족"
    relative=f5["ret3"]-regime["btc15"]
    if relative<-.2-1e-9: return diagnostic,"BTC 대비 상대강도 -0.2%p 미만"
    opts=[]; failures={k:set() for k in V108_MODES}
    for pat in pats:
        if regime["name"]=="혼조" and pat["type"] in ("squeeze106","retest106") and f5["ret3"]<0:
            continue
        plans,why,arm_reasons=v108_setup(f1,f5,pat,p)
        for k,reason in arm_reasons.items(): failures[k].add(reason)
        if plans:
            # One shared pattern per market. Prefer more comparable arms and stronger structures.
            opts.append((len(plans),pat["strength"],max(s["current"]["space_rr"] for s in plans.values()),pat,plans,arm_reasons))
    if not opts:
        diagnostic["arm_reasons"]={k:" / ".join(sorted(v)) if v else "혼조시장 패턴 확인 대기" for k,v in failures.items()}
        return diagnostic,"관측 저항/손절폭/손익비 동시 미충족"
    _,_,_,pat,plans,arm_reasons=max(opts,key=lambda x:x[:3])
    for st in plans.values():
        st["pattern"]["comparison_id"]=f'{m}:{pat["confirmed_at"]}:{pat["type"]}'
    return {**diagnostic,"pattern":pat["name"],"pattern_type":pat["type"],"plans":plans,
            "arm_reasons":arm_reasons,"grade":"A" if any(V108_RULES[k]["rr"]>=2 for k in plans) else "B",
            "confirmed_at":pat["confirmed_at"],"base5_end":f5["end"],"timing_end":f1["end"],"timing_unit":1,
            "relative":relative,"sample":sample,"spread":book["spread_pct"],"rvol":f5["ratio_a"]},None


def v108_bracket_check(row,entry):
    st=row.get("rr_strategy") or {}; pat=st.get("pattern") or {}; plan=st.get("current") or {}
    rule=V108_RULES.get(pat.get("mode"))
    ref=finite(st.get("live_price")); floor=finite(st.get("support")); stop=finite(plan.get("stop"))
    ceiling=finite(plan.get("target_cap")); first=finite(plan.get("resistance")); cap=finite(pat.get("max_price"))
    if (not rule or not pat.get("confirmed") or plan.get("target_basis")!="관측 첫 저항 앞"
            or not all(positive(x) for x in (entry,ref,floor,stop,ceiling,first,cap)) or ceiling>=first):
        return None,"실제 저항/확정 구조 미확인"
    if abs(entry/ref-1)>.005+1e-10 or not floor<entry<=cap+1e-10 or stop>=floor:
        return None,"신호가 ±0.5%/지지·상한 미충족"
    r=rule["rr"]; rr,risk=rr_net(entry,stop,ceiling)
    if rr is None or rr<r-1e-9 or not rule["risk_min"]-1e-9<=risk<=RR_RISK_MAX+1e-9:
        return None,f'순손절폭 {rule["risk_min"]*100:g}~5%/관측 저항 {r:g}R 재검증 실패'
    target=(entry*RR_BUY+r*(entry*RR_BUY-stop*RR_SELL))/RR_SELL
    if target>ceiling+1e-9: return None,"목표가 첫 저항 초과"
    return (stop,target,None),None


def v108_comparison_report(state,audit=None):
    accounts=state.get("accounts",{})
    lines=["🧪 V10.8 완화 전략 비교 (가상매매 전용)"]
    for key,name in V108_MODES.items():
        a=accounts.get(key,{}); closed=a.get("closed",[])
        n=len(closed); wins=sum(z["pnl"]>0 for z in closed)
        net=sum(z["pnl"] for z in closed)
        recs=[r for r in (audit or {}).values() if r.get("strategy")==key]
        filled=sum(r.get("status")=="filled" for r in recs)
        waiting=sum(r.get("status")=="pending" for r in recs)
        missed=sum(r.get("status") in ("expired","rejected","unknown") for r in recs)
        lines.append(f'{name} | 종료 {n} | '+(f'승률 {100*wins/n:.1f}% | 순 {net:+,.0f}원 | 평균손익 {net/n:+,.0f}원' if n else "성과 표본 없음"))
        if recs: lines.append(f'  최근 장부: 신호 {len(recs)} / 체결 {filled} / 대기 {waiting} / 제외·만료 {missed}')
    def matching(key):
        return {(z.get("comparison_id"),z.get("entry_at"),z.get("entry")):z
                for z in accounts.get(key,{}).get("closed",[]) if z.get("comparison_id")}
    for first,second,label in (("relax15","relax2","손익비 1.5R/2R"),("flow2","relax2","엄격/완화 2R"),
                              ("relax2","lowvol2","거래대금 1,200만/800만"),("relax2","tightstop2","최소 손절 1%/0.7%")):
        a,b=matching(first),matching(second)
        keys=sorted(set(a)&set(b))
        if keys:
            x=sum(a[k]["pnl"] for k in keys); y=sum(b[k]["pnl"] for k in keys)
            lines.append(f'{label} | 동일 진입 양쪽 종료 {len(keys)}건 | {x:+,.0f}원 / {y:+,.0f}원')
        else: lines.append(f'{label} | 공통 종료 없음')
    lines.append("완화 55% 매수·1m 1.0x·5m 1.1x·BTC -0.2%p 허용. 거래대금·최소 손절은 각각 한 가지씩 비교. 기존 S/호가/과열/±0.5% 유지.")
    lines.append("신호 후 +5분 이후 완료봉 가격 재검증 · 15분 유효 · 90분 만기. 공통 표본은 동일 가격·시간·패턴으로 양쪽 종료한 경우만 비교. 50건 미만 성과 단정 금지.")
    return "\n".join(lines)


def radar104_run(no_telegram=False,fast_entry=False,relaxed=False):
    """One rotating 5m scan, detail budget shared by legacy and new strategies."""
    now=datetime.now(TZ); cut=pd.Timestamp(now).tz_convert("UTC").floor("5min")
    state=watch_state_load(); legacy=state.setdefault("radar",{"alerts":{}})
    perf=radar_perf_init(legacy)
    hist=state.setdefault("radar104",{"schema":1,"alerts":{},"papers":{}})
    if hist.get("schema")!=1 or not isinstance(hist.get("alerts"),dict) or not isinstance(hist.get("papers"),dict):
        raise ValueError("V10.4 레이더 이력 오류")
    clean,volume_only,blocked=v104_market_list()
    if not clean: raise APIError("신규 레이더 거래 가능 목록 확인 실패")
    eligible=sorted(set(clean+volume_only)); clean=set(clean); volume_only=set(volume_only)
    last=hist.get("last_examined")
    if last in eligible:
        i=eligible.index(last)+1; eligible=eligible[i:]+eligible[:i]
    if "KRW-BTC" in eligible: eligible.remove("KRW-BTC"); eligible.insert(0,"KRW-BTC")
    t0=time.monotonic(); candidates={}; old_candidates={}; research={}; research_rows={}; research_notes={}; relaxed_rows={}; relaxed_notes={}; breadth=[]; btc_frame=None; cautions=[]; reasons={}; queried=valid=0; btc5=None; last=None; errors=0
    print(f"🚀 UPBIT V10.6 통합 급등·반등 | 대상 {len(eligible)} | 거래량 경보 관찰 {len(volume_only)} | 기타 제외 {len(blocked)}",flush=True)
    for m in eligible:
        if time.monotonic()-t0>V104_SCAN_BUDGET or errors>=5: break
        queried+=1
        if m!="KRW-BTC": last=m
        try:
            d5,short=v104_frame(m,cut,5,120)
            oldf,_=radar_features(short,cut)
            f5=v104_features(d5,5)
            if oldf and m=="KRW-BTC": btc5=oldf["ret5"]
            old_stage=radar_pre_stage(oldf) if oldf else None
            if f5:
                valid+=1
                f15,ctx=v104_context(d5,cut)
                pre=v104_pre(f5,f15) if f15 and ctx else 0
            else: f15=ctx=None; pre=0
            if f5 and m in clean:
                if m=="KRW-BTC": btc_frame=f5
                else:
                    breadth.append(f5["ret3"])
                    new_pre=v106_pre(f5)
                    if new_pre and f15 and ctx: research[m]=(new_pre,f5,f15,ctx)
            if m in volume_only:
                if pre or old_stage: cautions.append(m)
                errors=0; continue  # no live signal or paper even if score would qualify
            if pre and m!="KRW-BTC": candidates[m]=(pre,f5,f15,ctx)
            if old_stage: old_candidates[m]=(oldf,old_stage)
            errors=0
        except Exception as e:
            if isinstance(e,APIError) and "IP 차단" in str(e): raise
            errors+=1; reasons["API/봉 확인 실패"]=reasons.get("API/봉 확인 실패",0)+1
        if queried%100==0: print(f"레이더 조회 {queried}/{len(eligible)}",flush=True)
    # Reserve slots for both methods; remainder ordered by the early setup, legacy comparator second.
    ranked=sorted(candidates,key=lambda m:candidates[m][0],reverse=True)
    oldrank=sorted(old_candidates,key=lambda m:({"early":4,"prep":3,"hot":2,"flow":1}[old_candidates[m][1]],
                        old_candidates[m][0]["amount_ratio"]),reverse=True)
    newrank=sorted(research,key=lambda m:research[m][0],reverse=True)
    regime=v106_regime(btc_frame,breadth,max(0,queried-1))
    # Allow new setup detail without increasing request count or starving old strategies.
    chosen=list(dict.fromkeys(ranked[:10]+newrank[:8]+oldrank[:7]+ranked+oldrank+newrank))[:V104_DETAIL_LIMIT]
    print(f"5m 검사 {queried}/{len(eligible)} | 다중시간봉 유효 {valid} | 신규 후보 {len(ranked)} | 구 레이더 {len(oldrank)} | 상세 {len(chosen)}",flush=True)
    print(f"V10.6 수급 후보 {len(newrank)} | 시장 {regime['name']} | 유효 표본 {regime['sample']}/{regime['checked']}",flush=True)
    detailed=0; allrows={}; oldrows=[]; t1=time.monotonic()
    for m in chosen:
        if time.monotonic()-t1>V104_DETAIL_BUDGET or (pd.Timestamp(datetime.now(TZ))-cut).total_seconds()>RADAR_MAX_SIGNAL_AGE: break
        detailed+=1
        try:
            dt=datetime.now(TZ); cut1=pd.Timestamp(dt).tz_convert("UTC").floor("min")
            d1,_=v104_frame(m,cut1,1,72)
            f1=v104_features(d1,1)
            trades=api("/trades/ticks",{"market":m,"count":200})
            flow_at=datetime.now(TZ); flow=radar_trade_flow(trades,flow_at,m)
            ob=api("/orderbook",{"markets":m,"count":10})
            tick=ticker_map([m]).get(m); checked=datetime.now(TZ)
            sample=v106_flow_sample(trades,flow_at,m)
            if (checked-flow_at).total_seconds()>20: flow=None; sample=None
            book=radar_book(ob[0] if ob else None,checked)
            if m in old_candidates:
                f,stage=old_candidates[m]
                minute={"ret1":f1["ret"],"candle_end":f1["end"]} if f1 else None
                old=radar_finalize(m,{**f,"relative5":f["ret5"]-btc5 if btc5 is not None else None},stage,tick,flow,book,checked,minute)
                if old: oldrows.append(old)
            if m in candidates:
                _,f5,f15,ctx=candidates[m]
                modes,why=v104_evaluate(m,f1,f5,f15,ctx,tick,flow,book,btc5,checked)
                if modes: allrows[m]=modes
                for k,n in why.items(): reasons[k]=reasons.get(k,0)+n
            if m in research:
                _,f5,f15,ctx=research[m]
                result,why=v106_evaluate(m,f1,f5,f15,ctx,tick,sample,book,regime,checked)
                if result and result.get("plans"): research_rows[m]=result
                if result: research_notes[m]=result
                if why:
                    reasons["수급 "+why]=reasons.get("수급 "+why,0)+1
                    research_notes.setdefault(m,{"market":m,"checked_at":checked.isoformat()})["reason"]=why
                if relaxed:
                    try:
                        result,why=v108_evaluate(m,f1,f5,f15,ctx,tick,sample,book,regime,checked)
                        if result and result.get("plans"): relaxed_rows[m]=result
                        if result: relaxed_notes[m]=result
                        if why:
                            reasons["완화 "+why]=reasons.get("완화 "+why,0)+1
                            relaxed_notes.setdefault(m,{"market":m,"checked_at":checked.isoformat()})["reason"]=why
                    except Exception:
                        reasons["완화 계산 실패"]=reasons.get("완화 계산 실패",0)+1
        except Exception as e:
            if isinstance(e,APIError) and "IP 차단" in str(e): raise
            reasons["상세 확인 실패"]=reasons.get("상세 확인 실패",0)+1
    final=datetime.now(TZ)
    def fresh(r,at=final): return 0<=(pd.Timestamp(at)-pd.Timestamp(r["checked_at"])).total_seconds()<=90
    def fresh_new(r,at=final):
        stamp=pd.Timestamp(at)
        return (fresh(r,at) and 0<=(stamp-pd.Timestamp(r["base5_end"])).total_seconds()<=RADAR_MAX_SIGNAL_AGE
                and 0<=(stamp-pd.Timestamp(r["timing_end"])).total_seconds()<=(V104_LATEST_AGE if r["timing_unit"]==1 else RADAR_MAX_SIGNAL_AGE))
    allrows={m:{k:r for k,r in modes.items() if fresh_new(r)} for m,modes in allrows.items()}
    allrows={m:x for m,x in allrows.items() if x}
    research_rows={m:r for m,r in research_rows.items() if fresh_new(r) and
                   0<=(pd.Timestamp(final)-pd.Timestamp(r["sample"]["checked_at"])).total_seconds()<=60}
    relaxed_rows={m:r for m,r in relaxed_rows.items() if fresh_new(r) and
                   0<=(pd.Timestamp(final)-pd.Timestamp(r["sample"]["checked_at"])).total_seconds()<=60}
    oldrows=[r for r in oldrows if fresh(r) and (pd.Timestamp(final)-pd.Timestamp(r["candle_end"])).total_seconds()<=RADAR_MAX_SIGNAL_AGE]
    # Legacy comparator continues, but noisy prep/hot/flow never go to the main room.
    paper_rows=[{"market":r["market"],"rr_strategy":{"strategy_plans":{"radar":r["paper_setup"]}}}
                for r in oldrows if r.get("paper_setup")]
    paper_marks=[]
    for m,modes in allrows.items():
        plans={}
        for k,row in modes.items():
            if v104_is_new(hist["papers"].get(m,{}).get(k,{}),row,final,True):
                plans[k]=row["setup"]; paper_marks.append((m,k,row))
        if plans: paper_rows.append({"market":m,"rr_strategy":{"strategy_plans":plans}})
    # New comparison arms share one candidate; same v93 queue/state filenames.
    for m,r in research_rows.items():
        plans={}
        for k,st in r["plans"].items():
            if v104_is_new(hist["papers"].get(m,{}).get(k,{}),r,final,True):
                plans[k]=st; paper_marks.append((m,k,r))
        if plans: paper_rows.append({"market":m,"rr_strategy":{"strategy_plans":plans}})
    # V10.8 rows are paper-only; never append them to main S candidates.
    for m,r in relaxed_rows.items():
        plans={}
        for k,st in r["plans"].items():
            if v104_is_new(hist["papers"].get(m,{}).get(k,{}),r,final,True):
                plans[k]=st; paper_marks.append((m,k,r))
        if plans: paper_rows.append({"market":m,"rr_strategy":{"strategy_plans":plans}})
    relaxed_totals={k:sum(k in r["plans"] for r in relaxed_rows.values()) for k in V108_MODES}
    relaxed_breakdown={k:{} for k in V108_MODES}
    for m,note in relaxed_notes.items():
        for k in V108_MODES:
            why=note.get("arm_reasons",{}).get(k,note.get("reason","계산 미확인"))
            if why=="통과" and m not in relaxed_rows: why="발행 전 최신봉/수급 유효 경과"
            bucket=relaxed_breakdown[k]; bucket[why]=bucket.get(why,0)+1
    if relaxed:
        print("V10.8 완화 가상 전용 | "+" / ".join(f"{V108_MODES[k]} {v}" for k,v in relaxed_totals.items()),flush=True)
        for k,counts in relaxed_breakdown.items():
            print(V108_MODES[k]+" 제외: "+", ".join(f"{r}({n})" for r,n in sorted(counts.items(),key=lambda x:-x[1])[:4]),flush=True)
    # Main Telegram only balanced S or new verified 3R, never observations.
    alert_rows=sorted((modes["early5"] for modes in allrows.values() if "early5" in modes),
                      key=lambda r:(r["score"],r["setup"]["current"]["rr"]),reverse=True)
    pending=[r for r in alert_rows if v105_radar_candidate(r) and v104_is_new(hist["alerts"].get(r["market"],{}),r,final)]
    new_pending=[r for r in research_rows.values() if r["grade"]=="S" and v104_is_new(hist["alerts"].get(r["market"],{}),r,final)]
    totals={k:sum(k in modes for modes in allrows.values()) for k in V104_MODES}
    new_totals={k:sum(k in r["plans"] for r in research_rows.values()) for k in V106_MODES}
    print(f"V10.6 수급 비교 | 1.5R {new_totals['flow15']} / 2R {new_totals['flow2']} / 3R {new_totals['flow3']} | 신규 S {len(new_pending)}",flush=True)
    print(f"V10.6 상세 {detailed}/{len(chosen)} | 공격 {totals['early1']} / 균형 {totals['early5']} / 안정 {totals['early15']} | 신규 균형 알림 {len(pending)} | 거래량 경보 내부관찰 {len(cautions)}",flush=True)
    print("제외:",", ".join(f"{k}({v})" for k,v in sorted(reasons.items(),key=lambda x:-x[1])[:10]),flush=True)
    if no_telegram:
        for r in pending:
            print(v105_s_message(r["market"],"급등/반등 레이더",r["pattern"],v105_radar_candidate(r),final))
        for r in new_pending:
            st=r["plans"]["flow3"]; plan=v106_main_plan(r,st["live_price"])
            if plan: print(v105_s_message(r["market"],"수급 반등",r["pattern"],plan,final))
        return allrows
    if paper_v93_enabled():
        try:
            paper_v93_enqueue(paper_rows,final,fast=fast_entry)
            for m,k,row in paper_marks: hist["papers"].setdefault(m,{})[k]=v104_mark(row,final)
        except Exception as e: print("V10.4 가상 신호 기록 보류:",type(e).__name__,flush=True)
    radar_perf_add(perf,oldrows,final)
    hist["last_examined"]=last or hist.get("last_examined")
    hist["last_scan"]={"checked_at":final.isoformat(),"examined":queried,"target":len(eligible),
                       "valid5":valid,"candidates":len(candidates),"detailed":detailed,"totals":totals,
                       "caution_watch":cautions[:30],"reasons":reasons,
                       "top":alert_rows[:10],"main_s_eligible":len(set(r["market"] for r in alert_rows if v105_radar_candidate(r))|set(r["market"] for r in research_rows.values() if r["grade"]=="S")),
                       "mode_rows":allrows,"research106":{"regime":regime,"prefilter":len(research),"totals":new_totals,"rows":research_rows,"observations":research_notes}}
    if relaxed:
        hist["last_scan"]["research108"]={"regime":regime,"prefilter":len(research),"totals":relaxed_totals,
            "rows":relaxed_rows,"observations":relaxed_notes,"arm_reasons":relaxed_breakdown}
        history108=hist.setdefault("research108_history",[])
        if not isinstance(history108,list): raise ValueError("V10.8 완화 기록 형식 오류")
        history108.append({"at":final.isoformat(),"examined":queried,"prefilter":len(research),"detailed":detailed,
                           "totals":relaxed_totals,"arm_reasons":relaxed_breakdown,"exclusions":{k:v for k,v in reasons.items() if k.startswith("완화 ")}})
        hist["research108_history"]=history108[-180:]
    history106=hist.setdefault("research106_history",[])
    if not isinstance(history106,list): raise ValueError("V10.6 수급 기록 형식 오류")
    history106.append({"at":final.isoformat(),"regime":regime,"examined":queried,"prefilter":len(research),
                       "detailed":detailed,"totals":new_totals,
                       "exclusions":{k:v for k,v in reasons.items() if k.startswith("수급 ")}})
    hist["research106_history"]=history106[-180:]
    # Keep historical radar shape for old reports; no legacy alert delivery.
    legacy["last_scan"]={"checked_at":final.isoformat(),"results":{k:sum(r["stage"]==k for r in oldrows) for k in RADAR_LABEL},
                         "examined":queried,"target_count":len(eligible),"detailed":detailed,"top":oldrows[:8]}
    hist["alerts"]={m:r for m,r in hist["alerts"].items() if m in clean}
    hist["papers"]={m:r for m,r in hist["papers"].items() if m in clean}
    atomic_json(WATCH_STATE,state)
    # Refresh only the handful of candidates that meet S/real 3R.
    newticks={}
    if pending or new_pending:
        try: newticks=ticker_map(list(dict.fromkeys(r["market"] for r in new_pending+pending)))
        except APIError as e:
            if "IP 차단" in str(e): raise
            print("V10.5 S 최신가 재조회 실패: 다음 감시",flush=True)
    # Prefer new 3R alerts, recheck price and a fresh trade/book sample, then legacy.
    new_sent=set()
    for r in sorted(new_pending,key=lambda r:r["checked_at"],reverse=True):
        clock=datetime.now(TZ)
        if (clock-final).total_seconds()>45: break
        if not fresh_new(r,clock): continue
        try:
            trades=api("/trades/ticks",{"market":r["market"],"count":200})
            fa=datetime.now(TZ); flow=v106_flow_sample(trades,fa,r["market"])
            ob=api("/orderbook",{"markets":r["market"],"count":10})
            tick=ticker_map([r["market"]]).get(r["market"]); clock=datetime.now(TZ)
            book=radar_book(ob[0] if ob else None,clock)
            if (clock-fa).total_seconds()>20 or not fresh_new(r,clock) or not flow or flow["buy_share"]<.60 or flow["cvd_krw"]<=0 or flow["amount"]<1_000_000 or not book or book["spread_pct"]>.5 or min(book["bid_depth"],book["ask_depth"])<1_000_000:
                continue
            px=radar_live_price(tick,clock)
            plan=v106_main_plan(r,px)
            if not plan: continue
            detail=(f'{flow["label"]} 매수 {flow["buy_share"]:.0%} · CVD {flow["cvd_krw"]/1e6:+.2f}백만원'
                    f' | {r["regime"]} · BTC 대비 15분 {r["relative"]:+.2f}%p\n'
                    f'관측 저항 {rr_price_text(plan["resistance"])}원 · 5분 조회/실시간 아님')
            msg=v105_s_message(r["market"],"수급 반등",r["pattern"],plan,clock,detail)
            print(msg,flush=True)
            if send_telegram(msg):
                new_sent.add(r["market"])
                hist["alerts"][r["market"]]=v104_mark(r,clock)
                atomic_json(WATCH_STATE,state)
        except APIError as e:
            if "IP 차단" in str(e): raise
            print("V10.6 수급 S 재검증 실패",flush=True)
    for r in pending:
        if r["market"] in new_sent: continue
        clock=datetime.now(TZ)
        if (clock-final).total_seconds()>60: break
        if not fresh_new(r,clock): continue
        px=radar_live_price(newticks.get(r["market"]),clock)
        plan=v105_radar_candidate(r,px) if positive(px) else None
        if not plan: continue
        msg=v105_s_message(r["market"],"급등/반등 레이더",r["pattern"],plan,clock,
                           f'종합 {r["score"]}/100 | 5m+1m | 매수체결 {100*r["buy_share"]:.0f}%')
        print(msg,flush=True)
        if send_telegram(msg):
            hist["alerts"][r["market"]]=v104_mark(r,clock)
            atomic_json(WATCH_STATE,state)
        else: print("V10.5 텔레그램 실패: 다음 감시 재검증",flush=True)
    # Keep verified radar S alerts ahead of paper-only waiting.
    if fast_entry and paper_v93_enabled():
        try: v107_fast_pass(wait=True)
        except Exception as e:
            if isinstance(e,APIError) and "IP 차단" in str(e): raise
            print("V10.7 빠른 가상진입 확인 보류:",type(e).__name__,flush=True)
    try:
        radar_perf_update(perf,datetime.now(TZ)); atomic_json(WATCH_STATE,state)
    except Exception as e:
        if isinstance(e,APIError) and "IP 차단" in str(e): raise
        print("기존 레이더 성과 확인 보류",type(e).__name__,flush=True)
    return allrows


def v104_watch_events(market,row,strategy,events):
    st=strategy or {}; plan=st.get("current") or {}
    good=bool(st.get("status")=="current" and (st.get("pattern") or {}).get("confirmed")
              and finite(plan.get("rr"),0)>=2-1e-9 and not row.get("warning") and market not in V104_STABLE)
    return [e for e in events if good and e!="a"]

def v104_pattern_report(state):
    rows=[]
    for key in V104_MODES:
        a=state["accounts"].get(key,{})
        for kind,name in V104_PATTERNS.items():
            deals=[d for d in a.get("closed",[]) if d.get("pattern_type")==kind]
            opened=sum(p.get("pattern_type")==kind for p in a.get("positions",{}).values())
            if deals or opened:
                win=sum(x["pnl"]>0 for x in deals); n=len(deals); pnl=sum(x["pnl"] for x in deals)
                rate=f"{100*win/n:.0f}%({win}/{n})" if n else "미검증"
                rv=[d["r_multiple"] for d in deals if finite(d.get("r_multiple")) is not None]
                avg=f" | 평균 {sum(rv)/len(rv):+.2f}R" if rv else ""
                rows.append(f"{V104_MODES[key].split()[1]} · {name} | 승률 {rate} | 순 {pnl:+,.0f}원 | 보유 {opened}"+avg)
    return "🔬 V10.4 패턴별 분류 성적 (각 시간봉 계좌 내부)\n"+("\n".join(rows) if rows else "아직 거래 표본 없음")


def v104_self_test():
    """Synthetic time-aligned fixtures; not a historical return test."""
    import tempfile
    import numpy as np
    from unittest.mock import patch
    cut=pd.Timestamp("2027-01-02T01:00:00Z")
    now=(cut+pd.Timedelta(seconds=15)).to_pydatetime()
    def frame(c,u):
        c=np.array(c,dtype=float); op=np.r_[c[0],c[:-1]]
        v=np.full(len(c),100000.); v[-3:]=[170000,220000,280000]
        return pd.DataFrame({"ts":pd.date_range(end=cut-pd.Timedelta(minutes=u),periods=len(c),freq=f"{u}min"),
            "trade_price":c,"opening_price":op,"high_price":np.maximum(c,op)+.12,"low_price":np.minimum(c,op)-.12,
            "candle_acc_trade_volume":v,"candle_acc_trade_price":v*c,"synthetic":False})
    d5=frame(np.r_[100+.65*np.sin(np.arange(92)*1.7),[100.3,100.5,100.3,100.2,100.1,100,99.9,99.8,99.7,99.8,99.7,99.6,99.5,99.5,99.6,99.6,99.7,99.7,99.8,99.8,99.8,99.9,99.9,99.9,100,100.1,100.3,100.9]],5)
    d1=frame(np.r_[99.8+.55*np.sin(np.arange(50)*2),99.9+.36*np.sin(np.arange(17)*1.9),[100.26,100.32,100.40,100.65,100.90]],1)
    f5=v104_features(d5,5); f1=v104_features(d1,1); f15,ctx=v104_context(d5,cut)
    assert f1 and f5 and f15 and ctx and v104_pre(f5,f15)>0
    assert len(v104_resample(d5,cut,15))==40 and len(v104_resample(d5,cut,60))==10
    assert v104_resample(d5.iloc[:-1],cut-pd.Timedelta(minutes=5),15).ts.iloc[-1]==cut-pd.Timedelta(minutes=30)
    assert not v104_features(d5.drop(index=110),5)
    assert v104_features(d5.assign(candle_acc_trade_price=0.),5) is None
    t=int(now.timestamp()*1000)
    tick={"trade_price":100.9,"timestamp":t,"trade_timestamp":t}
    flow={"sample_reliable":True,"recent_krw":5e6,"buy_share":.72}
    book={"spread_pct":.1,"ask_depth":2e6,"bid_depth":2e6}
    modes,why=v104_evaluate("KRW-TEST",f1,f5,f15,ctx,tick,flow,book,0.,now)
    assert set(modes)==set(V104_MODES),(modes,why)
    for key,r in modes.items():
        plan=r["setup"]["current"]
        assert r["grade"] in ("S","A") and 1<=plan["risk_pct"]<=5 and plan["rr"]>=2
        assert 0<plan["stop"]<plan["entry"]<plan["target1"]
    # Peak/late-price chase, weak trades, stale tick and missing 1m confirmation.
    assert not v104_evaluate("KRW-TEST",f1,f5,f15,ctx,{**tick,"trade_price":105.},flow,book,0.,now)[0]
    assert not v104_evaluate("KRW-TEST",f1,f5,f15,ctx,tick,{**flow,"sample_reliable":False},book,0.,now)[0]
    assert not v104_evaluate("KRW-TEST",f1,f5,f15,ctx,{**tick,"trade_timestamp":t-200000},flow,book,0.,now)[0]
    assert "early5" not in v104_evaluate("KRW-TEST",None,f5,f15,ctx,tick,flow,book,0.,now)[0]
    assert not v104_evaluate("KRW-TEST",f1,{**f5,"upper_wick":.8,"ret":1.1},f15,ctx,tick,flow,book,0.,now)[0]
    # Reversal after a large earlier selloff: 1H recovering, not automatically rejected for old drawdown.
    d2=frame(np.r_[104+.2*np.sin(np.arange(96)*1.6),[104.1,105,104,103,100,97.6,98.2,97.7,98.1,97.8,98.3,98.0,98.4,98.2,98.6,98.4,98.8,98.6,98.9,98.7,99.0,98.8,99.0,99.5]],5)
    f2=v104_features(d2,5); f215,ctx2=v104_context(d2,cut); d1r=d1.copy()
    for col in ("trade_price","opening_price","high_price","low_price","candle_acc_trade_price"): d1r[col]*=99.5/100.9
    f1r=v104_features(d1r,1)
    rev,_=v104_evaluate("KRW-REV",f1r,f2,f215,ctx2,{**tick,"trade_price":99.5},flow,book,0.,now)
    assert rev["early5"]["pattern_type"]=="recovery",rev
    assert rev["early5"]["setup"]["current"]["target_basis"]=="관측 첫 저항 앞"
    assert v105_radar_candidate(rev["early5"]) is not None
    assert v105_radar_candidate(modes["early5"]) is None  # experimental 2.5R
    assert v105_radar_candidate({**rev["early5"],"grade":"A"}) is None
    assert v105_radar_candidate({**rev["early5"],"buy_share":.55}) is None
    assert v105_radar_candidate(rev["early5"],100.5) is None
    blocked=f5["df"].copy(); blocked.loc[blocked.index[-8],"high_price"]=102.
    bounded={**f5,"df":blocked}
    assert v104_plan(bounded,v104_patterns(f5)[0],bounded,100.9)[1]=="첫 저항까지 순손익비 2R 미만"
    types={p["type"] for p in v104_patterns(f5)}|{p["type"] for p in v104_patterns(f15)}|{p["type"] for p in v104_patterns(f2)}
    assert types==set(V104_PATTERNS),types
    # Observation messages become internal, valid current setup still emits a signal.
    assert not v104_watch_events("KRW-EDGE",{},{"status":"forming"},["a"])
    assert not v104_watch_events("KRW-CP",{},{"status":"watch"},["watch"])
    assert v104_watch_events("KRW-TEST",{},modes["early5"]["setup"],["a","current"])==["current"]
    assert not v104_watch_events("KRW-USDT",{},modes["early5"]["setup"],["current"])
    r=modes["early5"]; old=v104_mark(r,now)
    assert not v104_is_new(old,r,now) and not v104_is_new(old,r,now,True)
    assert v104_is_new({**old,"grade":"A"},r,now) and not v104_is_new({**old,"grade":"A"},r,now,True)
    assert "확률 아님" in v104_message(r,modes,now)
    # Distinguish reported event types without treating volume-only warnings as safe.
    def market(name,w=False,flags={}): return {"market":name,"market_event":{"warning":w,"caution":flags}}
    listed=[market("KRW-BTC"),market("KRW-TEST"),market("KRW-VOL",flags={"TRADING_VOLUME_SOARING":True}),market("KRW-WARN",True),market("KRW-OTHER",flags={"PRICE_FLUCTUATIONS":True}),market("KRW-USDT"),{"market":"KRW-UNKNOWN"}]
    with patch.dict(globals(),{"api":lambda *a,**k:listed}):
        clean,vol,excluded=v104_market_list()
        assert clean==["KRW-BTC","KRW-TEST"] and vol==["KRW-VOL"] and set(excluded)=={"KRW-WARN","KRW-OTHER","KRW-UNKNOWN"}
    # Full scanner path with mocked endpoints, migrate existing seven accounts and no sends to warning markets.
    with tempfile.TemporaryDirectory() as tmp:
        w=Path(tmp)/"watch.json"; statefile=Path(tmp)/"paper.json"; queue=Path(tmp)/"queue.json"; report=Path(tmp)/"report.json"
        oldstate=paper_v93_new_state()
        for k in (*V104_MODES,*V106_MODES,*V107_MODES,*V108_MODES): oldstate["accounts"].pop(k)
        oldstate["accounts"]["radar"]["cash"]=9_999_123.
        atomic_json(statefile,oldstate); atomic_json(w,{"schema":1,"markets":{"KRW-OLD":{"a":True}}})
        sent=[]
        class FixedDate(datetime):
            @classmethod
            def now(cls,tz=None): return cls.clock.astimezone(tz)
        FixedDate.clock=now
        neutral=d5.assign(trade_price=100.,opening_price=100.,high_price=100.2,low_price=99.8)
        def mocked_frame(m,cutoff,u,slots):
            d=d1 if u==1 else neutral if m=="KRW-BTC" else d5
            return d.copy(),d.copy()
        trades=[{"market":"KRW-TEST","timestamp":t-i*1000,"trade_price":100.9,"trade_volume":2000.,
                 "ask_bid":"BID" if i<45 else "ASK","sequential_id":i} for i in range(80)]
        ob={"timestamp":t,"orderbook_units":[{"ask_price":100.95,"bid_price":100.85,"ask_size":50000.,"bid_size":50000.}]}
        def mock_api(endpoint,args):
            if endpoint=="/market/all": return listed
            if endpoint=="/trades/ticks": return trades
            if endpoint=="/orderbook": return [ob]
            raise AssertionError(endpoint)
        with patch.dict(globals(),{"WATCH_STATE":w,"PAPER_V93_STATE":statefile,"PAPER_V93_QUEUE":queue,"PAPER_V93_REPORT":report,
             "datetime":FixedDate,"api":mock_api,"v104_frame":mocked_frame,"ticker_map":lambda ms:{m:tick for m in ms},
             "send_telegram":lambda msg:sent.append(msg) or True}),patch.dict(os.environ,{"PAPER_V93_ENABLED":"1"}):
            first=radar104_run(False)
            assert set(first)=={"KRW-TEST"} and len(sent)==0  # 2.5R experimental target: paper only
            assert len([x for x in paper_v93_queue_load()["pending"] if x["kind"] in V104_MODES])==3
            assert watch_state_load()["markets"]["KRW-OLD"]["a"]
            assert watch_state_load()["radar104"]["last_scan"]["caution_watch"]==["KRW-VOL"]
            radar104_run(False)
            assert len(sent)==0 and len([x for x in paper_v93_queue_load()["pending"] if x["kind"] in V104_MODES])==3
            migrated=paper_v93_load(); assert migrated["accounts"]["radar"]["cash"]==9_999_123. and set(migrated["accounts"])==set(PAPER_V93_STRATEGIES)
            # The next completed 1m after signal goes through normal paper revalidation.
            FixedDate.clock=(cut+pd.Timedelta(minutes=2,seconds=15)).to_pydatetime()
            bar=pd.DataFrame([dict(ts=cut+pd.Timedelta(minutes=1),opening_price=100.9,high_price=101.,low_price=100.8,trade_price=100.9)])
            with patch.dict(globals(),{"markets_and_warnings":lambda:(["KRW-TEST"],{}),"paper_minute_bars":lambda *a:bar}):
                paper_v93_run(True)
            saved=paper_v93_load()
            assert all("KRW-TEST" in saved["accounts"][k]["positions"] for k in V104_MODES)
            assert saved["accounts"]["radar"]["cash"]==9_999_123.
            assert len([x for x in saved["pending_alerts"] if "가상매수" in x["body"]])==3
            assert all(saved["accounts"][k]["positions"]["KRW-TEST"]["pattern_type"] in V104_PATTERNS for k in V104_MODES)
            # Stop uses observed path and keeps pattern references in closed records.
            bar2=pd.DataFrame([dict(ts=cut+pd.Timedelta(minutes=2),opening_price=100.9,high_price=101.,low_price=98.,trade_price=99.)])
            for key in V104_MODES:
                paper_walk(saved,key,"KRW-TEST",bar2,cut+pd.Timedelta(minutes=3))
                assert saved["accounts"][key]["closed"][0]["exit_reason"]=="손절"
                assert saved["accounts"][key]["closed"][0]["pattern_type"] in V104_PATTERNS
            assert len([x for x in saved["pending_alerts"] if "가상손절" in x["body"]])==3
            assert "종합" not in v104_pattern_report(saved) and "순 -" in v104_pattern_report(saved)
            # Separate positive integration: actual observed-resistance reversal >3R reaches main room.
            # The earlier experimental 2.5R fixture remained paper-only.
            FixedDate.clock=now
            def rev_frame(m,cutoff,u,slots):
                d=d1r if u==1 else neutral if m=="KRW-BTC" else d2
                return d.copy(),d.copy()
            def rev_api(endpoint,args):
                if endpoint=="/trades/ticks": return [{**x,"market":"KRW-REV"} for x in trades]
                if endpoint=="/orderbook": return [{**ob,"orderbook_units":[{"ask_price":99.55,"bid_price":99.45,"ask_size":50000.,"bid_size":50000.}]}]
                raise AssertionError(endpoint)
            other=Path(tmp)/"watch_rev.json"
            with patch.dict(globals(),{"WATCH_STATE":other,"v104_market_list":lambda:(["KRW-BTC","KRW-REV"],[],[]),
                                       "v104_frame":rev_frame,"api":rev_api,
                                       "ticker_map":lambda ms:{m:{**tick,"trade_price":99.5 if m=="KRW-REV" else 100.} for m in ms}}),patch.dict(os.environ,{"PAPER_V93_ENABLED":"0"}):
                got=radar104_run(False)
                assert got["KRW-REV"]["early5"]["pattern_type"]=="recovery"
                assert len(sent)==1 and "S등급 포착" in sent[0] and "급락 후 반등" in sent[0],sent
                radar104_run(False)
                assert len(sent)==1

    print("V10.4 SELF-TEST PASS: 5개 패턴, 3가지 시간봉 계좌, 반등/추격/호가/저항 검증, 경보 제외, 관찰 알림 억제, 계좌 보존, 중복, 가상매수/손절")


# ---- V10.5 main room: confirmed actionable S candidates only ----
V105_MIN_RR=3.0
V105_MAX_MOVE=.005  # price recheck relative to scan, no shifting target/stop
V105_MAIN_MIN_RVOL=1.0

def v105_s_plan(plan,pat,support,price=None,real_target=False):
    """Recompute cost-adjusted 3R / 1–5% at the current price; fail closed."""
    if not isinstance(plan,dict) or not isinstance(pat,dict) or not pat.get("confirmed") or pat.get("early_probe"):
        return None
    if real_target and plan.get("target_basis")!="관측 첫 저항 앞":
        return None
    ref,stop,target=map(finite,(plan.get("entry"),plan.get("stop"),plan.get("target1")))
    floor=finite(pat.get("floor")); sup=finite(support); cap=finite(pat.get("max_price"))
    if not all(positive(x) for x in (ref,stop,target,floor,sup,cap)):
        return None
    p=ref if price is None else finite(price)
    if not positive(p) or abs(p/ref-1)>V105_MAX_MOVE+1e-10:
        return None
    lower=max(floor,sup,stop*RR_SELL/(RR_BUY*(1-RR_RISK_MIN)),ref*(1-V105_MAX_MOVE))
    upper=min(cap,rr_max_entry(stop,target,V105_MIN_RR),stop*RR_SELL/(RR_BUY*(1-RR_RISK_MAX)),ref*(1+V105_MAX_MOVE))
    if not 0<stop<max(floor,sup)<p<target or p<lower-1e-9 or p>upper+1e-9:
        return None
    rr,risk=rr_net(p,stop,target)
    if rr is None or rr<V105_MIN_RR-1e-9 or not RR_RISK_MIN-1e-9<=risk<=RR_RISK_MAX+1e-9:
        return None
    return {**plan,"entry":float(p),"entry_min":float(lower),"entry_max":float(upper),
            "rr":float(rr),"risk_pct":100*risk,"reward_pct":100*(target*RR_SELL/(p*RR_BUY)-1)}

def v105_stamp_current(pat,now,unit):
    try:
        stamp=pd.Timestamp(pat.get("confirmed_at")); check=pd.Timestamp(now)
        if pd.isna(stamp) or stamp.tzinfo is None or check.tzinfo is None: return False
        return stamp.tz_convert("UTC")==check.tz_convert("UTC").floor(f"{unit}min")
    except (ValueError,TypeError,OverflowError):
        return False

def v105_daily_candidate(row,now,price=None):
    m=row.get("market",""); st=row.get("rr_strategy") or {}; pat=st.get("pattern") or {}
    if (m in V104_STABLE or row.get("warning") or not row.get("liquid") or row.get("overheat")
            or st.get("status")!="current" or st.get("signal_grade")!="S" or finite(pat.get("rvol_1h"),0)<V105_MAIN_MIN_RVOL
            or not v105_stamp_current(pat,now,60)):
        return None
    return v105_s_plan(st.get("current"),pat,st.get("support"),price)

def v105_swing_candidate(row,now,price=None):
    pat=row.get("pattern") or {}
    if (row.get("market") in V104_STABLE or row.get("warning") or row.get("status")!="current" or row.get("grade")!="S"
            or finite(pat.get("rvol"),0)<V105_MAIN_MIN_RVOL or finite(row.get("rvol15"),0)<V105_MAIN_MIN_RVOL
            or not v105_stamp_current(pat,now,15)):
        return None
    return v105_s_plan(row.get("plan"),pat,row.get("support"),price)

def v105_radar_candidate(row,price=None):
    st=row.get("setup") or {}; pat=st.get("pattern") or {}
    if (row.get("market") in V104_STABLE or row.get("mode")!="early5" or row.get("grade")!="S"
            or finite(row.get("score"),0)<85 or finite(row.get("buy_share"),0)<.60
            or finite(row.get("relative"),-math.inf)<0 or st.get("status")!="current"):
        return None
    return v105_s_plan(st.get("current"),pat,st.get("support"),price,real_target=True)

def v105_s_message(market,system,pattern,plan,now,detail=None):
    # No daily A grade, RSI list, watch messages, speculative target or buy guarantee.
    lines=[f"💎 UPBIT V10.6 | S등급 포착 | {now.strftime('%m/%d %H:%M')} KST",
           f"{market.removeprefix('KRW-')} | {system} · {pattern}",
           f'진입 참고 {rr_price_text(plan["entry"])}원 | 검증범위 {rr_price_text(plan["entry_min"])}~{rr_price_text(plan["entry_max"])}원',
           f'손절 {rr_price_text(plan["stop"])}원 (-{plan["risk_pct"]:.2f}%)',
           f'목표 {rr_price_text(plan["target1"])}원 (+{plan["reward_pct"]:.2f}%)',
           f'순손익비 1:{plan["rr"]:.2f} · 실제 저항 기준']
    if detail: lines.append(detail)
    lines.append("조회 시점 조건 충족 · 가격 재확인 필요 · 성과 보장/실제 주문 없음")
    return "\n".join(lines)

def v105_daily_alerts(rows,state,now,no_telegram=False):
    """Same H1 candle is shared by full scan and watch. Save only delivered S stamps."""
    ledger=state.setdefault("s105_daily_alerts",{})
    if not isinstance(ledger,dict): raise ValueError("S 알림 이력 오류")
    pending=[]
    for r in rows:
        if not v105_daily_candidate(r,now): continue
        stamp=r["rr_strategy"]["pattern"]["confirmed_at"]
        if ledger.get(r["market"],{}).get("stamp")!=stamp: pending.append(r)
    outcome={"candidate":len(pending),"sent":0,"failed":0,"stale":0}
    if not pending: return outcome
    try:
        ticks=ticker_map([r["market"] for r in pending])
    except APIError as e:
        if "IP 차단" in str(e): raise
        outcome["failed"]=len(pending); print("최신 S 시세 재조회 실패",flush=True); return outcome
    checked=datetime.now(TZ); t0=time.monotonic()
    for r in sorted(pending,key=lambda z:z["rr_strategy"]["current"]["rr"],reverse=True):
        clock=checked+timedelta(seconds=time.monotonic()-t0)
        m=r["market"]; st=r["rr_strategy"]; pat=st["pattern"]
        px=radar_live_price(ticks.get(m),clock)
        pl=v105_daily_candidate(r,clock,px) if positive(px) else None
        if pl is None:
            outcome["stale"]+=1; continue
        msg=v105_s_message(m,"일봉/다중시간봉",pat["name"],pl,clock,f'확정 1H · 거래량 {pat["rvol_1h"]:.1f}x')
        print(msg,flush=True)
        if no_telegram: continue
        if send_telegram(msg):
            ledger[m]={"stamp":pat["confirmed_at"],"at":int(clock.timestamp()),"entry":pl["entry"],"rr":pl["rr"]}
            atomic_json(WATCH_STATE,state); outcome["sent"]+=1
        else: outcome["failed"]+=1
    return outcome

def v105_report_note(now,healthy,sent,failed):
    if not healthy: return f"📡 UPBIT V10.6 | {now.strftime('%m/%d %H:%M')} KST\n데이터 확인 부족 · S 확정 보류"
    if failed: return f"📡 UPBIT V10.6 | {now.strftime('%m/%d %H:%M')} KST\nS 신호 전송/재검증 보류 · 실행 로그 확인"
    return f"📡 UPBIT V10.6 | {now.strftime('%m/%d %H:%M')} KST\n신규 S등급 진입 신호 없음 · 중간 분석은 내부 기록"


def v105_finish_slot(history,slot,healthy,is_manual,failed):
    # 'telegram_slot' is a backward-compatible completed scan marker, even if no message.
    if healthy and not is_manual and not failed:
        history["telegram_slot"]=slot
        return True
    return False

def v105_self_test():
    import tempfile
    from unittest.mock import patch
    now=datetime(2027,1,2,10,1,10,tzinfo=TZ)
    stamp=pd.Timestamp(now).tz_convert("UTC").floor("60min").isoformat()
    pat={"confirmed":True,"confirmed_at":stamp,"name":"EMA 눌림목","floor":99.,"max_price":103.,"rvol_1h":1.5}
    rr,risk=rr_net(100.,98.,110.)
    plan={"entry":100.,"stop":98.,"target1":110.,"rr":rr,"risk_pct":100*risk,"reward_pct":100*(110*RR_SELL/(100*RR_BUY)-1)}
    st={"status":"current","signal_grade":"S","current":plan,"pattern":pat,"support":98.8,"live_price":100.}
    row={"market":"KRW-S","grade":"-","score":40,"liquid":True,"overheat":False,"warning":False,"rr_strategy":st}
    # A score is not a gate in either direction. A without a plan never sends; a real S can send.
    a={"market":"KRW-ALGO","grade":"A","score":81,"liquid":True,"rr_strategy":{"status":"forming","reason":"조건 미충족"}}
    assert v105_daily_candidate(row,now) and not v105_daily_candidate(a,now)
    assert not v105_daily_candidate({**row,"market":"KRW-USDT"},now)
    assert not v105_daily_candidate({**row,"warning":True},now)
    assert not v105_daily_candidate({**row,"overheat":True},now)
    assert not v105_daily_candidate({**row,"rr_strategy":{**st,"signal_grade":"A"}},now)
    assert not v105_daily_candidate({**row,"rr_strategy":{**st,"pattern":{**pat,"rvol_1h":.6}}},now)
    assert not v105_daily_candidate(row,now,100.7) and v105_daily_candidate(row,now,100.1)
    assert not v105_daily_candidate(row,now+timedelta(hours=1))
    assert not v105_s_plan({**plan,"target1":105.},pat,98.8) # actual 3R check, not declared label
    assert not v105_s_plan(plan,{**pat,"confirmed":False},98.8)
    assert not v105_s_plan(plan,pat,98.8,real_target=True)
    assert v105_s_plan({**plan,"target_basis":"관측 첫 저항 앞"},pat,98.8,real_target=True)
    # 4H low volume S and speculative target are not high confidence main alerts.
    swing={"market":"KRW-S","grade":"S","status":"current","plan":plan,"support":98.8,
           "pattern":{**pat,"confirmed_at":pd.Timestamp(now).floor("15min").isoformat(),"rvol":1.5},"rvol15":1.2}
    assert v105_swing_candidate(swing,now)
    assert not v105_swing_candidate({**swing,"rvol15":.9},now)
    assert not v105_swing_candidate({**swing,"grade":"A"},now)
    # Quiet completed scan still satisfies existing workflow recovery marker, but failed/unhealthy doesn't.
    hist={}
    assert v105_finish_slot(hist,"2027-01-02-9",True,False,0) and hist["telegram_slot"]=="2027-01-02-9"
    frozen=hist.copy()
    assert not v105_finish_slot(hist,"2027-01-02-13",True,False,1)
    assert not v105_finish_slot(hist,"2027-01-02-13",False,False,0)
    assert not v105_finish_slot(hist,"2027-01-02-13",True,True,0) and hist==frozen
    note=v105_report_note(now,True,0,0)
    assert "신규 S등급" in note and "RSI" not in note and "ALGO" not in note
    # Shared full-scan/watch ledger deduplicates; failure doesn't mark; stale live quote doesn't send.
    t=int(now.timestamp()*1000); tick={"trade_price":100.1,"timestamp":t,"trade_timestamp":t}
    sent=[]; calls=[]
    class FixedDate(datetime):
        @classmethod
        def now(cls,tz=None): return now.astimezone(tz)
    def ticks(markets):
        calls.append(markets); return {m:tick for m in markets}
    with tempfile.TemporaryDirectory() as tmp:
        w=Path(tmp)/"watch.json"
        state={"schema":1,"markets":{"KRW-ALGO":{"a":True}}}
        with patch.dict(globals(),{"WATCH_STATE":w,"datetime":FixedDate,"ticker_map":ticks,
                                  "send_telegram":lambda msg:sent.append(msg) or True}):
            assert v105_daily_alerts([a],state,now)["sent"]==0 and not calls and not sent
            result=v105_daily_alerts([row,a],state,now)
            assert result["sent"]==1 and calls==[["KRW-S"]] and len(sent)==1
            assert "순손익비 1:" in sent[0] and "ALGO" not in sent[0] and "RSI" not in sent[0]
            saved=watch_state_load()
            assert saved["markets"]["KRW-ALGO"]["a"]
            assert v105_daily_alerts([row,a],saved,now)["sent"]==0 and len(sent)==1
            row2={**row,"market":"KRW-FAIL"}
            with patch.dict(globals(),{"send_telegram":lambda x:False}):
                assert v105_daily_alerts([row2],saved,now)["failed"]==1 and "KRW-FAIL" not in saved["s105_daily_alerts"]
            assert v105_daily_alerts([row2],saved,now)["sent"]==1
            with patch.dict(globals(),{"ticker_map":lambda ms:{m:{**tick,"trade_price":103.} for m in ms}}):
                assert v105_daily_alerts([{**row,"market":"KRW-STALE"}],saved,now)["stale"]==1
            assert "KRW-STALE" not in saved["s105_daily_alerts"]
    print("V10.5 SELF-TEST PASS: 실제 3R/순손절폭/거래량/현재가 검증, A 등급·관찰·실험 목표 차단, 중복·실패·무음 슬롯 처리")


def v106_self_test():
    import tempfile
    import numpy as np
    from unittest.mock import patch
    cut=pd.Timestamp("2027-01-02T01:00:00Z")
    now=(cut+pd.Timedelta(seconds=15)).to_pydatetime()
    t=int(now.timestamp()*1000)
    def frame(c,u):
        c=np.array(c,dtype=float); op=np.r_[c[0],c[:-1]]
        v=np.full(len(c),100000.); v[-5:]=300000.
        return pd.DataFrame({"ts":pd.date_range(end=cut-pd.Timedelta(minutes=u),periods=len(c),freq=f"{u}min"),
            "trade_price":c,"opening_price":op,"high_price":np.maximum(c,op)+.10,"low_price":np.minimum(c,op)-.10,
            "candle_acc_trade_volume":v,"candle_acc_trade_price":v*c,"synthetic":False})
    d1=frame([99.]*68+[98.2,99.1,99.8,100.5],1); d1.loc[20,"high_price"]=112.
    d5=frame([99.]*115+[98.5,98.6,99.,99.6,100.0],5); d5.loc[80,"high_price"]=111.
    f1=v104_features(d1,1); f5=v104_features(d5,5); f15,ctx=v104_context(d5,cut)
    assert f1 and f5 and f15 and ctx and v106_pre(f5)>0
    def trades(m,step=2000,n=160):
        return [{"market":m,"timestamp":t-i*step,"trade_price":100.5,"trade_volume":2000.,
                "ask_bid":"BID" if i%4 else "ASK","sequential_id":i} for i in range(n)]
    raw=trades("KRW-TEST"); sample=v106_flow_sample(raw,now,"KRW-TEST")
    assert sample["full60"] and sample["full5"] and sample["cvd_krw"]>0
    short=v106_flow_sample(trades("KRW-TEST",100,200),now,"KRW-TEST")
    assert short and not short["full60"] and not short["full5"] and short["prior_delta"] is None and "표본" in short["label"]
    assert v106_flow_sample(trades("KRW-TEST",100,20),now,"KRW-TEST") is None
    assert v106_flow_sample(raw+[raw[0]],now,"KRW-TEST")["cvd_krw"]==sample["cvd_krw"]
    assert v106_flow_sample(raw,now+timedelta(minutes=2),"KRW-TEST") is None
    assert v106_flow_sample(raw,now,"KRW-OTHER") is None
    types={p["type"] for p in v106_patterns(f1,sample)}
    assert "sweep106" in types and "vwap106" in types
    regime=v106_regime({"ret3":.1,"ret12":.2},[.4]*20+[0.]*10,30)
    assert regime["name"]=="혼조"
    assert v106_regime({"ret3":-.9,"ret12":-2.},[.4]*30,30)["name"]=="하락 경계"
    assert v106_regime({"ret3":.1,"ret12":.2},[.4]*10,30)["name"]=="표본 부족"
    tick={"trade_price":100.5,"timestamp":t,"trade_timestamp":t}
    book={"spread_pct":.1,"bid_depth":2e6,"ask_depth":2e6}
    row,why=v106_evaluate("KRW-TEST",f1,f5,f15,ctx,tick,sample,book,regime,now)
    assert why is None and row["grade"]=="S" and set(row["plans"])==set(V106_RATIOS)
    assert v106_main_plan(row,100.6) and v106_main_plan(row,102.) is None
    assert v106_main_plan({**row,"grade":"A"},100.5) is None
    assert v106_evaluate("KRW-TEST",f1,f5,f15,ctx,tick,sample,book,{**regime,"name":"하락 경계"},now)[1]=="시장 국면 보류"
    assert v106_evaluate("KRW-TEST",f1,f5,f15,ctx,tick,{**sample,"buy_share":.3},book,regime,now)[1]=="CVD/매수 체결 표본 부족"
    assert v106_evaluate("KRW-TEST",f1,f5,f15,ctx,tick,sample,{**book,"spread_pct":1.},regime,now)[1]=="최신 호가/잔량 부족"
    assert v106_evaluate("KRW-TEST",f1,f5,f15,ctx,{**tick,"trade_price":102.},sample,book,regime,now)[1]=="과열/상위 급락 추격 방지"
    state=paper_v93_new_state()
    for k,st in row["plans"].items():
        paperrow={"market":"KRW-TEST","rr_strategy":st}
        br,why=paper_v93_bracket_check(paperrow,100.6)
        assert why is None and abs(rr_net(100.6,br[0],br[1])[0]-V106_RATIOS[k])<1e-9
        assert paper_v93_bracket_check(paperrow,101.5)[0] is None
        assert paper_open(state,k,paperrow,100.6,cut,"test-"+k,"2027-01-02")
        assert state["accounts"][k]["positions"]["KRW-TEST"]["comparison_id"]
        bar=pd.DataFrame([dict(ts=cut,opening_price=100.6,high_price=110.,low_price=100.,trade_price=108.)])
        paper_walk(state,k,"KRW-TEST",bar,cut+pd.Timedelta(minutes=1))
        assert abs(state["accounts"][k]["closed"][0]["r_multiple"]-V106_RATIOS[k])<1e-8
    assert "모두 종료 1건" in v106_comparison_report(state)
    # Real first resistance is not skipped to force an S. No resistance -> no signal.
    pat=v106_patterns(f1,sample)[0]
    nohigh=d1.copy(); nohigh["high_price"]=nohigh[["opening_price","trade_price"]].max(axis=1)+.1
    nohigh5=d5.copy(); nohigh5["high_price"]=nohigh5[["opening_price","trade_price"]].max(axis=1)+.1
    assert not v106_setup({**f1,"df":nohigh},{**f5,"df":nohigh5},pat,100.5)[0]
    near=d5.copy(); near.loc[80,"high_price"]=106.5
    limited,_=v106_setup(f1,{**f5,"df":near},pat,100.5)
    assert "flow15" in limited and "flow3" not in limited
    # End-to-end production radar + paper queue + commit-shaped state, mocked public endpoints.
    with tempfile.TemporaryDirectory() as tmp:
        w=Path(tmp)/"watch.json"; p=Path(tmp)/"paper.json"; q=Path(tmp)/"queue.json"; report=Path(tmp)/"report.json"
        legacy=paper_v93_new_state()
        for k in (*V106_MODES,*V107_MODES,*V108_MODES): legacy["accounts"].pop(k)
        legacy["accounts"]["radar"]["cash"]=9_999_123.
        atomic_json(p,legacy)
        atomic_json(w,{"schema":1,"markets":{"KRW-OLD":{"a":True}}})
        # Neutral market sample of 21 actual valid assets; only TEST has an emerging pattern.
        other=["KRW-N"+str(i) for i in range(21)]
        neutral=frame([100.]*120,5); neutral1=frame([100.]*72,1)
        mlist=["KRW-BTC","KRW-TEST"]+other
        sent=[]
        class FixedDate(datetime):
            @classmethod
            def now(cls,tz=None): return cls.clock.astimezone(tz)
        FixedDate.clock=now
        def mocked_frame(m,cutoff,u,slots):
            d=(d1 if m=="KRW-TEST" else neutral1) if u==1 else d5 if m=="KRW-TEST" else neutral
            return d.copy(),d.copy()
        def mock_api(endpoint,args):
            if endpoint=="/trades/ticks": return trades(args["market"])
            if endpoint=="/orderbook": return [{"timestamp":t,"orderbook_units":[{"ask_price":100.55,"bid_price":100.45,"ask_size":50000.,"bid_size":50000.}]}]
            raise AssertionError(endpoint)
        with patch.dict(globals(),{"WATCH_STATE":w,"PAPER_V93_STATE":p,"PAPER_V93_QUEUE":q,"PAPER_V93_REPORT":report,
            "datetime":FixedDate,"api":mock_api,"v104_frame":mocked_frame,"v104_market_list":lambda:(mlist,[],[]),
            "ticker_map":lambda ms:{m:tick for m in ms},"send_telegram":lambda msg:sent.append(msg) or True}),patch.dict(os.environ,{"PAPER_V93_ENABLED":"1"}):
            radar104_run(False,relaxed=True)
            snap=watch_state_load()["radar104"]["last_scan"]["research106"]
            assert snap["totals"]=={k:1 for k in V106_MODES},snap["totals"]
            relaxed_snap=watch_state_load()["radar104"]["last_scan"]["research108"]
            assert relaxed_snap["totals"]=={k:1 for k in V108_MODES},relaxed_snap["totals"]
            assert all(relaxed_snap["arm_reasons"][k].get("통과")==1 for k in V108_MODES)
            assert len([x for x in paper_v93_queue_load()["pending"] if x["kind"] in V108_MODES])==4
            assert len(sent)==1 and "수급 반등" in sent[0] and "CVD" in sent[0],sent
            assert len([x for x in paper_v93_queue_load()["pending"] if x["kind"] in V106_MODES])==3
            radar104_run(False,relaxed=True)
            assert len(sent)==1 and len([x for x in paper_v93_queue_load()["pending"] if x["kind"] in V106_MODES])==3
            assert len([x for x in paper_v93_queue_load()["pending"] if x["kind"] in V108_MODES])==4
            FixedDate.clock=(cut+pd.Timedelta(minutes=2,seconds=15)).to_pydatetime()
            bar=pd.DataFrame([dict(ts=cut+pd.Timedelta(minutes=1),opening_price=100.6,high_price=100.7,low_price=100.5,trade_price=100.6)])
            with patch.dict(globals(),{"markets_and_warnings":lambda:(mlist,{}),"paper_minute_bars":lambda *a:bar}):
                paper_v93_run(True)
            migrated=paper_v93_load()
            assert len(migrated["accounts"])==20 and migrated["accounts"]["radar"]["cash"]==9_999_123.
            assert all("KRW-TEST" in migrated["accounts"][k]["positions"] for k in V106_MODES)
            assert watch_state_load()["markets"]["KRW-OLD"]["a"]
            assert paper_v93_queue_load()["audit"]["flow3:KRW-TEST:"+row["confirmed_at"]]["status"]=="filled"
            assert "순손익비 비교" in paper_saved_report(True)
            # V10.8 follows same five-minute delayed entry comparator and only then fills.
            assert all(not migrated["accounts"][k]["positions"] for k in V108_MODES)
            assert len([x for x in paper_v93_queue_load()["pending"] if x["kind"] in V108_MODES])==4
            FixedDate.clock=(cut+pd.Timedelta(minutes=6,seconds=10)).to_pydatetime()
            bar=pd.DataFrame([dict(ts=cut+pd.Timedelta(minutes=5),opening_price=100.6,high_price=100.7,low_price=100.5,trade_price=100.6)])
            with patch.dict(globals(),{"markets_and_warnings":lambda:(mlist,{}),"paper_minute_bars":lambda *a:bar}):
                paper_v93_run(True)
            migrated=paper_v93_load()
            assert all("KRW-TEST" in migrated["accounts"][k]["positions"] for k in V108_MODES)
            for k in V108_MODES:
                a=migrated["accounts"][k]; pos=a["positions"]["KRW-TEST"]
                assert abs(rr_net(pos["entry"],pos["stop"],pos["target1"])[0]-V108_RULES[k]["rr"])<1e-8
                assert paper_v93_queue_load()["audit"][pos["signal"]]["status"]=="filled"
            report_data=json.loads(report.read_text())
            assert len(report_data["accounts"])==20 and "V10.8" in report_data["comparison107"] and "V10.8" in report_data["comparison108"]
            assert "완화형 2R" in paper_saved_report(True)
            assert len(sent)==1 # new strategy never sends an S alert
    v107_self_test(row,now)
    v108_self_test(f1,f5,f15,ctx,tick,sample,book,regime,now)
    print("V10.6 SELF-TEST PASS: 표본 CVD, 시장 국면, 스윕/VWAP, 실제 저항, 1.5/2/3R, 계좌 보존·공통 비교, S전용·중복 및 후속 가상체결")



def v108_self_test(f1,f5,f15,ctx,tick,sample,book,regime,now):
    import tempfile
    from unittest.mock import patch
    args=("KRW-TEST",f1,f5,f15,ctx,tick,sample,book,regime,now)
    row,why=v108_evaluate(*args)
    assert why is None and set(row["plans"])==set(V108_MODES),(why,row)
    soft1={**f1,"ratio_a":1.05}; soft5={**f5,"ratio_a":1.15}
    softsample={**sample,"buy_share":.56}
    softregime={**regime,"btc15":f5["ret3"]+.1}
    soft,why=v108_evaluate("KRW-TEST",soft1,soft5,f15,ctx,tick,softsample,book,softregime,now)
    assert why is None and set(soft["plans"])==set(V108_MODES),(why,soft)
    strict,why=v106_evaluate("KRW-TEST",soft1,soft5,f15,ctx,tick,softsample,book,softregime,now)
    assert why is not None and not (strict or {}).get("plans")
    low,why=v108_evaluate("KRW-TEST",soft1,{**soft5,"amount":9_000_000},f15,ctx,tick,softsample,book,softregime,now)
    assert why is None and set(low["plans"])=={"lowvol2"},(why,low)
    assert low["arm_reasons"]["relax2"]=="5분 거래대금 부족"
    assert v108_evaluate("KRW-TEST",soft1,{**soft5,"amount":7_999_999},f15,ctx,tick,softsample,book,softregime,now)[1]=="거래대금 증가 부족"
    assert v108_evaluate("KRW-TEST",soft1,soft5,f15,ctx,tick,softsample,book,{**softregime,"btc15":f5["ret3"]+.21},now)[1]=="BTC 대비 상대강도 -0.2%p 미만"
    assert v108_evaluate("KRW-TEST",soft1,soft5,f15,ctx,tick,{**softsample,"buy_share":.54},book,softregime,now)[1]=="CVD/매수 체결 표본 부족"
    assert v108_evaluate("KRW-TEST",soft1,soft5,f15,ctx,tick,softsample,{**book,"spread_pct":.51},softregime,now)[1]=="최신 호가/잔량 부족"
    assert v108_evaluate("KRW-TEST",soft1,soft5,f15,ctx,tick,softsample,book,{**softregime,"name":"하락 경계"},now)[1]=="시장 국면 보류"
    assert v108_evaluate("KRW-TEST",soft1,soft5,f15,ctx,{**tick,"trade_price":102.},softsample,book,softregime,now)[1]=="과열/상위 급락 추격 방지"
    # Narrow stop experiment: construct actual structural stop at 0.85% net loss.
    entry=100.5; desired=.0085
    stop=entry*RR_BUY*(1-desired)/RR_SELL
    pat={**v106_patterns(f1,sample)[0],"floor":entry*.998,"low":stop/(1-.0015)}
    plans,why,arm_reasons=v108_setup({**f1,"atr":.2},f5,pat,entry)
    assert why is None and set(plans)=={"tightstop2"},(why,plans,arm_reasons)
    st=plans["tightstop2"]
    br,why=paper_v93_bracket_check({"rr_strategy":st},entry)
    assert why is None and abs(rr_net(entry,br[0],br[1])[1]-desired)<1e-8
    assert abs(rr_net(entry,br[0],br[1])[0]-2)<1e-8
    assert paper_v93_bracket_check({"rr_strategy":st},entry*1.006)[0] is None
    assert "1~5%" in arm_reasons["relax2"]
    for k,st in row["plans"].items():
        br,why=paper_v93_bracket_check({"rr_strategy":st},100.6)
        assert why is None and abs(rr_net(100.6,br[0],br[1])[0]-V108_RULES[k]["rr"])<1e-8
        assert paper_v93_bracket_check({"rr_strategy":st},101.5)[0] is None
    # All new paper arms inherit the same stop-first and 90-minute exit behavior.
    state=paper_v93_new_state()
    cut=pd.Timestamp(now).tz_convert("UTC").floor("min")
    for k,st in row["plans"].items():
        paperrow={"market":"KRW-TEST","rr_strategy":st}
        assert paper_open(state,k,paperrow,100.6,cut,"test-"+k,str(now.date()))
        pos=state["accounts"][k]["positions"]["KRW-TEST"]
        high=pos["target1"]*1.001; low=pos["entry"]*.999
        bar=pd.DataFrame([dict(ts=cut,opening_price=100.6,high_price=high,low_price=low,trade_price=100.6)])
        paper_walk(state,k,"KRW-TEST",bar,cut+pd.Timedelta(minutes=1))
        closed=state["accounts"][k]["closed"]
        assert len(closed)==1 and abs(closed[0]["r_multiple"]-V108_RULES[k]["rr"])<1e-8
    assert "동일 진입 양쪽 종료 1건" in v108_comparison_report(state)
    for k,st in row["plans"].items():
        paperrow={"market":"KRW-TEST2","rr_strategy":st}
        assert paper_open(state,k,paperrow,100.6,cut,"test2-"+k,str(now.date()))
        pos=state["accounts"][k]["positions"]["KRW-TEST2"]
        bar=pd.DataFrame([dict(ts=cut,opening_price=100.6,high_price=pos["target1"]*1.001,low_price=pos["stop"]*.999,trade_price=100.6)])
        paper_walk(state,k,"KRW-TEST2",bar,cut+pd.Timedelta(minutes=1))
        assert state["accounts"][k]["closed"][-1]["exit_reason"]=="손절"
        assert abs(state["accounts"][k]["closed"][-1]["r_multiple"]+1)<1e-8
    # Direct migration from current 16-account state retains all original records.
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"paper.json"
        prior=paper_v93_new_state()
        for k in V108_MODES: prior["accounts"].pop(k)
        prior["accounts"]["fast2"]["cash"]=9_999_101.
        prior["accounts"]["flow2"]["closed"]=[{"market":"KRW-OLD","pnl":23.}]
        atomic_json(p,prior)
        with patch.dict(globals(),{"PAPER_V93_STATE":p}):
            migrated=paper_v93_load()
            assert len(prior["accounts"])==16 and len(migrated["accounts"])==20
            assert all(migrated["accounts"][k]==a for k,a in prior["accounts"].items())
            assert all(migrated["accounts"][k]["cash"]==PAPER_CAPITAL and not migrated["accounts"][k]["closed"] for k in V108_MODES)
    print("V10.8 SELF-TEST PASS: 55%/거래대금·상대강도 완화, 800만원 독립, 0.7% 독립, 실제 저항, 가격/호가/급락 차단, 16계좌 보존")


def v107_self_test(row,signal_time):
    import tempfile
    from unittest.mock import patch
    signal=pd.Timestamp(signal_time).tz_convert("UTC")
    target=v107_target_close(signal)
    assert target==signal.ceil("min")+pd.Timedelta(minutes=1)
    assert v107_target_close(signal.floor("min"))==signal.floor("min")+pd.Timedelta(minutes=1)
    class FixedDate(datetime):
        @classmethod
        def now(cls,tz=None): return cls.clock.to_pydatetime().astimezone(tz)
    FixedDate.clock=signal
    sleep_calls=[]; api_calls=[]
    def sleep(secs):
        sleep_calls.append(secs); FixedDate.clock+=pd.Timedelta(seconds=secs)
    def bar(m,start,end):
        api_calls.append((m,start,end))
        if m=="KRW-DELAY": FixedDate.clock=end+pd.Timedelta(seconds=21)
        if m=="KRW-EMPTY": return pd.DataFrame()
        px=102. if m=="KRW-JUMP" else 100.6
        return pd.DataFrame([dict(ts=end-pd.Timedelta(minutes=1),opening_price=px,high_price=px,low_price=px,trade_price=px)])
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"paper.json"; q=Path(tmp)/"queue.json"; report=Path(tmp)/"report.json"
        old=paper_v93_new_state()
        for k in (*V107_MODES,*V108_MODES): old["accounts"].pop(k)
        old["accounts"]["radar"]["cash"]=9_999_123.
        atomic_json(p,old)
        with patch.dict(globals(),{"datetime":FixedDate,"PAPER_V93_STATE":p,"PAPER_V93_QUEUE":q,"PAPER_V93_REPORT":report,
            "v104_market_list":lambda:(["KRW-TEST","KRW-JUMP","KRW-EMPTY","KRW-DELAY"],[],[]),
            "markets_and_warnings":lambda:(["KRW-TEST","KRW-JUMP","KRW-EMPTY","KRW-DELAY"],{}),
            "paper_minute_bars":bar}),patch.dict(os.environ,{"PAPER_V93_ENABLED":"1"}),patch.object(time,"sleep",sleep):
            r={"market":"KRW-TEST","rr_strategy":{"strategy_plans":row["plans"]}}
            # No API or sleep when no new fast pending, including old ledgers.
            assert v107_fast_pass(wait=True,no_telegram=True)==0 and not api_calls and not sleep_calls
            paper_v93_enqueue([r],signal,fast=True); paper_v93_enqueue([r],signal,fast=True)
            queue=paper_v93_queue_load()
            assert len(queue["pending"])==6
            assert len([x for x in queue["pending"] if x["kind"] in V107_MODES])==3
            assert v107_fast_pass(wait=False,no_telegram=True)==0 and not api_calls and not sleep_calls
            assert v107_fast_pass(wait=True,no_telegram=True)==3
            assert len(sleep_calls)==1 and 0<sleep_calls[0]<=121
            state=paper_v93_load()
            assert len(state["accounts"])==20 and state["accounts"]["radar"]["cash"]==9_999_123.
            assert len([c for c in api_calls if c[0]=="KRW-TEST"])==1
            for k,source in V107_TO_FLOW.items():
                pos=state["accounts"][k]["positions"]["KRW-TEST"]
                assert pd.Timestamp(pos["entry_at"])==target and pd.Timestamp(pos["entry_observed_at"])==target+pd.Timedelta(seconds=1)
                assert abs(rr_net(pos["entry"],pos["stop"],pos["target1"])[0]-V106_RATIOS[source])<1e-8
                assert pos["fast_source_id"].startswith(source+":")
            # Same-workflow baseline cannot acquire the artificially waited minute.
            paper_v93_run(True)
            assert all(not a["positions"] for k,a in paper_v93_load()["accounts"].items() if k in V106_MODES)
            assert len(paper_v93_queue_load()["pending"])==3
            assert v107_fast_pass(wait=True,no_telegram=True)==0
            FixedDate.clock=signal.ceil("min")+pd.Timedelta(minutes=5,seconds=5)
            paper_v93_run(True)
            assert all("KRW-TEST" in paper_v93_load()["accounts"][k]["positions"] for k in V106_MODES)
            assert "빠른 1m" in paper_saved_report(True)
            # Off-window entry, missing minute, and price bounds must not fill.
            for m in ("KRW-JUMP","KRW-EMPTY","KRW-DELAY","KRW-LATE"):
                newtime=FixedDate.clock+pd.Timedelta(minutes=3)
                FixedDate.clock=newtime
                rr={"market":m,"rr_strategy":{"strategy_plans":row["plans"]}}
                paper_v93_enqueue([rr],newtime,fast=True)
                due=v107_target_close(newtime)
                FixedDate.clock=due+pd.Timedelta(seconds=21 if m=="KRW-LATE" else 1)
                n=len(api_calls)
                assert v107_fast_pass(wait=False,no_telegram=True)==0
                if m=="KRW-LATE": assert len(api_calls)==n
                records=[a for a in paper_v93_queue_load()["audit"].values() if a["market"]==m and a["strategy"] in V107_MODES]
                assert len(records)==3
                expected="expired" if m in ("KRW-LATE","KRW-DELAY") else "rejected"
                assert all(a["status"]==expected for a in records),records
                assert all(m not in paper_v93_load()["accounts"][k]["positions"] for k in V107_MODES)
            # Market-independent exit rules, source linkage and matched report.
            state=paper_v93_load()
            for k,source in V107_TO_FLOW.items():
                for arm in (k,source):
                    pos=state["accounts"][arm]["positions"]["KRW-TEST"]
                    paper_sell(state,arm,pos,pos["qty"],pos["target1"],"1차 목표",FixedDate.clock.floor("min"))
            assert "공통 1건" in v107_fast_report(state)
            assert all(state["accounts"][k]["closed"][0]["fast_source_id"] for k in V107_MODES)
    print("V10.7 FAST SELF-TEST PASS: 첫 완전 1m, 20초 기한, 가격 재검증, 실패·지연 무체결, 기존 13계좌 보존, 5분 비교, 중복 방지, 공통 종료 비교")


def paper_display_self_test():
    import unittest.mock as mock
    assert paper_display_price(8.3449)=="8.34"
    assert paper_display_price(9.0525)=="9.05"
    assert paper_display_price(92.5343)=="92.53"
    assert paper_display_price(98.0972)=="98.1"
    assert paper_display_price(8.345)=="8.35"
    assert paper_display_price(0.00053823)=="0.0005382"
    assert paper_display_price(0.00000000001)=="0.00000000001"
    assert paper_display_price(10_000)=="10,000"
    assert paper_display_price(None)=="미확인"
    assert paper_plan_text(8.53,8.3449,9.0525)=="손절 8.34원 (-2.37%) | 익절 목표 9.05원 (+5.91%)"
    assert paper_plan_text(94.,92.5343,98.0972)=="손절 92.53원 (-1.76%) | 익절 목표 98.1원 (+4.15%)"
    assert "2차 익절 목표" in paper_plan_text(8.53,8.3449,9.0525,9.5)
    state=paper_v93_new_state()
    cutoff=pd.Timestamp("2027-01-02T15:28:00+09:00")
    row={"market":"KRW-WLFI"}
    bracket=(8.3449,9.0525,None)
    with mock.patch.dict(globals(),{"paper_bracket":lambda *args:bracket}):
        assert paper_open(state,"radar",row,8.53,cutoff,"format-test","2027-01-02")
    pos=state["accounts"]["radar"]["positions"]["KRW-WLFI"]
    assert (pos["entry"],pos["stop"],pos["target1"])==(8.53,8.3449,9.0525)
    assert "손절 8.34원 (-2.37%)" in state["pending_alerts"][-1]["body"]
    assert "익절 목표 9.05원 (+5.91%)" in state["pending_alerts"][-1]["body"]
    assert "손절 8.34원 (-2.37%)" in paper_report_open("radar",pos)
    paper_sell(state,"radar",pos,pos["qty"],pos["target1"],"1차 목표",cutoff)
    record=state["accounts"]["radar"]["closed"][-1]
    assert record["fills"][0]["reference_price"]==9.0525
    assert abs(record["return_pct"]-paper_reference_return(8.53,9.0525))<1e-8
    assert "최종 청산 9.05원" in state["pending_alerts"][-1]["body"]
    assert "청산 9.05원" in paper_report_closed("radar",record)
    print("V10.8.1 DISPLAY SELF-TEST PASS: 순손절/익절률, 반올림, 저가 코인, 정확한 가상 체결가·장부 유지")


def paper_notification_self_test():
    """Migration, timestamp semantics, late replay, failed sends and duplicate suppression."""
    import tempfile
    from unittest.mock import patch
    now=datetime(2027,1,2,10,28,tzinfo=TZ)
    old_bar=pd.Timestamp("2027-01-02T01:34:00+09:00")
    state=paper_v93_new_state()
    sentinel={"market":"KRW-OLD","pnl":-49456}
    state["accounts"]["reversal"]["closed"].append(sentinel)
    state["accounts"]["reversal"]["cash"]-=49456
    state["pending_alerts"]=["🔴 추세 전환 KITE 가상종료 손절 | -4.95% (-49,456원)"]*2
    for k in ("notification_schema","sent_alerts","archived_legacy_alerts"): state.pop(k)
    accounts=json.dumps(state["accounts"],sort_keys=True)
    class FixedDate(datetime):
        @classmethod
        def now(cls,tz=None): return cls.clock.astimezone(tz)
    FixedDate.clock=now
    calls=[]; fail=[True]
    def send(msg):
        calls.append(msg)
        assert len(msg.encode("utf-16-le"))//2<=PAPER_ALERT_BATCH_LIMIT
        return not fail[0]
    with tempfile.TemporaryDirectory() as tmp, patch.dict(globals(),{"datetime":FixedDate,"paper_send":send}), patch.object(time,"sleep",lambda _s:None):
        path=Path(tmp)/"state.json"
        assert paper_prepare_alerts(state)==1
        assert state["pending_alerts"]==[] and len(state["archived_legacy_alerts"])==1
        assert json.dumps(state["accounts"],sort_keys=True)==accounts
        assert paper_prepare_alerts(state)==0
        assert paper_event(state,"🔴 가상손절 | KITE",key=("fill","reversal","KITE","signal",1),kind="exit",occurred_at=old_bar)
        assert not paper_event(state,"동일 이벤트",key=("fill","reversal","KITE","signal",1),kind="exit",occurred_at=old_bar)
        assert paper_event(state,"🟢 가상매수 | PRL",key=("entry","short4h","PRL","signal"),kind="entry",occurred_at=now)
        assert not paper_flush_alerts(state,path)
        assert "발송 01/02 10:28 KST" in calls[-1]
        assert "청산 추정 분봉 01/02 01:34~01:35 KST" in calls[-1]
        assert "지연 8시간 53분" in calls[-1] and "과거 분봉 확인" in calls[-1]
        assert "가상체결 01/02 10:28 KST" in calls[-1]
        assert len(state["pending_alerts"])==2 and not state["sent_alerts"]
        state=json.loads(path.read_text(encoding="utf-8"))
        paper_prepare_alerts(state)
        assert state["pending_alerts"][0]["attempts"]==1
        fail[0]=False
        FixedDate.clock=now+timedelta(minutes=12)
        assert paper_flush_alerts(state,path)
        assert "재시도 #1" in calls[-1] and "발송 01/02 10:40 KST" in calls[-1]
        assert "확인 지연 533분 / 발송 대기 12분" in calls[-1]
        assert state["pending_alerts"]==[] and len(state["sent_alerts"])==2
        state=json.loads(path.read_text(encoding="utf-8"))
        assert not paper_event(state,"동일 이벤트",key=("fill","reversal","KITE","signal",1),kind="exit",occurred_at=old_bar)
        n=len(calls); assert paper_flush_alerts(state,path) and len(calls)==n
        assert json.dumps(state["accounts"],sort_keys=True)==accounts
        for i in range(6):
            paper_event(state,"테스트 "+"가"*900,key=("long",i),kind="decision",occurred_at=FixedDate.clock)
        n=len(calls); assert paper_flush_alerts(state,path)
        assert len(calls)-n>=2 and len(state["sent_alerts"])==8
        assert all(len(m.encode("utf-16-le"))//2<=PAPER_ALERT_BATCH_LIMIT for m in calls)
    print("V10.6.1 ALERT SELF-TEST PASS: 과거 문자열 보존, 체결 분봉/확인/발송 시각 분리, 지연·실패 재시도, 재시작 중복방지, 길이 제한, 계좌 보존")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Upbit PRO Scanner V10.8.1 (V10.8 전략 유지 / 가상 알림 표시 개선)")
    parser.add_argument("--backtest-days",type=int,default=0,choices=range(0,91),metavar="0..90")
    parser.add_argument("--no-telegram",action="store_true")
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--watch",action="store_true",help="급등 레이더 + 기존 장중 5분 감시와 신규 알림")
    parser.add_argument("--radar",action="store_true",help="급등 레이더만 확인")
    parser.add_argument("--short4h",action="store_true",help="V10 4시간봉 단기 스윙만 확인")
    parser.add_argument("--paper-v93",action="store_true",help="V10.8 20전략 가상 계좌 검증(실제 주문 없음)")
    parser.add_argument("--paper",action="store_true",help="가상 계좌 모니터링 전용(실주문 없음)")
    parser.add_argument("--paper-report",action="store_true",help="저장된 상세 가상매매 성적표 읽기/전송 (기록 변경 없음)")
    parser.add_argument("--verbose",action="store_true",help="전체 상세 로그 출력(텔레그램은 요약 유지)")
    args=parser.parse_args()
    if args.self_test:
        self_test()
        watch_self_test()
        pattern_self_test()
        v93_self_test()
        v94_self_test()
        v941_self_test()
        s10_self_test()
        paper_report_self_test()
        paper_audit_self_test()
        v104_self_test()
        v105_self_test()
        v106_self_test()
        paper_notification_self_test()
        paper_display_self_test()
    elif args.watch:
        try:
            radar104_run(args.no_telegram,fast_entry=True,relaxed=True)
        except APIError as e:
            if "IP 차단" in str(e): raise
            print("급등 레이더 API 확인 보류: 기존 장중 감시는 계속")
        except Exception as e:
            print("급등 레이더 확인 보류:",type(e).__name__,"기존 장중 감시는 계속")
        shared=None; old_error=None
        try:
            shared=watch_run(args.no_telegram)
        except APIError as e:
            if "IP 차단" in str(e): raise
            old_error=e; print("기존 일봉 장중 감시 조회 보류, V10 단기 스윙 계속")
        except Exception as e:
            old_error=e; print("기존 감시 오류, V10 단기 스윙 계속:",type(e).__name__)
        s10_run(args.no_telegram,shared)
        if old_error is not None: raise RuntimeError("기존 장중 감시 일부 오류: 로그 확인") from old_error
    elif args.short4h:
        s10_run(args.no_telegram)
    elif args.radar:
        radar104_run(args.no_telegram,fast_entry=True,relaxed=True)
    elif args.paper_report:
        paper_saved_report(args.no_telegram)
    elif args.paper_v93:
        v107_fast_pass(wait=False,no_telegram=args.no_telegram)
        paper_v93_run(args.no_telegram)
    elif args.paper:
        paper_run(args.no_telegram)
    else:
        run(args.backtest_days,args.no_telegram,args.verbose)
