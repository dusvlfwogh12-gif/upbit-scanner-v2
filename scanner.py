#!/usr/bin/env python3
# UPBIT PRO SCANNER V8 | 조회 전용, 주문 기능 없음
import argparse
import json
import math
import os
import time
from datetime import datetime, timezone, timedelta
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
    rows = api("/market/all", {"isDetails": "true"})
    markets, warnings = [], {}
    for row in rows:
        market = row["market"]
        if not market.startswith("KRW-"):
            continue
        markets.append(market)
        event = row.get("market_event") or {}
        caution = event.get("caution") or {}
        if row.get("market_warning") == "CAUTION" or event.get("warning") or any(caution.values()):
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


def timeframe(market, now, unit):
    cut = pd.Timestamp(now).tz_convert("UTC").floor(f"{unit}min")
    df = candles(market,cut,unit)
    if len(df)<51 or df.ts.iloc[-1] != cut-pd.Timedelta(minutes=unit):
        return None, None
    c = df.trade_price
    e20,e50 = c.ewm(span=20,adjust=False).mean(),c.ewm(span=50,adjust=False).mean()
    up = bool(c.iloc[-1]>e20.iloc[-1]>e50.iloc[-1] and e20.iloc[-1]>e20.iloc[-3])
    return up, df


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


def enrich_mtf(row, now):
    h1,_ = timeframe(row["market"],now,60)
    h4,df4 = timeframe(row["market"],now,240)
    row.update(h1_up=h1,h4_up=h4,profile_poc=volume_profile_approx(df4))
    if h1 is None or h4 is None or row["week_up"] is None or row["rs7"] is None or row["rs20"] is None:
        return
    row["pro_score"]=int(row["daily_score"]+5*int(h1)+7*int(h4)+3*int(row["week_up"] is True))
    row["pro_grade"]="S" if row["pro_score"]>=90 else "A" if row["pro_score"]>=80 else "B" if row["pro_score"]>=70 else "C" if row["pro_score"]>=60 else "-"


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
            f' | 이전 고가 저항 {fnum(r["resistance"],4)} | 참고 손익비 {fnum(r["rr"],2)}'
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
    lines=["📡 UPBIT PRO SCANNER V8",now.strftime("%m/%d %H:%M KST"),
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
                     f' | 손절 참고 {format_price(r["stop_price"])}원(-{fnum(r["stop_percent"],1,"%")}) | 손익비 {fnum(r["rr"],2)}')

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
            "note":"현재 상장 마켓만 사용(생존편향), 200개 연속 일봉 필요. 다음 일봉 시가→해당 일봉 종가, 왕복 가정 비용 약 0.1%, 슬리피지 미반영. PRO/장중/호가 전략 검증 아님. 표본은 서로 중첩될 수 있음.",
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


def run(backtest_days=0, no_telegram=False):
    now=datetime.now(TZ)
    boundary=day_boundary(now)
    print("="*65)
    print("UPBIT PRO SCANNER V8")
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
        if i%30==0 or i==len(markets):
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
    shortlist=list({r["market"]:r for r in order[:SHORTLIST]+extra_candidates}.values())
    print("다중시간봉 상세 확인:",len(shortlist),flush=True)
    mtf_errors=0
    for i,row in enumerate(shortlist,1):
        try:
            enrich_mtf(row,now)
        except APIError as e:
            if "IP 차단" in str(e): raise
            mtf_errors+=1
        except Exception:
            mtf_errors+=1
        if i%10==0 or i==len(shortlist):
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
    healthy=(len(results)/len(markets)>=0.85 and (errors+stale)/len(markets)<=0.05)
    change=update_history(history,results,markets,now,boundary,healthy)
    if not healthy:
        print("경고:",change["warning"])
    coverage=f"{len(results)}/{len(markets)}개 일봉 (오류 {errors}, 부족 {short}, 누락 {stale})"
    print("\n========== 분석 통계 ==========")
    print(coverage,"| BTC 시장:",context[0],"| 상세 오류:",mtf_errors)
    print("V7 등급:",{g:sum(r["grade"]==g for r in results) for g in ("A","B","C","-")})
    print("PRO 점수 계산:",len(pros),"개 / 상세 대상",len(shortlist),"개")
    print("A등급 변화:",change)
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
    # 최신 전체 분석표: 확정 및 장중 지표를 구분된 키로 저장.
    atomic_json("scan_latest.json",{"version":"V8","run_at":now.isoformat(),
                "completed_day_end":boundary.isoformat(),"coverage":coverage,
                "market_context":context[0],"history_change":change,"results":order})
    # 매 예약 실행에서 요약 전송, 같은 예약 slot 재실행만 생략. 수동 실행은 항상 전송.
    summary=telegram_text(now,boundary,context,results,change,coverage)
    if live_a:
        summary+="\n\n🕒 장중 잠정 A(확정 아님): "+", ".join(f'{r["market"][4:]} {r["live_score"]}점' for r in live_a[:5])
    is_manual=os.getenv("GITHUB_EVENT_NAME","workflow_dispatch")!="schedule"
    # KST 09:10, 13:10, 19:10, 22:10 슬롯. 연속 실행/재시도로 중복 발송 방지.
    slot=f'{now.date()}-{max([h for h in (9,13,19,22) if h<=now.hour],default=0)}'
    if no_telegram:
        print("텔레그램 생략 옵션")
    elif not is_manual and history.get("telegram_slot")==slot:
        print("동일 예약 슬롯 이미 전송: 알림 생략")
    elif send_telegram(summary):
        if not is_manual:
            history["telegram_slot"]=slot
    if healthy:
        atomic_json(HISTORY_FILE,history)
        print("이력 저장 완료:",HISTORY_FILE)
    elif HISTORY_FILE.exists():
        print("이전 이력 유지")
    else:
        raise RuntimeError("첫 스캔 데이터 부족: 기준점 저장 보류")
    print("\nV8 스캔 완료!")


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
    print("SELF-TEST PASS: 일봉 경계, V7 보존, 지표, 장중 분리, 이력, 백테스트, 알림 문자열")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Upbit PRO Scanner V8")
    parser.add_argument("--backtest-days",type=int,default=0,choices=range(0,91),metavar="0..90")
    parser.add_argument("--no-telegram",action="store_true")
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        self_test()
    else:
        run(args.backtest_days,args.no_telegram)
