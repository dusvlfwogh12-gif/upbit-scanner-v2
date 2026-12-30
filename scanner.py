#!/usr/bin/env python3
# UPBIT PRO SCANNER V9.4.1 | 조회 전용, 주문 기능 없음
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
