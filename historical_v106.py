#!/usr/bin/env python3
"""Read-only V10.6 historical replay. Requires existing V10.6 scanner.py and pandas.
Historical orderbook is unavailable: NEVER labels a replay candidate as actual S.
Writes only replay_out/; does not mutate scanner history, paper accounts, or alerts.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

S = None
COLS = ["opening_price","high_price","low_price","trade_price",
        "candle_acc_trade_volume","candle_acc_trade_price"]
FOCUS = ["KRW-CTC","KRW-META2","KRW-ZKC","KRW-POWR","KRW-PRL","KRW-ICNT"]
CAPITAL=10_000_000
NOTIONAL=1_000_000
MAX_POS=5
HOLD_MIN=90
COOLDOWN_MIN=20
KST="Asia/Seoul"


def load_scanner(path):
    global S
    spec=importlib.util.spec_from_file_location("scanner_v106_replay_source",path)
    if not spec or not spec.loader:
        raise SystemExit("scanner.py 파일을 찾을 수 없습니다.")
    S=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=S
    spec.loader.exec_module(S)
    needed=("v106_flow_sample","v106_regime","v106_patterns","v106_pre","v106_setup",
            "v106_bracket_check","v104_features","v104_context","api","v104_market_list")
    if not all(hasattr(S,x) for x in needed) or S.V106_RATIOS!={"flow15":1.5,"flow2":2.,"flow3":3.}:
        raise SystemExit("V10.6 scanner.py가 필요합니다. 기존 파일과 호환되지 않습니다.")


def tsstr(t):
    return pd.Timestamp(t).isoformat() if t is not None else None


def kst(t):
    return pd.Timestamp(t).tz_convert(KST).strftime("%m/%d %H:%M")


def now_utc():
    return pd.Timestamp.now(tz="UTC")


def grid_end(t):
    # Scheduled watch minutes 02,07,...,57; KST offset is whole hours.
    return (t-pd.Timedelta(minutes=2)).floor("5min")+pd.Timedelta(minutes=2)


def fetch_window(market,unit,start,end):
    """Download completed historical bars only; fill known no-trade intervals
    with prior close and zero turnover, not backwards from future candles."""
    delta=pd.Timedelta(minutes=unit)
    start=start.floor(f"{unit}min")
    end=end.floor(f"{unit}min")
    before=end; frames=[]; done=False
    # Max real rows cannot exceed time slots. Stop on malformed pagination.
    max_pages=math.ceil((end-start)/delta/200)+4
    for _ in range(max_pages):
        raw=S.api(f"/candles/minutes/{unit}",{"market":market,"count":200,"to":before.isoformat()})
        if not isinstance(raw,list):
            raise S.APIError("캔들 응답 형식 이상")
        if not raw:
            done=True; break
        d=S.candle_frame(raw,before)
        if len(d)!=len(raw) or d.empty or d.ts.iloc[0]>=before:
            raise S.APIError("캔들 페이지 검증 실패")
        vals=d[COLS].to_numpy(float)
        if not np.isfinite(vals).all() or not ((d.low_price<=d.opening_price)&
                (d.opening_price<=d.high_price)&(d.low_price<=d.trade_price)&
                (d.trade_price<=d.high_price)&(d.candle_acc_trade_volume>0)&
                (d.candle_acc_trade_price>0)).all():
            raise S.APIError("캔들 가격/거래량 이상")
        if not (d.ts.dt.floor(f"{unit}min")==d.ts).all():
            raise S.APIError("캔들 시각 정렬 오류")
        frames.append(d[["ts",*COLS]])
        before=d.ts.iloc[0]
        if before<=start or len(raw)<200:
            done=True; break
    if not done:
        raise S.APIError("캔들 페이지 한도 초과")
    if not frames:
        return pd.DataFrame(columns=["ts",*COLS,"synthetic"])
    combined=pd.concat(frames,ignore_index=True).sort_values("ts")
    if combined.ts.duplicated().any():
        raise S.APIError("캔들 페이지 중복")
    combined=combined.set_index("ts")
    first=combined.index[0]
    idx=pd.date_range(max(first,start),end-delta,freq=delta,tz="UTC")
    if len(idx)==0: return pd.DataFrame(columns=["ts",*COLS,"synthetic"])
    real=idx.isin(combined.index)
    z=combined.reindex(idx)
    z["synthetic"]=~real
    close=z.trade_price.copy()
    if pd.isna(close.iloc[0]):
        preceding=combined.loc[combined.index<idx[0],"trade_price"]
        if preceding.empty: raise S.APIError("무체결 구간 기준 종가 부족")
        close.iloc[0]=preceding.iloc[-1]
    close=close.ffill()
    for c in COLS[:4]: z.loc[~real,c]=close[~real]
    for c in COLS[4:]: z.loc[~real,c]=0.
    z=z.loc[z.index>=start].copy()
    z["ts"]=z.index
    return z[["ts",*COLS,"synthetic"]]


def feature_fast(d,unit,slots):
    """Vectorized necessary preconditions from v104_features; full scanner
    functions are still called on every candidate. Not a substitute EMA."""
    if d.empty: return pd.DataFrame()
    c=d.trade_price; a=d.candle_acc_trade_price; v=d.candle_acc_trade_volume
    active=(a>0)&(v>0)
    aa=a.where(active).shift(1); vv=v.where(active).shift(1)
    base_a=pd.concat([aa.rolling(20,min_periods=10).mean(),aa.rolling(20,min_periods=10).median()],axis=1).max(axis=1)
    base_v=pd.concat([vv.rolling(20,min_periods=10).mean(),vv.rolling(20,min_periods=10).median()],axis=1).max(axis=1)
    ratio=pd.concat([a/base_a,a.rolling(3).mean()/base_a],axis=1).max(axis=1)
    valid=(active & (active.rolling(20).sum()>=12)&(active.rolling(5).sum()>=3)
           &(active.shift(1).rolling(20).sum()>=10)&(base_a>=100_000*unit)&(base_v>0)
           &(np.arange(len(d))>=slots-1))
    return pd.DataFrame({"valid":valid,"a":a,"ratio_a":ratio,"ret":100*(c/c.shift(1)-1),
                         "ret3":100*(c/c.shift(3)-1),"ret12":100*(c/c.shift(12)-1),
                         "bull":(c>c.shift(1))&(c>d.opening_price)&(active.rolling(5).sum()==5)&(active.rolling(30).sum()>=24)},index=d.index)


def exact_frame(d,end,unit,slots):
    if d.empty: return None
    delta=pd.Timedelta(minutes=unit)
    z=d.loc[end-slots*delta:end-delta]
    if len(z)!=slots or z.index[-1]!=end-delta or z.index[0]!=end-slots*delta or bool(z.synthetic.iloc[-1]):
        return None
    return S.v104_features(z.reset_index(drop=True),unit)


def regimes(fast,markets,scans):
    out={}
    for t in scans:
        k=t.floor("5min")-pd.Timedelta(minutes=5)
        b=fast.get("KRW-BTC")
        btc=None
        if b is not None and k in b.index and bool(b.at[k,"valid"]):
            btc={"ret3":float(b.at[k,"ret3"]),"ret12":float(b.at[k,"ret12"])}
        returns=[]
        for m in markets:
            if m=="KRW-BTC": continue
            d=fast.get(m)
            if d is not None and k in d.index and bool(d.at[k,"valid"]):
                r=S.finite(d.at[k,"ret3"])
                if r is not None: returns.append(r)
        out[t]=S.v106_regime(btc,returns,len([m for m in markets if m!="KRW-BTC"]))
    return out


def chart_context(d1,d5,t,reg):
    """Exact V10.6 feature/structure conditions except unknown historical
    current tick/book and CVD. Latest completed 1m close is signal proxy."""
    f1=exact_frame(d1,t,1,72); f5=exact_frame(d5,t.floor("5min"),5,120)
    if not f1 or not f5 or not S.v106_pre(f5):
        return None
    f15,ctx=S.v104_context(f5["df"],t.floor("5min"))
    if not f15 or not ctx or reg.get("name") not in ("상승 우세","혼조"):
        return None
    p=f1["close"] # historical signal price proxy, never synthesized from future tick
    if (f5["ret"]>=3 or f5["ret3"]>=5 or f5["ret12"]>=10 or f1["ret"]>=1.8
            or p/f5["ema20"]>1.035 or p/f1["ema20"]>1.028
            or f1["upper_wick"]>.55 or (ctx["ret3h"]<-4 and not ctx["rising"])):
        return None
    if f5["amount"]<12_000_000 or f5["ratio_a"]<1.2 or f1["ratio_a"]<1.1:
        return None
    if f5["ret3"]-reg["btc15"]<0:
        return None
    return f1,f5,reg


def plans_for(ctx,market,sample=None):
    f1,f5,reg=ctx; p=f1["close"]
    pats=S.v106_patterns(f1,sample); opts=[]
    for pat in pats:
        if reg["name"]=="혼조" and pat["type"] in ("squeeze106","retest106") and f5["ret3"]<0:
            continue
        plans,_=S.v106_setup(f1,f5,pat,p)
        if plans:
            opts.append((len(plans),pat["strength"],max(z["current"]["space_rr"] for z in plans.values()),pat,plans))
    if not opts: return None
    _,_,_,pat,plans=max(opts,key=lambda x:x[:3])
    for st in plans.values():
        st["pattern"]["comparison_id"]=f'{market}:{pat["confirmed_at"]}:{pat["type"]}'
    return {"pattern":pat["name"],"pattern_type":pat["type"],"plans":plans,
            "grade":"S형" if "flow3" in plans else "2R형" if "flow2" in plans else "1.5R형",
            "price":p,"regime":reg["name"],"relative":f5["ret3"]-reg["btc15"]}


def cvd_shape_possible(ctx):
    # A CVD-only chart shape can be offered for real trade lookup, but it
    # is NOT called a confirmed CVD pattern unless the tape actually passes.
    f1=ctx[0]; z=f1["df"].iloc[-30:]; a=z.candle_acc_trade_price>0
    if len(z)<30 or a.sum()<24 or not a.iloc[-5:].all(): return False
    c=z.trade_price; p=float(c.iloc[-1])
    if p<=float(c.iloc[-2]) or p<=float(z.opening_price.iloc[-1]): return False
    r=100*(float(c.iloc[-2])/float(z.opening_price.iloc[-5])-1)
    top=float(z.high_price.iloc[-4:-1].max())
    return -3<=r<=.30 and p>top and p/top<=1.012


def fetch_flow(m,t):
    # Upbit historic trades are UTC-day addressed, not 7*24h from end.
    days=(now_utc().date()-t.date()).days
    if not 0<=days<=7: return None,"최근 7일 체결 조회 범위 초과"
    params={"market":m,"count":200,"to":t.strftime("%H:%M:%S")}
    if days: params["days_ago"]=days
    try:
        raw=S.api("/trades/ticks",params)
        f=S.v106_flow_sample(raw,t.to_pydatetime(),m)
        if f is None: return None,"체결 시간범위/최신성/표본 부족"
        if f["buy_share"]<.60 or f["cvd_krw"]<=0 or f["amount"]<1_000_000:
            return f,"매수압력 조건 미충족"
        return f,"통과"
    except S.APIError as e:
        if "IP 차단" in str(e): raise
        return None,"체결 API 조회 실패"


def spread_indices(n,limit):
    """Deterministic equal-spaced sampling across candidate times, not
    choosing by future return; limit=0 disables optional historical tape."""
    if n<=0 or limit<=0: return set()
    if n<=limit: return set(range(n))
    if limit==1: return {n//2}
    return set(int(round(i*(n-1)/(limit-1))) for i in range(limit))


def future_excursion(d1,t,end,p):
    if t+pd.Timedelta(minutes=60)>end: return None
    z=d1.loc[t:t+pd.Timedelta(minutes=59)]
    z=z[~z.synthetic]
    if z.empty: return None
    return {"mfe60_pct":100*(float(z.high_price.max())/p-1),
            "mae60_pct":100*(float(z.low_price.min())/p-1),
            "actual_minutes60":len(z),
            "first_plus3_min":next((float((x-t).total_seconds()/60+1) for x,r in z.iterrows() if r.high_price>=p*1.03),None)}


def result_for_arm(m,t,d1,end,st):
    """Entry five minutes later at the most recent completed 1m close,
    no same-entry candle OHLC lookahead; use existing V10.6 bracket check."""
    et=t+pd.Timedelta(minutes=5)
    key=et-pd.Timedelta(minutes=1)
    base={"entry_at":tsstr(et),"market":m,"arm":st["pattern"]["mode"],
          "signal_at":tsstr(t),"comparison_id":st["pattern"]["comparison_id"],
          "pattern":st["pattern"]["name"],"risk_signal_pct":st["current"]["risk_pct"],
          "signal_price":st["live_price"],"resistance":st["current"]["resistance"]}
    if et>end or key not in d1.index or bool(d1.at[key,"synthetic"]):
        return {**base,"status":"미체결","reason":"다음 조회의 완료 1분봉 없음/종료"}
    p=float(d1.at[key,"trade_price"])
    bracket,why=S.v106_bracket_check({"rr_strategy":st},p)
    if bracket is None:
        return {**base,"status":"미체결","reason":why,"entry_price_observed":p}
    stop,target,_=bracket; qty=NOTIONAL/(p*S.RR_BUY)
    risk=NOTIONAL-qty*stop*S.RR_SELL
    deadline=et+pd.Timedelta(minutes=HOLD_MIN)
    z=d1.loc[et:end-pd.Timedelta(minutes=1)]
    real=z[~z.synthetic]
    # Fast vectorized trigger selection; the stop wins simultaneous hits.
    triggers=real[(real.low_price<=stop)|(real.high_price>=target)|(real.ts+pd.Timedelta(minutes=1)>=deadline)]
    out={**base,"entry_price":p,"stop":stop,"target":target,"risk_pct":100*risk/NOTIONAL,"qty":qty}
    if triggers.empty:
        mark=float(real.trade_price.iloc[-1]) if not real.empty else p
        mark_at=real.index[-1]+pd.Timedelta(minutes=1) if not real.empty else et
        return {**out,"status":"보유","exit_at":None,"mark":mark,"mark_at":tsstr(mark_at),
                "mark_stale":(end-mark_at).total_seconds()>120,"pnl":None}
    b=triggers.iloc[0]; bt=pd.Timestamp(b.ts)
    if b.low_price<=stop:
        price=min(float(b.opening_price),stop); reason="손절"
    elif b.high_price>=target:
        price=target; reason="목표"
    else:
        price=float(b.trade_price); reason="90분 만기"
    pnl=qty*price*S.RR_SELL-NOTIONAL
    return {**out,"status":"종료","exit_at":tsstr(bt+pd.Timedelta(minutes=1)),"exit_price":price,
            "exit_reason":reason,"pnl":pnl,"return_pct":100*pnl/NOTIONAL,"realized_r":pnl/risk,
            "same_bar_both":bool(b.low_price<=stop and b.high_price>=target)}


def signal_record(m,t,cohort,row,d1,end,sample=None):
    return {"market":m,"signal_at":tsstr(t),"cohort":cohort,"grade":row["grade"],"pattern":row["pattern"],
            "price":row["price"],"regime":row["regime"],"relative":row["relative"],
            "arms":list(row["plans"]),"space_rr":max(x["current"]["space_rr"] for x in row["plans"].values()),
            "tape":sample,"future":future_excursion(d1,t,end,row["price"]),
            "orders":[result_for_arm(m,t,d1,end,st) for st in row["plans"].values()]}


def replay_market(m,d5,fast5,reg,scans,start,end,check_limit):
    counts=Counter(); candidates=[]; signals=[]
    # Fast necessary 5m gates, then real 1m API data only if it can matter.
    possible=[]
    for t in scans:
        if reg[t]["name"] not in ("상승 우세","혼조"):
            counts["시장 보류"]+=1; continue
        k=t.floor("5min")-pd.Timedelta(minutes=5)
        if k not in fast5.index: continue
        x=fast5.loc[k]
        if (x.valid and x.a>=12_000_000 and x.ratio_a>=1.2 and x.ret<3 and x.ret3<5 and x.ret12<10 and x.ret3>=reg[t]["btc15"]):
            possible.append(t)
    counts["5m 필요조건 통과"]=len(possible)
    if not possible: return signals,counts,[]
    d1=fetch_window(m,1,start-pd.Timedelta(minutes=90),end)
    if d1.empty:
        raise S.APIError("1m 데이터 없음")
    fast1=feature_fast(d1,1,72)
    for t in possible:
        k=t-pd.Timedelta(minutes=1)
        if k not in fast1.index: continue
        x=fast1.loc[k]
        if not (x.valid and x.bull and x.ratio_a>=1.1 and x.ret<1.8): continue
        ctx=chart_context(d1,d5,t,reg[t])
        if not ctx: continue
        row=plans_for(ctx,m)
        if row:
            signals.append(signal_record(m,t,"chart",row,d1,end))
        if row or cvd_shape_possible(ctx):
            candidates.append((t,bool(row)))
    counts["차트 계획"]=sum(x["cohort"]=="chart" for x in signals)
    counts["체결 조회 가능 후보"]=len(candidates)
    indices=spread_indices(len(candidates),check_limit)
    checks=[]
    for i in sorted(indices):
        t,_=candidates[i]
        counts["체결 조회 시도"]+=1
        flow,why=fetch_flow(m,t)
        counts["체결 "+why]+=1
        checks.append({"market":m,"signal_at":tsstr(t),"result":why,"sample":flow})
        if why!="통과": continue
        ctx=chart_context(d1,d5,t,reg[t])
        if ctx:
            row=plans_for(ctx,m,flow)
            if row:
                signals.append(signal_record(m,t,"tape",row,d1,end,flow))
    counts["체결 미조회(예산)"]=len(candidates)-len(indices)
    counts["체결 확인+구조 계획"]=sum(x["cohort"]=="tape" for x in signals)
    return signals,counts,checks


def account_sim(signals,cohort,arm):
    """Independent 10m account, 1m each, 5 concurrent, once/market/KST day.
    Consume signals in time order, no selection by future outcomes."""
    orders=[]
    for sig in signals:
        if sig["cohort"]==cohort:
            for z in sig["orders"]:
                if z["arm"]==arm:
                    orders.append({**z,"cohort":cohort,"grade":sig["grade"]})
    orders.sort(key=lambda x:(x["signal_at"],x["market"]))
    last={}; entered=set(); cash=float(CAPITAL); active={}; closed=[]; chosen=[]
    rejected=Counter(); peak=float(CAPITAL); realized=0.; realized_mdd=0.
    def release(until=None):
        nonlocal cash,realized,peak,realized_mdd
        due=sorted((z for z in active.values() if z["exit_at"] is not None and (until is None or z["exit_at"]<=until)),key=lambda z:(z["exit_at"],z["market"]))
        for z in due:
            cash+=NOTIONAL+z["pnl"]; realized+=z["pnl"]
            closed.append(z); del active[z["market"]]
            eq=CAPITAL+realized; peak=max(peak,eq); realized_mdd=max(realized_mdd,100*(1-eq/peak))
    for z in orders:
        market=z["market"]; t=pd.Timestamp(z["signal_at"]); et=z["entry_at"]
        prev=last.get(market)
        if prev and (t-prev[0]).total_seconds()<COOLDOWN_MIN*60 and not (prev[1]=="2R형" and z["grade"]=="S형"):
            rejected["20분 신호 중복 제한"]+=1; continue
        last[market]=(t,z["grade"])
        release(et)
        if z["status"]=="미체결":
            rejected[z["reason"]]+=1; continue
        day=(market,pd.Timestamp(et).tz_convert(KST).date().isoformat())
        if market in active or day in entered:
            rejected["보유/동일 날짜 재진입 제한"]+=1; continue
        if len(active)>=MAX_POS or cash<NOTIONAL:
            rejected["최대 보유/현금 부족"]+=1; continue
        entered.add(day); active[market]=z; chosen.append(z); cash-=NOTIONAL
    release()
    n=len(closed); w=sum(z["pnl"]>0 for z in closed)
    eq=cash+sum(z["qty"]*z["mark"]*S.RR_SELL for z in active.values())
    stats={"cohort":cohort,"arm":arm,"signals":len(orders),"entered":len(chosen),"closed":n,
           "wins":w,"win_rate_pct":100*w/n if n else None,"realized_pnl":realized,"equity":eq,
           "return_pct":100*(eq/CAPITAL-1),"mean_r":sum(z["realized_r"] for z in closed)/n if n else None,
           "open":len(active),"stale_open":sum(z.get("mark_stale",False) for z in active.values()),
           "realized_drawdown_pct":realized_mdd,"rejects":dict(rejected)}
    return stats,chosen


def summary_text(report):
    lines=["# UPBIT V10.6 과거 검증 (실제 S 아님)",
           f'기간 KST: {kst(report["start"])} ~ {kst(report["end"])}',
           f'현재 정상 거래지원 목록 중 {report["selected"]}/{report["universe"]}종목 선택 | 5m 성공 {report["valid5"]} | 상세 선별 완료 {report["processed"]}',
           f'선택 방식: {report["selection"]}',
           "현재 제외/주의 종목은 과거에 거래 가능했어도 미검사.",
           f'실패/보류: {len(report["errors"])}종목 | 시장 확인 가능 스캔 {report["regime_ok"]}/{report["scans"]}',
           "", "⚠️ 과거 호가/스프레드/당시 거래소 경보 미확인. 실제 S등급 횟수는 산출 불가.",
           "5분 고정 과거 스캔(실제 GitHub 지연·순환 선별은 미재현), 당시 완료 1m 종가를 가격 대용으로 사용.",
           "현재 상장·주의 목록 및 파일 버전 기준이므로 상장폐지/과거 상태·현재 표본 선택 편향 존재.",
           "", "## 포착 횟수",
           "| 검증 | 1.5R+ | 2R+ | 3R+ | 3R+ 종목수 | 60분 내 +3% 도달/관측 |",
           "|---|---:|---:|---:|---:|---:|"]
    for k,label in (("chart","차트 구조만"),("tape","차트 + 체결 표본")):
        x=report["signals"][k]
        lines.append(f'| {label} | {x["flow15"]} | {x["flow2"]} | {x["flow3"]} | {x["markets3"]} | {x["peak3"]}/{x["future_observed"]} |')
    c=report["counts"]
    lines += ["",f'과거 체결 조회 시도 {c.get("체결 조회 시도",0)} / 후보 {c.get("체결 조회 가능 후보",0)} | '
              f'매수압력 통과 {c.get("체결 통과",0)} | 미조회(호출 예산) {c.get("체결 미조회(예산)",0)}',
              "※ 60분 내 +3%는 신호가 대비 최고가 비교이며, 실제 체결이나 익절·승률이 아님. 중복 스캔 포함.",
              "", "## 독립 가상계좌 (각 1천만원, 1회 100만원)",
              "| 검증 | 목표 | 진입/종료 | 승률 | 순실현손익 | 평가수익률 | 평균 R | 실현 MDD | 보유 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in report["accounts"]:
        win="표본 없음" if x["win_rate_pct"] is None else f'{x["win_rate_pct"]:.1f}%'
        mr="—" if x["mean_r"] is None else f'{x["mean_r"]:+.2f}'
        lines.append(f'| {"차트" if x["cohort"]=="chart" else "체결 확인"} | {S.V106_RATIOS[x["arm"]]:g}R | {x["entered"]}/{x["closed"]} | {win} | {x["realized_pnl"]:+,.0f}원 | {x["return_pct"]:+.2f}% | {mr} | {x["realized_drawdown_pct"]:.2f}% | {x["open"]} |')
    lines += ["", "같은 계좌 최대 5종목/종목당 당일 재진입 제한, 비용 편도 수수료·슬리피지 각 0.05%, 신호 5분 뒤 완료 1m에서 가격 검증, 동일 봉 손절 우선. "
              "평가수익률은 종료+보유의 마지막 확인가 기준이며 미체결/호가 충격은 근사.",
              "실현 MDD는 확정 손익 기준(장중 평가 낙폭 아님). 실제 S나 실전 성과가 아니며, 체결 확인 결과는 조회 예산 내 표본에 한정."]
    if report["regime_ok"]==0:
        lines.append("⚠️ 유효 시장 국면 없음: 표본 부족/하락 경계 등으로 신호 평가가 보류됨. 60종목 또는 전체 검증도 고려.")
    if report["matched"]:
        lines += ["","## 세 목표 모두 동일 진입·종료한 공통 표본 비교"]
        for co,x in report["matched"].items():
            lines.append(f'{"차트" if co=="chart" else "체결 확인"} 공통 종료 {x["n"]}건 | '+ " / ".join(f'{S.V106_RATIOS[k]:g}R {v:+,.0f}원' for k,v in x["pnl"].items()))
    lines += ["", "## 최근 3R+ 후보 (최대 12건, 실제 S 아님)"]
    if not report["recent3"]:
        lines.append("조건을 통과한 후보 없음 (데이터 부족/조회 범위도 확인 필요)")
    for x in report["recent3"]:
        future=x.get("future")
        mf=f'{future["mfe60_pct"]:+.2f}%' if future else "미확인"
        lines.append(f'- {kst(x["signal_at"])} {x["market"]} | {"체결 확인" if x["cohort"]=="tape" else "차트"} | {x["pattern"]} | 기준 {x["price"]:.8g}원 | 60분 최고 {mf}')
    if report["errors"]:
        lines += ["","## 데이터 실패 (최대 10건)",*["- "+x for x in report["errors"][:10]]]
    return "\n".join(lines)+"\n"


def build_report(signals,counts,start,end,universe,selection,markets,valid5,processed,errors,reg,scans):
    by={}; accounts=[]; actual=[]; matched={}
    for k in ("chart","tape"):
        rows=[z for z in signals if z["cohort"]==k]
        rr3=[z for z in rows if "flow3" in z["arms"]]
        future=[z for z in rr3 if z.get("future") is not None]
        by[k]={arm:sum(arm in z["arms"] for z in rows) for arm in S.V106_RATIOS}
        by[k].update(markets3=len({z["market"] for z in rr3}),future_observed=len(future),peak3=sum(z["future"]["mfe60_pct"]>=3 for z in future))
        closed={}
        for arm in S.V106_RATIOS:
            stat,chosen=account_sim(signals,k,arm)
            accounts.append(stat); actual.extend(chosen)
            closed[arm]={(x["comparison_id"],x["entry_at"],x["entry_price"]):x for x in chosen if x["status"]=="종료"}
        common=set.intersection(*(set(z) for z in closed.values()))
        matched[k]={"n":len(common),"pnl":{a:sum(closed[a][key]["pnl"] for key in common) for a in closed}}
    # Avoid displaying duplicate chart/tape candidate for same market/time; prefer tape.
    recent={}
    for z in signals:
        if "flow3" not in z["arms"]: continue
        key=(z["market"],z["signal_at"])
        if key not in recent or z["cohort"]=="tape": recent[key]={k:v for k,v in z.items() if k!="orders"}
    report={"version":"V10.6 historical replay","actual_s_count":None,"start":tsstr(start),"end":tsstr(end),
            "selected":len(markets),"markets":markets,"universe":universe,"selection":selection,"valid5":valid5,"processed":processed,
            "errors":errors,"regime_ok":sum(x["name"] in ("상승 우세","혼조") for x in reg.values()),"scans":len(scans),
            "counts":dict(counts),"signals":by,"accounts":accounts,"matched":matched,
            "recent3":sorted(recent.values(),key=lambda x:x["signal_at"],reverse=True)[:12]}
    return report,actual


def save_outputs(folder,report,signals,trades,checks):
    folder.mkdir(parents=True,exist_ok=True)
    raw=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)
    (folder/"report.json").write_text(raw,encoding="utf-8")
    (folder/"signals.json").write_text(json.dumps(signals,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    (folder/"tape_checks.json").write_text(json.dumps(checks,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    # Flatten CSV for spreadsheet review, one row per selected paper entry.
    fields=list(dict.fromkeys(k for z in trades for k in z)) or ["cohort","market","arm","signal_at","status"]
    with (folder/"trades.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(trades)
    summary=summary_text(report)
    (folder/"summary.md").write_text(summary,encoding="utf-8")
    print(summary,flush=True)
    return summary


def select_markets(clean,limit):
    clean=sorted(set(clean)-{"KRW-BTC"})
    if limit==0 or limit>=len(clean): return clean,"현재 정상 원화마켓 전체 (BTC는 방향 기준용)"
    focus=[m for m in FOCUS if m in clean][:limit]
    try:
        tick=S.ticker_map(clean)
        ranked=sorted(clean,key=lambda m:(-S.finite(tick.get(m,{}).get("acc_trade_price_24h"),0),m))
        reason="과거 요청 사례 + 조회 시점 24h 거래대금 상위 (표본 편향 가능)"
    except S.APIError as e:
        if "IP 차단" in str(e): raise
        ranked=clean; reason="과거 요청 사례 + 가나다/코드 순 (거래대금 조회 실패)"
    selected=list(dict.fromkeys(focus+ranked))[:limit]
    return selected,reason


def run(args):
    end=grid_end(now_utc()); start=end-pd.Timedelta(days=args.days)
    scans=list(pd.date_range(start,end-pd.Timedelta(minutes=5),freq="5min"))
    clean,volume_only,blocked=S.v104_market_list()
    markets,selection=select_markets(clean,args.limit)
    if not markets or "KRW-BTC" not in clean:
        raise SystemExit("정상 거래지원 목록 또는 BTC 기준 부족")
    print(f"V10.6 REPLAY | {kst(start)}~{kst(end)} | {len(markets)}종목 + BTC | 체결/종목 최대 {args.flow_checks}",flush=True)
    print("현재 목록/분봉 조회 재생; 과거 호가 미확인, 실제 S 집계 불가능",flush=True)
    data5={}; fast5={}; errors=[]
    for i,m in enumerate(["KRW-BTC",*markets],1):
        try:
            d=fetch_window(m,5,start-pd.Timedelta(hours=11),end)
            q=feature_fast(d,5,120)
            if q.empty: raise S.APIError("5m 데이터 없음")
            data5[m]=d; fast5[m]=q
        except S.APIError as e:
            if "IP 차단" in str(e): raise
            errors.append(m+" 5m: "+str(e))
        if i%10==0 or i==len(markets)+1: print(f"5m 준비 {i}/{len(markets)+1}",flush=True)
    if "KRW-BTC" not in fast5: raise SystemExit("BTC 과거 데이터 부족: 검증 중단")
    reg=regimes(fast5,markets,scans)
    print("시장 국면:",dict(Counter(x["name"] for x in reg.values())),flush=True)
    counts=Counter(); signals=[]; checks=[]; processed=0
    folder=Path(args.out)
    for i,m in enumerate(markets,1):
        if m not in fast5: continue
        try:
            sg,c,ck=replay_market(m,data5[m],fast5[m],reg,scans,start,end,args.flow_checks)
            signals.extend(sg); counts.update(c); checks.extend(ck); processed+=1
        except S.APIError as e:
            if "IP 차단" in str(e): raise
            errors.append(m+" 상세: "+str(e))
        print(f"재생 {i}/{len(markets)} | {m} | 누적 차트 {counts['차트 계획']} / 체결 확인 {counts['체결 확인+구조 계획']}",flush=True)
    report,trades=build_report(signals,counts,start,end,len(set(clean)-{"KRW-BTC"}),selection,markets,
                               len(fast5)-1,processed,errors,reg,scans)
    summary=save_outputs(folder,report,signals,trades,checks)
    if args.telegram_paper:
        # Sends ONLY the separate virtual paper group via existing safeguard.
        if not S.paper_send("📥 과거 검증 결과 (실제 S 아님)\n"+summary):
            print("가상매매방 전송 실패. Actions Summary/Artifacts에서 확인",flush=True)
    if processed==0: raise SystemExit("검증 성공 종목 0개: 데이터 실패/범위 확인 필요")


def self_test():
    from unittest.mock import patch
    import tempfile
    cut=pd.Timestamp("2027-01-02T01:02:00Z")
    fcut=cut.floor("5min")
    def frame(c,u,end):
        c=np.array(c,dtype=float); op=np.r_[c[0],c[:-1]]
        v=np.full(len(c),100000.); v[-5:]=300000.
        d=pd.DataFrame({"ts":pd.date_range(end=end-pd.Timedelta(minutes=u),periods=len(c),freq=f"{u}min"),
            "trade_price":c,"opening_price":op,"high_price":np.maximum(c,op)+.1,"low_price":np.minimum(c,op)-.1,
            "candle_acc_trade_volume":v,"candle_acc_trade_price":v*c,"synthetic":False})
        return d.set_index("ts",drop=False)
    d1=frame([99.]*68+[98.2,99.1,99.8,100.5],1,cut)
    d1.iloc[20,d1.columns.get_loc("high_price")]=112.
    d5=frame([99.]*115+[98.5,98.6,99.,99.6,100.0],5,fcut)
    d5.iloc[80,d5.columns.get_loc("high_price")]=111.
    reg={"name":"혼조","btc15":.1,"btc60":.2}
    ctx=chart_context(d1,d5,cut,reg)
    assert ctx is not None
    row=plans_for(ctx,"KRW-TEST")
    assert row and set(row["plans"])==set(S.V106_RATIOS)
    # Append an extreme future bar. Feature at cut and target must not change.
    future=frame([100.5]*5+[100.6,109.,109.],1,cut+pd.Timedelta(minutes=8))
    future.loc[cut+pd.Timedelta(minutes=5),"high_price"]=120.
    future.loc[cut+pd.Timedelta(minutes=5),"low_price"]=90.
    d1_full=pd.concat([d1,future])
    ctx2=chart_context(d1_full,d5,cut,reg)
    assert plans_for(ctx2,"KRW-TEST")==row
    end=cut+pd.Timedelta(minutes=8)
    sig=signal_record("KRW-TEST",cut,"chart",row,d1_full,end)
    for z in sig["orders"]:
        assert z["exit_reason"]=="손절" and z["same_bar_both"] and z["entry_at"]==tsstr(cut+pd.Timedelta(minutes=5))
    # 5 minutes later price outside ±0.5% does not enter.
    future2=d1_full.copy(); future2.loc[cut+pd.Timedelta(minutes=4),"trade_price"]=105.
    assert result_for_arm("KRW-TEST",cut,future2,end,row["plans"]["flow3"])["status"]=="미체결"
    # With historical tape omitted no actual S or tape results are manufactured.
    report,trades=build_report([sig],Counter(),cut-pd.Timedelta(days=1),end,30,"모의",["KRW-TEST"],1,1,[],
                              {cut:reg},[cut])
    assert report["actual_s_count"] is None and report["signals"]["tape"]["flow3"]==0
    assert report["matched"]["chart"]["n"]==1 and len(trades)==3
    assert spread_indices(10,3)=={0,4,9} or spread_indices(10,3)=={0,5,9}
    # Paginated bars and no-trade gap are not filled from subsequent prices.
    mr=frame([100.,101.,102.],1,cut)
    raws=[{**{k:float(r[k]) for k in COLS},"candle_date_time_utc":i.isoformat()} for i,r in mr.iloc[[0,2]].iterrows()]
    with patch.object(S,"api",return_value=raws):
        filled=fetch_window("KRW-TEST",1,cut-pd.Timedelta(minutes=3),cut)
    assert filled.synthetic.iloc[1] and filled.trade_price.iloc[1]==100. and filled.candle_acc_trade_price.iloc[1]==0.
    with patch.object(S,"api",return_value=raws):
        clipped=fetch_window("KRW-TEST",1,cut-pd.Timedelta(minutes=2),cut)
    assert len(clipped)==2 and clipped.synthetic.iloc[0] and clipped.trade_price.iloc[0]==100.
    raw_tape=[{"market":"KRW-TEST","timestamp":int(cut.timestamp()*1000)-i*2000,
        "trade_price":100.,"trade_volume":1000.,"ask_bid":"BID","sequential_id":i} for i in range(160)]
    flow=S.v106_flow_sample(raw_tape,cut.to_pydatetime(),"KRW-TEST")
    assert flow and flow["full60"] and flow["buy_share"]==1.
    with patch.dict(globals(),{"fetch_window":lambda *a:d1_full,
                              "fetch_flow":lambda *a:(flow,"통과")}):
        sg,ct,ck=replay_market("KRW-TEST",d5,feature_fast(d5,5,120),{cut:reg},[cut],cut,end,12)
    assert ct["차트 계획"]==ct["체결 확인+구조 계획"]==1 and len(sg)==2 and len(ck)==1
    rep,trs=build_report(sg,ct,cut,end,30,"모의",["KRW-TEST"],1,1,[],{cut:reg},[cut])
    assert rep["actual_s_count"] is None and rep["signals"]["tape"]["flow3"]==1 and len(trs)==6
    json.dumps(rep,allow_nan=False); json.dumps(sg,allow_nan=False)
    with tempfile.TemporaryDirectory() as tmp:
        save_outputs(Path(tmp),report,[sig],trades,[])
        assert (Path(tmp)/"report.json").exists() and (Path(tmp)/"trades.csv").exists()
    print("HISTORICAL V10.6 SELF-TEST PASS: 미래봉 차단, 5분 후 진입 재검증, 동시손절, 공통 비교, 무체결봉, 실제 S 미산출")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scanner",default="scanner.py")
    p.add_argument("--days",type=int,choices=range(1,8),default=7)
    p.add_argument("--limit",type=int,default=30,help="30=파일럿, 0=현재 정상 전체")
    p.add_argument("--flow-checks",type=int,default=12,help="종목별 체결 조회 후보 최대, 0=차트만")
    p.add_argument("--out",default="replay_out")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--telegram-paper",action="store_true")
    args=p.parse_args()
    if not 0<=args.limit<=500 or not 0<=args.flow_checks<=50: p.error("limit 0..500, flow-checks 0..50")
    load_scanner(args.scanner)
    if args.self_test: self_test()
    else: run(args)


if __name__=="__main__":
    main()
