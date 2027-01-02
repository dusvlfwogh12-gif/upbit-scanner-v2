#!/usr/bin/env python3
"""Read-only V10.6 replay matrix. Requires existing V10.6/V10.6.1 scanner.py and pandas.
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
FOCUS = ["KRW-CTC","KRW-META2","KRW-ZKC","KRW-POWR","KRW-PRL","KRW-ICNT","KRW-CAP"]
CAPITAL=10_000_000
NOTIONAL=1_000_000
MAX_POS=5
HOLD_MIN=90
COOLDOWN_MIN=20
KST="Asia/Seoul"
SCENARIOS=tuple((f"{delay}m_{int(tol*1000):02d}",delay,tol)
                for delay in (1,3,5) for tol in (.005,.01))
BASELINE="5m_05"
VERSION="V10.6 Replay Matrix 2"


def scenario_name(delay,tol):
    return f"{delay}분 / ±{100*tol:g}%"


def tally(counts,key):
    if counts is not None: counts[key]+=1


def load_scanner(path):
    global S
    spec=importlib.util.spec_from_file_location("scanner_v106_replay_source",path)
    if not spec or not spec.loader:
        raise SystemExit("scanner.py 파일을 찾을 수 없습니다.")
    S=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=S
    spec.loader.exec_module(S)
    needed=("v106_flow_sample","v106_regime","v106_patterns","v106_pre","v106_setup",
            "v106_bracket_check","v106_resistance","rr_max_entry","v104_features","v104_context","api","v104_market_list")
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


def chart_context(d1,d5,t,reg,counts=None):
    """V10.6 feature/structure conditions; counters are first failing gate."""
    f1=exact_frame(d1,t,1,72); f5=exact_frame(d5,t.floor("5min"),5,120)
    def fail(reason):
        tally(counts,"정밀 탈락: "+reason)
        return None
    if not f1 or not f5: return fail("1m/5m 정밀 지표·봉 부족")
    if not S.v106_pre(f5): return fail("5m 패턴/VWAP 사전조건 부족")
    f15,ctx=S.v104_context(f5["df"],t.floor("5min"))
    if not f15 or not ctx: return fail("15m/상위봉 구조 부족")
    if reg.get("name") not in ("상승 우세","혼조"): return fail("시장 국면")
    p=f1["close"]
    if f5["ret"]>=3 or f5["ret3"]>=5 or f5["ret12"]>=10 or f1["ret"]>=1.8:
        return fail("직전 가격 급등/추격")
    if p/f5["ema20"]>1.035 or p/f1["ema20"]>1.028:
        return fail("EMA20 이격 과다")
    if f1["upper_wick"]>.55: return fail("1m 윗꼬리 과다")
    if ctx["ret3h"]<-4 and not ctx["rising"]: return fail("상위봉 급락 미회복")
    if f5["amount"]<12_000_000 or f5["ratio_a"]<1.2 or f1["ratio_a"]<1.1:
        return fail("거래대금/증가 부족")
    if f5["ret3"]-reg["btc15"]<0: return fail("BTC 상대강도")
    tally(counts,"정밀 통과")
    return f1,f5,reg


def detailed_setup_failure(f1,f5,pat,p,why):
    # Diagnostic only. Do not change the scanner's actual plan generation.
    floor=pat["floor"]; stop=pat["low"]-max(pat["low"]*.0015,f1["atr"]*.15)
    if not 0<stop<floor<p: return "지지/손절 구조 미충족"
    first=S.v106_resistance(f1,f5,p)
    if not S.positive(first): return "실제 관측 저항 없음"
    ceiling=first-max(f1["atr"]*.10,first*.001)
    if ceiling<=p: return "첫 저항 이미 근접/초과"
    rr,risk=S.rr_net(p,stop,ceiling)
    if risk is None or rr is None: return "손익비 산정 불가"
    if risk<S.RR_RISK_MIN: return "순손절폭 1% 미만"
    if risk>S.RR_RISK_MAX: return "순손절폭 5% 초과"
    if rr<1.5: return "첫 저항까지 순 1.5R 공간 부족"
    if p>floor*1.025: return "지지 기준 대비 2.5% 초과"
    return why or "신호 진입 상한/하한 미충족"


def plans_for(ctx,market,sample=None,counts=None,cohort="chart"):
    f1,f5,reg=ctx; p=f1["close"]
    pats=S.v106_patterns(f1,sample); opts=[]; failures=[]
    prefix="차트" if cohort=="chart" else "체결"
    for pat in pats:
        if reg["name"]=="혼조" and pat["type"] in ("squeeze106","retest106") and f5["ret3"]<0:
            reason="혼조 중 추세 패턴/5m 음수"
            failures.append(reason); tally(counts,prefix+" 패턴 탈락: "+reason)
            continue
        plans,why=S.v106_setup(f1,f5,pat,p)
        if plans:
            opts.append((len(plans),pat["strength"],max(z["current"]["space_rr"] for z in plans.values()),pat,plans))
        else:
            reason=detailed_setup_failure(f1,f5,pat,p,why)
            failures.append(reason); tally(counts,prefix+" 패턴 탈락: "+reason)
    if not opts:
        reason="확정 1m 패턴 없음" if not pats else failures[0] if len(set(failures))==1 else "복수 패턴 탈락"
        tally(counts,prefix+" 구조 탈락: "+reason)
        return None
    tally(counts,prefix+" 구조 통과")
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


def replay_bracket(st,entry,tol):
    """Only signal-price drift allowance changes. Keep initial structural
    stop, first resistance/ceiling, support +2.5% cap and cost-adjusted risk/ratio.
    Original 0.5% uses exact scanner check; diagnostics enumerate blocking gates."""
    pat=st["pattern"]; plan=st["current"]; r=S.V106_RATIOS.get(pat.get("mode"))
    ref=S.finite(st.get("live_price")); floor=S.finite(st.get("support"))
    stop=S.finite(plan.get("stop")); ceiling=S.finite(plan.get("target_cap")); first=S.finite(plan.get("resistance"))
    original_cap=S.finite(pat.get("max_price"))
    if (r is None or not pat.get("confirmed") or plan.get("target_basis")!="관측 첫 저항 앞"
            or not all(S.positive(x) for x in (entry,ref,floor,stop,ceiling,first,original_cap))
            or not 0<stop<floor<ref<ceiling<first):
        return None,"실제 저항/확정 구조 미확인",{}
    rr,risk=S.rr_net(entry,stop,ceiling) if stop<entry<ceiling else (None,None)
    # Reconstruct the original cap, replacing just its two identical signal +0.5% components.
    hard_cap=min(floor*1.025,S.rr_max_entry(stop,ceiling,r),
                 stop*S.RR_SELL/((1-S.RR_RISK_MAX)*S.RR_BUY))
    cap=min(original_cap,ref*(1+tol)) if tol==.005 else min(hard_cap,ref*(1+tol))
    lower=max(floor,stop*S.RR_SELL/((1-S.RR_RISK_MIN)*S.RR_BUY),ref*(1-tol))
    failures=[]
    if abs(entry/ref-1)>tol+1e-10: failures.append("신호가 허용 변동폭 초과")
    if entry<=floor: failures.append("지지선 미유지")
    if entry>floor*1.025+1e-10: failures.append("지지 기준 대비 2.5% 초과")
    if entry<=stop or entry>=ceiling: failures.append("손절/저항 가격 구조 이탈")
    if risk is not None and risk<S.RR_RISK_MIN-1e-9: failures.append("순손절폭 1% 미만")
    if risk is not None and risk>S.RR_RISK_MAX+1e-9: failures.append("순손절폭 5% 초과")
    if rr is not None and rr<r-1e-9: failures.append("관측 저항까지 목표 R 부족")
    if entry>cap+1e-10 and not failures: failures.append("구조적 진입 상한 초과")
    diag={"entry_price_observed":entry,"price_change_pct":100*(entry/ref-1),
          "signal_stop":stop,"target_ceiling":ceiling,"support":floor,
          "entry_cap":cap,"entry_lower_bound":lower,"available_rr":rr,
          "risk_at_entry_pct":None if risk is None else 100*risk,
          "blocking_reasons":failures}
    if tol==.005:
        actual,why=S.v106_bracket_check({"rr_strategy":st},entry)
        if actual is None: return None,(failures[0] if failures else why),diag
        return actual,None,diag
    if failures or rr is None or risk is None:
        return None,(failures[0] if failures else "손익비 계산 불가"),diag
    target=(entry*S.RR_BUY+r*(entry*S.RR_BUY-stop*S.RR_SELL))/S.RR_SELL
    if target>ceiling+1e-9: return None,"목표가 첫 저항 초과",diag
    return (stop,target,None),None,diag


def result_for_arm(m,t,d1,end,st,delay=5,tol=.005):
    """Fixed wait, completed 1m close only. Never use the entry candle high/low
    before entry or backfill an entry price from the signal candle."""
    et=t+pd.Timedelta(minutes=delay)
    key=et-pd.Timedelta(minutes=1)
    base={"entry_at":tsstr(et),"market":m,"arm":st["pattern"]["mode"],
          "scenario":f"{delay}m_{int(tol*1000):02d}","delay_minutes":delay,"tolerance_pct":100*tol,
          "signal_at":tsstr(t),"comparison_id":st["pattern"]["comparison_id"],
          "pattern":st["pattern"]["name"],"risk_signal_pct":st["current"]["risk_pct"],
          "signal_price":st["live_price"],"resistance":st["current"]["resistance"]}
    if et>end or key not in d1.index or bool(d1.at[key,"synthetic"]):
        return {**base,"status":"미체결","reason":"진입 시점 완료 1m 없음/검증 종료"}
    p=float(d1.at[key,"trade_price"])
    bracket,why,diagnostic=replay_bracket(st,p,tol)
    if bracket is None:
        return {**base,**diagnostic,"status":"미체결","reason":why,"entry_price_observed":p}
    stop,target,_=bracket; qty=NOTIONAL/(p*S.RR_BUY)
    risk=NOTIONAL-qty*stop*S.RR_SELL
    deadline=et+pd.Timedelta(minutes=HOLD_MIN)
    z=d1.loc[et:end-pd.Timedelta(minutes=1)]
    real=z[~z.synthetic]
    triggers=real[(real.low_price<=stop)|(real.high_price>=target)|(real.ts+pd.Timedelta(minutes=1)>=deadline)]
    out={**base,**diagnostic,"entry_price":p,"stop":stop,"target":target,
         "risk_pct":100*risk/NOTIONAL,"qty":qty}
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
            "orders":[result_for_arm(m,t,d1,end,st,delay,tol)
                      for _,delay,tol in SCENARIOS for st in row["plans"].values()]}


def replay_market(m,d5,fast5,reg,scans,start,end,check_limit):
    counts=Counter(); candidates=[]; signals=[]
    possible=[]
    for t in scans:
        if reg[t]["name"] not in ("상승 우세","혼조"):
            counts["시장 보류"]+=1; counts["시장 보류: "+reg[t]["name"]]+=1
            continue
        k=t.floor("5min")-pd.Timedelta(minutes=5)
        if k not in fast5.index: counts["5m 탈락: 시각/봉 없음"]+=1; continue
        x=fast5.loc[k]
        if not x.valid: counts["5m 탈락: 거래 연속성/기초 거래대금 부족"]+=1; continue
        if not x.a>=12_000_000: counts["5m 탈락: 거래대금 1,200만원 미만"]+=1; continue
        if not x.ratio_a>=1.2: counts["5m 탈락: 거래대금 1.2배 미만"]+=1; continue
        if not (x.ret<3 and x.ret3<5 and x.ret12<10): counts["5m 탈락: 급등/추격"]+=1; continue
        if not x.ret3>=reg[t]["btc15"]: counts["5m 탈락: BTC 상대강도"]+=1; continue
        possible.append(t)
    counts["5m 필요조건 통과"]=len(possible)
    if not possible: return signals,counts,[]
    d1=fetch_window(m,1,start-pd.Timedelta(minutes=90),end)
    if d1.empty: raise S.APIError("1m 데이터 없음")
    fast1=feature_fast(d1,1,72)
    contexts={}
    for t in possible:
        k=t-pd.Timedelta(minutes=1)
        if k not in fast1.index: counts["1m 탈락: 시각/봉 없음"]+=1; continue
        x=fast1.loc[k]
        if not x.valid: counts["1m 탈락: 거래 연속성/기초 거래대금 부족"]+=1; continue
        if not x.bull: counts["1m 탈락: 양봉/연속 체결 부족"]+=1; continue
        if not x.ratio_a>=1.1: counts["1m 탈락: 거래대금 1.1배 미만"]+=1; continue
        if not x.ret<1.8: counts["1m 탈락: 급등/추격"]+=1; continue
        counts["1m 필요조건 통과"]+=1
        ctx=chart_context(d1,d5,t,reg[t],counts)
        if not ctx: continue
        row=plans_for(ctx,m,counts=counts)
        if row: signals.append(signal_record(m,t,"chart",row,d1,end))
        if row or cvd_shape_possible(ctx):
            candidates.append(t); contexts[t]=ctx
        else: counts["체결 후보 제외: 차트 계획/CVD 형태 없음"]+=1
    counts["차트 계획"]=sum(x["cohort"]=="chart" for x in signals)
    counts["체결 조회 가능 후보"]=len(candidates)
    indices=spread_indices(len(candidates),check_limit); checks=[]
    for i in sorted(indices):
        t=candidates[i]
        counts["체결 조회 시도"]+=1
        flow,why=fetch_flow(m,t)
        counts["체결 "+why]+=1
        check={"market":m,"signal_at":tsstr(t),"result":why,"sample":flow}
        checks.append(check)
        if why!="통과": continue
        before=counts.copy()
        row=plans_for(contexts[t],m,flow,counts,"tape")
        check["structure_result"]="계획 있음" if row else next(
            (k.removeprefix("체결 구조 탈락: ") for k in counts if k.startswith("체결 구조 탈락: ") and counts[k]>before[k]),"구조 미충족")
        if row: signals.append(signal_record(m,t,"tape",row,d1,end,flow))
    counts["체결 미조회(예산)"]=len(candidates)-len(indices)
    counts["체결 확인+구조 계획"]=sum(x["cohort"]=="tape" for x in signals)
    return signals,counts,checks


def account_sim(signals,cohort,arm,scenario=BASELINE):
    """Independent 10m account, 1m each, 5 concurrent, once/market/KST day.
    Consume signals in time order, no selection by future outcomes."""
    orders=[]
    for sig in signals:
        if sig["cohort"]==cohort:
            for z in sig["orders"]:
                if z["arm"]==arm and z["scenario"]==scenario:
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
    stats={"cohort":cohort,"arm":arm,"scenario":scenario,"signals":len(orders),"entered":len(chosen),"closed":n,
           "wins":w,"win_rate_pct":100*w/n if n else None,"realized_pnl":realized,"equity":eq,
           "return_pct":100*(eq/CAPITAL-1),"mean_r":sum(z["realized_r"] for z in closed)/n if n else None,
           "open":len(active),"stale_open":sum(z.get("mark_stale",False) for z in active.values()),
           "realized_drawdown_pct":realized_mdd,"rejects":dict(rejected)}
    return stats,chosen


def summary_text(report):
    lines=["# UPBIT V10.6 과거 검증 MATRIX 2 (실제 S 아님)",
           f'기간 KST: {kst(report["start"])} ~ {kst(report["end"])}',
           f'정상 원화 {report["selected"]}/{report["universe"]}종목 | 5m 성공 {report["valid5"]} | 상세 완료 {report["processed"]}',
           f'선택: {report["selection"]}; 실패/보류 {len(report["errors"])}종목',
           f'시장 확인 가능 {report["regime_ok"]}/{report["scans"]}회',
           "⚠️ 과거 호가·스프레드·당시 거래소 경보 미확인. 실제 S 아님. 현재 목록/거래대금 기반 표본 편향 존재.",
           "포착은 기존 V10.6·5분 고정 시각 그대로, 진입만 1/3/5분 후 완료 1m 종가 비교. 실제 실행 지연·순환 선별 및 진입 때의 호가/체결 표본은 재현하지 않음.",
           "","## 포착 / 후보",
           "| 검증 | 1.5R+ | 2R+ | 3R+ | 3R+ 60분 내 +3%/관측 |",
           "|---|---:|---:|---:|---:|"]
    for k,label in (("chart","차트"),("tape","차트+체결 표본")):
        x=report["signals"][k]
        lines.append(f'| {label} | {x["flow15"]} | {x["flow2"]} | {x["flow3"]} | {x["peak3"]}/{x["future_observed"]} |')
    c=report["counts"]
    lines += [f'5m 필요조건 {c.get("5m 필요조건 통과",0):,} → 1m 필요조건 {c.get("1m 필요조건 통과",0):,} → 정밀 조건 {c.get("정밀 통과",0):,}',
              f'체결 조회 {c.get("체결 조회 시도",0)}/{c.get("체결 조회 가능 후보",0)} | 매수압력 통과 {c.get("체결 통과",0)} | 미조회 {c.get("체결 미조회(예산)",0)}',
              "","## 진입 비교 (각 1천만원 독립 계좌, 1회 100만원)",
              "각 칸: 진입/종료 건수 · 종료 승률 · 순실현손익. 표본 없음은 —. **기존 = 5분/±0.5%.**"]
    idx={(x["cohort"],x["scenario"],x["arm"]):x for x in report["accounts"]}
    for co,label in (("tape","체결 확인"),("chart","차트만")):
        lines += ["",f"### {label}","| 진입 조건 | 1.5R | 2R | 3R |","|---|---|---|---|"]
        for key,delay,tol in SCENARIOS:
            cells=[]
            for arm in S.V106_RATIOS:
                x=idx[(co,key,arm)]
                win="—" if x["win_rate_pct"] is None else f'{x["win_rate_pct"]:.0f}%'
                cells.append(f'{x["entered"]}/{x["closed"]} · {win} · {x["realized_pnl"]:+,.0f}원')
            label2=scenario_name(delay,tol)+(" (기존)" if key==BASELINE else "")
            lines.append("| "+label2+" | "+" | ".join(cells)+" |")
    lines += ["","손절·첫 저항·지지 기준 +2.5% 상한 고정, 1~5% 순손절·목표 R 재계산. 비용 편도 수수료/슬리피지 각 0.05%, 동시 손절 우선, 90분 만기, 최대 5종목/당일 재진입 제한.",
              "신호 발생 이후 지정 시간까지 기다렸다가 해당 시점 완료봉 종가만 사용. 과거 신호가 소급 금지. 실현 MDD·평가손익·평균 R·미체결 사유는 scenario_matrix.csv 및 report.json.",
              "전체 조건에서 종료한 동일 신호 비교는 report.json의 matched_scenarios. 동일 데이터에서 후보를 고른 결과는 실전 성능 검증이 아님.",
              "","## 주요 탈락 원인 (검증 회차 기준)"]
    for prefix in ("시장 보류: ","5m 탈락: ","1m 탈락: ","정밀 탈락: ","차트 구조 탈락: ","체결 구조 탈락: ","차트 패턴 탈락: ","체결 패턴 탈락: "):
        rs=sorted(((k.removeprefix(prefix),v) for k,v in c.items() if k.startswith(prefix) and v),key=lambda kv:(-kv[1],kv[0]))[:3]
        if rs: lines.append(f'- {prefix[:-2]}: '+ " / ".join(f'{k} {v:,}' for k,v in rs))
    lines.append("단계별 첫 탈락 원인; 패턴 탈락은 복수 패턴 집계. 종목별 상세 filter_diagnostics.csv.")
    rejects=Counter()
    for x in report["accounts"]:
        if x["cohort"]=="tape" and x["scenario"]==BASELINE:
            rejects.update(x["rejects"])
    if rejects: lines.append("기존 체결 비교 계좌 미진입 사유(목표별 중복): "+" / ".join(f"{k} {v}" for k,v in rejects.most_common(5)))
    lines+=["","## 공통 종료 표본 (6개 진입 조건 모두 동일 신호 종료)"]
    for co,label in (("tape","체결 확인"),("chart","차트만")):
        lines.append("- "+label+": "+" / ".join(f'{S.V106_RATIOS[a]:g}R {v["n"]}건' for a,v in report["matched_scenarios"][co].items()))
    lines+=["","## 최근 3R+ 후보 (최대 6개, 실제 S 아님)",
            "개별 신호 가상 결과(계좌 중복·현금 제한 적용 전); 3R 조건별 진입 가능 여부 확인."]
    if not report["recent3"]: lines.append("조건을 통과한 후보 없음")
    for z in report["recent3"][:6]:
        future=z.get("future"); mf=f'{future["mfe60_pct"]:+.2f}%' if future else "미확인"
        lines.append(f'- {kst(z["signal_at"])} {z["market"]} | {"체결" if z["cohort"]=="tape" else "차트"} | {z["pattern"]} | {z["price"]:.8g}원 | 60분 최고 {mf}')
        for o in z["entry_checks"]:
            p=o.get("entry_price_observed"); rr=o.get("available_rr")
            lines.append("  - "+scenario_name(o["delay_minutes"],o["tolerance_pct"]/100)
                         + (f' · {p:.8g}원' if p is not None else " · 가격 없음")
                         + (f' · 최대 {rr:.2f}R' if rr is not None else "")
                         + " · "+(o.get("reason","") if o["status"]=="미체결" else o.get("exit_reason",o["status"]))
                         + (f' ({o["pnl"]:+,.0f}원)' if o.get("pnl") is not None else ""))
    if report["errors"]: lines+=["","## 데이터 실패 (최대 10)",*["- "+x for x in report["errors"][:10]]]
    return "\n".join(lines)+"\n"


def build_report(signals,counts,start,end,universe,selection,markets,valid5,processed,errors,reg,scans,market_counts=None):
    by={}; accounts=[]; actual=[]; matched={}; matched_scenarios={}
    for co in ("chart","tape"):
        rows=[z for z in signals if z["cohort"]==co]
        rr3=[z for z in rows if "flow3" in z["arms"]]
        future=[z for z in rr3 if z.get("future") is not None]
        by[co]={arm:sum(arm in z["arms"] for z in rows) for arm in S.V106_RATIOS}
        by[co].update(markets3=len({z["market"] for z in rr3}),future_observed=len(future),peak3=sum(z["future"]["mfe60_pct"]>=3 for z in future))
        matched[co]={}; by_arm={a:{} for a in S.V106_RATIOS}
        for key,delay,tol in SCENARIOS:
            closed={}
            for arm in S.V106_RATIOS:
                stat,chosen=account_sim(signals,co,arm,key)
                stat.update(delay_minutes=delay,tolerance_pct=100*tol)
                accounts.append(stat); actual.extend(chosen)
                closed[arm]={(x["comparison_id"],x["entry_at"],x["entry_price"]):x for x in chosen if x["status"]=="종료"}
                by_arm[arm][key]={x["comparison_id"]:x for x in chosen if x["status"]=="종료"}
            common=set.intersection(*(set(z) for z in closed.values()))
            matched[co][key]={"n":len(common),"pnl":{a:sum(closed[a][k]["pnl"] for k in common) for a in closed}}
        # For comparing delays/prices, match the SAME SIGNAL, not same entry time/price.
        matched_scenarios[co]={}
        for arm,groups in by_arm.items():
            common=set.intersection(*(set(x) for x in groups.values()))
            matched_scenarios[co][arm]={"n":len(common),
                "pnl":{k:sum(rows[c]["pnl"] for c in common) for k,rows in groups.items()}}
    recent={}
    for z in signals:
        if "flow3" not in z["arms"]: continue
        key=(z["market"],z["signal_at"])
        if key not in recent or z["cohort"]=="tape":
            recent[key]={k:v for k,v in z.items() if k!="orders"}
            recent[key]["entry_checks"]=[o for o in z["orders"] if o["arm"]=="flow3"]
    report={"version":VERSION,"actual_s_count":None,"start":tsstr(start),"end":tsstr(end),
            "selected":len(markets),"markets":markets,"universe":universe,"selection":selection,"valid5":valid5,"processed":processed,
            "errors":errors,"regime_ok":sum(x["name"] in ("상승 우세","혼조") for x in reg.values()),"scans":len(scans),
            "counts":dict(counts),"market_diagnostics":market_counts or {},"signals":by,"accounts":accounts,
            "scenarios":[{"id":k,"delay_minutes":d,"tolerance_pct":100*t} for k,d,t in SCENARIOS],
            "baseline_scenario":BASELINE,"matched":matched,"matched_scenarios":matched_scenarios,
            "recent3":sorted(recent.values(),key=lambda x:x["signal_at"],reverse=True)[:12]}
    return report,actual


def write_csv(path,rows,default_fields):
    fields=list(dict.fromkeys(k for z in rows for k in z)) or default_fields
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False,allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def save_outputs(folder,report,signals,trades,checks):
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    (folder/"signals.json").write_text(json.dumps(signals,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    (folder/"tape_checks.json").write_text(json.dumps(checks,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    write_csv(folder/"trades.csv",trades,["cohort","market","scenario","arm","signal_at","status"])
    attempts=[dict(o,cohort=z["cohort"]) for z in signals for o in z["orders"]]
    write_csv(folder/"entry_attempts.csv",attempts,["cohort","market","scenario","arm","signal_at","status","reason"])
    write_csv(folder/"scenario_matrix.csv",report["accounts"],["cohort","scenario","arm","signals","entered","closed"])
    diagnostic=[{"market":"ALL","reason":k,"count":v} for k,v in report["counts"].items()]
    for m,c in report["market_diagnostics"].items():
        diagnostic.extend({"market":m,"reason":k,"count":v} for k,v in c.items())
    write_csv(folder/"filter_diagnostics.csv",diagnostic,["market","reason","count"])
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
        reason="과거 요청 사례(CAP 포함) + 조회 시점 24h 거래대금 상위 (표본 편향 가능)"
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
    print(f"{VERSION} | {kst(start)}~{kst(end)} | {len(markets)}종목 + BTC | 체결/종목 최대 {args.flow_checks}",flush=True)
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
    counts=Counter(); signals=[]; checks=[]; processed=0; market_counts={}
    folder=Path(args.out)
    for i,m in enumerate(markets,1):
        if m not in fast5: continue
        try:
            sg,c,ck=replay_market(m,data5[m],fast5[m],reg,scans,start,end,args.flow_checks)
            signals.extend(sg); counts.update(c); checks.extend(ck); processed+=1; market_counts[m]=dict(c)
        except S.APIError as e:
            if "IP 차단" in str(e): raise
            errors.append(m+" 상세: "+str(e))
        print(f"재생 {i}/{len(markets)} | {m} | 누적 차트 {counts['차트 계획']} / 체결 확인 {counts['체결 확인+구조 계획']}",flush=True)
    report,trades=build_report(signals,counts,start,end,len(set(clean)-{"KRW-BTC"}),selection,markets,
                               len(fast5)-1,processed,errors,reg,scans,market_counts)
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
    assert len(sig["orders"])==18
    for z in sig["orders"]:
        assert z["exit_reason"]=="손절" and z["entry_at"]==tsstr(cut+pd.Timedelta(minutes=z["delay_minutes"]))
        assert z["same_bar_both"]
    # 5 minutes later price outside ±0.5% does not enter.
    future2=d1_full.copy(); future2.loc[cut+pd.Timedelta(minutes=4),"trade_price"]=105.
    assert result_for_arm("KRW-TEST",cut,future2,end,row["plans"]["flow3"])["status"]=="미체결"
    # With historical tape omitted no actual S or tape results are manufactured.
    report,trades=build_report([sig],Counter(),cut-pd.Timedelta(days=1),end,30,"모의",["KRW-TEST"],1,1,[],
                              {cut:reg},[cut])
    assert report["actual_s_count"] is None and report["signals"]["tape"]["flow3"]==0
    assert report["matched"]["chart"][BASELINE]["n"]==1 and len(trades)==18
    assert len(report["accounts"])==36
    assert report["matched_scenarios"]["chart"]["flow3"]["n"]==1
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
    assert rep["actual_s_count"] is None and rep["signals"]["tape"]["flow3"]==1 and len(trs)==36
    assert ct["5m 필요조건 통과"]==ct["1m 필요조건 통과"]==ct["정밀 통과"]==1
    assert ck[0]["structure_result"]=="계획 있음"
    json.dumps(rep,allow_nan=False); json.dumps(sg,allow_nan=False)
    # Exact CAP-type price/space fixture. Only 0.5% price gate is relaxed.
    # Reconstruct known stop/ceiling from previously reported signal risk/space,
    # explicit mock support (not the real historic CAP support).
    ref=134.; r0=.025804817828913995; room=3.6322002132052957
    stop=ref*S.RR_BUY*(1-r0)/S.RR_SELL
    ceiling=ref*S.RR_BUY*(1+room*r0)/S.RR_SELL
    floor=133.; actual_cap=min(ref*1.005,floor*1.025, S.rr_max_entry(stop,ceiling,2),
                              stop*S.RR_SELL/((1-S.RR_RISK_MAX)*S.RR_BUY))
    def cap_plan(arm):
        r=S.V106_RATIOS[arm]
        cap=min(ref*1.005,floor*1.025,S.rr_max_entry(stop,ceiling,r),
                stop*S.RR_SELL/((1-S.RR_RISK_MAX)*S.RR_BUY))
        return {"live_price":ref,"support":floor,"pattern":{"mode":arm,"confirmed":True,"max_price":cap,"name":"TEST","comparison_id":"TEST"},
                "current":{"stop":stop,"target_cap":ceiling,"resistance":147.,"target_basis":"관측 첫 저항 앞","risk_pct":100*r0}}
    old,why,d=replay_bracket(cap_plan("flow2"),135.,.005)
    assert old is None and "허용 변동폭" in why and abs(d["available_rr"]-2.59308835510098)<1e-8
    wider,why,d=replay_bracket(cap_plan("flow2"),135.,.01)
    assert wider and why is None and abs(S.rr_net(135.,wider[0],wider[1])[0]-2)<1e-8
    wider,why,d=replay_bracket(cap_plan("flow3"),135.,.01)
    assert wider is None and "목표 R" in why
    for px in [130.,132.,133.,133.8,134.,134.5,134.67,135.,136.,147.]:
        for a in S.V106_RATIOS:
            st=cap_plan(a); old=S.v106_bracket_check({"rr_strategy":st},px)[0]
            assert replay_bracket(st,px,.005)[0]==old
    # 1,3,5min look at DIFFERENT completed closes, not an opportunistic best.
    f=d1_full.copy()
    for i,px in [(0,100.5),(2,100.6),(4,101.5)]:
        f.loc[cut+pd.Timedelta(minutes=i),"trade_price"]=px
    a=result_for_arm("KRW-TEST",cut,f,end,row["plans"]["flow15"],1,.005)
    b=result_for_arm("KRW-TEST",cut,f,end,row["plans"]["flow15"],3,.005)
    c=result_for_arm("KRW-TEST",cut,f,end,row["plans"]["flow15"],5,.005)
    assert [z["entry_price_observed"] for z in (a,b,c)]==[100.5,100.6,101.5]
    with tempfile.TemporaryDirectory() as tmp:
        save_outputs(Path(tmp),rep,sg,trs,ck)
        assert all((Path(tmp)/f).exists() for f in ("report.json","trades.csv","scenario_matrix.csv","entry_attempts.csv","filter_diagnostics.csv"))
    print("HISTORICAL V10.6 MATRIX SELF-TEST PASS: 6 진입조건, 36 독립 계좌, 기존 5m/0.5% 호환, 구조 상한 유지, 미래봉 차단, 상세 탈락 집계")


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
