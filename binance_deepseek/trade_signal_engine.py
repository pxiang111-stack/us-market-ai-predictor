#!/usr/bin/env python3
"""Rule-based short-term trade opportunity detector. No orders are placed."""
import json
from pathlib import Path
from datetime import datetime, timezone

BASE = Path(__file__).resolve().parent
SNAP = BASE / "snapshot.json"
OUT = BASE / "signal_report.json"
TFS = ("15m", "1h", "4h")

def ema(xs, n):
    if len(xs) < n: return None
    a = 2.0 / (n + 1)
    v = sum(xs[:n]) / n
    for x in xs[n:]: v = a*x + (1-a)*v
    return v

def atr(rows, n=14):
    if len(rows) < n+1: return None
    tr=[]
    for i in range(1,len(rows)):
        p,c=rows[i-1],rows[i]
        tr.append(max(c["high"]-c["low"],abs(c["high"]-p["close"]),abs(c["low"]-p["close"])))
    return sum(tr[-n:])/n

def trend(rows):
    cs=[x["close"] for x in rows]
    e8,e21=ema(cs,8),ema(cs,21)
    if e8 is None or e21 is None: return "unknown"
    if cs[-1]>e8>e21: return "bullish"
    if cs[-1]<e8<e21: return "bearish"
    return "mixed"

def clean_rows(raw, snap_ms):
    out=[]
    for x in raw:
        if isinstance(x,dict):
            close_ms=int(x.get("close_time_ms",0))
            row={k:float(x[k]) for k in ("open","high","low","close","base_volume","taker_buy_base")}
        else:
            close_ms=int(x[6])
            row={"open":float(x[1]),"high":float(x[2]),"low":float(x[3]),"close":float(x[4]),
                 "base_volume":float(x[5]),"taker_buy_base":float(x[9])}
        if close_ms <= snap_ms: out.append(row)
    return out

def analyze(item, snap_ms):
    sym=item["symbol"]
    raw=item.get("klines_by_interval",{})
    rows={tf:clean_rows(raw.get(tf,[]),snap_ms) for tf in TFS}
    if any(len(rows[tf])<30 for tf in TFS):
        return {"symbol":sym,"decision":"观望","reason":"至少一个周期已收盘K线不足30根","data_quality":"insufficient","setup":None}
    trends={tf:trend(rows[tf]) for tf in TFS}
    m=rows["15m"]; last=m[-1]; prior=m[-9:-1]
    a=atr(m)
    if not a or a<=0:
        return {"symbol":sym,"decision":"观望","reason":"ATR数据不足","data_quality":"insufficient","setup":None}
    hi=max(x["high"] for x in prior); lo=min(x["low"] for x in prior)
    avg=sum(x["base_volume"] for x in m[-21:-1])/20
    rel=last["base_volume"]/avg if avg else 0
    buy=last["taker_buy_base"]/last["base_volume"] if last["base_volume"] else 0.5
    px=float(item["last_price"])
    all_up=all(trends[t]=="bullish" for t in TFS)
    all_dn=all(trends[t]=="bearish" for t in TFS)
    long_confirm=all_up and last["close"]>hi and rel>=1.3 and buy>=0.55
    short_confirm=all_dn and last["close"]<lo and rel>=1.3 and buy<=0.45
    setup=None
    if long_confirm:
        entry=last["close"]; stop=min(min(x["low"] for x in m[-8:]),entry-1.2*a)
        risk=entry-stop
        setup={"side":"long","entry_trigger":round(entry,8),"stop":round(stop,8),
               "target_1_5R":round(entry+1.5*risk,8),"target_2R":round(entry+2*risk,8),
               "risk_per_unit":round(risk,8),"confirmation":"15m收盘突破前8根高点，量能和主动买入确认"}
        decision="做多触发"
    elif short_confirm:
        entry=last["close"]; stop=max(max(x["high"] for x in m[-8:]),entry+1.2*a)
        risk=stop-entry
        setup={"side":"short","entry_trigger":round(entry,8),"stop":round(stop,8),
               "target_1_5R":round(entry-1.5*risk,8),"target_2R":round(entry-2*risk,8),
               "risk_per_unit":round(risk,8),"confirmation":"15m收盘跌破前8根低点，量能和主动卖出确认"}
        decision="做空触发"
    elif trends["4h"]=="bullish" and trends["1h"]=="bullish" and trends["15m"]!="bearish":
        decision="等待突破"
        setup={"side":"long","entry_trigger":round(hi,8),"cancel_below":round(lo,8),
               "note":"等待15m收盘有效突破前8根高点，当前不追价"}
    elif trends["4h"]=="bearish" and trends["1h"]=="bearish" and trends["15m"]!="bullish":
        decision="等待跌破"
        setup={"side":"short","entry_trigger":round(lo,8),"cancel_above":round(hi,8),
               "note":"等待15m收盘有效跌破前8根低点，当前不追价"}
    else:
        decision="观望"
    return {"symbol":sym,"decision":decision,"reason":"多周期趋势、15m结构突破、相对成交量及主动买卖成交占比联合判断",
            "multi_timeframe":trends,"indicators":{"rsi_not_used":"避免单一超买超卖作为入场依据",
            "atr14_15m":round(a,8),"relative_volume":round(rel,3),"taker_buy_ratio":round(buy,3),
            "last_closed_15m_close":last["close"],"latest_spot_price":px},
            "levels":{"prior_8bar_high":round(hi,8),"prior_8bar_low":round(lo,8)},
            "setup":setup,"data_quality":"ok",
            "score_note":"规则条件状态，不是胜率或收益概率"}

def main():
    data=json.loads(SNAP.read_text(encoding="utf-8"))
    stamp=datetime.fromisoformat(data["fetched_at_utc"].replace("Z","+00:00"))
    snap_ms=int(stamp.timestamp()*1000)
    report={"generated_at_utc":datetime.now(timezone.utc).isoformat().replace("+00:00","Z"),
            "snapshot_time_utc":data["fetched_at_utc"],"source":data.get("source"),
            "purpose":"短线机会筛选；不是自动下单或胜率预测",
            "decisions":[analyze(x,snap_ms) for x in data.get("symbols",[])]}
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__": main()
