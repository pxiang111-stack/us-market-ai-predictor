#!/usr/bin/env python3
"""Research-only A/B/C comparison with explicit UTC interval alignment.
No orders are sent and the live signal engine is never modified.
"""
import csv, hashlib, io, json, math, time, urllib.parse, urllib.request, zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

BASE=Path(__file__).resolve().parent
OUT=BASE/"orderflow_lab_report.json"
SPOT="https://data-api.binance.vision"
FUT="https://fapi.binance.com"
VISION="https://data.binance.vision"
SYMBOLS=("BTCUSDT","ETHUSDT","BNBUSDT")
INTERVAL="15m"; STEP=900000; FIVE=300000; DAYS=30
FEE=.001; MAX_HOLD=16; TRAIN=.70
# Community-observed UM metrics convention reverted to END labels from 2026-11-16.
# This is not an official Binance guarantee. We refuse archive OI earlier than this date.
UM_END_LABEL_EFFECTIVE=datetime(2026,11,16,tzinfo=timezone.utc)

def utc_ms(dt):
    return int(dt.timestamp()*1000)

def get(base,path,params):
    url=base+path+"?"+urllib.parse.urlencode(params)
    err=None
    for n in range(3):
        try:
            req=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0","Accept":"application/json"})
            with urllib.request.urlopen(req,timeout=25) as r:
                if r.status!=200: raise RuntimeError("HTTP "+str(r.status))
                return json.loads(r.read().decode())
        except Exception as e:
            err=e
            if n<2: time.sleep(1.5*(n+1))
    raise RuntimeError(f"request failed {url}: {err}")

def paged(base,path,params,start,end,time_key,step,limit=500):
    cur=start; out=[]
    while cur<end:
        q=dict(params); q.update({"startTime":cur,"endTime":end,"limit":limit})
        rows=get(base,path,q)
        if not rows: break
        out.extend(rows)
        last=int(rows[-1][time_key]); nxt=last+step
        if nxt<=cur: raise RuntimeError(f"pagination stalled: {path}")
        cur=nxt
        if len(rows)<limit: break
        time.sleep(.12)
    unique={int(x[time_key]):x for x in out}
    return [unique[k] for k in sorted(unique)]

def fetch_klines(base,path,sym,start,end,interval="15m",step=STEP):
    raw=paged(base,path,{"symbol":sym,"interval":interval},start,end,0,step,1000)
    out=[]
    for k in raw:
        t=int(k[0])
        if start<=t<end and int(k[6])<end:
            out.append({"t":t,"o":float(k[1]),"h":float(k[2]),"l":float(k[3]),"c":float(k[4]),
              "v":float(k[5]),"tb":float(k[9]),"tq":float(k[10])})
    return out

def fetch_spot(sym,start,end):
    return fetch_klines(SPOT,"/api/v3/klines",sym,start,end)

def fetch_futures_klines(sym,start,end):
    # Prefer live REST; fall back to official daily UM 15m kline archives.
    try:
        rows=fetch_klines(FUT,"/fapi/v1/klines",sym,start,end)
        if len(rows)>=int((end-start)/STEP*.98): return rows, "fapi_rest"
        raise RuntimeError(f"short futures kline response: {len(rows)}")
    except Exception as api_error:
        out={}
        day=(start//86400000)*86400000
        while day<end:
            d=datetime.fromtimestamp(day/1000,timezone.utc).strftime("%Y-%m-%d")
            name=f"{sym}-15m-{d}.zip"
            url=f"{VISION}/data/futures/um/daily/klines/{sym}/15m/{name}"
            try:
                req=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0"})
                with urllib.request.urlopen(req,timeout=25) as response: payload=response.read()
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    csv_name=next(n for n in archive.namelist() if n.endswith(".csv"))
                    reader=csv.reader(io.TextIOWrapper(archive.open(csv_name),encoding="utf-8-sig"))
                    for row in reader:
                        if not row or not row[0].strip().isdigit(): continue
                        t=int(row[0])
                        if start<=t<end:
                            out[t]={"t":t,"o":float(row[1]),"h":float(row[2]),"l":float(row[3]),"c":float(row[4]),
                              "v":float(row[5]),"tb":float(row[9]),"tq":float(row[10])}
            except Exception as archive_error:
                raise RuntimeError(f"Futures klines API failed ({api_error}); archive failed {d}: {archive_error}")
            day+=86400000
        rows=[out[k] for k in sorted(out)]
        if len(rows)<int((end-start)/STEP*.98):
            raise RuntimeError(f"{sym}: futures 15m archive incomplete: {len(rows)} bars")
        return rows, "binance_vision_daily_archive"

def read_metrics_day(sym,day):
    d=datetime.fromtimestamp(day/1000,timezone.utc).strftime("%Y-%m-%d")
    name=f"{sym}-metrics-{d}.zip"
    url=f"{VISION}/data/futures/um/daily/metrics/{sym}/{name}"
    req=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0"})
    with urllib.request.urlopen(req,timeout=25) as response: payload=response.read()
    # Verify the published archive against Binance's adjacent SHA-256 checksum.
    checksum_req=urllib.request.Request(url+".CHECKSUM",headers={"User-Agent":"Mozilla/5.0"})
    with urllib.request.urlopen(checksum_req,timeout=25) as response: checksum_text=response.read().decode("utf-8").strip()
    expected=checksum_text.split()[0].lower()
    actual=hashlib.sha256(payload).hexdigest()
    if actual != expected:
        raise RuntimeError(f"metrics archive checksum mismatch for {name}: expected {expected}, got {actual}")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        csv_name=next(n for n in archive.namelist() if n.endswith(".csv"))
        reader=csv.DictReader(io.TextIOWrapper(archive.open(csv_name),encoding="utf-8-sig"))
        rows=[]
        for row in reader:
            raw=row["create_time"].strip()
            dt=datetime.fromisoformat(raw.replace("Z","+00:00"))
            if dt.tzinfo is None: dt=dt.replace(tzinfo=timezone.utc)
            ts=utc_ms(dt.astimezone(timezone.utc))
            if ts % FIVE != 0:
                raise RuntimeError(f"off-grid metrics timestamp {raw} in {name}")
            if ts < day or ts > day+86400000:
                raise RuntimeError(f"metrics timestamp outside daily file boundary: {raw} in {name}")
            rows.append({"t":ts,"oi":float(row["sum_open_interest"]),
              "taker_ratio":float(row["sum_taker_long_short_vol_ratio"])})
        if len(rows) < 280:
            raise RuntimeError(f"metrics archive unexpectedly short for {sym} {d}: {len(rows)} rows")
        stamps=[r["t"] for r in rows]
        if len(stamps)!=len(set(stamps)):
            raise RuntimeError(f"duplicate timestamps inside metrics archive {name}")
        return rows

def fetch_oi_archive(sym,start,end):
    if datetime.fromtimestamp(start/1000,timezone.utc)<UM_END_LABEL_EFFECTIVE:
        raise RuntimeError("OI archive period crosses pre-2026-11-16 convention; refusing unverified timestamp semantics")
    out={}; day=(start//86400000)*86400000
    while day<end:
        rows=read_metrics_day(sym,day)
        for r in rows:
            if start<=r["t"]<=end:
                if r["t"] in out and out[r["t"]]!=r["oi"]:
                    raise RuntimeError(f"conflicting duplicate OI archive timestamp {r['t']}")
                out[r["t"]]=r["oi"]
        day+=86400000
    return out

def fetch_oi(sym,start,end):
    # REST timestamps are documented as period end; request 15m directly.
    try:
        rows=paged(FUT,"/futures/data/openInterestHist",{"symbol":sym,"period":"15m"},start,end,"timestamp",STEP,500)
        data={int(x["timestamp"]):float(x["sumOpenInterest"]) for x in rows}
        if len(data)>=int((end-start)/STEP*.95): return data,"futures_openInterestHist_15m"
        raise RuntimeError(f"short OI REST history: {len(data)}")
    except Exception as api_error:
        data=fetch_oi_archive(sym,start,end)
        return data,"vision_um_metrics_5m_end_label (community-observed; not Binance-confirmed)"

def enrich(bars,oi,futures):
    cvd=0.0; out=[]; f_by_t={x["t"]:x for x in futures}
    for b in bars:
        sell=max(0,b["v"]-b["tb"]); delta=b["tb"]-sell; cvd+=delta
        # Each 15m interval is [open, open+15m). OI timestamp is period-end.
        end_t=b["t"]+STEP
        now=oi.get(end_t); prev=oi.get(b["t"])
        oi_pct=((now/prev)-1)*100 if prev and now is not None else None
        f=f_by_t.get(b["t"])
        f_sell=max(0,f["v"]-f["tb"]) if f else None
        f_delta=(f["tb"]-f_sell) if f else None
        f_ratio=(f["tb"]/f["v"]) if f and f["v"] else None
        out.append({**b,"delta":delta,"cvd":cvd,"oi":now,"oi_change_pct":oi_pct,
          "futures_volume":f["v"] if f else None,"futures_taker_buy":f["tb"] if f else None,
          "futures_taker_sell":f_sell,"futures_delta":f_delta,"futures_taker_buy_ratio":f_ratio})
    return out

def sim(bars,signals,start,end,slip_bps=0):
    trades=[]; free=start
    for i,s in sorted(signals.items()):
        if i<start or i>=end or i<free or i+1>=end: continue
        entry=bars[i+1]["o"]; risk=1.2*s["atr"]
        if risk<=0: continue
        side=s["side"]; stop=entry-risk if side=="long" else entry+risk
        target=entry+1.5*risk if side=="long" else entry-1.5*risk
        last=min(i+MAX_HOLD,end-1); exitp=None; reason=None; ex=None
        for j in range(i+1,last+1):
            x=bars[j]
            sh=x["l"]<=stop if side=="long" else x["h"]>=stop
            th=x["h"]>=target if side=="long" else x["l"]<=target
            if sh:
                exitp=x["o"] if (side=="long" and x["o"]<stop) or (side=="short" and x["o"]>stop) else stop
                reason="stop"; ex=j; break
            if th: exitp=target; reason="target"; ex=j; break
            if j==last: exitp=x["c"]; reason="time"; ex=j
        gross=(exitp-entry)/risk if side=="long" else (entry-exitp)/risk
        fee=FEE*(entry+exitp)/risk
        slip=(slip_bps/10000)*(entry+exitp)/risk
        trades.append({"side":side,"gross_R":gross,"fee_R":fee,"slippage_R":slip,"net_R":gross-fee-slip,"exit":reason,
          "entry_time":bars[i+1]["t"],"exit_time":bars[ex]["t"]+STEP})
        free=ex+1
    return trades

def stats(rows, include_side=True):
    ordered=sorted(rows,key=lambda x:x.get("exit_time",0))
    if not ordered:
        result={"trades":0,"wins":0,"win_rate_pct":None,"gross_R":0,"fee_R":0,
          "slippage_R":0,"net_R":0,"profit_factor":None,"max_drawdown_R":0}
    else:
        net=[x["net_R"] for x in ordered]; pos=sum(x for x in net if x>0); neg=-sum(x for x in net if x<0)
        equity=peak=max_dd=0.0
        for value in net:
            equity+=value; peak=max(peak,equity); max_dd=max(max_dd,peak-equity)
        result={"trades":len(ordered),"wins":sum(x>0 for x in net),
          "win_rate_pct":round(100*sum(x>0 for x in net)/len(net),2),
          "gross_R":round(sum(x["gross_R"] for x in ordered),3),
          "fee_R":round(sum(x["fee_R"] for x in ordered),3),
          "slippage_R":round(sum(x["slippage_R"] for x in ordered),3),
          "net_R":round(sum(net),3),"profit_factor":round(pos/neg,3) if neg else None,
          "max_drawdown_R":round(max_dd,3)}
    if include_side:
        result["by_side"]={z:stats([x for x in ordered if x["side"]==z],False) for z in ("long","short")}
    return result

def make_signals(b):
    A={}; B={}; C={}
    for i in range(30,len(b)-1):
        x=b[i]; w=b[i-20:i]; support=min(z["l"] for z in w); resistance=max(z["h"] for z in w)
        trs=[]
        for j in range(i-13,i+1):
            p=b[j-1]["c"]; y=b[j]
            trs.append(max(y["h"]-y["l"],abs(y["h"]-p),abs(y["l"]-p)))
        atr=sum(trs)/14
        if atr<=0: continue
        side=None
        if x["l"]<=support*1.002 and x["c"]>support: side="long"
        elif x["h"]>=resistance*.998 and x["c"]<resistance: side="short"
        if side:A[i]={"side":side,"atr":atr}
        oc=x.get("oi_change_pct"); spot_ratio=x["tb"]/x["v"] if x["v"] else .5
        spot_delta_ratio=(x["delta"]/x["v"]) if x["v"] else 0
        futures_ratio=x.get("futures_taker_buy_ratio")
        futures_delta=x.get("futures_delta")
        futures_v=x.get("futures_volume") or 0
        futures_delta_ratio=(futures_delta/futures_v) if futures_v else None
        prev=b[i-1]; price_ret=(x["c"]/prev["c"]-1)*100
        # Require both spot and futures flow confirmation; no ratio-only aggregation.
        flow_available=oc is not None and futures_ratio is not None and futures_delta_ratio is not None
        if side and flow_available and oc>0:
            if side=="long":
                flow_ok=spot_ratio>=.53 and futures_ratio>=.53 and futures_delta_ratio>0 and x["c"]>x["o"] and price_ret>0
            else:
                flow_ok=spot_ratio<=.47 and futures_ratio<=.47 and futures_delta_ratio<0 and x["c"]<x["o"] and price_ret<0
            if flow_ok:B[i]={"side":side,"atr":atr}
        if flow_available and oc>=.03:
            if spot_ratio>=.55 and futures_ratio>=.55 and spot_delta_ratio>=.10 and futures_delta_ratio>=.10 and x["c"]>x["o"] and price_ret>0:
                C[i]={"side":"long","atr":atr}
            elif spot_ratio<=.45 and futures_ratio<=.45 and spot_delta_ratio<=-.10 and futures_delta_ratio<=-.10 and x["c"]<x["o"] and price_ret<0:
                C[i]={"side":"short","atr":atr}
    return {"A_support_resistance":A,"B_sr_plus_orderflow":B,"C_orderflow_only":C}

def main():
    # Daily metrics archives are only complete after the UTC day closes.
    # Anchor research to the last completed UTC midnight to avoid requesting
    # a not-yet-published current-day archive when REST OI is region-blocked.
    now=datetime.now(timezone.utc)
    end=(utc_ms(now)//86400000)*86400000
    start=end-DAYS*86400000
    report={"generated_at_utc":datetime.now(timezone.utc).isoformat().replace("+00:00","Z"),
      "period_days":DAYS,"data_as_of_utc":datetime.fromtimestamp(end/1000,timezone.utc).isoformat(),
      "window_start_utc":datetime.fromtimestamp(start/1000,timezone.utc).isoformat(),
      "symbols":{},"pooled_oos":{},"cost_stress":{},
      "data_semantics":{"spot_cvd":"现货15m K线taker_buy_base推算主动买入减主动卖出，不是全市场CVD",
       "futures_flow":"USD-M futures 15m K线volume/taker_buy_base计算真实区间主动买卖量",
       "futures_oi":"USD-M OI区间结束快照；不区分多头/空头身份",
       "metrics_archive_timestamp":"2026-11-16后社区观察为end-label；不是Binance官方确认。更早日期拒绝用该假设",
       "institutional_intent":"不声称识别机构，只描述可观察的仓位和成交行为"},
      "methods":{"A":"前20根K线高低点拒绝","B":"A叠加现货+合约主动买卖量、OI与价格确认","C":"不使用S/R；现货和合约订单流同向、OI扩张、价格确认",
       "alignment":"15m bar为[open,open+15m)；OI取区间结束时间戳；合约成交流由同一根15m合约K线聚合",
       "execution":"信号收盘后下一根15m开盘；止损1.2ATR；目标1.5R；最多持有16根；同K止损优先",
       "cost":"入场/出场各0.1%费用；另测每边0/2/5bps滑点；未计资金费率和冲击成本",
       "split":"时间顺序前70%训练、后30%样本外；不足30笔不作有效性结论"}}
    pooled={k:[] for k in ("A_support_resistance","B_sr_plus_orderflow","C_orderflow_only")}
    stress={k:{s:[] for s in (0,2,5)} for k in pooled}
    for sym in SYMBOLS:
        print("Fetching",sym,flush=True)
        bars=fetch_spot(sym,start,end)
        futures,futures_source=fetch_futures_klines(sym,start,end)
        oi,oi_source=fetch_oi(sym,start,end)
        f_times={x["t"] for x in futures}
        if len(bars)<int((end-start)/STEP*.98): raise RuntimeError(f"{sym}: spot bars incomplete: {len(bars)}")
        if len(f_times)<int((end-start)/STEP*.98): raise RuntimeError(f"{sym}: futures bars incomplete: {len(f_times)}")
        common=sorted(set(x["t"] for x in bars)&f_times)
        if len(common)<int((end-start)/STEP*.95): raise RuntimeError(f"{sym}: spot/futures common bars insufficient: {len(common)}")
        bars=[x for x in bars if x["t"] in set(common)]
        futures=[x for x in futures if x["t"] in set(common)]
        b=enrich(bars,oi,futures)
        oi_missing=sum(x["oi_change_pct"] is None for x in b)
        flow_missing=sum(x["futures_taker_buy_ratio"] is None for x in b)
        if oi_missing>len(b)*.02 or flow_missing>len(b)*.001:
            raise RuntimeError(f"{sym}: aligned data missing too much: oi={oi_missing}/{len(b)}, futures_flow={flow_missing}/{len(b)}")
        sig=make_signals(b); cut=int(len(b)*TRAIN)
        item={"coverage":{"spot_bars":len(b),"futures_15m_bars":len(futures),"oi_points":len(oi),
          "oi_missing_bars":oi_missing,"futures_flow_missing_bars":flow_missing,
          "futures_kline_source":futures_source,"oi_source":oi_source,
          "start_utc":datetime.fromtimestamp(b[0]["t"]/1000,timezone.utc).isoformat(),
          "last_bar_open_utc":datetime.fromtimestamp(b[-1]["t"]/1000,timezone.utc).isoformat(),
          "last_bar_close_utc":datetime.fromtimestamp((b[-1]["t"]+STEP)/1000,timezone.utc).isoformat(),
          "common_spot_futures_bars":len(common)},"strategies":{}}
        for name,s in sig.items():
            tr=sim(b,s,30,cut); te=sim(b,s,cut,len(b))
            item["strategies"][name]={"train":stats(tr),"out_of_sample":stats(te),"signals":len(s)}
            pooled[name].extend(te)
            for bp in (0,2,5): stress[name][bp].extend(sim(b,s,cut,len(b),bp))
        report["symbols"][sym]=item
        print(sym,{k:v["out_of_sample"]["trades"] for k,v in item["strategies"].items()},flush=True)
    report["pooled_oos"]={k:stats(v) for k,v in pooled.items()}
    report["oos_sample_adequacy"]={k:{
      "pooled_trades":sum(report["symbols"][sym]["strategies"][k]["out_of_sample"]["trades"] for sym in SYMBOLS),
      "per_symbol_trades":{sym:report["symbols"][sym]["strategies"][k]["out_of_sample"]["trades"] for sym in SYMBOLS},
      "symbols_with_30_or_more_trades":sum(report["symbols"][sym]["strategies"][k]["out_of_sample"]["trades"]>=30 for sym in SYMBOLS)
    } for k in pooled}
    report["cost_stress"]={k:{f"{bp}bps_each_side":stats(v) for bp,v in d.items()} for k,d in stress.items()}
    report["interpretation"]="仅样本外至少30笔、净R为正、PF>1且跨币种/成本压力测试稳健，才考虑纸面前向测试；否则保持研究状态"
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"coverage":{k:v["coverage"] for k,v in report["symbols"].items()},"pooled_oos":report["pooled_oos"],"report":str(OUT)},ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__": main()
