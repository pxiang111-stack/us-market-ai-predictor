#!/usr/bin/env python3
"""Research-only comparison of support/resistance and Binance order-flow filters.
Uses Spot klines (including taker-buy volume) plus USD-M futures OI and taker flow.
Never emits executable orders and never changes the live signal engine.
"""
import json, math, time, urllib.parse, urllib.request, zipfile, io, csv
from datetime import datetime, timezone
from pathlib import Path

BASE=Path(__file__).resolve().parent
OUT=BASE/"orderflow_lab_report.json"
SPOT="https://data-api.binance.vision"
FUT="https://fapi.binance.com"
SYMBOLS=("BTCUSDT","ETHUSDT","BNBUSDT")
INTERVAL="15m"; STEP=900000; DAYS=30
FEE=.001; MAX_HOLD=16; TRAIN=.70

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

def paged(base,path,params,start,end,time_key,limit=500):
    cur=start; out=[]
    while cur<end:
        q=dict(params); q.update({"startTime":cur,"endTime":end,"limit":limit})
        rows=get(base,path,q)
        if not rows: break
        out.extend(rows)
        last=int(rows[-1][time_key]); nxt=last+STEP
        if nxt<=cur: raise RuntimeError(f"pagination stalled: {path}")
        cur=nxt
        if len(rows)<limit: break
        time.sleep(.12)
    unique={int(x[time_key]):x for x in out}
    return [unique[k] for k in sorted(unique)]

def fetch_spot(sym,start,end):
    raw=paged(SPOT,"/api/v3/klines",{"symbol":sym,"interval":INTERVAL},start,end,0,1000)
    out=[]
    for k in raw:
        if int(k[6])>=end: continue
        out.append({"t":int(k[0]),"o":float(k[1]),"h":float(k[2]),"l":float(k[3]),"c":float(k[4]),
          "v":float(k[5]),"tb":float(k[9]),"tq":float(k[10])})
    return out

def fetch_oi(sym,start,end):
    # The Futures REST API may be geo-blocked (HTTP 451) on hosted runners.
    # Fall back to Binance's public UM futures metrics archive on data.binance.vision.
    try:
        rows=paged(FUT,"/futures/data/openInterestHist",{"symbol":sym,"period":INTERVAL},start,end,"timestamp",500)
        return {int(x["timestamp"]):float(x["sumOpenInterest"]) for x in rows}
    except Exception as api_error:
        out={}
        day=start//86400000*86400000
        while day<end:
            d=datetime.fromtimestamp(day/1000,timezone.utc).strftime("%Y-%m-%d")
            name=f"{sym}-metrics-{d}.zip"
            url=f"https://data.binance.vision/data/futures/um/daily/metrics/{sym}/{name}"
            try:
                req=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0"})
                with urllib.request.urlopen(req,timeout=25) as response:
                    payload=response.read()
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    csv_name=next(n for n in archive.namelist() if n.endswith(".csv"))
                    reader=csv.DictReader(io.TextIOWrapper(archive.open(csv_name),encoding="utf-8"))
                    for row in reader:
                        ts=int(datetime.fromisoformat(row["create_time"].replace("Z","+00:00")).timestamp()*1000)
                        if start<=ts<end:
                            out[ts]=float(row["sum_open_interest"])
            except Exception as archive_error:
                raise RuntimeError(f"Futures OI API blocked ({api_error}); public metrics archive failed for {d}: {archive_error}")
            day+=86400000
            time.sleep(.08)
        if len(out)<1000:
            raise RuntimeError(f"Insufficient OI archive coverage for {sym}: {len(out)} points")
        return out

def fetch_taker(sym,start,end):
    try:
        rows=paged(FUT,"/futures/data/takerlongshortRatio",{"symbol":sym,"period":INTERVAL},start,end,"timestamp",500)
        return {int(x["timestamp"]):{"buy_ratio":float(x["buyVol"])/(float(x["buyVol"])+float(x["sellVol"])) if float(x["buyVol"])+float(x["sellVol"]) else .5,
          "buy_vol":float(x["buyVol"]),"sell_vol":float(x["sellVol"])} for x in rows}
    except Exception as api_error:
        # Binance public UM metrics archive includes the taker buy/sell volume ratio.
        out={}; day=start//86400000*86400000
        while day<end:
            d=datetime.fromtimestamp(day/1000,timezone.utc).strftime("%Y-%m-%d")
            name=f"{sym}-metrics-{d}.zip"
            url=f"https://data.binance.vision/data/futures/um/daily/metrics/{sym}/{name}"
            try:
                req=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0"})
                with urllib.request.urlopen(req,timeout=25) as response: payload=response.read()
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    csv_name=next(n for n in archive.namelist() if n.endswith(".csv"))
                    reader=csv.DictReader(io.TextIOWrapper(archive.open(csv_name),encoding="utf-8"))
                    for row in reader:
                        ts=int(datetime.fromisoformat(row["create_time"].replace("Z","+00:00")).timestamp()*1000)
                        if start<=ts<end:
                            ratio=float(row["sum_taker_long_short_vol_ratio"])
                            out[ts]={"buy_ratio":ratio/(1+ratio) if ratio>=0 else .5}
            except Exception as archive_error:
                raise RuntimeError(f"Futures taker API blocked ({api_error}); public metrics archive failed for {d}: {archive_error}")
            day+=86400000
            time.sleep(.08)
        if len(out)<1000: raise RuntimeError(f"Insufficient futures taker archive coverage for {sym}: {len(out)} points")
        return out

def enrich(bars,oi,taker):
    cvd=0.0; out=[]
    for i,b in enumerate(bars):
        sell=max(0,b["v"]-b["tb"]); delta=b["tb"]-sell; cvd+=delta
        prev=oi.get(b["t"]-STEP); now=oi.get(b["t"])
        oi_pct=((now/prev)-1)*100 if prev and now is not None else None
        f=taker.get(b["t"],{})
        out.append({**b,"delta":delta,"cvd":cvd,"oi":now,"oi_change_pct":oi_pct,
          "futures_taker_buy_ratio":f.get("buy_ratio")})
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
        trades.append({"side":side,"gross_R":gross,"fee_R":fee,"slippage_R":slip,"net_R":gross-fee-slip,"exit":reason})
        free=ex+1
    return trades

def stats(rows):
    if not rows:return {"trades":0,"win_rate_pct":None,"gross_R":0,"fee_R":0,"net_R":0,"profit_factor":None}
    net=[x["net_R"] for x in rows]; pos=sum(x for x in net if x>0); neg=-sum(x for x in net if x<0)
    return {"trades":len(rows),"wins":sum(x>0 for x in net),"win_rate_pct":round(100*sum(x>0 for x in net)/len(net),2),
      "gross_R":round(sum(x["gross_R"] for x in rows),3),"fee_R":round(sum(x["fee_R"] for x in rows),3),
      "slippage_R":round(sum(x["slippage_R"] for x in rows),3),"net_R":round(sum(net),3),
      "profit_factor":round(pos/neg,3) if neg else None,
      "by_side":{z:stats([x for x in rows if x["side"]==z]) for z in ("long","short")} if rows else {}}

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
        # A: naïve support/resistance rejection. Levels are context only in B/C.
        side=None
        if x["l"]<=support*1.002 and x["c"]>support: side="long"
        elif x["h"]>=resistance*.998 and x["c"]<resistance: side="short"
        if side:A[i]={"side":side,"atr":atr}
        # Flow labels are probabilistic clues, not identification of institutions.
        oc=x.get("oi_change_pct"); ratio=x["tb"]/x["v"] if x["v"] else .5
        prev=b[i-1]; price_ret=(x["c"]/prev["c"]-1)*100
        delta_ratio=(x["delta"]/x["v"]) if x["v"] else 0
        # B: same level reaction, but require corroborating flow and price response.
        if side and oc is not None:
            if side=="long":
                flow_ok=(ratio>=.55 and oc>0) or (price_ret<=0 and delta_ratio>0 and x["c"]>x["o"])
            else:
                flow_ok=(ratio<=.45 and oc>0) or (price_ret>=0 and delta_ratio<0 and x["c"]<x["o"])
            if flow_ok:B[i]={"side":side,"atr":atr}
        # C: no S/R condition; trade aligned spot CVD impulse + OI expansion + candle response.
        if oc is not None and oc>=.03:
            if ratio>=.60 and delta_ratio>=.15 and x["c"]>x["o"] and price_ret>0:
                C[i]={"side":"long","atr":atr}
            elif ratio<=.40 and delta_ratio<=-.15 and x["c"]<x["o"] and price_ret<0:
                C[i]={"side":"short","atr":atr}
    return {"A_support_resistance":A,"B_sr_plus_orderflow":B,"C_orderflow_only":C}

def main():
    end=int(datetime.now(timezone.utc).timestamp()*1000)//STEP*STEP
    start=end-DAYS*86400000
    report={"generated_at_utc":datetime.now(timezone.utc).isoformat().replace("+00:00","Z"),
      "period_days":DAYS,"symbols":{},"pooled_oos":{},"cost_stress":{},
      "data_semantics":{"spot_cvd":"由Binance现货15m K线taker_buy_base推算主动买入量减主动卖出量；不是全市场CVD",
       "futures_oi":"Binance USD-M合约总未平仓量；不能单独区分多头或空头开仓",
       "futures_taker":"合约主动买卖成交量；不代表交易者身份",
       "institutional_intent":"本研究不声称识别机构，只分类与数据相符的仓位变化情景"},
      "methods":{"A":"前20根K线低/高点附近拒绝后反向入场","B":"A信号叠加OI变化、现货主动成交差及价格反应过滤",
       "C":"不使用支撑阻力；要求OI扩张、现货主动成交方向和K线方向一致",
       "execution":"信号收盘后下一根15m开盘；止损1.2ATR；目标1.5R；最多持有16根；同K止损优先",
       "cost":"入场/出场各0.1%费用；另测每边0/2/5bps滑点；未计资金费率和冲击成本",
       "split":"时间顺序前70%训练、后30%样本外；样本外不足30笔不作有效性结论"}}
    pooled={k:[] for k in ("A_support_resistance","B_sr_plus_orderflow","C_orderflow_only")}
    stress={k:{s:[] for s in (0,2,5)} for k in pooled}
    for sym in SYMBOLS:
        print("Fetching",sym,flush=True)
        bars=fetch_spot(sym,start,end)
        oi=fetch_oi(sym,start,end)
        taker=fetch_taker(sym,start,end)
        b=enrich(bars,oi,taker)
        if len(b)<1500 or len(oi)<1000 or len(taker)<1000:
            raise RuntimeError(f"{sym}: incomplete aligned data bars={len(b)} oi={len(oi)} taker={len(taker)}")
        sig=make_signals(b); cut=int(len(b)*TRAIN); item={"coverage":{"spot_bars":len(b),"oi_points":len(oi),"futures_taker_points":len(taker),
          "start_utc":datetime.fromtimestamp(b[0]["t"]/1000,timezone.utc).isoformat(),"end_utc":datetime.fromtimestamp(b[-1]["t"]/1000,timezone.utc).isoformat()},"strategies":{}}
        for name,s in sig.items():
            tr=sim(b,s,30,cut); te=sim(b,s,cut,len(b))
            item["strategies"][name]={"train":stats(tr),"out_of_sample":stats(te),"signals":len(s)}
            pooled[name].extend(te)
            for bp in (0,2,5): stress[name][bp].extend(sim(b,s,cut,len(b),bp))
        report["symbols"][sym]=item
        print(sym,{k:v["out_of_sample"]["trades"] for k,v in item["strategies"].items()},flush=True)
    report["pooled_oos"]={k:stats(v) for k,v in pooled.items()}
    report["cost_stress"]={k:{f"{bp}bps_each_side":stats(v) for bp,v in d.items()} for k,d in stress.items()}
    report["interpretation"]="只有样本外至少30笔、净R为正、PF>1且跨币种/成本压力测试稳健，才考虑进入纸面前向测试；否则保持研究状态"
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"coverage":{k:v["coverage"] for k,v in report["symbols"].items()},"pooled_oos":report["pooled_oos"],"report":str(OUT)},ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__": main()
