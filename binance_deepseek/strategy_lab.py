#!/usr/bin/env python3
"""Three-strategy Binance Spot research with chronological out-of-sample split.
Persistence uses a rebased workflow commit to avoid racing other pipeline writes.

Research-only: never generates executable orders.
Runs separately from the 15-minute live signal pipeline.
"""
import json, math, time, urllib.parse, urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE=Path(__file__).resolve().parent
OUT=BASE/"strategy_lab_report.json"
API="https://data-api.binance.vision"
SYMBOLS=("BTCUSDT","ETHUSDT","BNBUSDT")
MS={"15m":900000,"1h":3600000,"4h":14400000}
DAYS=45
FEE=0.001
MAX_HOLD=16
TRAIN=0.70

def get(path,params):
    url=API+path+"?"+urllib.parse.urlencode(params)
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
    raise RuntimeError(f"Binance request failed: {url}: {err}")

def fetch(symbol,tf,start,end):
    step=MS[tf]; cursor=start; data=[]
    while cursor<end:
        raw=get("/api/v3/klines",{"symbol":symbol,"interval":tf,"startTime":cursor,"endTime":end,"limit":1000})
        if not raw: break
        for k in raw:
            if int(k[6])<end:
                data.append({"ot":int(k[0]),"ct":int(k[6]),"o":float(k[1]),"h":float(k[2]),"l":float(k[3]),"c":float(k[4]),"v":float(k[5]),"tb":float(k[9])})
        nxt=int(raw[-1][0])+step
        if nxt<=cursor: raise RuntimeError("pagination stalled")
        cursor=nxt
        if len(raw)<1000: break
        time.sleep(.12)
    d={x["ot"]:x for x in data}
    return [d[k] for k in sorted(d)]

def ema(a,n):
    z=[None]*len(a)
    if len(a)<n:return z
    v=sum(a[:n])/n; z[n-1]=v; alpha=2/(n+1)
    for i in range(n,len(a)):
        v=alpha*a[i]+(1-alpha)*v; z[i]=v
    return z

def rsi(a,n=14):
    z=[None]*len(a)
    if len(a)<=n:return z
    changes=[a[i]-a[i-1] for i in range(1,len(a))]
    up=sum(max(x,0) for x in changes[:n])/n
    dn=sum(max(-x,0) for x in changes[:n])/n
    z[n]=100 if dn==0 else 100-100/(1+up/dn)
    for i in range(n+1,len(a)):
        x=changes[i-1]; up=(up*(n-1)+max(x,0))/n; dn=(dn*(n-1)+max(-x,0))/n
        z[i]=100 if dn==0 else 100-100/(1+up/dn)
    return z

def indicators(b):
    c=[x["c"] for x in b]; e=ema(c,20); rr=rsi(c)
    atr=[None]*len(b); lo=[None]*len(b); hi=[None]*len(b)
    rv=[None]*len(b); tr=[None]*len(b)
    for i in range(14,len(b)):
        ts=[]
        for j in range(i-13,i+1):
            p=b[j-1]["c"]; x=b[j]
            ts.append(max(x["h"]-x["l"],abs(x["h"]-p),abs(x["l"]-p)))
        atr[i]=sum(ts)/14
    for i in range(19,len(b)):
        w=c[i-19:i+1]; m=sum(w)/20; sd=math.sqrt(sum((x-m)**2 for x in w)/20)
        lo[i]=m-2*sd; hi[i]=m+2*sd
    for i in range(20,len(b)):
        avg=sum(x["v"] for x in b[i-20:i])/20
        rv[i]=b[i]["v"]/avg if avg else 0
        tr[i]=b[i]["tb"]/b[i]["v"] if b[i]["v"] else .5
    return e,rr,atr,lo,hi,rv,tr

def trend(rows,ev,ts,p):
    while p+1<len(rows) and rows[p+1]["ct"]<=ts:p+=1
    if p<19 or ev[p] is None:return "unknown",p
    return ("bull" if rows[p]["c"]>ev[p] else "bear" if rows[p]["c"]<ev[p] else "mixed"),p

def make_signals(b,h,q):
    e,r,a,lo,hi,rv,tr=indicators(b)
    he=ema([x["c"] for x in h],20); qe=ema([x["c"] for x in q],20)
    out={"trend_pullback":{},"volume_breakout":{},"range_reversal":{}}
    hp=qp=0
    for i in range(25,len(b)-1):
        ht,hp=trend(h,he,b[i]["ct"],hp); qt,qp=trend(q,qe,b[i]["ct"],qp)
        if None in (e[i],e[i-1],r[i],a[i]) or not a[i]:continue
        x=b[i]; side=None
        if ht==qt=="bull" and b[i-1]["c"]<=e[i-1]<x["c"] and r[i]>=45:side="long"
        elif ht==qt=="bear" and b[i-1]["c"]>=e[i-1]>x["c"] and r[i]<=55:side="short"
        if side:out["trend_pullback"][i]={"side":side,"atr":a[i]}
        prior=b[i-20:i]
        if rv[i] is not None and rv[i]>=1.3 and tr[i] is not None:
            if ht==qt=="bull" and x["c"]>max(y["h"] for y in prior) and tr[i]>=.55:
                out["volume_breakout"][i]={"side":"long","atr":a[i]}
            elif ht==qt=="bear" and x["c"]<min(y["l"] for y in prior) and tr[i]<=.45:
                out["volume_breakout"][i]={"side":"short","atr":a[i]}
        aligned=ht==qt and ht in ("bull","bear")
        if not aligned and lo[i] is not None and lo[i-1] is not None:
            if b[i-1]["c"]<lo[i-1] and x["c"]>lo[i] and r[i]<=40:
                out["range_reversal"][i]={"side":"long","atr":a[i]}
            elif b[i-1]["c"]>hi[i-1] and x["c"]<hi[i] and r[i]>=60:
                out["range_reversal"][i]={"side":"short","atr":a[i]}
    return out

def run(b,sigs,start,end,slippage_bps=0):
    trades=[]; free=start
    for i in sorted(sigs):
        if i<start or i>=end or i<free:continue
        j0=i+1
        if j0>=len(b) or j0>=end:continue
        side=sigs[i]["side"]; entry=b[j0]["o"]; risk=1.2*sigs[i]["atr"]
        if risk<=0:continue
        stop=entry-risk if side=="long" else entry+risk
        target=entry+1.5*risk if side=="long" else entry-1.5*risk
        last=min(j0+MAX_HOLD-1,len(b)-1,end-1); exitp=reason=exit_i=None
        for j in range(j0,last+1):
            x=b[j]
            sh=x["l"]<=stop if side=="long" else x["h"]>=stop
            th=x["h"]>=target if side=="long" else x["l"]<=target
            if sh:
                exitp=x["o"] if (side=="long" and x["o"]<stop) or (side=="short" and x["o"]>stop) else stop
                reason="stop"; exit_i=j; break
            if th:exitp=target; reason="target_1.5R"; exit_i=j; break
            if j==last:exitp=x["c"]; reason="time"; exit_i=j
        gross=(exitp-entry)/risk if side=="long" else (entry-exitp)/risk
        fee=FEE*(entry+exitp)/risk
        slippage=(slippage_bps/10000)*(entry+exitp)/risk
        trades.append({"side":side,"net_R":round(gross-fee-slippage,4),"gross_R":round(gross,4),"fee_R":round(fee,4),"slippage_R":round(slippage,4),"exit":reason})
        free=exit_i+1
    return trades

def stats(t,include_side=True):
    if not t:return {"trades":0,"wins":0,"win_rate_pct":None,"gross_R_total":0,"fees_R_total":0,"slippage_R_total":0,"net_R":0,"avg_gross_R":None,"avg_net_R":None,"profit_factor":None,"max_drawdown_R":None}
    v=[x["net_R"] for x in t]; wins=sum(x>0 for x in v); gp=sum(x for x in v if x>0); gl=-sum(x for x in v if x<0)
    eq=peak=dd=0
    for x in v:eq+=x; peak=max(peak,eq); dd=max(dd,peak-eq)
    return {"trades":len(v),"wins":wins,"win_rate_pct":round(100*wins/len(v),2),
            "gross_R_total":round(sum(x["gross_R"] for x in t),3),"fees_R_total":round(sum(x["fee_R"] for x in t),3),
            "slippage_R_total":round(sum(x.get("slippage_R",0) for x in t),3),"net_R":round(sum(v),3),"avg_gross_R":round(sum(x["gross_R"] for x in t)/len(v),4),
            "avg_net_R":round(sum(v)/len(v),4),"profit_factor":round(gp/gl,3) if gl else None,"max_drawdown_R":round(dd,3),
            **({"by_side":{side:stats([x for x in t if x["side"]==side],False) for side in ("long","short")}} if include_side else {})}

def main():
    end=int(datetime.now(timezone.utc).timestamp()*1000); start=end-DAYS*86400000
    report={"generated_at_utc":datetime.now(timezone.utc).isoformat().replace("+00:00","Z"),
      "source":"Binance Spot official public market-data mirror (data-api.binance.vision)","period_days":DAYS,
      "method":{"trend_pullback":"1h/4h EMA20同向，15m收盘重新穿越EMA20，RSI确认",
       "volume_breakout":"1h/4h EMA20同向，15m突破前20根高低点，量能>=20根均量1.3倍且主动成交方向确认",
       "range_reversal":"高周期趋势不一致，15m重新回到布林带内并由RSI确认",
       "entry":"信号收盘后的下一根15m开盘","stop":"信号ATR14的1.2倍","target":"1.5R","max_hold":"16根15m K线",
       "execution":"同K线止损优先；止损跳空按更差开盘价；止盈按目标价","fees":"入场和出场各按名义金额0.1%；滑点另做每边0/2/5 bps压力测试；未计资金费率",
       "split":"按时间前70%训练、后30%样本外测试；不按测试段调参",
       "limitations":"仅45天样本；现货数据模拟空头，不代表现货可直接做空；样本外少于30笔不作策略结论"},
      "results":{},"pooled_out_of_sample":{}}
    pooled={k:[] for k in ("trend_pullback","volume_breakout","range_reversal")}
    scenarios={k:{bps:[] for bps in (0,2,5)} for k in pooled}
    for sym in SYMBOLS:
        print("Fetching",sym,flush=True)
        b=fetch(sym,"15m",start,end); h=fetch(sym,"1h",start-30*MS["1h"],end); q=fetch(sym,"4h",start-30*MS["4h"],end)
        if len(b)<1000 or len(h)<200 or len(q)<80:raise RuntimeError(f"{sym}: insufficient candles {len(b)}/{len(h)}/{len(q)}")
        cut=int(len(b)*TRAIN); sig=make_signals(b,h,q); item={"bars":{"15m":len(b),"1h":len(h),"4h":len(q)},"strategies":{}}
        for name in pooled:
            tr=run(b,sig[name],30,cut); te=run(b,sig[name],cut,len(b))
            item["strategies"][name]={"train":stats(tr),"out_of_sample":stats(te),"raw_signal_count":len(sig[name])}
            pooled[name].extend(te)
            for bps in (0,2,5):
                scenarios[name][bps].extend(run(b,sig[name],cut,len(b),slippage_bps=bps))
        report["results"][sym]=item
        print(sym,"OOS", {k:item["strategies"][k]["out_of_sample"]["trades"] for k in pooled},flush=True)
    report["pooled_out_of_sample"]={k:stats(v) for k,v in pooled.items()}
    report["execution_cost_stress"]={
      "base_fee_each_side_pct":FEE*100,
      "slippage_each_side_bps":[0,2,5],
      "results":{name:{f"slippage_{bps}bps_each_side":stats(rows) for bps,rows in by_bps.items()} for name,by_bps in scenarios.items()},
      "note":"每边手续费固定0.1%；滑点以每边基点计入成本；不含资金费率、盘口冲击与相关币种组合风险"
    }
    report["interpretation_rule"]="样本外交易少于30笔标记为证据不足；优先看净R、Profit Factor、回撤和跨币种一致性，不以单一胜率排名"
    OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"pooled_out_of_sample":report["pooled_out_of_sample"],"output":str(OUT)},ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__":main()
