#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
from openai import OpenAI

BASE=Path(__file__).resolve().parent
def main():
    key=os.getenv("DEEPSEEK_API_KEY","").strip()
    if not key: raise RuntimeError("缺少DEEPSEEK_API_KEY")
    data=json.loads((BASE/"snapshot.json").read_text(encoding="utf-8"))
    if data.get("source")!="Binance Spot public market-data connector" or data.get("api_key_used") is not False:
        raise RuntimeError("快照来源或无API Key标记校验失败")
    if len(data.get("symbols",[])) != 3: raise RuntimeError("快照标的数量不完整")
    prompt="""你是谨慎的短线加密市场分析员。仅根据输入的Binance真实公开行情快照做判断。
输出中文，简洁但有依据：
1) 整体市场情绪：偏多/中性/偏空及理由；
2) BTC、ETH、BNB分别判断24小时动量、最近16根15分钟K线结构、波动与成交活跃度；
3) 说明主动买入成交占比（taker_buy_quote / quote_volume）所能支持的结论，但不要把它夸大成完整订单流；
4) 给出未来数小时的条件式情景和关键观察区间（只能引用输入中实际出现的高低点/价格，或明确标注为观察位）；
5) 明确数据局限：这是Binance加密现货，不代表美股或QQQ/NVDA/SOXL；没有资金费率、全市场深度、新闻或链上数据；不保证预测。
不得虚构数据、胜率、指标或价格。先写抓取时间UTC和数据来源。
行情快照JSON：
"""+json.dumps(data,ensure_ascii=False,separators=(",",":"))
    client=OpenAI(api_key=key,base_url="https://api.deepseek.com",timeout=120,max_retries=0)
    try:
        r=client.chat.completions.create(model="deepseek-flash",messages=[
            {"role":"system","content":"只依据用户提供的行情数据进行谨慎分析，不得编造。"},
            {"role":"user","content":prompt}],temperature=0.2,max_tokens=2200,extra_body={"thinking":{"type":"disabled"}})
        if not r.choices or not (r.choices[0].message.content or "").strip():
            raise RuntimeError("DeepSeek返回空结论")
        conclusion=r.choices[0].message.content.strip()
    finally: client.close()
    result={"snapshot":data,"model":"deepseek-flash","conclusion":conclusion}
    (BASE/"deepseek_result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("===== DEEPSEEK CONCLUSION =====",flush=True)
    print(conclusion,flush=True)
if __name__=="__main__":
    try: main()
    except Exception as e:
        print(f"FATAL: {type(e).__name__}: {e}",file=sys.stderr,flush=True); sys.exit(1)
