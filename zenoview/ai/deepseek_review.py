"""DeepSeek is a reviewer of deterministic signals, not a price generator."""
import json
import os
from datetime import datetime, timezone
from openai import OpenAI


def review_signals(snapshot, signal_report):
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        return {"status":"skipped","reason":"DEEPSEEK_API_KEY not configured"}
    client = OpenAI(api_key=key, base_url="https://api.deepseek.com")
    prompt = {
        "instruction": (
            "你是独立风控审查员。仅审查输入的量化信号，不得创造行情价格、入场价、止损价或目标价。"
            "如果量化信号为WAIT，不得升级为交易信号。重点寻找反向证据：支撑位派发、阻力位吸筹、"
            "假突破、放量不涨/放量不跌、趋势冲突、数据过期。只返回JSON。"
        ),
        "required_schema": {
            "market_risk":"low|medium|high",
            "summary":"中文简要结论",
            "reviews":[{"symbol":"标的","verdict":"APPROVE|REJECT|WAIT",
                        "counter_evidence":"反向证据或缺失证据","reason":"审查理由"}]
        },
        "market_data_status": {k: v.get("status") for k, v in snapshot.get("sections", {}).items()},
        "quant_signals": signal_report
    }
    try:
        response = client.chat.completions.create(
            model=os.getenv("DEEPSEEK_MODEL","deepseek-flash"),
            messages=[
                {"role":"system","content":"严格遵守输入约束，只输出JSON，不提供输入中不存在的价格。"},
                {"role":"user","content":json.dumps(prompt,ensure_ascii=False,separators=(",",":"))}
            ],
            temperature=0.2, max_tokens=5000,
            response_format={"type":"json_object"},
            extra_body={"thinking":{"type":"disabled"}}
        )
        parsed = json.loads((response.choices[0].message.content or "").strip())
        allowed = {x["symbol"]:x for x in signal_report.get("signals",[])}
        reviews = parsed.get("reviews",[])
        clean = []
        for row in reviews:
            symbol = row.get("symbol")
            if symbol not in allowed:
                continue
            if allowed[symbol]["action"] == "WAIT" and row.get("verdict") == "APPROVE":
                row["verdict"] = "WAIT"
                row["counter_evidence"] = (row.get("counter_evidence","") + "；量化引擎为WAIT，AI不得升级信号").strip("；")
            if row.get("verdict") not in ("APPROVE","REJECT","WAIT"):
                row["verdict"] = "WAIT"
            clean.append(row)
        return {"status":"ok","model":os.getenv("DEEPSEEK_MODEL","deepseek-flash"),
                "reviewed_at_utc":datetime.now(timezone.utc).isoformat(),
                "review":{**parsed,"reviews":clean}}
    except Exception as exc:
        return {"status":"unavailable","error":f"{type(exc).__name__}: {exc}"}
