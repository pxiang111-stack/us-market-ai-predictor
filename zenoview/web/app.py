"""Private-first ZenoView PWA and JSON API."""
import asyncio
import hmac
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

from ..config import DATA_DIR, ROOT
from ..backtest import extract_candles, run_backtest

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
SNAPSHOT_FILE = DATA_DIR / "market_snapshot.json"
HISTORY_FILE = DATA_DIR / "history.jsonl"
APP_PASSWORD = os.getenv("ZENOVIEW_APP_PASSWORD", "")
SESSION_SECRET = os.getenv("ZENOVIEW_SESSION_SECRET", "")
AUTO_REFRESH_MINUTES = int(os.getenv("ZENOVIEW_AUTO_REFRESH_MINUTES", "30"))

app = FastAPI(title="ZenoView", version="0.1.0")
app.add_middleware(
    SessionMiddleware, secret_key=SESSION_SECRET or "development-only-change-me",
    session_cookie="zenoview_session", max_age=8 * 60 * 60,
    same_site="lax", https_only=os.getenv("ZENOVIEW_COOKIE_SECURE", "false").lower() == "true",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
refresh_lock = asyncio.Lock()
refresh_state = {"status": "not_started", "last_attempt_utc": None, "message": "尚未运行"}
scheduler_task = None


def _authenticated(request: Request):
    if request.session.get("owner") is not True:
        raise HTTPException(status_code=401, detail="请先登录")


def _load_snapshot():
    if not SNAPSHOT_FILE.exists():
        raise HTTPException(status_code=404, detail="尚无行情快照，请先运行数据采集")
    try:
        return json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"行情快照读取失败：{type(exc).__name__}")


def _append_history(snapshot):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    stamp = snapshot.get("generated_at_utc")
    if HISTORY_FILE.exists():
        try:
            last = HISTORY_FILE.read_text(encoding="utf-8").splitlines()[-1]
            if json.loads(last).get("generated_at_utc") == stamp:
                return
        except (IndexError, ValueError, OSError):
            pass
    with HISTORY_FILE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")) + "\n")


async def _collect_once():
    async with refresh_lock:
        refresh_state.update(status="running", last_attempt_utc=datetime.now(timezone.utc).isoformat(),
                             message="正在抓取行情并运行量化引擎")
        try:
            def run():
                return subprocess.run(
                    [sys.executable, "zenoview.py"], cwd=str(ROOT),
                    capture_output=True, text=True, timeout=1500,
                )
            result = await asyncio.to_thread(run)
            if SNAPSHOT_FILE.exists():
                snapshot = json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))
                _append_history(snapshot)
            if result.returncode != 0:
                tail = (result.stderr or result.stdout or "collector failed")[-1200:]
                refresh_state.update(status="error", message=tail)
                return {"status": "error", "message": tail}
            refresh_state.update(status="ok", message="行情快照已更新")
            return {"status": "ok", "message": "行情快照已更新"}
        except Exception as exc:
            refresh_state.update(status="error", message=f"{type(exc).__name__}: {exc}")
            return {"status": "error", "message": refresh_state["message"]}


async def _periodic_refresh():
    await asyncio.sleep(5)
    while True:
        await _collect_once()
        await asyncio.sleep(max(5, AUTO_REFRESH_MINUTES) * 60)


@app.on_event("startup")
async def startup():
    global scheduler_task
    if AUTO_REFRESH_MINUTES > 0:
        scheduler_task = asyncio.create_task(_periodic_refresh())


@app.on_event("shutdown")
async def shutdown():
    if scheduler_task:
        scheduler_task.cancel()


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/manifest.webmanifest")
async def manifest():
    return FileResponse(STATIC_DIR / "manifest.webmanifest", media_type="application/manifest+json")


@app.get("/sw.js")
async def service_worker():
    return FileResponse(STATIC_DIR / "sw.js", media_type="application/javascript")


@app.get("/api/health")
async def health():
    return {"status": "ok", "app": "ZenoView", "version": "0.1.0"}


@app.post("/api/login")
async def login(request: Request):
    if not APP_PASSWORD or not SESSION_SECRET:
        raise HTTPException(status_code=503, detail="服务端尚未配置登录密码和会话密钥")
    body = await request.json()
    supplied = str(body.get("password", ""))
    if not hmac.compare_digest(supplied, APP_PASSWORD):
        raise HTTPException(status_code=401, detail="密码不正确")
    request.session.clear()
    request.session["owner"] = True
    return {"status": "ok"}


@app.post("/api/logout")
async def logout(request: Request):
    request.session.clear()
    return {"status": "ok"}


@app.get("/api/me")
async def me(request: Request):
    return {"authenticated": request.session.get("owner") is True}


@app.get("/api/status")
async def status(request: Request):
    _authenticated(request)
    return {"refresh": refresh_state, "snapshot_exists": SNAPSHOT_FILE.exists(),
            "auto_refresh_minutes": AUTO_REFRESH_MINUTES}


@app.get("/api/snapshot")
async def snapshot(request: Request):
    _authenticated(request)
    return _load_snapshot()


@app.get("/api/history")
async def history(request: Request, limit: int = 20):
    _authenticated(request)
    if not HISTORY_FILE.exists():
        return {"items": []}
    rows = []
    for line in HISTORY_FILE.read_text(encoding="utf-8").splitlines()[-max(1, min(limit, 100)):]:
        try:
            row = json.loads(line)
            rows.append({
                "generated_at_utc": row.get("generated_at_utc"),
                "signal_count": (row.get("quantitative_analysis", {}).get("data") or {}).get("signal_count"),
                "deepseek_status": (row.get("deepseek_review") or {}).get("status"),
                "available_sections": (row.get("data_quality") or {}).get("available_sections", []),
            })
        except ValueError:
            continue
    return {"items": rows}


@app.post("/api/refresh")
async def refresh(request: Request):
    _authenticated(request)
    return await _collect_once()


@app.get("/api/backtest")
async def backtest(request: Request, symbol: str, timeframe: str = "15m"):
    _authenticated(request)
    if timeframe not in {"15m", "1h", "4h", "1d"}:
        raise HTTPException(status_code=400, detail="不支持的周期")
    snap = _load_snapshot()
    candles = extract_candles(snap, symbol.upper(), timeframe)
    if not candles:
        raise HTTPException(status_code=404, detail=f"{symbol} 没有可用的 {timeframe} K线")
    result = run_backtest(candles)
    result.update({"symbol": symbol.upper(), "timeframe": timeframe,
                   "data_generated_at_utc": snap.get("generated_at_utc")})
    return result
