"""
Event-based Authentication Server
"""

import asyncio
import logging
from typing import Optional

import httpx
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from app.config import settings
from app.event_monitor import EventMonitor

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MAX_STORED_EVENTS = 100
auth_events: list[dict] = []
websocket_clients: list[WebSocket] = []

monitor = EventMonitor()


async def on_auth_success(event: dict, user: dict) -> None:
    payload = {
        "event_id": event.get("id"),
        "timestamp": event.get("datetime"),
        "server_timestamp": event.get("server_datetime"),
        "event_code": event.get("event_type_id", {}).get("code"),
        "device_id": event.get("device_id", {}).get("id"),
        "device_name": event.get("device_id", {}).get("name"),
        "door": event.get("door_id", [{}])[0].get("name") if event.get("door_id") else None,
        "user": {
            "user_id": user.get("user_id"),
            "name": user.get("name"),
            "email": user.get("email", ""),
            "phone": user.get("phone", ""),
            "department": user.get("department", ""),
            "title": user.get("title", ""),
            "user_group": user.get("user_group_id", {}).get("name", ""),
        }
    }

    logger.info(f"✅ Auth event: {payload['user']['name']} ({payload['user']['user_id']}) @ {payload['device_name']}")

    auth_events.append(payload)
    if len(auth_events) > MAX_STORED_EVENTS:
        auth_events.pop(0)

    if settings.CLIENT_WEBHOOK_URL:
        await _send_webhook(payload)

    await _broadcast_websocket(payload)


async def _send_webhook(payload: dict) -> None:
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(settings.CLIENT_WEBHOOK_URL, json=payload)
            logger.info(f"Webhook → {settings.CLIENT_WEBHOOK_URL} status: {resp.status_code}")
    except Exception as e:
        logger.error(f"Webhook failed: {e}")


async def _broadcast_websocket(payload: dict) -> None:
    disconnected = []
    for ws in websocket_clients:
        try:
            await ws.send_json(payload)
        except Exception:
            disconnected.append(ws)
    for ws in disconnected:
        websocket_clients.remove(ws)


app = FastAPI(title="BioStar2 Auth Event Server", version="1.0.0")


@app.on_event("startup")
async def startup():
    logger.info("Starting event server...")
    monitor.set_callback(on_auth_success)
    asyncio.create_task(monitor.start())
    logger.info("Event monitor task created.")


@app.on_event("shutdown")
async def shutdown():
    await monitor.stop()


@app.get("/latest-event")
async def get_latest_event():
    if not auth_events:
        return JSONResponse(content={"event": None, "message": "No auth events yet."})
    return JSONResponse(content={"event": auth_events[-1]})


@app.get("/events")
async def get_all_events(limit: int = 20):
    return JSONResponse(content={
        "count": len(auth_events),
        "events": auth_events[-limit:]
    })


@app.get("/status")
async def status():
    return {
        "monitor": "running",
        "total_auth_events": len(auth_events),
        "websocket_clients": len(websocket_clients),
        "webhook_url": settings.CLIENT_WEBHOOK_URL or "not configured",
        "poll_interval": f"every {settings.EVENT_POLL_INTERVAL} seconds",
        "biostar2_url": settings.BIOSTAR2_URL,
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    websocket_clients.append(websocket)
    logger.info(f"WebSocket connected. Total: {len(websocket_clients)}")
    if auth_events:
        await websocket.send_json({"type": "last_event", "event": auth_events[-1]})
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        websocket_clients.remove(websocket)
        logger.info(f"WebSocket disconnected. Total: {len(websocket_clients)}")
