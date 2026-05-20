"""
BioStar2 Event Monitor
-----------------------
Polls /api/events/search every few seconds.
Filters by specific device ID and auth success event codes.
When a successful authentication event is detected,
fetches the user details and forwards to the client.
"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional, Callable

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

# FaceStation F2 auth success code for this installation
AUTH_SUCCESS_CODES = {
    "4867",    # FaceStation F2 Authentication Success
    "20736",   # Access Granted
    "20737",   # Access Granted (exit)
    "20480",   # Authentication Success
    "20481",   # Authentication Success (exit)
}


class EventMonitor:
    def __init__(self):
        self._client: Optional[httpx.AsyncClient] = None
        self._session_id: Optional[str] = None
        self._last_event_datetime: Optional[str] = None
        self._running = False
        self._on_auth_success: Optional[Callable] = None

    def set_callback(self, callback: Callable) -> None:
        self._on_auth_success = callback

    async def start(self) -> None:
        self._running = True
        self._last_event_datetime = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")

        device_msg = f"device {settings.BIOSTAR2_DEVICE_ID}" if settings.BIOSTAR2_DEVICE_ID else "ALL devices"
        logger.info(f"Event monitor starting — watching {device_msg}, polling every {settings.EVENT_POLL_INTERVAL}s...")
        await self._monitor_loop()

    async def stop(self) -> None:
        self._running = False
        if self._client:
            await self._client.aclose()

    async def _monitor_loop(self) -> None:
        logger.info("Event monitor loop started.")
        while self._running:
            try:
                if not self._session_id:
                    await self._login()

                events = await self._fetch_new_events()

                for event in events:
                    event_code = str(event.get("event_type_id", {}).get("code", ""))
                    user_id_obj = event.get("user_id", {})
                    user_id = user_id_obj.get("user_id", "") if isinstance(user_id_obj, dict) else ""
                    device_name = event.get("device_id", {}).get("name", "")

                    logger.info(f"Event → code={event_code} user_id={user_id} device={device_name}")

                    if event_code in AUTH_SUCCESS_CODES and user_id:
                        logger.info(f"✅ Auth success! user_id={user_id} code={event_code}")
                        user_details = await self._fetch_user(user_id)
                        if self._on_auth_success and user_details:
                            await self._on_auth_success(event, user_details)

            except httpx.HTTPStatusError as e:
                if e.response.status_code == 401:
                    logger.warning("Session expired — re-logging in...")
                    self._session_id = None
                else:
                    logger.error(f"HTTP error: {e.response.status_code} — {e.response.text[:200]}")
            except httpx.ConnectError as e:
                logger.error(f"Cannot connect to BioStar2: {e}")
            except Exception as e:
                logger.exception(f"Unexpected error: {e}")

            await asyncio.sleep(settings.EVENT_POLL_INTERVAL)

    async def _login(self) -> None:
        logger.info(f"Logging into BioStar2 at {settings.BIOSTAR2_URL}...")

        if self._client:
            await self._client.aclose()

        self._client = httpx.AsyncClient(
            base_url=settings.BIOSTAR2_URL,
            verify=settings.BIOSTAR2_VERIFY_SSL,
            timeout=15,
            follow_redirects=True,
        )

        resp = await self._client.post(
            "/api/login",
            json={"User": {
                "login_id": settings.BIOSTAR2_USER,
                "password": settings.BIOSTAR2_PASSWORD,
            }},
        )
        resp.raise_for_status()
        self._session_id = resp.headers.get("bs-session-id")
        logger.info(f"Login successful. Session ID: {'found' if self._session_id else 'NOT FOUND'}")

    def _headers(self) -> dict:
        return {"bs-session-id": self._session_id} if self._session_id else {}

    async def _fetch_new_events(self) -> list:
        """
        Fetch new events filtered by:
          - datetime (only new events since last check)
          - device_id (only from the configured device)
        """
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")

        # Build conditions — always filter by datetime
        conditions = [
            {
                "column": "datetime",
                "operator": 3,   # BETWEEN
                "values": [self._last_event_datetime, now]
            }
        ]

        # Add device filter if configured
        if settings.BIOSTAR2_DEVICE_ID:
            conditions.append({
                "column": "device_id.id",
                "operator": 0,   # EQUAL
                "values": [settings.BIOSTAR2_DEVICE_ID]
            })

        payload = {
            "Query": {
                "limit": 100,
                "conditions": conditions,
                "orders": [
                    {"column": "datetime", "descending": False}
                ]
            }
        }

        resp = await self._client.post(
            "/api/events/search",
            json=payload,
            headers=self._headers(),
        )
        resp.raise_for_status()

        events = resp.json().get("EventCollection", {}).get("rows", [])
        self._last_event_datetime = now

        if events:
            logger.info(f"Fetched {len(events)} new event(s) from device {settings.BIOSTAR2_DEVICE_ID or 'ALL'}.")

        return events

    async def _fetch_user(self, user_id: str) -> Optional[dict]:
        try:
            resp = await self._client.get(
                f"/api/users/{user_id}",
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.json().get("User", {})
        except Exception as e:
            logger.error(f"Could not fetch user {user_id}: {e}")
            return None
