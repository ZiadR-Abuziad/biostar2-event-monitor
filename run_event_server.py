"""
Run the BioStar2 Event Monitor Server.

This server:
  - Monitors BioStar2 for authentication success events
  - Delivers user details to client via webhook / polling / WebSocket

Usage:
    python run_event_server.py
"""

import uvicorn
from app.config import settings

if __name__ == "__main__":
    uvicorn.run(
        "app.event_server:app",
        host=settings.HOST,
        port=settings.EVENT_SERVER_PORT,
        reload=False,
        log_level="info",
    )
