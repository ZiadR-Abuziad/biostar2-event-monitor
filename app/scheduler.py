"""
Scheduler — refreshes the embedding cache from BioStar2 every N minutes.
Uses APScheduler with asyncio backend.
"""

import asyncio
import logging

from apscheduler.schedulers.background import BackgroundScheduler

from app.cache import EmbeddingCache
from app.config import settings

logger = logging.getLogger(__name__)


def start_scheduler(cache: EmbeddingCache) -> BackgroundScheduler:
    """Start a background job that refreshes the cache on a fixed interval."""

    scheduler = BackgroundScheduler()

    def _refresh_job():
        logger.info("Scheduled cache refresh triggered.")
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(cache.refresh())
        finally:
            loop.close()

    scheduler.add_job(
        _refresh_job,
        trigger="interval",
        minutes=settings.CACHE_REFRESH_MINUTES,
        id="cache_refresh",
    )
    scheduler.start()
    logger.info(f"Cache refresh scheduled every {settings.CACHE_REFRESH_MINUTES} minutes.")
    return scheduler
