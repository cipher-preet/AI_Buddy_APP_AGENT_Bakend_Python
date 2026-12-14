from __future__ import annotations

import asyncio
import logging
import os
from urllib.parse import urlsplit

import httpx
from pymongo import ASCENDING

from services.db.mongo import get_database


async def run_slack_delivery_worker() -> None:
    url = os.environ.get("SLACK_DELIVERY_URL", "").strip()
    token = os.environ.get("SLACK_DELIVERY_TOKEN", "").strip()
    if not url and not token:
        return

    parsed = urlsplit(url)
    if (
        len(token) < 32 or parsed.scheme != "https" or not parsed.hostname
        or parsed.username or parsed.password or parsed.query or parsed.fragment
        or parsed.path != "/api/v1/integrations/slack/delivery"
    ):
        logging.getLogger(__name__).error("Slack delivery worker configuration is invalid")
        return

    database = get_database()
    await database.conversations.create_index(
        [("sourceType", ASCENDING), ("slackDelivery.outcome", ASCENDING),
         ("processedAt", ASCENDING), ("_id", ASCENDING)],
        name="slack_meeting_delivery",
        partialFilterExpression={"sourceType": "meeting_extension"},
    )

    async with httpx.AsyncClient(timeout=35, follow_redirects=False) as client:
        while True:
            delay = 60
            try:
                active = await database.slack_integrations.find_one(
                    {"shareFrom": {"$type": "date"}, "deliveryError": None}, {"_id": 1},
                )
                if active:
                    response = await client.post(url, headers={"Authorization": f"Bearer {token}"})
                    if response.is_success:
                        if response.json().get("processed", 0) >= 12:
                            delay = 5
                    else:
                        logging.getLogger(__name__).warning("Slack delivery tick returned %s", response.status_code)
            except (httpx.HTTPError, ValueError) as error:
                logging.getLogger(__name__).warning("Slack delivery tick failed (%s)", type(error).__name__)
            await asyncio.sleep(delay)
