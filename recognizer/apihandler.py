import json
import logging
from collections import Counter
from datetime import datetime
import os
from zoneinfo import ZoneInfo
from http.client import HTTPException
from queue import Full, Queue
from threading import Thread
from urllib.request import Request, urlopen
from uuid import uuid4


class DetectionSender:
    def __init__(self, url=f"http://{os.environ.get('API_SERVICE_NAME', 'localhost')}:{os.environ.get('API_PORT', 8000)}/detect/"):
        self.url = url
        self._visible = Counter()
        self._pending = Queue(maxsize=32)
        self._worker = Thread(target=self._send, daemon=True)
        self._worker.start()

    def update(self, names):
        """Report increases in the number of faces visible under each label."""
        visible = Counter(names)
        for person in (visible - self._visible).elements():
            event = {
                "event_id": str(uuid4()),
                "person": person,
                "timestamp": datetime.now(ZoneInfo("UTC")).isoformat(),
            }
            try:
                self._pending.put_nowait(event)
            except Full:
                logging.warning("Detection queue full; dropped %s", event["event_id"])
        self._visible = visible

    def _send(self):
        while (event := self._pending.get()) is not None:
            request = Request(
                self.url,
                data=json.dumps(event).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            try:
                with urlopen(request, timeout=2) as response:
                    response.read()
            except (OSError, HTTPException) as error:
                logging.warning("Failed to post detection %s: %s", event["event_id"], error)

    def close(self):
        try:
            self._pending.put_nowait(None)
        except Full:
            logging.warning("Exiting with unsent detections")
            return
        self._worker.join(timeout=3)
