from __future__ import annotations

import csv
import os
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple


def majority_vote(items: List[str]) -> Optional[str]:
    if not items:
        return None
    return Counter(items).most_common(1)[0][0]


def ensure_csv_header(path: str):
    if os.path.exists(path):
        return
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Plate Number", "Timestamp"])


@dataclass
class TemporalConfig:
    buffer_size: int = 5
    cooldown_seconds: int = 10
    csv_path: str = "plates_log.csv"


class TemporalPlateConfirmer:
    def __init__(
        self,
        config: TemporalConfig = TemporalConfig(),
        now: Callable[[], float] = time.time,
        format_ts: Callable[[float], str] = lambda _: time.strftime("%Y-%m-%d %H:%M:%S"),
    ):
        self.config = config
        self._now = now
        self._format_ts = format_ts
        self._buffer: List[str] = []
        self._last_saved_plate: Optional[str] = None
        self._last_saved_time: float = 0.0

        ensure_csv_header(self.config.csv_path)

    def update(self, plate: Optional[str]) -> Tuple[Optional[str], bool]:
        if plate:
            self._buffer.append(plate)
            if len(self._buffer) > self.config.buffer_size:
                self._buffer.pop(0)

        confirmed = majority_vote(self._buffer)

        saved = False
        now = self._now()
        if (
            confirmed
            and confirmed != self._last_saved_plate
            and (now - self._last_saved_time) > self.config.cooldown_seconds
        ):
            with open(self.config.csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([confirmed, self._format_ts(now)])
            self._last_saved_plate = confirmed
            self._last_saved_time = now
            saved = True

        return confirmed, saved

