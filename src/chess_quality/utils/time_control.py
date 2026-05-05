from __future__ import annotations

import re
from typing import Optional

CLOCK_RE = re.compile(r"\[%clk\s+([0-9]+):([0-9]{1,2}):([0-9]{1,2}(?:\.[0-9]+)?)\]")


def parse_time_control(raw: str | None) -> tuple[Optional[int], Optional[int]]:
    """Parse PGN TimeControl like '180+2' into seconds."""
    if not raw or raw == "-":
        return None, None

    if "+" not in raw:
        try:
            return int(raw), 0
        except ValueError:
            return None, None

    base, inc = raw.split("+", 1)
    try:
        return int(base), int(inc)
    except ValueError:
        return None, None


def infer_speed(base_secs: int | None, increment_secs: int | None, event: str | None) -> str | None:
    """Infer chess speed from event or from total estimated time."""
    if event:
        event_lower = event.lower()
        for speed in ("ultrabullet", "bullet", "blitz", "rapid", "classical", "correspondence"):
            if speed in event_lower:
                return speed

    if base_secs is None:
        return None

    increment_secs = increment_secs or 0
    estimated = base_secs + 40 * increment_secs
    if estimated < 30:
        return "ultrabullet"
    if estimated < 180:
        return "bullet"
    if estimated < 480:
        return "blitz"
    if estimated < 1500:
        return "rapid"
    return "classical"


def parse_clock_from_comment(comment: str | None) -> Optional[float]:
    """Parse Lichess clock annotation from a PGN comment."""
    if not comment:
        return None
    match = CLOCK_RE.search(comment)
    if not match:
        return None
    hours = int(match.group(1))
    minutes = int(match.group(2))
    seconds = float(match.group(3))
    return hours * 3600 + minutes * 60 + seconds


def rating_bucket(rating: int | None, bucket_size: int) -> str | None:
    """Convert rating to a string bucket like '1200-1399'."""
    if rating is None:
        return None
    lower = (rating // bucket_size) * bucket_size
    upper = lower + bucket_size - 1
    return f"{lower}-{upper}"
