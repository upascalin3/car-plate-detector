from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Pattern


DEFAULT_PLATE_PATTERN = r"[A-Z]{3}[0-9]{3}[A-Z]"


@dataclass(frozen=True)
class ValidationConfig:
    pattern: Pattern[str] = re.compile(DEFAULT_PLATE_PATTERN)


def extract_valid_plate(text: str, config: ValidationConfig = ValidationConfig()) -> Optional[str]:
    normalized = text.upper().replace("  ", "").replace("-", "")
    match = config.pattern.search(normalized)
    return match.group(0) if match else None

