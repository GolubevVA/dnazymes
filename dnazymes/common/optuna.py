from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class OptunaSearchResult:
    best_params: dict[str, Any]
    best_value: float
