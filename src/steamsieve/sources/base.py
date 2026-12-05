"""Base interface for platform sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class ContentSource(ABC):
    """Minimal contract so additional platforms (e.g. YouTube) can share the DB & ML stack."""

    platform: str

    @abstractmethod
    def discover_recent(self, limit: int = 50) -> list[str]:
        """Return a list of external IDs for newly published items."""

    @abstractmethod
    def fetch_item(self, external_id: str) -> dict[str, Any] | None:
        """Fetch structured metadata for a single item."""
