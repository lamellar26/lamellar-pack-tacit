"""Abstract FuelAdapter interface decoupling tacitcore from domain-specific fuel formats."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class FuelAdapter(ABC):
    """Domain adapter connecting a structured Fuel (e.g. Bibleome OIA or Acct diff table) to tacitcore."""

    adapter_id: str = "base"

    @abstractmethod
    def extract_features(self, fuel: dict[str, Any]) -> dict[str, Any]:
        """Extract flat language-agnostic features from `fuel` for routing_rules.yaml and micro_moves.yaml."""

    @abstractmethod
    def format_fuel_for_prompt(self, fuel: dict[str, Any]) -> str:
        """Render the grounded fuel facts compactly into the generation prompt."""

    def exempt_anticopy_texts(self, fuel: dict[str, Any]) -> list[str]:
        """Optional texts from the current fuel (e.g. Scripture verses) exempt from Gate T4 anti-copy."""
        return []

    @abstractmethod
    def check_grounding(
        self,
        draft_obj: dict[str, Any],
        assembled_text: str,
        fuel: dict[str, Any],
        *,
        route: dict[str, Any] | None = None,
        locale: dict[str, Any] | None = None,
    ) -> list[str]:
        """Gate T2 deterministic verification: ensure all facts/citations stay strictly within `fuel`."""
