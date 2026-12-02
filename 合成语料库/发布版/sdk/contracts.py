"""Public Stage 2 SDK contracts (stage2-spec-1.6).

Shared read-only contract definitions for the referee harness and all candidate
memory plugin tracks (Eco / Pro).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from typing import Any, Literal, Protocol, runtime_checkable

Quadrant = Literal["A", "B", "C", "D"]
ArchiveKind = Literal["fact", "state", "schedule", "boundary", "episode"]
PluginTier = Literal["eco", "pro"]

RETRIEVE_CONTEXT_ALLOWED_FIELDS: tuple[str, ...] = (
    "persona",
    "quadrant",
    "cutoff_turn",
    "time",
    "question",
    "roomId",
    "branchId",
    "present",
    "quoteId",
    "near_turn_ids",
)


@dataclass(slots=True)
class RetrieveContext:
    """Strictly whitelisted 10-field runtime retrieval context.

    Never carries question IDs, categories, rubrics, turn_mode, or corpus paths.
    """

    persona: str
    quadrant: Quadrant
    cutoff_turn: int
    time: str
    question: str
    roomId: str
    branchId: str
    present: list[str]
    quoteId: int | None
    near_turn_ids: set[int]

    def __post_init__(self) -> None:
        actual = tuple(f.name for f in fields(self))
        if actual != RETRIEVE_CONTEXT_ALLOWED_FIELDS:
            raise ValueError(
                f"RetrieveContext fields {actual} do not match spec whitelist {RETRIEVE_CONTEXT_ALLOWED_FIELDS}"
            )
        if not isinstance(self.cutoff_turn, int) or isinstance(self.cutoff_turn, bool) or self.cutoff_turn < 1:
            raise ValueError(f"cutoff_turn must be positive int >= 1, got {self.cutoff_turn!r}")
        if self.quadrant not in ("A", "B", "C", "D"):
            raise ValueError(f"quadrant must be one of A/B/C/D, got {self.quadrant!r}")


@dataclass(slots=True)
class ArchiveEntry:
    """Single source-bound recalled memory item returned by a plugin."""

    kind: ArchiveKind
    text: str
    source_turns: list[int]


@dataclass(slots=True)
class RetrieveResult:
    """Structured return payload of MemoryPlugin.retrieve()."""

    entries: list[ArchiveEntry]
    meta: dict[str, Any] | None = None


@runtime_checkable
class GatewayClient(Protocol):
    """Metered gateway protocol exposed to plugins (and referee)."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        phase: str,
        call_id: str,
        model: str = "deepseek/deepseek-v4.1-flash",
        max_tokens: int = 1024,
        json_mode: bool = False,
        timeout: float | None = None,
        extra_options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Issue a metered chat completion request."""
        ...

    def embed(
        self,
        texts: list[str],
        *,
        phase: str,
        call_id: str,
        model: str,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Issue a metered cloud embedding request."""
        ...

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        phase: str,
        call_id: str,
        model: str,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """Issue a metered cloud rerank request."""
        ...


class MemoryPlugin(ABC):
    """Abstract base class for Stage 2 memory plugins (Eco / Pro)."""

    name: str
    tier: PluginTier

    def __init__(
        self,
        gateway: GatewayClient | None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self.gateway = gateway
        self.config: dict[str, Any] = dict(config) if config else {}

    @abstractmethod
    def ingest(self, turn: dict[str, Any]) -> None:
        """Ingest one history_turn (turn >= 1) or ephemeral_turn (turn <= -1, ephemeral=True)."""

    @abstractmethod
    def retrieve(self, ctx: RetrieveContext) -> RetrieveResult:
        """Retrieve structured source-bound archive entries for the current turn."""

    @abstractmethod
    def mark(self) -> Any:
        """Create a rewind checkpoint before an interactive multi-beat probe."""

    @abstractmethod
    def rewind(self, token: Any) -> None:
        """Roll back all ephemeral turns and derived index state to the checkpoint."""

    def drain(self) -> None:
        """Optional flush hook called after base history ingestion completes."""
        return None


class NearOnlyPlugin(MemoryPlugin):
    """Built-in zero-memory pure near-window baseline plugin (tier='eco')."""

    name: str = "near-only"
    tier: PluginTier = "eco"

    def ingest(self, turn: dict[str, Any]) -> None:
        return None

    def retrieve(self, ctx: RetrieveContext) -> RetrieveResult:
        return RetrieveResult(entries=[])

    def mark(self) -> Any:
        return None

    def rewind(self, token: Any) -> None:
        return None
