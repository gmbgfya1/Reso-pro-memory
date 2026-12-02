"""Public SDK bridge for Neko Memory Plugin (zero torch, zero network)."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

# Resolve public read-only SDK without enumerating forbidden parent directories.
_PACKAGE_DIR = Path(__file__).resolve().parent
_NEKO_ROOT = _PACKAGE_DIR.parent
_PUBLIC_RELEASE_DIR = _NEKO_ROOT.parent / "合成语料库" / "发布版"
if not _PUBLIC_RELEASE_DIR.is_dir():
    for _anc in _NEKO_ROOT.parents[:4]:
        _cand = _anc / "合成语料库" / "发布版"
        if _cand.is_dir():
            _PUBLIC_RELEASE_DIR = _cand
            break

if _PUBLIC_RELEASE_DIR.is_dir():
    _rel_str = str(_PUBLIC_RELEASE_DIR)
    if _rel_str not in sys.path:
        sys.path.insert(0, _rel_str)

from sdk import (  # noqa: E402
    ArchiveEntry,
    ArchiveKind,
    GatewayClient,
    MemoryPlugin,
    PluginTier,
    Quadrant,
    RetrieveContext,
    RetrieveResult,
)

__all__ = [
    "ArchiveEntry",
    "ArchiveKind",
    "GatewayClient",
    "MemoryPlugin",
    "NEKO_ROOT",
    "PluginTier",
    "Quadrant",
    "RetrieveContext",
    "RetrieveResult",
]

NEKO_ROOT: Path = _NEKO_ROOT


def causal_key(turn_id: int) -> tuple[int, int]:
    """Dialogue causal commit order: positive base turns ascending, then ephemeral -1, -2, ..."""
    return (0, turn_id) if turn_id > 0 else (1, -turn_id)


def sort_source_turns(turns: Any) -> list[int]:
    """Deduplicate and sort source_turns in dialogue causal commit order."""
    unique = {int(t) for t in turns if isinstance(t, int) and not isinstance(t, bool) and t != 0}
    return sorted(unique, key=causal_key)
