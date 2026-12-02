"""Loader binding the referee package to the public read-only SDK."""

from __future__ import annotations

import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
PUBLIC_RELEASE_DIR = WORKSPACE_ROOT / "合成语料库" / "发布版"
SDK_DIR = PUBLIC_RELEASE_DIR / "sdk"
SCHEMA_PATH = PUBLIC_RELEASE_DIR / "评分说明" / "schema.json"
DEV_DIR = PUBLIC_RELEASE_DIR / "开发集"
TRAIN_DIR = PUBLIC_RELEASE_DIR / "训练集"

_release_str = str(PUBLIC_RELEASE_DIR)
if _release_str not in sys.path:
    sys.path.insert(0, _release_str)

from sdk import (  # noqa: E402
    RETRIEVE_CONTEXT_ALLOWED_FIELDS,
    ArchiveEntry,
    ArchiveKind,
    DeepSeekTokenMeter,
    GatewayClient,
    MemoryPlugin,
    NearOnlyPlugin,
    PINNED_SHA256,
    PINNED_THINKING_MODE,
    PINNED_UPSTREAM_REPO,
    PINNED_UPSTREAM_REVISION,
    PluginTier,
    Quadrant,
    RetrieveContext,
    RetrieveResult,
    TokenMeterIntegrityError,
    compute_archive_delta_tokens,
    count_chat_tokens,
    encode_chat_tokens,
    get_default_meter,
    verify_sdk_assets,
)

__all__ = [
    "ArchiveEntry",
    "ArchiveKind",
    "DEV_DIR",
    "DeepSeekTokenMeter",
    "GatewayClient",
    "MemoryPlugin",
    "NearOnlyPlugin",
    "PINNED_SHA256",
    "PINNED_THINKING_MODE",
    "PINNED_UPSTREAM_REPO",
    "PINNED_UPSTREAM_REVISION",
    "PUBLIC_RELEASE_DIR",
    "PluginTier",
    "Quadrant",
    "RETRIEVE_CONTEXT_ALLOWED_FIELDS",
    "RetrieveContext",
    "RetrieveResult",
    "SCHEMA_PATH",
    "SDK_DIR",
    "TRAIN_DIR",
    "TokenMeterIntegrityError",
    "WORKSPACE_ROOT",
    "compute_archive_delta_tokens",
    "count_chat_tokens",
    "encode_chat_tokens",
    "get_default_meter",
    "verify_sdk_assets",
]
