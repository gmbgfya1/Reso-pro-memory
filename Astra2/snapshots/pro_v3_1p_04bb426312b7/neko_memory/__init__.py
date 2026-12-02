"""Neko Memory package: untouched frozen r1 Eco + clean-room Astra-2 Pro v3."""

from __future__ import annotations

from typing import Any, Literal

from .dense_encoder import ModelManifestError, SharedOnnxEncoder, verify_model_manifest
from .plugins import NekoEcoPlugin
from .pro_select import NekoProPlugin
from .sdk_bridge import GatewayClient, MemoryPlugin


def create_plugin(
    tier: Literal["eco", "pro"],
    gateway: GatewayClient | None = None,
    config: dict[str, Any] | None = None,
) -> MemoryPlugin:
    """Standard plugin factory exporting frozen r1 'neko_eco' or Pro v3 'neko_pro'."""
    t = str(tier).strip().lower()
    if t == "eco":
        return NekoEcoPlugin(gateway=None, config=config)
    if t == "pro":
        return NekoProPlugin(gateway=gateway, config=config)
    raise ValueError(f"Unsupported tier {tier!r}; expected 'eco' or 'pro'")


__all__ = [
    "ModelManifestError",
    "NekoEcoPlugin",
    "NekoProPlugin",
    "SharedOnnxEncoder",
    "create_plugin",
    "verify_model_manifest",
]
