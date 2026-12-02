"""Astra-2 Pro v3 delivery entry point (frozen r1 Eco base + lean Pro v3 layer)."""

from __future__ import annotations

from pathlib import Path
import sys

if __package__:
    from . import neko_memory as _runtime
else:
    _root = Path(__file__).resolve().parent
    _existing = sys.modules.get("neko_memory")
    if _existing is not None and Path(_existing.__file__).resolve().parent != _root / "neko_memory":
        raise ImportError("A different neko_memory runtime is already loaded in this process")
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))
    import neko_memory as _runtime

NekoEcoPlugin = _runtime.NekoEcoPlugin
NekoProPlugin = _runtime.NekoProPlugin
create_plugin = _runtime.create_plugin
verify_model_manifest = _runtime.verify_model_manifest

__all__ = [
    "NekoEcoPlugin",
    "NekoProPlugin",
    "create_plugin",
    "verify_model_manifest",
]
