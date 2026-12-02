"""Official DeepSeek-V4.1-Flash tokenizer & non-thinking chat message meter.

Enforces SHA-256 verification on both tokenizer.json and encoding.py before any
tokenization occurs. Never falls back to BGE tokenizers, raw json.dumps
tokenization, or character-ratio heuristics.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

from tokenizers import Tokenizer

PINNED_UPSTREAM_REPO = "deepseek-ai/DeepSeek-V4.1-Flash"
PINNED_UPSTREAM_REVISION = "314113f8a7dadb388215396ba5fbee2c610a04d6"
PINNED_THINKING_MODE = "chat"
PINNED_SHA256: dict[str, str] = {
    "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
    "encoding.py": "13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2",
}


class TokenMeterIntegrityError(RuntimeError):
    """Raised when SDK tokenizer/encoding files are missing, altered, or invalid."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sdk_assets(
    sdk_dir: Path | str | None = None,
    *,
    enforce_pinned: bool = True,
) -> dict[str, Any]:
    """Validate manifest.json, tokenizer.json, and encoding.py SHA-256 hashes."""
    root = Path(sdk_dir) if sdk_dir is not None else Path(__file__).resolve().parent
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise TokenMeterIntegrityError(f"Missing SDK manifest: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise TokenMeterIntegrityError(f"Invalid manifest JSON at {manifest_path}: {exc}") from exc

    if manifest.get("thinking_mode") != PINNED_THINKING_MODE:
        raise TokenMeterIntegrityError(
            f"Manifest thinking_mode must be {PINNED_THINKING_MODE!r}, got {manifest.get('thinking_mode')!r}"
        )

    files_meta = manifest.get("files")
    if not isinstance(files_meta, dict):
        raise TokenMeterIntegrityError("Manifest missing 'files' section")

    for filename, pinned_hash in PINNED_SHA256.items():
        entry = files_meta.get(filename)
        if not isinstance(entry, dict) or "sha256" not in entry:
            raise TokenMeterIntegrityError(f"Manifest missing sha256 entry for {filename}")
        manifest_hash = str(entry["sha256"]).lower()
        if enforce_pinned and manifest_hash != pinned_hash:
            raise TokenMeterIntegrityError(
                f"Manifest sha256 for {filename} ({manifest_hash}) != pinned ({pinned_hash})"
            )
        target = root / filename
        if not target.is_file():
            raise TokenMeterIntegrityError(f"Missing required SDK asset: {target}")
        actual_hash = _sha256_file(target)
        if actual_hash != manifest_hash:
            raise TokenMeterIntegrityError(
                f"SHA-256 mismatch for {target}: expected {manifest_hash}, got {actual_hash}"
            )
        if enforce_pinned and actual_hash != pinned_hash:
            raise TokenMeterIntegrityError(
                f"SHA-256 mismatch for {target} against pinned hash: expected {pinned_hash}, got {actual_hash}"
            )

    return manifest


class DeepSeekTokenMeter:
    """SHA-256-verified DeepSeek-V4.1-Flash non-thinking message token meter."""

    def __init__(self, sdk_dir: Path | str | None = None, *, enforce_pinned: bool = True) -> None:
        self.sdk_dir = Path(sdk_dir) if sdk_dir is not None else Path(__file__).resolve().parent
        self.manifest = verify_sdk_assets(self.sdk_dir, enforce_pinned=enforce_pinned)
        self.thinking_mode: str = self.manifest["thinking_mode"]
        self._tokenizer: Tokenizer = Tokenizer.from_file(str(self.sdk_dir / "tokenizer.json"))
        self._encoding_mod: ModuleType = self._load_encoding_module(self.sdk_dir / "encoding.py")

    @staticmethod
    def _load_encoding_module(path: Path) -> ModuleType:
        spec = importlib.util.spec_from_file_location("reso_sdk_deepseek_v41_encoding", str(path))
        if spec is None or spec.loader is None:
            raise TokenMeterIntegrityError(f"Cannot load encoding module from {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "encode_messages"):
            raise TokenMeterIntegrityError(f"encoding.py at {path} missing encode_messages()")
        return mod

    def render_chat_prompt(self, messages: Sequence[dict[str, Any]]) -> str:
        """Render OpenAI-format messages with official DeepSeek-V4.1 chat template."""
        msg_list = [dict(m) for m in messages]
        rendered = self._encoding_mod.encode_messages(msg_list, thinking_mode=self.thinking_mode)
        if not isinstance(rendered, str):
            raise TokenMeterIntegrityError(f"Expected str from encode_messages, got {type(rendered)}")
        return rendered

    def encode_chat_tokens(self, messages: Sequence[dict[str, Any]]) -> list[int]:
        """Return exact DeepSeek-V4.1-Flash token IDs for messages in non-thinking chat mode."""
        rendered = self.render_chat_prompt(messages)
        # encode_messages() already emits <｜begin▁of▁sentence｜> and role special tokens.
        return list(self._tokenizer.encode(rendered, add_special_tokens=False).ids)

    def count_chat_tokens(self, messages: Sequence[dict[str, Any]]) -> int:
        """Return exact token count for messages in non-thinking chat mode."""
        return len(self.encode_chat_tokens(messages))

    def compute_archive_delta_tokens(
        self,
        messages_with_archive: Sequence[dict[str, Any]],
        messages_without_archive: Sequence[dict[str, Any]],
    ) -> int:
        """Exact non-negative token delta between outgoing messages with vs without archive."""
        if list(messages_with_archive) == list(messages_without_archive):
            return 0
        with_count = self.count_chat_tokens(messages_with_archive)
        without_count = self.count_chat_tokens(messages_without_archive)
        delta = with_count - without_count
        return max(0, delta)


_DEFAULT_METER: DeepSeekTokenMeter | None = None


def get_default_meter() -> DeepSeekTokenMeter:
    global _DEFAULT_METER
    if _DEFAULT_METER is None:
        _DEFAULT_METER = DeepSeekTokenMeter()
    return _DEFAULT_METER


def encode_chat_tokens(messages: Sequence[dict[str, Any]]) -> list[int]:
    return get_default_meter().encode_chat_tokens(messages)


def count_chat_tokens(messages: Sequence[dict[str, Any]]) -> int:
    return get_default_meter().count_chat_tokens(messages)


def compute_archive_delta_tokens(
    messages_with_archive: Sequence[dict[str, Any]],
    messages_without_archive: Sequence[dict[str, Any]],
) -> int:
    return get_default_meter().compute_archive_delta_tokens(
        messages_with_archive,
        messages_without_archive,
    )
