"""Load the exact Rev2 runtime without changing any of its files."""

import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parent.parent
FINGERPRINT = "04bb426312b74f0a58d7c46cdbeaf78e8f793a4f43d6893a61f9af5c12f734ef"
SNAPSHOT = PROJECT / "snapshots" / f"pro_v3_1p_{FINGERPRINT[:12]}"


def digest(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def runtime_assets(root):
    model_dir = root / "models"
    manifest = json.loads((model_dir / "manifest.json").read_bytes())
    files = [root / "plugin.py", *sorted((root / "neko_memory").glob("*.py")),
             model_dir / "manifest.json", *(model_dir / entry["filename"] for entry in manifest["files"])]
    return {path.relative_to(root).as_posix(): file_sha(path) for path in files}


def bind_runtime():
    root = Path(os.environ.get("ASTRA2_RUNTIME_ROOT", SNAPSHOT)).resolve(strict=True)
    assets = runtime_assets(root)
    actual = digest(dict(artifacts=assets, config={}, tier="pro"))
    if len(assets) != 18 or actual != FINGERPRINT:
        raise RuntimeError(f"Rev2 runtime fingerprint mismatch: {actual}")
    return root


def load_runtime(root):
    specs = spec_from_file_location("astra2_bench_frozen_plugin", root / "plugin.py")
    module = module_from_spec(specs)
    specs.loader.exec_module(module)
    if not Path(sys.modules["neko_memory"].__file__).resolve().is_relative_to(root):
        raise RuntimeError("wrong neko_memory runtime")
    return module
