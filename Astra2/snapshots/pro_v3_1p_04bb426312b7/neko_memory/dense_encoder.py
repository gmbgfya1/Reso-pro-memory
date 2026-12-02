"""Static INT8 Encoder-only ONNX singleton + Streaming IVF-32 int8 vector index.

Zero torch, zero CUDA, zero network at runtime.
- Verifies models/manifest.json SHA-256 and <= 150 MiB total asset cap on first load.
- Process-wide thread-safe singleton ORT InferenceSession loaded directly via UTF-8 path
  (avoiding redundant Python session._model_bytes copies on ORT 1.26.0, with safe fallback
  to Windows GetShortPathNameW / bytes if needed).
- Each indexed WordPiece window occupies 512 int8 bytes. A query shares its
  source-vector budget across the flat/IVF path, temporary turns and reranking.
- Ephemeral negative turns reside in an isolated overlay rolled back atomically by rewind().
"""

from __future__ import annotations

import ctypes
from array import array
import hashlib
import json
import os
from pathlib import Path
import threading
from typing import Any, Callable

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .sdk_bridge import NEKO_ROOT

MAX_ALLOWED_MODEL_BYTES = 157_286_400  # 150 MiB exact hard limit
EMBED_DIM = 512
DEFAULT_MODELS_DIR = NEKO_ROOT / "models"


class ModelManifestError(RuntimeError):
    """Raised when static ONNX assets fail manifest or SHA-256 verification."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model_manifest(
    models_dir: Path | str | None = None,
    *,
    allow_pending: bool = False,
) -> dict[str, Any]:
    """Verify models/manifest.json schema, exact file sizes, total <= 150 MiB, and SHA-256 hashes.

    When manifest['status'] == 'pending_handover':
    - If allow_pending=True, returns the manifest cleanly with zero loaded model bytes.
    - If allow_pending=False, raises ModelManifestError stating missing assets.
    """
    root = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ModelManifestError(f"Missing model manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    status = str(manifest.get("status", "ready")).strip().lower()
    files = manifest.get("files")

    if status == "pending_handover":
        if not allow_pending:
            missing = [m.get("filename", "?") for m in (manifest.get("missing_assets_requested_from_lead_designer") or [])]
            raise ModelManifestError(
                f"Static ONNX assets pending handover at {manifest_path}: missing {missing}"
            )
        if isinstance(files, list) and len(files) > 0:
            raise ModelManifestError("pending_handover manifest must not declare active files")
        if int(manifest.get("total_bytes", 0)) != 0:
            raise ModelManifestError("pending_handover manifest must declare total_bytes == 0")
        return manifest

    if not isinstance(files, list) or not files:
        raise ModelManifestError(f"Manifest {manifest_path} missing non-empty 'files' list")

    total_bytes = 0
    for item in files:
        fname = item.get("filename")
        expected_sha = str(item.get("sha256", "")).lower()
        expected_bytes = int(item.get("bytes", -1))
        if not fname or not expected_sha or expected_bytes <= 0:
            raise ModelManifestError(f"Malformed manifest file entry: {item!r}")
        for req_field in ("upstream_repo", "upstream_revision", "calibration_data_source"):
            if not item.get(req_field):
                raise ModelManifestError(f"Manifest entry {fname} missing provenance field {req_field!r}")
        fpath = root / fname
        if not fpath.is_file():
            raise ModelManifestError(f"Missing static model asset: {fpath}")
        actual_bytes = fpath.stat().st_size
        if actual_bytes != expected_bytes:
            raise ModelManifestError(f"Byte mismatch for {fpath}: expected {expected_bytes}, got {actual_bytes}")
        actual_sha = _sha256_file(fpath)
        if actual_sha != expected_sha:
            raise ModelManifestError(f"SHA-256 mismatch for {fpath}: expected {expected_sha}, got {actual_sha}")
        total_bytes += actual_bytes

    if total_bytes > MAX_ALLOWED_MODEL_BYTES:
        raise ModelManifestError(f"Total static model bytes {total_bytes} exceeds 150 MiB cap ({MAX_ALLOWED_MODEL_BYTES})")
    if int(manifest.get("total_bytes", -1)) != total_bytes:
        raise ModelManifestError(
            f"Manifest total_bytes {manifest.get('total_bytes')} != summed actual bytes {total_bytes}"
        )
    return manifest


def _windows_short_path(path: Path) -> str | None:
    if os.name != "nt":
        return None
    try:
        buf = ctypes.create_unicode_buffer(4096)
        ret = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, len(buf))
        if ret > 0:
            return buf.value
    except Exception:
        return None
    return None


class SharedOnnxEncoder:
    """Thread-safe process-wide singleton for INT8 Encoder-only ONNX inference."""

    _lock = threading.Lock()
    _instances: dict[Path, "SharedOnnxEncoder"] = {}

    @classmethod
    def get(cls, models_dir: Path | str | None = None, *, intra_threads: int = 4) -> "SharedOnnxEncoder":
        root = (Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR).resolve()
        with cls._lock:
            inst = cls._instances.get(root)
            if inst is None:
                inst = cls(root, intra_threads=intra_threads)
                cls._instances[root] = inst
            return inst

    def __init__(self, models_dir: Path, *, intra_threads: int = 4) -> None:
        self.models_dir = models_dir
        self.manifest = verify_model_manifest(models_dir)
        onnx_file: Path | None = None
        tok_file: Path | None = None
        for item in self.manifest["files"]:
            role = item.get("role", "")
            p = models_dir / item["filename"]
            if "onnx" in role or item["filename"].endswith(".onnx"):
                onnx_file = p
            elif "tokenizer" in role or item["filename"] == "tokenizer.json":
                tok_file = p
        if onnx_file is None or tok_file is None:
            raise ModelManifestError(f"Manifest at {models_dir} missing ONNX or tokenizer entry")

        # Load tokenizer via UTF-8 string (100% Chinese-path safe)
        self._tok_lock = threading.Lock()
        self._tokenizer = Tokenizer.from_str(tok_file.read_text(encoding="utf-8"))
        self._tokenizer.enable_truncation(max_length=96)
        self._tokenizer.no_padding()

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(intra_threads, os.cpu_count() or 2))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # History windows and one-off queries have different sequence lengths.
        # Return temporary CPU buffers after inference instead of retaining
        # a high-water allocation and shape-specific plans for the full chat.
        opts.enable_mem_pattern = False
        opts.enable_cpu_mem_arena = False

        # Prefer direct file path (ORT 1.26.0 supports Unicode paths without retaining Python _model_bytes)
        self._load_mode = "direct_path"
        try:
            self._session = ort.InferenceSession(
                str(onnx_file),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        except Exception:
            short = _windows_short_path(onnx_file)
            if short:
                self._load_mode = "short_path"
                self._session = ort.InferenceSession(
                    short,
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
            else:
                self._load_mode = "bytes_fallback"
                raw = onnx_file.read_bytes()
                self._session = ort.InferenceSession(
                    raw,
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                del raw

        self._input_names = [inp.name for inp in self._session.get_inputs()]
        self._output_name = self._session.get_outputs()[0].name

    @property
    def load_mode(self) -> str:
        return self._load_mode

    def encode_float32(self, text: str, *, max_length: int = 64) -> np.ndarray:
        """Encode a single text into an L2-normalized float32[512] vector."""
        clean = text.strip()
        if not clean:
            return np.zeros((EMBED_DIM,), dtype=np.float32)
        with self._tok_lock:
            self._tokenizer.enable_truncation(max_length=max_length)
            enc = self._tokenizer.encode(clean)
        return self._encode_ids(enc.ids, enc.attention_mask)

    def _encode_ids(self, token_ids: list[int], attention: list[int]) -> np.ndarray:
        ids = np.asarray([token_ids], dtype=np.int64)
        mask = np.asarray([attention], dtype=np.int64)
        feeds: dict[str, np.ndarray] = {
            "input_ids": ids,
            "attention_mask": mask,
        }
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(ids)
        vec = self._session.run([self._output_name], feeds)[0][0]
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 1e-12:
            arr = arr / norm
        return arr

    def encode_int8(self, text: str, *, max_length: int = 96) -> np.ndarray:
        """Encode a single text into a compact quantized int8[512] vector (512 bytes)."""
        v = self.encode_float32(text, max_length=max_length)
        return np.clip(np.rint(v * 127.0), -127.0, 127.0).astype(np.int8)

    def encode_turn_segments(self, text: str, *, max_length: int = 192) -> list[np.ndarray]:
        """Encode the entire token sequence with overlapping content windows."""
        if max_length < 3:
            raise ValueError("a window must fit CLS, content and SEP")
        with self._tok_lock:
            self._tokenizer.no_truncation()
            encoded = self._tokenizer.encode(text.strip())
        ids = encoded.ids
        vectors = []
        for start, end in self._window_ranges(len(ids), max_length):
            window = [ids[0], *ids[start:end], ids[-1]]
            v = self._encode_ids(window, [1] * len(window))
            vectors.append(np.clip(np.rint(v * 127.0), -127.0, 127.0).astype(np.int8))
        return vectors

    @staticmethod
    def _window_ranges(count, max_length):
        width = max_length - 2
        stride = max(1, width - max(1, width // 4))
        tail = max(0, count - max_length)
        steps = (tail + stride - 1) // stride
        for i in range(steps + 1):
            start = 1 + (i * tail // steps if steps else 0)
            yield start, min(count - 1, start + width)

    def window_span(self, text, ordinal, *, max_length=192):
        """Map an actually scored segment back to character offsets of this displayable turn."""
        with self._tok_lock:
            self._tokenizer.no_truncation()
            encoded = self._tokenizer.encode(text)
        offsets = encoded.offsets
        for i, (start, end) in enumerate(self._window_ranges(len(offsets), max_length)):
            if i == ordinal and start < end:
                return offsets[start][0], offsets[end - 1][1]
        return None


def _sample_rows(rows, limit):
    """Half recent rows and half spread across the rest, including the oldest."""
    if limit >= len(rows):
        return rows
    recent = (limit + 1) // 2
    older = limit - recent
    end = len(rows) - recent
    return [rows[i * end // older] for i in range(older)] + list(rows[end:])


class DenseQueryScan:
    """One query's actual scored source windows, including cross-channel reranks."""

    def __init__(self, query, limit):
        self.scaled = (query * (1.0 / 127.0)).astype(np.float32)
        self.limit = max(0, limit)
        self.scanned = 0
        self.windows: set[tuple[int, int]] = set()
        self.best: dict[int, float] = {}
        self.best_windows: dict[int, int] = {}
        self.reranked: set[int] = set()

    @property
    def remaining(self):
        return self.limit - self.scanned

    def score(self, keys, vectors):
        # Callers provide distinct, previously unscored rows of this source index.
        if len(keys) > self.remaining:
            raise RuntimeError("source-vector scoring exceeded its query budget")
        scores = vectors.astype(np.float32) @ self.scaled
        self.scanned += len(keys)
        self.windows.update(keys)
        for (tid, window), score in zip(keys, scores.tolist()):
            previous = self.best.get(tid)
            if previous is None or score > previous:
                self.best[tid] = score
                if window:
                    self.best_windows[tid] = window
                else:
                    self.best_windows.pop(tid, None)

    def score_source(self, tid, vectors):
        if vectors is not None and self.remaining and tid not in self.reranked:
            self.reranked.add(tid)
            rows = vectors.reshape(-1, EMBED_DIM)
            if len(rows) == 1 and tid in self.best:
                return self.best[tid]
            # At most the number of previously visited rows can be skipped. Bound
            # even metadata sampling for unusually long, previously unseen sources.
            candidates = _sample_rows(range(len(rows)), min(len(rows), self.limit))
            # Preserve rerank capacity for candidates from the other retrieval channels.
            missing = [i for i in candidates if (tid, i) not in self.windows]
            missing = _sample_rows(missing, min(self.remaining, 8))
            if missing:
                self.score([(tid, i) for i in missing], rows[missing])
        return self.best.get(tid, 0.0)


class _VectorBucket:
    """Vector rows with one directly addressable representative per source in this bucket."""

    __slots__ = ("turn_ids", "window_ids", "first_rows", "sources", "mat", "count")

    def __init__(self, initial_cap: int = 64) -> None:
        self.turn_ids: list[int] = []
        self.window_ids = array("I")
        self.first_rows = array("I")
        self.sources: set[int] = set()
        self.mat: np.ndarray = np.empty((initial_cap, EMBED_DIM), dtype=np.int8)
        self.count: int = 0

    def __len__(self):
        return self.count

    def append(self, turn_id: int, vec_i8: np.ndarray, window: int = 0) -> None:
        if self.count >= self.mat.shape[0]:
            new_cap = self.count + max(16, self.count // 4)
            new_mat = np.empty((new_cap, EMBED_DIM), dtype=np.int8)
            new_mat[: self.count] = self.mat[: self.count]
            self.mat = new_mat
        if turn_id not in self.sources:
            self.sources.add(turn_id)
            self.first_rows.append(self.count)
        self.mat[self.count] = vec_i8
        self.turn_ids.append(turn_id)
        self.window_ids.append(window)
        self.count += 1

    def pop(self):
        self.count -= 1
        tid = self.turn_ids.pop()
        self.window_ids.pop()
        if self.first_rows[-1] == self.count:
            self.first_rows.pop()
            self.sources.remove(tid)
        self.mat[self.count].fill(0)


class StreamingIVF32:
    """Sublinear IVF-32 int8 vector index with flat fast-path (N <= 512) and zero-residue rewind."""

    def __init__(
        self,
        *,
        num_buckets: int = 32,
        flat_threshold: int = 512,
        nprobe: int = 4,
        max_vectors_scan: int = 960,
    ) -> None:
        self.num_buckets = num_buckets
        self.flat_threshold = flat_threshold
        self.nprobe = nprobe
        self.max_vectors_scan = max_vectors_scan

        # Base positive-turn storage (monotonic)
        self._flat = _VectorBucket(initial_cap=512)
        self._ivf_active: bool = False
        self._rebalanced_2k: bool = False
        self._centroids: np.ndarray | None = None  # shape (num_buckets, EMBED_DIM), float32 normalized
        self._buckets: list[_VectorBucket] = []
        self._turn_count: int = 0

        # Ephemeral negative-turn overlay (rolled back atomically via rewind_to_seq)
        self._ephemeral_entries = _VectorBucket(initial_cap=1)
        self._overlay_seqs: list[int] = []

    @property
    def total_vectors(self) -> int:
        return self._turn_count + len(self._ephemeral_entries)

    def add_vector(self, turn_id: int, ingest_seq: int, vec_i8: np.ndarray, *, ephemeral: bool = False, window: int = 0) -> None:
        if ephemeral or turn_id < 0:
            self._ephemeral_entries.append(turn_id, vec_i8, window)
            self._overlay_seqs.append(ingest_seq)
            return

        self._turn_count += 1
        if not self._ivf_active:
            self._flat.append(turn_id, vec_i8, window)
            if self._flat.count >= self.flat_threshold:
                self._build_ivf_from_flat()
        else:
            assert self._centroids is not None
            v_f32 = vec_i8.astype(np.float32) * (1.0 / 127.0)
            cid = int(np.argmax(self._centroids @ v_f32))
            self._buckets[cid].append(turn_id, vec_i8, window)
            # One-time centroid refresh at 2,048 turns to keep 7k+ buckets well-balanced
            if not self._rebalanced_2k and self._turn_count == 2048:
                self._rebalance_ivf()

    def add_segments(self, turn_id: int, seq: int, vectors: list[np.ndarray], *, ephemeral: bool) -> None:
        for window, vector in enumerate(vectors):
            self.add_vector(turn_id, seq, vector, ephemeral=ephemeral, window=window)

    def _build_ivf_from_flat(self) -> None:
        n = self._flat.count
        k = min(self.num_buckets, n)
        mat_f32 = self._flat.mat[:n].astype(np.float32) * (1.0 / 127.0)
        centroids = self._select_centroids_kmeans(mat_f32, k, iters=4)
        sims = mat_f32 @ centroids.T
        assigns = np.argmax(sims, axis=1)
        buckets = [_VectorBucket(initial_cap=max(1, int(size))) for size in np.bincount(assigns, minlength=k)]
        for i in range(n):
            buckets[int(assigns[i])].append(self._flat.turn_ids[i], self._flat.mat[i], self._flat.window_ids[i])
        self._centroids = centroids
        self._buckets = buckets
        self._ivf_active = True
        # Release flat buffer to keep RAM lean
        self._flat = _VectorBucket(initial_cap=1)

    def _rebalance_ivf(self) -> None:
        """One-time fast balanced k-means refresh at N=2048 (~8 ms)."""
        self._rebalanced_2k = True
        all_ids: list[int] = []
        windows = array("I")
        mats: list[np.ndarray] = []
        for b in self._buckets:
            if b.count > 0:
                all_ids.extend(b.turn_ids)
                windows.extend(b.window_ids)
                mats.append(b.mat[: b.count])
        if not mats:
            return
        full_i8 = np.concatenate(mats, axis=0)
        mat_f32 = full_i8.astype(np.float32) * (1.0 / 127.0)
        k = self.num_buckets
        centroids = self._select_centroids_kmeans(mat_f32, k, iters=3)
        assigns = np.argmax(mat_f32 @ centroids.T, axis=1)
        buckets = [_VectorBucket(initial_cap=max(1, int(size))) for size in np.bincount(assigns, minlength=k)]
        # Emitting by source order keeps the recent/older strata meaningful after regrouping.
        for i in sorted(range(len(all_ids)), key=lambda i: (all_ids[i], windows[i])):
            buckets[int(assigns[i])].append(all_ids[i], full_i8[i], windows[i])
        self._centroids = centroids
        self._buckets = buckets

    @staticmethod
    def _select_centroids_kmeans(mat_f32: np.ndarray, k: int, iters: int = 4) -> np.ndarray:
        """Deterministic farthest-first initialization + spherical k-means refinement."""
        n = mat_f32.shape[0]
        chosen = [0]
        # Farthest-first on cosine similarity (max-min distance)
        max_sim = mat_f32 @ mat_f32[0]
        for _ in range(1, k):
            nxt = int(np.argmin(max_sim))
            chosen.append(nxt)
            sim_new = mat_f32 @ mat_f32[nxt]
            max_sim = np.maximum(max_sim, sim_new)
        centroids = mat_f32[chosen].copy()
        for _ in range(iters):
            assigns = np.argmax(mat_f32 @ centroids.T, axis=1)
            for c in range(k):
                mask = assigns == c
                if np.any(mask):
                    mean_v = mat_f32[mask].mean(axis=0)
                    norm = float(np.linalg.norm(mean_v))
                    if norm > 1e-12:
                        centroids[c] = mean_v / norm
        return centroids

    def rewind_to_seq(self, seq: int) -> None:
        """Drop temporary sources and every indexed window of their turns."""
        while self._overlay_seqs and self._overlay_seqs[-1] > seq:
            self._overlay_seqs.pop()
            self._ephemeral_entries.pop()
        if not self._overlay_seqs and self._ephemeral_entries.mat.shape[0] > 64:
            self._ephemeral_entries = _VectorBucket(initial_cap=1)

    def probe(self, q_vec_f32, scan, *, is_allowed, top_k, max_rows):
        """Score independent source turns first within one common row budget."""
        limit = min(scan.remaining, max_rows)
        if limit <= 0 or top_k <= 0:
            return []
        if self._ivf_active:
            assert self._centroids is not None
            similarities = self._centroids @ q_vec_f32
            order = np.argsort(-similarities, kind="stable")[:max(0, self.nprobe)]
            buckets = [self._buckets[i] for i in order if self._buckets[i].count]
        else:
            buckets = [self._flat] if self._flat.count else []
        if self._ephemeral_entries.count:
            buckets.insert(0, self._ephemeral_entries)

        chosen = [[] for _ in buckets]
        keys = set()
        sources = set()
        allowed = {}

        def take(index, candidates, quota, distinct):
            bucket = buckets[index]
            for row in candidates:
                if quota <= 0:
                    break
                tid = bucket.turn_ids[row]
                key = (tid, bucket.window_ids[row])
                if key in keys or distinct and tid in sources:
                    continue
                if tid not in allowed:
                    allowed[tid] = is_allowed(tid)
                if not allowed[tid]:
                    continue
                chosen[index].append(row)
                sources.add(tid)
                keys.add(key)
                quota -= 1

        if sum(b.count for b in buckets) <= limit:
            for i, bucket in enumerate(buckets):
                take(i, range(bucket.count), limit - len(keys), False)
        else:
            for distinct in (True, False):
                # Allocate across all nonempty probes before filling unused shares.
                # The second pass handles short buckets and cross-bucket duplicate turns.
                for fill in (False, True):
                    for i, bucket in enumerate(buckets):
                        remaining = limit - len(keys)
                        if remaining <= 0:
                            break
                        rows = bucket.first_rows if distinct else range(bucket.count)
                        share = (remaining + len(buckets) - i - 1) // (len(buckets) - i)
                        size = limit if fill else share
                        take(i, _sample_rows(rows, size), remaining if fill else share, distinct)
                    if len(keys) >= limit:
                        break
                if len(keys) >= limit:
                    break

        for bucket, selected in zip(buckets, chosen):
            if selected:
                pairs = [(bucket.turn_ids[i], bucket.window_ids[i]) for i in selected]
                matrix = bucket.mat[:bucket.count] if len(selected) == bucket.count and all(
                    row == i for i, row in enumerate(selected)
                ) else bucket.mat[selected]
                scan.score(pairs, matrix)
        return sorted(scan.best.items(), key=lambda pair: -pair[1])[:top_k]

    def search(
        self,
        q_vec_f32: np.ndarray,
        *,
        is_allowed: Callable[[int], bool],
        top_k: int = 24,
    ) -> tuple[list[tuple[int, float]], int]:
        """Return the best scored window per source and the real source-vector row count."""
        scan = DenseQueryScan(q_vec_f32, self.max_vectors_scan)
        hits = self.probe(q_vec_f32, scan, is_allowed=is_allowed, top_k=top_k, max_rows=scan.remaining)
        return hits, scan.scanned
