"""WordPiece planning in the System, inference through the gateway."""

import numpy as np
from tokenizers import Tokenizer

from bench22.systems import Unavailable

from .transport import BGE


DIMENSION = 512
WINDOW_BATCH = 32


class WordPieces:
    def __init__(self, model_dir, window_ranges):
        self.tokenizer = Tokenizer.from_str((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
        self.tokenizer.no_padding()
        self.window_ranges = window_ranges

    def windows(self, text, max_length, *, segments=False):
        if segments:
            self.tokenizer.no_truncation()
            ids = self.tokenizer.encode(text.strip()).ids
            return [[ids[0], *ids[start:end], ids[-1]]
                    for start, end in self.window_ranges(len(ids), max_length)]
        if not text.strip():
            return []
        self.tokenizer.enable_truncation(max_length=max_length)
        return [self.tokenizer.encode(text.strip()).ids]

    def span(self, text, ordinal, max_length):
        self.tokenizer.no_truncation()
        offsets = self.tokenizer.encode(text).offsets
        for index, (start, end) in enumerate(self.window_ranges(len(offsets), max_length)):
            if index == ordinal and start < end:
                return offsets[start][0], offsets[end - 1][1]
        return None


def quantize(vector):
    return np.clip(np.rint(vector * 127.0), -127.0, 127.0).astype(np.int8)


class GatewayEncoder:
    load_mode = "bench22_gateway"

    def __init__(self, transport, wordpieces):
        self.transport = transport
        self.wordpieces = wordpieces
        self.failure = None

    def _embed(self, windows, phase, tag):
        if self.failure is not None:
            raise self.failure
        vectors = []
        for offset in range(0, len(windows), WINDOW_BATCH):
            batch = windows[offset:offset + WINDOW_BATCH]
            reply = self.transport.request(
                "/embeddings", {"model": f"local:{BGE}", "input": batch, "dimensions": DIMENSION},
                phase, f"{tag}:{offset // WINDOW_BATCH}",
            )
            try:
                expected_tokens = sum(map(len, batch))
                rows = reply["data"]
                usage = reply["usage"]["prompt_tokens"]
                if (type(usage) is not int or usage != expected_tokens
                        or reply["usage"]["total_tokens"] != expected_tokens
                        or [row["index"] for row in rows] != list(range(len(batch)))):
                    raise ValueError("embedding usage or positions differ from the submitted windows")
                matrix = np.asarray([row["embedding"] for row in rows], dtype=np.float32)
                if matrix.shape != (len(batch), DIMENSION) or not np.isfinite(matrix).all():
                    raise ValueError("invalid embedding shape or values")
            except (KeyError, TypeError, ValueError) as exc:
                self.failure = Unavailable(f"local:{BGE} /embeddings invalid response: {exc}")
                raise self.failure from exc
            vectors.extend(matrix)
        return vectors

    def encode_float32(self, text, *, max_length=64):
        windows = self.wordpieces.windows(text, max_length)
        if not windows:
            return np.zeros(DIMENSION, dtype=np.float32)
        return self._embed(windows, "retrieve", "bge-query")[0]

    def encode_int8(self, text, *, max_length=96):
        windows = self.wordpieces.windows(text, max_length)
        if not windows:
            return np.zeros(DIMENSION, dtype=np.int8)
        tag = "bge-history" if max_length == 192 else "bge-fact"
        return quantize(self._embed(windows, "ingest", tag)[0])

    def encode_turn_segments(self, text, *, max_length=192):
        windows = self.wordpieces.windows(text, max_length, segments=True)
        return [quantize(vector) for vector in self._embed(windows, "ingest", "bge-history")]

    def window_span(self, text, ordinal, *, max_length=192):
        return self.wordpieces.span(text, ordinal, max_length)
