"""OpenAI-compatible local BGE service. Launch as a separate process."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

from .binding import bind_runtime, load_runtime
from .transport import BGE
from .vectors import DIMENSION, WINDOW_BATCH, WordPieces


class EmbeddingModel:
    def __init__(self, root):
        load_runtime(root)
        from neko_memory.dense_encoder import SharedOnnxEncoder

        model_dir = root / "models"
        self.encoder = SharedOnnxEncoder.get(model_dir, intra_threads=4)
        self.wordpieces = WordPieces(model_dir, SharedOnnxEncoder._window_ranges)
        self.vocab_size = self.wordpieces.tokenizer.get_vocab_size()
        self.lock = threading.Lock()

    def embed(self, body):
        if body["model"] != BGE or body.get("dimensions", DIMENSION) != DIMENSION:
            raise ValueError("unsupported model or dimensions")
        if body.get("encoding_format", "float") != "float":
            raise ValueError("only float embeddings are supported")
        value = body["input"]
        if isinstance(value, str) or (isinstance(value, list) and value and type(value[0]) is int):
            value = [value]
        if not isinstance(value, list) or not 1 <= len(value) <= WINDOW_BATCH:
            raise ValueError("invalid embedding batch size")
        with self.lock:
            windows = []
            for item in value:
                if isinstance(item, str):
                    ids = self.wordpieces.windows(item, 512)
                    if not ids:
                        raise ValueError("text input must be nonempty")
                    item = ids[0]
                if (not isinstance(item, list) or not 1 <= len(item) <= 512
                        or any(type(n) is not int or not 0 <= n < self.vocab_size for n in item)):
                    raise ValueError("invalid WordPiece sequence")
                windows.append(item)
            rows = [{"object": "embedding", "index": i,
                     "embedding": self.encoder._encode_ids(ids, [1] * len(ids)).tolist()}
                    for i, ids in enumerate(windows)]
        count = sum(map(len, windows))
        return {"object": "list", "model": BGE, "data": rows,
                "usage": {"prompt_tokens": count, "total_tokens": count}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send_json(self, code, value):
        raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        if self.path != "/v1/embeddings":
            self.send_json(404, {"error": "unknown endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 2_000_000:
                raise ValueError("invalid request length")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("expected an object")
            result = self.server.model.embed(body)
        except (KeyError, TypeError, ValueError) as exc:
            self.send_json(400, {"error": str(exc)})
            return
        except RuntimeError:
            self.send_json(503, {"error": "local BGE inference failed"})
            return
        self.send_json(200, result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", required=True, type=int)
    args = parser.parse_args()
    model = EmbeddingModel(bind_runtime())
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.model = model
        print(server.server_port, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
