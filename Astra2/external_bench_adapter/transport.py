"""Single-attempt client for the official metered endpoints."""

from http.client import HTTPConnection, HTTPSConnection, HTTPException
import json
import os
from urllib.parse import urlsplit

from bench22.systems import CeilingExceeded, Unavailable


FLASH = "deepseek-v4.1-flash"
BGE = "bge-small-zh-v1.5"
SYSTEM_PHASES = {"ingest", "retrieve"}
EVAL_PHASES = {"answer", "judge"}


def chat_body(messages, max_tokens, *, json_mode=False):
    if type(max_tokens) is not int or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    body = {
        "model": FLASH, "messages": messages, "max_tokens": max_tokens,
        "temperature": 0, "reasoning_effort": "off", "stream": False,
        "thinking": {"type": "disabled"},
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    return body


class GatewayTransport:
    def __init__(self, gw, *, evaluator=False):
        base = os.environ.get("OPENAI_BASE_URL")
        if not base or base.rstrip("/") != gw.base.rstrip("/"):
            raise ValueError("expected the evaluation gateway in OPENAI_BASE_URL")
        self.endpoint = urlsplit(base.rstrip("/"))
        if (self.endpoint.scheme not in {"http", "https"} or not self.endpoint.hostname
                or self.endpoint.username or self.endpoint.password or self.endpoint.query
                or self.endpoint.fragment or self.endpoint.path != "/v1"):
            raise ValueError("expected an HTTP(S) gateway ending in /v1")
        self.gw = gw
        self.phases = EVAL_PHASES if evaluator else SYSTEM_PHASES
        self.token = os.environ.get("BENCH22_EVAL_TOKEN", "") if evaluator else ""
        if evaluator and not self.token:
            raise ValueError("the evaluator's gateway requires BENCH22_EVAL_TOKEN")
        self.failure = None

    def _remember_fatal(self, path, exc):
        if path == "/embeddings" or isinstance(exc, CeilingExceeded):
            self.failure = exc

    def request(self, path, body, phase, tag, timeout=None):
        if self.failure is not None:
            raise self.failure
        if phase not in self.phases or path not in {"/chat/completions", "/embeddings"}:
            raise ValueError("invalid gateway route or phase")
        if path == "/embeddings" and phase not in SYSTEM_PHASES:
            raise ValueError("embedding requests belong to the system")
        cls = HTTPSConnection if self.endpoint.scheme == "https" else HTTPConnection
        connection = cls(self.endpoint.hostname, self.endpoint.port, timeout=timeout or self.gw.timeout)
        headers = {
            "Content-Type": "application/json", "Authorization": "Bearer evaluator-gateway",
            "X-Bench-Run": self.gw.run, "X-Bench-System": self.gw.system,
            "X-Bench-Phase": phase, "X-Bench-Tag": tag,
        }
        if self.token:
            headers["X-Bench-Eval-Token"] = self.token
        try:
            connection.request("POST", self.endpoint.path + path,
                               json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8"), headers)
            response = connection.getresponse()
            raw = response.read()
            if response.status == 403 and b"RUN_COST_CEILING" in raw:
                raise CeilingExceeded("official Bench 2.2 run cost ceiling")
            if response.status != 200:
                raise Unavailable(f"{body['model']} {path} returned HTTP {response.status}")
            return json.loads(raw)
        except (CeilingExceeded, Unavailable) as exc:
            self._remember_fatal(path, exc)
            raise
        except (HTTPException, OSError, ValueError) as exc:
            unavailable = Unavailable(f"{body['model']} {path} failed: {type(exc).__name__}")
            self._remember_fatal(path, unavailable)
            raise unavailable from exc
        finally:
            connection.close()


class PluginGateway:
    def __init__(self, transport):
        self.transport = transport

    def chat(self, messages, *, phase, call_id, model, max_tokens, json_mode=False,
             timeout=None, extra_options=None):
        if model not in {f"deepseek/{FLASH}", FLASH}:
            raise ValueError("unexpected frozen Pro dialogue model")
        return self.transport.request("/chat/completions", chat_body(messages, max_tokens, json_mode=json_mode),
                                      phase, call_id, timeout)


class EvaluatorGateway:
    """Use only in the official answer/judge process."""

    def __init__(self, gw):
        self.transport = GatewayTransport(gw, evaluator=True)

    def chat(self, model, messages, phase, tag="", **options):
        if model != FLASH:
            raise ValueError("expected the official flash price-table key")
        return self.transport.request("/chat/completions", chat_body(messages, options["max_tokens"]), phase, tag)
