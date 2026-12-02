"""Register the isolated System with an unmodified copy of bench22."""

from contextlib import contextmanager
import json
import os
import subprocess
import sys

from bench22 import natural, runner, systems
from bench22.systems import CeilingExceeded, Retrieval, System, Unavailable

from .system import NAME
from .transport import EvaluatorGateway


def entry_env(environ):
    permitted = {
        "PATH", "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "USERPROFILE", "LOCALAPPDATA",
        "TMP", "TEMP", "PYTHONPATH", "PYTHONHASHSEED", "PYTHONDONTWRITEBYTECODE",
        "TOKENIZERS_PARALLELISM", "OPENBLAS_NUM_THREADS", "ASTRA2_LOOPBACK_TEST",
        "ASTRA2_RUNTIME_ROOT", "OPENAI_BASE_URL",
    }
    return {key: value for key, value in environ.items() if key.upper() in permitted}


class IsolatedSystem(System):
    name = NAME

    def __init__(self, gw):
        env = entry_env(os.environ)
        self.child = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-B", "-m", "Astra2.external_bench_adapter.worker",
             "--run", gw.run, "--system", gw.system],
            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
        )

    def _call(self, method, *values):
        try:
            self.child.stdin.write(json.dumps([method, values], ensure_ascii=False) + "\n")
            self.child.stdin.flush()
            line = self.child.stdout.readline()
        except (BrokenPipeError, OSError) as exc:
            raise Unavailable("Astra-2 System process exited") from exc
        if not line:
            raise Unavailable("Astra-2 System process exited")
        reply = json.loads(line)
        if "error" in reply:
            exc = {"Unavailable": Unavailable, "CeilingExceeded": CeilingExceeded,
                   "ValueError": ValueError}.get(reply["error"], RuntimeError)
            raise exc(reply["message"])
        return reply["ok"]

    def ingest(self, turn):
        self._call("ingest", {field: turn[field] for field in ("turn", "time", "user", "assistant")})

    def retrieve(self, question, now, cutoff_turn, item_id=None):
        return Retrieval(*self._call("retrieve", question, now, cutoff_turn))

    def mark(self):
        return self._call("mark")

    def begin_tail(self):
        self._call("begin_tail")

    def rewind(self, token):
        self._call("rewind", token)

    def close(self):
        self.child.stdin.close()
        try:
            self.child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()
        finally:
            self.child.stdout.close()


@contextmanager
def registered_system():
    """Install the System and normalize official answer/judge calls in the evaluator."""
    systems_open = []
    original_persona = runner.run_persona

    def make(gw):
        system = IsolatedSystem(gw)
        systems_open.append(system)
        return system

    def run_persona(args, release, hist, persona, items, outdir, gw, sample_ids):
        gw.system = f"{args.system}:{persona}:{args.split}"
        return original_persona(args, release, hist, persona, items, outdir, gw, sample_ids)

    class HarnessGateway(systems.Gateway):
        def chat(self, model, messages, phase, tag="", **kwargs):
            with self.lock:
                if not hasattr(self, "_evaluator_gateway"):
                    self._evaluator_gateway = EvaluatorGateway(self)
                return self._evaluator_gateway.chat(model, messages, phase, tag, **kwargs)

    originals = runner.Gateway, natural.Gateway
    if NAME in systems.REGISTRY:
        raise RuntimeError("Astra-2 System is already registered")
    systems.REGISTRY[NAME] = make
    runner.Gateway = natural.Gateway = HarnessGateway
    runner.run_persona = run_persona
    try:
        yield
    finally:
        runner.run_persona = original_persona
        runner.Gateway, natural.Gateway = originals
        del systems.REGISTRY[NAME]
        for system in systems_open:
            system.close()
