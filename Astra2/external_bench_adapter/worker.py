"""Narrow JSON-over-pipes boundary between the evaluator and AstraSystem."""

import argparse
import json
import os
import sys
from urllib.parse import urlsplit

from bench22.systems import CeilingExceeded, Gateway, Unavailable

from .system import AstraSystem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--system", required=True)
    args = parser.parse_args()
    if "BENCH22_EVAL_TOKEN" in os.environ:
        raise RuntimeError("the System process received an evaluator credential")
    if os.environ.get("ASTRA2_LOOPBACK_TEST") == "1":
        from .offline_guard import forbid_native_session, install

        install(port=urlsplit(os.environ["OPENAI_BASE_URL"]).port, block_scoring_files=True)
        forbid_native_session()
    system = AstraSystem(Gateway(run=args.run, system=args.system))
    allowed = {
        "ingest": system.ingest, "retrieve": system.retrieve, "mark": system.mark,
        "begin_tail": system.begin_tail, "rewind": system.rewind,
    }
    for line in sys.stdin:
        method, values = json.loads(line)
        try:
            result = allowed[method](*values)
            if method == "retrieve":
                result = [result.prompt, result.used_turns, result.meta]
            reply = {"ok": result}
        except (Unavailable, CeilingExceeded, ValueError, RuntimeError) as exc:
            reply = {"error": type(exc).__name__, "message": str(exc)}
        print(json.dumps(reply, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
