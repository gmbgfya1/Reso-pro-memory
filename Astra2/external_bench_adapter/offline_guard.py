"""Process-level network isolation for the zero-fee evidence runs."""

from pathlib import Path
import sys


def install(*, port=None, bind=False, block_scoring_files=False):
    counts = {"loopback_connects": 0, "blocked_non_loopback": 0}

    def audit(event, args):
        address = None
        if event == "socket.connect":
            address = args[1]
            if (isinstance(address, tuple) and address[0] == "127.0.0.1"
                    and port is not None and address[1] == port):
                counts["loopback_connects"] += 1
                return
        elif event == "socket.bind":
            if bind and args[1][0] == "127.0.0.1":
                return
        elif event == "socket.getaddrinfo":
            if args[0] == "127.0.0.1" and port is not None and args[1] == port:
                return
        elif event in {"socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo",
                       "socket.sendto", "socket.sendmsg"}:
            pass
        elif event == "open" and block_scoring_files and isinstance(args[0], str):
            parts = {part.casefold() for part in Path(args[0]).parts}
            if parts & {"review-only", "histories", "评测私域", "grading", "data_m02_blind"}:
                raise PermissionError("System process cannot read evaluator data")
            return
        else:
            return
        counts["blocked_non_loopback"] += 1
        raise PermissionError("offline proof permits only the designated loopback endpoint")

    sys.addaudithook(audit)
    return counts


def forbid_native_session():
    import onnxruntime

    def forbidden(*args, **kwargs):
        raise AssertionError("System process attempted a direct ONNX session")

    onnxruntime.InferenceSession = forbidden
