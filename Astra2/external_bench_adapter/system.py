"""Bench 2.2 System for the fingerprinted Astra-2 Pro runtime."""

from bench22.systems import RECENT, SYS_BASE, Retrieval, System, fmt_base

from .binding import FINGERPRINT, bind_runtime, load_runtime
from .transport import GatewayTransport, PluginGateway
from .vectors import GatewayEncoder, WordPieces


NAME = "astra2-pro-v31p"
PRESENT = ("user", "assistant")


class AstraSystem(System):
    name = NAME

    def __init__(self, gw):
        self.transport = GatewayTransport(gw)
        root = bind_runtime()
        runtime = load_runtime(root)
        from neko_memory.dense_encoder import SharedOnnxEncoder
        from neko_memory.sdk_bridge import RetrieveContext

        self.context = RetrieveContext
        self.encoder = GatewayEncoder(self.transport, WordPieces(root / "models", SharedOnnxEncoder._window_ranges))
        gateway = PluginGateway(self.transport)
        # The frozen constructor has no encoder injection argument. Disable its
        # local session allocation, then attach the metered encoder before ingest.
        self.plugin = runtime.create_plugin("pro", gateway=gateway, config={"enable_dense": False})
        core = self.plugin.core
        self.plugin.config.pop("enable_dense", None)
        core.config.pop("enable_dense", None)
        core.enable_dense = True
        core._encoder = self.encoder
        core.dense_status = "ready"
        self.base_turn = 0
        self.tail_length = 0
        self.native_mark = None
        self.visible_turns = []

    def _check_transport(self):
        failure = self.transport.failure or self.encoder.failure
        if failure is not None:
            raise failure

    def ingest(self, turn):
        self._check_transport()
        expected = self.base_turn + self.tail_length + 1
        if type(turn["turn"]) is not int or turn["turn"] != expected:
            raise ValueError(f"expected contiguous history turn {expected}")
        ephemeral = self.native_mark is not None
        native = {
            "turn": -(self.tail_length + 1) if ephemeral else expected,
            "time": turn["time"], "user": turn["user"], "assistant": turn["assistant"],
            "roomId": "main", "branchId": "main", "visibleTo": list(PRESENT), "ephemeral": ephemeral,
        }
        self.plugin.ingest(native)
        self._check_transport()
        self.visible_turns.append({key: turn[key] for key in ("turn", "time", "user", "assistant")})
        if ephemeral:
            self.tail_length += 1
        else:
            self.base_turn = expected

    def mark(self):
        return self.base_turn

    def begin_tail(self):
        self._check_transport()
        if self.native_mark is not None:
            raise ValueError("a natural probe tail is already open")
        self.native_mark = self.plugin.mark()

    def rewind(self, token):
        if self.native_mark is None or type(token) is not int or token != self.base_turn:
            raise ValueError("invalid active natural-probe checkpoint")
        self.plugin.rewind(self.native_mark)
        del self.visible_turns[token:]
        self.native_mark = None
        self.tail_length = 0

    def retrieve(self, question, now, cutoff_turn, item_id=None):
        self._check_transport()
        if type(cutoff_turn) is not int or cutoff_turn != self.base_turn + self.tail_length:
            raise ValueError("retrieval cutoff differs from the visible prefix")
        recent = self.visible_turns[-RECENT:]
        near_ids = {row["turn"] if row["turn"] <= self.base_turn else self.base_turn - row["turn"]
                    for row in recent}
        ctx = self.context(persona="default", quadrant="A", cutoff_turn=self.base_turn,
                           time=now, question=question, roomId="main", branchId="main",
                           present=list(PRESENT), quoteId=None, near_turn_ids=near_ids)
        result = self.plugin.retrieve(ctx) if self.visible_turns else None
        self._check_transport()
        return self.render(result, ctx, recent)

    def render(self, result, ctx, recent):
        from referee.assembler import build_block3_user_message, render_archive_block

        kwargs = dict(quadrant=ctx.quadrant, time_str=ctx.time, question=ctx.question, present=ctx.present)
        archive, packed = render_archive_block(result.entries if result else (), archive_token_cap=2400,
                                                base_block3_msg=build_block3_user_message(**kwargs), **kwargs)
        source_turns = {row["turn"] for row in recent}
        for entry in packed:
            for source in entry.source_turns:
                if not (-self.tail_length <= source < 0 or 0 < source <= self.base_turn):
                    raise RuntimeError("frozen Pro returned a source outside the visible prefix")
                source_turns.add(self.base_turn - source if source < 0 else source)
        parts = [SYS_BASE]
        if archive:
            parts.append(archive)
        parts.extend(["【最近的对话】", *(fmt_base(row, ctx.time) for row in recent)])
        return Retrieval("\n\n".join(parts), sorted(source_turns), {"runtime_fingerprint": FINGERPRINT})
