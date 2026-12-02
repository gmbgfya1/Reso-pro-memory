"""Run the signed local-only Bench 2.2 routing and parity checks."""

import argparse
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
from urllib.parse import urlsplit

from .offline_guard import forbid_native_session, install


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def stop(process):
    if process.poll() is None:
        try:
            process.stdin.write("stop\n")
            process.stdin.flush()
            process.wait(timeout=12)
        except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
            process.kill()
            process.wait(timeout=5)
    process.stdin.close()
    process.stdout.close()


def serve(server):
    with server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        print(server.server_port, flush=True)
        try:
            sys.stdin.readline()
        finally:
            server.shutdown()
            thread.join()


def embedding():
    install(bind=True)
    from .binding import bind_runtime
    from .embedding_service import EmbeddingModel, Handler

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.model = EmbeddingModel(bind_runtime())
    serve(server)


def fake_content(messages):
    text = messages[-1]["content"]
    try:
        obj = json.loads(text)
    except ValueError:
        obj = {}
    if "sources" in obj:
        return '{"facts":[]}'
    if "candidates" in obj:
        return '{"abstain":false,"keep":[0],"state":""}'
    return '{"required":[],"reason":"loopback fixture"}'


def gateway(out):
    install(port=urlsplit(os.environ["BENCH22_LOCAL_URL"]).port, bind=True)
    from bench22 import gateway as official
    from .binding import bind_runtime, load_runtime
    from .transport import FLASH

    assert not official.UPSTREAM and not official.OPENCODE_KEY_FILE and not official.State.keys
    load_runtime(bind_runtime())
    from sdk import get_default_meter

    meter = get_default_meter()
    lock = threading.Lock()

    def stub(url, body, provider, *_args, **_kwargs):
        assert url == official.DEEPSEEK_URL and provider == "deepseek"
        assert body["model"] == FLASH and body["temperature"] == 0
        assert body["reasoning_effort"] == "off" and body["stream"] is False
        assert body["thinking"] == {"type": "disabled"}
        messages = body["messages"]
        if messages[-1]["content"] == "fixture-chat-502":
            raise RuntimeError("synthetic transient chat failure")
        content = fake_content(messages)
        usage = {"prompt_tokens": meter.count_chat_tokens(messages),
                 "completion_tokens": len(meter._tokenizer.encode(content, add_special_tokens=False).ids)}
        assert usage["prompt_tokens"] > 0 and usage["completion_tokens"] <= body["max_tokens"]
        with lock, (out / "mock_chat_requests.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({k: v for k, v in body.items() if k != "messages"} | {"usage": usage}) + "\n")
        return {"model": FLASH, "choices": [{"message": {"content": content}}], "usage": usage}

    def disabled(*_args, **_kwargs):
        raise AssertionError("a paid upstream is disabled")

    official._post = stub
    official._upstream_post = official._key = disabled
    official.State.ledger = official.Ledger(str(out / "official_gateway.jsonl"))
    official.State.cache = official.Cache(":memory:")
    try:
        serve(ThreadingHTTPServer(("127.0.0.1", 0), official.H))
    finally:
        official.State.cache.db.close()


def demo_turn(i, user, assistant):
    return {"turn": i, "time": f"2026-11-{i:02d}T09:00:00+08:00", "user": user, "assistant": assistant}


def fixtures():
    return [
        demo_turn(1, "工具间门卡原来放在蓝色柜子的上层。", "我记住了，门卡原来放在蓝色柜子的上层。"),
        demo_turn(2, "负责人确认，周会从周二改到周四。", "收到，周会改到周四。"),
        demo_turn(3, "工具间门卡已经从蓝色柜子移到橙色柜子下层，之后都放那里。", "确认，门卡现在放在橙色柜子下层。"),
        demo_turn(4, "续记录。" * 65 + "备件编号是青松四号。", "我记下备件编号了。"),
        demo_turn(5, "我昨天把展板放进货架。", "展板已经放进货架。"),
    ]


NOW = "2026-11-06T10:00:00+08:00"
QUERY = "工具间的门卡现在放在哪个柜子的哪一层？"
FACT = "门卡从蓝色柜子改放于橙色柜子下层。"
LONG = "我们核对了门卡与备件登记。" * 42 + "请把橙色柜子的钥匙留在工具间。"


def representative(out, remote):
    from bench22.systems import RECENT, SYS_BASE, Gateway, Unavailable, fmt_base
    from .binding import bind_runtime
    from .system import AstraSystem, NAME
    from .transport import PluginGateway
    import numpy as np

    port = urlsplit(os.environ["OPENAI_BASE_URL"]).port if remote else None
    observed = install(port=port, block_scoring_files=True)
    if remote:
        forbid_native_session()
    gw = Gateway(run="zero-fee-probe", system=f"{NAME}:fixture:dev", timeout=10)
    s = AstraSystem(gw)
    encoder = s.encoder
    if not remote:
        from neko_memory.dense_encoder import SharedOnnxEncoder

        encoder = SharedOnnxEncoder.get(bind_runtime() / "models")
        s.plugin.core._encoder = encoder

        class Stub:
            def chat(self, messages, **_):
                return {"content": fake_content(messages)}

        s.plugin.gateway = s.plugin.writer.gateway = s.plugin.selector.gateway = Stub()

    values = {
        "query_float32": encoder.encode_float32(QUERY, max_length=96).tolist(),
        "fact_int8": encoder.encode_int8(FACT).tolist(),
        "segments_int8": [v.tolist() for v in encoder.encode_turn_segments(LONG)],
        "second_span": encoder.window_span(LONG, 1),
    }
    assert len(values["segments_int8"]) > 1 and np.linalg.norm(values["query_float32"]) > 0.99
    seen_near_ids = []
    official_context = s.context

    def capture_context(**kwargs):
        seen_near_ids.append(sorted(kwargs["near_turn_ids"]))
        return official_context(**kwargs)

    s.context = capture_context
    history = fixtures() + [demo_turn(i, f"独立的日常记录 {i}。", "收到。") for i in range(6, 10)]
    for t in history:
        s.ingest(t)
    assert s.plugin.core.apply_pro_fact(text=FACT, source_turns=[3], branch_id="main",
                                       visible_to=frozenset(("user", "assistant")))
    cutoff = len(history)
    original = s.retrieve(QUERY, NOW, cutoff)
    recent = history[-RECENT:]
    original_ids = {t["turn"] for t in recent}
    recent_text = "\n\n".join(["【最近的对话】", *(fmt_base(row, NOW) for row in recent)])
    assert original.prompt.startswith(SYS_BASE + "\n\n") and original.prompt.endswith(recent_text)
    assert original_ids <= set(original.used_turns) <= set(range(1, cutoff + 1))
    assert set(seen_near_ids[-1]) == original_ids
    try:
        s.retrieve(QUERY, NOW, cutoff + 1)
    except ValueError:
        pass
    else:
        raise AssertionError("a future cutoff was accepted")
    mark = s.mark()
    s.begin_tail()
    tail = [demo_turn(cutoff + 1, "今天出现了独立尾巴哨兵词琥珀鹤。", "收到。"),
            demo_turn(cutoff + 2, "第二个尾巴哨兵词是北岸钟。", "收到第二个词。")]
    for turn in tail:
        s.ingest(turn)
    assert {-1, -2} <= s.plugin.core._turns.keys()
    during = s.retrieve("今天出现的是哪个尾巴哨兵词？", NOW, cutoff + len(tail))
    tail_recent = (history + tail)[-RECENT:]
    assert during.prompt.endswith("\n\n".join(["【最近的对话】", *(fmt_base(row, NOW) for row in tail_recent)]))
    assert {t["turn"] for t in tail_recent} <= set(during.used_turns) <= set(range(1, cutoff + len(tail) + 1))
    assert set(seen_near_ids[-1]) == {row["turn"] for row in tail_recent[:-2]} | {-1, -2}
    s.rewind(mark)
    assert {-1, -2}.isdisjoint(s.plugin.core._turns)
    after = s.retrieve(QUERY, NOW, cutoff)
    assert after.prompt == original.prompt and after.used_turns == original.used_turns
    assert s.mark() == mark and "琥珀鹤" not in after.prompt and "北岸钟" not in after.prompt
    assert max(after.used_turns) <= cutoff and set(seen_near_ids[-1]) == original_ids
    values["retrieval"] = {"prompt": original.prompt, "used_turns": original.used_turns,
                           "tail_prompt": during.prompt, "tail_used_turns": during.used_turns,
                           "near_native_ids": seen_near_ids, "rewind_restored": True,
                           "future_cutoff_rejected": True}
    save(out / ("system_gateway.json" if remote else "native_reference.json"), values)
    if not remote:
        assert observed["loopback_connects"] == 0
        return

    # Exercise the frozen conversation bridge even when this small fixture chooses a local route.
    bridge = PluginGateway(s.transport)
    try:
        bridge.chat([{"role": "user", "content": "fixture-chat-502"}], phase="retrieve",
                    call_id="fixture-chat-502", model="deepseek/deepseek-v4.1-flash", max_tokens=96)
    except Unavailable as exc:
        assert "HTTP 502" in str(exc) and s.transport.failure is None
    else:
        raise AssertionError("unavailable chat was not raised")
    for phase, group, cap in (("ingest", "sources", 512), ("retrieve", "candidates", 96)):
        bridge.chat([{"role": "user", "content": json.dumps({group: []})}], phase=phase,
                    call_id=f"fixture-chat-{phase}", model="deepseek/deepseek-v4.1-flash",
                    max_tokens=cap, json_mode=True)
    print("ready", flush=True)
    sys.stdin.readline()
    failures = {}
    for name, operation in (
        ("retrieve", lambda: s.retrieve("新问题，服务停止后必须报错，纸鸢编号几号？", NOW, cutoff)),
        ("ingest", lambda: AstraSystem(gw).ingest(demo_turn(1, "服务停用后加入新的青玉样本。", ""))),
    ):
        try:
            operation()
        except Unavailable as exc:
            assert "/embeddings returned HTTP 502" in str(exc)
            failures[name] = str(exc)
    assert len(failures) == 2

    with socket.socket() as probe:
        try:
            probe.connect(("192.0.2.1", 9))
        except PermissionError as exc:
            assert "offline proof" in str(exc)
        else:
            raise AssertionError("non-loopback connection was accepted")
    save(out / "failure_and_isolation.json", {"errors": failures, "guard": observed, "direct_onnx": 0})


def official_smoke(out):
    install(port=urlsplit(os.environ["OPENAI_BASE_URL"]).port)
    from types import SimpleNamespace
    from bench22 import natural, runner, systems
    from .harness import registered_system
    from .system import NAME
    from .transport import FLASH

    args = SimpleNamespace(system=NAME, split="dev", workers=1)
    with registered_system():
        gw = runner.Gateway(run="zero-fee-official", system=NAME)
        items = [{"id": "fixture-exam", "persona": "fixture", "question": QUERY, "now": NOW,
                  "cutoff_turn": 5, "rubric": {}}]
        assert runner.run_persona(args, None, {"fixture": fixtures()}, "fixture", items, str(out), gw, None) == []
        sys_gateway = natural.Gateway(run=gw.run, system=f"{NAME}:fixture:natural-dev")
        system = systems.REGISTRY[NAME](sys_gateway)
        for turn in fixtures():
            system.ingest(turn)

        def answer(row, async_ok):
            response = sys_gateway.chat(FLASH, [{"role": "user", "content": natural.answer_prompt(
                row["prompt"], row["time"], row["user"])}], "answer", "fixture-natural-answer", max_tokens=500)
            row["answer"] = response["choices"][0]["message"]["content"]
            save(out / "natural_official_smoke.json", row)

        natural.run_item(system, sys_gateway, 5, {"id": "fixture-natural", "persona": "fixture", "cutoff_turn": 5,
                         "tail": [demo_turn(6, "我还没去工具间。", "收到。")], "tier": "A",
                         "probe": {"user": QUERY, "time": NOW}}, str(out), answer, NAME)
        sys_gateway.chat(FLASH, [{"role": "user", "content": "合成评分材料。"}],
                         "judge", "fixture-evaluator-judge", max_tokens=500)


def controller(out, harness):
    assert out.is_relative_to(Path(__file__).resolve().parent.parent / "runs")
    out.mkdir(exist_ok=False)
    repo = Path(__file__).resolve().parents[2]
    install()
    pass_keys = {"PATH", "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "TEMP", "TMP",
                 "USERPROFILE", "LOCALAPPDATA", "ASTRA2_RUNTIME_ROOT"}
    env = {key: value for key, value in os.environ.items() if key.upper() in pass_keys}
    env.update(PYTHONPATH=os.pathsep.join((str(repo), str(harness))), ASTRA2_LOOPBACK_TEST="1",
               PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false", NO_PROXY="*", PYTHONIOENCODING="utf-8")
    command = [sys.executable, "-X", "utf8", "-B", "-m", "Astra2.external_bench_adapter.verify_loopback",
               "--out", str(out)]

    with ExitStack() as stack:
        def child(role, extra=None):
            log = stack.enter_context((out / f"{role}.log").open("w", encoding="utf-8"))
            process = subprocess.Popen([*command, "--role", role], cwd=repo, env=env | (extra or {}),
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, encoding="utf-8")
            stack.callback(stop, process)
            return process

        def port(process):
            line = process.stdout.readline().strip()
            if not line.isdecimal():
                raise RuntimeError("loopback child failed before binding; see role log")
            return int(line)

        model = child("embedding")
        model_port = port(model)
        gw = child("gateway", {"BENCH22_LOCAL_URL": f"http://127.0.0.1:{model_port}/v1",
                               "BENCH22_EVAL_TOKEN": "local-evidence-token"})
        gw_port = port(gw)
        client = {"OPENAI_BASE_URL": f"http://127.0.0.1:{gw_port}/v1"}
        native = child("native", client)
        smoke = child("official", client | {"BENCH22_EVAL_TOKEN": "local-evidence-token"})
        remote = child("remote", client)
        assert remote.stdout.readline().strip() == "ready", "System parity fixture did not reach failure test"
        smoke_text = smoke.stdout.read()
        (out / "official.stdout.log").write_text(smoke_text, encoding="utf-8")
        assert native.wait(timeout=30) == smoke.wait(timeout=30) == 0
        model.stdin.write("stop\n")
        model.stdin.flush()
        assert model.wait(timeout=15) == 0
        remote.stdin.write("continue\n")
        remote.stdin.flush()
        assert remote.wait(timeout=30) == 0

    ref = json.loads((out / "native_reference.json").read_bytes())
    metered = json.loads((out / "system_gateway.json").read_bytes())
    assert ref == metered
    rows = [json.loads(line) for line in (out / "official_gateway.jsonl").read_text(encoding="utf-8").splitlines()]
    embeddings = [r for r in rows if r["route"] == "embed"]
    chats = [r for r in rows if r["route"] == "chat"]
    assert embeddings and chats and all(row["model"] == "deepseek-v4.1-flash" for row in rows)
    assert all(row["in_tokens"] > 0 and row["out_tokens"] == 0 and row["entry"] for row in embeddings)
    assert all(abs(row["cost_cny"] - round(row["in_tokens"] * 1.296 / 1e6, 8)) < 1e-10 for row in embeddings)
    assert {"bge-history", "bge-fact", "bge-query"} <= {row["tag"].rsplit(":", 1)[0] for row in embeddings}
    assert {row["phase"] for row in chats} >= {"ingest", "retrieve", "answer", "judge"}
    assert all(row["entry"] == (row["phase"] in {"ingest", "retrieve"}) for row in chats)
    from .binding import FINGERPRINT, bind_runtime
    result = {"vectors_and_retrieval_equal": True, "recent_six_and_tail_rewind_passed": True,
        "chat_502_non_latching_passed": True, "bge_disconnect_failed_closed": True,
        "exact_fixture_sha256": hashlib.sha256(
        (out / "system_gateway.json").read_bytes()).hexdigest(),
        "runtime_fingerprint": FINGERPRINT, "runtime_path": str(bind_runtime()),
        "embedding_calls": len(embeddings), "embedding_input_tokens": sum(r["in_tokens"] for r in embeddings),
        "phase_embedding_tokens": {phase: sum(r["in_tokens"] for r in embeddings if r["phase"] == phase)
                                   for phase in ("ingest", "retrieve")},
        "standard_embedding_cny": round(sum(r["cost_cny"] for r in embeddings), 8),
        "gateway_real_cny_field": round(sum(r["real_cny"] for r in rows), 8),
        "physical_provider_calls": 0, "physical_paid_cny": 0, "chat_stub_calls": len(chats),
        "embed_process_pid": model.pid, "gateway_process_pid": gw.pid, "system_process_pid": remote.pid,
        "loopback_ports": {"model": model_port, "gateway": gw_port}}
    save(out / "loopback_summary.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--harness", type=Path)
    parser.add_argument("--role", choices=("embedding", "gateway", "native", "official", "remote"))
    args = parser.parse_args()
    out = args.out.resolve()
    if args.role == "embedding":
        embedding()
    elif args.role == "gateway":
        gateway(out)
    elif args.role == "official":
        official_smoke(out)
    elif args.role:
        representative(out, args.role == "remote")
    else:
        controller(out, args.harness.resolve(strict=True))


if __name__ == "__main__":
    main()
