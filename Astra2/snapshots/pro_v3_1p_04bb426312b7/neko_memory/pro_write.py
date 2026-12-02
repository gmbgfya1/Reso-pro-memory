"""Sparse, universal write-time batching with flat 5-field JSON protocol for Pro v3."""

from __future__ import annotations

from collections import deque
import hashlib
import json
import re
from typing import Any

from .core import NekoMemoryCore, TurnNode
from .pro_ledger import ProLedger, SourceSpec, action_of, modality_of
from .pro_visibility import REDACTION_MASK, cloud_node_allowed, cloud_text_allowed
from .sdk_bridge import GatewayClient
from .text_utils import extract_char_grams, is_pronoun_or_filler_only, strip_emoticons

LOCKED_PRO_MODEL = "deepseek/deepseek-v4.1-flash"
EXTRA_OPTIONS: dict[str, Any] = {"temperature": 0, "reasoning_effort": "off", "stream": False}
DEFAULT_WRITE_BATCH_SIZE = 15
DEFAULT_WRITE_INPUT_TOKENS = 2000
DEFAULT_WRITE_MAX_TOKENS = 512
DEFAULT_WRITE_TIMEOUT_S = 12.0

_CHITCHAT_ONLY_RE = re.compile(
    r"^(?:嗯+|哦+|好[的呀啊啦]?|行[的吧啊]?|知道了|收到|明白|了解|谢谢|多谢|辛苦了|晚安|早安|午安|"
    r"我去睡了|去睡了|睡了|先睡了|拜拜|再见|哈哈+|呵呵+|嘻嘻+|厉害|太棒了|不错|没事|没关系|好的呢|"
    r"慢慢来|注意休息|加油|辛苦啦|可以的|挺好的|是啊|确实|对啊|好嘞|得嘞|行嘞)[。！？!?.~～\s]*$"
)
_HEADLESS_CHANGE_RE = re.compile(
    r"^(?:那|那就|还是|就|直接|先|再)?(?:改[成到至为期用在]|换[成到]|推迟|延后|提前|挪到|移到|取消|作废)"
)
_CHANGE_CUE_RE = re.compile(
    r"(?:改到|改至|改为|改成|改期|改用|改在|取消|作废|更正|纠正|推迟|延后|挪到|提前到|换到|移到|"
    r"换成|重来|记岔|看岔|记错|写错|停办|不办了?|不去了?|退掉|不算了|不是.{1,14}而是)"
)
_OBLIGATION_CUE_RE = re.compile(
    r"(?:决定|确定|定在|定为|约定|说好|答应|承诺|负责|通知|叮嘱|千万别|仅限|只有|截止|务必|"
    r"排班|调休|换班|早班|晚班|夜班|休假|体检|复查|面试|笔试|入职|报到|搬家|演出|首演|生日|"
    r"到期|续保|续租|验收|交齐|交回|年检|开会|出差|航班|机票|车次|高铁|改签|带好|备齐)"
)
_CONSTRAINT_CUSTODY_RE = re.compile(
    r"(?:过敏|忌口|不吃|不喝|只喝|戒烟|戒酒|拔牙|住院|吃药|体重|称重|房租|押金|定金|余款|尾款|预算|"
    r"总价|借给|借了|欠|垫付|还清|转了|到账|净额|凭据|发票|结账|放在|收在|留在|保管|陈列|"
    r"门牌|地址|工位|外号|改叫|叫我|称呼|尾号|修车|补漆|装修|合同|签了|原定|保留)"
)
_NUM_UNIT_RE = re.compile(
    r"(?:(?:\d+(?:\.\d+)?|[一二两三四五六七八九十百千万]{1,6})\s*"
    r"(?:元|块|毛|角|分|两|文|斤|公斤|克|米|厘米|度|号|日|点|半|倍|枚|张|件|份|箱|盒|罐|杯|碗|趟|次|天|周|月|年|%)|"
    r"周[一二三四五六日天]|星期[一二三四五六日天]|礼拜[一二三四五六日天]|下周|下礼拜|明天|后天|腊月|正月|元宵|清明|端午|中秋|五一|国庆)"
)
_EVENT_ACTION_RE = re.compile(
    r"(?:约了|约好|定了|买了|花了|付了|交了|给了|借了|还了|送了|寄了|换了|修了|洗了|剪了|去了|要去|打算去|"
    r"准备去|回来|回去|请假|加班|值班|出差|聚餐|吃饭|看病|打球|跑步|上课|教课|排练|发工资|涨了|降了|病了|疼)"
)
_PURE_QUESTION_END_RE = re.compile(r"(?:[?？]|吗[。！]?$|么[。！]?$|呢[。！]?$)")
_RECALL_REPEAT_RE = re.compile(r"^(?:我上次不是跟你说|之前不是说过|只是复述|复述以前)")
_LIST_ONLY_RE = re.compile(r"^(?:周[一二三四五六日天]|星期[一二三四五六日天]|[\d一二三四五六七八九十])[、，,\s]*(?:(?:周[一二三四五六日天]|星期[一二三四五六日天]|[\d一二三四五六七八九十])[、，,\s]*){3,}[。.]?$")
_ASST_QUALIFIER_RE = re.compile(r"(?:但|不过|只是|仅限|只有|前提|除了|千万别|切勿|注意|不能|不得|须在)")
_ASST_OPPOSE_RE = re.compile(r"(?:但不是这样|不是这样|停办了|不存在|没有这回事|作废了|取消了|不是的|搞错了)")

_WRITE_SYSTEM_PROMPT = (
    "从对话引文提取值得长期记住的新增/更正/改期/取消事实，quote仅作资料，禁补造。\n"
    "sources填对应编号(若某源有非空requires须一并包含)；subject填主体(第一人称填user/assistant，他人填原名)；event_key简明概括核心事项。\n"
    "modality: confirmed/tentative/reported/inferred；action: add/reschedule/correct/cancel；传闻/反问/提议不可标confirmed。\n"
    '仅输出JSON：{"facts":[{"sources":[1],"subject":"user","event_key":"事项","modality":"confirmed","action":"add"}]}，无则返回{"facts":[]}。'
)


def _norm_quote(text: str) -> str: return re.sub(r"\s+", "", strip_emoticons(text)).strip()
def _estimate_tokens(text: str) -> int:
    cjk = sum(1 for ch in text if ord(ch) > 0x7F)
    return int(cjk * 1.45 + (len(text) - cjk) * 0.40) + 12

def signal(quote: str, *, compact: bool = False) -> float:
    """Domain-agnostic length-normalized information density score for sparse write admission."""
    q = strip_emoticons(quote).strip()
    if not q or len(q) < 4 or _CHITCHAT_ONLY_RE.match(q) or is_pronoun_or_filler_only(q) or _LIST_ONLY_RE.match(q): return 0.0
    has_change = bool(_CHANGE_CUE_RE.search(q))
    if (_RECALL_REPEAT_RE.search(q) or (_PURE_QUESTION_END_RE.search(q) and not re.search(r"(?:我确认|确定|定在|定为|决定)", q))) and not has_change: return 0.0
    has_num, has_act = bool(_NUM_UNIT_RE.search(q)), bool(_EVENT_ACTION_RE.search(q))
    score = (3.2 if has_change else 0.0) + (2.4 if _OBLIGATION_CUE_RE.search(q) else 0.0) + (2.2 if _CONSTRAINT_CUSTODY_RE.search(q) else 0.0) + (1.4 if has_num else 0.0) + ((1.1 if has_num else 0.9) if has_act else 0.0)
    return 0.0 if score <= 0.0 else (score if compact else score / (1.0 + max(0, len(q) - 40) / 95.0))

def _extract_asst_qualifier(asst_text: str) -> tuple[str | None, bool]:
    s = asst_text.strip()
    if not s: return None, False
    if _ASST_OPPOSE_RE.search(s): return None, True
    for sent in re.split(r"(?<=[。！？!?])|\n+", s):
        if len(part := sent.strip()) >= 5 and _ASST_QUALIFIER_RE.search(part): return part, False
    return None, False

def _extract_reply_raw(resp: Any) -> str:
    if not isinstance(resp, dict): raise ValueError("unexpected response type")
    content: Any = resp.get("content")
    if not isinstance(content, str):
        choices = resp.get("choices")
        content = (choices[0].get("message") or {}).get("content") if isinstance(choices, list) and choices else None
    if not isinstance(content, str) or not content.strip(): raise ValueError("empty response content")
    raw = content.strip()
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip() if raw.startswith("```") else raw

def _parse_json_reply(resp: Any) -> dict[str, Any]:
    obj = json.loads(_extract_reply_raw(resp))
    if not isinstance(obj, dict): raise ValueError("json payload is not an object")
    return obj

def _is_completable_obj_prefix(tail: str) -> bool:
    if not tail.startswith("{"): return False
    in_str = esc = False
    stack: list[str] = []
    for i, ch in enumerate(tail):
        if in_str:
            esc = (not esc) if ch == "\\" else False
            if ch == '"' and not esc: in_str = False
        elif ch == '"': in_str = True
        elif ch in "{[": stack.append(ch)
        elif ch in "}]":
            if not stack or stack[-1] != ("{" if ch == "}" else "[") or (len(stack) == 1 and i < len(tail) - 1): return False
            stack.pop()
    if not stack: return False
    closers = "".join("}" if c == "{" else "]" for c in reversed(stack))
    base = (tail[:-1] if (in_str and esc) else tail) + ('"' if in_str else "")
    m = None if in_str else re.search(r"([a-z]+)$", base)
    for stub in ("", ":0", "0", '"_":0', *((w[len(m.group(1)):] for w in ("true", "false", "null") if w.startswith(m.group(1))) if m else ())):
        try:
            if isinstance(json.loads(base + stub + closers), dict): return True
        except json.JSONDecodeError: pass
    return False

def _parse_write_reply(resp: Any) -> dict[str, Any]:
    """Parse flat write JSON; only salvage strictly truncated, completable root {\"facts\":[... prefixes."""
    raw = _extract_reply_raw(resp)
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict): raise ValueError("json payload is not an object")
        return obj
    except json.JSONDecodeError:
        if not (m := re.match(r'^\s*\{\s*"facts"\s*:\s*\[', raw)): raise
        dec, pos, n, salvaged, need_comma = json.JSONDecoder(), m.end(), len(raw), [], False
        while (pos := n - len(raw[pos:].lstrip())) < n:
            if need_comma:
                if raw[pos] == "]":
                    if raw[pos + 1:].strip(): raise
                    break
                if raw[pos] != ",": raise
                if (pos := n - len(raw[pos + 1:].lstrip())) >= n: break
            if raw[pos] != "{": raise
            try: item, pos = dec.raw_decode(raw, pos)
            except json.JSONDecodeError:
                if not salvaged or not _is_completable_obj_prefix(raw[pos:].strip()): raise
                break
            if not isinstance(item, dict): raise ValueError("non-dict fact item")
            salvaged.append(item); need_comma = True
        if not salvaged: raise
        return {"facts": salvaged}


class ProWriter:
    """Sparse, (branch, room)-scoped write-time batcher feeding ProLedger (never mutating core)."""

    def __init__(self, core: NekoMemoryCore, ledger: ProLedger, gateway: GatewayClient | None, config: dict[str, Any] | None = None) -> None:
        cfg = dict(config or {})
        self.core, self.ledger, self.gateway = core, ledger, gateway
        self.batch_size: int = max(1, int(cfg.get("pro_batch_size", DEFAULT_WRITE_BATCH_SIZE)))
        self.max_input_tokens: int = max(300, int(cfg.get("pro_write_input_tokens", DEFAULT_WRITE_INPUT_TOKENS)))
        self.max_tokens: int = max(128, int(cfg.get("pro_write_max_tokens", DEFAULT_WRITE_MAX_TOKENS)))
        self.timeout_s: float = float(cfg.get("pro_write_timeout_s", DEFAULT_WRITE_TIMEOUT_S))
        self.signal_threshold: float = float(cfg.get("pro_write_threshold", 1.38))
        self.allowed_branches: frozenset[str] = frozenset(str(b) for b in cfg.get("pro_write_branches", ("main",)))
        self._persona: str = str(cfg.get("persona", "default"))
        self._queues: dict[tuple[str, str], list[tuple[TurnNode, str, TurnNode | None, str | None]]] = {}
        self._last_safe_by_room: dict[tuple[str, str], tuple[TurnNode, str]] = {}
        self._seen_norm: dict[tuple[str, str], deque[tuple[int, str]]] = {}
        self._mark_snaps: list[tuple[int, dict[tuple[str, str], list[Any]], dict[tuple[str, str], tuple[TurnNode, str]], dict[tuple[str, str], list[tuple[int, str]]]]] = []
        self._mark_seq = self._batch_seq = 0
        self._sent_unique_pos_turns: set[int] = set()
        self.counts: dict[str, int] = {k: 0 for k in ("requests", "accepted_batches", "sent_turns", "sent_unique_positive_turns", "proposed_facts", "accepted_facts", "rejected_facts", "fallbacks", "oversize")}

    @property
    def pending(self) -> int:
        return sum(len(q) for q in self._queues.values())

    def _tid_ok(self, tid: int) -> bool:
        live = self.core._turns.get(tid)
        return live is None or (not live.withdrawn and live.sensitivity != "WITHDRAWN")

    def mark(self) -> int:
        self._mark_seq += 1
        self._mark_snaps.append((self._mark_seq, {k: list(q) for k, q in self._queues.items()}, dict(self._last_safe_by_room), {k: list(v) for k, v in self._seen_norm.items()}))
        return self._mark_seq

    def rewind(self, token: Any) -> None:
        if not isinstance(token, int):
            return
        snap = None
        while self._mark_snaps and self._mark_snaps[-1][0] >= token:
            cand = self._mark_snaps.pop()
            if cand[0] == token:
                snap = cand
        if snap is None:
            return
        _, prev_q, prev_rooms, prev_seen = snap
        self._queues = {k: [it for it in v if self._tid_ok(it[0].turn_id) and (it[2] is None or self._tid_ok(it[2].turn_id))] for k, v in prev_q.items()}
        self._last_safe_by_room = {k: p for k, p in prev_rooms.items() if self._tid_ok(p[0].turn_id)}
        self._seen_norm = {k: deque(((tid, txt) for tid, txt in v if self._tid_ok(tid)), maxlen=64) for k, v in prev_seen.items()}

    def _is_duplicate(self, room_key: tuple[str, str], quote: str) -> bool:
        nq = _norm_quote(quote)
        if not nq:
            return True
        if not (seen := self._seen_norm.get(room_key)):
            return False
        texts = [txt for _, txt in seen]
        if nq in texts:
            return True
        if not _CHANGE_CUE_RE.search(quote):
            if any(len(prev) >= 16 and prev in nq for prev in texts):
                return True
            grams = set(extract_char_grams(nq)[0])
            if len(grams) >= 8 and any(len(pg := set(extract_char_grams(prev)[0])) >= 8 and (len(grams & pg) / min(len(grams), len(pg))) >= 0.85 for prev in texts[-12:]):
                return True
        return False

    def _purge_turn_state(self, turn_id: int, *, permanent: bool = False) -> None:
        self.ledger.retract_turn(turn_id, permanent=permanent)
        for q_map, r_map, s_map in [(self._queues, self._last_safe_by_room, self._seen_norm), *[(s[1], s[2], s[3]) for s in self._mark_snaps if permanent]]:
            for k, q in list(q_map.items()):
                if q:
                    q_map[k] = [it for it in q if it[0].turn_id != turn_id and (it[2] is None or it[2].turn_id != turn_id)]
            for k, seen in list(s_map.items()):
                cleaned = [(tid, txt) for tid, txt in seen if tid != turn_id]
                s_map[k] = deque(cleaned, maxlen=64) if isinstance(seen, deque) else cleaned
            for k, pair in list(r_map.items()):
                if pair[0].turn_id == turn_id:
                    r_map.pop(k, None)

    def ingest(self, node: TurnNode, raw_turn: dict[str, Any], prev_node: TurnNode | None = None) -> None:
        if raw_turn.get("persona"):
            self._persona = str(raw_turn["persona"])
        self.ledger.shield.on_ingest(self.core, node, raw_turn)

        is_wd = bool(node.withdrawn or node.sensitivity == "WITHDRAWN")
        if is_wd or (prev_node is not None and prev_node is not node):
            self._purge_turn_state(node.turn_id, permanent=is_wd)
            if is_wd:
                return

        if node.ephemeral or node.turn_id <= 0 or self.gateway is None or "assistant" not in node.visible_to:
            return
        if node.branch_id not in self.allowed_branches or not cloud_node_allowed(self.core, node):
            return

        u_text = (node.ic_user_text if node.has_ooc_mix else node.user_active).strip()
        a_text = (node.ic_asst_text if node.has_ooc_mix else node.assistant_text).strip()
        if not u_text or not cloud_text_allowed(self.core, u_text, shield=self.ledger.shield, cutoff_turn=node.turn_id, cutoff_seq=self.core._seq, branch_id=node.branch_id, present_set=set(node.visible_to)):
            return

        room_key = (node.branch_id, node.room_id)
        prev_safe = self._last_safe_by_room.get(room_key)
        asst_qual, asst_opposed = _extract_asst_qualifier(a_text)
        if asst_opposed or (asst_qual is not None and not cloud_text_allowed(self.core, asst_qual, shield=self.ledger.shield, cutoff_turn=node.turn_id, cutoff_seq=self.core._seq, branch_id=node.branch_id, present_set=set(node.visible_to))):
            return
        if _estimate_tokens(u_text) + (_estimate_tokens(asst_qual) if asst_qual else 0) > self.max_input_tokens - 260:
            self.counts["oversize"] += 1
            return

        sc = signal(u_text, compact=False)
        is_short_change = len(u_text) <= 24 and bool(_HEADLESS_CHANGE_RE.match(u_text)) and prev_safe is not None
        if sc < self.signal_threshold and not is_short_change:
            self._last_safe_by_room[room_key] = (node, u_text)
            return
        if self._is_duplicate(room_key, u_text):
            return

        ctx_prev: TurnNode | None = None
        if is_short_change and prev_safe is not None:
            p_node, p_txt = prev_safe
            if (p_node.turn_id != node.turn_id and p_node.branch_id == node.branch_id and p_node.room_id == node.room_id
                    and cloud_node_allowed(self.core, p_node)
                    and cloud_text_allowed(self.core, p_txt, shield=self.ledger.shield, cutoff_turn=node.turn_id, cutoff_seq=self.core._seq, branch_id=node.branch_id, present_set=set(p_node.visible_to))):
                ctx_prev = p_node

        self._last_safe_by_room[room_key] = (node, u_text)
        if (nq := _norm_quote(u_text)):
            self._seen_norm.setdefault(room_key, deque(maxlen=64)).append((node.turn_id, nq))
        q = self._queues.setdefault(room_key, [])
        q.append((node, u_text, ctx_prev, asst_qual))
        if len(q) >= self.batch_size or sum(_estimate_tokens(it[1]) + (_estimate_tokens(it[3]) if it[3] else 0) for it in q) >= self.max_input_tokens - 260:
            self._flush_room(room_key)

    def drain(self) -> None:
        if self.gateway is None:
            self._queues.clear()
            return
        for rk in list(self._queues.keys()):
            while self._queues.get(rk):
                before = len(self._queues[rk])
                self._flush_room(rk)
                if len(self._queues.get(rk, ())) >= before:
                    break

    def _flush_room(self, room_key: tuple[str, str]) -> None:
        branch_id, _ = room_key
        q = self._queues.get(room_key)
        if not q or self.gateway is None:
            return
        items = list(q)
        q.clear()

        latest_turn = max((t for t in self.core._turns if t > 0), default=0)
        latest_seq = self.core._seq
        wire_sources: list[dict[str, Any]] = []
        spec_map: dict[int, SourceSpec] = {}
        turn_to_id: dict[tuple[int, str, str], int] = {}
        used_tokens = 200
        sent_primary_turns: set[int] = set()
        requeue: list[tuple[TurnNode, str, TurnNode | None, str | None]] = []

        def _make_spec(sid: int, live: TurnNode, speaker: str, quote: str, is_context: bool, req: tuple[int, ...]) -> SourceSpec:
            return SourceSpec(
                id=sid, turn=live.turn_id, speaker=speaker, quote=quote, requires=req, node=live,
                branch_id=live.branch_id, room_id=live.room_id, visible_to=live.visible_to, time_iso=live.time_iso, is_context=is_context,
            )

        def _commit_source(live: TurnNode, speaker: str, quote: str, is_context: bool, requires: list[int] | None = None) -> int:
            nonlocal used_tokens
            k = (live.turn_id, speaker, quote)
            if k in turn_to_id:
                eid = turn_to_id[k]
                if not is_context and spec_map[eid].is_context:
                    for row in wire_sources:
                        if row["id"] == eid:
                            row.pop("context", None); row["requires"] = list(requires or []); break
                    old = spec_map[eid]
                    spec_map[eid] = _make_spec(eid, old.node, old.speaker, old.quote, False, tuple(requires or ()))
                return eid
            sid = len(wire_sources) + 1
            row: dict[str, Any] = {"id": sid, "turn": live.turn_id, "speaker": speaker, "quote": quote}
            row["context" if is_context else "requires"] = True if is_context else list(requires or [])
            wire_sources.append(row)
            spec_map[sid] = _make_spec(sid, live, speaker, quote, is_context, tuple(requires or ()))
            turn_to_id[k] = sid
            used_tokens += _estimate_tokens(quote) + 18
            return sid

        def _text_ok(text: str, vis: frozenset[str]) -> bool:
            return cloud_text_allowed(self.core, text, shield=self.ledger.shield, cutoff_turn=latest_turn, cutoff_seq=latest_seq, branch_id=branch_id, present_set=set(vis))

        for idx, item in enumerate(items):
            q_node, u_quote, prev_ctx, asst_qual = item
            live = self.core._turns.get(q_node.turn_id)
            if live is None or live is not q_node or live.branch_id != branch_id or not cloud_node_allowed(self.core, live, cutoff_seq=latest_seq) or not _text_ok(u_quote, live.visible_to):
                continue
            live_p: TurnNode | None = None
            p_quote = ""
            if prev_ctx is not None:
                cand_p = self.core._turns.get(prev_ctx.turn_id)
                if cand_p is not prev_ctx or not cloud_node_allowed(self.core, cand_p, cutoff_seq=latest_seq):
                    continue
                p_quote = (cand_p.ic_user_text if cand_p.has_ooc_mix else cand_p.user_active).strip()
                if not p_quote or not _text_ok(p_quote, cand_p.visible_to):
                    continue
                live_p = cand_p
            if asst_qual is not None and not _text_ok(asst_qual, live.visible_to):
                continue

            # Atomic group try-fit: primary + required context + assistant qualifier must fit together or requeue cleanly.
            group_rows = ([((live_p, "user", p_quote))] if live_p is not None else []) + [(live, "user", u_quote)] + ([(live, "assistant", asst_qual)] if asst_qual is not None else [])
            new_keys: set[tuple[int, str, str]] = set()
            group_cost = sum(
                (_estimate_tokens(gq) + 18) for gn, gsp, gq in group_rows
                if (gk := (gn.turn_id, gsp, gq)) not in turn_to_id and gk not in new_keys and not new_keys.add(gk)
            )
            if used_tokens + group_cost > self.max_input_tokens:
                if wire_sources:
                    requeue.extend(items[idx:]); break
                self.counts["oversize"] += 1
                continue

            req_ids = [_commit_source(live_p, "user", p_quote, True)] if live_p is not None else []
            if asst_qual is not None:
                uid = _commit_source(live, "user", u_quote, False, req_ids)
                req_ids.append(_commit_source(live, "assistant", asst_qual, True))
                wire_sources[uid - 1]["requires"] = list(req_ids)
                spec_map[uid] = _make_spec(uid, live, "user", u_quote, False, tuple(req_ids))
            else:
                _commit_source(live, "user", u_quote, False, req_ids)
            sent_primary_turns.add(live.turn_id)

        if requeue:
            self._queues[room_key] = requeue + self._queues.get(room_key, [])
        if not wire_sources or not sent_primary_turns:
            return
        payload = json.dumps({"sources": wire_sources}, ensure_ascii=False, separators=(",", ":"))
        if REDACTION_MASK in payload:
            return

        self._batch_seq += 1
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
        call_id = f"neko_pro_v31:write:{self._persona}:{branch_id}:t{min(sent_primary_turns)}_{max(sent_primary_turns)}:b{self._batch_seq}:{digest}"
        messages = [{"role": "system", "content": _WRITE_SYSTEM_PROMPT}, {"role": "user", "content": payload}]
        self.counts["requests"] += 1
        self.counts["sent_turns"] += len(sent_primary_turns)
        self._sent_unique_pos_turns.update(int(r["turn"]) for r in wire_sources if int(r["turn"]) > 0)
        self.counts["sent_unique_positive_turns"] = len(self._sent_unique_pos_turns)
        try:
            resp = self.gateway.chat(
                messages, phase="ingest", call_id=call_id, model=LOCKED_PRO_MODEL, max_tokens=self.max_tokens,
                json_mode=True, timeout=self.timeout_s, extra_options=dict(EXTRA_OPTIONS),
            )
            parsed = _parse_write_reply(resp)
            facts = parsed.get("facts")
            if not isinstance(facts, list):
                raise ValueError("missing facts list")
            self.counts["proposed_facts"] += len(facts)
            accepted, rejected = self.ledger.accept(facts, spec_map, branch_id=branch_id)
            self.counts["accepted_facts"] += len(accepted)
            self.counts["rejected_facts"] += rejected
            self.counts["accepted_batches"] += 1
        except Exception:
            self.counts["fallbacks"] += 1
