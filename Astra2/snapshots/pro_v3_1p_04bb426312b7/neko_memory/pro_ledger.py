"""External side-car structured ProLedger with Two-Tier Acceptance Gate and 3-way index."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import math
import re
import sys
from typing import Any, Iterable, Mapping

from .calendar_fsm import parse_iso_date
from .core import NekoMemoryCore, TurnNode
from .pro_visibility import REDACTION_MASK, PrivacyShield, cloud_node_allowed, cloud_text_allowed
from .sdk_bridge import RetrieveContext, sort_source_turns
from .text_utils import extract_char_grams, tokenize_words

VALID_ACTIONS = frozenset({"add", "correct", "cancel", "reschedule"})
VALID_MODALITIES = frozenset({"confirmed", "tentative", "reported", "inferred"})
ALLOWED_FACT_KEYS = frozenset({"sources", "subject", "event_key", "modality", "action"})
ROLE_SUBJECTS = frozenset({"user", "assistant", "用户", "角色"})

_HEARSAY_RE = re.compile(r"(?:听说|据说|听人说|传言|别人说|有人说|好像说|听别人说)")
_THIRD_PARTY_SAY_RE = re.compile(
    r"^(?:还说|说|对方说|人家说|[\u3400-\u9fff]{1,4}(?:发消息|发微信|打电话|来电|回信|回复)?说)"
)
_TENTATIVE_RE = re.compile(
    r"(?:我建议|建议|要不|不如|商量|考虑|打算|准备|想改|想约|可能|也许|大概|估计|还没定|未定|待定|"
    r"先别|再说|改下次|本来想|还没想好|不一定|看情况|尚未|要是.{1,20}才|如果.{1,20}才)"
)
_QUESTION_RE = re.compile(r"(?:[?？]|是不是|要不要|了吗|吗[。！？!?]?$|难道|有没有)")
_EXPLICIT_CONFIRM_RE = re.compile(
    r"(?:我确认|确认|确定|定在|定为|改为|改到|改至|改期|改用|不是.{1,16}而是|取消了|不办了|重来|改成|换成|说好了)"
)
_CANCEL_CUE_RE = re.compile(r"(?:取消|作废|停办|不办了?|不去了?|退掉|不算了)")
_RESCHEDULE_CUE_RE = re.compile(
    r"(?:改期|改时间|(?:改到|改至|改在|挪到|推迟到?|延后到?|延到|提前到|换到|移到)"
    r"(?:下|这|明|后|大后|周|星期|礼拜|今|晚|早|午|[\d一二两三四五六七八九十]+[月号日点周天]|[\u3400-\u9fff]{1,6}(?:点|室|厅|区|处|位|台|房|侧))|"
    r"改下周|改周[一二三四五六日天]|改明|改为|改用|改了(?:明早|今晚|明天|后天|下周|周[一二三四五六日天]|时间))"
)
_CORRECT_CUE_RE = re.compile(
    r"(?:更正|纠正|改用|改为|改成|换成|重来|记岔|看岔|记错|写错|说错|搞错|指错|看反|说夸张|"
    r"不是.{1,18}而是|不对.{0,24}(?:是|改|姓|叫)|其实.{0,12}(?:是|就)|别再叫)"
)
_PURE_DENIAL_RE = re.compile(r"(?:压根没|根本没|压根不是|根本不是|并没有)")
_DATE_ONLY_STRIP_RE = re.compile(
    r"(?:这个月|下个月|上个月|今天|明天|后天|昨天|上午|下午|晚上|早上|中午|凌晨|周末|礼拜|星期|周[一二三四五六日天]|"
    r"[\d一二两三四五六七八九十零〇]+[年月日号点分时半]|的|在|到|为|是)"
)
_PRIOR_QUERY_RE = re.compile(r"(?:原先|原来|最初|最早|之前怎么定|原定|本来定|一开始)")
_DIRECT_QUOTE_OTHER_RE = re.compile(
    r"(?:[\u3400-\u9fff]{1,4}(?:发消息|发微信|打电话|来电|回复)?说|她|他|对方)[^。！？\n]{0,8}[“\"「『]([^”\"」』]+)[”\"」』]"
)
_EFFECTIVE_ISO_RE = re.compile(r"(?:自|从)\s*(\d{4}-\d{1,2}-\d{1,2})\s*(?:起)?(?:生效|执行|实施|开始)")
_EFFECTIVE_REL_RE = re.compile(r"(?:自|从)?(明天|后天|大后天|今日|今天)(?:起)?(?:生效|执行|实施)")
_IMMEDIATE_RE = re.compile(r"(?:立即|立刻|马上|即刻)(?:执行|生效)")

_CN_NUM = {"零": "0", "〇": "0", "一": "1", "二": "2", "两": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9", "十": "10"}
_FUNC_CHARS = frozenset("的了是在有和跟与把被给让去来到就也都还要想说个这那吧吗呢呀啊着过之其")
_SEARCH_STOP = frozenset({
    "你们", "我们", "他们", "咱们", "自己", "之前", "以前", "之后", "以后", "怎么", "怎样", "如何",
    "知道", "记得", "什么", "哪里", "哪儿", "时候", "现在", "原来", "原先", "最初", "今天", "明天",
    "昨天", "最近", "那个", "这个", "这边", "那边", "这里", "那里", "一下", "一个", "一点", "一些",
    "觉得", "就是", "不是", "没有", "可以", "应该", "需要", "可能", "已经", "还是", "然后", "因为",
    "所以", "虽然", "但是", "不过", "如果", "开始", "一直", "真的", "东西", "地方", "事情", "问题",
    "朋友", "大家", "回来", "回去", "出来", "出去", "有没有", "是不是", "能不能", "会不会", "多少",
})


def _norm_nums(text: str) -> str:
    s = re.sub(r"\s+", "", text).lower()
    s = re.sub(r"二十([一二三四五六七八九])", lambda m: "2" + _CN_NUM[m.group(1)], s)
    s = re.sub(r"三十([一二三四五六七八九])", lambda m: "3" + _CN_NUM[m.group(1)], s)
    s = re.sub(r"十([一二三四五六七八九])", lambda m: "1" + _CN_NUM[m.group(1)], s)
    s = s.replace("二十", "20").replace("三十", "30")
    return "".join(_CN_NUM.get(ch, ch) for ch in s)


def modality_of(quote: str) -> str:
    """Classify domain-agnostic epistemic modality of an utterance."""
    if not (q := quote.strip()):
        return "tentative"
    clauses = [c.strip() for c in re.split(r"[，,。！？!?\n；;]+", q) if c.strip()]
    has_confirm = any(_EXPLICIT_CONFIRM_RE.search(c) and not _QUESTION_RE.search(c) and not _HEARSAY_RE.search(c) and not _TENTATIVE_RE.search(c) for c in clauses)
    if _HEARSAY_RE.search(q) and not has_confirm:
        return "reported"
    return "tentative" if (_TENTATIVE_RE.search(q) or _QUESTION_RE.search(q)) and not has_confirm else "confirmed"


def action_of(quote: str) -> str:
    """Classify domain-agnostic state-transition action of an utterance."""
    q = quote.strip()
    return "cancel" if _CANCEL_CUE_RE.search(q) else ("reschedule" if _RESCHEDULE_CUE_RE.search(q) else ("correct" if _CORRECT_CUE_RE.search(q) else "add"))


def _extract_effective_at(quote: str, turn_date_ymd: str) -> str | None:
    if _IMMEDIATE_RE.search(quote):
        return None
    if (m_iso := _EFFECTIVE_ISO_RE.search(quote)):
        y, mo, d = m_iso.group(1).split("-")
        return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"
    if (m_rel := _EFFECTIVE_REL_RE.search(quote)) and turn_date_ymd and (base := parse_iso_date(turn_date_ymd)) is not None:
        return (base + timedelta(days={"今天": 0, "今日": 0, "明天": 1, "后天": 2, "大后天": 3}[m_rel.group(1)])).isoformat()
    return None


@dataclass(frozen=True, slots=True)
class SourceSpec:
    id: int; turn: int; speaker: str; quote: str; requires: tuple[int, ...]; node: TurnNode
    branch_id: str; room_id: str; visible_to: frozenset[str]; time_iso: str; is_context: bool = False


@dataclass(frozen=True, slots=True)
class FactSource:
    turn_id: int; speaker: str; quote: str; time_iso: str; node: TurnNode


@dataclass(slots=True)
class LedgerFact:
    id: int; subject: str; event_key: str; speaker: str; modality: str; action: str
    source_turns: tuple[int, ...]; sources: tuple[FactSource, ...]; grounded_quote: str
    known_at: int; effective_at: str | None; supersedes: int | None
    branch_id: str; room_id: str; visible_to: frozenset[str]; strict_verified: bool; ingest_seq: int
    words: tuple[str, ...] = (); key_words: tuple[str, ...] = ()


def _content_chars(text: str) -> list[str]:
    return [ch for ch in _norm_nums(text) if (ch.isalnum() or "\u3400" <= ch <= "\u9fff") and ch not in _FUNC_CHARS]


def _loose_grounded(phrase: str, quotes_blob: str, *, min_ratio: float = 0.72, reject_unseen_word: bool = True) -> bool:
    """Allow natural Chinese summaries while rejecting fabricated ungrounded words or entities."""
    p_chars = _content_chars(phrase)
    q_norm = _norm_nums(quotes_blob)
    if not p_chars or not q_norm:
        return False
    if "".join(p_chars) in q_norm:
        return True
    if reject_unseen_word:
        for w in tokenize_words(_norm_nums(phrase)):
            if len(w) < 2 or w.startswith("num:") or w in _SEARCH_STOP:
                continue
            wc = [ch for ch in w if ch not in _FUNC_CHARS]
            if len(wc) >= 2 and not any(ch in q_norm for ch in wc):
                return False
    hits = sum(1 for ch in p_chars if ch in q_norm)
    if (hits / len(p_chars)) >= min_ratio and hits >= 1:
        return True
    p_bi = {g for g in extract_char_grams(_norm_nums(phrase))[0] if len(g) == 2}
    q_bi = set(extract_char_grams(q_norm)[0])
    return len(p_bi & q_bi) >= 2 and (hits / len(p_chars)) >= 0.65


def _subject_grounded(subject: str, quotes_blob: str) -> bool:
    return subject.lower() in ROLE_SUBJECTS or _loose_grounded(subject, quotes_blob, min_ratio=0.55)


def _is_bare_temporal(event_key: str) -> bool:
    return len(_content_chars(_DATE_ONLY_STRIP_RE.sub("", event_key))) < 2


def _impersonates_quoted_speaker(subject: str, event_key: str, anchor_quote: str) -> bool:
    if subject.lower() not in ROLE_SUBJECTS:
        return False
    quoted_spans = _DIRECT_QUOTE_OTHER_RE.findall(anchor_quote)
    if not quoted_spans:
        return False
    q_inside = " ".join(quoted_spans)
    if not any(p in q_inside for p in ("我", "咱", "本人")):
        return False
    outside = _DIRECT_QUOTE_OTHER_RE.sub(" ", anchor_quote)
    return _loose_grounded(event_key, q_inside, min_ratio=0.50, reject_unseen_word=False) and not _loose_grounded(
        event_key, outside, min_ratio=0.50, reject_unseen_word=False
    )


def _strict_closing_allowed(action: str, modality: str, subject: str, event_key: str, anchor_quote: str, quotes_blob: str) -> tuple[bool, bool]:
    """Strict Tier guard for closing/superseding actions. Returns (accept_fact, can_supersede_confirmed)."""
    if modality != "confirmed":
        return True, False
    if modality_of(anchor_quote) != "confirmed":
        return False, False
    if action == "correct" and _PURE_DENIAL_RE.search(quotes_blob) and not re.search(r"(?:而是|改为|改成|换成|其实是|实际是|实际在)", quotes_blob):
        return False, False
    if (action == "cancel" and not _CANCEL_CUE_RE.search(quotes_blob)) or (action == "reschedule" and not _RESCHEDULE_CUE_RE.search(quotes_blob)) or (action == "correct" and not (_CORRECT_CUE_RE.search(quotes_blob) or _RESCHEDULE_CUE_RE.search(quotes_blob))):
        return False, False
    if len(_content_chars(event_key)) < 2 or not _loose_grounded(event_key, quotes_blob, min_ratio=0.50) or not _subject_grounded(subject, quotes_blob):
        return False, False
    return True, True


class ProLedger:
    """External read-only-core structured ledger with Two-Tier acceptance and high-precision 3-way index."""

    def __init__(self, core: NekoMemoryCore, shield: PrivacyShield | None = None) -> None:
        self.core, self.shield = core, (shield if shield is not None else PrivacyShield())
        self._facts: dict[int, LedgerFact] = {}
        self._order: list[int] = []
        self._by_word: dict[str, int | list[int]] = {}
        self._by_turn: dict[int, int | list[int]] = {}
        self._undo: list[tuple[int, str, LedgerFact]] = []
        self._next_id, self._undo_seq, self._active_marks = 1, 0, 0

    def _compute_tokens(self, subject: str, event_key: str, quotes: Iterable[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        key_blob = f"{subject} {event_key}"
        words = tuple(sorted({sys.intern(w) for w in tokenize_words(" ".join([key_blob, *quotes])) if len(w) >= 2 and not w.startswith("num:") and w not in _SEARCH_STOP}))
        key_words = tuple(sorted({sys.intern(w) for w in tokenize_words(key_blob) if len(w) >= 2 and not w.startswith("num:")}))
        return words, key_words

    def _update_indexes(self, fact: LedgerFact, *, add: bool) -> None:
        fid = fact.id
        for table, keys in ((self._by_word, fact.words), (self._by_turn, fact.source_turns)):
            for k in keys:
                cur = table.get(k)
                if add:
                    if cur is None:
                        table[k] = fid
                    elif isinstance(cur, int) and cur != fid:
                        table[k] = [cur, fid]
                    elif isinstance(cur, list) and fid not in cur:
                        cur.append(fid)
                elif cur == fid:
                    table.pop(k, None)
                elif isinstance(cur, list) and fid in cur:
                    cur.remove(fid)
                    if not cur:
                        table.pop(k, None)
                    elif len(cur) == 1:
                        table[k] = cur[0]

    def _is_withdrawn_tid(self, tid: int) -> bool:
        live = self.core._turns.get(tid)
        return live is not None and (live.withdrawn or live.sensitivity == "WITHDRAWN")

    def _evict_fact(self, fid: int, *, record: bool = True) -> None:
        if (fact := self._facts.pop(fid, None)) is None:
            return
        if fid in self._order:
            self._order.remove(fid)
        self._update_indexes(fact, add=False)
        if record and self._active_marks > 0:
            self._undo_seq += 1
            self._undo.append((self._undo_seq, "del", fact))

    def _restore_fact(self, fact: LedgerFact) -> None:
        if fact.id not in self._facts and not any(self._is_withdrawn_tid(t) for t in fact.source_turns):
            self._facts[fact.id] = fact
            self._order.append(fact.id); self._order.sort()
            self._update_indexes(fact, add=True)

    def retract_turn(self, turn_id: int, *, permanent: bool = False) -> int:
        is_perm = permanent or self._is_withdrawn_tid(turn_id)
        val = self._by_turn.get(turn_id)
        fids = [val] if isinstance(val, int) else list(val or ())
        for fid in fids:
            self._evict_fact(fid, record=not is_perm)
        if is_perm and self._undo:
            self._undo = [u for u in self._undo if turn_id not in u[2].source_turns]
        return len(fids)

    def _node_intact(self, src: FactSource, fact: LedgerFact) -> bool:
        live = self.core._turns.get(src.turn_id)
        if (live is None or live is not src.node or live.withdrawn or live.sensitivity == "WITHDRAWN" or live.retconned_by is not None
                or "assistant" not in live.visible_to or live.branch_id != fact.branch_id or live.room_id != fact.room_id or not (fact.visible_to <= live.visible_to)):
            return False
        raw_body = (live.ic_user_text if live.has_ooc_mix else live.user_active) if src.speaker == "user" else (live.ic_asst_text if live.has_ooc_mix else live.assistant_text)
        return src.quote in raw_body

    @property
    def facts(self) -> list[LedgerFact]:
        """Pure read-only view of currently intact facts (never mutates _facts during iteration/reads)."""
        return [f for fid in self._order if (f := self._facts.get(fid)) is not None and all(self._node_intact(s, f) for s in f.sources)]

    def mark(self) -> tuple[int, int]:
        self._active_marks += 1
        return (self._undo_seq, self.shield.mark())

    def rewind(self, token: Any) -> None:
        if not isinstance(token, tuple) or len(token) != 2:
            return
        undo_mark, shield_mark = token
        if self._active_marks > 0:
            self._active_marks -= 1
        self.shield.rewind(shield_mark, self.core)
        while self._undo and self._undo[-1][0] > undo_mark:
            _, op, fact = self._undo.pop()
            if op == "add":
                self._evict_fact(fact.id, record=False)
            elif op == "del":
                self._restore_fact(fact)
        if self._active_marks == 0:
            self._undo.clear()

    @staticmethod
    def _canon_subj(s: str) -> str:
        low = s.strip().lower()
        return "user" if low in ("user", "用户") else ("assistant" if low in ("assistant", "角色") else _norm_nums(low))

    def _find_prior_confirmed(self, *, subject: str, event_key: str, known_at: int, branch_id: str, room_id: str, visible_to: frozenset[str]) -> int | None:
        subj_norm, ek_norm = self._canon_subj(subject), _norm_nums(event_key)
        ek_chars, ek_bi = set(_content_chars(event_key)), set(extract_char_grams(ek_norm)[0])
        superseded_ids = {f.supersedes for f in self._facts.values() if f.supersedes is not None}
        best_id, best_turn = None, -1
        for fid in reversed(self._order):
            prev = self._facts.get(fid)
            if (prev is None or prev.id in superseded_ids or prev.modality != "confirmed" or prev.known_at >= known_at
                    or prev.branch_id != branch_id or prev.room_id != room_id or not (visible_to & prev.visible_to)
                    or self._canon_subj(prev.subject) != subj_norm):
                continue
            prev_ek = _norm_nums(prev.event_key)
            if prev_ek == ek_norm:
                if prev.known_at > best_turn:
                    best_turn, best_id = prev.known_at, prev.id
                continue
            prev_chars, prev_bi = set(_content_chars(prev.event_key)), set(extract_char_grams(prev_ek)[0])
            char_ov = len(ek_chars & prev_chars) / max(1, min(len(ek_chars), len(prev_chars)))
            if ((len(ek_bi & prev_bi) >= 1 and char_ov >= 0.65) or char_ov >= 0.80) and prev.known_at > best_turn:
                best_turn, best_id = prev.known_at, prev.id
        return best_id

    def accept(self, proposals: Any, batch_sources: Mapping[int, SourceSpec], *, branch_id: str = "main", replay_mode: bool = False) -> tuple[list[LedgerFact], int]:
        if not isinstance(proposals, list):
            return [], 0
        accepted, rejected = [], 0
        for item in proposals[:24]:
            if (fact := self._accept_one(item, batch_sources, branch_id=branch_id, replay_mode=replay_mode)) is None:
                rejected += 1
            else:
                accepted.append(fact)
        return accepted, rejected

    def _accept_one(self, item: Any, batch_sources: Mapping[int, SourceSpec], *, branch_id: str, replay_mode: bool) -> LedgerFact | None:
        if not isinstance(item, dict) or not set(item.keys()).issubset(ALLOWED_FACT_KEYS):
            return None
        action, modality = str(item.get("action", "")).strip().lower(), str(item.get("modality", "")).strip().lower()
        subject, event_key, raw_sources = str(item.get("subject", "")).strip(), str(item.get("event_key", "")).strip(), item.get("sources")
        if (action not in VALID_ACTIONS or modality not in VALID_MODALITIES or not subject or len(subject) > 40
                or not event_key or len(event_key) > 64 or not isinstance(raw_sources, list) or not raw_sources):
            return None
        src_ids: list[int] = []
        for sid in raw_sources:
            if isinstance(sid, bool) or not isinstance(sid, int) or sid not in batch_sources:
                return None
            if sid not in src_ids:
                src_ids.append(sid)
        id_set, specs = set(src_ids), [batch_sources[sid] for sid in src_ids]
        if any(req_id not in id_set for sp in specs for req_id in sp.requires) or not (primaries := [sp for sp in specs if not sp.is_context]):
            return None
        anchor = primaries[-1]

        if not replay_mode:
            for sp in specs:
                live = self.core._turns.get(sp.turn)
                if (live is None or live is not sp.node or live.withdrawn or live.sensitivity == "WITHDRAWN"
                        or live.retconned_by is not None or live.branch_id != branch_id or live.branch_id != sp.branch_id
                        or live.room_id != sp.room_id or live.visible_to != sp.visible_to or "assistant" not in live.visible_to
                        or not cloud_node_allowed(self.core, live)):
                    return None
                raw_body = (live.ic_user_text if live.has_ooc_mix else live.user_active) if sp.speaker == "user" else (live.ic_asst_text if live.has_ooc_mix else live.assistant_text)
                if sp.quote not in raw_body:
                    return None

        rooms, branches = {sp.room_id for sp in specs}, {sp.branch_id for sp in specs}
        if len(rooms) != 1 or len(branches) != 1:
            return None
        room_id = sys.intern(next(iter(rooms)))
        vis = specs[0].visible_to if all(sp.visible_to == specs[0].visible_to for sp in specs[1:]) else frozenset.intersection(*(sp.visible_to for sp in specs))
        if "assistant" not in vis:
            return None

        quotes_blob = "\n".join(sp.quote for sp in specs)
        if REDACTION_MASK in subject or REDACTION_MASK in event_key or REDACTION_MASK in quotes_blob:
            return None
        if not replay_mode:
            max_t = max(sp.turn for sp in specs)
            for txt in (subject, event_key, quotes_blob):
                if not cloud_text_allowed(self.core, txt, shield=self.shield, cutoff_turn=max_t, cutoff_seq=self.core._seq, branch_id=branch_id, present_set=set(vis)):
                    return None

        if _is_bare_temporal(event_key) or _impersonates_quoted_speaker(subject, event_key, anchor.quote):
            return None
        if not _subject_grounded(subject, quotes_blob) or not _loose_grounded(event_key, quotes_blob, min_ratio=0.72):
            return None

        supersedes, strict_verified, eff_modality = None, False, modality
        known_at = max(sp.turn for sp in specs)
        if action in ("correct", "cancel", "reschedule"):
            ok_close, can_super = _strict_closing_allowed(action, modality, subject, event_key, anchor.quote, quotes_blob)
            if not ok_close:
                return None
            if can_super:
                strict_verified = True
                supersedes = self._find_prior_confirmed(subject=subject, event_key=event_key, known_at=known_at, branch_id=branch_id, room_id=room_id, visible_to=vis)
        else:
            anchor_clean = anchor.quote.strip()
            if eff_modality == "confirmed":
                inferred = modality_of(anchor_clean)
                has_3p = bool(_THIRD_PARTY_SAY_RE.search(anchor_clean) or re.search(r"(?:^|[，,。\n])(?:[\u3400-\u9fff]{1,4}(?:发消息|发微信|打电话|来电|回信|回复)说|(?:她|他|对方|人家)说)", anchor_clean))
                if (inferred == "reported" or has_3p) and not _EXPLICIT_CONFIRM_RE.search(anchor_clean):
                    return None
                if inferred == "tentative":
                    eff_modality = "tentative"

        turns_tuple = tuple(sort_source_turns([sp.turn for sp in specs]))
        existing_ids = self._by_turn.get(turns_tuple[0])
        if existing_ids is not None:
            chk = (existing_ids,) if isinstance(existing_ids, int) else existing_ids
            if any((pf := self._facts.get(fid)) is not None and pf.subject == subject and pf.event_key == event_key and pf.source_turns == turns_tuple and pf.action == action for fid in chk):
                return None

        ordered_specs = [anchor] + [sp for sp in specs if sp is not anchor]
        def _src_of(sp: SourceSpec) -> FactSource:
            rb = ((sp.node.ic_user_text if sp.node.has_ooc_mix else sp.node.user_active) if sp.speaker == "user" else (sp.node.ic_asst_text if sp.node.has_ooc_mix else sp.node.assistant_text)) if sp.node is not None else ""
            return FactSource(sp.turn, sys.intern(sp.speaker), rb if sp.quote == rb else sp.quote, sp.node.time_iso if sp.node is not None and sp.time_iso == sp.node.time_iso else sp.time_iso, sp.node)
        fact_sources = tuple(_src_of(sp) for sp in ordered_specs)
        effective_at = _extract_effective_at(quotes_blob, anchor.node.date_ymd if anchor.node else anchor.time_iso[:10])
        words, key_words = self._compute_tokens(subject, event_key, (sp.quote for sp in ordered_specs))
        fact = LedgerFact(
            self._next_id, sys.intern(subject), event_key, fact_sources[0].speaker, sys.intern(eff_modality), sys.intern(action),
            turns_tuple, fact_sources, fact_sources[0].quote, known_at, effective_at, supersedes, sys.intern(branch_id), room_id, vis,
            strict_verified, self.core._seq, words, key_words,
        )
        self._next_id += 1; self._facts[fact.id] = fact; self._order.append(fact.id); self._update_indexes(fact, add=True)
        if self._active_marks > 0:
            self._undo_seq += 1
            self._undo.append((self._undo_seq, "add", fact))
        return fact

    def eligible(self, fact: LedgerFact, ctx: RetrieveContext, *, cutoff_seq: int | None = None, node_cache: dict[int, bool] | None = None) -> bool:
        """Pure read-only eligibility check (never mutates _facts)."""
        if fact.id not in self._facts or fact.known_at > ctx.cutoff_turn:
            return False
        if fact.branch_id != ctx.branchId or fact.room_id != ctx.roomId or not (set(ctx.present) <= fact.visible_to):
            return False
        return all(self._node_intact(src, fact) and cloud_node_allowed(self.core, src.node, ctx, cutoff_seq=cutoff_seq, node_cache=node_cache) for src in fact.sources)

    def _effective_active(self, fact: LedgerFact, ctx: RetrieveContext) -> bool:
        return fact.effective_at is None or not ctx.time[:10] or fact.effective_at <= ctx.time[:10]

    def _core_df(self, token: str) -> int:
        post = self.core._word_index._postings.get(token)
        return len(post[0]) if post else 0

    def search(self, ctx: RetrieveContext, *, query_view: str | None = "", reranked_turns: Iterable[int] = (), limit: int = 8) -> list[LedgerFact]:
        """High-precision 3-way search (core-IDF lexical words + distinctive bigrams + source-turn bridge)."""
        if not self._facts or query_view is None:
            return []
        q_str = ctx.question if query_view == "" else query_view
        if REDACTION_MASK in q_str:
            q_clean = q_str.replace(REDACTION_MASK, " ")
            if len([w for w in tokenize_words(q_clean) if len(w) >= 2 and not w.startswith("num:") and w not in _SEARCH_STOP]) < 2:
                return []
        else:
            q_clean = q_str

        n_docs = max(20, len(self.core._turns))
        df_cap, log_n = max(14, n_docs // 55), math.log(n_docs + 2.0)
        q_words = {w for w in tokenize_words(q_clean) if len(w) >= 2 and not w.startswith("num:") and w not in _SEARCH_STOP and self._core_df(w) <= df_cap}
        q_bi = {bg for w in q_words for bg in extract_char_grams(w)[0] if len(bg) == 2 and bg not in _SEARCH_STOP and not all(c in _FUNC_CHARS for c in bg)}
        rr_turns, cand_ids = set(reranked_turns), set()
        for table, keys in ((self._by_word, q_words), (self._by_turn, rr_turns)):
            for k in keys:
                if (val := table.get(k)) is not None:
                    cand_ids.add(val) if isinstance(val, int) else cand_ids.update(val)
        if not cand_ids:
            return []

        scored: list[tuple[float, int, LedgerFact]] = []
        small_hist, present_set = (len(self.core._turns) < 40), set(ctx.present)
        for fid in cand_ids:
            fact = self._facts.get(fid)
            if (fact is None or fact.known_at > ctx.cutoff_turn or fact.branch_id != ctx.branchId
                    or fact.room_id != ctx.roomId or not (present_set <= fact.visible_to) or not self._effective_active(fact, ctx)):
                continue
            w_hits, key_set = q_words.intersection(fact.words), set(fact.key_words)
            w_score = sum((1.5 if w in key_set else 1.0) * (math.log((n_docs + 1.0) / (min(self._core_df(w), n_docs // 4 if small_hist else self._core_df(w)) + 1.0)) / log_n) for w in w_hits)
            turn_hit, key_hit = bool(rr_turns and rr_turns.intersection(fact.source_turns)), bool(w_hits & key_set)
            ok = (w_score >= 0.55 or (key_hit and len(w_hits) >= 1)) if small_hist else (
                (len(w_hits) >= 2 and w_score >= 1.38) or (key_hit and w_score >= 1.28) or (turn_hit and len(w_hits) >= 1 and w_score >= 0.92)
            )
            if ok:
                b_hits = q_bi.intersection(extract_char_grams(f"{fact.subject} {fact.event_key}")[0]) if q_bi else ()
                scored.append((w_score + 0.28 * len(b_hits) + (0.9 if turn_hit else 0.0) + (0.20 if fact.modality == "confirmed" else 0.0), fact.known_at, fact))
        if not scored:
            return []
        scored.sort(key=lambda item: (-item[0], -item[1]))
        cseq, elig_cache = self.core._authorization_cutoff_seq(ctx.cutoff_turn), {}
        verified = [(sc, ka, f) for sc, ka, f in scored[: max(16, limit * 2)] if self.eligible(f, ctx, cutoff_seq=cseq, node_cache=elig_cache)]
        if not verified:
            return []
        asks_prior, verified_ids = bool(_PRIOR_QUERY_RE.search(q_clean)), {f.id for _, _, f in verified}
        active_superseded = {
            f.supersedes for f in self._facts.values()
            if f.supersedes in verified_ids and f.modality == "confirmed" and f.strict_verified and self._effective_active(f, ctx) and self.eligible(f, ctx, cutoff_seq=cseq, node_cache=elig_cache)
        }
        ranked = [(sc + 2.0, -ka, f) if (f.id in active_superseded and asks_prior) else (sc, ka, f) for sc, ka, f in verified if f.id not in active_superseded or asks_prior]
        ranked.sort(key=lambda item: (-item[0], -item[1]))
        return [f for _, _, f in ranked[:limit]]

    def superseded_sources(self, active_facts: Iterable[LedgerFact], ctx: RetrieveContext) -> list[FactSource]:
        if _PRIOR_QUERY_RE.search(ctx.question):
            return []
        out, seen = [], set()
        for f in active_facts:
            if f.supersedes is None or not f.strict_verified or not self._effective_active(f, ctx):
                continue
            if (old := self._facts.get(f.supersedes)) is not None:
                for src in old.sources:
                    if src.turn_id not in seen:
                        seen.add(src.turn_id); out.append(src)
        return out
