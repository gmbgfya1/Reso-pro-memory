"""Zero-leakage privacy boundary, cross-room/branch/audience gate, and O(|text|) wire redaction for Pro v3."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any

from .core import NekoMemoryCore, TurnNode, _PRIV_BOILERPLATE_SKIP, detect_explicit_public_cue
from .sdk_bridge import RetrieveContext
from .text_utils import _GENERIC_NUM_UNIT_FP_RE, _WITHDRAWN_COMMON_SKIP, detect_secrecy_cue, scrub_text_by_fp_owners, tokenize_words

REDACTION_MASK = "[已脱敏]"
_EMPTY_POST: tuple[tuple[Any, ...], ...] = ((),)
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?])|\n+")
_DIGIT_RUN_RE = re.compile(r"\d{4,}")
_CN_DIGIT_RUN_RE = re.compile(r"[零〇一二三四五六七八九]{4,}")
_CN_DIGIT_MAP = str.maketrans("0123456789", "零一二三四五六七八九")
_EXPLICIT_SECRECY_NODE_RE = re.compile(
    r"(?:私密[:：]|替我保密|绝对保密|不要外传|别外传|绝不外传|千万别外传|不要告诉(?:别人|旁人)|别告诉(?:别人|旁人)|只告诉你|只在你我之间)"
)
_LABEL_SECRET_RE = re.compile(
    r"(?:代号|暗语|暗号|暗名|暗记|口令|密码|密语|编号|签码|外号|改用|叫作|叫做|实名|真名)"
    r"(?:是|为|叫|[:：])?\s*([\u3400-\u9fffA-Za-z0-9]{2,14})"
)
_SHIELD_STOP = frozenset({
    "只告诉你", "替我保密", "不要外传", "别外传", "别告诉别人", "千万不要", "不要告诉", "告诉旁人",
    "私密", "公开", "通知", "保密", "私人", "临时", "这段", "这条", "单独", "收好", "知道",
    "已经", "改用", "改为", "改成", "现在", "确定", "原先", "原来", "之前", "上次", "以后",
    "今天", "明天", "昨天", "上午", "下午", "晚上", "时候", "东西", "地方", "事情", "安排",
    "用户", "角色", "我们", "你们", "他们", "自己", "什么", "怎么", "怎样", "哪里", "多少",
    "是不是", "有没有", "可以", "不能", "不要", "没有", "不是", "就是", "还是", "或者",
})
_QUESTION_FRAME_STOP = frozenset({
    "那个", "这个", "那句", "这句", "那条", "这条", "件事", "东西", "事情", "怎么", "怎样", "如何",
    "什么", "哪个", "哪里", "几号", "几点", "多少", "原先", "原来", "现在", "目前", "最新", "以后",
    "之前", "上次", "安排", "处理", "情况", "究竟", "到底", "还是", "照做", "相反", "一样", "不同",
    "是不是", "有没有", "能不能", "会不会", "可以", "不能", "应该", "让我", "告诉", "记得", "知道",
    "编号", "代号", "暗语", "暗号", "签码", "放一边", "先放", "一边", "指的", "说的",
    "各自", "分别", "各怎么", "怎么改", "怎么定", "有什么", "是否", "吗", "呢", "啊",
})


def _salted_hash(salt: bytes, token: str) -> bytes:
    return hashlib.sha256(salt + token.encode("utf-8")).digest()[:12]


def _nfkc_with_map(text: str) -> tuple[str, list[int]]:
    out_chars, idx_map = [], []
    for i, ch in enumerate(text):
        for nc in unicodedata.normalize("NFKC", ch):
            out_chars.append(nc)
            idx_map.append(i)
    return "".join(out_chars), idx_map


def _extract_secret_terms(raw_text: str, core: NekoMemoryCore, *, include_words: bool) -> dict[str, bool]:
    norm = unicodedata.normalize("NFKC", raw_text)
    terms: dict[str, bool] = {}
    for m in _LABEL_SECRET_RE.finditer(norm):
        cand = m.group(1).strip()
        if len(cand) >= 2 and cand not in _SHIELD_STOP:
            terms[cand] = True
    for m in _DIGIT_RUN_RE.finditer(re.sub(r"[\s,，·-]+", "", norm)):
        d = m.group(0)
        terms[d] = terms[d.translate(_CN_DIGIT_MAP)] = True
    if include_words:
        for w in tokenize_words(norm):
            if len(w) >= 2 and not w.startswith("num:") and w not in _SHIELD_STOP and not core._is_common_public_term(w, min_df=4):
                terms.setdefault(w, False)
    return terms


class PrivacyShield:
    """O(|text|) side-car redactor; withdrawn turns never store plaintext (reuses core salted fingerprints)."""

    def __init__(self) -> None:
        self._term_owners: dict[str, list[tuple[int, int, str, str | None, bool]]] = {}
        self._explicit_codes: set[str] = set()
        self._wd_code_hashes: dict[bytes, list[tuple[int, int]]] = {}
        self._history: list[tuple[int, str, Any, Any]] = []
        self._hist_seq = self._active_marks = 0

    def _purge_turn_terms(self, turn_id: int) -> None:
        """Irreversibly erase all plaintext terms for a withdrawn turn from active tables and mark history."""
        for term in list(self._term_owners):
            kept = [e for e in self._term_owners[term] if e[0] != turn_id]
            if kept: self._term_owners[term] = kept
            else: self._term_owners.pop(term, None); self._explicit_codes.discard(term)
        if self._history:
            self._history = [h for h in self._history if not (h[1] in ("add_term", "del_term") and h[3][0] == turn_id)]

    def on_ingest(self, core: NekoMemoryCore, node: TurnNode, raw_turn: dict[str, Any]) -> None:
        raw_user, raw_asst = str(raw_turn.get("user", "")), str(raw_turn.get("assistant", ""))
        blob = f"{raw_user}\n{raw_asst}".strip()
        if node.withdrawn or node.sensitivity == "WITHDRAWN":
            self._purge_turn_terms(node.turn_id)
            if blob:
                norm = unicodedata.normalize("NFKC", blob)
                for m in _DIGIT_RUN_RE.finditer(re.sub(r"[\s,，·-]+", "", norm)):
                    d = m.group(0)
                    for tok in (d, d.translate(_CN_DIGIT_MAP)):
                        h, entry = _salted_hash(core._wd_salt, tok), (node.turn_id, node.ingest_seq)
                        self._wd_code_hashes.setdefault(h, []).append(entry)
                        if self._active_marks > 0 and node.turn_id <= 0:
                            self._hist_seq += 1; self._history.append((self._hist_seq, "add_wd", h, entry))
            return
        if not blob: return
        non_asst, foreign_branch, has_explicit = ("assistant" not in node.visible_to), (node.branch_id != "main"), bool(_EXPLICIT_SECRECY_NODE_RE.search(blob))
        if not (non_asst or node.sensitivity in ("SENSITIVE_PRIVATE", "OOC_ONLY") or node.channel == "ooc" or detect_secrecy_cue(raw_user, raw_asst) or has_explicit):
            return
        inc_words = non_asst or foreign_branch or node.sensitivity == "OOC_ONLY" or has_explicit
        for term, is_code in _extract_secret_terms(blob, core, include_words=inc_words).items():
            entry = (node.turn_id, node.ingest_seq, node.branch_id, node.privacy_group_id, is_code)
            self._term_owners.setdefault(term, []).append(entry)
            if is_code: self._explicit_codes.add(term)
            if self._active_marks > 0:
                self._hist_seq += 1; self._history.append((self._hist_seq, "add_term", term, entry))

    def mark(self) -> int:
        self._active_marks += 1; return self._hist_seq

    def rewind(self, token: int, core: NekoMemoryCore | None = None) -> None:
        if self._active_marks > 0: self._active_marks -= 1
        while self._history and self._history[-1][0] > token:
            _, op, key, entry = self._history.pop()
            if op == "add_term" and (owners := self._term_owners.get(key)) and entry in owners:
                owners.remove(entry)
                if not owners: self._term_owners.pop(key, None); self._explicit_codes.discard(key)
            elif op == "del_term":
                live = core._turns.get(entry[0]) if core is not None else None
                if live is None or (not live.withdrawn and live.sensitivity != "WITHDRAWN"):
                    self._term_owners.setdefault(key, []).append(entry)
                    if entry[4]: self._explicit_codes.add(key)
            elif op == "add_wd" and (owners := self._wd_code_hashes.get(key)) and entry in owners:
                owners.remove(entry)
                if not owners: self._wd_code_hashes.pop(key, None)
        if self._active_marks == 0: self._history.clear()

    def match_wd_codes(self, core: NekoMemoryCore, norm_text: str, *, cutoff_turn: int, cutoff_seq: int) -> list[tuple[str, bool]]:
        if not self._wd_code_hashes or not norm_text: return []
        hits, seen = [], set()
        for rx in (_DIGIT_RUN_RE, _CN_DIGIT_RUN_RE):
            for m in rx.finditer(norm_text):
                if (tok := m.group(0)) in seen: continue
                owners = self._wd_code_hashes.get(_salted_hash(core._wd_salt, tok))
                if owners and any(seq <= cutoff_seq and (tid <= 0 or tid <= cutoff_turn) for tid, seq in owners):
                    seen.add(tok); hits.append((tok, True))
        return hits

    def _is_term_active(
        self, core: NekoMemoryCore, term: str, *, cutoff_turn: int, cutoff_seq: int, branch_id: str,
        present_set: set[str], priv_counter: list[int] | None = None, priv_cache: dict[str, Any] | None = None,
    ) -> tuple[bool, bool]:
        if not (owners := self._term_owners.get(term)): return False, False
        active = host_unauth = any_code = False
        for tid, seq, obranch, gid, is_code in owners:
            if seq > cutoff_seq or (tid > 0 and tid > cutoff_turn): continue
            if gid and (grp := core._fetch_priv_group(gid, priv_counter=priv_counter, priv_cache=priv_cache)) is not None and grp.is_public_at(cutoff_seq): continue
            active, any_code = True, (any_code or is_code)
            tn = core._turns.get(tid)
            if tn is None or tn.withdrawn or "assistant" not in tn.visible_to or obranch != branch_id or not (present_set <= tn.visible_to):
                host_unauth = True
        return (False, False) if (active and not any_code and core._is_common_public_term(term, min_df=4)) else (active, host_unauth)

    def match_terms(
        self, core: NekoMemoryCore, norm_text: str, *, cutoff_turn: int, cutoff_seq: int, branch_id: str,
        present_set: set[str], priv_counter: list[int] | None = None, priv_cache: dict[str, Any] | None = None,
    ) -> list[tuple[str, bool]]:
        if not self._term_owners or not norm_text: return []
        cands = ([t for t in self._term_owners if t in norm_text] if len(self._term_owners) <= 128
                 else list(dict.fromkeys([c for c in self._explicit_codes if c in norm_text] + [w for w in tokenize_words(norm_text) if w in self._term_owners])))
        hits = [(term, unauth) for term in cands for act, unauth in (self._is_term_active(core, term, cutoff_turn=cutoff_turn, cutoff_seq=cutoff_seq, branch_id=branch_id, present_set=present_set, priv_counter=priv_counter, priv_cache=priv_cache),) if act]
        hits.sort(key=lambda kv: -len(kv[0]))
        return hits

def _fallback_secret_terms(core: NekoMemoryCore, norm_text: str, *, cutoff_turn: int, cutoff_seq: int, branch_id: str, present_set: set[str]) -> list[tuple[str, bool]]:
    pairs: dict[str, bool] = {}
    for grp in core._privacy_groups.values():
        if grp.created_seq > cutoff_seq or grp.is_public_at(cutoff_seq): continue
        unauth = (grp.branch_id != branch_id) or not (present_set <= grp.visible_to)
        for tid in grp.source_turns:
            tn = core._turns.get(tid)
            if tn is None or (tn.turn_id > 0 and tn.turn_id > cutoff_turn): continue
            u, blob = (unauth or ("assistant" not in tn.visible_to) or tn.withdrawn), f"{tn.user_active}\n{tn.assistant_text}"
            inc_w = ("assistant" not in tn.visible_to) or (tn.branch_id != branch_id) or bool(_EXPLICIT_SECRECY_NODE_RE.search(blob))
            for term, is_code in _extract_secret_terms(blob, core, include_words=inc_w).items():
                if term in norm_text and (is_code or not core._is_common_public_term(term, min_df=4)):
                    pairs[term] = pairs.get(term, False) or u
    return sorted(pairs.items(), key=lambda kv: -len(kv[0]))

def _replace_terms_nfkc(text: str, norm: str, idx_map: list[int], terms_with_flag: list[tuple[str, bool]]) -> tuple[str, bool, bool]:
    if not text or not terms_with_flag: return text, False, False
    spans = []
    for term, is_unauth in terms_with_flag:
        start, tlen = 0, len(term)
        while (pos := norm.find(term, start)) >= 0:
            spans.append((idx_map[pos], idx_map[pos + tlen - 1] + 1, is_unauth)); start = pos + tlen
    if not spans: return text, False, False
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    merged: list[tuple[int, int]] = []
    any_unauth = False
    for s, e, u in spans:
        any_unauth = any_unauth or u
        if merged and s <= merged[-1][1]: merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else: merged.append((s, e))
    parts, cursor = [], 0
    for s, e in merged:
        parts.extend((text[cursor:s], REDACTION_MASK)); cursor = e
    parts.append(text[cursor:])
    return "".join(parts), True, any_unauth


def _fast_turn_cloud_safe(core: NekoMemoryCore, node: TurnNode, *, present_set: set[str], cutoff_seq: int, priv_counter: list[int] | None, priv_cache: dict[str, Any] | None) -> bool:
    u_txt, a_txt = (node.ic_user_text if node.has_ooc_mix else node.user_active), (node.ic_asst_text if node.has_ooc_mix else node.assistant_text)
    node_text = f"{u_txt}\n{a_txt}".strip()
    if not node_text or (core._withdrawn_fp_owners and core.contains_withdrawn_terms(node_text, cutoff_turn=node.turn_id, distinctive_only=True)): return False
    if core._priv_by_kw and node.terms and not detect_explicit_public_cue(u_txt, a_txt):
        matched = [(gid, cnt) for gid, cnt in core._find_priv_candidates_by_kws(set(node.terms), max_per_kw=6, max_groups=4) if cnt >= 2]
        if matched:
            uninformed, postings = (present_set - node.visible_to), core._word_index._postings
            for gid, _ in matched:
                grp = core._fetch_priv_group(gid, priv_counter=priv_counter, priv_cache=priv_cache)
                if grp is None or grp.branch_id != node.branch_id or grp.is_public_at(cutoff_seq) or (node.ingest_seq < grp.created_seq and abs(node.turn_id - grp.guard_turn_id) > 2): continue
                cand_kws, need, hits = (grp.topic_kws if grp.topic_kws else grp.keywords), (2 if (uninformed or (present_set & grp.excluded_members)) else 3), 0
                for kw in cand_kws:
                    if (len(kw) >= 2 and kw in node_text and kw not in _PRIV_BOILERPLATE_SKIP and kw not in _WITHDRAWN_COMMON_SKIP
                            and not _GENERIC_NUM_UNIT_FP_RE.fullmatch(kw) and len((postings.get(kw) or _EMPTY_POST)[0]) < 4):
                        hits += 1
                        if hits >= need: return False
    return True


def cloud_node_allowed(
    core: NekoMemoryCore, node: TurnNode | None, ctx: RetrieveContext | None = None, *,
    cutoff_seq: int | None = None, present_set: set[str] | None = None, room_id: str | None = None, branch_id: str | None = None,
    priv_counter: list[int] | None = None, priv_cache: dict[str, Any] | None = None, node_cache: dict[int, bool] | None = None,
) -> bool:
    """Hard node-level zero-leakage gate for write and retrieve cloud egress."""
    if node is None:
        return False
    if node_cache is not None and (cached := node_cache.get(node.turn_id)) is not None:
        return cached
    if (node.withdrawn or node.ephemeral or node.turn_id <= 0 or node.retconned_by is not None
            or node.is_withdrawn_ack_of is not None or "assistant" not in node.visible_to
            or node.channel == "ooc" or node.sensitivity in ("WITHDRAWN", "OOC_ONLY", "SENSITIVE_PRIVATE")
            or _EXPLICIT_SECRECY_NODE_RE.search(f"{node.user_active}\n{node.assistant_text}")):
        if node_cache is not None:
            node_cache[node.turn_id] = False
        return False
    eff_branch = ctx.branchId if ctx is not None else (branch_id if branch_id is not None else node.branch_id)
    eff_room = ctx.roomId if ctx is not None else (room_id if room_id is not None else node.room_id)
    eff_present = set(ctx.present) if ctx is not None else (set(present_set) if present_set is not None else set(node.visible_to))
    eff_seq = cutoff_seq if cutoff_seq is not None else (core._authorization_cutoff_seq(ctx.cutoff_turn) if ctx is not None else core._seq)
    if (ctx is not None and node.turn_id > ctx.cutoff_turn) or node.branch_id != eff_branch or node.room_id != eff_room or not (eff_present <= node.visible_to):
        ok = False
    else:
        aud_ok, _ = core._is_node_audience_allowed(node, present_set=eff_present, query_channel="ic", cutoff_seq=eff_seq, priv_counter=priv_counter, priv_cache=priv_cache)
        ok = bool(aud_ok and _fast_turn_cloud_safe(core, node, present_set=eff_present, cutoff_seq=eff_seq, priv_counter=priv_counter, priv_cache=priv_cache))
    if node_cache is not None:
        node_cache[node.turn_id] = ok
    return ok


def scrub_text_for_cloud(
    core: NekoMemoryCore, text: str, *, cutoff_turn: int, cutoff_seq: int, branch_id: str, present_set: set[str],
    shield: PrivacyShield | None = None, priv_counter: list[int] | None = None, priv_cache: dict[str, Any] | None = None,
    scrub_cache: dict[str, tuple[str, bool, bool]] | None = None,
) -> tuple[str, bool, bool]:
    if not text:
        return "", False, False
    if scrub_cache is not None and (cached := scrub_cache.get(text)) is not None:
        return cached
    norm, idx_map = _nfkc_with_map(text)
    terms = (
        shield.match_terms(core, norm, cutoff_turn=cutoff_turn, cutoff_seq=cutoff_seq, branch_id=branch_id, present_set=present_set, priv_counter=priv_counter, priv_cache=priv_cache)
        if shield is not None else _fallback_secret_terms(core, norm, cutoff_turn=cutoff_turn, cutoff_seq=cutoff_seq, branch_id=branch_id, present_set=present_set)
    )
    if shield is not None and (wd_codes := shield.match_wd_codes(core, norm, cutoff_turn=cutoff_turn, cutoff_seq=cutoff_seq)):
        terms = sorted([*terms, *wd_codes], key=lambda kv: -len(kv[0]))
    cur, hit_shield, unauth_shield = _replace_terms_nfkc(text, norm, idx_map, terms)
    hit_wd = False
    if core._withdrawn_fp_owners and cur:
        cur, hit_wd = scrub_text_by_fp_owners(
            cur, core._withdrawn_fp_owners, lambda tid: core._is_wd_tid_active(tid, cutoff_turn),
            core._wd_salt, skip_token_fn=lambda tok: core._is_common_public_term(tok, min_df=6),
        )
    res = (cur, (hit_shield or hit_wd), (unauth_shield or hit_wd))
    if scrub_cache is not None:
        scrub_cache[text] = res
    return res


def cloud_text_allowed(
    core: NekoMemoryCore, text: str, ctx: RetrieveContext | None = None, *, shield: PrivacyShield | None = None,
    cutoff_turn: int | None = None, cutoff_seq: int | None = None, branch_id: str = "main", present_set: set[str] | None = None,
) -> bool:
    if not text or REDACTION_MASK in text:
        return False
    ct = ctx.cutoff_turn if ctx is not None else (cutoff_turn if cutoff_turn is not None else 10**9)
    cs = cutoff_seq if cutoff_seq is not None else (core._authorization_cutoff_seq(ctx.cutoff_turn) if ctx is not None else core._seq)
    br = ctx.branchId if ctx is not None else branch_id
    pr = set(ctx.present) if ctx is not None else (set(present_set) if present_set is not None else {"user", "assistant"})
    return not scrub_text_for_cloud(core, text, cutoff_turn=ct, cutoff_seq=cs, branch_id=br, present_set=pr, shield=shield)[1]


def prepare_cloud_question(
    core: NekoMemoryCore, ctx: RetrieveContext, *, shield: PrivacyShield | None = None,
    cutoff_seq: int | None = None, priv_counter: list[int] | None = None, priv_cache: dict[str, Any] | None = None,
) -> tuple[str, bool, bool]:
    if _EXPLICIT_SECRECY_NODE_RE.search(ctx.question) or detect_secrecy_cue(ctx.question, ""):
        return REDACTION_MASK, True, False
    cs = cutoff_seq if cutoff_seq is not None else core._authorization_cutoff_seq(ctx.cutoff_turn)
    safe_q, hit, _ = scrub_text_for_cloud(
        core, ctx.question[:240], cutoff_turn=ctx.cutoff_turn, cutoff_seq=cs, branch_id=ctx.branchId,
        present_set=set(ctx.present), shield=shield, priv_counter=priv_counter, priv_cache=priv_cache,
    )
    if not hit:
        return safe_q, False, True
    substantive = {w for w in tokenize_words(safe_q.replace(REDACTION_MASK, " ")) if len(w) >= 2 and not w.startswith("num:") and w not in _QUESTION_FRAME_STOP}
    return safe_q, True, (len(substantive) >= 2)


def clean_candidate_views(
    core: NekoMemoryCore, text: str, *, ctx: RetrieveContext, shield: PrivacyShield | None = None,
    cutoff_seq: int | None = None, priv_counter: list[int] | None = None, priv_cache: dict[str, Any] | None = None,
    scrub_cache: dict[str, tuple[str, bool, bool]] | None = None,
) -> tuple[str, str, bool]:
    """Produce (wire_text, host_text, was_redacted) with zero leak and zero [已脱敏] in host_text."""
    cs = cutoff_seq if cutoff_seq is not None else core._authorization_cutoff_seq(ctx.cutoff_turn)
    present = set(ctx.present)
    wire, hit, unauth = scrub_text_for_cloud(core, text, cutoff_turn=ctx.cutoff_turn, cutoff_seq=cs, branch_id=ctx.branchId, present_set=present, shield=shield, priv_counter=priv_counter, priv_cache=priv_cache, scrub_cache=scrub_cache)
    if not hit or not unauth:
        return wire, text, hit
    kept_lines = []
    for line in text.split("\n"):
        if not line.strip():
            continue
        m_pre = re.match(r"^((?:\[[^\]]+\]\s*)?(?:用户|角色)：)(.*)$", line)
        prefix, body = (m_pre.group(1), m_pre.group(2)) if m_pre else ("", line)
        clean_sents = [
            s for part in _SENT_SPLIT_RE.split(body) if (s := part.strip())
            and not all(scrub_text_for_cloud(core, s, cutoff_turn=ctx.cutoff_turn, cutoff_seq=cs, branch_id=ctx.branchId, present_set=present, shield=shield, priv_counter=priv_counter, priv_cache=priv_cache, scrub_cache=scrub_cache)[1:])
        ]
        if clean_sents:
            kept_lines.append(prefix + "".join(clean_sents))
    return wire, "\n".join(kept_lines).strip(), True
