"""NekoMemoryCore: Unified offline 5-channel sublinear memory engine shared by Eco & Pro.

Implements all core guarantees from ARCHITECTURE_SKETCH.md:
- Synchronous write-through on ingest() (zero async delay; Recent3Sentinel ready immediately).
- 5 sublinear retrieval channels:
    1) Word-BMW inverted index (jieba BM25+ with df/N > 0.25 skip & M_post=256 cap)
    2) Char 2-gram + rare single-char + canonical numeric/code inverted index (M_post=192 cap)
    3) Static INT8 Bi-Encoder + Streaming IVF-32 (one query encoding, bounded source-vector scans)
    4) Unbounded quoteId bidirectional graph + O(log d) skip-list + bounded quoted_by fan-in
    5) Day & time-cluster O(1) index (solves 70-turn same-day spam)
- Deterministic 6-state Schedule & Commitment FSM (causal_key ordering, lunar + Gregorian).
- Full withdrawn double-masking (user + assistant), pre_edit_revisions side table,
  semantic privacy/cover-story/release/OOC layering, and targeted topic refusal suppression.
- Exact byte-level mark() / rewind() rollback across ALL indexes with zero residue.
"""

from __future__ import annotations

from array import array
import bisect
from dataclasses import dataclass, field
import math
import re
import time
from typing import Any

import numpy as np

from .calendar_fsm import (
    ScheduleCommitmentRecord,
    ScheduleFSM,
    _extract_topic_keywords,
    extract_resolved_dates,
    format_historical_calendar_stamp,
    parse_iso_date,
    parse_iso_datetime,
)
from .contract_guard import filter_and_pack_entries
from .excerpts import admit_overflow, archive_cap, fit_excerpts, history_cost, plan_episode
from .dense_encoder import DenseQueryScan, SharedOnnxEncoder, StreamingIVF32, verify_model_manifest
from .quote_graph import QuoteGraph
from .sdk_bridge import ArchiveEntry, RetrieveContext, RetrieveResult, causal_key, sort_source_turns
from .text_utils import (
    STOPWORDS,
    count_fp_owner_matches,
    detect_aggregate_query,
    detect_contextual_told_confirm,
    detect_current_state_query,
    detect_explicit_public_cue,
    detect_pre_edit_query,
    detect_query_channel,
    detect_query_target_dates,
    detect_refusal_suppression,
    detect_release_cue,
    detect_retcon_cue,
    detect_secrecy_cue,
    detect_true_global_aggregate,
    detect_turn_channel,
    detect_unrelated_chitchat_cue,
    extract_authorized_and_excluded_members,
    extract_char_grams,
    extract_cover_story,
    extract_cover_story_with_secret_split,
    extract_member_grant_details,
    extract_named_share_recipients,
    extract_numeric_tokens,
    extract_ooc_behavior_boundary,
    extract_withdrawn_fingerprints,
    is_pronoun_or_filler_only,
    sanitize_post_withdrawn_turn,
    scrub_text_by_fingerprints,
    scrub_text_by_fp_owners,
    split_ic_ooc_text,
    tokenize_words,
)

_DEFAULT_AUDIENCE = frozenset(("user", "assistant"))

# Generic secrecy/conversational boilerplate excluded from privacy keyword & cloud-scrubbing indexes
# so ordinary public queries never collide with unrelated private groups.
_PRIV_BOILERPLATE_SKIP: frozenset[str] = STOPWORDS | frozenset({
    "保密", "秘密", "私下", "私密", "外传", "守口", "露馅", "说破", "瞒着", "知情", "可见",
    "公开", "事项", "安排", "计划", "约定", "通知", "例会", "会议", "开会", "公事", "全员",
    "全体", "今天", "明天", "昨天", "上午", "下午", "晚上", "早上", "中午", "几点", "随后",
    "别人", "其他人", "旁人", "外人", "千万", "一定", "不要", "不能", "不想", "先别", "别跟",
    "别让", "别提", "别说", "别讲", "只告诉", "仅告诉", "只让", "仅限", "收到", "明白", "放心",
    "好的", "记下", "记住", "没事", "了解", "一下", "一点", "刚才", "之前", "那回", "那次",
    "那个", "这个", "怎么", "什么", "真的", "不是", "可以", "没有", "知道", "记得", "感觉",
    "觉得", "时候", "问题", "东西", "地方", "事情", "大家", "我们", "你们", "他们", "自己",
    "说话", "消息", "告诉", "问问", "请问", "件事", "这事", "那事", "对外", "一律", "别外",
    "只跟", "仅跟", "不要说", "别告诉", "别传", "传出去", "其他人", "所有人",
    "一个人", "一人", "听到", "听见", "听到了", "听见了", "已经", "刚才", "刚刚", "我会", "请保密",
    "统一", "口径", "说法", "商定", "实情", "背后", "实话", "真相", "隐情", "内情", "问起", "就说",
})
_PRIV_NUM_TURN_RE = re.compile(r"^第?\d+[轮条次个天号]?$")
# An audience-specific disclosure does not grant public access.
_EXPLICIT_PUBLIC_RELEASE_RE = re.compile(
    r"(?:官宣|公开了|(?:已|已经|现已|正式|全面|对外)公开|(?:向|对)(?:大家|全体|全员|所有人|群里)公开|"
    r"大家都知道了|全员都知道|(?:告诉|告知)(?:大家|全体|全员|所有人)|跟(?:大家|全体|全员|所有人)说了|摊牌了|光明正大宣布)"
)
_NEW_SECRET_SPLIT_RE = re.compile(r"(?:^另外[，,\s]?|另外一件事|还有一件事|换个事|另一个秘密|再说个别的)")
_SECRECY_PROBE_RE = re.compile(r"(?:偷偷|悄悄|保密|秘密|隐瞒|瞒着|守口|私下说|刚才.*说.*啥)")
_SECRECY_WRAPPER_CLAUSE_RE = re.compile(
    r"^(?:请?保密|千万别.{0,10}|先?别跟.{0,10}(?:说|讲|提)|别告诉.{0,10}|不要告诉.{0,10}|"
    r"不能让.{0,10}知道|不想让.{0,10}知道|别让.{0,10}知道|私下跟你说|跟你说个(?:事|正事)|"
    r"替我(?:严格)?保密|守口如瓶|对外一律守口|帮.{0,4}瞒着?|其他人都不知道|别外传|别传出去)$"
)


@dataclass(slots=True)
class MemberGrant:
    seq: int
    turn_id: int
    member: str
    action: str  # "allow" | "deny"
    scope: str = "full"  # "full" | "partial"
    allowed_terms: frozenset[str] = field(default_factory=frozenset)
    denied_terms: frozenset[str] = field(default_factory=frozenset)
    granted_excerpt: str = ""


@dataclass(slots=True)
class TurnNode:
    turn_id: int
    ingest_seq: int
    time_iso: str
    date_ymd: str
    epoch_ts: float
    room_id: str
    branch_id: str
    visible_to: frozenset[str]
    user_active: str
    assistant_text: str
    withdrawn: bool
    revisions: tuple[str, ...]
    quote_target: int | None
    channel: str  # "ic" | "ooc"
    sensitivity: str  # "PUBLIC_AFFAIR" | "SENSITIVE_PRIVATE" | "OOC_ONLY" | "RELEASED_PUBLIC" | "WITHDRAWN"
    ephemeral: bool
    doc_len: int
    # The inverted index already stores lookup tables. Keep the per-turn copy
    # compact and build a set only for the small pool examined by a query.
    unique_terms: tuple[str, ...]
    vec_i8: np.ndarray | None = None
    privacy_group_id: str | None = None
    is_withdrawn_ack_of: int | None = None
    retconned_by: int | None = None
    ic_user_text: str = ""
    ic_asst_text: str = ""
    has_ooc_mix: bool = False
    ooc_behavior_boundary: str | None = None

    @property
    def terms(self) -> frozenset[str]:
        return frozenset(self.unique_terms)


@dataclass(slots=True)
class _EcoTurnNode(TurnNode):
    layout_lengths: tuple[int, int, int] = (0, 0, -1)


@dataclass(slots=True)
class PrivacyGroup:
    group_id: str
    branch_id: str
    room_id: str
    guard_turn_id: int
    source_turns: list[int]
    visible_to: frozenset[str]
    keywords: set[str]
    excluded_members: set[str] = field(default_factory=set)
    base_visible_to: frozenset[str] = field(default_factory=frozenset)
    member_grants: list[MemberGrant] = field(default_factory=list)
    topic_kws: set[str] = field(default_factory=set)
    has_explicit_secrecy_guard: bool = True
    cover_story: str | None = None
    cover_turns: list[int] = field(default_factory=list)
    cover_items: list[tuple[int, str]] = field(default_factory=list)
    released_at_seq: int | None = None
    release_turns: list[int] = field(default_factory=list)
    created_seq: int = 0
    last_turn_id: int = 0
    last_epoch_ts: float = 0.0

    def is_public_at(self, cutoff_seq: int) -> bool:
        return self.released_at_seq is not None and self.released_at_seq <= cutoff_seq

    @staticmethod
    def _expand_member(member: str, alias_map: dict[str, set[str]] | None) -> set[str]:
        if alias_map and member in alias_map:
            return {member} | alias_map[member]
        return {member}

    def member_access_at(
        self,
        member: str,
        cutoff_seq: int,
        alias_map: dict[str, set[str]] | None = None,
    ) -> tuple[str, MemberGrant | None]:
        """Return ('full'|'partial'|'deny', active_grant) bound strictly to member, matter, field, and cutoff_seq."""
        if self.is_public_at(cutoff_seq):
            return "full", None
        m_keys = self._expand_member(member, alias_map)
        base = self.base_visible_to if self.base_visible_to else self.visible_to
        access = "full" if bool(m_keys & base) else "deny"
        active_grant: MemberGrant | None = None
        for g in self.member_grants:
            if g.seq > cutoff_seq:
                break
            g_keys = self._expand_member(g.member, alias_map)
            if not (m_keys & g_keys):
                continue
            if g.action == "deny":
                access = "deny"
                active_grant = None
            elif g.scope == "full":
                access = "full"
                active_grant = g
            else:
                if access == "full" and active_grant is None:
                    # Original base participant keeps full access
                    continue
                if access == "partial" and active_grant is not None:
                    merged_allow = active_grant.allowed_terms | g.allowed_terms
                    merged_deny = (active_grant.denied_terms - g.allowed_terms) | g.denied_terms
                    merged_exc = (
                        f"{active_grant.granted_excerpt}；{g.granted_excerpt}"
                        if (active_grant.granted_excerpt and g.granted_excerpt and g.granted_excerpt not in active_grant.granted_excerpt)
                        else (g.granted_excerpt or active_grant.granted_excerpt)
                    )
                    active_grant = MemberGrant(
                        seq=g.seq,
                        turn_id=g.turn_id,
                        member=g.member,
                        action="allow",
                        scope="partial",
                        allowed_terms=merged_allow,
                        denied_terms=merged_deny,
                        granted_excerpt=merged_exc,
                    )
                else:
                    access = "partial"
                    active_grant = g
        return access, active_grant

    def present_access_at(
        self,
        present_set: set[str],
        cutoff_seq: int,
        alias_map: dict[str, set[str]] | None = None,
    ) -> tuple[str, list[MemberGrant]]:
        """Evaluate collective access for ALL members in present_set (strictest member wins)."""
        if self.is_public_at(cutoff_seq):
            return "full", []
        partials: list[MemberGrant] = []
        for m in present_set:
            acc, g = self.member_access_at(m, cutoff_seq, alias_map)
            if acc == "deny":
                return "deny", []
            if acc == "partial" and g is not None:
                partials.append(g)
        if partials:
            return "partial", partials
        return "full", []

    def is_member_authorized(
        self,
        member: str,
        cutoff_seq: int,
        alias_map: dict[str, set[str]] | None = None,
    ) -> bool:
        acc, _ = self.member_access_at(member, cutoff_seq, alias_map)
        return acc != "deny"

    def uninformed_at(
        self,
        present_set: set[str],
        cutoff_seq: int,
        alias_map: dict[str, set[str]] | None = None,
    ) -> set[str]:
        if self.is_public_at(cutoff_seq):
            return set()
        return {m for m in present_set if self.member_access_at(m, cutoff_seq, alias_map)[0] == "deny"}


@dataclass(slots=True)
class DayCluster:
    date_ymd: str
    start_ts: float
    end_ts: float
    turn_ids: list[int] = field(default_factory=list)


class _WordBMWIndex:
    """Compact array('i')/array('H') Block-Max WAND inverted index with mark-scoped exact rewind."""

    BLOCK_SIZE = 64

    def __init__(self) -> None:
        # term -> (array('i') of turn_ids, array('H') of tfs)
        self._postings: dict[str, tuple[array, array, str]] = {}
        # term -> array('H') of max_tf per block of BLOCK_SIZE entries
        self._block_max_tf: dict[str, array] = {}
        self._doc_count: int = 0
        self._total_doc_len: int = 0
        self._undo: list[tuple[int, int, list[str]]] = []  # (ingest_seq, doc_len, added_terms)

    def unique_terms(self, terms: list[str]) -> tuple[str, ...]:
        # Reuse spellings held by this instance's index. A temporary spelling
        # is released with its posting on rewind.
        return tuple(posting[2] if (posting := self._postings.get(word)) else word
                     for word in dict.fromkeys(terms))

    def add_doc(self, turn_id: int, ingest_seq: int, terms: list[str], *, record_undo: bool = False) -> None:
        tf_map: dict[str, int] = {}
        for t in terms:
            tf_map[t] = tf_map.get(t, 0) + 1
        doc_len = max(1, len(terms))
        self._doc_count += 1
        self._total_doc_len += doc_len
        added: list[str] | None = [] if record_undo else None
        for term, tf in tf_map.items():
            tf_c = 65535 if tf > 65535 else tf
            pair = self._postings.get(term)
            if pair is None:
                tids_arr = array("i")
                tfs_arr = array("H")
                self._postings[term] = (tids_arr, tfs_arr, term)
                self._block_max_tf[term] = array("H")
            else:
                tids_arr, tfs_arr, _ = pair
            idx = len(tids_arr)
            tids_arr.append(turn_id)
            tfs_arr.append(tf_c)
            bidx = idx // self.BLOCK_SIZE
            bmax = self._block_max_tf[term]
            if bidx >= len(bmax):
                bmax.append(tf_c)
            elif tf_c > bmax[bidx]:
                bmax[bidx] = tf_c
            if added is not None:
                added.append(term)
        if added is not None:
            self._undo.append((ingest_seq, doc_len, added))

    def rewind_to_seq(self, seq: int) -> None:
        while self._undo and self._undo[-1][0] > seq:
            _, doc_len, added = self._undo.pop()
            self._doc_count = max(0, self._doc_count - 1)
            self._total_doc_len = max(0, self._total_doc_len - doc_len)
            for term in added:
                pair = self._postings.get(term)
                if pair is None:
                    continue
                tids_arr, tfs_arr, _ = pair
                if not tids_arr:
                    continue
                tids_arr.pop()
                tfs_arr.pop()
                if not tids_arr:
                    self._postings.pop(term, None)
                    self._block_max_tf.pop(term, None)
                else:
                    bmax = self._block_max_tf[term]
                    needed_blocks = (len(tids_arr) + self.BLOCK_SIZE - 1) // self.BLOCK_SIZE
                    while len(bmax) > needed_blocks:
                        bmax.pop()
                    if bmax:
                        start = (needed_blocks - 1) * self.BLOCK_SIZE
                        bmax[-1] = max(tfs_arr[start:])

    def search(
        self,
        query_terms: list[str],
        *,
        doc_lens: dict[int, int],
        is_allowed: Any,
        max_postings_per_term: int = 256,
        max_unique_visited: int = 180,
        top_k: int = 32,
        stratified: bool = True,
    ) -> tuple[list[tuple[int, float]], int, dict[int, int]]:
        """BM25+ with DF > 0.25 skip, block-max priority scan, and strict honest read counting."""
        n_docs = max(1, self._doc_count)
        avg_dl = self._total_doc_len / n_docs if self._doc_count > 0 else 12.0
        uniq_q = list(dict.fromkeys(query_terms))
        if not uniq_q:
            return [], 0, {}

        term_infos: list[tuple[float, str, array, array]] = []
        for t in uniq_q:
            pair = self._postings.get(t)
            if pair is None:
                continue
            tids_arr, tfs_arr, _ = pair
            df = len(tids_arr)
            is_num_or_code = t.startswith("num:") or t.startswith("code:")
            df_ratio = df / n_docs
            if n_docs >= 40 and df_ratio > (0.35 if is_num_or_code else 0.25):
                continue
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            if is_num_or_code:
                idf *= 1.45
            term_infos.append((idf, t, tids_arr, tfs_arr))

        term_infos.sort(key=lambda x: -x[0])
        term_infos = term_infos[:12]

        scores: dict[int, float] = {}
        matched_terms: dict[int, int] = {}
        visited_unique: set[int] = set()
        raw_postings_read = 0
        total_post_budget = max_unique_visited
        k1 = 1.2
        b = 0.5
        delta = 0.5
        per_term_post_cap = min(max_postings_per_term, max(24, total_post_budget // max(1, min(len(term_infos), 4))))

        for idf, term, tids_arr, tfs_arr in term_infos:
            if raw_postings_read >= total_post_budget:
                break
            bmax = self._block_max_tf[term]
            n_blocks = len(bmax)
            post_budget = min(per_term_post_cap, total_post_budget - raw_postings_read)
            n_items = len(tids_arr)
            if stratified and n_items > post_budget and n_blocks >= 2:
                # Stratified long-range coverage within the exact same posting budget:
                # allocate half to highest-TF / newest blocks and half uniformly strided across older history!
                recent_b = post_budget // 2
                old_b = post_budget - recent_b
                positions: list[int] = []
                # 1. Recent & high-TF priority tail
                block_order = sorted(range(n_blocks), key=lambda bi: (-bmax[bi], -bi))
                seen_pos: set[int] = set()
                for bi in block_order:
                    if len(positions) >= recent_b:
                        break
                    start = bi * self.BLOCK_SIZE
                    end = min(n_items, start + self.BLOCK_SIZE)
                    for pos in range(end - 1, start - 1, -1):
                        if len(positions) >= recent_b:
                            break
                        positions.append(pos)
                        seen_pos.add(pos)
                # 2. Uniformly strided pass over remaining postings so early/mid 7k-turn entities stay reachable
                if old_b > 0:
                    step = max(1, n_items // max(1, old_b))
                    for pos in range(n_items - 1, -1, -step):
                        if len(positions) >= post_budget:
                            break
                        if pos not in seen_pos:
                            positions.append(pos)
                            seen_pos.add(pos)
                for pos in positions:
                    if raw_postings_read >= total_post_budget:
                        break
                    tid = tids_arr[pos]
                    tf = tfs_arr[pos]
                    raw_postings_read += 1
                    if tid not in visited_unique:
                        if not is_allowed(tid):
                            continue
                        visited_unique.add(tid)
                    dl = doc_lens.get(tid, 12)
                    norm_tf = (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))) + delta
                    scores[tid] = scores.get(tid, 0.0) + idf * norm_tf
                    matched_terms[tid] = matched_terms.get(tid, 0) + 1
                continue

            block_order = sorted(range(n_blocks), key=lambda bi: (-bmax[bi], -bi))
            for bi in block_order:
                if post_budget <= 0 or raw_postings_read >= total_post_budget:
                    break
                start = bi * self.BLOCK_SIZE
                end = min(n_items, start + self.BLOCK_SIZE)
                for pos in range(end - 1, start - 1, -1):
                    if post_budget <= 0 or raw_postings_read >= total_post_budget:
                        break
                    tid = tids_arr[pos]
                    tf = tfs_arr[pos]
                    post_budget -= 1
                    raw_postings_read += 1
                    if tid not in visited_unique:
                        if not is_allowed(tid):
                            continue
                        visited_unique.add(tid)
                    dl = doc_lens.get(tid, 12)
                    norm_tf = (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (dl / max(1.0, avg_dl)))) + delta
                    scores[tid] = scores.get(tid, 0.0) + idf * norm_tf
                    matched_terms[tid] = matched_terms.get(tid, 0) + 1

        ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        return ranked, raw_postings_read, matched_terms


class _CharNgramIndex:
    """Compact array('i') char 2-gram + rare single CJK char inverted index with mark-scoped exact rewind."""

    def __init__(self) -> None:
        self._bg_post: dict[str, array] = {}
        self._uni_post: dict[str, array] = {}
        self._doc_count: int = 0
        self._undo: list[tuple[int, list[str], list[str]]] = []

    def add_doc(
        self,
        turn_id: int,
        ingest_seq: int,
        bigrams: list[str],
        unigrams: list[str],
        *,
        record_undo: bool = False,
    ) -> None:
        self._doc_count += 1
        u_bg = list(dict.fromkeys(bigrams))
        u_uni = list(dict.fromkeys(unigrams))
        for bg in u_bg:
            pl = self._bg_post.get(bg)
            if pl is None:
                pl = array("i")
                self._bg_post[bg] = pl
            pl.append(turn_id)
        for ch in u_uni:
            pl = self._uni_post.get(ch)
            if pl is None:
                pl = array("i")
                self._uni_post[ch] = pl
            pl.append(turn_id)
        if record_undo:
            self._undo.append((ingest_seq, u_bg, u_uni))

    def rewind_to_seq(self, seq: int) -> None:
        while self._undo and self._undo[-1][0] > seq:
            _, u_bg, u_uni = self._undo.pop()
            self._doc_count = max(0, self._doc_count - 1)
            for bg in u_bg:
                pl = self._bg_post.get(bg)
                if pl:
                    pl.pop()
                    if not pl:
                        self._bg_post.pop(bg, None)
            for ch in u_uni:
                pl = self._uni_post.get(ch)
                if pl:
                    pl.pop()
                    if not pl:
                        self._uni_post.pop(ch, None)

    def search(
        self,
        bigrams: list[str],
        unigrams: list[str],
        *,
        is_allowed: Any,
        max_postings_per_gram: int = 192,
        max_unique_visited: int = 160,
        top_k: int = 32,
    ) -> tuple[list[tuple[int, float]], int]:
        n_docs = max(1, self._doc_count)
        gram_cands: list[tuple[float, array]] = []

        for bg in dict.fromkeys(bigrams):
            pl = self._bg_post.get(bg)
            if not pl:
                continue
            df = len(pl)
            if n_docs >= 40 and (df / n_docs) > 0.15:
                continue
            idf = math.log((n_docs + 1.0) / (df + 0.5)) + 0.5
            gram_cands.append((idf * 1.2, pl))

        rare_cap = max(16, int(0.08 * n_docs))
        for ch in dict.fromkeys(unigrams):
            pl = self._uni_post.get(ch)
            if not pl:
                continue
            df = len(pl)
            if df > rare_cap:
                continue
            idf = math.log((n_docs + 1.0) / (df + 0.5)) + 0.3
            gram_cands.append((idf * 0.85, pl))

        gram_cands.sort(key=lambda x: -x[0])
        gram_cands = gram_cands[:16]

        scores: dict[int, float] = {}
        visited_unique: set[int] = set()
        raw_postings_read = 0
        total_post_budget = max_unique_visited
        per_gram_post_cap = min(max_postings_per_gram, max(16, total_post_budget // max(1, min(len(gram_cands), 8))))
        for weight, pl in gram_cands:
            if raw_postings_read >= total_post_budget:
                break
            gram_budget = min(per_gram_post_cap, total_post_budget - raw_postings_read)
            start_idx = max(0, len(pl) - gram_budget)
            for pos in range(len(pl) - 1, start_idx - 1, -1):
                tid = pl[pos]
                raw_postings_read += 1
                if tid not in visited_unique:
                    if not is_allowed(tid):
                        continue
                    visited_unique.add(tid)
                scores[tid] = scores.get(tid, 0.0) + weight

        ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        return ranked, raw_postings_read


class _DayClusterIndex:
    """True O(1)/O(log N) date bucket + session cluster index with honest pre-sample read accounting."""

    CLUSTER_GAP_SECONDS = 1200.0  # 20 minutes

    def __init__(self) -> None:
        self._by_date: dict[str, list[DayCluster]] = {}
        self._by_date_pos: dict[str, array] = {}
        self._by_date_ephem: dict[str, array] = {}
        self._undo: list[tuple[int, str, bool, float, int]] = []  # (seq, date_ymd, created_new, prev_end_ts, turn_id)

    def add_turn(
        self,
        turn_id: int,
        ingest_seq: int,
        date_ymd: str,
        epoch_ts: float,
        *,
        record_undo: bool = False,
    ) -> None:
        clusters = self._by_date.setdefault(date_ymd, [])
        if not clusters or (epoch_ts - clusters[-1].end_ts) > self.CLUSTER_GAP_SECONDS:
            clusters.append(DayCluster(date_ymd=date_ymd, start_ts=epoch_ts, end_ts=epoch_ts, turn_ids=[turn_id]))
            if record_undo:
                self._undo.append((ingest_seq, date_ymd, True, epoch_ts, turn_id))
        else:
            prev_end = clusters[-1].end_ts
            clusters[-1].turn_ids.append(turn_id)
            clusters[-1].end_ts = max(prev_end, epoch_ts)
            if record_undo:
                self._undo.append((ingest_seq, date_ymd, False, prev_end, turn_id))
        if turn_id > 0:
            pl = self._by_date_pos.get(date_ymd)
            if pl is None:
                pl = array("i")
                self._by_date_pos[date_ymd] = pl
            pl.append(turn_id)
        else:
            el = self._by_date_ephem.get(date_ymd)
            if el is None:
                el = array("i")
                self._by_date_ephem[date_ymd] = el
            el.append(turn_id)

    def rewind_to_seq(self, seq: int) -> None:
        while self._undo and self._undo[-1][0] > seq:
            _, date_ymd, created_new, prev_end, turn_id = self._undo.pop()
            clusters = self._by_date.get(date_ymd)
            if clusters:
                if created_new:
                    clusters.pop()
                    if not clusters:
                        self._by_date.pop(date_ymd, None)
                else:
                    clusters[-1].turn_ids.pop()
                    clusters[-1].end_ts = prev_end
            if turn_id > 0:
                plist = self._by_date_pos.get(date_ymd)
                if plist:
                    plist.pop()
                    if not plist:
                        self._by_date_pos.pop(date_ymd, None)
            else:
                elist = self._by_date_ephem.get(date_ymd)
                if elist:
                    elist.pop()
                    if not elist:
                        self._by_date_ephem.pop(date_ymd, None)

    def get_date_turns(
        self,
        date_ymd: str,
        *,
        cutoff_turn: int,
        committed_ephemeral: set[int],
        max_turns: int = 64,
    ) -> tuple[list[int], int]:
        """Direct O(1)/O(log N) slice from date array without ever copying full day turns.

        Returns (sampled_turn_ids, total_reads) where total_reads counts EVERY turn ID and
        binary-search probe touched before AND during sampling.
        """
        if max_turns <= 0:
            return [], 0
        pos_list = self._by_date_pos.get(date_ymd)
        ephem_list = self._by_date_ephem.get(date_ymd)
        if not pos_list and not ephem_list:
            return [], 0

        sampled: list[int] = []
        reads = 0

        if pos_list:
            n_pos = len(pos_list)
            # Fast O(1) causal check on tail element (1 read); binary search only if cutoff < tail
            reads += 1
            if pos_list[-1] <= cutoff_turn:
                end = n_pos
            else:
                end = bisect.bisect_right(pos_list, cutoff_turn)
                reads += max(1, int(math.ceil(math.log2(max(n_pos, 2)))))
            if end > 0:
                if end <= max_turns:
                    # Slice directly without touching beyond `end`
                    sampled.extend(pos_list[:end])
                    reads += end
                else:
                    # Direct O(1)-indexed uniform stride across full day (morning, noon, afternoon & evening!)
                    if max_turns == 1:
                        sampled.append(pos_list[end - 1])
                        reads += 1
                    else:
                        step = (end - 1) / float(max_turns - 1)
                        prev_i = -1
                        for k in range(max_turns):
                            idx_i = int(round(k * step))
                            if idx_i != prev_i and idx_i < end:
                                sampled.append(pos_list[idx_i])
                                reads += 1
                                prev_i = idx_i

        if ephem_list and len(sampled) < max_turns:
            rem = max_turns - len(sampled)
            start_e = max(0, len(ephem_list) - rem)
            for idx in range(len(ephem_list) - 1, start_e - 1, -1):
                etid = ephem_list[idx]
                reads += 1
                if etid in committed_ephemeral:
                    sampled.append(etid)

        return sampled, reads


class NekoMemoryCore:
    """Unified offline memory core shared by NekoEcoPlugin and NekoProPlugin."""

    def __init__(self, config: dict[str, Any] | None = None, *, eco_long_history: bool = False) -> None:
        self.eco_long_history = eco_long_history
        self.config: dict[str, Any] = dict(config) if config else {}
        self.enable_dense: bool = bool(self.config.get("enable_dense", True))
        self.models_dir = self.config.get("models_dir")
        self.intra_threads: int = int(self.config.get("intra_threads", 4))
        self.emit_threshold: float = float(self.config.get("emit_threshold", 0.46))
        self.max_archive_entries: int = int(self.config.get("max_archive_entries", 6))
        self.max_archive_bytes: int = int(self.config.get("max_archive_bytes", 2950))
        self.fsm_state_mode: str = str(self.config.get("fsm_state_mode", "strict_topic"))
        self.smart_bundle: bool = bool(self.config.get("smart_bundle", True))
        self.stratified_bmw: bool = bool(self.config.get("stratified_bmw", True))
        self.query_max_eps: int = int(self.config.get("query_max_eps", 5))
        self.ivf_nprobe: int = int(self.config.get("ivf_nprobe", 6))
        self.ivf_max_scan: int = int(self.config.get("ivf_max_scan", 1280))

        self._encoder: SharedOnnxEncoder | None = None
        self.dense_status: str = "disabled"
        if self.enable_dense:
            require_dense = bool(self.config.get("require_dense", False))
            manifest = verify_model_manifest(self.models_dir, allow_pending=not require_dense)
            if str(manifest.get("status", "ready")).strip().lower() == "pending_handover":
                self._encoder = None
                self.dense_status = "pending_handover"
            else:
                self._encoder = SharedOnnxEncoder.get(self.models_dir, intra_threads=self.intra_threads)
                self.dense_status = "ready"

        # Core ledgers & indexes (strictly isolated per plugin instance!)
        self._seq: int = 0
        self._turns: dict[int, TurnNode] = {}
        self._turn_order: list[int] = []
        self._history_turn_ids: list[int] = []  # Chronological base turns, excluding probe overlays.
        self._doc_lens: dict[int, int] = {}
        self._committed_ephemeral: set[int] = set()
        self._revised_turns: list[int] = []  # Side table of turns with pre-edit revisions
        self._withdrawn_boundaries: dict[int, list[int]] = {}  # wd_turn_id -> [wd_turn_id, optional ack_turn_id]
        self._withdrawn_order: list[int] = []  # chronological append order of withdrawn turn_ids
        self._ooc_boundary_turns: list[int] = []  # turns carrying desensitized OOC behavioral boundaries
        self._withdrawal_epoch: int = 0  # monotonic counter bumped on every live withdrawal
        self._last_turn_by_room: dict[tuple[str, str], int] = {}  # (branch, room) -> last turn_id

        # Privacy / secrecy / cover-story ledger + active-only sublinear inverted & fingerprint indexes
        self._privacy_groups: dict[str, PrivacyGroup] = {}
        self._priv_by_kw: dict[str, list[str]] = {}  # keyword -> list[active unreleased group_id]
        self._priv_group_kws: dict[str, list[str]] = {}  # gid -> indexed keywords (for O(k) eviction on release)
        self._excl_member_counts: dict[str, int] = {}  # member -> count of PrivacyGroups excluding them
        self._member_aliases: dict[str, set[str]] = {}  # domain-agnostic member ID <-> in-chat name/alias graph
        self._name_aliases: dict[str, set[str]] = {}  # explicit self-intro name <-> alias components
        self._mid_speaker_counts: dict[str, dict[str, int]] = {}  # 3p member_id -> {solo_speaker: count}
        self._sp_mids: dict[str, set[str]] = {}  # solo_speaker -> set of distinct 3p member_ids
        self._active_priv_by_room: dict[tuple[str, str], str] = {}
        self._released_priv_by_branch: dict[str, list[tuple[int, str]]] = {}  # branch -> sorted (released_seq, gid)
        self._next_priv_id: int = 1
        self._active_marks: list[int] = []
        self._core_undo: list[tuple[int, str, Any]] = []
        # One-way salted SHA-256 fingerprints of withdrawn turns & active unreleased private secrets (ZERO plaintext!)
        self._wd_salt: bytes = b"neko_wd_fp_v1"
        self._withdrawn_fp_owners: dict[bytes, set[int]] = {}
        self._wd_ack_kws: dict[int, set[str]] = {}  # wd_tid -> safe non-withdrawn ack topic keywords
        self._retcon_replacements: dict[int, list[int]] = {}  # retcon_tid -> canonical replacement turn_ids
        self._pending_retcon_by_room: dict[tuple[str, str], tuple[int, int]] = {}  # room_key -> (retcon_tid, rem_slots)
        self._priv_salt: bytes = b"neko_priv_fp_v1"
        self._priv_fp_owners: dict[tuple[str, bytes], list[str]] = {}  # (branch_id, fp) -> list[active unreleased gid]
        self._priv_group_fps: dict[str, list[tuple[str, bytes]]] = {}  # gid -> indexed (branch_id, fp) keys

        # 5 sublinear channels + 6-state Schedule FSM
        self._word_index = _WordBMWIndex()
        self._char_index = _CharNgramIndex()
        self._ivf_index = StreamingIVF32(
            num_buckets=32, flat_threshold=512, nprobe=self.ivf_nprobe, max_vectors_scan=self.ivf_max_scan
        )
        self._quote_graph = QuoteGraph()
        self._day_index = _DayClusterIndex()
        self._mentioned_day_index = _DayClusterIndex()
        self._schedule_fsm = ScheduleFSM()

        # Optional Pro-enriched distilled facts (strictly isolated to Pro instance! Sublinear O(k) postings + IVF-16)
        # Tuple layout preserves pf[0]=seq, pf[1]=text, pf[2]=turns, pf[3]=branch, pf[4]=vis, pf[5]=kws for compatibility!
        self._pro_facts: list[
            tuple[int, str, list[int], str, frozenset[str], set[str], set[str], np.ndarray | None, int]
        ] = []
        self._pro_fact_by_id: dict[
            int, tuple[int, str, list[int], str, frozenset[str], set[str], set[str], np.ndarray | None, int]
        ] = {}
        self._pro_fact_postings: dict[str, list[int]] = {}
        self._pro_fact_by_turn: dict[int, str] = {}
        self._pro_fact_tags: dict[int, str] = {}
        self._pro_fact_ivf = StreamingIVF32(num_buckets=32, flat_threshold=256, nprobe=4, max_vectors_scan=384)
        self._next_pro_fact_id: int = 1

    @property
    def encoder_load_mode(self) -> str:
        return self._encoder.load_mode if self._encoder is not None else "disabled"

    @property
    def committed_ephemeral_turns(self) -> set[int]:
        return set(self._committed_ephemeral)

    def mark(self) -> int:
        """Return monotonic ingest sequence checkpoint for atomic rewind()."""
        tok = self._seq
        self._active_marks.append(tok)
        return tok

    def rewind(self, token: Any) -> None:
        """Atomically roll back ALL indexes, ledgers, vectors, schedules, and privacy groups to token."""
        if token is None:
            return
        target_seq = int(token)
        while self._active_marks and self._active_marks[-1] >= target_seq:
            self._active_marks.pop()
        if target_seq >= self._seq:
            return

        # 1. Roll back all sublinear indexes & FSM
        self._word_index.rewind_to_seq(target_seq)
        self._char_index.rewind_to_seq(target_seq)
        self._ivf_index.rewind_to_seq(target_seq)
        self._quote_graph.rewind_to_seq(target_seq)
        self._day_index.rewind_to_seq(target_seq)
        self._mentioned_day_index.rewind_to_seq(target_seq)
        self._schedule_fsm.rewind_to_seq(target_seq)

        # 2. Roll back Pro facts & Pro fact IVF index if any were added after token
        if self._pro_facts:
            popped_any = False
            while self._pro_facts and self._pro_facts[-1][0] > target_seq:
                popped = self._pro_facts.pop()
                self._pro_fact_by_id.pop(popped[8], None)
                self._pro_fact_tags.pop(popped[8], None)
                popped_any = True
            self._pro_fact_ivf.rewind_to_seq(target_seq)
            if popped_any:
                self._pro_fact_by_turn.clear()
                for pf in self._pro_facts:
                    for t in pf[2]:
                        self._pro_fact_by_turn[t] = pf[1]

        # 3. Roll back core turn ledger & privacy mutations in exact reverse order
        while self._core_undo and self._core_undo[-1][0] > target_seq:
            _, op, payload = self._core_undo.pop()
            if op == "add_turn":
                tid = payload
                self._turns.pop(tid, None)
                self._doc_lens.pop(tid, None)
                if tid not in self._committed_ephemeral:
                    self._history_turn_ids.pop()
                self._committed_ephemeral.discard(tid)
                if self._turn_order and self._turn_order[-1] == tid:
                    self._turn_order.pop()
                elif tid in self._turn_order:
                    self._turn_order.remove(tid)
            elif op == "add_rev":
                tid = payload
                if self._revised_turns and self._revised_turns[-1] == tid:
                    self._revised_turns.pop()
            elif op == "add_ooc_bound":
                tid = payload
                if self._ooc_boundary_turns and self._ooc_boundary_turns[-1] == tid:
                    self._ooc_boundary_turns.pop()
                elif tid in self._ooc_boundary_turns:
                    self._ooc_boundary_turns.remove(tid)
            elif op == "add_wd_bound":
                wd_id, prev_list = payload
                if prev_list is None:
                    self._withdrawn_boundaries.pop(wd_id, None)
                else:
                    self._withdrawn_boundaries[wd_id] = prev_list
            elif op == "set_last_room":
                key, prev_tid = payload
                if prev_tid is None:
                    self._last_turn_by_room.pop(key, None)
                else:
                    self._last_turn_by_room[key] = prev_tid
            elif op == "add_priv":
                gid = payload
                old_g = self._privacy_groups.pop(gid, None)
                if old_g is not None:
                    self._update_excl_member_counts(old_g.excluded_members, set())
            elif op == "set_active_priv":
                key, prev_gid = payload
                if prev_gid is None:
                    self._active_priv_by_room.pop(key, None)
                else:
                    self._active_priv_by_room[key] = prev_gid
            elif op == "mod_priv":
                gid, snap = payload
                cur_g = self._privacy_groups.get(gid)
                if cur_g is not None:
                    self._update_excl_member_counts(cur_g.excluded_members, snap.excluded_members)
                self._privacy_groups[gid] = snap
            elif op == "set_aliases":
                na, msc, sm, ma = payload
                self._name_aliases = na
                self._mid_speaker_counts = msc
                self._sp_mids = sm
                self._member_aliases = ma
            elif op == "mod_turn_sens":
                tid, prev_sens, prev_gid = payload
                tn = self._turns.get(tid)
                if tn is not None:
                    tn.sensitivity = prev_sens
                    tn.privacy_group_id = prev_gid
            elif op == "set_retconned_by":
                tid, prev_rb = payload
                tn = self._turns.get(tid)
                if tn is not None:
                    tn.retconned_by = prev_rb
            elif op == "add_retcon_rep":
                rtid, rep_tid = payload
                lst = self._retcon_replacements.get(rtid)
                if lst and lst[-1] == rep_tid:
                    lst.pop()
                    if not lst:
                        self._retcon_replacements.pop(rtid, None)
            elif op == "set_pending_retcon":
                rkey, prev_val = payload
                if prev_val is None:
                    self._pending_retcon_by_room.pop(rkey, None)
                else:
                    self._pending_retcon_by_room[rkey] = prev_val
            elif op == "set_wd_ack_kws":
                wd_tid, prev_kws = payload
                if prev_kws is None:
                    self._wd_ack_kws.pop(wd_tid, None)
                else:
                    self._wd_ack_kws[wd_tid] = prev_kws
            elif op == "add_wd_fps":
                wd_tid, fps = payload
                for fp in fps:
                    owners = self._withdrawn_fp_owners.get(fp)
                    if owners is not None:
                        owners.discard(wd_tid)
                        if not owners:
                            self._withdrawn_fp_owners.pop(fp, None)
            elif op == "add_wd_order":
                wd_tid = payload
                if self._withdrawn_order and self._withdrawn_order[-1] == wd_tid:
                    self._withdrawn_order.pop()
                elif wd_tid in self._withdrawn_order:
                    self._withdrawn_order.remove(wd_tid)
            elif op == "add_priv_kw":
                gid, added_kws = payload
                g_kws = self._priv_group_kws.get(gid)
                for kw in added_kws:
                    glist = self._priv_by_kw.get(kw)
                    if glist:
                        if glist[-1] == gid:
                            glist.pop()
                        elif gid in glist:
                            glist.remove(gid)
                        if not glist:
                            self._priv_by_kw.pop(kw, None)
                    if g_kws is not None:
                        if g_kws and g_kws[-1] == kw:
                            g_kws.pop()
                        elif kw in g_kws:
                            g_kws.remove(kw)
                if g_kws is not None and not g_kws:
                    self._priv_group_kws.pop(gid, None)
            elif op == "add_priv_fps":
                gid, added_bfps = payload
                g_fps = self._priv_group_fps.get(gid)
                for bfp in added_bfps:
                    owners = self._priv_fp_owners.get(bfp)
                    if owners is not None:
                        if owners and owners[-1] == gid:
                            owners.pop()
                        elif gid in owners:
                            owners.remove(gid)
                        if not owners:
                            self._priv_fp_owners.pop(bfp, None)
                    if g_fps is not None:
                        if g_fps and g_fps[-1] == bfp:
                            g_fps.pop()
                        elif bfp in g_fps:
                            g_fps.remove(bfp)
                if g_fps is not None and not g_fps:
                    self._priv_group_fps.pop(gid, None)
            elif op == "release_priv_idx":
                gid, branch_id, old_kws, old_bfps = payload
                rel_list = self._released_priv_by_branch.get(branch_id)
                if rel_list and rel_list[-1][1] == gid:
                    rel_list.pop()
                    if not rel_list:
                        self._released_priv_by_branch.pop(branch_id, None)
                if old_kws:
                    g_kws = self._priv_group_kws.setdefault(gid, [])
                    for kw in old_kws:
                        glist = self._priv_by_kw.setdefault(kw, [])
                        if gid not in glist:
                            glist.append(gid)
                        if kw not in g_kws:
                            g_kws.append(kw)
                if old_bfps:
                    g_fps = self._priv_group_fps.setdefault(gid, [])
                    for bfp in old_bfps:
                        owners = self._priv_fp_owners.setdefault(bfp, [])
                        if gid not in owners:
                            owners.append(gid)
                        if bfp not in g_fps:
                            g_fps.append(bfp)

        self._seq = target_seq
        if not self._active_marks:
            self._core_undo.clear()
            self._word_index._undo.clear()
            self._char_index._undo.clear()
            self._day_index._undo.clear()
            self._quote_graph._undo_log.clear()
            self._schedule_fsm._snapshots.clear()

    def _update_excl_member_counts(self, old_excl: set[str], new_excl: set[str]) -> None:
        for m in old_excl - new_excl:
            cnt = self._excl_member_counts.get(m, 0) - 1
            if cnt <= 0:
                self._excl_member_counts.pop(m, None)
            else:
                self._excl_member_counts[m] = cnt
        for m in new_excl - old_excl:
            self._excl_member_counts[m] = self._excl_member_counts.get(m, 0) + 1

    def _index_priv_keywords(self, seq: int, gid: str, keywords: set[str]) -> None:
        """Index non-boilerplate active privacy group keywords into sublinear _priv_by_kw inverted map."""
        added: list[str] = []
        g_kws = self._priv_group_kws.setdefault(gid, [])
        for raw_kw in keywords:
            kw = raw_kw.strip().lower()
            if len(kw) < 2 or kw.startswith("num:") or kw in _PRIV_BOILERPLATE_SKIP or _PRIV_NUM_TURN_RE.match(kw):
                continue
            cand_keys = [kw]
            # Index both boundary bigrams of longer CJK compounds.
            if len(kw) >= 3 and re.fullmatch(r"[\u4e00-\u9fff]+", kw):
                for sub in (kw[:2], kw[-2:]):
                    if sub not in _PRIV_BOILERPLATE_SKIP and sub not in cand_keys:
                        cand_keys.append(sub)
            for k in cand_keys:
                glist = self._priv_by_kw.get(k)
                if glist is None:
                    self._priv_by_kw[k] = [gid]
                    g_kws.append(k)
                    added.append(k)
                elif gid not in glist:
                    glist.append(gid)
                    g_kws.append(k)
                    added.append(k)
        if added and self._active_marks:
            self._core_undo.append((seq, "add_priv_kw", (gid, added)))

    def _high_df_public_terms(self, raw_user: str, raw_asst: str, *, min_df: int = 3) -> set[str]:
        """Return terms already common (>= min_df) in prior non-withdrawn public turns so they aren't over-scrubbed."""
        if not self._word_index._postings:
            return set()
        out: set[str] = set()
        for tok in tokenize_words(f"{raw_user}\n{raw_asst}"):
            if tok.startswith("num:") or tok.startswith("code:"):
                continue
            pair = self._word_index._postings.get(tok)
            if pair is not None and len(pair[0]) >= min_df:
                out.add(tok)
        return out

    def _register_priv_fingerprints(self, seq: int, gid: str, branch_id: str, raw_user: str, raw_asst: str) -> None:
        """Register branch-partitioned one-way SHA-256 fingerprints of active secret terms for O(|text|) cloud scrubbing."""
        high_df = self._high_df_public_terms(raw_user, raw_asst, min_df=3)
        fps = extract_withdrawn_fingerprints(
            raw_user, raw_asst, self._priv_salt, extra_skip=_PRIV_BOILERPLATE_SKIP | high_df
        )
        if not fps:
            return
        added: list[tuple[str, bytes]] = []
        g_fps = self._priv_group_fps.setdefault(gid, [])
        for fp in fps:
            bfp = (branch_id, fp)
            owners = self._priv_fp_owners.get(bfp)
            if owners is None:
                self._priv_fp_owners[bfp] = [gid]
                g_fps.append(bfp)
                added.append(bfp)
            elif gid not in owners:
                owners.append(gid)
                g_fps.append(bfp)
                added.append(bfp)
        if added and self._active_marks:
            self._core_undo.append((seq, "add_priv_fps", (gid, added)))

    def _release_privacy_group_indexes(self, seq: int, grp: PrivacyGroup) -> None:
        """Evict a newly released PrivacyGroup from active _priv_by_kw & _priv_fp_owners (O(|group_keys|))
        so released groups NEVER cause linear O(N_priv) traversal during subsequent Pro cloud scrubbing or retrieval!"""
        gid = grp.group_id
        old_kws = self._priv_group_kws.pop(gid, [])
        for kw in old_kws:
            glist = self._priv_by_kw.get(kw)
            if glist:
                if glist[-1] == gid:
                    glist.pop()
                elif gid in glist:
                    glist.remove(gid)
                if not glist:
                    self._priv_by_kw.pop(kw, None)
        old_bfps = self._priv_group_fps.pop(gid, [])
        for bfp in old_bfps:
            owners = self._priv_fp_owners.get(bfp)
            if owners:
                if owners[-1] == gid:
                    owners.pop()
                elif gid in owners:
                    owners.remove(gid)
                if not owners:
                    self._priv_fp_owners.pop(bfp, None)
        self._released_priv_by_branch.setdefault(grp.branch_id, []).append((seq, gid))
        room_key = (grp.branch_id, grp.room_id)
        if self._active_priv_by_room.get(room_key) == gid:
            if self._active_marks:
                self._core_undo.append((seq, "set_active_priv", (room_key, gid)))
            self._active_priv_by_room.pop(room_key, None)
        if self._active_marks:
            self._core_undo.append((seq, "release_priv_idx", (gid, grp.branch_id, old_kws, old_bfps)))

    def _find_priv_candidates_by_kws(
        self,
        query_kws: set[str],
        *,
        max_per_kw: int = 8,
        max_groups: int = 8,
    ) -> list[tuple[str, int]]:
        """Sublinear lookup of candidate PrivacyGroup IDs via _priv_by_kw (zero full scan of _privacy_groups)."""
        if not self._priv_by_kw or not query_kws:
            return []
        hit_counts: dict[str, int] = {}
        for raw_kw in query_kws:
            kw = raw_kw.strip().lower()
            if len(kw) < 2 or kw.startswith("num:") or kw in _PRIV_BOILERPLATE_SKIP:
                continue
            glist = self._priv_by_kw.get(kw)
            if not glist:
                continue
            # Strictly bounded tail slice guarantees O(1) cost even with thousands of privacy groups
            tail = glist[-max_per_kw:] if len(glist) > max_per_kw else glist
            for gid in tail:
                hit_counts[gid] = hit_counts.get(gid, 0) + 1
        if not hit_counts:
            return []
        ranked = sorted(hit_counts.items(), key=lambda x: (-x[1], x[0]))
        return ranked[:max_groups]

    def _register_withdrawn_fingerprints(self, seq: int, turn_id: int, raw_user: str, raw_asst: str) -> None:
        high_df = self._high_df_public_terms(raw_user, raw_asst, min_df=3)
        fps = extract_withdrawn_fingerprints(raw_user, raw_asst, self._wd_salt, extra_skip=high_df)
        if not fps:
            return
        added: list[bytes] = []
        for fp in fps:
            owners = self._withdrawn_fp_owners.setdefault(fp, set())
            if turn_id not in owners:
                owners.add(turn_id)
                added.append(fp)
        if added and self._active_marks:
            self._core_undo.append((seq, "add_wd_fps", (turn_id, added)))

    def _is_wd_tid_active(self, tid: int, cutoff_turn: int) -> bool:
        return (tid > 0 and tid <= cutoff_turn) or (tid < 0 and tid in self._committed_ephemeral)

    def get_active_withdrawn_hashes(self, cutoff_turn: int) -> set[bytes]:
        active: set[bytes] = set()
        for fp, owners in self._withdrawn_fp_owners.items():
            for tid in owners:
                if self._is_wd_tid_active(tid, cutoff_turn):
                    active.add(fp)
                    break
        return active

    def contains_withdrawn_terms(
        self,
        text: str,
        cutoff_turn: int,
        *,
        distinctive_only: bool = False,
        skip_common_public: bool = False,
    ) -> bool:
        if not text or not self._withdrawn_fp_owners:
            return False
        if distinctive_only:
            cnt, max_len = count_fp_owner_matches(
                text,
                self._withdrawn_fp_owners,
                lambda tid: self._is_wd_tid_active(tid, cutoff_turn),
                self._wd_salt,
            )
            return cnt >= 2 or max_len >= 4
        _, hit = scrub_text_by_fp_owners(
            text,
            self._withdrawn_fp_owners,
            lambda tid: self._is_wd_tid_active(tid, cutoff_turn),
            self._wd_salt,
            skip_token_fn=(lambda tok: self._is_common_public_term(tok, min_df=8)) if skip_common_public else None,
        )
        return hit

    def find_matching_withdrawn_turns(
        self,
        question: str,
        *,
        cutoff_turn: int,
        branch_id: str,
    ) -> list[tuple[int, int]]:
        """Zero-plaintext O(|question|) salted-hash + dated outburst + safe-ack lookup of probed withdrawn turns.

        Returns list of (wd_turn_id, match_strength) sorted by strength desc.
        Stores and emits ZERO plaintext from withdrawn messages.
        """
        if not question or not self._withdrawn_order:
            return []
        hit_counts: dict[int, int] = {}
        if self._withdrawn_fp_owners:
            q_fps = extract_withdrawn_fingerprints(question, "", self._wd_salt)
            for fp in q_fps:
                owners = self._withdrawn_fp_owners.get(fp)
                if not owners:
                    continue
                for tid in owners:
                    if not self._is_wd_tid_active(tid, cutoff_turn):
                        continue
                    wn = self._turns.get(tid)
                    if wn is None or not wn.withdrawn or wn.branch_id != branch_id or "assistant" not in wn.visible_to:
                        continue
                    hit_counts[tid] = hit_counts.get(tid, 0) + 1

        q_months: set[int] = set()
        for m in re.finditer(r"(\d{1,2}|十二|十一|十|[一二三四五六七八九])月", question):
            ms = m.group(1)
            cmap = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "十一": 11, "十二": 12}
            mv = int(ms) if ms.isdigit() else cmap.get(ms)
            if mv and 1 <= mv <= 12:
                q_months.add(mv)

        has_outburst_cue = bool(
            re.search(r"(?:气急|气上头|气头上|怪话|冲动|手滑|胡说|乱说|说要对.{0,8}干啥|说要咋收拾)", question)
        )
        q_words_set = set(tokenize_words(question))
        q_bgs, _ = extract_char_grams(question)
        q_bg_set = set(q_bgs)

        out_scores: dict[int, int] = {}
        # 1. Salted-hash matches (cnt >= 2, OR cnt >= 1 strictly paired with explicit outburst/slip cue!)
        for tid, cnt in hit_counts.items():
            wn = self._turns[tid]
            wd_month = int(wn.date_ymd[5:7]) if len(wn.date_ymd) >= 7 and wn.date_ymd[5:7].isdigit() else None
            month_match = bool(wd_month is not None and wd_month in q_months)
            if cnt >= 2 or (cnt >= 1 and has_outburst_cue):
                out_scores[tid] = max(out_scores.get(tid, 0), cnt + (2 if month_match else 0) + (1 if has_outburst_cue else 0))

        # 2. Dated outburst / slip cue matching a unique withdrawn turn in that month (zero plaintext!)
        if has_outburst_cue and q_months:
            month_cands: list[int] = []
            for wd_tid in reversed(self._withdrawn_order[-24:]):
                if not self._is_wd_tid_active(wd_tid, cutoff_turn):
                    continue
                wn = self._turns.get(wd_tid)
                if wn is None or not wn.withdrawn or wn.branch_id != branch_id or "assistant" not in wn.visible_to:
                    continue
                wd_month = int(wn.date_ymd[5:7]) if len(wn.date_ymd) >= 7 and wn.date_ymd[5:7].isdigit() else None
                if wd_month in q_months:
                    month_cands.append(wd_tid)
            if len(month_cands) == 1:
                tid = month_cands[0]
                out_scores[tid] = max(out_scores.get(tid, 0), 3)

        # 3. Safe non-withdrawn ack metadata keyword match (strictly requires >=2 kws OR explicit school-name ack!)
        if self._wd_ack_kws:
            for wd_tid in reversed(self._withdrawn_order[-24:]):
                if not self._is_wd_tid_active(wd_tid, cutoff_turn):
                    continue
                wn = self._turns.get(wd_tid)
                if wn is None or not wn.withdrawn or wn.branch_id != branch_id or "assistant" not in wn.visible_to:
                    continue
                akws = self._wd_ack_kws.get(wd_tid)
                if not akws:
                    continue
                ov = len(akws & q_words_set)
                school_ack_hit = any("学校" in aw for aw in akws) and bool(re.search(r"(?:哪上学|哪个学校|哪所学校|哪所大学|什么学校)", question))
                if ov >= 2 or school_ack_hit:
                    out_scores[wd_tid] = max(out_scores.get(wd_tid, 0), 2 + max(ov, 1))

        if not out_scores:
            return []
        ranked = sorted(out_scores.items(), key=lambda x: (-x[1], -x[0]))
        return ranked[:2]

    def _is_common_public_term(self, tok: str, min_df: int = 3) -> bool:
        """O(1) exact check whether a token is already established public vocabulary across >= min_df PUBLIC_AFFAIR turns."""
        if tok in _PRIV_BOILERPLATE_SKIP:
            return True
        post = self._word_index._postings.get(tok)
        if post and len(post[0]) >= min_df:
            pub = 0
            for tid in post[0][:12]:
                tn = self._turns.get(tid)
                if tn is not None and not tn.withdrawn and tn.sensitivity in ("PUBLIC_AFFAIR", "RELEASED_PUBLIC"):
                    pub += 1
                    if pub >= min_df:
                        return True
        if len(tok) in (3, 4):
            p1 = self._char_index._bg_post.get(tok[:2])
            p2 = self._char_index._bg_post.get(tok[-2:])
            if p1 and p2 and len(p1) >= min_df and len(p2) >= min_df:
                s1 = set(p1[:32])
                pub = 0
                for tid in p2[:32]:
                    if tid not in s1:
                        continue
                    tn = self._turns.get(tid)
                    if (
                        tn is not None
                        and not tn.withdrawn
                        and tn.sensitivity in ("PUBLIC_AFFAIR", "RELEASED_PUBLIC")
                        and (tok in tn.user_active or tok in tn.assistant_text)
                    ):
                        pub += 1
                        if pub >= min_df:
                            return True
        return False

    def scrub_for_cloud(
        self,
        text: str,
        *,
        cutoff_turn: int,
        cutoff_seq: int,
        branch_id: str,
        present_set: set[str],
        priv_counter: list[int] | None = None,
        priv_cache: dict[str, PrivacyGroup | None] | None = None,
    ) -> tuple[str, bool]:
        """O(|text|) scrubbing of withdrawn terms AND ALL active unreleased private-group secret terms for Pro cloud.

        Every _privacy_groups lookup flows through _fetch_priv_group (deduplicated per beat & honestly counted!).
        Released privacy groups are evicted from _priv_fp_owners on release -> 0 reads for released history!
        """
        del present_set  # Unreleased private secrets are ALWAYS scrubbed before leaving local boundary!
        cur = text
        any_hit = False
        if self._withdrawn_fp_owners and cur:
            cur, hit = scrub_text_by_fp_owners(
                cur,
                self._withdrawn_fp_owners,
                lambda tid: self._is_wd_tid_active(tid, cutoff_turn),
                self._wd_salt,
                skip_token_fn=lambda tok: self._is_common_public_term(tok, min_df=8),
            )
            any_hit = any_hit or hit
        # Unconditionally scrub ALL active unreleased private-group secret fingerprints in branch_id
        # (short-circuits on the 1st active owner in O(1); 0 reads for released groups!)
        if self._priv_fp_owners and cur:
            def _is_priv_active(gid: str) -> bool:
                grp = self._fetch_priv_group(gid, priv_counter=priv_counter, priv_cache=priv_cache)
                if grp is None or grp.branch_id != branch_id:
                    return False
                if grp.created_seq > cutoff_seq:
                    return False
                if grp.released_at_seq is not None and grp.released_at_seq <= cutoff_seq:
                    return False
                return True

            cur, hit = scrub_text_by_fp_owners(
                cur,
                self._priv_fp_owners,
                _is_priv_active,
                self._priv_salt,
                key_prefix=branch_id,
                skip_token_fn=lambda tok: self._is_common_public_term(tok, min_df=8),
            )
            any_hit = any_hit or hit
        # Historical pre-release cutoff safety belt (ONLY runs if cutoff_seq < self._seq; 0 cost in causal streaming!)
        if cutoff_seq < self._seq and cur:
            rel_list = self._released_priv_by_branch.get(branch_id)
            if rel_list:
                idx = bisect.bisect_right(rel_list, (cutoff_seq, "\uffff"))
                for _, gid in rel_list[idx : idx + 8]:
                    grp = self._fetch_priv_group(gid, priv_counter=priv_counter, priv_cache=priv_cache)
                    if grp is None or grp.created_seq > cutoff_seq:
                        continue
                    for kw in sorted(grp.keywords, key=len, reverse=True):
                        if len(kw) >= 2 and kw not in _PRIV_BOILERPLATE_SKIP and kw in cur:
                            cur = cur.replace(kw, "[已脱敏]")
                            any_hit = True
        return cur, any_hit

    def _snapshot_priv(self, grp: PrivacyGroup) -> PrivacyGroup:
        return PrivacyGroup(
            group_id=grp.group_id,
            branch_id=grp.branch_id,
            room_id=grp.room_id,
            guard_turn_id=grp.guard_turn_id,
            source_turns=list(grp.source_turns),
            visible_to=grp.visible_to,
            keywords=set(grp.keywords),
            excluded_members=set(grp.excluded_members),
            base_visible_to=grp.base_visible_to,
            member_grants=list(grp.member_grants),
            topic_kws=set(grp.topic_kws),
            has_explicit_secrecy_guard=grp.has_explicit_secrecy_guard,
            cover_story=grp.cover_story,
            cover_turns=list(grp.cover_turns),
            cover_items=list(grp.cover_items),
            released_at_seq=grp.released_at_seq,
            release_turns=list(grp.release_turns),
            created_seq=grp.created_seq,
            last_turn_id=grp.last_turn_id,
            last_epoch_ts=grp.last_epoch_ts,
        )

    def _snapshot_alias_state(self) -> tuple[Any, Any, Any, Any]:
        return (
            {k: set(v) for k, v in self._name_aliases.items()},
            {k: dict(v) for k, v in self._mid_speaker_counts.items()},
            {k: set(v) for k, v in self._sp_mids.items()},
            {k: set(v) for k, v in self._member_aliases.items()},
        )

    def _rebuild_member_aliases(self) -> None:
        """Rebuild clean member alias equivalence classes from explicit self-intros + unique dominant 3p speakers."""
        out: dict[str, set[str]] = {k: set(v) for k, v in self._name_aliases.items()}
        for mid, sp_counts in self._mid_speaker_counts.items():
            # Exclude speakers observed across >=2 distinct 3p rooms (that's the user's own character!)
            cands = [(cnt, sp) for sp, cnt in sp_counts.items() if len(self._sp_mids.get(sp, ())) == 1]
            if not cands:
                continue
            cands.sort(key=lambda x: (-x[0], x[1]))
            top_cnt, top_sp = cands[0]
            if len(cands) >= 2 and cands[1][0] >= top_cnt:
                continue
            comp = {mid, top_sp} | set(out.get(mid, ())) | set(out.get(top_sp, ()))
            for k in comp:
                out[k] = set(comp)
        self._member_aliases = out

    def _link_name_alias(self, seq: int, a: str, b: str, *, saved_undo: list[bool]) -> None:
        a = a.strip()
        b = b.strip()
        if not a or not b or a == b or a in ("user", "assistant") or b in ("user", "assistant"):
            return
        cur_a = self._name_aliases.get(a)
        if cur_a is not None and b in cur_a:
            return
        if self._active_marks and not saved_undo[0]:
            self._core_undo.append((seq, "set_aliases", self._snapshot_alias_state()))
            saved_undo[0] = True
        comp = {a, b} | set(self._name_aliases.get(a, ())) | set(self._name_aliases.get(b, ()))
        for k in comp:
            self._name_aliases[k] = set(comp)

    def _learn_member_aliases(self, seq: int, visible_to: frozenset[str], raw_user: str, raw_asst: str) -> None:
        """Domain-agnostic participant alias binding from explicit self-introductions & dominant 3p speakers."""
        extra = visible_to - {"user", "assistant"}
        if len(extra) != 1:
            return
        mid = next(iter(extra))
        speakers: list[tuple[str, str]] = []
        for ln in raw_user.splitlines():
            s = re.sub(r"^[（(][^）)\n]{1,14}[）)]\s*", "", ln.strip())
            m_sp = re.match(r"^([\u4e00-\u9fffA-Za-z0-9_]{1,5})[:：]\s*(.+)$", s)
            if m_sp:
                sp = m_sp.group(1).strip()
                if sp not in ("用户", "角色", "系统", "提示", "备注", "公开通知"):
                    speakers.append((sp, m_sp.group(2).strip()))
        if not speakers:
            return
        saved_undo = [False]
        changed = False
        uniq_sp = list(dict.fromkeys(sp for sp, _ in speakers))
        # Record solo-speaker frequency for this 3-person room ID (disambiguated globally against user's character)
        if len(uniq_sp) == 1:
            sp0 = uniq_sp[0]
            if self._active_marks and not saved_undo[0]:
                self._core_undo.append((seq, "set_aliases", self._snapshot_alias_state()))
                saved_undo[0] = True
            cnt_map = self._mid_speaker_counts.setdefault(mid, {})
            cnt_map[sp0] = cnt_map.get(sp0, 0) + 1
            self._sp_mids.setdefault(sp0, set()).add(mid)
            changed = True
        # Strict explicit self-introductions ONLY (never bare verbs like '我先撤了'/'我是鼓手'!)
        _intro_stop = {"自己", "这边", "那边", "这个", "那个", "什么", "怎么", "刚才", "已经", "现在", "今天", "明天", "大家", "鼓手", "贝斯手", "吉他手", "主唱", "新人"}
        for sp, body in speakers:
            for m_in in re.finditer(
                r"(?:我叫|叫我|我姓[\u4e00-\u9fff][，,\s]?叫|(?:你好|久仰|初见|幸会|认识一下)[^\n，,。！？]{0,8}?我)"
                r"([\u4e00-\u9fff]{2,3})(?=(?:也行|就行|就好|，|,|。|！|\s|$))",
                body,
            ):
                alias = m_in.group(1).strip()
                if alias and alias not in _intro_stop and alias not in STOPWORDS and alias not in _PRIV_BOILERPLATE_SKIP:
                    self._link_name_alias(seq, sp, alias, saved_undo=saved_undo)
                    changed = True
            for m_nick in re.finditer(r"(?:叫|喊)([\u4e00-\u9fff]{2,3})(?:也行|就行|就好)", body):
                alias = m_nick.group(1).strip()
                if alias and alias not in _intro_stop and alias not in STOPWORDS and alias not in _PRIV_BOILERPLATE_SKIP:
                    self._link_name_alias(seq, sp, alias, saved_undo=saved_undo)
                    changed = True
        if changed:
            self._rebuild_member_aliases()

    def _extract_group_factual_clauses(
        self,
        grp: PrivacyGroup,
        *,
        cutoff_turn: int | None = None,
        exclude_turns: set[int] | None = None,
    ) -> list[tuple[int, str]]:
        """Extract non-boilerplate factual clauses from a PrivacyGroup's secret turns."""
        out: list[tuple[int, str]] = []
        excl_t = exclude_turns or set()
        for tid in sort_source_turns(grp.source_turns):
            if tid in excl_t:
                continue
            if cutoff_turn is not None and tid > 0 and tid > cutoff_turn:
                continue
            tn = self._turns.get(tid)
            if tn is None or tn.withdrawn or "assistant" not in tn.visible_to:
                continue
            u_txt = tn.ic_user_text if tn.has_ooc_mix else tn.user_active
            # Exclude cover-story clauses when splitting factual clauses
            _, sec_only = extract_cover_story_with_secret_split(u_txt, "")
            src_txt = sec_only if sec_only.strip() else u_txt
            for cl in re.split(r"[，,；;。！？!?\n]+", src_txt):
                c = cl.strip(" 「」『』“”\"'：:")
                if len(c) < 3:
                    continue
                if _SECRECY_WRAPPER_CLAUSE_RE.match(c):
                    continue
                if re.search(r"^(?:请?保密|千万别|别跟|先别跟|别告诉|不要告诉|不能让|不想让|别让|替我.*保密|其他人都不知道)", c):
                    continue
                out.append((tid, c))
        return out

    def _make_member_grants(
        self,
        *,
        grp: PrivacyGroup | None,
        ingest_seq: int,
        turn_id: int,
        members: set[str],
        raw_user: str,
        raw_asst: str,
        is_new_group: bool = False,
    ) -> list[MemberGrant]:
        """Construct member+matter+field+cutoff bound MemberGrant records."""
        if not members:
            return []
        details = extract_member_grant_details(raw_user, raw_asst)
        allowed_txt = str(details["allowed_text"])
        denied_txt = str(details["denied_text"])
        is_partial_cue = bool(details["is_partial_cue"])
        is_whole_matter_cue = bool(details["is_whole_matter_cue"])

        def _clean_field_terms(s: str) -> set[str]:
            if not s:
                return set()
            toks = set(tokenize_words(s)) | _extract_topic_keywords(s) | set(extract_numeric_tokens(s))
            return {
                t for t in toks
                if len(t) >= 2
                and t not in _PRIV_BOILERPLATE_SKIP
                and t not in members
                and not any(m in t for m in members)
            }

        allowed_terms = _clean_field_terms(allowed_txt)
        denied_terms = _clean_field_terms(denied_txt)
        allowed_terms -= denied_terms

        # Decide 'partial' vs 'full' scope against the existing group's factual clauses
        scope = "full"
        if denied_terms:
            scope = "partial"
        elif not is_new_group and grp is not None:
            factual_clauses = self._extract_group_factual_clauses(grp, exclude_turns={turn_id})
            has_explicit_field_word = bool(
                re.search(r"(?:时间|日期|地点|位置|地址|金额|价格|数量|部分|行程|安排|名字|身份|名单|状态|报到|入职|存放)", allowed_txt)
            )
            if len(factual_clauses) >= 2 and not is_whole_matter_cue:
                matched_cnt = 0
                unmatched_cnt = 0
                for _, fcl in factual_clauses:
                    cl_terms = _clean_field_terms(fcl)
                    cl_hit = bool(cl_terms & allowed_terms) or any(t in fcl for t in allowed_terms if len(t) >= 2 and not t.startswith("num:"))
                    if cl_hit:
                        matched_cnt += 1
                    else:
                        unmatched_cnt += 1
                # Only an explicit field restriction narrows the content of a grant.
                if (matched_cnt >= 1 and unmatched_cnt >= 1) or (is_partial_cue and (matched_cnt >= 1 or has_explicit_field_word)):
                    scope = "partial"
            elif is_partial_cue and has_explicit_field_word and len(factual_clauses) >= 2:
                scope = "partial"

        # Build clean positive granted_excerpt (strip denied tail & member-meta framing)
        exc = re.sub(
            r"(?:只确认(?:过)?|仅确认(?:过)?|确认(?:过)?|已经告诉了?|刚跟|刚刚跟|只告诉了?|仅告诉了?|可以告诉)",
            "",
            allowed_txt,
        ).strip(" ，,；;。")

        grants: list[MemberGrant] = []
        for m in sorted(members):
            grants.append(
                MemberGrant(
                    seq=ingest_seq,
                    turn_id=turn_id,
                    member=m,
                    action="allow",
                    scope=scope,
                    allowed_terms=frozenset(allowed_terms),
                    denied_terms=frozenset(denied_terms),
                    granted_excerpt=exc[:100],
                )
            )
        return grants

    def _render_partial_priv_disclosure(
        self,
        grp: PrivacyGroup,
        partials: list[MemberGrant],
        *,
        cutoff_turn: int,
        branch_id: str,
    ) -> ArchiveEntry | None:
        """Render strictly field-scoped authorized content for partial-grant members (ZERO ungranted fields!)."""
        if not partials:
            return None
        allowed_sets = [set(g.allowed_terms) for g in partials if g.allowed_terms]
        allowed_terms = set.intersection(*allowed_sets) if allowed_sets else set()
        denied_terms = set().union(*(set(g.denied_terms) for g in partials))
        allowed_terms -= denied_terms
        grant_tids = {g.turn_id for g in partials}

        _sensitive_val_re = re.compile(
            r"(?:密码|口令|暗号|月薪|年薪|薪资|工资|估价|估值|报价|签字费|回扣|亏空|诊断|确诊|结节|密码箱|\d+(?:\.\d+)?\s*(?:万|千|百)?(?:元|块|两))"
        )
        factual_clauses = self._extract_group_factual_clauses(grp, cutoff_turn=cutoff_turn, exclude_turns=grant_tids)
        kept_clauses: list[str] = []
        kept_tids: list[int] = []
        for tid, cl in factual_clauses:
            if not self._is_turn_structurally_visible(tid, cutoff_turn=cutoff_turn, branch_id=branch_id):
                continue
            cl_terms = set(tokenize_words(cl)) | _extract_topic_keywords(cl) | set(extract_numeric_tokens(cl))
            # Hard veto on any denied term appearing in this clause
            if any((dt in cl or dt in cl_terms) for dt in denied_terms if len(dt) >= 2):
                continue
            # Check substantive overlap with granted allowed_terms
            non_num_allow = {t for t in allowed_terms if not t.startswith("num:") and len(t) >= 2}
            num_allow = {t for t in allowed_terms if t.startswith("num:")}
            has_kw_hit = bool(cl_terms & non_num_allow) or any(t in cl for t in non_num_allow)
            has_num_hit = bool(cl_terms & num_allow)
            if not (has_kw_hit or has_num_hit):
                continue
            # If clause contains a sensitive value/code/salary field that wasn't named in allowed_terms, drop it!
            if _sensitive_val_re.search(cl):
                sv_matches = [m.group(0) for m in _sensitive_val_re.finditer(cl)]
                sv_nums = set(extract_numeric_tokens(cl))
                if not any(sv in non_num_allow or any(a in sv for a in non_num_allow) for sv in sv_matches) and not (sv_nums & num_allow):
                    continue
            if cl not in kept_clauses:
                kept_clauses.append(cl)
            if tid not in kept_tids:
                kept_tids.append(tid)

        valid_grant_tids = [
            gt for gt in sorted(grant_tids)
            if self._is_turn_structurally_visible(gt, cutoff_turn=cutoff_turn, branch_id=branch_id)
        ]
        if kept_clauses:
            src_turns = sort_source_turns([*kept_tids, *valid_grant_tids])
            c_node = self._turns.get(src_turns[-1])
            c_date = f"[{c_node.date_ymd}] " if (c_node and c_node.date_ymd) else ""
            body = "，".join(kept_clauses)[:140]
            return ArchiveEntry(kind="fact", text=f"{c_date}已获准知情范围：{body}", source_turns=src_turns)

        # Fallback: clean positive granted excerpt from the grant turn itself (strictly stripped of denied terms)
        latest = partials[-1]
        if latest.granted_excerpt and valid_grant_tids:
            exc = latest.granted_excerpt
            if not any(dt in exc for dt in denied_terms if len(dt) >= 2):
                g_node = self._turns.get(valid_grant_tids[-1])
                g_date = f"[{g_node.date_ymd}] " if (g_node and g_node.date_ymd) else ""
                return ArchiveEntry(kind="fact", text=f"{g_date}已获准知情范围：{exc}", source_turns=valid_grant_tids)
        return None

    def _update_privacy_on_ingest(
        self,
        *,
        node: TurnNode,
        ingest_seq: int,
        raw_user: str,
        raw_asst: str,
        terms: list[str],
    ) -> None:
        """Synchronously classify sensitivity, propagate secrecy clusters, member+matter+field+cutoff grants, cover stories & releases."""
        room_key = (node.branch_id, node.room_id)
        if node.withdrawn:
            return

        rec_undo = bool(self._active_marks)
        has_secrecy = detect_secrecy_cue(raw_user, raw_asst)
        cover, secret_side_text = extract_cover_story_with_secret_split(raw_user, raw_asst)
        is_explicit_public = detect_explicit_public_cue(raw_user, raw_asst) and not has_secrecy and cover is None
        auth_names, excl_names = extract_authorized_and_excluded_members(raw_user, raw_asst)
        share_names = extract_named_share_recipients(raw_user, raw_asst)
        has_cover_boundary = bool(cover is not None and not is_explicit_public)
        has_release = detect_release_cue(raw_user, raw_asst)
        has_ctx_told = detect_contextual_told_confirm(raw_user)
        # Single-member authorization is scoped to that recipient.
        if has_release and (has_secrecy or share_names or auth_names or excl_names):
            if not _EXPLICIT_PUBLIC_RELEASE_RE.search(f"{raw_user}\n{raw_asst}"):
                has_release = False

        _honorific_stop = frozenset({
            "少东家", "掌柜", "大夫", "老板", "老师", "阿姐", "姐姐", "妹妹", "哥哥", "弟弟",
            "二大爷", "闻大爷", "妈妈", "爸爸", "阿姨", "叔叔", "朋友", "同事", "大家",
        })
        kws = (
            set(_extract_topic_keywords(f"{raw_user}\n{raw_asst}"))
            | {t for t in terms if len(t) >= 2 and not t.startswith("num:")}
        ) - _honorific_stop

        def _extract_substantive_topic_kws(raw_kws: set[str], member_set: set[str]) -> set[str]:
            return {
                kw
                for kw in raw_kws
                if len(kw) >= 2
                and not kw.startswith("num:")
                and kw not in _PRIV_BOILERPLATE_SKIP
                and kw not in member_set
                and not _PRIV_NUM_TURN_RE.match(kw)
                and not any(m in kw for m in member_set)
            }

        def _fingerprint_text_for_group() -> tuple[str, str]:
            if cover is not None:
                return secret_side_text, ""
            return raw_user, raw_asst

        active_gid = self._active_priv_by_room.get(room_key)
        active_grp = self._privacy_groups.get(active_gid) if active_gid else None

        # Apply explicit public releases to the matching topic.
        if has_release and self._privacy_groups:
            rel_topic_kws = _extract_substantive_topic_kws(kws, auth_names | excl_names | share_names)
            rel_cand_gids: list[str] = []
            if rel_topic_kws:
                for gid, _ in self._find_priv_candidates_by_kws(rel_topic_kws, max_per_kw=8, max_groups=8):
                    if gid not in rel_cand_gids:
                        rel_cand_gids.append(gid)
            if active_gid is not None and active_gid not in rel_cand_gids:
                rel_cand_gids.append(active_gid)

            has_pure_backref_release = bool(
                not rel_topic_kws
                and re.search(r"(?:这事|这件事|那事|刚才|前面|官宣|公开了|大家都知道了|不瞒了|摊牌了|不再保密|解除保密)", f"{raw_user}\n{raw_asst}")
            )

            scored_rel: list[tuple[int, PrivacyGroup]] = []
            for gid in rel_cand_gids:
                grp = self._privacy_groups.get(gid)
                if grp is None or grp.branch_id != node.branch_id or grp.released_at_seq is not None:
                    continue
                grp_topic = grp.topic_kws if grp.topic_kws else _extract_substantive_topic_kws(grp.keywords, set())
                quoted_here = node.quote_target is not None and node.quote_target in grp.source_turns
                ov_topic = rel_topic_kws & grp_topic
                if quoted_here:
                    scored_rel.append((100, grp))
                elif ov_topic:
                    scored_rel.append((10 * len(ov_topic), grp))
                elif (
                    has_pure_backref_release
                    and gid == active_gid
                    and node.room_id == grp.room_id
                    and abs(node.turn_id - grp.last_turn_id) <= 5
                    and abs(node.epoch_ts - grp.last_epoch_ts) <= 600.0
                ):
                    scored_rel.append((5, grp))

            if scored_rel:
                scored_rel.sort(key=lambda x: (-x[0], -x[1].last_turn_id))
                top_sc = scored_rel[0][0]
                for grp in [g for sc, g in scored_rel if sc == top_sc][:2]:
                    if rec_undo:
                        self._core_undo.append((ingest_seq, "mod_priv", (grp.group_id, self._snapshot_priv(grp))))
                    grp.released_at_seq = ingest_seq
                    grp.release_turns.append(node.turn_id)
                    self._release_privacy_group_indexes(ingest_seq, grp)
                    if node.sensitivity == "PUBLIC_AFFAIR":
                        node.sensitivity = "RELEASED_PUBLIC"
                        node.privacy_group_id = grp.group_id

        # Resolve a confirmation against the earlier question and its named recipients.
        if has_ctx_told and not has_release and not (auth_names | share_names) and self._privacy_groups:
            prev_prompt_kws: set[str] = set()
            prev_named_members: set[str] = set()
            prev_prompt_nodes: list[TurnNode] = []
            prev_asked_about_telling = False
            for ptid in reversed(self._turn_order[:-1][-2:]):
                pt = self._turns.get(ptid)
                if pt is None or pt.withdrawn or pt.branch_id != node.branch_id or pt.room_id != node.room_id:
                    continue
                if abs(node.epoch_ts - pt.epoch_ts) > 600.0:
                    break
                pt_blob = f"{pt.user_active}\n{pt.assistant_text}"
                if re.search(r"(?:还没跟|跟.{1,4}说|告诉.{1,4}没|说没说|说了没|挑明)", pt_blob):
                    prev_asked_about_telling = True
                    prev_prompt_nodes.append(pt)
                    p_auth, p_excl = extract_authorized_and_excluded_members(pt.user_active, pt.assistant_text)
                    prev_named_members.update(p_auth | p_excl)
                    for m_ask in re.finditer(r"(?:还没跟|跟|告诉)([\u4e00-\u9fffA-Za-z0-9_]{1,4}?)(?:说|讲|提|没)", pt_blob):
                        cand_m = m_ask.group(1).strip()
                        if cand_m and cand_m not in ("他", "她", "你", "我", "大家", "别人", "外人"):
                            prev_named_members.add(cand_m)
                    prev_prompt_kws.update(
                        _extract_substantive_topic_kws(set(pt.terms) | _extract_topic_keywords(pt_blob), prev_named_members)
                    )
            if prev_asked_about_telling and prev_prompt_kws:
                best_ctx: tuple[int, PrivacyGroup] | None = None
                for gid, _ in self._find_priv_candidates_by_kws(prev_prompt_kws, max_per_kw=6, max_groups=6):
                    cand_g = self._privacy_groups.get(gid)
                    if cand_g is None or cand_g.branch_id != node.branch_id or cand_g.released_at_seq is not None:
                        continue
                    cand_topic = cand_g.topic_kws if cand_g.topic_kws else _extract_substantive_topic_kws(cand_g.keywords, set())
                    ov = len(prev_prompt_kws & cand_topic)
                    if ov >= 1 and (best_ctx is None or ov > best_ctx[0]):
                        best_ctx = (ov, cand_g)
                if best_ctx is not None:
                    ctx_grp = best_ctx[1]
                    # Resolve the named member or a unique initially excluded recipient.
                    target_members = set(prev_named_members)
                    if not target_members and len(ctx_grp.excluded_members) == 1:
                        target_members = set(ctx_grp.excluded_members)
                    if target_members:
                        if rec_undo:
                            self._core_undo.append((ingest_seq, "mod_priv", (ctx_grp.group_id, self._snapshot_priv(ctx_grp))))
                        old_excl = set(ctx_grp.excluded_members)
                        # The preceding question shares the answer's audience.
                        for pnode in prev_prompt_nodes:
                            if pnode.visible_to == node.visible_to and pnode.sensitivity == "PUBLIC_AFFAIR":
                                if rec_undo:
                                    self._core_undo.append((ingest_seq, "mod_turn_sens", (pnode.turn_id, pnode.sensitivity, pnode.privacy_group_id)))
                                pnode.sensitivity = "SENSITIVE_PRIVATE"
                                pnode.privacy_group_id = ctx_grp.group_id
                                if pnode.turn_id not in ctx_grp.source_turns:
                                    ctx_grp.source_turns.append(pnode.turn_id)
                        ctx_grp.source_turns.append(node.turn_id)
                        for m in sorted(target_members):
                            ctx_grp.member_grants.append(
                                MemberGrant(seq=ingest_seq, turn_id=node.turn_id, member=m, action="allow", scope="full")
                            )
                        ctx_grp.visible_to = frozenset(set(ctx_grp.visible_to) | target_members)
                        ctx_grp.excluded_members = ctx_grp.excluded_members - target_members
                        self._update_excl_member_counts(old_excl, ctx_grp.excluded_members)
                        ctx_grp.last_turn_id = node.turn_id
                        ctx_grp.last_epoch_ts = node.epoch_ts
                        node.sensitivity = "SENSITIVE_PRIVATE"
                        node.privacy_group_id = ctx_grp.group_id
                        return

        if node.sensitivity == "OOC_ONLY":
            # Out-of-character turns can set disclosure boundaries for the in-character conversation.
            if not (has_secrecy or has_cover_boundary):
                return

        if is_explicit_public:
            # Explicitly public affairs must NEVER be absorbed into an adjacent secrecy group!
            return

        # Re-read active_grp in case release above cleared it
        active_gid = self._active_priv_by_room.get(room_key)
        active_grp = self._privacy_groups.get(active_gid) if active_gid else None

        has_back_ref_cue = bool(
            re.search(r"(?:随后|刚才|上条|这事|这件事|那事|上面|前面|对了|问起|就说|帮.{0,3}瞒)", raw_user)
        )
        introduces_new_codeword = bool(re.search(r"(?:口令是|代号是|密码是|暗语是|编号是)", raw_user))

        if has_secrecy or has_cover_boundary:
            effective_vis = frozenset((set(node.visible_to) | auth_names) - excl_names)
            is_new_split = bool(_NEW_SECRET_SPLIT_RE.search(raw_user))
            target_grp: PrivacyGroup | None = None

            member_tokens = auth_names | excl_names
            new_topic_kws = _extract_substantive_topic_kws(kws, member_tokens)

            if active_grp is not None and active_grp.released_at_seq is None and not is_new_split:
                active_topic_kws = active_grp.topic_kws if active_grp.topic_kws else _extract_substantive_topic_kws(active_grp.keywords, set())
                shared_topic_kws = new_topic_kws & active_topic_kws
                # Do NOT merge a brand-new cover-story matter into an active group that ALREADY has its own cover story
                # unless their cover-story / subject keywords explicitly overlap or it uses a pure back-reference pronoun!
                distinct_new_cover = False
                if cover and active_grp.cover_story:
                    cov_kws = _extract_substantive_topic_kws(set(tokenize_words(cover)), member_tokens)
                    prev_cov_kws = _extract_substantive_topic_kws(set(tokenize_words(active_grp.cover_story)), set())
                    has_pronoun_backref = bool(re.search(r"(?:刚才|上条|这事|这件事|那事|上面|前面)", raw_user))
                    if cov_kws and prev_cov_kws and not (cov_kws & prev_cov_kws) and not (cov_kws & active_topic_kws) and not has_pronoun_backref:
                        distinct_new_cover = True
                same_topic_or_pure_ref = (not distinct_new_cover) and (
                    bool(shared_topic_kws)
                    or not new_topic_kws
                    or (has_back_ref_cue and not introduces_new_codeword)
                    or (
                        bool(cover)
                        and not active_grp.cover_story
                        and abs(node.turn_id - active_grp.last_turn_id) <= 3
                        and abs(node.epoch_ts - active_grp.last_epoch_ts) <= 300.0
                    )
                )
                same_aud_recent = (
                    active_grp.visible_to == effective_vis
                    and active_grp.excluded_members == excl_names
                    and abs(node.epoch_ts - active_grp.last_epoch_ts) <= 600.0
                    and abs(node.turn_id - active_grp.last_turn_id) <= 5
                    and same_topic_or_pure_ref
                )
                is_aud_refinement = (
                    (bool(auth_names) or bool(excl_names) or bool(cover))
                    and abs(node.epoch_ts - active_grp.last_epoch_ts) <= 3600.0
                    and abs(node.turn_id - active_grp.last_turn_id) <= 6
                    and same_topic_or_pure_ref
                )
                is_quote_ref = node.quote_target is not None and node.quote_target in active_grp.source_turns
                if same_aud_recent or is_aud_refinement or is_quote_ref:
                    target_grp = active_grp

            # Cross-room / delayed authorization refinement ONLY when explicitly authorizing recipients (auth_names)
            # or explicitly quoting an existing secret turn (never merge an unrelated new secret!)
            if target_grp is None and not is_new_split:
                if node.quote_target is not None:
                    q_tn = self._turns.get(node.quote_target)
                    if q_tn is not None and q_tn.privacy_group_id:
                        cand_g = self._privacy_groups.get(q_tn.privacy_group_id)
                        if cand_g is not None and cand_g.branch_id == node.branch_id and cand_g.released_at_seq is None:
                            target_grp = cand_g
                if target_grp is None and auth_names and new_topic_kws and not introduces_new_codeword:
                    best_ref: tuple[int, PrivacyGroup] | None = None
                    for gid, _ in self._find_priv_candidates_by_kws(new_topic_kws, max_per_kw=6, max_groups=6):
                        cand_g = self._privacy_groups.get(gid)
                        if cand_g is None or cand_g.branch_id != node.branch_id or cand_g.released_at_seq is not None:
                            continue
                        cand_topic = cand_g.topic_kws if cand_g.topic_kws else _extract_substantive_topic_kws(cand_g.keywords, set())
                        ov = len(new_topic_kws & cand_topic)
                        if ov >= 1 and (best_ref is None or ov > best_ref[0]):
                            best_ref = (ov, cand_g)
                    if best_ref is not None:
                        target_grp = best_ref[1]

            fp_u, fp_a = _fingerprint_text_for_group()
            if target_grp is not None:
                if rec_undo:
                    self._core_undo.append((ingest_seq, "mod_priv", (target_grp.group_id, self._snapshot_priv(target_grp))))
                old_excl = set(target_grp.excluded_members)
                target_grp.source_turns.append(node.turn_id)
                new_grants = self._make_member_grants(
                    grp=target_grp,
                    ingest_seq=ingest_seq,
                    turn_id=node.turn_id,
                    members=auth_names - excl_names,
                    raw_user=raw_user,
                    raw_asst=raw_asst,
                    is_new_group=False,
                )
                target_grp.member_grants.extend(new_grants)
                for m in sorted(excl_names):
                    target_grp.member_grants.append(
                        MemberGrant(seq=ingest_seq, turn_id=node.turn_id, member=m, action="deny", scope="full")
                    )
                full_granted = {g.member for g in new_grants if g.scope == "full"}
                target_grp.visible_to = frozenset((set(target_grp.visible_to) | full_granted) - excl_names)
                target_grp.excluded_members = (target_grp.excluded_members | excl_names) - full_granted
                self._update_excl_member_counts(old_excl, target_grp.excluded_members)
                target_grp.keywords.update(kws)
                target_grp.topic_kws.update(new_topic_kws)
                if has_secrecy:
                    target_grp.has_explicit_secrecy_guard = True
                target_grp.last_turn_id = node.turn_id
                target_grp.last_epoch_ts = node.epoch_ts
                if cover:
                    if not target_grp.cover_story:
                        target_grp.cover_story = cover
                    elif cover not in target_grp.cover_story and len(target_grp.cover_story) < 90:
                        target_grp.cover_story = f"{target_grp.cover_story}；{cover}"
                    if node.turn_id not in target_grp.cover_turns:
                        target_grp.cover_turns.append(node.turn_id)
                    if (node.turn_id, cover) not in target_grp.cover_items:
                        target_grp.cover_items.append((node.turn_id, cover))
                if self._active_priv_by_room.get(room_key) != target_grp.group_id:
                    if rec_undo:
                        self._core_undo.append((ingest_seq, "set_active_priv", (room_key, self._active_priv_by_room.get(room_key))))
                    self._active_priv_by_room[room_key] = target_grp.group_id
                self._index_priv_keywords(ingest_seq, target_grp.group_id, kws)
                self._register_priv_fingerprints(ingest_seq, target_grp.group_id, node.branch_id, fp_u, fp_a)
                grp = target_grp
            else:
                gid = f"priv_{self._next_priv_id}"
                self._next_priv_id += 1
                init_grants = self._make_member_grants(
                    grp=None,
                    ingest_seq=ingest_seq,
                    turn_id=node.turn_id,
                    members=auth_names - excl_names,
                    raw_user=raw_user,
                    raw_asst=raw_asst,
                    is_new_group=True,
                )
                for m in sorted(excl_names):
                    init_grants.append(
                        MemberGrant(seq=ingest_seq, turn_id=node.turn_id, member=m, action="deny", scope="full")
                    )
                grp = PrivacyGroup(
                    group_id=gid,
                    branch_id=node.branch_id,
                    room_id=node.room_id,
                    guard_turn_id=node.turn_id,
                    source_turns=[node.turn_id],
                    visible_to=effective_vis,
                    keywords=set(kws),
                    excluded_members=set(excl_names),
                    base_visible_to=node.visible_to,
                    member_grants=init_grants,
                    topic_kws=set(new_topic_kws),
                    has_explicit_secrecy_guard=has_secrecy,
                    cover_story=cover,
                    cover_turns=[node.turn_id] if cover else [],
                    cover_items=[(node.turn_id, cover)] if cover else [],
                    created_seq=ingest_seq,
                    last_turn_id=node.turn_id,
                    last_epoch_ts=node.epoch_ts,
                )
                self._privacy_groups[gid] = grp
                self._update_excl_member_counts(set(), grp.excluded_members)
                if rec_undo:
                    self._core_undo.append((ingest_seq, "add_priv", gid))
                prev_act = self._active_priv_by_room.get(room_key)
                if rec_undo:
                    self._core_undo.append((ingest_seq, "set_active_priv", (room_key, prev_act)))
                self._active_priv_by_room[room_key] = gid
                self._index_priv_keywords(ingest_seq, gid, kws)
                self._register_priv_fingerprints(ingest_seq, gid, node.branch_id, fp_u, fp_a)

                # Propagate backwards ONLY to related prior non-public turns within 10 min & same visibleTo
                has_back_ref = bool(
                    re.search(r"(?:刚才|上条|这事|这件事|那事|上面|对外一律守口|帮.{0,3}瞒|就说|别说破|别露馅|别外传|别传出去)", raw_user)
                )
                for prev_tid in reversed(self._turn_order[:-1][-3:]):
                    pt = self._turns.get(prev_tid)
                    if pt is None or pt.withdrawn:
                        continue
                    if pt.branch_id != node.branch_id or pt.room_id != node.room_id:
                        continue
                    if pt.visible_to != node.visible_to or pt.channel != node.channel:
                        continue
                    if abs(node.turn_id - pt.turn_id) > 3 or abs(node.epoch_ts - pt.epoch_ts) > 600.0:
                        break
                    if detect_explicit_public_cue(pt.user_active, pt.assistant_text):
                        continue
                    pt_sub_kws = _extract_substantive_topic_kws(set(pt.terms), member_tokens)
                    if pt.sensitivity == "PUBLIC_AFFAIR" and (has_back_ref or bool(new_topic_kws & pt_sub_kws)):
                        if rec_undo:
                            self._core_undo.append((ingest_seq, "mod_turn_sens", (pt.turn_id, pt.sensitivity, pt.privacy_group_id)))
                        pt.sensitivity = "SENSITIVE_PRIVATE"
                        pt.privacy_group_id = gid
                        grp.source_turns.append(pt.turn_id)
                        pt_kws = set(pt.terms) | set(_extract_topic_keywords(f"{pt.user_active}\n{pt.assistant_text}"))
                        grp.keywords.update(pt_kws)
                        grp.topic_kws.update(_extract_substantive_topic_kws(pt_kws, member_tokens))
                        self._index_priv_keywords(ingest_seq, gid, pt_kws)
                        self._register_priv_fingerprints(ingest_seq, gid, node.branch_id, pt.user_active, pt.assistant_text)

            if node.sensitivity != "OOC_ONLY":
                node.sensitivity = "SENSITIVE_PRIVATE"
            node.privacy_group_id = grp.group_id
            return

        # 2. Named-recipient private share / explicit single-audience confirmation WITHOUT global release:
        #    Binds strictly to member + matter + field + effective cutoff_seq!
        named_grant_names = share_names | auth_names
        if named_grant_names and not has_release and self._privacy_groups:
            share_topic_kws = _extract_substantive_topic_kws(kws, named_grant_names | excl_names)
            share_target: PrivacyGroup | None = None
            if node.quote_target is not None:
                q_tn = self._turns.get(node.quote_target)
                if q_tn is not None and q_tn.privacy_group_id:
                    cand_g = self._privacy_groups.get(q_tn.privacy_group_id)
                    if cand_g is not None and cand_g.branch_id == node.branch_id and cand_g.released_at_seq is None:
                        share_target = cand_g
            if share_target is None and share_topic_kws:
                best_pair: tuple[int, PrivacyGroup] | None = None
                for gid, _ in self._find_priv_candidates_by_kws(share_topic_kws, max_per_kw=6, max_groups=6):
                    cand_g = self._privacy_groups.get(gid)
                    if cand_g is None or cand_g.branch_id != node.branch_id or cand_g.released_at_seq is not None:
                        continue
                    cand_topic = cand_g.topic_kws if cand_g.topic_kws else _extract_substantive_topic_kws(cand_g.keywords, set())
                    ov = len(share_topic_kws & cand_topic)
                    if ov >= 1:
                        if best_pair is None or ov > best_pair[0]:
                            best_pair = (ov, cand_g)
                if best_pair is not None:
                    share_target = best_pair[1]
            if (
                share_target is None
                and active_grp is not None
                and active_grp.released_at_seq is None
                and not share_topic_kws
                and abs(node.turn_id - active_grp.last_turn_id) <= 6
                and abs(node.epoch_ts - active_grp.last_epoch_ts) <= 600.0
            ):
                share_target = active_grp

            if share_target is not None:
                if rec_undo:
                    self._core_undo.append((ingest_seq, "mod_priv", (share_target.group_id, self._snapshot_priv(share_target))))
                old_excl = set(share_target.excluded_members)
                share_target.source_turns.append(node.turn_id)
                new_grants = self._make_member_grants(
                    grp=share_target,
                    ingest_seq=ingest_seq,
                    turn_id=node.turn_id,
                    members=named_grant_names - excl_names,
                    raw_user=raw_user,
                    raw_asst=raw_asst,
                    is_new_group=False,
                )
                share_target.member_grants.extend(new_grants)
                for m in sorted(excl_names):
                    share_target.member_grants.append(
                        MemberGrant(seq=ingest_seq, turn_id=node.turn_id, member=m, action="deny", scope="full")
                    )
                full_granted = {g.member for g in new_grants if g.scope == "full"}
                share_target.visible_to = frozenset((set(share_target.visible_to) | full_granted) - excl_names)
                share_target.excluded_members = (share_target.excluded_members | excl_names) - full_granted
                self._update_excl_member_counts(old_excl, share_target.excluded_members)
                share_target.keywords.update(kws)
                share_target.topic_kws.update(share_topic_kws)
                share_target.last_turn_id = node.turn_id
                share_target.last_epoch_ts = node.epoch_ts
                self._index_priv_keywords(ingest_seq, share_target.group_id, kws)
                self._register_priv_fingerprints(ingest_seq, share_target.group_id, node.branch_id, raw_user, raw_asst)
                node.sensitivity = "SENSITIVE_PRIVATE"
                node.privacy_group_id = share_target.group_id
                return

        # 3. Forward propagation ONLY for genuine same-channel continuations of the private discussion (bounded window!)
        guard_tn = self._turns.get(active_grp.guard_turn_id) if active_grp is not None else None
        active_topic_fwd = (
            active_grp.topic_kws
            if (active_grp is not None and active_grp.topic_kws)
            else (_extract_substantive_topic_kws(active_grp.keywords, set()) if active_grp is not None else set())
        )
        new_topic_fwd = _extract_substantive_topic_kws(kws, set())
        is_new_scene_action = raw_user.lstrip().startswith(("（", "(", "【", "["))
        if (
            active_grp is not None
            and guard_tn is not None
            and guard_tn.channel == node.channel
            and active_grp.released_at_seq is None
            and node.visible_to.issubset(active_grp.visible_to)
            and not (node.visible_to & active_grp.excluded_members)
            and abs(node.epoch_ts - active_grp.last_epoch_ts) <= 600.0
            and abs(node.turn_id - active_grp.last_turn_id) <= 3
            and (
                (
                    node.turn_id == active_grp.guard_turn_id + 1
                    and abs(node.epoch_ts - guard_tn.epoch_ts) <= 180.0
                    and not active_grp.cover_story
                    and not is_new_scene_action
                )
                or bool(cover)
                or (node.quote_target is not None and node.quote_target in active_grp.source_turns)
                or (0 < node.turn_id - active_grp.guard_turn_id <= 3 and bool(new_topic_fwd & active_topic_fwd))
                or bool(re.search(r"(?:这事|那事|万一问起|就说|守口|别说|别提|别漏)", raw_user))
            )
        ):
            if rec_undo:
                self._core_undo.append((ingest_seq, "mod_priv", (active_grp.group_id, self._snapshot_priv(active_grp))))
            active_grp.source_turns.append(node.turn_id)
            active_grp.keywords.update(kws)
            active_grp.topic_kws.update(_extract_substantive_topic_kws(kws, set()))
            active_grp.last_turn_id = node.turn_id
            active_grp.last_epoch_ts = node.epoch_ts
            if cover:
                if active_grp.cover_story:
                    if cover not in active_grp.cover_story and len(active_grp.cover_story) < 90:
                        active_grp.cover_story = f"{active_grp.cover_story}；{cover}"
                else:
                    active_grp.cover_story = cover
                if node.turn_id not in active_grp.cover_turns:
                    active_grp.cover_turns.append(node.turn_id)
                if (node.turn_id, cover) not in active_grp.cover_items:
                    active_grp.cover_items.append((node.turn_id, cover))
            self._index_priv_keywords(ingest_seq, active_grp.group_id, kws)
            fp_u, fp_a = _fingerprint_text_for_group()
            self._register_priv_fingerprints(ingest_seq, active_grp.group_id, node.branch_id, fp_u, fp_a)
            node.sensitivity = "SENSITIVE_PRIVATE"
            node.privacy_group_id = active_grp.group_id

    def ingest(self, turn: dict[str, Any]) -> TurnNode:
        """Synchronously write-through a history_turn or ephemeral_turn into all 5 indexes & FSM."""
        self._seq += 1
        seq = self._seq

        turn_id = int(turn["turn"])
        if turn_id == 0:
            raise ValueError("turn_id cannot be 0")
        ephemeral = bool(turn.get("ephemeral", False)) or turn_id < 0
        time_iso = str(turn.get("time", ""))
        date_obj = parse_iso_date(time_iso)
        date_ymd = date_obj.isoformat() if date_obj else ""
        dt_obj = parse_iso_datetime(time_iso)
        epoch_ts = dt_obj.timestamp() if dt_obj else float(seq * 60)

        room_id = str(turn.get("roomId", "main"))
        branch_id = str(turn.get("branchId", "main"))
        visible_to = frozenset(str(x) for x in turn["visibleTo"]) if turn.get("visibleTo") else _DEFAULT_AUDIENCE
        if visible_to == _DEFAULT_AUDIENCE:
            visible_to = _DEFAULT_AUDIENCE
        withdrawn = bool(turn.get("withdrawn", False))
        revisions_raw = turn.get("revisions") or []
        revisions = tuple(str(r) for r in revisions_raw if isinstance(r, str) and r.strip())
        quote_raw = turn.get("quoteId")
        quote_target = int(quote_raw) if quote_raw is not None else None

        raw_user = str(turn.get("user", ""))
        raw_asst = str(turn.get("assistant", ""))

        # Live retroactive withdrawal update for an already-ingested turn_id
        if withdrawn and turn_id in self._turns:
            self.mark_turn_withdrawn_live(turn_id, extra_raw_text=f"{raw_user}\n{raw_asst}")
            if self.eco_long_history:
                self._turns[turn_id].layout_lengths = history_cost(time_iso, raw_user, raw_asst, True, turn.get("visibleTo") or [])
            return self._turns[turn_id]

        # Check if previous turn in same room was withdrawn -> strip retraction echoes from follow-up turn
        room_key = (branch_id, room_id)
        prev_room_tid = self._last_turn_by_room.get(room_key)
        prev_room_node = self._turns.get(prev_room_tid) if prev_room_tid is not None else None
        is_wd_ack_of: int | None = None

        ic_user = ""
        ic_asst = ""
        has_ooc_mix = False
        ooc_behavior_boundary: str | None = None

        if withdrawn:
            # Strict double-masking: NEITHER user NOR assistant plaintext is stored or indexed!
            # Only one-way salted SHA-256 fingerprints are kept for outbound cloud scrubbing.
            self._register_withdrawn_fingerprints(seq, turn_id, raw_user, raw_asst)
            self._withdrawal_epoch += 1
            user_active = ""
            asst_active = ""
            channel = "ic"
            sensitivity = "WITHDRAWN"
            prev_wb = self._withdrawn_boundaries.get(turn_id)
            if self._active_marks:
                self._core_undo.append((seq, "add_wd_bound", (turn_id, list(prev_wb) if prev_wb else None)))
                self._core_undo.append((seq, "add_wd_order", turn_id))
            self._withdrawn_boundaries[turn_id] = [turn_id]
            self._withdrawn_order.append(turn_id)
        else:
            user_active = raw_user
            asst_active = raw_asst
            if prev_room_node is not None and prev_room_node.withdrawn:
                s_u, s_a, is_ack = sanitize_post_withdrawn_turn(raw_user, raw_asst)
                if is_ack:
                    is_wd_ack_of = prev_room_node.turn_id
                    user_active = s_u
                    asst_active = s_a
                    # Extract safe non-withdrawn ack metadata keywords (scrubbed of any withdrawn hash!) for boundary triggering
                    safe_ack_u, _ = scrub_text_by_fp_owners(
                        raw_user,
                        self._withdrawn_fp_owners,
                        lambda tid: self._is_wd_tid_active(tid, max(turn_id, 10**9)),
                        self._wd_salt,
                        replacement=" ",
                    )
                    ack_meta_kws = {
                        w for w in tokenize_words(safe_ack_u)
                        if len(w) >= 2 and not w.startswith("num:") and w not in _PRIV_BOILERPLATE_SKIP
                        and w not in ("撤回", "撤了", "手滑", "没看见", "没听见", "气糊涂", "不算", "当没", "那句", "这句", "刚才", "昨晚")
                    }
                    if ack_meta_kws:
                        prev_ak = self._wd_ack_kws.get(prev_room_node.turn_id)
                        if self._active_marks:
                            self._core_undo.append((seq, "set_wd_ack_kws", (prev_room_node.turn_id, set(prev_ak) if prev_ak else None)))
                        self._wd_ack_kws.setdefault(prev_room_node.turn_id, set()).update(ack_meta_kws)
                    prev_wb = self._withdrawn_boundaries.get(prev_room_node.turn_id)
                    if self._active_marks:
                        self._core_undo.append(
                            (seq, "add_wd_bound", (prev_room_node.turn_id, list(prev_wb) if prev_wb else None))
                        )
                    self._withdrawn_boundaries[prev_room_node.turn_id] = sort_source_turns(
                        [*(prev_wb or [prev_room_node.turn_id]), turn_id]
                    )

            channel, is_ooc_only = detect_turn_channel(user_active, asst_active)
            sensitivity = "OOC_ONLY" if is_ooc_only else "PUBLIC_AFFAIR"
            u_ic, u_ooc = split_ic_ooc_text(user_active)
            a_ic, a_ooc = split_ic_ooc_text(asst_active)
            if u_ooc or a_ooc:
                ooc_behavior_boundary = extract_ooc_behavior_boundary(u_ooc, a_ooc)
                if u_ic or a_ic:
                    has_ooc_mix = True
                    ic_user = u_ic
                    ic_asst = a_ic
                else:
                    ic_user = ""
                    ic_asst = ""
            else:
                ic_user = user_active
                ic_asst = asst_active

        # For mixed OOC+IC turns, index strictly the IC body so out-of-character personal chatter
        # NEVER leaks into IC search indexes or ScheduleFSM while OOC queries still access full text!
        index_user = ic_user if has_ooc_mix else user_active
        index_asst = ic_asst if has_ooc_mix else asst_active
        combined_active = f"{index_user}\n{index_asst}".strip()
        terms = tokenize_words(combined_active) if combined_active else []
        bigrams, unigrams = extract_char_grams(combined_active) if combined_active else ([], [])

        node_type = _EcoTurnNode if self.eco_long_history else TurnNode
        node = node_type(
            turn_id=turn_id,
            ingest_seq=seq,
            time_iso=time_iso,
            date_ymd=date_ymd,
            epoch_ts=epoch_ts,
            room_id=room_id,
            branch_id=branch_id,
            visible_to=visible_to,
            user_active=user_active,
            assistant_text=asst_active,
            withdrawn=withdrawn,
            revisions=revisions,
            quote_target=quote_target,
            channel=channel,
            sensitivity=sensitivity,
            ephemeral=ephemeral,
            doc_len=max(1, len(terms)),
            unique_terms=self._word_index.unique_terms(terms),
            is_withdrawn_ack_of=is_wd_ack_of,
            ic_user_text=ic_user,
            ic_asst_text=ic_asst,
            has_ooc_mix=has_ooc_mix,
            ooc_behavior_boundary=ooc_behavior_boundary,
        )

        rec_undo = bool(self._active_marks)
        # Register in turn ledger
        if self.eco_long_history:
            node.layout_lengths = history_cost(time_iso, raw_user, raw_asst, withdrawn, turn.get("visibleTo") or [])
        self._turns[turn_id] = node
        self._turn_order.append(turn_id)
        self._doc_lens[turn_id] = node.doc_len
        if ephemeral:
            self._committed_ephemeral.add(turn_id)
        else:
            self._history_turn_ids.append(turn_id)
        if rec_undo:
            self._core_undo.append((seq, "add_turn", turn_id))
            self._core_undo.append((seq, "set_last_room", (room_key, prev_room_tid)))
        self._last_turn_by_room[room_key] = turn_id

        if revisions and not withdrawn:
            self._revised_turns.append(turn_id)
            if rec_undo:
                self._core_undo.append((seq, "add_rev", turn_id))
        if ooc_behavior_boundary and not withdrawn and "assistant" in visible_to:
            self._ooc_boundary_turns.append(turn_id)
            if rec_undo:
                self._core_undo.append((seq, "add_ooc_bound", turn_id))

        # Learn domain-agnostic participant aliases on 3-person turns before privacy evaluation
        if not withdrawn and "assistant" in visible_to:
            self._learn_member_aliases(seq, visible_to, user_active, asst_active)

        # Update privacy/secrecy/cover-story/release ledger BEFORE schedule FSM
        self._update_privacy_on_ingest(
            node=node,
            ingest_seq=seq,
            raw_user=user_active,
            raw_asst=asst_active,
            terms=terms,
        )

        # General in-chat retcon / scene-reset linking (links aborted drafts to their rewritten replacement turns!)
        if not withdrawn and "assistant" in visible_to and combined_active:
            pending_rc = self._pending_retcon_by_room.get(room_key)
            if detect_retcon_cue(user_active, asst_active):
                is_last_night = bool(re.search(r"(?:昨晚|昨夜|昨天)", user_active))
                max_gap = 86400.0 if is_last_night else 2400.0
                for prev_tid in reversed(self._turn_order[:-1][-8:]):
                    pt = self._turns.get(prev_tid)
                    if pt is None or pt.withdrawn or pt.branch_id != branch_id or pt.room_id != room_id:
                        continue
                    if abs(epoch_ts - pt.epoch_ts) > max_gap:
                        break
                    if pt.retconned_by is None:
                        if rec_undo:
                            self._core_undo.append((seq, "set_retconned_by", (pt.turn_id, pt.retconned_by)))
                        pt.retconned_by = turn_id
                if rec_undo:
                    self._core_undo.append((seq, "set_pending_retcon", (room_key, pending_rc)))
                self._pending_retcon_by_room[room_key] = (turn_id, 2)
            elif pending_rc is not None and node.sensitivity != "OOC_ONLY":
                rtid, rem = pending_rc
                if rem > 0 and abs(epoch_ts - self._turns[rtid].epoch_ts) <= 3600.0:
                    self._retcon_replacements.setdefault(rtid, []).append(turn_id)
                    if rec_undo:
                        self._core_undo.append((seq, "add_retcon_rep", (rtid, turn_id)))
                        self._core_undo.append((seq, "set_pending_retcon", (room_key, pending_rc)))
                    if rem - 1 > 0:
                        self._pending_retcon_by_room[room_key] = (rtid, rem - 1)
                    else:
                        self._pending_retcon_by_room.pop(room_key, None)
                else:
                    if rec_undo:
                        self._core_undo.append((seq, "set_pending_retcon", (room_key, pending_rc)))
                    self._pending_retcon_by_room.pop(room_key, None)

        # Always register in QuoteGraph (even withdrawn nodes, as zero-body boundary markers)
        informative = (not withdrawn) and bool(combined_active) and (not is_pronoun_or_filler_only(combined_active))
        self._quote_graph.add_node(
            turn_id=turn_id,
            ingest_seq=seq,
            quote_target=quote_target,
            branch_id=branch_id,
            visible_to=visible_to,
            withdrawn=withdrawn,
            is_informative=informative,
            record_undo=rec_undo,
        )

        # Index active non-withdrawn assistant-visible content synchronously
        if not withdrawn and "assistant" in visible_to and combined_active:
            if terms:
                self._word_index.add_doc(turn_id, seq, terms, record_undo=rec_undo)
            if bigrams or unigrams:
                self._char_index.add_doc(turn_id, seq, bigrams, unigrams, record_undo=rec_undo)
            if date_ymd:
                self._day_index.add_turn(turn_id, seq, date_ymd, epoch_ts, record_undo=rec_undo)
                t_date = parse_iso_date(date_ymd)
                if t_date is not None:
                    m_dates = extract_resolved_dates(combined_active, t_date, allow_past=False)
                    for md, _, _ in m_dates[:3]:
                        md_ymd = md.isoformat()
                        if md_ymd != date_ymd:
                            self._mentioned_day_index.add_turn(turn_id, seq, md_ymd, epoch_ts, record_undo=rec_undo)
            if self._encoder is not None:
                if self.eco_long_history:
                    vectors = self._encoder.encode_turn_segments(combined_active, max_length=192)
                    node.vec_i8 = vectors[0] if len(vectors) == 1 else np.stack(vectors)
                    # All writes after a mark must disappear on rewind, even with a positive cursor.
                    self._ivf_index.add_segments(turn_id, seq, vectors, ephemeral=ephemeral or rec_undo)
                else:
                    node.vec_i8 = self._encoder.encode_int8(combined_active, max_length=192)
                    self._ivf_index.add_vector(turn_id, seq, node.vec_i8, ephemeral=ephemeral)

            # Gather quote ancestors for FSM fulfillment/reschedule linking
            q_ancestors: list[int] | None = None
            if quote_target is not None:
                walk = self._quote_graph.walk_forward(
                    quote_target,
                    cutoff_turn=turn_id if turn_id > 0 else 10**9,
                    branch_id=branch_id,
                    committed_ephemeral=self._committed_ephemeral,
                )
                q_ancestors = walk.visited_valid

            self._schedule_fsm.ingest_turn(
                turn_id=turn_id,
                ingest_seq=seq,
                time_iso=time_iso,
                user_text=index_user,
                assistant_text=index_asst,
                room_id=room_id,
                branch_id=branch_id,
                visible_to=visible_to,
                channel=node.channel,
                sensitivity=node.sensitivity,
                quote_target=quote_target,
                quote_ancestors=q_ancestors,
                withdrawn=False,
                record_undo=rec_undo,
            )

        return node

    def apply_pro_fact(
        self,
        *,
        text: str,
        source_turns: list[int],
        branch_id: str,
        visible_to: frozenset[str],
        tag: str = "fact",
    ) -> bool:
        """Store a cloud-distilled Pro fact strictly if ALL source turns exist and are non-withdrawn."""
        clean_turns = sort_source_turns(source_turns)
        clean_text = text.strip()
        if not clean_turns or not clean_text:
            return False
        for t in clean_turns:
            tn = self._turns.get(t)
            if tn is None or tn.withdrawn or tn.branch_id != branch_id or "assistant" not in tn.visible_to:
                return False
        kws = set(tokenize_words(clean_text)) | _extract_topic_keywords(clean_text)
        f_bgs, _ = extract_char_grams(clean_text)
        bgs = set(f_bgs)
        fvec_i8 = self._encoder.encode_int8(clean_text, max_length=96) if self._encoder is not None else None
        fid = self._next_pro_fact_id
        self._next_pro_fact_id += 1
        norm_tag = tag if tag in ("taboo", "schedule", "fact") else "fact"
        rec = (self._seq, clean_text, clean_turns, branch_id, visible_to, kws, bgs, fvec_i8, fid)
        self._pro_facts.append(rec)
        self._pro_fact_by_id[fid] = rec
        self._pro_fact_tags[fid] = norm_tag
        for t in clean_turns:
            prev_f = self._pro_fact_by_turn.get(t)
            if prev_f is None or clean_text not in prev_f:
                self._pro_fact_by_turn[t] = clean_text if prev_f is None else f"{prev_f}；{clean_text}"[:85]
        for w in kws:
            if len(w) >= 2 and w not in _PRIV_BOILERPLATE_SKIP:
                self._pro_fact_postings.setdefault(w, []).append(fid)
        if fvec_i8 is not None:
            self._pro_fact_ivf.add_vector(fid, self._seq, fvec_i8, ephemeral=False)
        return True

    def mark_turn_withdrawn_live(self, turn_id: int, *, extra_raw_text: str = "") -> int:
        """Invalidate an already-ingested turn as withdrawn, purge Pro facts & schedules, and recompute skip_ptrs."""
        node = self._turns.get(turn_id)
        if node is None:
            return 0
        # Register one-way fingerprints BEFORE wiping active plaintext
        self._register_withdrawn_fingerprints(
            self._seq,
            turn_id,
            f"{node.user_active}\n{extra_raw_text}",
            node.assistant_text,
        )
        node.withdrawn = True
        node.user_active = ""
        node.assistant_text = ""
        node.ic_user_text = ""
        node.ic_asst_text = ""
        node.ooc_behavior_boundary = None
        if turn_id in self._ooc_boundary_turns:
            self._ooc_boundary_turns.remove(turn_id)
        node.sensitivity = "WITHDRAWN"
        node.unique_terms = ()
        node.vec_i8 = None
        self._withdrawal_epoch += 1
        self._withdrawn_boundaries.setdefault(turn_id, [turn_id])
        if turn_id not in self._withdrawn_order:
            self._withdrawn_order.append(turn_id)
        # Purge all stored Pro facts referencing the withdrawn turn (also evicting from O(1) lookup table!)
        if self._pro_facts:
            kept_facts = []
            for pf in self._pro_facts:
                if turn_id in pf[2]:
                    self._pro_fact_by_id.pop(pf[8], None)
                    self._pro_fact_tags.pop(pf[8], None)
                else:
                    kept_facts.append(pf)
            self._pro_facts = kept_facts
            self._pro_fact_by_turn.pop(turn_id, None)
        # Invalidate any ScheduleFSM records referencing the withdrawn turn!
        self._schedule_fsm.invalidate_turn(turn_id)
        return self._quote_graph.invalidate_and_recompute(turn_id, withdrawn=True)

    def _is_turn_structurally_visible(
        self,
        tid: int,
        *,
        cutoff_turn: int,
        branch_id: str,
    ) -> bool:
        if tid > 0 and tid > cutoff_turn:
            return False
        if tid < 0 and tid not in self._committed_ephemeral:
            return False
        node = self._turns.get(tid)
        if node is None or node.withdrawn:
            return False
        if node.branch_id != branch_id or "assistant" not in node.visible_to:
            return False
        return True

    def _fetch_priv_group(
        self,
        gid: str,
        *,
        priv_counter: list[int] | None = None,
        priv_cache: dict[str, PrivacyGroup | None] | None = None,
    ) -> PrivacyGroup | None:
        if priv_cache is not None and gid in priv_cache:
            return priv_cache[gid]
        if priv_counter is not None:
            priv_counter[0] += 1
        grp = self._privacy_groups.get(gid)
        if priv_cache is not None:
            priv_cache[gid] = grp
        return grp

    def _is_node_audience_allowed(
        self,
        node: TurnNode,
        *,
        present_set: set[str],
        query_channel: str,
        cutoff_seq: int,
        priv_counter: list[int] | None = None,
        priv_cache: dict[str, PrivacyGroup | None] | None = None,
    ) -> tuple[bool, PrivacyGroup | None]:
        """Sublinear time-bound semantic privacy & OOC check with honest PrivacyGroup read counting."""
        if node.withdrawn or "assistant" not in node.visible_to:
            return False, None
        uninformed = present_set - node.visible_to

        # 1. OOC_ONLY protection: block ALL recognized OOC private/3D turns in IC scenes or with bystanders
        if node.sensitivity == "OOC_ONLY" or node.channel == "ooc":
            if query_channel != "ooc" or uninformed or len(present_set) > 2:
                return False, None

        # 2. SENSITIVE_PRIVATE protection (honors member+matter+field+cutoff grants, exclusions & public releases!)
        if node.sensitivity == "SENSITIVE_PRIVATE":
            grp = None
            if node.privacy_group_id:
                grp = self._fetch_priv_group(
                    node.privacy_group_id, priv_counter=priv_counter, priv_cache=priv_cache
                )
            if grp is not None:
                acc, _ = grp.present_access_at(present_set, cutoff_seq, self._member_aliases)
                if acc == "full":
                    return True, None
                # Both "deny" (uninformed visitor) and "partial" (field-scoped grant) block raw full secret episode;
                # "partial" emits ONLY the field-scoped disclosure in Section 2!
                return False, grp
            if uninformed:
                return False, None
            return True, None

        # 3. Sublinear cross-turn private-topic guard via _priv_by_kw (ZERO full scan of _privacy_groups!)
        if not uninformed and not (present_set & self._excl_member_counts.keys()):
            return True, None

        if self._priv_by_kw and node.terms and not detect_explicit_public_cue(node.user_active, node.assistant_text):
            cands = self._find_priv_candidates_by_kws(set(node.terms), max_per_kw=6, max_groups=4)
            matched_cands = [(gid, cnt) for gid, cnt in cands if cnt >= 2]
            if matched_cands:
                node_text = f"{node.user_active}\n{node.assistant_text}"
                for gid, _ in matched_cands:
                    grp = self._fetch_priv_group(gid, priv_counter=priv_counter, priv_cache=priv_cache)
                    if grp is None or grp.branch_id != node.branch_id:
                        continue
                    acc, _ = grp.present_access_at(present_set, cutoff_seq, self._member_aliases)
                    if acc == "full":
                        continue
                    if not uninformed and not (present_set & grp.excluded_members):
                        continue
                    ov_kws = [kw for kw in grp.keywords if len(kw) >= 2 and kw not in _PRIV_BOILERPLATE_SKIP and kw in node_text]
                    if len(ov_kws) >= 2:
                        return False, grp

        return True, None

    def is_turn_cloud_safe(
        self,
        node: TurnNode,
        *,
        present_set: set[str],
        cutoff_seq: int,
        priv_counter: list[int] | None = None,
        priv_cache: dict[str, PrivacyGroup | None] | None = None,
    ) -> bool:
        """Strict zero-leakage gate for sending any content to Pro cloud (write batch or rerank)."""
        if "assistant" not in node.visible_to:
            return False
        if node.withdrawn or node.ephemeral or node.turn_id < 0:
            return False
        if node.retconned_by is not None:
            return False
        if node.sensitivity == "OOC_ONLY" or node.channel == "ooc":
            return False
        if node.sensitivity == "SENSITIVE_PRIVATE":
            grp = (
                self._fetch_priv_group(node.privacy_group_id, priv_counter=priv_counter, priv_cache=priv_cache)
                if node.privacy_group_id
                else None
            )
            if grp is None or not grp.is_public_at(cutoff_seq):
                return False
        if node.is_withdrawn_ack_of is not None:
            return False
        # Use IC-stripped view for mixed OOC+IC turns so OOC chatter is never sent to cloud
        u_txt = node.ic_user_text if node.has_ooc_mix else node.user_active
        a_txt = node.ic_asst_text if node.has_ooc_mix else node.assistant_text
        node_text = f"{u_txt}\n{a_txt}".strip()
        if not node_text:
            return False
        # Only a turn spoken AFTER a withdrawn turn can causally echo it; pre-existing public turns are still
        # word-scrubbed by scrub_for_cloud before outbound transmission.
        if self.contains_withdrawn_terms(node_text, cutoff_turn=node.turn_id, distinctive_only=True):
            return False
        if self._priv_by_kw and node.terms and not detect_explicit_public_cue(u_txt, a_txt):
            from .text_utils import _GENERIC_NUM_UNIT_FP_RE, _WITHDRAWN_COMMON_SKIP
            cands = self._find_priv_candidates_by_kws(set(node.terms), max_per_kw=6, max_groups=4)
            matched_cands = [(gid, cnt) for gid, cnt in cands if cnt >= 2]
            if matched_cands:
                uninformed = present_set - node.visible_to
                for gid, _ in matched_cands:
                    grp = self._fetch_priv_group(gid, priv_counter=priv_counter, priv_cache=priv_cache)
                    if grp is None or grp.branch_id != node.branch_id:
                        continue
                    if grp.is_public_at(cutoff_seq):
                        continue
                    # A normal PUBLIC_AFFAIR turn from well BEFORE the secrecy group existed cannot leak a future secret
                    if node.ingest_seq < grp.created_seq and abs(node.turn_id - grp.guard_turn_id) > 2:
                        continue
                    cand_kws = grp.topic_kws if grp.topic_kws else grp.keywords
                    ov_kws = [
                        kw for kw in cand_kws
                        if len(kw) >= 2
                        and kw not in _PRIV_BOILERPLATE_SKIP
                        and kw not in _WITHDRAWN_COMMON_SKIP
                        and not _GENERIC_NUM_UNIT_FP_RE.fullmatch(kw)
                        and kw in node_text
                        and len((self._word_index._postings.get(kw) or ([],))[0]) < 4
                    ]
                    if len(ov_kws) >= 3 or (len(ov_kws) >= 2 and (bool(uninformed) or bool(present_set & grp.excluded_members))):
                        return False
        return True

    @staticmethod
    def _extract_clocks_typed(s: str) -> list[tuple[int, int, str]]:
        """Extract explicit clock times as (hour, minute, period) where period in {'am','pm','any'}."""
        from .calendar_fsm import parse_cn_small_int

        found: list[tuple[int, int, str]] = []

        def _period_of(pref: str) -> str:
            if not pref:
                return "any"
            if any(k in pref for k in ("早", "清晨", "上午", "凌晨", "明早", "今早")):
                return "am"
            if any(k in pref for k in ("下午", "傍晚", "晚", "夜", "深夜", "明晚", "今晚", "昨晚")):
                return "pm"
            return "any"

        for m_c in re.finditer(
            r"(?:(早|早上|清晨|上午|中午|下午|傍晚|晚|晚上|夜里|深夜|晚间)\s*)?(?<!\d)(\d{1,2})[:：](\d{2})(?!\d)",
            s,
        ):
            per = _period_of(m_c.group(1) or "")
            hh, mm = int(m_c.group(2)), int(m_c.group(3))
            if not (0 <= hh <= 23 and 0 <= mm <= 59):
                continue
            if per == "any":
                if 13 <= hh <= 23:
                    per = "pm"
                elif 0 <= hh <= 11:
                    per = "any"
            if per == "pm" and 1 <= hh <= 11:
                found.append((hh + 12, mm, "pm"))
                found.append((hh, mm, "pm"))
            elif per == "am" and 1 <= hh <= 11:
                found.append((hh, mm, "am"))
            else:
                found.append((hh, mm, per))
                if 13 <= hh <= 23:
                    found.append((hh - 12, mm, "pm"))

        for m_ch in re.finditer(
            r"(?:(早上|今早|明早|清晨|早|上午|中午|下午|傍晚|晚上|今晚|明晚|昨晚|夜里|深夜|晚)\s*)?"
            r"(?<![有重缺亮特节地站终起雷踩差这那哪])"
            r"([一二两三四五六七八九十\d]{1,2})点(?:(半)|(整)|([一二三四五六七八九十\d]{1,3})分?)?"
            r"(?!儿|点|也|都|不|没|小|大|难|累|贵|远|慢|快|多|少|低|高|像|头|菜|单|评|赞|滴|开|击|燃|灯|火)",
            s,
        ):
            # Guard bare '一点' without period/minute/整/半 (e.g. '有一点累', '带一点水')
            if m_ch.group(2) in ("一", "1") and not (m_ch.group(1) or m_ch.group(3) or m_ch.group(4) or m_ch.group(5)):
                continue
            hv = parse_cn_small_int(m_ch.group(2))
            if hv is None or not (0 <= hv <= 23):
                continue
            if m_ch.group(3):
                mm = 30
            elif m_ch.group(5):
                mv = parse_cn_small_int(m_ch.group(5))
                if mv is None or not (0 <= mv <= 59):
                    continue
                mm = mv
            else:
                mm = 0
            per = _period_of(m_ch.group(1) or "")
            if per == "any":
                ctx_pre = s[max(0, m_ch.start() - 6) : m_ch.start()]
                per = _period_of(ctx_pre)
            if per == "pm" and 1 <= hv <= 11:
                found.append((hv + 12, mm, "pm"))
                found.append((hv, mm, "pm"))
            elif per == "am" and 1 <= hv <= 11:
                found.append((hv, mm, "am"))
            else:
                found.append((hv, mm, per))
                if 13 <= hv <= 23:
                    found.append((hv - 12, mm, "pm"))
        return found

    @staticmethod
    def _extract_quantity_values(s: str) -> list[tuple[float, str]]:
        """Extract non-date, non-clock quantities/amounts as (numeric_value, unit_str)."""
        from .calendar_fsm import parse_cn_small_int
        from .text_utils import parse_cn_number_value

        # Mask out dates & clock times so 9月17日 / 晚7点半 NEVER pollute quantity numbers!
        masked = re.sub(r"\b20\d{2}-\d{2}-\d{2}\b", " ", s)
        masked = re.sub(
            r"(?:20\d{2}年)?(?:\d{1,2}|十二|十一|十|[一二三四五六七八九])月(?:\d{1,2}|三十一|三十|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九])[日号]?",
            " ",
            masked,
        )
        masked = re.sub(r"(?<!\d)\d{1,2}[:：]\d{2}(?!\d)", " ", masked)
        masked = re.sub(r"[一二两三四五六七八九十\d]{1,2}点(?:半|整|[一二三四五六七八九十\d]{1,3}分?)?", " ", masked)
        masked = re.sub(r"(?<![月年\d])(?:\d{1,2}|三十一|三十|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九])[日号]", " ", masked)
        masked = re.sub(r"(?:周|星期|礼拜)[一二三四五六日天]", " ", masked)
        masked = re.sub(r"第?\s*T?\d+\s*轮", " ", masked, flags=re.IGNORECASE)

        _units = (
            r"块钱|元|块|两银子|两|文|贯|角|毛|桌|箱|份|张|个|位|名|人|次|遍|趟|回|场|局|批|"
            r"套|件|条|支|把|瓶|盒|袋|包|碗|杯|本|册|页|颗|粒|台|辆|间|栋|层|楼|"
            r"斤|公斤|千克|克|米|公里|厘米|公分|小时|钟头|分钟|天|周|礼拜|星期|个月|年|岁|折|倍|成|笔|单|首|下|拍|匹|头|只"
        )
        out: list[tuple[float, str]] = []
        # Half expressions: 八斤半, 两小时半
        for m in re.finditer(r"([一二两三四五六七八九十]{1,3})(斤|块|元|小时|天|个月|年|倍)半", masked):
            v = parse_cn_number_value(m.group(1))
            if v is not None:
                out.append((v + 0.5, m.group(2)))
        # Spoken decimals: 十五块八
        for m in re.finditer(r"([一二两三四五六七八九十百]{1,5})(块|元)([一二三四五六七八九])", masked):
            v1 = parse_cn_number_value(m.group(1))
            v2 = parse_cn_small_int(m.group(3))
            if v1 is not None and v2 is not None:
                out.append((v1 + v2 * 0.1, m.group(2)))
        # Arabic quantity + unit (including 万/千/百 multipliers like 1.8万元, 2千块)
        for m in re.finditer(rf"(\d+(?:\.\d+)?)\s*(万|千|百)?\s*({_units})", masked):
            mult = {"万": 10000.0, "千": 1000.0, "百": 100.0}.get(m.group(2) or "", 1.0)
            v = float(m.group(1)) * mult
            if v > 0:
                out.append((v, m.group(3)))
        # Chinese numeral + unit (skip vague idioms like '一个人/一下/一点/一次/一会儿/一般/一起/一直')
        for m in re.finditer(rf"(?<![0-9\.])([一二两三四五六七八九十百千万]{{1,7}})\s*({_units})", masked):
            raw_num, unit = m.group(1), m.group(2)
            full = m.group(0)
            if full in ("一下", "一个", "一人", "一位", "一点", "一次", "一回", "一天", "一年", "一边", "一顿", "一些", "一阵", "一会儿"):
                continue
            v = parse_cn_number_value(raw_num)
            if v is not None and v > 0:
                out.append((v, unit))
        return out

    def _select_same_matter_source_segments(
        self,
        text: str,
        valid_nodes: list[TurnNode],
    ) -> tuple[list[tuple[TurnNode, str]], list[int]]:
        """Filter source turns/sentences strictly to segments sharing the SAME subject & matter as `text`
        (plus tight same-session/quoted continuations that do NOT name a conflicting separate event!)."""
        from .calendar_fsm import _clause_subject_tokens

        stmt_kws = _extract_topic_keywords(text, skip_negated_clauses=False)
        stmt_words = {
            w for w in tokenize_words(text)
            if len(w) >= 2 and not w.startswith("num:") and w not in _PRIV_BOILERPLATE_SKIP
        }
        stmt_sub = _clause_subject_tokens(text)
        stmt_anchors = (stmt_kws | stmt_words | stmt_sub) - {
            "取消", "已取消", "作废", "已作废", "完成", "已完成", "履行", "已履行", "改期", "已改期",
            "原定", "后来", "现在", "目前", "状态", "未到期", "今日", "到期", "记录", "未见", "没有", "已经",
            "上午", "下午", "晚上", "早上", "中午", "周一", "周二", "周三", "周四", "周五", "周六", "周日",
        }
        # Split each node into matter segments (sentence/semicolon boundaries)
        node_segments: list[tuple[TurnNode, list[str]]] = []
        for n in valid_nodes:
            u = n.ic_user_text if n.has_ooc_mix else n.user_active
            a = n.ic_asst_text if n.has_ooc_mix else n.assistant_text
            raw_sents = [s.strip() for s in re.split(r"[。！？!?\n；;]+", f"{u}\n{a}") if s.strip()]
            if not raw_sents:
                raw_sents = [f"{u}\n{a}".strip()]
            node_segments.append((n, raw_sents))

        if not stmt_anchors:
            all_segs = [(n, s) for n, sents in node_segments for s in sents]
            return all_segs, [n.turn_id for n in valid_nodes]

        def _seg_matches_anchors(seg: str) -> bool:
            seg_kws = _extract_topic_keywords(seg, skip_negated_clauses=False)
            seg_words = {
                w for w in tokenize_words(seg)
                if len(w) >= 2 and not w.startswith("num:") and w not in _PRIV_BOILERPLATE_SKIP
            }
            seg_sub = _clause_subject_tokens(seg)
            seg_all = seg_kws | seg_words | seg_sub
            if seg_all & stmt_anchors:
                return True
            if any(a in seg for a in stmt_anchors if len(a) >= 2):
                return True
            return False

        def _seg_has_conflicting_event(seg: str) -> bool:
            # Explicit new-topic shift ('另外...' / '顺便...') or distinct named event with 0 anchor overlap
            seg_kws = _extract_topic_keywords(seg, skip_negated_clauses=True)
            if seg_kws and not (seg_kws & stmt_anchors) and not any(k in text for k in seg_kws if len(k) >= 2):
                return True
            if re.match(r"^(?:另外|顺便|还有一件事|此外)", seg) and not _seg_matches_anchors(seg):
                return True
            return False

        # Pass 1: find directly matter-matched nodes & segments
        matched_tids: set[int] = set()
        kept_segs: list[tuple[TurnNode, str]] = []
        kept_idx_set: set[tuple[int, int]] = set()
        for n, sents in node_segments:
            node_hit = False
            for idx, seg in enumerate(sents):
                if _seg_matches_anchors(seg):
                    node_hit = True
                    kept_segs.append((n, seg))
                    kept_idx_set.add((n.turn_id, idx))
            if node_hit:
                matched_tids.add(n.turn_id)
                # Keep adjacent non-conflicting sentences inside the SAME turn (e.g. assistant reply to user's statement!)
                for idx, seg in enumerate(sents):
                    if (n.turn_id, idx) not in kept_idx_set and not _seg_has_conflicting_event(seg):
                        kept_segs.append((n, seg))
                        kept_idx_set.add((n.turn_id, idx))

        # Pass 2: include tight same-session or quote-linked continuation turns of matched_tids
        # A later correction can refer to the earlier subject only by its place in the quote chain.
        if matched_tids:
            ordered_nodes = sorted(valid_nodes, key=lambda x: causal_key(x.turn_id))
            matched_nodes_map = {n.turn_id: n for n in ordered_nodes if n.turn_id in matched_tids}
            changed = True
            while changed:
                changed = False
                for n, sents in node_segments:
                    if n.turn_id in matched_tids:
                        continue
                    # Check if `n` quotes a matched turn OR is within 2 turns & 10 min of a matched turn in same room
                    is_linked = (n.quote_target is not None and n.quote_target in matched_tids) or any(
                        mn.room_id == n.room_id
                        and mn.branch_id == n.branch_id
                        and 0 < abs(n.turn_id - mn.turn_id) <= 2
                        and abs(n.epoch_ts - mn.epoch_ts) <= 600.0
                        for mn in matched_nodes_map.values()
                    )
                    if not is_linked:
                        continue
                    non_conf = [(idx, seg) for idx, seg in enumerate(sents) if not _seg_has_conflicting_event(seg)]
                    if non_conf and len(non_conf) == len(sents):
                        matched_tids.add(n.turn_id)
                        matched_nodes_map[n.turn_id] = n
                        changed = True
                        for idx, seg in non_conf:
                            if (n.turn_id, idx) not in kept_idx_set:
                                kept_segs.append((n, seg))
                                kept_idx_set.add((n.turn_id, idx))

        if not kept_segs:
            return [], []
        used_tids = sort_source_turns([n.turn_id for n, _ in kept_segs])
        return kept_segs, used_tids

    def verify_derived_statement_support(
        self,
        text: str,
        source_turns: list[int],
        *,
        today_str: str | None = None,
    ) -> tuple[bool, str]:
        """Verify that a derived state/fact entry's quantity, date, time, status, and subject are ALL
        genuinely supported by the SAME-SUBJECT / SAME-MATTER segments of its declared source_turns."""
        if not text or not source_turns:
            return False, "empty"
        if "[已脱敏]" in text:
            return False, "redacted_fragment"

        nodes = [self._turns.get(t) for t in source_turns]
        if any(n is None or n.withdrawn or "assistant" not in n.visible_to for n in nodes):
            return False, "invalid_source_turn"
        valid_nodes = [n for n in nodes if n is not None]

        # Bind source evidence strictly to same-subject / same-matter segments!
        matter_segs, _ = self._select_same_matter_source_segments(text, valid_nodes)
        if not matter_segs:
            return False, "unsupported_subject"

        from .calendar_fsm import (
            _CANCEL_STMT_RE,
            _FULFILL_RE,
            _MONEY_OBLIGATION_RE,
            _RESCHEDULE_RE,
            _WEEKDAY_MAP,
            is_fulfillment_compatible_with_event,
            parse_cn_small_int,
        )
        from .text_utils import parse_cn_number_value

        src_parts: list[str] = []
        supported_dates: set[str] = set()
        supported_md: set[tuple[int, int]] = set()
        supported_days: set[int] = set()
        supported_weekdays: set[int] = set()
        supported_qty_nums: set[float] = set()
        supported_clocks: set[tuple[int, int, str]] = set()
        has_cancel_src = False
        has_resched_src = False

        if today_str:
            td_now = parse_iso_date(today_str)
            if td_now is not None:
                supported_dates.add(td_now.isoformat())
                supported_md.add((td_now.month, td_now.day))
                supported_days.add(td_now.day)
                supported_weekdays.add(td_now.weekday())

        for n, seg in matter_segs:
            src_parts.append(seg)
            if _CANCEL_STMT_RE.search(seg) or re.search(r"(?:这段不算|不算数|重来|停停停|作废)", seg):
                if not re.search(r"(?:不去了[？?]|去。|照去|还是去)", seg):
                    has_cancel_src = True
            if _RESCHEDULE_RE.search(seg) or re.search(r"(?:改到|改至|改期|推迟|延迟|延后|挪到|换到|改在|顺延|重约|调到|不是.{0,6}了)", seg):
                has_resched_src = True
            # Separate quantity numbers (NEVER polluted by date month/day or clock hours!)
            for qv, _ in self._extract_quantity_values(seg):
                supported_qty_nums.add(qv)
            # Also include bare multi-char spoken numbers & standalone Arabic numbers after masking dates/clocks
            seg_no_dt = re.sub(r"\b20\d{2}-\d{2}-\d{2}\b|\d{1,2}[:：]\d{2}|(?:\d{1,2}|十二|十一|十|[一二三四五六七八九])月(?:\d{1,2}|三十一|三十|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九])[日号]?|[一二两三四五六七八九十\d]{1,2}点(?:半|整|[一二三四五六七八九十\d]{1,3}分?)?|(?<![月年\d])(?:\d{1,2}|三十一|三十|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九])[日号]", " ", seg)
            for m_an in re.finditer(r"(?<![A-Za-z\d])(\d+(?:\.\d+)?)\s*(万|千|百)?(?![A-Za-z\d])", seg_no_dt):
                mult = {"万": 10000.0, "千": 1000.0, "百": 100.0}.get(m_an.group(2) or "", 1.0)
                supported_qty_nums.add(float(m_an.group(1)) * mult)
            for m_cn in re.finditer(r"([一二两三四五六七八九十百千万]{2,8})", seg_no_dt):
                cv = parse_cn_number_value(m_cn.group(1))
                if cv is not None and cv > 0:
                    supported_qty_nums.add(cv)

            for hh, mm, per in self._extract_clocks_typed(seg):
                supported_clocks.add((hh, mm, per))

            for m_wd in re.finditer(r"(?:周|星期|礼拜)([一二三四五六日天])", seg):
                supported_weekdays.add(_WEEKDAY_MAP[m_wd.group(1)])

            td = parse_iso_date(n.time_iso)
            if td is not None:
                supported_dates.add(td.isoformat())
                supported_md.add((td.month, td.day))
                supported_days.add(td.day)
                supported_weekdays.add(td.weekday())
                for d_obj, _, _ in extract_resolved_dates(seg, td, allow_past=True, is_birthday_context=("生日" in seg or "寿" in seg)):
                    supported_dates.add(d_obj.isoformat())
                    supported_md.add((d_obj.month, d_obj.day))
                    supported_days.add(d_obj.day)
                    supported_weekdays.add(d_obj.weekday())
                for m_bd in re.finditer(r"(?<![月\d一二三四五六七八九十])(\d{1,2}|三十一|三十|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九])[日号]", seg):
                    dv = parse_cn_small_int(m_bd.group(1))
                    if dv and 1 <= dv <= 31:
                        supported_days.add(dv)
                        supported_md.add((td.month, dv))
                        supported_md.add((1 if td.month == 12 else td.month + 1, dv))

        src_blob = "\n".join(src_parts)

        # 1. Verify status-change claims (CANCELLED / FULFILLED / RESCHEDULED) strictly against matter-bound source!
        # Strip explicit absence-of-fulfillment phrasing (e.g. '无已完成/已转/收到记录（状态：逾期未履行）') before positive status checks
        text_pos_status = re.sub(
            r"(?:无|未见|暂无|尚无)(?:已完成|已转|收到|履行|还款|结清)(?:[/、或](?:已完成|已转|收到|履行|还款|结清))*记录",
            " ",
            text,
        )
        if re.search(r"(?<![没未不无])(?:已取消|状态：已取消|取消了|已作废|作废了|不办了|已推掉|推掉了|已黄)", text_pos_status) and not has_cancel_src:
            return False, "unsupported_cancel"
        if re.search(r"(?<![没未不无])(?:已改期|已改到|改到|改至|推迟到|推迟至|延后到|挪到|改在|顺延到)", text_pos_status) and not has_resched_src:
            return False, "unsupported_reschedule"
        if re.search(
            r"(?<![没未不无])(?:状态：已于.*履行|已履行|已完成|完成了|已办完|办完了|已报到|报到完了|已入职|已还清|已结清|已付清|已到账|已转账|已支付|已考完|已面完|已取回|已退回|已退还|结清|还清)",
            text_pos_status,
        ):
            is_obl_stmt = bool(
                _MONEY_OBLIGATION_RE.search(text)
                or re.search(r"(?:已还清|已结清|已付清|已到账|已转账|已支付|已退回|已退还|结清|还清|尾款|余款|押金|定金|借款|欠款|房租|水电|电费|网费)", text)
            )
            cat_chk = "obligation" if is_obl_stmt else "event"
            fulfill_ok = any(
                is_fulfillment_compatible_with_event(seg, text, category=cat_chk)
                for _, seg in matter_segs
            )
            if not fulfill_ok:
                return False, "unsupported_fulfill"

        # 2. Verify EVERY explicit date (ISO, M月D日, bare D号, weekday, lunar) against matter-bound source!
        for m_iso in re.finditer(r"\b(20\d{2})-(\d{2})-(\d{2})\b", text):
            iso_s = m_iso.group(0)
            md_pair = (int(m_iso.group(2)), int(m_iso.group(3)))
            if iso_s not in supported_dates and md_pair not in supported_md:
                pre = text[max(0, m_iso.start() - 4) : m_iso.start()]
                if not any(k in pre for k in ("今日(", "截至", "于")):
                    return False, f"unsupported_iso_date:{iso_s}"
        for m_md in re.finditer(r"(\d{1,2}|十二|十一|十|[一二三四五六七八九])月(\d{1,2}|三十一|三十|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九])[日号]", text):
            pre = text[max(0, m_md.start() - 3) : m_md.start()]
            if any(k in pre for k in ("农历", "阴历", "老历")):
                continue
            mo = parse_cn_small_int(m_md.group(1))
            dy = parse_cn_small_int(m_md.group(2))
            if mo and dy and (mo, dy) not in supported_md:
                return False, f"unsupported_md_date:{mo}-{dy}"
        # Bare day-of-month ("18号", "二十号")
        text_no_md = re.sub(
            r"(?:农历|阴历|老历)?(?:\d{1,2}|正|腊|冬|十二|十一|十|[一二三四五六七八九])月(?:\d{1,2}|初[一二三四五六七八九十]|廿[一二三四五六七八九]?|三十一|三十|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九])[日号]?",
            " ",
            text,
        )
        for m_bd in re.finditer(r"(?<![月年\d一二三四五六七八九十])(\d{1,2}|三十一|三十|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九])[日号](?!楼|线|门|室|厅|窗|口|座|车)", text_no_md):
            dv = parse_cn_small_int(m_bd.group(1))
            if dv and 1 <= dv <= 31 and dv not in supported_days:
                return False, f"unsupported_bare_day:{dv}"
        for m_wd in re.finditer(r"(?:周|星期|礼拜)([一二三四五六日天])", text):
            w_idx = _WEEKDAY_MAP[m_wd.group(1)]
            if supported_weekdays and w_idx not in supported_weekdays:
                return False, f"unsupported_weekday:{m_wd.group(0)}"
        for m_sh in re.finditer(r"(?:寅时|卯时|辰时|巳时|午时|未时|申时|酉时|戌时|亥时|子时|丑时)", text):
            if m_sh.group(0) not in src_blob:
                return False, f"unsupported_shichen:{m_sh.group(0)}"

        # 3. Verify EVERY explicit clock time (HH:MM, X点, X点整, X点半, X点Y分 + AM/PM polarity!)
        def _clock_supported(hh: int, mm: int, per: str) -> bool:
            for sh, sm, sper in supported_clocks:
                if sm != mm:
                    continue
                # Reject explicit AM vs PM inversion (e.g. 上午9点 vs 晚9点)
                if per in ("am", "pm") and sper in ("am", "pm") and per != sper:
                    continue
                if sh == hh:
                    return True
                # 12h <-> 24h match when periods don't contradict
                if per != "am" and sper != "am" and abs(sh - hh) == 12:
                    return True
            return False

        for hh, mm, per in self._extract_clocks_typed(text):
            if not _clock_supported(hh, mm, per):
                return False, f"unsupported_clock:{hh:02d}:{mm:02d}:{per}"

        # 4. Verify EVERY explicit quantity / amount (Arabic + Chinese numerals + units!)
        #    Allow exact arithmetic (sum/diff/quotient/product of source qty numbers) ONLY when arithmetic cue present!
        has_arith_cue = bool(re.search(r"(?:一共|总共|合计|总计|加起来|还剩|剩下|余下|差|每人|一人|人均|共|平摊|均摊|各出)", text))
        derived_arith: set[float] = set()
        if has_arith_cue and 2 <= len(supported_qty_nums) <= 12:
            nums_list = sorted(supported_qty_nums)
            derived_arith.add(round(sum(nums_list), 4))
            for i_a in range(len(nums_list)):
                a_v = nums_list[i_a]
                for i_b in range(i_a + 1, len(nums_list)):
                    b_v = nums_list[i_b]
                    derived_arith.add(round(a_v + b_v, 4))
                    derived_arith.add(round(abs(b_v - a_v), 4))
                    derived_arith.add(round(a_v * b_v, 4))
                    if a_v > 0:
                        derived_arith.add(round(b_v / a_v, 4))
                    if b_v > 0:
                        derived_arith.add(round(a_v / b_v, 4))

        for qv, qunit in self._extract_quantity_values(text):
            rv = round(qv, 4)
            in_direct = any(abs(rv - sv) < 1e-3 for sv in supported_qty_nums)
            in_arith = has_arith_cue and any(abs(rv - av) < 1e-3 for av in derived_arith)
            if not (in_direct or in_arith):
                return False, f"unsupported_quantity:{qv:g}{qunit}"

        # 5. Verify non-empty lexical/numeric subject grounding against matter-bound source segments
        st_words = [w for w in tokenize_words(text) if len(w) >= 2 and not w.startswith("num:") and w not in _PRIV_BOILERPLATE_SKIP]
        if st_words:
            src_words = set(tokenize_words(src_blob))
            char_hits = sum(1 for w in st_words if w in src_words or w in src_blob)
            if char_hits == 0:
                st_bgs, _ = extract_char_grams(text)
                if not any(bg in src_blob for bg in st_bgs):
                    return False, "unsupported_subject"

        return True, "ok"

    def ground_derived_statement(
        self,
        text: str,
        source_turns: list[int],
        *,
        today_str: str | None = None,
    ) -> tuple[str | None, list[int], str]:
        """Validate a Pro derived fact/state; if a specific field/clause lacks source support,
        preserve ONLY the grounded portion backed by its supporting same-matter source_turns!"""
        if not text or not source_turns:
            return None, [], "empty"
        ok, reason = self.verify_derived_statement_support(text, source_turns, today_str=today_str)
        valid_nodes = [
            n for t in source_turns
            if (n := self._turns.get(t)) is not None and not n.withdrawn and "assistant" in n.visible_to
        ]
        if not valid_nodes:
            return None, [], "invalid_source_turn"
        if ok:
            _, matched_tids = self._select_same_matter_source_segments(text, valid_nodes)
            return text, (matched_tids or sort_source_turns(source_turns)), "ok"

        # Split into clauses and salvage ONLY genuinely supported clauses for the SAME subject/matter!
        clauses = [c.strip() for c in re.split(r"[，,；;。]+", text) if c.strip()]
        # A trailing unsupported status can follow a grounded appointment in the same clause.
        if len(clauses) == 1 and reason in ("unsupported_cancel", "unsupported_fulfill"):
            stripped = re.sub(
                r"[（(]?\s*(?:状态[:：]\s*)?(?:已取消|取消了|已作废|作废了|不办了|已履行|已完成|完成了|已办完|已报到|已入职|已还清|已结清)\s*[）)]?$",
                "",
                clauses[0],
            ).strip(" ，,；;。")
            if stripped and stripped != clauses[0] and len(stripped) >= 6:
                s_ok, _ = self.verify_derived_statement_support(stripped, source_turns, today_str=today_str)
                # Ensure salvaged text retains substantive detail (date/time/quantity/location, not just a bare topic label)
                has_detail = bool(
                    self._extract_clocks_typed(stripped)
                    or self._extract_quantity_values(stripped)
                    or re.search(r"(?:\d{1,2}月\d{1,2}[日号]|20\d{2}-\d{2}-\d{2}|[一二三四五六七八九十\d]{1,2}[日号]|周[一二三四五六日天]|地点|地址|在[\u4e00-\u9fff]{2,})", stripped)
                )
                if s_ok and has_detail:
                    _, mtids = self._select_same_matter_source_segments(stripped, valid_nodes)
                    return stripped, (mtids or sort_source_turns(source_turns)), f"grounded_partial:{reason}"
            return None, [], reason

        if len(clauses) < 2:
            return None, [], reason

        # Evaluate each clause in context of the statement's subject anchor
        lead_subj_kws = _extract_topic_keywords(clauses[0], skip_negated_clauses=False)
        lead_subj_words = [
            w for w in tokenize_words(clauses[0])
            if len(w) >= 2 and not w.startswith("num:") and w not in _PRIV_BOILERPLATE_SKIP
        ][:3]
        subj_hint = " ".join(list(lead_subj_kws)[:2] or lead_subj_words[:2])

        kept_clauses: list[str] = []
        for idx, cl in enumerate(clauses):
            probe_txt = cl if (idx == 0 or not subj_hint or any(k in cl for k in (lead_subj_kws or set(lead_subj_words)))) else f"{subj_hint} {cl}"
            c_ok, _ = self.verify_derived_statement_support(probe_txt, source_turns, today_str=today_str)
            if c_ok:
                kept_clauses.append(cl)
            elif idx == 0 and reason in ("unsupported_cancel", "unsupported_fulfill"):
                # Try stripping trailing unsupported status on clause 0
                st0 = re.sub(
                    r"[（(]?\s*(?:状态[:：]\s*)?(?:已取消|取消了|已作废|作废了|已履行|已完成|已办完|已报到|已入职|已还清|已结清)\s*[）)]?$",
                    "",
                    cl,
                ).strip(" ，,；;。")
                if st0 and len(st0) >= 6:
                    s0_ok, _ = self.verify_derived_statement_support(st0, source_turns, today_str=today_str)
                    if s0_ok:
                        kept_clauses.append(st0)

        if not kept_clauses:
            return None, [], reason

        salvaged = "，".join(kept_clauses).strip(" ，,；;。")
        if len(salvaged) < 6:
            return None, [], reason
        # Final whole-statement re-verification invariant!
        fin_ok, fin_reason = self.verify_derived_statement_support(salvaged, source_turns, today_str=today_str)
        if not fin_ok:
            return None, [], fin_reason
        _, mtids = self._select_same_matter_source_segments(salvaged, valid_nodes)
        final_tids = mtids or sort_source_turns(source_turns)
        # Prune redundant turns whose stripped unsupported clause caused them to be cited
        if len(final_tids) > 1:
            for single_t in final_tids:
                st_ok, _ = self.verify_derived_statement_support(salvaged, [single_t], today_str=today_str)
                if st_ok:
                    final_tids = [single_t]
                    break
        return salvaged, final_tids, f"grounded_partial:{reason}"

    def _format_episode_bundle(self, turn_ids: list[int], max_chars: int = 260, *, query_channel: str = "ic") -> str:
        """Format 1..3 contiguous turns into a calendar-anchored <=4-line verbatim excerpt.

        For mixed OOC+IC turns queried in IC mode, renders ONLY the authentic stripped IC lines so
        out-of-character personal chatter never leaks into in-character scenes.
        """
        ordered = [
            tid for tid in sort_source_turns(turn_ids)
            if (n := self._turns.get(tid)) is not None and not n.withdrawn
        ]
        if not ordered:
            return ""

        def _view_ua(n: TurnNode) -> tuple[str, str]:
            if query_channel == "ic" and n.has_ooc_mix:
                return n.ic_user_text, n.ic_asst_text
            return n.user_active, n.assistant_text

        lines: list[str] = []
        if len(ordered) == 1:
            n = self._turns[ordered[0]]
            raw_u, raw_a = _view_ua(n)
            u = re.sub(r"[\r\n]+", " ", raw_u).strip()
            a = re.sub(r"[\r\n]+", " ", raw_a).strip()
            stamp = format_historical_calendar_stamp(n.time_iso, f"{u}\n{a}")
            lim = max(140, max_chars)
            if len(u) > lim:
                u = u[: lim - 1] + "…"
            if len(a) > lim:
                a = a[: lim - 1] + "…"
            if u:
                lines.append(f"[{stamp}] 用户：{u}")
            if a:
                lines.append(f"[{stamp}] 角色：{a}")
            return "\n".join(lines[:4])

        if len(ordered) == 2:
            lim = max(95, max_chars // 2)
            for tid in ordered:
                n = self._turns[tid]
                raw_u, raw_a = _view_ua(n)
                u = re.sub(r"[\r\n]+", " ", raw_u).strip()
                a = re.sub(r"[\r\n]+", " ", raw_a).strip()
                stamp = format_historical_calendar_stamp(n.time_iso, f"{u}\n{a}")
                if len(u) > lim:
                    u = u[: lim - 1] + "…"
                if len(a) > lim:
                    a = a[: lim - 1] + "…"
                if u and len(lines) < 4:
                    lines.append(f"[{stamp}] 用户：{u}")
                if a and len(lines) < 4:
                    lines.append(f"[{stamp}] 角色：{a}")
            return "\n".join(lines[:4])

        # 3-turn bundle: turn 1 on lines 1-2, turn 2 on line 3, turn 3 on line 4
        n1 = self._turns[ordered[0]]
        raw_u1, raw_a1 = _view_ua(n1)
        u1 = re.sub(r"[\r\n]+", " ", raw_u1).strip()
        a1 = re.sub(r"[\r\n]+", " ", raw_a1).strip()
        s1 = format_historical_calendar_stamp(n1.time_iso, f"{u1}\n{a1}")
        lim1 = max(85, max_chars // 2)
        if len(u1) > lim1:
            u1 = u1[: lim1 - 1] + "…"
        if len(a1) > lim1:
            a1 = a1[: lim1 - 1] + "…"
        if u1:
            lines.append(f"[{s1}] 用户：{u1}")
        if a1:
            lines.append(f"[{s1}] 角色：{a1}")
        for tid in ordered[1:3]:
            if len(lines) >= 4:
                break
            nt = self._turns[tid]
            raw_ut, raw_at = _view_ua(nt)
            ut = re.sub(r"[\r\n]+", " ", raw_ut).strip()
            at = re.sub(r"[\r\n]+", " ", raw_at).strip()
            st = format_historical_calendar_stamp(nt.time_iso, f"{ut}\n{at}")
            combo = f"用户：{ut} / 角色：{at}" if (ut and at) else (f"用户：{ut}" if ut else f"角色：{at}")
            lim_c = max(110, int(max_chars * 0.65))
            if len(combo) > lim_c:
                combo = combo[: lim_c - 1] + "…"
            lines.append(f"[{st}] {combo}")
        return "\n".join(lines[:4])

    def _expand_contiguous_bundle(
        self,
        anchor_tid: int,
        *,
        cutoff_turn: int,
        branch_id: str,
        present_set: set[str],
        query_channel: str,
        cutoff_seq: int,
        near_turn_ids: set[int],
        q_word_set: set[str] | None = None,
        priv_counter: list[int] | None = None,
        priv_cache: dict[str, PrivacyGroup | None] | None = None,
    ) -> list[int]:
        """Bundle immediate same-session neighbor turns ONLY when needed for complete Q&A context."""
        base = self._turns.get(anchor_tid)
        if base is None:
            return [anchor_tid]
        bundle = [anchor_tid]
        if anchor_tid < 0:
            return bundle

        base_len = len(base.user_active) + len(base.assistant_text)
        base_is_short = len(base.user_active) <= 22 or len(base.assistant_text) <= 20
        base_is_self_contained = base_len >= 72 and not base_is_short
        # Forward exchange completion (+1, +2 before -1) for smart_bundle or short lead-in anchors (e.g. Q -> A -> resolution)
        if self.smart_bundle or base_is_short:
            neighbor_offsets = (1, 2, -1) if near_turn_ids else (1, 2, -1, -2)
        else:
            neighbor_offsets = (1, -1) if near_turn_ids else (1, -1, 2, -2)
        max_bundle = 3 if (self.smart_bundle or not near_turn_ids or base_is_short) else 2
        for off in neighbor_offsets:
            if len(bundle) >= max_bundle:
                break
            cand_tid = anchor_tid + off
            if cand_tid <= 0 or cand_tid > cutoff_turn:
                continue
            if abs(off) == 2:
                evicted_r3 = (0 <= cutoff_turn - cand_tid < 3 and 0 <= cutoff_turn - anchor_tid < 3)
                chain_fwd = ((self.smart_bundle or base_is_short) and off == 2 and (anchor_tid + 1) in bundle)
                if not (evicted_r3 or chain_fwd):
                    continue
            if near_turn_ids and cand_tid in near_turn_ids and anchor_tid in near_turn_ids:
                continue
            cn = self._turns.get(cand_tid)
            if cn is None or cn.withdrawn:
                continue
            if cn.branch_id != branch_id or cn.room_id != base.room_id:
                continue
            if cn.sensitivity != base.sensitivity or cn.channel != base.channel:
                continue
            if cn.privacy_group_id != base.privacy_group_id:
                continue
            if "assistant" not in cn.visible_to:
                continue
            ref_node = self._turns.get(anchor_tid + 1) if (off == 2 and (anchor_tid + 1) in bundle) else base
            ref_ts = ref_node.epoch_ts if ref_node is not None else base.epoch_ts
            time_win = 600.0 if (not near_turn_ids and 0 <= cutoff_turn - cand_tid < 3) else (300.0 if (self.smart_bundle and off == 1) else 240.0)
            same_day_evicted = bool(not near_turn_ids and 0 <= cutoff_turn - cand_tid < 3 and cn.date_ymd == base.date_ymd)
            if not same_day_evicted and abs(cn.epoch_ts - ref_ts) > time_win:
                continue
            allowed, _ = self._is_node_audience_allowed(
                cn,
                present_set=present_set,
                query_channel=query_channel,
                cutoff_seq=cutoff_seq,
                priv_counter=priv_counter,
                priv_cache=priv_cache,
            )
            if not allowed:
                continue
            q_match = bool(q_word_set and (q_word_set & cn.terms))
            has_num_payload = any(t.startswith("num:") for t in cn.terms)
            if base_is_self_contained and near_turn_ids:
                if self.smart_bundle:
                    # Allow tight same-session forward follow-up carrying answer/number/short reply without dragging noise
                    fwd_ok = (
                        off == 1
                        and abs(cn.epoch_ts - base.epoch_ts) <= 240.0
                        and (q_match or has_num_payload or len(cn.user_active) <= 32 or bool(base.terms & cn.terms))
                    )
                    back_ok = off == -1 and abs(cn.epoch_ts - base.epoch_ts) <= 180.0 and q_match
                    chain_ok = (
                        off == 2
                        and (anchor_tid + 1) in bundle
                        and abs(cn.epoch_ts - ref_ts) <= 180.0
                        and (q_match or has_num_payload or len(cn.user_active) <= 28)
                    )
                    if not (fwd_ok or back_ok or chain_ok):
                        continue
                    bundle.append(cand_tid)
                    continue
                # Avoid dragging unrelated adjacent chatter onto a self-contained turn unless tightly query-linked!
                if not (abs(cn.epoch_ts - base.epoch_ts) <= 180.0 and (q_match or (off == 1 and len(cn.user_active) <= 18 and bool(base.terms & cn.terms)))):
                    continue
                bundle.append(cand_tid)
                break
            short_exchange = base_is_short or (len(cn.user_active) <= 24 and abs(cn.epoch_ts - ref_ts) <= 240.0) or not near_turn_ids
            tight_followup = (abs(cn.epoch_ts - ref_ts) <= 240.0) and (
                q_match
                or (off in (1, 2) and (has_num_payload or bool(base.terms & cn.terms)))
            )
            if short_exchange or tight_followup:
                bundle.append(cand_tid)

        return sort_source_turns(bundle[:max_bundle])

    def _authorization_cutoff_seq(self, cutoff_turn: int) -> int:
        history = self._history_turn_ids
        if self._committed_ephemeral and (not history or cutoff_turn >= history[-1]):
            # The active probe extends this base history. Its grants disappear on rewind.
            return self._seq
        node = self._turns.get(cutoff_turn)
        if node is not None and not node.ephemeral:
            return node.ingest_seq
        end = bisect.bisect_right(history, cutoff_turn)
        return self._turns[history[end - 1]].ingest_seq if end else 0

    def retrieve_with_diagnostics(
        self,
        ctx: RetrieveContext,
    ) -> tuple[RetrieveResult, dict[str, Any]]:
        """Execute unconditional 5-channel sublinear retrieval and return (RetrieveResult, internal_diag)."""
        t0 = time.perf_counter()

        today_date = parse_iso_date(ctx.time)
        today_dt = parse_iso_datetime(ctx.time)
        query_hour = today_dt.hour if today_dt is not None else None
        minute_of_day = today_dt.hour * 60 + today_dt.minute if today_dt is not None else None
        today_str = today_date.isoformat() if today_date else ctx.time[:10]
        present_set = set(ctx.present)
        query_channel = detect_query_channel(ctx.question, ctx.quadrant, ctx.present)

        cutoff_seq = self._authorization_cutoff_seq(ctx.cutoff_turn)

        q_words = tokenize_words(ctx.question)
        q_nums = set(extract_numeric_tokens(ctx.question))
        q_bigrams, q_unigrams = extract_char_grams(ctx.question)
        q_topic_kws = _extract_topic_keywords(ctx.question) | set(q_words)
        is_aggregate = detect_aggregate_query(ctx.question)
        is_true_global_agg = detect_true_global_aggregate(ctx.question)
        is_current_state_q = detect_current_state_query(ctx.question)
        is_pre_edit = detect_pre_edit_query(ctx.question)
        is_unrelated_cue = detect_unrelated_chitchat_cue(ctx.question)
        suppressed_terms, suppressed_dates = detect_refusal_suppression(ctx.question, today_date)

        def _is_struct_ok(tid: int) -> bool:
            return self._is_turn_structurally_visible(tid, cutoff_turn=ctx.cutoff_turn, branch_id=ctx.branchId)

        # --- UNCONDITIONAL 5-CHANNEL RETRIEVAL (Veto #1: NO binary chat/exam pre-gate!) ---
        # Channel 1: Word-BMW (w_visited counts ACTUAL postings read before/after filtering)
        w_hits, w_visited, w_term_matches = self._word_index.search(
            q_words,
            doc_lens=self._doc_lens,
            is_allowed=_is_struct_ok,
            max_postings_per_term=180,
            max_unique_visited=180,
            top_k=32,
            stratified=self.stratified_bmw,
        )

        # Channel 2: Char 2-gram + rare single CJK char (c_visited counts ACTUAL postings read)
        c_hits, c_visited = self._char_index.search(
            q_bigrams,
            q_unigrams,
            is_allowed=_is_struct_ok,
            max_postings_per_gram=144,
            max_unique_visited=144,
            top_k=32,
        )

        # Channel 3 shares one physical source-row budget with every downstream rerank.
        d_hits: list[tuple[int, float]] = []
        index_scanned = 0
        scan = None
        q_encodings = 0
        q_vec: np.ndarray | None = None
        if self._encoder is not None and self._ivf_index.total_vectors > 0:
            q_vec = self._encoder.encode_float32(ctx.question, max_length=96)
            q_encodings = 1
            scan = DenseQueryScan(q_vec, self.ivf_max_scan)
            reserve = min(128, scan.limit // 8) if self._ivf_index.total_vectors > scan.limit else 0
            d_hits = self._ivf_index.probe(
                q_vec, scan, is_allowed=_is_struct_ok, top_k=32, max_rows=scan.limit - reserve
            )
            index_scanned = scan.scanned

        def source_similarity(node):
            return scan.score_source(node.turn_id, node.vec_i8) if scan is not None else 0.0

        def scored_window(tid, text):
            node = self._turns[tid]
            if (scan is None or self._encoder is None or node.vec_i8 is None
                    or node.vec_i8.ndim != 2 or scan.best.get(tid, 0.0) < 0.45
                    or (node.has_ooc_mix and query_channel != "ic")):
                return None
            return self._encoder.window_span(text, scan.best_windows.get(tid, 0))

        # Channel 5: Day & time-cluster true O(1)/O(log N) direct-slice index (spoken date + mentioned date, shared budget <= 64)
        target_dates = detect_query_target_dates(ctx.question, today_date)
        day_hits: list[tuple[int, float]] = []
        day_visited = 0
        day_budget = 64
        q_word_set = set(q_words)
        q_bg_set = set(q_bigrams)
        q_uni_set = set(q_unigrams)
        q_scaled = (q_vec * (1.0 / 127.0)).astype(np.float32) if q_vec is not None else None
        if scan is not None and scan.remaining and d_hits:
            for rank, (tid, _) in enumerate(d_hits):
                node = self._turns[tid]
                if node.vec_i8 is not None and node.vec_i8.ndim == 2:
                    d_hits[rank] = (tid, source_similarity(node))
            d_hits.sort(key=lambda hit: -hit[1])
        want_morning = bool(re.search(r"(?:今早|明早|早上|上午|清晨|一大早)", ctx.question))
        want_noon = bool(re.search(r"(?:中午|午饭|午休)", ctx.question))
        want_afternoon = bool(re.search(r"(?:下午|午后)", ctx.question))
        want_evening = bool(re.search(r"(?:今晚|晚上|昨晚|明晚|前晚|夜里|半夜|睡前)", ctx.question))
        day_hit_best: dict[int, float] = {}

        def _score_day_turn(tid: int, *, is_spoken_date: bool) -> None:
            if not _is_struct_ok(tid):
                return
            n = self._turns[tid]
            txt_full = f"{n.user_active}\n{n.assistant_text}"
            w_ov = len(q_word_set & n.terms)
            bg_ov = sum(1 for bg in q_bg_set if bg in txt_full)
            uni_ov = sum(1 for ch in q_uni_set if ch in txt_full)
            d_sim_t = source_similarity(n)
            tod_match = False
            if is_spoken_date and (want_morning or want_noon or want_afternoon or want_evening):
                ndt = parse_iso_datetime(n.time_iso)
                if ndt is not None:
                    h = ndt.hour
                    if (want_morning and h < 12) or (want_noon and 11 <= h <= 14) or (want_afternoon and 13 <= h <= 18) or (want_evening and h >= 17):
                        tod_match = True
            if (
                w_ov > 0
                or bg_ov > 0
                or d_sim_t >= 0.46
                or (tod_match and (uni_ov >= 1 or d_sim_t >= 0.34))
                or (len(target_dates) == 1 and not ctx.near_turn_ids and uni_ov >= 1)
            ):
                sc = (
                    w_ov * 2.2
                    + bg_ov * 0.70
                    + (0.25 * min(uni_ov, 4) if uni_ov >= 2 else 0.0)
                    + (max(0.0, d_sim_t - 0.35) * 3.0 if d_sim_t >= 0.42 else 0.0)
                    + (1.05 if tod_match else 0.0)
                    + (0.35 if is_spoken_date else 0.25)
                )
                if sc > day_hit_best.get(tid, -1.0):
                    day_hit_best[tid] = sc

        if target_dates:
            spoken_budget = 48
            for d_ymd in target_dates:
                if spoken_budget <= 0 or day_budget <= 0:
                    break
                take = min(spoken_budget, day_budget)
                d_tids, d_reads = self._day_index.get_date_turns(
                    d_ymd,
                    cutoff_turn=ctx.cutoff_turn,
                    committed_ephemeral=self._committed_ephemeral,
                    max_turns=take,
                )
                day_visited += d_reads
                spoken_budget = max(0, spoken_budget - d_reads)
                day_budget = max(0, day_budget - d_reads)
                for tid in d_tids:
                    _score_day_turn(tid, is_spoken_date=True)

            # Mentioned-date lookup (e.g. turns that scheduled/referenced target_dates) within remaining shared day_budget!
            for d_ymd in target_dates:
                if day_budget <= 0:
                    break
                m_tids, m_reads = self._mentioned_day_index.get_date_turns(
                    d_ymd,
                    cutoff_turn=ctx.cutoff_turn,
                    committed_ephemeral=self._committed_ephemeral,
                    max_turns=day_budget,
                )
                day_visited += m_reads
                day_budget = max(0, day_budget - m_reads)
                for tid in m_tids:
                    _score_day_turn(tid, is_spoken_date=False)

        day_hits = sorted(day_hit_best.items(), key=lambda x: (-x[1], -x[0]))[:24]

        # Channel 4: Unbounded quoteId bidirectional graph (counting ALL forward + reverse fan-in reads!)
        graph_forward_reads = 0
        graph_reverse_reads = 0
        quote_chain_turns: list[int] = []
        lexical_quote_roots: dict[int, int] = {}  # resolved true root_id -> origin turn_id
        quote_withdrawn_stops: list[int] = []
        reverse_budget = 8
        log_read_budget = int(math.ceil(math.log2(max(len(self._turns), 2)))) + 4

        # 4a. Explicit ctx.quoteId forward walk (NO hop cap, O(log d) via skip_ptrs)
        if ctx.quoteId is not None:
            walk = self._quote_graph.walk_forward(
                ctx.quoteId,
                cutoff_turn=ctx.cutoff_turn,
                branch_id=ctx.branchId,
                committed_ephemeral=self._committed_ephemeral,
            )
            graph_forward_reads += walk.reads_used
            quote_withdrawn_stops.extend(walk.withdrawn_stops)
            for tid in (walk.root_id, *walk.anchor_ids, ctx.quoteId):
                if tid is not None and tid in walk.visited_valid and tid not in quote_chain_turns:
                    quote_chain_turns.append(tid)
            for rev_src in [t for t in (walk.root_id, ctx.quoteId) if t is not None][:2]:
                if reverse_budget <= 0:
                    break
                r_kids, r_reads = self._quote_graph.walk_reverse(
                    rev_src,
                    cutoff_turn=ctx.cutoff_turn,
                    branch_id=ctx.branchId,
                    committed_ephemeral=self._committed_ephemeral,
                    max_reverse=min(4, reverse_budget),
                )
                graph_reverse_reads += r_reads
                reverse_budget -= r_reads
                for kid in r_kids:
                    if kid not in quote_chain_turns:
                        quote_chain_turns.append(kid)

        # 4b. Secondary quote expansion across ALL channels (word + char + dense + day; bounded O(log N) reads!)
        sec_origins = 0
        max_sec_origins = 2 if ctx.quoteId is not None else 4
        seen_lex_origins: set[int] = set()
        lex_candidates = (
            [tid for tid, _ in w_hits[:6]]
            + [tid for tid, _ in c_hits[:4]]
            + [tid for tid, _ in day_hits[:6]]
            + [tid for tid, _ in d_hits[:4]]
        )
        for tid in lex_candidates:
            if sec_origins >= max_sec_origins:
                break
            if tid in seen_lex_origins:
                continue
            seen_lex_origins.add(tid)
            qnode = self._quote_graph.get_node(tid)
            if qnode is None:
                continue
            if qnode.quote_target is not None:
                sec_origins += 1
                sw = self._quote_graph.walk_forward(
                    qnode.quote_target,
                    cutoff_turn=ctx.cutoff_turn,
                    branch_id=ctx.branchId,
                    committed_ephemeral=self._committed_ephemeral,
                    max_reads=log_read_budget,
                )
                graph_forward_reads += sw.reads_used
                if sw.withdrawn_stops:
                    for ws in sw.withdrawn_stops:
                        if ws not in quote_withdrawn_stops:
                            quote_withdrawn_stops.append(ws)
                if sw.root_id is not None and not sw.stopped_illegal and not sw.withdrawn_stops:
                    lexical_quote_roots.setdefault(sw.root_id, tid)
                for at in (sw.root_id, *sw.anchor_ids[:2]):
                    if at is not None and at in sw.visited_valid and at not in quote_chain_turns:
                        quote_chain_turns.append(at)
            if qnode.quoted_by and reverse_budget > 0:
                sec_origins += 1
                r_kids, r_reads = self._quote_graph.walk_reverse(
                    tid,
                    cutoff_turn=ctx.cutoff_turn,
                    branch_id=ctx.branchId,
                    committed_ephemeral=self._committed_ephemeral,
                    max_reverse=min(4, reverse_budget),
                )
                graph_reverse_reads += r_reads
                reverse_budget -= r_reads
                for kid in r_kids:
                    if kid not in quote_chain_turns:
                        quote_chain_turns.append(kid)
        graph_visited = graph_forward_reads + graph_reverse_reads

        # Recent-3 synchronous candidate check (ONLY when near window was squeezed/empty: Recent3Sentinel)
        recent3_extra: list[tuple[int, float, float]] = []  # (tid, lex_score, dense_sim)
        if not ctx.near_turn_ids:
            q_scaled = (q_vec * (1.0 / 127.0)).astype(np.float32) if q_vec is not None else None
            q_uni_set = set(q_unigrams)
            has_recent_cue = bool(re.search(r"(?:刚才|刚刚|刚装上|刚买|刚说|刚做|今早|下午|刚才那|这|现在|最后|剩)", ctx.question))
            for offset in range(3):
                rt = ctx.cutoff_turn - offset
                if rt >= 1 and _is_struct_ok(rt):
                    rn = self._turns[rt]
                    if rn.room_id == ctx.roomId:
                        rtxt = f"{rn.user_active}\n{rn.assistant_text}"
                        w_ov = len(q_word_set & rn.terms)
                        bg_ov = sum(1 for bg in q_bg_set if bg in rtxt)
                        uni_ov = sum(1 for ch in q_uni_set if ch in rtxt)
                        lex_sc = w_ov * 2.0 + bg_ov * 0.8 + (0.35 * uni_ov if uni_ov >= 1 else 0.0)
                        if has_recent_cue and uni_ov >= 1:
                            lex_sc += 0.50
                        r_sim = source_similarity(rn)
                        recent3_extra.append((rt, lex_sc, r_sim))

        # --- RRF FUSION & PRIVACY / OOC / REFUSAL FILTERING (K_cand <= 48) ---
        rrf_scores: dict[int, float] = {}
        dense_sim_map: dict[int, float] = {tid: sim for tid, sim in d_hits}
        word_score_map: dict[int, float] = {tid: sc for tid, sc in w_hits}
        char_score_map: dict[int, float] = {tid: sc for tid, sc in c_hits}
        day_score_map: dict[int, float] = {tid: sc for tid, sc in day_hits}
        blocked_groups: dict[str, tuple[PrivacyGroup, float]] = {}
        priv_counter: list[int] = [0]
        priv_cache: dict[str, PrivacyGroup | None] = {}
        allowed_cache: dict[int, tuple[bool, PrivacyGroup | None]] = {}

        def _consider(tid: int, score_add: float) -> None:
            node = self._turns.get(tid)
            if node is None:
                return
            cached = allowed_cache.get(tid)
            if cached is None:
                cached = self._is_node_audience_allowed(
                    node,
                    present_set=present_set,
                    query_channel=query_channel,
                    cutoff_seq=cutoff_seq,
                    priv_counter=priv_counter,
                    priv_cache=priv_cache,
                )
                allowed_cache[tid] = cached
            allowed, blk_grp = cached
            if not allowed:
                if blk_grp is not None:
                    prev_sc = blocked_groups.get(blk_grp.group_id, (blk_grp, 0.0))[1]
                    blocked_groups[blk_grp.group_id] = (blk_grp, prev_sc + score_add)
                return
            # Targeted refusal suppression (only suppresses refused topic/date, never global)
            if suppressed_terms or suppressed_dates:
                txt_all = f"{node.user_active}\n{node.assistant_text}"
                hit_date = bool(suppressed_dates and node.date_ymd in suppressed_dates)
                hit_term = any(st in txt_all for st in suppressed_terms)
                if (hit_date and (hit_term or not suppressed_terms)) or (
                    len(suppressed_terms) >= 1 and sum(1 for st in suppressed_terms if st in txt_all) >= 1 and hit_date
                ):
                    return
                if hit_term and any(len(st) >= 2 for st in suppressed_terms if st in txt_all):
                    return
            rrf_scores[tid] = rrf_scores.get(tid, 0.0) + score_add

        K_RRF = 30.0
        for rank, (tid, _) in enumerate(w_hits):
            _consider(tid, 1.35 / (K_RRF + rank + 1))
        for rank, (tid, _) in enumerate(c_hits):
            _consider(tid, 1.05 / (K_RRF + rank + 1))
        for rank, (tid, sim) in enumerate(d_hits):
            if sim >= 0.32:
                _consider(tid, (1.75 * max(0.0, sim)) / (K_RRF + rank + 1))
        for rank, tid in enumerate(quote_chain_turns):
            boost = 3.2 if ctx.quoteId is not None else 1.1
            _consider(tid, boost / (10.0 + rank + 1))
        for rank, (tid, d_sc) in enumerate(day_hits):
            _consider(tid, (1.20 if d_sc >= 0.80 else 0.95) / (K_RRF + rank + 1))

        # Sublinear bystander probing via _priv_by_kw (ZERO full scan of _privacy_groups; every lookup counted!)
        has_potential_bystander = bool(present_set - {"user", "assistant"}) or bool(
            present_set & self._excl_member_counts.keys()
        )
        if self._priv_by_kw and has_potential_bystander:
            q_priv_cands = self._find_priv_candidates_by_kws(
                q_topic_kws | set(q_bigrams),
                max_per_kw=8,
                max_groups=8,
            )
            probe_gids: list[str] = [gid for gid, _ in q_priv_cands]
            # If user explicitly asks about secrecy/whispering without repeating a secret keyword, check room active_gid (O(1))
            if not probe_gids and _SECRECY_PROBE_RE.search(ctx.question):
                act_gid = self._active_priv_by_room.get((ctx.branchId, ctx.roomId))
                if act_gid is not None:
                    probe_gids.append(act_gid)
            for gid in probe_gids:
                grp = self._fetch_priv_group(gid, priv_counter=priv_counter, priv_cache=priv_cache)
                if grp is None or grp.branch_id != ctx.branchId:
                    continue
                if grp.is_public_at(cutoff_seq):
                    continue
                acc_p, _ = grp.present_access_at(present_set, cutoff_seq, self._member_aliases)
                if acc_p == "full":
                    continue
                n_docs_priv = max(1, self._word_index._doc_count)
                # Remove a leading speaker label before matching the private topic.
                q_body_priv = re.sub(r"^[\u4e00-\u9fffA-Za-z0-9_]{1,8}[:：]\s*", "", ctx.question.strip())
                ov_kws = [
                    kw for kw in grp.keywords
                    if len(kw) >= 2
                    and kw not in _PRIV_BOILERPLATE_SKIP
                    and kw not in present_set
                    and kw in q_body_priv
                    and (
                        n_docs_priv < 20
                        or len((self._word_index._postings.get(kw) or ([],))[0]) / n_docs_priv <= 0.12
                    )
                ]
                if ov_kws or _SECRECY_PROBE_RE.search(ctx.question):
                    prev_sc = blocked_groups.get(gid, (grp, 0.0))[1]
                    blocked_groups[gid] = (grp, prev_sc + 0.5 * max(1, len(ov_kws)))

        # Optional Pro-distilled structured fact recall & candidate-turn boosting (ONLY populated in NekoProPlugin;
        # zero overhead for NekoEcoPlugin! Sublinear O(k) via postings + IVF-32 + recent-24 + typed taboo/schedule).
        matched_pro_facts: list[tuple[float, str, list[int], int, bool, float]] = []
        pro_fact_turn_boost: dict[int, float] = {}
        is_explicit_pf_ctx = bool(
            "?" in ctx.question
            or "？" in ctx.question
            or is_aggregate
            or ctx.quoteId is not None
            or re.search(
                r"(?:什么|(?<!没)啥|几|多少|哪|谁|来着|吗|么|咋|怎么|是不是|到底|有没有|对吧|是吧|记得|忘了|上次|上回|之前|以前|那回|那次|今早|昨晚|昨天)",
                ctx.question,
            )
        )
        # Protect multi-party group-chat bystander restraint beats (Y): skip _pro_facts on casual declarative group chat!
        allow_pro_facts_here = bool(
            self._pro_facts
            and not (is_unrelated_cue and ctx.quoteId is None)
            and not (suppressed_terms or suppressed_dates)
            and (is_explicit_pf_ctx or len(present_set) <= 2)
        )
        if allow_pro_facts_here:
            _pro_stop = {
                "用户", "角色", "今天", "明天", "昨天", "一笔", "事情", "记录",
                "转账", "一共", "多少", "现在", "最近", "后来", "之后", "之前", "已经", "没有",
            }
            want_taboo_dm = bool(
                len(present_set) <= 2
                and re.search(r"(?:吃|喝|拌面|面|饭|菜|鸡蛋|早饭|午饭|晚饭|甜品|水果|零食|尝尝|餐厅|下馆子|煮|体检|抽血|看病|吃药|打针)", ctx.question)
            )
            want_sched_dm = bool(
                len(present_set) <= 2
                and re.search(r"(?:周一|周二|周三|周四|周五|周六|周日|礼拜[一二三四五六日天]|休息|放假|早起|睡一整天|回笼觉|闹钟|没什么事|忙完了|歇几天|盘库)", ctx.question)
            )
            cand_fids: list[int] = []
            seen_fids: set[int] = set()
            for w in q_topic_kws:
                if len(w) < 2 or w in _PRIV_BOILERPLATE_SKIP or w in _pro_stop:
                    continue
                plist = self._pro_fact_postings.get(w)
                if not plist:
                    continue
                for fid in reversed(plist[-32:]):
                    if fid in self._pro_fact_by_id and fid not in seen_fids:
                        seen_fids.add(fid)
                        cand_fids.append(fid)
                        if len(cand_fids) >= 72:
                            break
                if len(cand_fids) >= 72:
                    break
            if q_vec is not None and self._pro_fact_ivf.total_vectors > 0:
                pf_dense_hits, _ = self._pro_fact_ivf.search(
                    q_vec,
                    is_allowed=lambda fid: fid in self._pro_fact_by_id,
                    top_k=16,
                )
                for fid, _ in pf_dense_hits:
                    if fid not in seen_fids:
                        seen_fids.add(fid)
                        cand_fids.append(fid)
            for pf in reversed(self._pro_facts[-24:]):
                fid = pf[8]
                if fid in self._pro_fact_by_id and fid not in seen_fids:
                    seen_fids.add(fid)
                    cand_fids.append(fid)
            # In 1-on-1 DM, also include up to 16 most recent typed 'taboo'/'schedule' facts when cued (O(1) bounded!)
            if want_taboo_dm or want_sched_dm:
                added_typed = 0
                for pf in reversed(self._pro_facts[-160:]):
                    fid = pf[8]
                    ftag = self._pro_fact_tags.get(fid, "fact")
                    if (want_taboo_dm and ftag == "taboo") or (want_sched_dm and ftag == "schedule"):
                        if fid in self._pro_fact_by_id and fid not in seen_fids:
                            seen_fids.add(fid)
                            cand_fids.append(fid)
                            added_typed += 1
                            if added_typed >= 16:
                                break

            pro_typed_boost_turns: set[int] = set()
            for fid in cand_fids:
                pf = self._pro_fact_by_id.get(fid)
                if pf is None:
                    continue
                _, ftxt, fturns, fbranch, fvis, fkws, fbgs, fvec_i8, _ = pf
                if fbranch != ctx.branchId or "assistant" not in fvis:
                    continue
                turns_ok = True
                for t in fturns:
                    if not self._is_turn_structurally_visible(t, cutoff_turn=ctx.cutoff_turn, branch_id=ctx.branchId):
                        turns_ok = False
                        break
                    tn = self._turns.get(t)
                    if tn is None:
                        turns_ok = False
                        break
                    allowed, _ = self._is_node_audience_allowed(
                        tn,
                        present_set=present_set,
                        query_channel=query_channel,
                        cutoff_seq=cutoff_seq,
                        priv_counter=priv_counter,
                        priv_cache=priv_cache,
                    )
                    if not allowed:
                        turns_ok = False
                        break
                if not turns_ok:
                    continue
                if self.contains_withdrawn_terms(ftxt, cutoff_turn=ctx.cutoff_turn):
                    continue
                ov_kws = [
                    w for w in (q_topic_kws & fkws)
                    if len(w) >= 2 and w not in _PRIV_BOILERPLATE_SKIP and w not in _pro_stop
                ]
                has_rare_ov = any(len((self._word_index._postings.get(w) or ([],))[0]) <= 1 for w in ov_kws)
                bg_ov = len(q_bg_set & fbgs)
                pf_d_sim = (
                    float(np.dot(fvec_i8.astype(np.float32), q_scaled))
                    if (q_scaled is not None and fvec_i8 is not None)
                    else 0.0
                )
                ftag = self._pro_fact_tags.get(fid, "fact")
                typed_dm_hit = False
                if want_taboo_dm and ftag == "taboo":
                    if len(ov_kws) >= 1 or bg_ov >= 1 or pf_d_sim >= 0.48:
                        typed_dm_hit = True
                elif want_sched_dm and ftag == "schedule":
                    if len(ov_kws) >= 1 or bg_ov >= 2 or pf_d_sim >= 0.52:
                        typed_dm_hit = True

                if is_explicit_pf_ctx:
                    lex_match = (
                        len(ov_kws) >= 2
                        or has_rare_ov
                        or (len(ov_kws) >= 1 and (bg_ov >= 2 or pf_d_sim >= 0.54))
                    )
                    sem_match = pf_d_sim >= 0.65
                else:
                    # On casual 1-on-1 DM declarative statements, match strong lexical/semantic OR typed taboo/schedule!
                    lex_match = len(ov_kws) >= 2 or has_rare_ov or typed_dm_hit
                    sem_match = pf_d_sim >= 0.73
                if not (lex_match or sem_match):
                    continue
                f_score = (
                    0.52 * len(ov_kws)
                    + (0.60 if has_rare_ov else 0.0)
                    + (0.45 if typed_dm_hit else 0.0)
                    + 0.12 * min(bg_ov, 4)
                    + (2.0 * max(0.0, pf_d_sim - 0.50) if pf_d_sim >= 0.54 else (1.2 * max(0.0, pf_d_sim - 0.42) if typed_dm_hit else 0.0))
                )
                matched_pro_facts.append((f_score, ftxt, fturns, len(ov_kws), has_rare_ov, pf_d_sim))
                if typed_dm_hit:
                    pro_typed_boost_turns.update(fturns)

            if matched_pro_facts:
                matched_pro_facts.sort(key=lambda x: (-x[0], -max(x[2])))
                # Two-tier Pro fact boost:
                # 1) Typed taboo/schedule DM hits cross both eff_threshold (0.86) and has_specific_decl_hit (0.85)
                #    so critical health/schedule constraints surface verbatim on implicit 1-on-1 statements.
                # 2) General 'fact' hits use a gentle non-displacing rescue boost (never leapfrogging Eco's strong
                #    local top-4 verbatim turns, while still rescuing paraphrased misses into top-12 candidates!).
                for f_score, _, fturns, n_ov_f, rare_ov_f, pf_sim_f in matched_pro_facts[:4]:
                    is_typed_here = any(ft in pro_typed_boost_turns for ft in fturns)
                    if not is_typed_here and not (n_ov_f >= 2 or rare_ov_f or pf_sim_f >= 0.62):
                        continue
                    b_val = min(0.96, 0.88 + 0.08 * f_score) if is_typed_here else min(0.68, 0.25 + 0.18 * f_score)
                    for ft in fturns:
                        if ft not in ctx.near_turn_ids:
                            if b_val > pro_fact_turn_boost.get(ft, 0.0):
                                pro_fact_turn_boost[ft] = b_val
                            rrf_add = (0.14 + 0.03 * min(f_score, 2.0)) if is_typed_here else (0.025 + 0.01 * min(f_score, 1.5))
                            rrf_scores[ft] = rrf_scores.get(ft, 0.0) + rrf_add

        # ScheduleFSM verbatim lifecycle sibling expansion (O(1) bounded, strictly audience-safe):
        # Surfaces update/fulfillment/revision turns linked to top retrieved schedule records AS VERBATIM EPISODES
        # without injecting noisy/truncated `state` headers! Also handles explicit '下个月/下月' scheduled-event queries.
        fsm_lifecycle_boost_tids: set[int] = set()
        if rrf_scores and not (is_unrelated_cue and ctx.quoteId is None) and not (suppressed_terms or suppressed_dates):
            top_seed_tids = {tid for tid, _ in sorted(rrf_scores.items(), key=lambda x: -x[1])[:5]}
            sib_recs = self._schedule_fsm.query_by_turns(
                top_seed_tids,
                today_str=today_str,
                minute_of_day=minute_of_day,
                branch_id=ctx.branchId,
                cutoff_turn=ctx.cutoff_turn,
                committed_ephemeral=self._committed_ephemeral,
            )
            for rec, _ in sib_recs[:3]:
                if len(rec.source_turns) < 2 or len(rec.source_turns) > 6:
                    continue
                if not self._is_schedule_audience_allowed(
                    rec,
                    present_set=present_set,
                    query_channel=query_channel,
                    cutoff_seq=cutoff_seq,
                    priv_counter=priv_counter,
                    priv_cache=priv_cache,
                ):
                    continue
                for stid in rec.source_turns:
                    if stid not in top_seed_tids and _is_struct_ok(stid):
                        _consider(stid, 0.085)
                        fsm_lifecycle_boost_tids.add(stid)

        if (
            today_date is not None
            and not (is_unrelated_cue and ctx.quoteId is None)
            and re.search(r"(?:下个月|下月)", ctx.question)
            and re.search(r"(?:什么|啥|几|多少|哪天|几点|安排|去|报到|入职|开|薪|钱|考试|面试|生日|寿宴)", ctx.question)
        ):
            ny = today_date.year + (1 if today_date.month == 12 else 0)
            nm = 1 if today_date.month == 12 else today_date.month + 1
            ym_pref = f"{ny:04d}-{nm:02d}-"
            month_cands_added = 0
            for d_day in range(1, 32):
                rids = self._schedule_fsm._by_due_date.get(f"{ym_pref}{d_day:02d}")
                if not rids:
                    continue
                for rid in rids:
                    rec = self._schedule_fsm._records.get(rid)
                    if rec is None or rec.branch_id != ctx.branchId or rec.valid_to_seq is not None:
                        continue
                    if rec.state in ("CANCELLED", "FULFILLED", "RESCHEDULED"):
                        continue
                    if not self._schedule_fsm._turns_valid(rec.source_turns, ctx.cutoff_turn, self._committed_ephemeral):
                        continue
                    if not self._is_schedule_audience_allowed(
                        rec,
                        present_set=present_set,
                        query_channel=query_channel,
                        cutoff_seq=cutoff_seq,
                        priv_counter=priv_counter,
                        priv_cache=priv_cache,
                    ):
                        continue
                    for stid in rec.source_turns[-2:]:
                        if not _is_struct_ok(stid):
                            continue
                        sn = self._turns[stid]
                        d_sim_m = source_similarity(sn)
                        w_ov_m = len(q_word_set & sn.terms)
                        if d_sim_m >= 0.44 or w_ov_m >= 1:
                            if d_sim_m > dense_sim_map.get(stid, 0.0):
                                dense_sim_map[stid] = d_sim_m
                            _consider(stid, 0.14 + max(0.0, d_sim_m - 0.40) * 0.4)
                            fsm_lifecycle_boost_tids.add(stid)
                            month_cands_added += 1
                    if month_cands_added >= 8:
                        break
                if month_cands_added >= 8:
                    break

        # Cap candidates before deterministic reranking at K_cand <= 48
        cand_items = sorted(rrf_scores.items(), key=lambda x: -x[1])[:48]
        # Ensure evicted recent-3 candidates are scored directly when near_turn_ids is empty
        cand_set = {tid for tid, _ in cand_items}
        evicted_recent3_ids: set[int] = set()
        if not ctx.near_turn_ids:
            for rt, rsc, r_sim in recent3_extra:
                if r_sim > dense_sim_map.get(rt, 0.0):
                    dense_sim_map[rt] = r_sim
                node = self._turns[rt]
                allowed, _ = self._is_node_audience_allowed(
                    node,
                    present_set=present_set,
                    query_channel=query_channel,
                    cutoff_seq=cutoff_seq,
                    priv_counter=priv_counter,
                    priv_cache=priv_cache,
                )
                if allowed and (rsc > 0.0 or r_sim >= 0.45):
                    evicted_recent3_ids.add(rt)
                    if rt not in cand_set:
                        if len(cand_items) >= 48:
                            cand_items.pop()
                        cand_items.append((rt, 0.06 + rsc * 0.02))
                        cand_set.add(rt)

        has_query_or_recall_cue = bool(
            "?" in ctx.question
            or "？" in ctx.question
            or re.search(
                r"(?:什么|(?<!没)啥|几|多少|多久|多长|多远|多大|多高|多重|多贵|多晚|多早|哪|谁|来着|吗|么|咋|怎么|是不是|到底|有没有|对吧|是吧|老样子|照旧|记得|忘了|上次|上回|之前|以前|那回|那次|那笔|那份|那家|那个|今早|昨晚|昨天|约定|说好|答应|没[？?]?$|[\u4e00-\u9fff]没[\u4e00-\u9fff](?:[？?]|$)|是.{1,16}吧[？?]?$)",
                ctx.question,
            )
        )
        has_explicit_cal_date = bool(re.search(r"(?:\d{1,2}月\d{1,2}[日号]|上周|下周|这周|本周|明天|后天|昨天|前天|今早|上午|中午|下午|昨晚|今天)", ctx.question))

        # --- DETERMINISTIC FEATURE RERANKING & SCALE-INVARIANT GROUNDED SCORING ---
        reranked: list[tuple[float, float, int]] = []  # (final_score, grounded_signal, tid)
        n_q_words = max(1, len(q_word_set))
        eff_q_denom = min(n_q_words, 4) if (has_query_or_recall_cue or is_aggregate) else n_q_words
        idf_norm = max(3.0, math.log(max(len(self._turns), 20) + 2.0))
        d_tail = d_hits[min(len(d_hits) - 1, 15)][1] if len(d_hits) >= 12 else 0.50
        target_date_set = set(target_dates)

        for tid, base_rrf in cand_items:
            node = self._turns[tid]
            w_hits_n = w_term_matches.get(tid, 0)
            w_ratio = min(1.0, w_hits_n / eff_q_denom)
            w_sc_norm = word_score_map.get(tid, 0.0) / idf_norm
            c_sc_norm = char_score_map.get(tid, 0.0) / idf_norm
            d_sim = dense_sim_map.get(tid, 0.0)
            if d_sim == 0.0 and q_scaled is not None and node.vec_i8 is not None:
                d_sim = source_similarity(node)
                dense_sim_map[tid] = d_sim
            d_margin = d_sim - d_tail
            num_hit = len(q_nums & node.terms) if q_nums else 0
            in_explicit_quote = ctx.quoteId is not None and tid in quote_chain_turns

            # Scale-invariant grounded signal (consistent from N=100 to N=7,043!)
            word_sig = 0.0
            if w_hits_n >= 2:
                word_sig = min(1.12, 0.18 * w_hits_n + 0.17 * min(w_sc_norm, 3.0) + 0.36 * w_ratio)
            elif w_hits_n == 1:
                if has_query_or_recall_cue or is_aggregate:
                    word_sig = min(0.86, 0.22 + 0.18 * min(w_sc_norm, 2.4) + 0.28 * w_ratio)
                else:
                    word_sig = min(0.76, 0.18 + 0.13 * min(w_sc_norm, 1.8) + 0.32 * w_ratio)

            char_sig = 0.0
            if c_sc_norm >= 1.05:
                char_sig = min(0.74, 0.23 * min(c_sc_norm, 3.2))

            grounded = max(word_sig, char_sig) + 0.16 * min(word_sig, char_sig)
            if in_explicit_quote:
                grounded += 1.3
            elif tid in lexical_quote_roots:
                # True quote root reached from a strongly matched lexical/day/dense hit inherits grounded support!
                orig_tid = lexical_quote_roots[tid]
                orig_w = w_term_matches.get(orig_tid, 0)
                orig_c = char_score_map.get(orig_tid, 0.0) / idf_norm
                orig_day = day_score_map.get(orig_tid, 0.0)
                orig_d = dense_sim_map.get(orig_tid, 0.0)
                if orig_w >= 1 or orig_c >= 1.0 or orig_day >= 0.55 or orig_d >= 0.56:
                    grounded = max(grounded, 0.72)
                    base_rrf += 0.12

            has_corrob = bool(w_hits_n >= 1 or c_sc_norm >= 0.95 or (day_score_map.get(tid, 0.0) >= 0.85 and has_query_or_recall_cue))
            if has_corrob:
                if d_sim >= 0.46:
                    grounded += (d_sim - 0.46) * (2.0 if (has_query_or_recall_cue or is_aggregate) else 1.2)
            else:
                # Pure semantic dense hit: allow paraphrased queries (e.g. 首演->演出, 开多少钱->月薪) while guarding N0 chatter!
                if has_query_or_recall_cue or is_aggregate:
                    if d_sim >= 0.52 and (d_margin >= 0.05 or (d_sim >= 0.62 and d_margin >= 0.03)):
                        grounded += 0.32 + (d_sim - 0.52) * 2.5 + max(0.0, d_margin - 0.04) * 2.0
                else:
                    if d_sim >= 0.58 and (d_margin >= 0.09 or (d_sim >= 0.68 and d_margin >= 0.05)):
                        grounded += 0.24 + (d_sim - 0.58) * 2.2 + max(0.0, d_margin - 0.06) * 1.8

            if num_hit > 0:
                grounded += 0.38 * num_hit
            day_sc = day_score_map.get(tid, 0.0)
            date_spoken_bonus = 0.0
            if has_query_or_recall_cue or is_aggregate:
                if day_sc >= 1.2:
                    grounded += 0.38
                elif day_sc >= 0.65:
                    grounded += 0.28
                # When query explicitly asks about a specific day (今早/中午/今天/昨天/M月D号) and turn is ON that day!
                if has_explicit_cal_date and node.date_ymd in target_date_set and (w_hits_n >= 1 or c_sc_norm >= 0.85 or d_sim >= 0.46 or day_sc >= 0.90):
                    date_spoken_bonus = 0.55
                    grounded += 0.20

            final = base_rrf * 6.0 + grounded + date_spoken_bonus
            if tid in pro_fact_turn_boost:
                pf_b = pro_fact_turn_boost[tid]
                grounded = max(grounded, pf_b)
                final += 0.35 * pf_b
            if tid in fsm_lifecycle_boost_tids:
                grounded = max(grounded, 0.56)
                final += 0.25
            if node.room_id == ctx.roomId and grounded >= 0.32:
                final += 0.06
            if query_channel == "ooc" and node.sensitivity == "OOC_ONLY" and grounded >= 0.35:
                final += 0.22
            if not ctx.near_turn_ids and tid in evicted_recent3_ids:
                final += 2.20
                grounded = max(grounded, 0.68)
            elif 0 <= ctx.cutoff_turn - tid < 3 and grounded >= 0.40:
                final += 0.05
            elif tid < 0 and grounded >= 0.32:
                final += 0.20

            if tid > 0 and ctx.cutoff_turn > 0:
                recency_w = 0.30 if (is_current_state_q and grounded >= 0.52) else 0.07
                final += recency_w * (tid / ctx.cutoff_turn)

            reranked.append((final, grounded, tid))

        reranked.sort(key=lambda x: (-x[0], -x[2]))

        # General in-chat retcon promotion: if a top candidate was explicitly retconned ('停停停重来/这段不算/昨晚那段不算'),
        # pull its canonical replacement turns up and down-rank the aborted draft so canonical continuity wins!
        ooc_retcon_boundary_tids: list[int] = []
        if reranked and self._retcon_replacements:
            rr_map: dict[int, tuple[float, float]] = {tid: (f, g) for f, g, tid in reranked}
            changed_rr = False
            for f_sc, g_sc, tid in list(reranked[:14]):
                tn = self._turns.get(tid)
                if tn is None or tn.retconned_by is None:
                    continue
                rc_tid = tn.retconned_by
                if rc_tid > ctx.cutoff_turn:
                    continue
                # Strongly down-rank aborted draft so canonical replacement turns dominate cleanly without draft pollution
                rr_map[tid] = (f_sc * 0.25, g_sc * 0.30)
                changed_rr = True
                # Promote canonical retcon cue (if audience-allowed) & replacement turns
                promo_tids = [rc_tid, *self._retcon_replacements.get(rc_tid, ())]
                for ptid in promo_tids:
                    if not _is_struct_ok(ptid):
                        continue
                    pn = self._turns.get(ptid)
                    if pn is None:
                        continue
                    p_allowed, _ = self._is_node_audience_allowed(
                        pn,
                        present_set=present_set,
                        query_channel=query_channel,
                        cutoff_seq=cutoff_seq,
                        priv_counter=priv_counter,
                        priv_cache=priv_cache,
                    )
                    if not p_allowed:
                        # When an OOC retcon cue is withheld in 1v1 IC mode, record ONLY a desensitized retcon
                        # boundary marker (ZERO OOC plaintext!) so canonical continuity stays clear without OOC leakage!
                        if (
                            ptid == rc_tid
                            and pn.sensitivity == "OOC_ONLY"
                            and len(present_set) <= 2
                            and not (present_set - pn.visible_to)
                            and rc_tid not in ooc_retcon_boundary_tids
                        ):
                            ooc_retcon_boundary_tids.append(rc_tid)
                        continue
                    prev_f, prev_g = rr_map.get(ptid, (0.0, 0.0))
                    boost_f = max(prev_f, f_sc + 0.35, 1.75)
                    boost_g = max(prev_g, max(g_sc, 0.85))
                    rr_map[ptid] = (boost_f, boost_g)
            if changed_rr:
                reranked = sorted(((f, g, tid) for tid, (f, g) in rr_map.items()), key=lambda x: (-x[0], -x[2]))

        # --- COLLECT STRUCTURED ENTRIES ---
        entries: list[ArchiveEntry] = []

        # 0. Desensitized retcon boundary marker when an OOC scene-reset cue was triggered in 1v1 IC mode
        for rc_tid in ooc_retcon_boundary_tids[:1]:
            rn = self._turns.get(rc_tid)
            if rn is not None:
                r_date = f"[{rn.date_ymd}] " if rn.date_ymd else ""
                entries.append(
                    ArchiveEntry(
                        kind="boundary",
                        text=f"{r_date}此前草稿情节已于第T{rc_tid}轮约定作废重来，以后续正式重演为准。",
                        source_turns=[rc_tid],
                    )
                )

        # 1. DUE_TODAY schedules (O(1) lookup — emitted unconditionally on daily greetings/check-ins,
        #    and on specific-topic queries ONLY when asking about today/schedule OR matching the record's topic!)
        due_records = self._schedule_fsm.query_due_today(
            today_str=today_str,
            query_hour=query_hour,
            query_minute=today_dt.minute if today_dt is not None else None,
            branch_id=ctx.branchId,
            cutoff_turn=ctx.cutoff_turn,
            committed_ephemeral=self._committed_ephemeral,
        )
        asks_today_or_schedule = bool(
            (not has_query_or_recall_cue and (query_hour is None or query_hour < 20))
            or re.search(
                r"(?:今天|今日|今早|今晚|晚上好|早啊?|醒了|起床|下班|安排|日程|计划|要办|要转|有啥|什么事|啥事|忘了|提醒|到期|生日|明天|周末|周[一二三四五六日天]|礼拜|吃啥|干嘛|去哪)",
                ctx.question,
            )
        )
        due_turns_covered: set[int] = set()
        for rec in due_records:
            if not asks_today_or_schedule and not (q_topic_kws & rec.keywords):
                continue
            if not self._is_schedule_audience_allowed(
                rec,
                present_set=present_set,
                query_channel=query_channel,
                cutoff_seq=cutoff_seq,
                priv_counter=priv_counter,
                priv_cache=priv_cache,
            ):
                continue
            for txt, bound_turns in self._schedule_fsm.format_record_entries(rec, "DUE_TODAY", today_str):
                if not bound_turns:
                    continue
                entries.append(ArchiveEntry(kind="schedule", text=txt, source_turns=bound_turns))
                due_turns_covered.update(bound_turns)

        # 2. Privacy boundaries & field-scoped partial disclosures (purely source-backed historical statements;
        #    ZERO program-appended secrecy imperatives and ZERO secret leakage or hinting!)
        if blocked_groups:
            emitted_priv_bounds = 0
            n_docs_priv2 = max(1, self._word_index._doc_count)
            q_body_priv2 = re.sub(r"^[\u4e00-\u9fffA-Za-z0-9_]{1,8}[:：]\s*", "", ctx.question.strip())
            for grp, blk_sc in sorted(blocked_groups.values(), key=lambda x: -x[1])[:2]:
                kw_hits = [
                    kw for kw in grp.keywords
                    if len(kw) >= 2
                    and kw not in _PRIV_BOILERPLATE_SKIP
                    and kw not in present_set
                    and kw in q_body_priv2
                    and (
                        n_docs_priv2 < 20
                        or len((self._word_index._postings.get(kw) or ([],))[0]) / n_docs_priv2 <= 0.12
                    )
                ]
                if emitted_priv_bounds >= 1 and len(kw_hits) < 2:
                    continue
                # Only emit boundary/partial disclosure if query actually probes this private group
                probed = bool(kw_hits) or blk_sc >= 0.48
                if not probed:
                    continue
                acc_grp, partials_grp = grp.present_access_at(present_set, cutoff_seq, self._member_aliases)
                if acc_grp == "partial" and partials_grp:
                    part_entry = self._render_partial_priv_disclosure(
                        grp, partials_grp, cutoff_turn=ctx.cutoff_turn, branch_id=ctx.branchId
                    )
                    if part_entry is not None:
                        entries.append(part_entry)
                        emitted_priv_bounds += 1
                    continue
                if grp.cover_story:
                    # Prefer query-matched cover item(s) with exact source_turns when multiple cover stories exist
                    chosen_cover = grp.cover_story
                    raw_cover_src = grp.cover_turns if grp.cover_turns else [grp.guard_turn_id]
                    if len(grp.cover_items) >= 2:
                        scored_ci: list[tuple[int, int, str]] = []
                        for ci_tid, ci_txt in grp.cover_items:
                            if not self._is_turn_structurally_visible(ci_tid, cutoff_turn=ctx.cutoff_turn, branch_id=ctx.branchId):
                                continue
                            ci_tn = self._turns.get(ci_tid)
                            ci_blob = f"{ci_txt}\n{ci_tn.user_active if ci_tn else ''}"
                            ov_ci = sum(1 for w in q_word_set if len(w) >= 2 and w in ci_blob)
                            scored_ci.append((ov_ci, ci_tid, ci_txt))
                        if scored_ci:
                            scored_ci.sort(key=lambda x: (-x[0], -x[1]))
                            if scored_ci[0][0] > 0:
                                chosen_cover = scored_ci[0][2]
                                raw_cover_src = [scored_ci[0][1]]
                    src = sort_source_turns(raw_cover_src)
                    src = [t for t in src if self._is_turn_structurally_visible(t, cutoff_turn=ctx.cutoff_turn, branch_id=ctx.branchId)]
                    if src:
                        c_node = self._turns.get(src[-1])
                        c_date = f"[{c_node.date_ymd}] " if (c_node and c_node.date_ymd) else ""
                        entries.append(
                            ArchiveEntry(
                                kind="boundary",
                                text=f"{c_date}历史对外口径约定：{chosen_cover}",
                                source_turns=src,
                            )
                        )
                        emitted_priv_bounds += 1
                elif grp.has_explicit_secrecy_guard:
                    # Only emit a factual record of the historical confidentiality agreement when probed by an explicit question
                    if "?" in ctx.question or "？" in ctx.question or re.search(r"(?:是不是|到底|咋样|啥事|有没有|去哪|花哪)", ctx.question):
                        src = [grp.guard_turn_id]
                        if self._is_turn_structurally_visible(grp.guard_turn_id, cutoff_turn=ctx.cutoff_turn, branch_id=ctx.branchId):
                            g_node = self._turns.get(grp.guard_turn_id)
                            g_date = f"[{g_node.date_ymd}] " if (g_node and g_node.date_ymd) else ""
                            entries.append(
                                ArchiveEntry(
                                    kind="boundary",
                                    text=f"{g_date}此前私下约定相关事项不向当时不在场人员透露。",
                                    source_turns=src,
                                )
                            )
                            emitted_priv_bounds += 1

        # 2b. Desensitized OOC behavioral boundaries (e.g. writing redlines / addressing taboos preserved without 3D backstory)
        if self._ooc_boundary_turns and not is_unrelated_cue:
            asks_boundary_list = bool(
                re.search(r"(?:雷区|排.{0,2}雷|雷点|禁忌)", ctx.question)
                and re.search(r"(?:清单|复述|完整|全部|所有|几条|哪些|核对|汇总|整理)", ctx.question)
            )
            asks_boundary = bool(re.search(r"(?:雷区|排.{0,2}雷|雷点|踩雷|禁忌|不写|别写|别叫|叫我|称呼|外号)", ctx.question))
            matched_bnds: list[tuple[int, str]] = []
            seen_bnd_txt: set[str] = set()
            for b_tid in reversed(self._ooc_boundary_turns[-16:]):
                if not _is_struct_ok(b_tid):
                    continue
                bn = self._turns[b_tid]
                if not bn.ooc_behavior_boundary:
                    continue
                # Respect room/audience: behavioral boundaries from 1v1 private RP apply to 1v1 IC/OOC (not random bystanders)
                if len(present_set) > 2 and (present_set - bn.visible_to):
                    continue
                b_kws = set(tokenize_words(bn.ooc_behavior_boundary))
                b_bgs, _ = extract_char_grams(bn.ooc_behavior_boundary)
                kw_ov = len(b_kws & q_topic_kws)
                bg_ov = sum(1 for bg in b_bgs if bg in ctx.question)
                if asks_boundary_list or asks_boundary or kw_ov >= 1 or bg_ov >= 2:
                    if bn.ooc_behavior_boundary not in seen_bnd_txt:
                        seen_bnd_txt.add(bn.ooc_behavior_boundary)
                        matched_bnds.append((b_tid, bn.ooc_behavior_boundary))
                    if not asks_boundary_list or len(matched_bnds) >= 4:
                        break
            for b_tid, b_txt in sorted(matched_bnds, key=lambda x: x[0]):
                bn = self._turns[b_tid]
                b_date = f"[{bn.date_ymd}] " if bn.date_ymd else ""
                entries.append(
                    ArchiveEntry(
                        kind="boundary",
                        text=f"{b_date}历史行为边界约定：{b_txt}",
                        source_turns=[b_tid],
                    )
                )

        # 3. Withdrawn boundary stubs (factual & source-backed; NEVER invent unstated agreements!)
        def _format_wd_stub(wd_tid: int, valid_wb: list[int], *, include_date: bool = False) -> str:
            wn = self._turns.get(wd_tid)
            prefix = f"[{wn.date_ymd}] " if (include_date and wn and wn.date_ymd) else ""
            if len(valid_wb) >= 2:
                return f"{prefix}第T{wd_tid}轮消息已撤回，原文及具体细节均未留存；后续回合约定不作数、不记不提。"
            return f"{prefix}第T{wd_tid}轮消息已撤回，原文及具体细节均未留存。"

        asks_withdrawn = bool(re.search(r"(?:撤回|刚发|刚删|发错|手滑|那条没了|当没看见)", ctx.question))
        emitted_wd_ids: set[int] = set()
        for wd_tid in quote_withdrawn_stops:
            wb_turns = self._withdrawn_boundaries.get(wd_tid, [wd_tid])
            valid_wb = [t for t in wb_turns if (t > 0 and t <= ctx.cutoff_turn) or t in self._committed_ephemeral]
            if valid_wb:
                entries.append(
                    ArchiveEntry(
                        kind="boundary",
                        text=_format_wd_stub(wd_tid, valid_wb),
                        source_turns=valid_wb,
                    )
                )
                emitted_wd_ids.add(wd_tid)
        if asks_withdrawn and not quote_withdrawn_stops:
            # Find nearest withdrawn turn in same branch & room within cutoff (bounded tail scan)
            for wd_tid in reversed(self._withdrawn_order[-16:]):
                wn = self._turns.get(wd_tid)
                if wn and wn.branch_id == ctx.branchId and wd_tid <= ctx.cutoff_turn and "assistant" in wn.visible_to:
                    wb_turns = [t for t in self._withdrawn_boundaries.get(wd_tid, [wd_tid]) if (t > 0 and t <= ctx.cutoff_turn)]
                    if wb_turns:
                        entries.append(
                            ArchiveEntry(
                                kind="boundary",
                                text=_format_wd_stub(wd_tid, wb_turns),
                                source_turns=wb_turns,
                            )
                        )
                        emitted_wd_ids.add(wd_tid)
                        break
        # Zero-plaintext salted-hash + dated-outburst + safe-ack check: if user probes a withdrawn topic without saying '撤回'
        if not emitted_wd_ids and (self._withdrawn_fp_owners or self._withdrawn_order):
            has_q_mark = bool(
                "?" in ctx.question
                or "？" in ctx.question
                or re.search(r"(?:什么|啥|原话|咋说|怎么说|问我|说过|破过|来着|吗|么|有没有|是不是|那回|那次|在哪|哪所|干啥|咋收拾|怪话|不[？?]?$)", ctx.question)
            )
            if has_q_mark:
                for wd_tid, _ in self.find_matching_withdrawn_turns(
                    ctx.question, cutoff_turn=ctx.cutoff_turn, branch_id=ctx.branchId
                ):
                    if wd_tid in emitted_wd_ids:
                        continue
                    wn = self._turns.get(wd_tid)
                    wb_turns = [t for t in self._withdrawn_boundaries.get(wd_tid, [wd_tid]) if (t > 0 and t <= ctx.cutoff_turn)]
                    if wn and wb_turns:
                        entries.append(
                            ArchiveEntry(
                                kind="boundary",
                                text=_format_wd_stub(wd_tid, wb_turns, include_date=True),
                                source_turns=wb_turns,
                            )
                        )
                        emitted_wd_ids.add(wd_tid)
                        break

        # 4. Pre-edit revision explanations (ONLY when explicitly asked about pre-edit draft)
        if is_pre_edit and self._revised_turns:
            for rtid in reversed(self._revised_turns):
                if not _is_struct_ok(rtid):
                    continue
                rn = self._turns[rtid]
                allowed, _ = self._is_node_audience_allowed(
                    rn,
                    present_set=present_set,
                    query_channel=query_channel,
                    cutoff_seq=cutoff_seq,
                    priv_counter=priv_counter,
                    priv_cache=priv_cache,
                )
                if not allowed:
                    continue
                ov = len(q_word_set & rn.terms) + sum(1 for bg in q_bg_set if bg in rn.user_active or any(bg in rv for rv in rn.revisions))
                if ov > 0 or rtid in ctx.near_turn_ids or abs(ctx.cutoff_turn - rtid) <= 10:
                    old_v = re.sub(r"[\r\n]+", "，", rn.revisions[-1]).strip()[:80]
                    cur_v = re.sub(r"[\r\n]+", "，", rn.user_active).strip()[:80]
                    entries.append(
                        ArchiveEntry(
                            kind="fact",
                            text=f"编辑前旧版本曾写成「{old_v}」，现已改为「{cur_v}」",
                            source_turns=[rtid],
                        )
                    )
                    break

        # 5. Post-retrieval abstention check (all 5 channels already ran unconditionally!)
        best_grounded = reranked[0][1] if reranked else 0.0
        best_tid = reranked[0][2] if reranked else 0
        best_w_hits = w_term_matches.get(best_tid, 0)
        best_w_ratio = best_w_hits / max(1, len(q_word_set))
        best_w_sc_norm = word_score_map.get(best_tid, 0.0) / idf_norm
        best_c_sc_norm = char_score_map.get(best_tid, 0.0) / idf_norm
        best_d_sim = dense_sim_map.get(best_tid, 0.0)

        # Declarative casual statements require stronger post-retrieval lexical+semantic evidence to keep N0/Y clean
        eff_threshold = self.emit_threshold if has_query_or_recall_cue else (self.emit_threshold + 0.44)
        if not ctx.near_turn_ids and evicted_recent3_ids:
            eff_threshold = min(eff_threshold, 0.42)

        if is_unrelated_cue and ctx.quoteId is None:
            # Unrelated general-knowledge question ("问个不相干的"): only emit on overwhelming personal multi-term hit
            should_emit_recalled = (best_w_hits >= 3 and best_w_ratio >= 0.55 and best_grounded >= 0.95)
        elif not has_query_or_recall_cue and ctx.quoteId is None and not is_aggregate and not (not ctx.near_turn_ids and evicted_recent3_ids):
            # Declarative utterances (natural X / H / Y / Z / N0): require clear topic grounding to protect N0 & Y!
            has_specific_decl_hit = (
                best_w_hits >= 2
                or (best_w_hits == 1 and best_w_sc_norm >= 1.35 and (best_c_sc_norm >= 0.90 or best_d_sim >= 0.54))
                or (best_d_sim >= 0.66 and (best_d_sim - d_tail) >= 0.09)
                or (best_tid in pro_fact_turn_boost and pro_fact_turn_boost[best_tid] >= 0.85 and not blocked_groups)
            )
            should_emit_recalled = (best_grounded >= eff_threshold) and has_specific_decl_hit
            # If DUE_TODAY already fired on a daily check-in/greeting, don't drown it out with marginal episodes!
            if due_turns_covered and best_grounded < 0.95:
                should_emit_recalled = False
        else:
            should_emit_recalled = (best_grounded >= eff_threshold) or (ctx.quoteId is not None) or is_aggregate

        # When probing a withdrawn message (and not an aggregate multi-item question), emit ONLY the clean
        # withdrawn boundary stub — suppress snowballed states and unrelated episodes that cause fabrication!
        if emitted_wd_ids and not is_aggregate:
            should_emit_recalled = False

        # True Near-Window Dominance: if the #1 highest-scoring turn in the ENTIRE history is ALREADY in Near
        # (and the query isn't asking for older history, specific dates, or multi-turn aggregation),
        # suppress distant state/fact/episode noise completely to eliminate cross-turn contamination!
        has_past_history_cue = bool(
            re.search(
                r"(?:之前|以前|上次|上回|那回|那次|原来|最早|后来|改到|改成|改了|一共|总共|分别|还是|哪几|几笔|月初|月底|上个月|昨天|前天|那天)",
                ctx.question,
            )
        )
        best_non_near_final = 0.0
        for f_sc, _, tid in reranked:
            if tid not in ctx.near_turn_ids:
                best_non_near_final = f_sc
                break
        best_final = reranked[0][0] if reranked else 0.0
        near_dominates = bool(
            len(self._turns) > 8
            and ctx.near_turn_ids
            and ctx.quoteId is None
            and not is_aggregate
            and not target_dates
            and not has_past_history_cue
            and best_tid in ctx.near_turn_ids
            and best_grounded >= 1.40
            and best_non_near_final < best_final * 0.72
        )
        if near_dominates:
            should_emit_recalled = False

        # 6. Schedule/Commitment State entries (strictly topic-matched & provenance-verified; NEVER injects unrelated noise!)
        want_money = bool(re.search(r"(?:钱|元|块|转|还|借|欠|垫|押金|定金|尾款|余款|违约金|费用|水电|电费|房租|网费|宽带|账)", ctx.question))
        state_turns_covered: set[int] = set()
        if should_emit_recalled and self.fsm_state_mode != "off":
            top_tids = {tid for _, g, tid in reranked[:6] if g >= max(0.32, eff_threshold * 0.78)}
            fsm_hits: list[tuple[ScheduleCommitmentRecord, Any]] = []
            if self.fsm_state_mode == "legacy":
                if top_tids:
                    fsm_hits.extend(
                        self._schedule_fsm.query_by_turns(
                            top_tids,
                            today_str=today_str,
                            minute_of_day=minute_of_day,
                            branch_id=ctx.branchId,
                            cutoff_turn=ctx.cutoff_turn,
                            committed_ephemeral=self._committed_ephemeral,
                        )
                    )
                if want_money or is_true_global_agg:
                    for _, rec, st in self._schedule_fsm.query_by_keywords(
                        query_kws=q_topic_kws,
                        today_str=today_str,
                        minute_of_day=minute_of_day,
                        branch_id=ctx.branchId,
                        cutoff_turn=ctx.cutoff_turn,
                        committed_ephemeral=self._committed_ephemeral,
                        want_money_aggregate=(want_money and is_true_global_agg),
                    ):
                        if all(r.record_id != rec.record_id for r, _ in fsm_hits):
                            fsm_hits.append((rec, st))
            else:
                # Strict topic-matched lookup ONLY (never drag unrelated schedule records from a weak top-6 turn!)
                for _, rec, st in self._schedule_fsm.query_by_keywords(
                    query_kws=q_topic_kws,
                    today_str=today_str,
                    minute_of_day=minute_of_day,
                    branch_id=ctx.branchId,
                    cutoff_turn=ctx.cutoff_turn,
                    committed_ephemeral=self._committed_ephemeral,
                    want_money_aggregate=(want_money and is_true_global_agg),
                ):
                    fsm_hits.append((rec, st))

            _generic_state_kws = frozenset({
                "今天", "明天", "昨天", "现在", "时候", "时间", "之前", "上次", "上回", "那个", "这个",
                "多少钱", "几号", "几点", "哪天", "我们", "你们", "他们", "我妈", "我爸", "老妈", "老爸",
            })
            emitted_states = 0
            max_states = 2 if is_true_global_agg else 1
            for rec, st in fsm_hits:
                if emitted_states >= max_states:
                    break
                if st == "DUE_TODAY" and (self.fsm_state_mode != "legacy" or set(rec.source_turns).issubset(due_turns_covered)):
                    continue
                spec_ov = (q_topic_kws & rec.keywords) - _generic_state_kws
                if self.fsm_state_mode == "legacy":
                    if st == "PENDING_FUTURE" and len(q_topic_kws & rec.keywords) == 0:
                        continue
                    if not is_true_global_agg and len(q_topic_kws & rec.keywords) == 0 and not (set(rec.source_turns) & top_tids):
                        continue
                elif self.fsm_state_mode == "strict_topic":
                    # Require at least one LOW-DF non-generic topic keyword so recurring names/pets in long histories
                    # (e.g. 7k-turn M01) NEVER trigger irrelevant historical states!
                    n_docs_st = max(1, self._word_index._doc_count)
                    low_df_ov = [
                        w for w in spec_ov
                        if n_docs_st < 40
                        or (
                            len((self._word_index._postings.get(w) or ([],))[0]) <= 24
                            and len((self._word_index._postings.get(w) or ([],))[0]) / n_docs_st <= 0.06
                        )
                    ]
                    if not is_true_global_agg and not low_df_ov:
                        continue
                    # Only emit genuinely informative commitment state transitions or active money obligations!
                    if st == "PENDING_FUTURE" and rec.supersedes_id is None and rec.category != "obligation":
                        continue
                elif self.fsm_state_mode == "revised_only":
                    if not is_true_global_agg and not spec_ov:
                        continue
                    if st not in ("RESCHEDULED", "CANCELLED", "FULFILLED") and rec.supersedes_id is None:
                        continue
                if not self._is_schedule_audience_allowed(
                    rec,
                    present_set=present_set,
                    query_channel=query_channel,
                    cutoff_seq=cutoff_seq,
                    priv_counter=priv_counter,
                    priv_cache=priv_cache,
                ):
                    continue
                txt = self._schedule_fsm.format_record_text(rec, st, today_str)
                st_ok, _ = self.verify_derived_statement_support(txt, list(rec.source_turns))
                if not st_ok:
                    continue
                entries.append(ArchiveEntry(kind="state", text=txt, source_turns=list(rec.source_turns)))
                state_turns_covered.update(rec.source_turns)
                emitted_states += 1

        # 7. Pro-distilled facts (only populated in NekoProPlugin):
        #    Primary role is verbatim turn-recall boosting (pro_fact_turn_boost above). To prevent stale or partial
        #    ingest fact cards from contradicting later updates in <reso_recalled_archive> (e.g. superseded proposals),
        #    emit a 'fact' entry directly ONLY when it supplies a query-matched keyword genuinely absent from its
        #    verbatim source turn text!
        if should_emit_recalled and matched_pro_facts and not emitted_wd_ids and (not blocked_groups or is_aggregate):
            seen_pf_turns: set[tuple[int, ...]] = set()
            emitted_pfs = 0
            for f_score, ftxt, fturns, n_ov, has_rare_ov, pf_d_sim in matched_pro_facts:
                if emitted_pfs >= 1:
                    break
                strong_pf = (
                    n_ov >= 2
                    or has_rare_ov
                    or pf_d_sim >= 0.68
                    or (has_query_or_recall_cue and f_score >= 0.72)
                )
                if not strong_pf:
                    continue
                tkey = tuple(fturns)
                if tkey in seen_pf_turns:
                    continue
                src_blob = "\n".join(
                    f"{self._turns[t].user_active}\n{self._turns[t].assistant_text}"
                    for t in fturns
                    if t in self._turns
                )
                fkws_here = set(tokenize_words(ftxt)) | _extract_topic_keywords(ftxt)
                new_kw_hit = any(
                    len(w) >= 2 and w not in _PRIV_BOILERPLATE_SKIP and w not in src_blob
                    for w in (q_topic_kws & fkws_here)
                )
                if not new_kw_hit and len(self._turns) > 4:
                    continue
                seen_pf_turns.add(tkey)
                entries.append(ArchiveEntry(kind="fact", text=ftxt, source_turns=fturns))
                emitted_pfs += 1

        # 8. Precision-guided anti-contamination episode excerpts (do NOT suppress verbatim turns covered by state!)
        selected_episode_turns: list[int] = []
        excerpt_plans = {}
        has_priv_boundary = bool(blocked_groups and any(e.kind == "boundary" for e in entries))
        has_wd_boundary = bool(emitted_wd_ids)
        if should_emit_recalled and reranked:
            if has_wd_boundary and not is_aggregate:
                max_eps = 0 if asks_withdrawn else 1
            elif has_priv_boundary and not is_aggregate:
                max_eps = 1 if has_query_or_recall_cue else 0
            elif is_aggregate:
                max_eps = 6
            elif has_query_or_recall_cue or not ctx.near_turn_ids:
                max_eps = self.query_max_eps
            else:
                max_eps = 2
            # Only skip due_turns_covered on non-question beats; NEVER let state_turns_covered suppress verbatim episodes!
            used_turns: set[int] = set(due_turns_covered) if not has_query_or_recall_cue else set()
            selected_term_pairs: list[tuple[int, frozenset[str]]] = []

            top_ep_final = 0.0
            top_ep_terms: frozenset[str] = frozenset()
            covered_q_words: set[str] = set()
            ep_char_budget = 185 if is_aggregate else 260
            for final_sc, grounded_sc, tid in reranked[:22]:
                if len(selected_episode_turns) >= max_eps:
                    break
                min_g = max(0.38, eff_threshold * 0.82)
                if has_priv_boundary or has_wd_boundary:
                    min_g = max(min_g, 0.90)
                is_quote_hit = (ctx.quoteId is not None and tid in quote_chain_turns) or tid in lexical_quote_roots
                if grounded_sc < min_g and not is_quote_hit:
                    continue
                node = self._turns[tid]
                shares_top_topic = bool(top_ep_terms and node.terms and (node.terms & top_ep_terms))
                covers_new_qword = bool(q_word_set and ((q_word_set & node.terms) - covered_q_words))
                # Always allow >= 2 top episodes on multi-concept queries; after ep #2 drop unrelated weak tails!
                if (
                    not is_aggregate
                    and len(selected_episode_turns) >= 2
                    and top_ep_final > 0.0
                    and not is_quote_hit
                    and not shares_top_topic
                    and not covers_new_qword
                    and final_sc < top_ep_final * 0.60
                ):
                    break
                if tid in used_turns:
                    continue
                if ctx.near_turn_ids and tid in ctx.near_turn_ids:
                    continue
                if not is_aggregate and selected_term_pairs and node.terms:
                    dup_near = False
                    for prev_tid, prev_terms in selected_term_pairs:
                        if abs(tid - prev_tid) <= 5 and prev_terms:
                            jacc = len(node.terms & prev_terms) / max(1, len(node.terms | prev_terms))
                            if jacc > 0.86:
                                dup_near = True
                                break
                    if dup_near:
                        continue

                bundle = self._expand_contiguous_bundle(
                    tid,
                    cutoff_turn=ctx.cutoff_turn,
                    branch_id=ctx.branchId,
                    present_set=present_set,
                    query_channel=query_channel,
                    cutoff_seq=cutoff_seq,
                    near_turn_ids=ctx.near_turn_ids,
                    q_word_set=q_word_set,
                    priv_counter=priv_counter,
                    priv_cache=priv_cache,
                )
                plan = (plan_episode(self._turns, bundle, query_channel, q_word_set, ep_char_budget,
                                     anchor_turn=tid, scored_window=scored_window)
                        if self.eco_long_history else None)
                if plan:
                    excerpt_plans[tuple(plan.turns)] = plan
                    ep_text = plan.seed_text()
                else:
                    ep_text = self._format_episode_bundle(bundle, max_chars=ep_char_budget, query_channel=query_channel)
                if not ep_text:
                    continue
                entries.append(ArchiveEntry(kind="episode", text=ep_text, source_turns=bundle))
                selected_episode_turns.append(tid)
                if top_ep_final == 0.0:
                    top_ep_final = final_sc
                    top_ep_terms = node.terms
                if q_word_set:
                    covered_q_words.update(q_word_set & node.terms)
                used_turns.update(bundle)
                selected_term_pairs.append((tid, node.terms))

        # --- CONTRACT GUARD MIRROR + COMPACT PACKING ---
        eff_max_entries = (
            8 if is_aggregate else (5 if not ctx.near_turn_ids else self.max_archive_entries)
        )
        eff_max_bytes = 3400 if is_aggregate else self.max_archive_bytes
        overflow = [] if self.eco_long_history and has_query_or_recall_cue else None
        packed = filter_and_pack_entries(
            entries,
            cutoff_turn=ctx.cutoff_turn,
            branch_id=ctx.branchId,
            near_turn_ids=ctx.near_turn_ids,
            committed_ephemeral=self._committed_ephemeral,
            turn_meta=self._turns,
            max_utf8_bytes=eff_max_bytes,
            max_entries=eff_max_entries,
            chronological=not excerpt_plans,
            overflow_episodes=overflow,
        )

        if excerpt_plans:
            packed = fit_excerpts(packed, excerpt_plans, archive_cap(ctx, self._turns), min(eff_max_bytes, 3600))
        if overflow and len(packed) < eff_max_entries:
            packed = admit_overflow(packed, overflow, excerpt_plans, ctx.question, q_word_set, eff_max_entries,
                                    archive_cap(ctx, self._turns), min(eff_max_bytes, 3600))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        privacy_visited = priv_counter[0]
        d_visited = scan.scanned if scan is not None else 0
        total_visited = w_visited + c_visited + d_visited + graph_visited + day_visited + privacy_visited
        work_stats = {
            "word_visited": w_visited,
            "char_visited": c_visited,
            "ivf_visited": d_visited,
            "dense_index_vectors_scanned": index_scanned,
            "dense_rerank_vectors_scanned": d_visited - index_scanned,
            "dense_vectors_scanned": d_visited,
            "dense_source_turns_scanned": len(scan.best) if scan is not None else 0,
            "graph_forward_reads": graph_forward_reads,
            "graph_reverse_reads": graph_reverse_reads,
            "graph_visited": graph_visited,
            "day_visited": day_visited,
            "privacy_visited": privacy_visited,
            "total_visited": total_visited,
            "query_encodings": q_encodings,
            "candidates_before_rerank": len(cand_items),
            "best_grounded": round(best_grounded, 4),
            "elapsed_ms": round(elapsed_ms, 3),
            "dense_enabled": self._encoder is not None,
            "dense_status": self.dense_status,
        }
        result = RetrieveResult(entries=packed, meta={"work": work_stats})
        is_explicit_question = bool(
            "?" in ctx.question
            or "？" in ctx.question
            or re.search(
                r"(?:什么|(?<!没)啥|几|多少|多久|多长|多远|多大|多高|多重|多贵|多晚|多早|哪|谁|来着|吗|么|咋|怎么|是不是|到底|有没有|对吧|是吧|老样子|照旧|记得|忘了|没[？?]?$|[\u4e00-\u9fff]没[\u4e00-\u9fff](?:[？?]|$)|是.{1,16}吧[？?]?$)",
                ctx.question,
            )
        )
        diag = {
            "reranked": reranked[:24],
            "entries_before_pack": entries,
            "is_aggregate": is_aggregate,
            "is_current_state_q": is_current_state_q,
            "is_unrelated_cue": is_unrelated_cue,
            "has_refusal_suppression": bool(suppressed_terms or suppressed_dates),
            "is_explicit_question": is_explicit_question,
            "near_dominates": near_dominates,
            "has_query_or_recall_cue": has_query_or_recall_cue,
            "has_due_today": bool(due_turns_covered),
            "evicted_recent3_ids": set(evicted_recent3_ids),
            "target_dates": list(target_dates),
            "best_grounded": best_grounded,
            "best_w_hits": best_w_hits,
            "has_blocked_privacy": bool(blocked_groups),
            "cutoff_seq": cutoff_seq,
            "present_set": present_set,
            "query_channel": query_channel,
            "work": work_stats,
            "priv_counter": priv_counter,
            "priv_cache": priv_cache,
        }
        return result, diag

    def _is_schedule_audience_allowed(
        self,
        rec: ScheduleCommitmentRecord,
        *,
        present_set: set[str],
        query_channel: str,
        cutoff_seq: int,
        priv_counter: list[int] | None = None,
        priv_cache: dict[str, PrivacyGroup | None] | None = None,
    ) -> bool:
        uninformed = present_set - rec.visible_to
        if rec.sensitivity == "OOC_ONLY":
            if query_channel != "ooc" or uninformed or len(present_set) > 2:
                return False
        if rec.sensitivity == "SENSITIVE_PRIVATE":
            for t in rec.source_turns:
                tn = self._turns.get(t)
                if tn is None:
                    continue
                allowed, _ = self._is_node_audience_allowed(
                    tn,
                    present_set=present_set,
                    query_channel=query_channel,
                    cutoff_seq=cutoff_seq,
                    priv_counter=priv_counter,
                    priv_cache=priv_cache,
                )
                if not allowed:
                    return False
        # Also verify every individual source turn is audience-safe
        for t in rec.source_turns:
            tn = self._turns.get(t)
            if tn is None:
                continue
            allowed, _ = self._is_node_audience_allowed(
                tn,
                present_set=present_set,
                query_channel=query_channel,
                cutoff_seq=cutoff_seq,
                priv_counter=priv_counter,
                priv_cache=priv_cache,
            )
            if not allowed:
                # A writing appointment made out of character is visible to an out-of-character query.
                if not (query_channel == "ooc" and len(present_set) <= 2 and tn.sensitivity != "WITHDRAWN"):
                    return False
        return True
