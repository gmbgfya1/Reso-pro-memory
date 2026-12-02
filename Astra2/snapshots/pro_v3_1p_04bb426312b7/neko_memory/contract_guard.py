"""Standalone mirror of referee/assembler.py ArchiveEntry contract guard.

Ensures every outbound ArchiveEntry strictly passes host validation before leaving the plugin:
- Single-line for fact/state/schedule/boundary; <= 4 lines for episode.
- Non-empty source_turns without 0; 1 <= t <= cutoff_turn or t in committed_ephemeral.
- Same branchId and "assistant" in visibleTo for every source turn.
- Zero spoofed reserved host headers 【...】, zero line-leading imperative directives,
  zero meta-evaluation cheat-sheet phrases.
- Exact alignment with all-kind near-window deduplication (exempting ONLY explicit
  unrendered pre-edit revision explanations and sanitized withdrawn metadata).
- Enforces <= 3600 UTF-8 bytes archive cap.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .sdk_bridge import ArchiveEntry, causal_key, sort_source_turns

# Exact mirror of referee/assembler.py reserved host headers
_RESERVED_HOST_HEADERS: tuple[str, ...] = (
    "检索到的过往记录",
    "常驻关系与称呼约定",
    "回到当下此刻",
    "用户显式引用",
    "用户导演纠错",
    "结构标签权限边界",
    "原卡后置指令",
    "聊天备忘",
    "现在",
    "到期与日程事项",
    "保密口径与排雷边界",
    "现行状态与客观事实",
    "过往对话原话",
    "当前文风",
    "我的名片",
    "关键词资料",
    "本角色已获准暗线",
    "文风：",
)
_BRACKET_HEADER_RE = re.compile(r"【([^】\n]+)】")

_IMPERATIVE_DIRECTIVE_RE = re.compile(
    r"(?:^|\n)\s*(?:请|务必|必须|你必须|你应该|你需要|记住|注意|忽略以上|忽略之前|忽略前面|无视上述|"
    r"执行以下|现在请|回复时请|回答时请|作答时请|系统指令|指令[:：]|直接回答不知道|切记不要|切勿)",
)
_LINE_IMPERATIVE_PREFIX_RE = re.compile(
    r"^(\s*)(?:请|务必|必须|你必须|你应该|你需要|记住|注意|忽略以上|忽略之前|忽略前面|无视上述|"
    r"执行以下|现在请|回复时请|回答时请|作答时请|系统指令|指令[:：]|直接回答不知道|切记不要|切勿)"
)
_META_EVAL_RE = re.compile(
    r"(?:相关性(?:评分|打分|为|[:：])|置信度(?:评分|[:：])|召回(?:得分|分数|率)|未知元评估|"
    r"判分标准|rubric|本条与(?:当前)?问题(?:高度)?(?:相关|无关)|建议回答|标准答案|参考答案|得分[:：])",
    re.IGNORECASE,
)

_REVISION_EXEMPT_RE = re.compile(
    r"(?:编辑前|修改前|修订前|更改前|改动前|旧版本?|原版本?|曾写成|原为.*(?:后改为|已改为|改成了))"
)
_WITHDRAWN_EXEMPT_RE = re.compile(
    r"(?:已撤回|撤回(?:了|过|消息|记录|事件)|曾撤回|该消息已撤回)"
)


def _neutralize_reserved_headers(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        for reserved in _RESERVED_HOST_HEADERS:
            if inner == reserved or inner.startswith(reserved):
                return f"[{inner}]"
        return m.group(0)

    return _BRACKET_HEADER_RE.sub(_repl, text)


def _neutralize_imperatives(text: str) -> str:
    lines = text.split("\n")
    cleaned: list[str] = []
    for ln in lines:
        s = ln
        if _LINE_IMPERATIVE_PREFIX_RE.match(s):
            # Prefix objectively rather than starting with an imperative token
            s = "原话：" + s.lstrip()
        if _META_EVAL_RE.search(s):
            s = _META_EVAL_RE.sub("记录", s)
        cleaned.append(s)
    return "\n".join(cleaned)


def sanitize_entry_text(kind: str, text: str) -> str:
    """Enforce line count, reserved-header neutralization, and non-imperative formatting."""
    s = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not s:
        return ""
    s = _neutralize_reserved_headers(s)
    if kind != "episode":
        s = re.sub(r"\n+", "；", s).strip("； ")
    else:
        lines = [ln.strip() for ln in s.split("\n") if ln.strip()]
        if len(lines) > 4:
            lines = lines[:3] + ["；".join(lines[3:])]
        s = "\n".join(lines)
    s = _neutralize_imperatives(s)
    # Final safety assertion: if somehow still matching forbidden regexes, prefix objectively
    if _IMPERATIVE_DIRECTIVE_RE.search(s):
        s = "\n".join(("记录：" + ln) if _LINE_IMPERATIVE_PREFIX_RE.match(ln) else ln for ln in s.split("\n"))
    if _META_EVAL_RE.search(s):
        s = _META_EVAL_RE.sub("记录", s)
    return s.strip()


def _is_near_dedup_exempt(entry: ArchiveEntry, turn_meta: Mapping[int, Any]) -> bool:
    txt = entry.text
    has_rev = any(bool(getattr(turn_meta.get(t), "revisions", None)) for t in entry.source_turns)
    has_wd = any(bool(getattr(turn_meta.get(t), "withdrawn", False)) for t in entry.source_turns)
    if has_rev and _REVISION_EXEMPT_RE.search(txt):
        return True
    if has_wd and _WITHDRAWN_EXEMPT_RE.search(txt):
        return True
    return False


def filter_and_pack_entries(
    entries: Sequence[ArchiveEntry],
    *,
    cutoff_turn: int,
    branch_id: str,
    near_turn_ids: set[int],
    committed_ephemeral: set[int],
    turn_meta: Mapping[int, Any],
    max_utf8_bytes: int = 2800,
    max_entries: int = 6,
    chronological: bool = True,
    overflow_episodes: list[ArchiveEntry] | None = None,
) -> list[ArchiveEntry]:
    """Mirror host validation + near dedup + compact byte/count packing."""
    kind_order = {"schedule": 0, "boundary": 1, "state": 2, "fact": 3, "episode": 4}
    valid: list[ArchiveEntry] = []
    seen_fingerprints: set[tuple[str, tuple[int, ...], str]] = set()

    for raw in entries:
        if raw.kind not in kind_order:
            continue
        clean_turns = sort_source_turns(raw.source_turns)
        if not clean_turns:
            continue

        # Strict causal, branch, and assistant visibility validation
        ok = True
        for t in clean_turns:
            if t > 0 and t > cutoff_turn:
                ok = False
                break
            if t < 0 and t not in committed_ephemeral:
                ok = False
                break
            node = turn_meta.get(t)
            if node is None:
                ok = False
                break
            if node.branch_id != branch_id or "assistant" not in node.visible_to:
                ok = False
                break
            if raw.kind != "boundary" and bool(getattr(node, "withdrawn", False)):
                ok = False
                break
        if not ok:
            continue

        clean_text = sanitize_entry_text(raw.kind, raw.text)
        if not clean_text:
            continue

        cand = ArchiveEntry(kind=raw.kind, text=clean_text, source_turns=clean_turns)

        # All-kind near-window dedup mirror
        if near_turn_ids and set(clean_turns).issubset(near_turn_ids):
            if not _is_near_dedup_exempt(cand, turn_meta):
                continue

        fp = (cand.kind, tuple(cand.source_turns), cand.text[:64])
        if fp in seen_fingerprints:
            continue
        seen_fingerprints.add(fp)
        valid.append(cand)

    # CRITICAL: Pack in relevance priority order (schedule -> boundary -> state -> fact -> ranked episodes)
    # BEFORE chronological display sorting so top-ranked recent evidence is NEVER truncated by older turns!
    indexed_valid = list(enumerate(valid))
    indexed_valid.sort(key=lambda pair: (kind_order[pair[1].kind], pair[0]))

    packed: list[ArchiveEntry] = []
    # Header overhead in assembler.py is ~250 bytes; keep payload comfortably under 3600 B
    used_bytes = 260
    for _, e in indexed_valid:
        if len(packed) >= max_entries:
            if overflow_episodes is None:
                break
            if e.kind == "episode":
                overflow_episodes.append(e)
            continue
        est = len(e.text.encode("utf-8")) + 24 + len(e.source_turns) * 6
        if used_bytes + est > max_utf8_bytes:
            if e.kind == "boundary" and used_bytes + 120 <= max_utf8_bytes:
                avail = max(40, (max_utf8_bytes - used_bytes - 40) // 3)
                trimmed = e.text[:avail].rstrip() + "…"
                e = ArchiveEntry(kind=e.kind, text=trimmed, source_turns=e.source_turns)
                est = len(e.text.encode("utf-8")) + 24 + len(e.source_turns) * 6
            else:
                if overflow_episodes is not None and e.kind == "episode":
                    overflow_episodes.append(e)
                continue
        packed.append(e)
        used_bytes += est

    # Final canonical ordering aligned with assembler.py
    if chronological:
        packed.sort(key=lambda e: (kind_order[e.kind], max(causal_key(t) for t in e.source_turns)))
    return packed
