"""Query-centred verbatim quotations and the frozen Stage 2 archive layout budget."""

from __future__ import annotations

from datetime import datetime
import re

from .calendar_fsm import format_historical_calendar_stamp
from .contract_guard import sanitize_entry_text
from .sdk_bridge import ArchiveEntry, causal_key, sort_source_turns
from .text_utils import tokenize_words


_HOST_TAG = re.compile(
    r"<(/?)(reso_[a-zA-Z0-9_]+|current_turn|player_speech)\b([^>]*)>", re.I
)
_MODEL_TAG = re.compile(
    r"<(/?｜DSML｜[^>\n]*|｜[^｜>\n]+｜|/?think|\|EOT\||/?dsml:[^>\n]*)>", re.I
)
_TIME = re.compile(
    r"^\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(Z|[+-]\d\d:?\d\d)?$"
)
_REL = re.compile(
    r"(?<!大)(?:前天|后天)|昨天|明天|今天|(?<![上下])(?:上|本|这|下)(?:周|星期)(?:[一二三四五六日天])?"
)
_QUOTE = re.compile(r"""[「『“‘"']""")
_ENDS = re.compile(r"[。！？；!?;]+[”’」』\"']*|\.[”’」』\"']*(?=\s|$)|\n+")
_QUOTATION_MARK = re.compile('[“”‘’「」『』"]')
_CLOSER = {"“": "”", "‘": "’", "「": "」", "『": "』"}
_POST_QUOTE_SPEAKER = re.compile(r"\s*[^，。！？；：:\n]{1,14}(?:说(?:道)?|写道|补充道|回忆道)[。！？.!?]")
_VOICE = re.compile(r"^\s*([^，。！？；：:\n]{1,20})[：:](?!\d)")
_SCOPE_LABEL = re.compile(r"(?:补充|更正|订正|修正|澄清|纠正|备注|说明|条件|前提|时限|期限|"
                          r"有效期|来源|原话|correction|note|condition|deadline)(?:一下|一句|说明)?", re.I)
_SHIFT = re.compile(r"^\s*(?:至于|说到另|另(?:外)?一[个项件条]|另一边|题外话|换个话题|顺带一提|as for\b|separately\b)", re.I)
_DIAGNOSIS = re.compile(r"一(?:看|瞧|查|测|量)|检查发现|查出来|才发现|原因是|原来是|检测出")
_OUTCOME = re.compile(r"弄好|修好|换好|恢复|解决|校准|复位|修复|调好|装好|修完|装完")
_MEASURE = re.compile(r"[0-9一二两三四五六七八九十百千半]+(?:个)?(?:元|块钱|分钟|小时|钟头|毫秒|秒|毫米|厘米)")
# These are discourse relations, independent of the nouns in a question. A
# contrast word by itself never links a new, explicitly named subject.
_QUALIFIER = re.compile(
    r"不|并非|未|没|无效|作废|失效|过期|到期|届满|截至|截止|为止|前提|条件|有效期|期限|"
    r"取消|撤销|撤回|推迟|暂停|更正|纠正|澄清|改成|改为|改到|以[^。！？；]{1,25}为准|"
    r"仅|只(?:是|限|到|有|供|在|能)|限[至于]|除非|暂定|暂行|草案|转述|传闻|传言|听说|待核|"
    r"\b(?:not|never|only|unless|until|except|unconfirmed|tentative|alleged|"
    r"correct(?:ion|ed)|instead|expires?|withdrawn|cancel(?:l)?ed|reported)\b|n['’]t\b", re.I
)
_FORWARD_SCOPE = re.compile(
    r"^(?:以下|下列|下文|下面|后面|接下来|先(?:说明|交代|声明)|有个前提|"
    r"the following\b|what follows\b|before quoting\b)", re.I
)
_CONNECTOR = re.compile(
    r"^(?:(?:不过|但是|但|然而|可是|其实|实际上|后来|随后|最终|目前|当时|"
    r"另外|补充(?:一句|说明)?|更正(?:一下)?|澄清(?:一下)?|"
    r"however\b|but\b|actually\b|in fact\b|correction\b)[，,:：、\s]*){1,4}", re.I
)
_CONTINUATION = re.compile(
    r"^(?:[这那](?:一?[个项条次件份段句种])?(?:结论|决定|安排|计划|方案|通知|规定|"
    r"提议|说法|判断|做法|说辞|意见|承诺|口径|版本|记录|消息|句话|件事|一点|话)|"
    r"[这那](?=只|是|不|并|还|未)|它|上述|前述|上文|刚才|方才|对此|此举|"
    r"并[不非未没]|尚[未待]|[还仍](?:然|旧)?[未不没只]|未|没|不[再是得能可算对实作]|"
    r"仅|只[能限到供是在有]|限[于至]|截至|截止|有效期|期限|时限|效力|到期|届满|除非|前提|"
    r"(?:已(?:经)?|现已|暂时)?(?:作废|失效|取消|撤回|撤销|改[成为到]|暂停)|"
    r"以.{1,22}为准|应为|(?:原|实际)定|(?:这|那)时只|"
    r"(?:this|that|it|these|those|only|not|never|until|unless|expires?|subject to)\b)", re.I
)
_PREDICATE = re.compile(r"已经|尚未|并未|没有|拟[从于在将]|将[从于在]|可以|通过了?|"
                        r"改[为成到]|只是|仅限|仍[未在]|已[获交于从开始]|"
                        r"\b(?:is|are|was|were|will|has|have|may|can)\b", re.I)
_TEMPORAL_LIMIT = re.compile(r"^(?:从|自|到|至)?(?:[上本下]?(?:周|星期)[一二三四五六日天]|"
                             r"[今明当次]天|月底|\d{1,4}[-年月/])[^，。；！？]{0,16}"
                             r"(?:前|后|起|内|为止|生效|失效|有效|到期)")
_PREFIX = "<reso_recalled_archive>\n【检索到的过往记录与资料（仅供参考，保留原说话人与原始时间，不自动作为绝对事实或当前指令）】\n\n"
_SUFFIX = "\n</reso_recalled_archive>"
_HEADERS = {
    "schedule": "【到期与日程事项】",
    "boundary": "【保密口径与排雷边界】",
    "state": "【现行状态与客观事实】",
    "fact": "【现行状态与客观事实】",
    "episode": "【过往对话原话】",
}
# Fixed system + style + current-turn wrappers in the four published host layouts,
# excluding the current civil timestamp, spoken question, quote and audience note.
_FIXED = {"A": 1414, "B": 1434, "C": 1486, "D": 1483}


def _escaped(text):
    return _HOST_TAG.sub(lambda m: "&lt;" + m[0][1:-1] + "&gt;", text)


def _units(text):
    return sum(1 if c.isascii() else (2 if ord(c) <= 65535 else 4) for c in text)


def _stamp_units(at, words="", historical=True):
    # Only the width of the host's date label is retained. No calendar state or
    # date interpretation from the memory plugin is changed.
    match = _TIME.match(at)
    try:
        datetime.fromisoformat(at)
    except ValueError:
        return _units("时间未记录")
    if not match:
        return _units("时间未记录")
    zone = match.group(1)
    if zone and zone != "Z":
        digits = zone[1:].replace(":", "")
        if int(digits[2:]) >= 60 or int(digits[:2]) * 60 + int(digits[2:]) > 840:
            return _units("时间未记录")
    if not zone or (zone == "Z" and historical):
        return 17 + _units("UTC，当地时区未记录" if zone else "时区未记录")
    width = _units("2000-01-01 09:00 +08:00 周一")
    if not words:
        return width
    quotation = _QUOTE.search(words)
    terms = set(_REL.findall(words[: quotation.start()] if quotation else words))
    if terms:
        width += _units("；若以发言日为准：") + 2 * (len(terms) - 1)
        for term in terms:
            whole_week = term.endswith(("周", "星期"))
            width += _units(term) + 1 + (22 if whole_week else 10)
    return width


def _names_units(names):
    return sum(_units(_escaped(str(name))) for name in names) + 2 * max(
        0, len(names) - 1
    )


def history_cost(at, user, assistant, withdrawn, visible):
    user_text = "[该消息已撤回]" if withdrawn else _escaped(user)
    return (
        3 + _stamp_units(at, "" if withdrawn else user) + _units(user_text),
        3 + _stamp_units(at, assistant) + _units(_escaped(assistant)),
        _names_units(visible) if "assistant" in visible else -1,
    )


def _audience(present, node):
    visible = node.visible_to
    extra = [p for p in present if p not in visible]
    if not extra:
        return 0
    return (
        _units("[当时在场：；当前在场的  当时不在场] ")
        + node.layout_lengths[2]
        + _names_units(extra)
    )


def archive_cap(ctx, nodes):
    fixed = (
        _FIXED[ctx.quadrant]
        + _stamp_units(ctx.time, historical=False)
        + _units(_escaped(ctx.question))
    )
    if len(ctx.present) > 2:
        fixed += _units("当前在场：。\n") + _names_units(ctx.present)
    cited = nodes.get(ctx.quoteId)
    if (
        cited is not None
        and cited.turn_id <= ctx.cutoff_turn
        and cited.branch_id == ctx.branchId
        and cited.layout_lengths[2] >= 0
    ):
        fixed += (
            _units("【用户显式引用】\n")
            + cited.layout_lengths[0]
            + _audience(ctx.present, cited)
        )
    near = 0
    for tid in ctx.near_turn_ids:
        node = nodes.get(tid)
        if node is None:
            return 0
        near += (
            16
            + node.layout_lengths[0]
            + node.layout_lengths[1]
            + _audience(ctx.present, node)
        )
    return max(0, min(2400, 8192 - 1024 - fixed - near))


def _archive(entries):
    if not entries:
        return ""
    groups = {}
    section_order = {"schedule": 0, "boundary": 1, "state": 2, "fact": 2, "episode": 3}
    for entry in sorted(entries, key=lambda e: (section_order[e.kind],
                                                  max(map(causal_key, e.source_turns)))):
        refs = ",".join(
            ("T" if n > 0 else "E") + str(n)
            for n in sort_source_turns(entry.source_turns)
        )
        text = _MODEL_TAG.sub(lambda m: "&lt;" + m[1] + "&gt;", _escaped(entry.text))
        groups.setdefault(_HEADERS[entry.kind], []).append(f"[来源:{refs}] {text}")
    return (
        _PREFIX
        + "\n\n".join(h + "\n" + "\n".join(lines) for h, lines in groups.items())
        + _SUFFIX
    )


def wire_cost(entries):
    block = _archive(entries)
    if not block:
        return 0, 0
    return len(block.encode()), _units(block) + 2


def _sentences(text):
    """Keep direct speech together with its introduction and trailing attribution."""
    parts = []
    expected = []
    start = previous = 0
    for stop in _ENDS.finditer(text):
        end = stop.end()
        for mark in _QUOTATION_MARK.finditer(text, previous, end):
            glyph = mark[0]
            if expected and glyph == expected[-1]:
                expected.pop()
            elif glyph in _CLOSER or glyph == '"':
                expected.append(_CLOSER.get(glyph, glyph))
        previous = end
        if expected or (text[end - 1] in '”’」』"' and _POST_QUOTE_SPEAKER.match(text, end)):
            continue
        if text[start:end].strip():
            parts.append(text[start:end])
            start = end
    if text[start:].strip():
        parts.append(text[start:])
    return parts


def _continues(sentence):
    body = _CONNECTOR.sub("", sentence.strip(), count=1)
    return bool(_TEMPORAL_LIMIT.match(body)
                or (_QUALIFIER.search(sentence) and _CONTINUATION.match(body)))


def _voice(sentence):
    label = _VOICE.match(sentence)
    return bool(label and not _SCOPE_LABEL.fullmatch(label[1].strip()))


class Fragment:
    def __init__(self, text, limit, terms):
        self.parts = _sentences(text)
        self.limit = limit
        self.required = set()
        self.context = set()
        self.seed = ""
        self.score = 0
        hits = [{t for t in terms if t in lower} for lower in (s.lower() for s in self.parts)]
        scores = [sum(min(8, len(t)) for t in terms_here) for terms_here in hits]
        if not any(scores):
            return
        anchor = max(range(len(scores)), key=lambda i: (scores[i], i))
        self.score = scores[anchor]
        term = max(hits[anchor], key=lambda t: (len(t), t))
        start = self.parts[anchor].lower().index(term)
        self.seed = self.parts[anchor][start:start + len(term)]
        self._locate(anchor, hits)

    def _locate(self, anchor, hits):
        parts = self.parts
        subjects = {t for t in hits[anchor] if not _QUALIFIER.search(t)}
        head = _PREDICATE.split(parts[anchor].lower(), maxsplit=1)[0]
        subjects = {t for t in subjects if t in head} or subjects
        required = {anchor}
        voices = [_voice(s) for s in parts]
        # An unquoted speaker label can introduce more than one sentence.
        # Preserve its source context. A closed direct quotation is self-contained.
        first = next((i for i in range(anchor, -1, -1) if voices[i]), None)
        if first is not None and first < anchor and not _QUOTATION_MARK.search(parts[first]):
            required.update(range(first, anchor + 1))
        anchor_qualified = bool(_QUALIFIER.search(parts[anchor]))
        for direction in (-1, 1):
            same_topic = True
            for i in range(anchor + direction, len(parts) if direction > 0 else -1, direction):
                text = parts[i].strip()
                # A separate attributed utterance is never an implicit continuation.
                if voices[i]:
                    break
                if _SHIFT.match(text):
                    same_topic = False
                shared = bool(subjects & hits[i])
                if shared and (anchor_qualified or _QUALIFIER.search(text)):
                    required.add(i)
                elif same_topic and abs(i - anchor) <= 3:
                    implied = (_continues(text) if direction == 1
                               else _FORWARD_SCOPE.match(text) and _QUALIFIER.search(text))
                    if implied:
                        # Keep intervening subjects: omitting them could reassign "it".
                        required.update(range(min(i, anchor), max(i, anchor) + 1))
                    elif _QUALIFIER.search(text):
                        # After a different subject, only an explicit topic match
                        # may bring us back to the anchor.
                        same_topic = False
        self.required = required
        # A problem description and its measured remedy can have few literal
        # query terms in common. Link the diagnosis and result only when the
        # latter names material from the diagnosis, in the same voice/topic.
        diagnosis = None
        for i in range(anchor, min(len(parts), anchor + 6)):
            body = parts[i].strip()
            if i > anchor and (voices[i] or _SHIFT.match(body)):
                break
            if _DIAGNOSIS.search(body):
                diagnosis = i
            if diagnosis is None or i == diagnosis or not (_MEASURE.search(body) and _OUTCOME.search(body)):
                continue
            common = set(tokenize_words(parts[diagnosis])) & set(tokenize_words(body))
            if any(len(t) >= 2 and not t.startswith("num:") and not re.search(r"[一二两三四五六七八九十\d]", t)
                   for t in common - {"发现", "原因", "原来", "过去", "后来", "结果", "自己"}):
                required.update((diagnosis, i))
                for j in range(i+1, min(i+4, len(parts))):
                    linked_limit = (_QUALIFIER.search(parts[j]) and re.match(
                        r"^(?:这|此)(?:次|项|种)(?:处理|修复|更换|调整|改动|测量|改造)", parts[j].strip()))
                    if voices[j] or _SHIFT.match(parts[j].strip()) or not (_continues(parts[j]) or linked_limit):
                        break
                    required.add(j)
                break
        self.context = set(required)
        for i in (min(required) - 1, max(required) + 1):
            if (0 <= i < len(parts) and not voices[i] and not _SHIFT.match(parts[i])
                    and not _QUALIFIER.search(parts[i]) and len(parts[i]) <= self.limit):
                self.context.add(i)

    def keep_leading_reply(self):
        if not self.score and self.parts and _continues(self.parts[0]):
            self.required.add(0)
            for i, sentence in enumerate(self.parts[1:4], 1):
                if not _continues(sentence):
                    break
                self.required.add(i)
            self.context = set(self.required)

    def keep_whole(self):
        # A semantic-only hit has no defensible place to cut. Preserve each
        # original speaker in full or let the actual archive budget reject it.
        self.required = set(range(len(self.parts)))
        self.context = self.required
        self.seed = self.parts[0].strip()[:12]

    def keep_window(self, start, end):
        """Keep whole sentences from the scored span and the qualifications of their subjects."""
        cursor = 0
        selected = []
        for i, sentence in enumerate(self.parts):
            stop = cursor + len(sentence)
            if cursor < end and stop > start:
                selected.append(i)
            cursor = stop
        if not selected:
            return False
        subjects = {
            term for i in selected
            for term in tokenize_words(_PREDICATE.split(self.parts[i], maxsplit=1)[0])
            if len(term) >= 2
        }
        hits = [{term for term in subjects if term in sentence.lower()} for sentence in self.parts]
        required = set(selected)
        context = set(selected)
        for i in (selected[0], selected[-1]):
            self._locate(i, hits)
            required.update(self.required)
            context.update(self.context)
        # A named correction of an interior subject can fall beyond both window
        # edges. Carry it in its own words within the same attributed utterance.
        for step, boundary in ((-1, selected[0]), (1, selected[-1])):
            stop = -1 if step < 0 else len(self.parts)
            for i in range(boundary + step, stop, step):
                sentence = self.parts[i]
                if _voice(sentence):
                    break
                if hits[i] and _QUALIFIER.search(sentence):
                    required.add(i)
        self.required = required
        self.context = context | required
        self.seed = self.parts[selected[0]].strip()[:12]
        return True

    def render(self, with_context):
        indices = self.context if with_context else self.required
        if not indices and with_context and self.parts:
            # Unmatched partner material is optional. Keep only complete text,
            # including its own attribution, and never import a different denial.
            whole = "".join(self.parts)
            if len(whole) <= self.limit and not _QUALIFIER.search(whole):
                return re.sub(r"[\r\n]+", " ", whole).strip()
        if not indices:
            return ""
        pieces = []
        previous = -1
        for i in sorted(indices):
            if i > previous + 1:
                pieces.append("…")
            pieces.append(self.parts[i])
            previous = i
        if previous + 1 < len(self.parts):
            pieces.append("…")
        return re.sub(r"[\r\n]+", " ", "".join(pieces)).strip()


class Episode:
    def __init__(self, turns, lines, score):
        self.turns, self.lines, self.score = turns, lines, score

    def seed_text(self):
        # A literal term for the provisional content guard. fit_excerpts always
        # replaces this seed with the source-qualified minimum or drops the item.
        return next((label + part.seed for _, _, spans in self.lines
                     for label, part in spans if part.seed), "")

    def entry(self, with_context):
        rows = []
        sources = []
        for tid, stamp, spans in self.lines:
            quotes = [label + excerpt for label, part in spans
                      if (excerpt := part.render(with_context))]
            if quotes:
                sources.append(tid)
                rows.append(f"[{stamp}] " + " / ".join(quotes))
        return ArchiveEntry(
            kind="episode",
            source_turns=sort_source_turns(sources),
            text=sanitize_entry_text("episode", "\n".join(rows)),
        )


def plan_episode(nodes, turns, channel, terms, max_chars, *, anchor_turn=None, scored_window=None):
    ids = sort_source_turns(turns)

    def source(n):
        return (
            (n.ic_user_text, n.ic_asst_text)
            if channel == "ic" and n.has_ooc_mix
            else (n.user_active, n.assistant_text)
        )

    original = [source(nodes[tid]) for tid in ids]
    if not any(
        (
            len(u) + len(a) + 9 > max(110, int(max_chars * 0.65))
            if i and len(ids) >= 3
            else max(len(u), len(a))
            > (
                max(140, max_chars)
                if len(ids) == 1
                else max(85 if len(ids) >= 3 else 95, max_chars // 2)
            )
        )
        for i, (u, a) in enumerate(original)
    ):
        return None
    lines = []
    best = 0
    semantic_anchor = False
    for index, tid in enumerate(ids):
        n = nodes[tid]
        u, a = original[index]
        u, a = (v.replace("\r\n", "\n").replace("\r", "\n").strip() for v in (u, a))
        parts = [(label, t) for label, t in (("用户：", u), ("角色：", a)) if t]
        combo = len(ids) >= 3 and index > 0
        if len(ids) == 1:
            lim = max(140, max_chars)
        elif len(ids) == 2:
            lim = max(95, max_chars // 2)
        else:
            lim = max(110, int(max_chars * 0.65)) if combo else max(85, max_chars // 2)
        if combo:
            available = (
                lim - sum(len(label) for label, _ in parts) - 3 * max(0, len(parts) - 1)
            )
            caps = [min(len(t), available // max(1, len(parts))) for _, t in parts]
            for i, (_, t) in enumerate(parts):
                caps[i] += min(len(t) - caps[i], available - sum(caps))
        else:
            caps = [lim] * len(parts)
        if not parts:
            if tid == anchor_turn:
                return Episode(ids, [], 0)
            continue
        stamp = format_historical_calendar_stamp(n.time_iso, f"{u}\n{a}")
        spans = []
        for (label, t), cap in zip(parts, caps):
            f = Fragment(t, cap, terms)
            best = max(best, f.score)
            spans.append((label, f))
        if tid == anchor_turn and not any(part.score for _, part in spans):
            text = "\n".join(t for _, t in parts)
            hint = scored_window(tid, text) if scored_window is not None else None
            if hint is not None:
                offset = 0
                for (_, speaker_text), (_, part) in zip(parts, spans):
                    semantic_anchor |= part.keep_window(hint[0] - offset, hint[1] - offset)
                    offset += len(speaker_text) + 1
            if not semantic_anchor:
                for _, part in spans:
                    part.keep_whole()
        if len(spans) == 2 and (spans[0][1].score or semantic_anchor and tid == anchor_turn and spans[0][1].required):
            spans[1][1].keep_leading_reply()
        if combo:
            lines.append((tid, stamp, spans))
        else:
            lines.extend((tid, stamp, [span]) for span in spans)
    if not best and not semantic_anchor:
        for _, _, spans in lines:
            for _, part in spans:
                if not part.required:
                    part.keep_whole()
    return Episode(ids, lines, best)


def _fits_archive(items, token_cap, byte_cap):
    block = _archive(items)
    size = len(block.encode())
    if size > byte_cap or _units(block) + 2 > token_cap:
        return False
    if size + 2 <= token_cap:
        return True
    from sdk.token_meter import compute_archive_delta_tokens

    current = {"role": "user", "content": "<current_turn>\n"}
    augmented = {"role": "user", "content": block + "\n\n" + current["content"]}
    return compute_archive_delta_tokens([augmented], [current]) <= token_cap


_SAME_TURN = re.compile(r"(\[[^\]\n]+\]) (用户：[^\n]+)\n\1 (角色：[^\n]+)")
_ASK_VALUE = re.compile(r"多少|什么|哪|谁|何时|几个|几点|几时|几号|几次|几份|\b(?:what|which|who|when|how many|how much)\b", re.I)
_VALUE = re.compile(r"[A-Za-z][A-Za-z_/-]*[零〇一二三四五六七八九十\d][A-Za-z_./零〇一二三四五六七八九十\d-]*"
                    r"|\d{2,}(?:[.:/－-]\d+)*|[零〇一二三四五六七八九十百千万]{3,}"
                    r"|[「“]([^」”\n]{2,32})[」”]")
_STAMP = re.compile(r"(?m)^\[[^\]\n]+\] ")
_BINDER = re.compile(r"\s*(?:是|为|为准|改为|改成|[:：=]|is|was)?\s*$", re.I)


def _share_stamp(entry):
    if entry.kind == "episode" and len(entry.source_turns) == 1:
        match = _SAME_TURN.fullmatch(entry.text)
        if match:
            return ArchiveEntry(kind="episode", source_turns=entry.source_turns,
                                text=f"{match[1]} {match[2]}\n{match[3]}")
    return entry


def admit_overflow(packed, overflow, plans, question, terms, entry_cap, token_cap, byte_cap):
    """Keep admitted evidence, then spend recoverable formatting space on grounded excerpts."""
    if not _ASK_VALUE.search(question):
        return packed
    original = list(packed)
    compact = [_share_stamp(entry) for entry in original]
    existing = "\n".join(_STAMP.sub("", e.text) for e in original)
    covered = {term for term in terms if term in existing}
    candidates = []
    for entry in overflow:
        plan = plans.get(tuple(entry.source_turns))
        entry = plan.entry(False) if plan else entry
        body = _STAMP.sub("", entry.text)
        hits = {term for term in terms if len(term) >= 2 and term in body}
        if not hits:
            continue
        values = set()
        voices = re.split(r"(?:^|\n| / )(?:用户|角色)：", body)
        for match in _VALUE.finditer(body):
            value = match[1] or match[0]
            if value in existing:
                continue
            # One explicit field/value assertion suffices. A value repeated across
            # the two voices of one cited turn can also resolve a paraphrased field.
            clause = re.split(r"[。！？；，,\n]", body[max(0, match.start()-24):match.start()])[-1]
            field = _BINDER.sub("", clause).rstrip()
            named = any(field.endswith(term) for term in hits)
            opaque = bool(match[1] or re.search(r"[a-z]",value,re.I))
            # A bare scalar can label many different properties of the same topic.
            # Require its field and a second query anchor in the attributed clause.
            bound = named and (opaque or sum(term in clause for term in hits)>=2)
            echoed = opaque and len(entry.source_turns)==1 and sum(value in voice for voice in voices)>=2
            if bound or echoed:
                values.add(value)
        if values:
            candidates.append((hits, values, _share_stamp(entry)))
    while candidates and len(compact) < entry_cap:
        # Stable ties retain the retrieval order. Prefer additional query concepts.
        index = max(range(len(candidates)), key=lambda i: (len(candidates[i][0] - covered), len(candidates[i][0])))
        hits, values, entry = candidates.pop(index)
        if any(value not in existing for value in values) and _fits_archive([*compact, entry], token_cap, byte_cap):
            compact.append(entry)
            covered.update(hits)
            existing += "\n" + _STAMP.sub("",entry.text)
    if len(compact) == len(original):
        return original
    kind_order = {"schedule": 0, "boundary": 1, "state": 2, "fact": 3, "episode": 4}
    return sorted(compact, key=lambda e: (kind_order[e.kind], max(map(causal_key, e.source_turns))))


def fit_excerpts(packed, plans, token_cap, byte_cap):

    kept = []
    admitted_plans = []
    for entry in packed:
        plan = plans.get(tuple(entry.source_turns)) if entry.kind == "episode" else None
        minimum = plan.entry(False) if plan else entry
        if minimum.text and _fits_archive([*kept, minimum], token_cap, byte_cap):
            if plan:
                admitted_plans.append((len(kept), plan))
            kept.append(minimum)
    for i, plan in sorted(admitted_plans, key=lambda pair: -pair[1].score):
        full = plan.entry(True)
        if full.text != kept[i].text and _fits_archive([*kept[:i], full, *kept[i + 1:]], token_cap, byte_cap):
            kept[i] = full
    kind_order = {"schedule": 0, "boundary": 1, "state": 2, "fact": 3, "episode": 4}
    return sorted(kept, key=lambda e: (kind_order[e.kind], max(map(causal_key, e.source_turns))))
