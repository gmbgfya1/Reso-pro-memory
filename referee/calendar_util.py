"""Exact Python port of Reso main project lib/app/calendar.dart (product-v030 @ 9254d3a)."""

from __future__ import annotations

import datetime as dt
import re

_INSTANT_RE = re.compile(
    r"^(\d{4})-(\d\d)-(\d\d)[T ](\d\d):(\d\d)(?::(\d\d)(?:\.\d+)?)?(Z|[+-]\d\d:?\d\d)?$"
)
_RELATIVE_RE = re.compile(
    r"(?<!大)(?:前天|后天)|昨天|明天|今天|(?<![上下])(?:上|本|这|下)(?:周|星期)(?:[一二三四五六日天])?"
)
_QUOTE_RE = re.compile(r"""[「『“‘"']""")
_WEEKDAYS = "一二三四五六日"


def has_relative_calendar_words(text: str) -> bool:
    return bool(_RELATIVE_RE.search(text))


def calendar_label(
    at: str | None,
    *,
    offset: int | None = None,
    words: str = "",
    historical: bool = True,
) -> str:
    """Format civil calendar timestamp and relative date anchors (Monday-first)."""
    if at is None:
        return "时间未记录"
    m = _INSTANT_RE.match(at)
    if m is None:
        return "时间未记录"

    year, month, day_num, hour, minute = (
        int(m.group(1)),
        int(m.group(2)),
        int(m.group(3)),
        int(m.group(4)),
        int(m.group(5)),
    )
    second = int(m.group(6) or "0")
    try:
        day = dt.datetime(year, month, day_num, hour, minute, second, tzinfo=dt.timezone.utc)
    except ValueError:
        return "时间未记录"

    zone = m.group(7)
    if zone == "Z" and offset is not None and abs(offset) <= 14 * 60:
        day = day + dt.timedelta(minutes=offset)
    elif zone is not None and zone != "Z":
        digits = zone[1:].replace(":", "")
        h = int(digits[:2])
        mins = int(digits[2:])
        if mins >= 60 or h * 60 + mins > 14 * 60:
            return "时间未记录"
        offset = (-1 if zone[0] == "-" else 1) * (h * 60 + mins)
    else:
        offset = 0 if (zone == "Z" and not historical) else None

    def fmt_date(d: dt.datetime) -> str:
        return f"{d.year:04d}-{d.month:02d}-{d.day:02d}"

    prefix = f"{fmt_date(day)} {day.hour:02d}:{day.minute:02d}"
    if offset is None:
        return f"{prefix} {'UTC，当地时区未记录' if zone == 'Z' else '时区未记录'}"

    o = abs(offset)
    sign = "-" if offset < 0 else "+"
    # Python weekday(): Mon=0 .. Sun=6, matching Dart weekday-1.
    stamp = f"{prefix} {sign}{o // 60:02d}:{o % 60:02d} 周{_WEEKDAYS[day.weekday()]}"

    refs: list[str] = []
    seen: set[str] = set()
    qm = _QUOTE_RE.search(words)
    narrator = words if qm is None else words[: qm.start()]
    for match in _RELATIVE_RE.finditer(narrator):
        term = match.group(0)
        delta_map = {"前天": -2, "昨天": -1, "今天": 0, "明天": 1, "后天": 2}

        def plus(d: int) -> str:
            return fmt_date(day + dt.timedelta(days=d))

        if term in delta_map:
            item = f"{term}={plus(delta_map[term])}"
        else:
            # Dart: monday = 1 - day.weekday + (-7 | +7 | 0) where Dart Mon=1..Sun=7
            # In Python day.weekday() is Mon=0..Sun=6, so -day.weekday() == 1 - dart_weekday
            week_shift = -7 if term.startswith("上") else (7 if term.startswith("下") else 0)
            monday = -day.weekday() + week_shift
            last = term[-1]
            wd = 6 if last == "天" else _WEEKDAYS.find(last)
            if wd < 0:
                item = f"{term}={plus(monday)}至{plus(monday + 6)}"
            else:
                item = f"{term}={plus(monday + wd)}"
        if item not in seen:
            seen.add(item)
            refs.append(item)

    return stamp if not refs else f"{stamp}；若以发言日为准：{'，'.join(refs)}"
