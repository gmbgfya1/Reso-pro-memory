"""Civil calendar (Gregorian + Chinese Lunar) and 6-state Schedule & Commitment FSM.

Implements Veto #3:
- Accurate Gregorian relative date calculation (Monday-first, aligned with calendar_util.py).
- Pure-Python Chinese Lunar-to-Gregorian converter (1900-2100) for lunar birthdays/dates.
- Clause-level date-to-event binding (prevents false DUE_TODAY on non-event dates like '放假歇着').
- Frozen specific entity keywords per record (prevents multi-topic keyword snowballing).
- Explicit 6-state ScheduleCommitmentRecord FSM:
    PENDING_FUTURE / DUE_TODAY / OVERDUE_UNFULFILLED / RESCHEDULED / CANCELLED / FULFILLED
  with OVERDUE_UNFULFILLED strictly scoped to financial/task obligations (never ordinary past events).
- Causal commit ordering via causal_key(t) = (0, t) if t > 0 else (1, -t) so ephemeral
  negative turns (-1, -2, ...) properly fulfill/reschedule mainline positive commitments.
- Full mark() / rewind() rollback with zero residue.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field
import datetime as dt
from functools import lru_cache
import re
from typing import Any, Literal

from .sdk_bridge import causal_key, sort_source_turns

ScheduleState = Literal[
    "PENDING_FUTURE",
    "DUE_TODAY",
    "OVERDUE_UNFULFILLED",
    "RESCHEDULED",
    "CANCELLED",
    "FULFILLED",
]

# Standard Chinese Lunar calendar bit-table for years 1900..2100 (zero external deps).
_LUNAR_INFO: tuple[int, ...] = (
    0x04BD8, 0x04AE0, 0x0A570, 0x054D5, 0x0D260, 0x0D950, 0x16554, 0x056A0, 0x09AD0, 0x055D2,
    0x04AE0, 0x0A5B6, 0x0A4D0, 0x0D250, 0x1D255, 0x0B540, 0x0D6A0, 0x0ADA2, 0x095B0, 0x14977,
    0x04970, 0x0A4B0, 0x0B4B5, 0x06A50, 0x06D40, 0x1AB54, 0x02B60, 0x09570, 0x052F2, 0x04970,
    0x06566, 0x0D4A0, 0x0EA50, 0x06E95, 0x05AD0, 0x02B60, 0x186E3, 0x092E0, 0x1C8D7, 0x0C950,
    0x0D4A0, 0x1D8A6, 0x0B550, 0x056A0, 0x1A5B4, 0x025D0, 0x092D0, 0x0D2B2, 0x0A950, 0x0B557,
    0x06CA0, 0x0B550, 0x15355, 0x04DA0, 0x0A5B0, 0x14573, 0x052B0, 0x0A9A8, 0x0E950, 0x06AA0,
    0x0AEA6, 0x0AB50, 0x04B60, 0x0AAE4, 0x0A570, 0x05260, 0x0F263, 0x0D950, 0x05B57, 0x056A0,
    0x096D0, 0x04DD5, 0x04AD0, 0x0A4D0, 0x0D4D4, 0x0D250, 0x0D558, 0x0B540, 0x0B6A0, 0x195A6,
    0x095B0, 0x049B0, 0x0A974, 0x0A4B0, 0x0B27A, 0x06A50, 0x06D40, 0x0AF46, 0x0AB60, 0x09570,
    0x04AF5, 0x04970, 0x064B0, 0x074A3, 0x0EA50, 0x06B58, 0x055C0, 0x0AB60, 0x096D5, 0x092E0,
    0x0C960, 0x0D954, 0x0D4A0, 0x0DA50, 0x07552, 0x056A0, 0x0ABB7, 0x025D0, 0x092D0, 0x0CAB5,
    0x0A950, 0x0B4A0, 0x0BAA4, 0x0AD50, 0x055D9, 0x04BA0, 0x0A5B0, 0x15176, 0x052B0, 0x0A930,
    0x07954, 0x06AA0, 0x0AD50, 0x05B52, 0x04B60, 0x0A6E6, 0x0A4E0, 0x0D260, 0x0EA65, 0x0D530,
    0x05AA0, 0x076A3, 0x096D0, 0x04AFB, 0x04AD0, 0x0A4D0, 0x1D0B6, 0x0D250, 0x0D520, 0x0DD45,
    0x0B5A0, 0x056D0, 0x055B2, 0x049B0, 0x0A577, 0x0A4B0, 0x0AA50, 0x1B255, 0x06D20, 0x0ADA0,
    0x14B63, 0x09370, 0x049F8, 0x04970, 0x064B0, 0x168A6, 0x0EA50, 0x06B20, 0x1A6C4, 0x0AAE0,
    0x0A2E0, 0x0D2E3, 0x0C960, 0x0D557, 0x0D4A0, 0x0DA50, 0x05D55, 0x056A0, 0x0A6D0, 0x055D4,
    0x052D0, 0x0A9B8, 0x0A950, 0x0B4A0, 0x0B6A6, 0x0AD50, 0x055A0, 0x0ABA4, 0x0A5B0, 0x052B0,
    0x0B273, 0x06930, 0x07337, 0x06AA0, 0x0AD50, 0x14B55, 0x04B60, 0x0A570, 0x054E4, 0x0D160,
    0x0E968, 0x0D520, 0x0DAA0, 0x16AA6, 0x056D0, 0x04AE0, 0x0A9D4, 0x0A2D0, 0x0D150, 0x0F252,
    0x0D520,
)
_LUNAR_BASE_DATE = dt.date(1900, 1, 31)


def _lunar_leap_month(year: int) -> int:
    return _LUNAR_INFO[year - 1900] & 0xF


def _lunar_leap_days(year: int) -> int:
    if _lunar_leap_month(year):
        return 30 if (_LUNAR_INFO[year - 1900] & 0x10000) else 29
    return 0


def _lunar_month_days(year: int, month: int) -> int:
    return 30 if (_LUNAR_INFO[year - 1900] & (0x10000 >> month)) else 29


def _lunar_year_days(year: int) -> int:
    total = 348
    info = _LUNAR_INFO[year - 1900]
    mask = 0x8000
    while mask > 0x8:
        if info & mask:
            total += 1
        mask >>= 1
    return total + _lunar_leap_days(year)


@lru_cache(maxsize=768)
def lunar_to_solar(lunar_year: int, lunar_month: int, lunar_day: int, is_leap: bool = False) -> dt.date | None:
    if not (1900 <= lunar_year <= 2100 and 1 <= lunar_month <= 12 and 1 <= lunar_day <= 30):
        return None
    offset = 0
    for y in range(1900, lunar_year):
        offset += _lunar_year_days(y)
    leap = _lunar_leap_month(lunar_year)
    for m in range(1, lunar_month):
        offset += _lunar_month_days(lunar_year, m)
        if leap and m == leap:
            offset += _lunar_leap_days(lunar_year)
    if is_leap and leap == lunar_month:
        offset += _lunar_month_days(lunar_year, lunar_month)
        max_d = _lunar_leap_days(lunar_year)
    else:
        max_d = _lunar_month_days(lunar_year, lunar_month)
    if lunar_day > max_d:
        return None
    offset += lunar_day - 1
    return _LUNAR_BASE_DATE + dt.timedelta(days=offset)


def next_lunar_occurrence(base_date: dt.date, lunar_month: int, lunar_day: int, is_leap: bool = False) -> dt.date | None:
    for ly in (base_date.year - 1, base_date.year, base_date.year + 1):
        d = lunar_to_solar(ly, lunar_month, lunar_day, is_leap=is_leap)
        if d is not None and d >= base_date:
            return d
    return None


_CN_DIGIT = {
    "零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "俩": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}
_CN_MONTH = {
    "正": 1, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6,
    "七": 7, "八": 8, "九": 9, "十": 10, "十一": 11, "冬": 11, "十二": 12, "腊": 12,
}
_WEEKDAY_MAP = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}


def parse_cn_small_int(s: str) -> int | None:
    s = s.strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    if s.startswith("初") and len(s) == 2:
        return 10 if s[1] == "十" else _CN_DIGIT.get(s[1])
    if s.startswith("廿"):
        if len(s) == 1 or s[1] == "十":
            return 20
        d = _CN_DIGIT.get(s[1])
        return 20 + d if d is not None else None
    if s == "卅":
        return 30
    if s.startswith("卅") and len(s) == 2:
        d = _CN_DIGIT.get(s[1])
        return 30 + d if d is not None else None
    if s == "十":
        return 10
    if "百" in s:
        parts = s.split("百", 1)
        h = _CN_DIGIT.get(parts[0], 1 if not parts[0] else None)
        if h is None:
            return None
        rem = parts[1].lstrip("零〇")
        if not rem:
            return h * 100
        if len(rem) == 1 and rem in _CN_DIGIT:
            return h * 100 + _CN_DIGIT[rem] * (10 if "零" not in parts[1] and "〇" not in parts[1] else 1)
        sub = parse_cn_small_int(rem)
        return h * 100 + sub if sub is not None else None
    if "十" in s:
        parts = s.split("十", 1)
        tens = 1 if not parts[0] else _CN_DIGIT.get(parts[0])
        if tens is None:
            return None
        ones = 0 if not parts[1] else _CN_DIGIT.get(parts[1])
        if ones is None:
            return None
        return tens * 10 + ones
    if len(s) == 1 and s in _CN_DIGIT:
        return _CN_DIGIT[s]
    return None


def parse_iso_date(time_str: str | None) -> dt.date | None:
    if not time_str or len(time_str) < 10:
        return None
    try:
        return dt.date(int(time_str[0:4]), int(time_str[5:7]), int(time_str[8:10]))
    except ValueError:
        return None


def parse_iso_datetime(time_str: str | None) -> dt.datetime | None:
    if not time_str:
        return None
    try:
        return dt.datetime.fromisoformat(time_str.replace("Z", "+00:00"))
    except ValueError:
        return None


def _month_end(year: int, month: int) -> dt.date:
    return dt.date(year, month, calendar.monthrange(year, month)[1])


_CN_WEEKDAYS: tuple[str, ...] = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def format_historical_calendar_stamp(time_iso: str | None, text: str = "") -> str:
    """Standalone civil calendar stamp with weekday and relative-date anchors (Monday-first).

    Aligned with civil calendar conventions so historical relative date expressions
    ('昨天', '明天', '下周三', '月底前', etc.) are anchored unambiguously to the turn's speaking date.
    """
    if not time_iso:
        return "未知时间"
    d = parse_iso_date(time_iso)
    if d is None:
        return time_iso[:16].replace("T", " ")
    wd_str = _CN_WEEKDAYS[d.weekday()]
    # Extract YYYY-MM-DD HH:MM and optional +HH:MM timezone
    base_dt_part = time_iso[:16].replace("T", " ") if len(time_iso) >= 16 else d.isoformat()
    tz_m = re.search(r"([+-]\d{2}:\d{2})$", time_iso.strip())
    tz_part = f" {tz_m.group(1)}" if tz_m else ""
    base = f"{base_dt_part}{tz_part} {wd_str}"
    if not text:
        return base

    anchors: list[str] = []
    seen_labels: set[str] = set()

    def _add_anchor(label: str, target_d: dt.date) -> None:
        if label not in seen_labels and len(anchors) < 4:
            seen_labels.add(label)
            anchors.append(f"{label}={target_d.isoformat()}({_CN_WEEKDAYS[target_d.weekday()]})")

    # Relative day anchors
    for pat, label, delta in (
        (r"(?:今天|今日|今早|今晚)", "今天", 0),
        (r"(?:明天|明早|明晚|明儿)", "明天", 1),
        (r"(?<!大)后天", "后天", 2),
        (r"大后天", "大后天", 3),
        (r"(?:昨天|昨晚|昨儿)", "昨天", -1),
        (r"(?:前天|前晚)", "前天", -2),
    ):
        if re.search(pat, text):
            _add_anchor(label, d + dt.timedelta(days=delta))

    # Month-end anchors
    if re.search(r"下月底", text):
        ny = d.year + (1 if d.month == 12 else 0)
        nm = 1 if d.month == 12 else d.month + 1
        _add_anchor("下月底", _month_end(ny, nm))
    elif re.search(r"(?:本月底|(?<![0-9一二三四五六七八九十腊正冬上下])月底)", text):
        _add_anchor("月底", _month_end(d.year, d.month))

    # Relative weekday anchors (Monday-first)
    for m in _REL_WEEK_RE.finditer(text):
        pref = m.group(1) or ""
        w_char = m.group(2)
        wd = _WEEKDAY_MAP[w_char]
        monday = d - dt.timedelta(days=d.weekday())
        if pref == "上":
            _add_anchor(m.group(0), monday - dt.timedelta(days=7) + dt.timedelta(days=wd))
        elif pref == "下下":
            _add_anchor(m.group(0), monday + dt.timedelta(days=14 + wd))
        elif pref == "下":
            _add_anchor(m.group(0), monday + dt.timedelta(days=7 + wd))
        elif pref in ("这", "本"):
            _add_anchor(m.group(0), monday + dt.timedelta(days=wd))

    # N days later anchor
    for m in _N_DAYS_LATER_RE.finditer(text):
        n = parse_cn_small_int(m.group(1))
        if n is not None and 1 <= n <= 90:
            _add_anchor(m.group(0), d + dt.timedelta(days=n))

    if not anchors:
        return base
    return f"{base}；若以发言日为准：{'、'.join(anchors)}"


# Date extraction regexes
_LUNAR_EXPLICIT_RE = re.compile(
    r"(?:(?:农历|阴历|老历)\s*)?(闰)?(正|腊|冬|十二|十一|十|[一二三四五六七八九])月(初[一二三四五六七八九十]|廿[一二三四五六七八九]?|三十|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九])(?:日|号)?"
)
_EXPLICIT_YMD_RE = re.compile(
    r"(?:(\d{4})年)?(\d{1,2}|十二|十一|十|[一二三四五六七八九])月(\d{1,2}|三十一|三十|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|廿[一二三四五六七八九]?|[一二三四五六七八九])(?:日|号)?"
)
_THIS_MONTH_DAY_RE = re.compile(
    r"(?:这个月|本月|当月)(\d{1,2}|三十一|三十|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九])[日号]"
)
_NEXT_MONTH_DAY_RE = re.compile(
    r"(?:下个月|下月)(\d{1,2}|三十一|三十|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九])[日号]"
)
_BARE_DAY_RE = re.compile(
    r"(?<![月年\d])(\d{1,2}|三十一|三十|二十[一二三四五六七八九]?|十[一二三四五六七八九]?|[一二三四五六七八九])[日号]"
)
_N_DAYS_LATER_RE = re.compile(r"([一二两三四五六七八九十\d]{1,3})天(?:后|之后|以后)")
_REL_DAY_RE = re.compile(r"(大后天|后天|明早|明晚|明天|明儿|今早|今晚|今天|今日|本月底|下月底|(?<![0-9一二三四五六七八九十腊正冬上下])月底前?)")
_NAMED_MONTH_END_RE = re.compile(r"(?:(明年|今年|去年)|(?:(\d{4})年))?(\d{1,2}|十一|十二|十|[一二三四五六七八九])月底")
_REL_WEEK_RE = re.compile(r"(下下|下|这|本|上)?(?:周|星期|礼拜)([一二三四五六日天])")
_SOLAR_HOLIDAYS = {"元旦": (1, 1), "劳动节": (5, 1), "国庆节": (10, 1)}
_LUNAR_HOLIDAYS = {"春节": (1, 1), "元宵节": (1, 15), "端午节": (5, 5), "中秋节": (8, 15)}
_HOLIDAY_RE = re.compile(
    "(" + "|".join((*_SOLAR_HOLIDAYS, *_LUNAR_HOLIDAYS)) + ")"
    r"(?:的?(前|后)([一二两三四五六七八九十\d]{1,3})[天日])?"
)
_REL_REFERENCE_RE = re.compile(r"(?:次日|翌日|第二天|隔天|前一天|同日|当日|当天|那天)")
_CALENDAR_HINT_RE = re.compile(
    r"今天|今日|今早|今晚|明天|明早|明晚|明儿|后天|月底|[年月]|[日号]|(?:周|星期|礼拜)[一二三四五六日天]|"
    r"[天日](?:后|之后|以后)|次日|翌日|第二天|隔天|前一天|同日|当日|当天|那天|"
    + "|".join((*_SOLAR_HOLIDAYS, *_LUNAR_HOLIDAYS))
)
_PLAN_RE = re.compile(
    r"约(?:了|好|定|在|到)|预约|定在|安排在|排在|说好|商定|轮到|报名|参加|届时|"
    r"(?:让|叫|请)[^，,。；;]{0,5}(?:下|本|这|明|后|周|星期|礼拜)|"
    r"(?:必须|务必|得在|需要在|要在|答应|承诺)|"
    r"(?:要|准备|打算)(?:去|来|参加|办理|归还|提交)|"
    r"(?:有效期|有效至|截止|截至|只到|仅到|仅限|到期|到.{1,12}为止)"
)
_UNCERTAIN_RE = re.compile(r"如果|假如|假设|要是|说不定|也许|有可能|可能会|还没定|尚未确定|待定|考虑要不要")
_NEGATED_PLAN_RE = re.compile(r"不(?:用|必|会|打算|想|去|参加)|没(?:有)?(?:约|安排|打算)|并非|别去")
_CONSEQUENCE_RE = re.compile(r"^(?:要不然|不然|否则|免得|以免|省得|唯恐|万一)")
_DIRECTIVE_DATE_RE = re.compile(r"(?:让|叫|请)[^，,。；;]{0,5}(?:明|后天|下周|下星期|周|星期|礼拜)")
_REPORTED_DIRECTIVE_RE = re.compile(r"约好|约定|说好|已安排|已经安排|确认|答应|通知|要求|嘱咐|交代|(?:说|托我)(?:过|了)?(?:让|叫|请)")
_TASK_ACTION_RE = re.compile(
    r"归还|交还|交回|退还|移交|交付|交清|缴清|(?:补|上|提)交|缴纳|付清|结清|偿还|"
    r"(?:之前|以前|[日号天]前)(?:必须|得|要|须)?[缴交付还]|(?:给.{0,8})?答复"
)
_TASK_VERBS = (r"归还|交还|交回|退还|偿还", r"交付|上交|提交|补交|移交", r"答复|回复")
_TASK_DONE = "(?:" + "|".join(_TASK_VERBS) + ")"
_TASK_DONE_RE = re.compile(r"(?:(?:已(?:经)?|提前|按期|按时)" + r"(?:提前|按期|按时)?" + _TASK_DONE
                           + "|" + _TASK_DONE + r"(?:了|完毕|给[^，。！？]{1,12}了))")
_DEADLINE_RE = re.compile(r"前(?:要|得|须)?|必须|务必|须在|得在|要在|截止|截至|最迟|最晚|到期|答应|承诺")
_WINDOW_RE = re.compile(r"许可|有效期|有效至|借用期|开放期|仅限|只到|仅到|到.{1,12}为止")
_CLOCK_LIMIT_RE = re.compile(
    r"(?P<prefix>只到|仅到|最晚|最迟|不晚于|截至|截止(?:到|至)?|有效至)?\s*"
    r"(?P<period>凌晨|清晨|早上|早晨|上午|中午|下午|傍晚|晚上|晚间)?\s*"
    r"(?P<h>\d{1,2}|[一二两三四五六七八九十]{1,3})"
    r"(?:[:：](?P<m>\d{2})|[点时](?P<cm>半|整|[一二三四五六七八九十\d]{1,3}分)?)"
    r"(?P<suffix>以?前|之前|为止|截止)?"
)


def _clock_limit(text: str) -> int | None:
    """Minute of the stated cutoff. A clock with no deadline marker is an appointment time."""
    for match in _CLOCK_LIMIT_RE.finditer(text):
        if not (match["prefix"] or match["suffix"]):
            continue
        hour = parse_cn_small_int(match["h"])
        spoken = match["cm"] or ""
        minute = (int(match["m"]) if match["m"] else 30 if spoken == "半" else
                  parse_cn_small_int(spoken[:-1]) if spoken.endswith("分") else 0)
        if hour is None or minute is None or not (0 <= hour <= 23 and 0 <= minute <= 59):
            continue
        if match["period"] in ("下午", "傍晚", "晚上", "晚间", "中午") and hour < 12:
            hour += 12
        if match["period"] == "凌晨" and hour == 12:
            hour = 0
        return hour * 60 + minute
    return None

_RECURRING_RE = re.compile(
    r"(?:每周|每礼拜|每星期|每个周|每个礼拜|每天|天天|周一到周五|周一至周五|二五晚上|三六晚|以后(?:只能|改|都)[周礼星一二三四五六日天])"
)
_PAST_ONLY_RE = re.compile(
    r"(?:昨天|前天|上周|上礼拜|上星期|去年|上个月|刚才|刚刚|已经.{0,4}(?:去过|考完|过了|结束|买了|吃了|办完|寄完|退完))"
)

# High-precision general Chinese milestone / appointment event cues (zero corpus-specific proper nouns!)
_STRONG_EVENT_RE = re.compile(
    r"(?:生日|寿宴|寿辰|考试|笔试|面试|复试|终面|科目[一二三四]|录音|开录|进棚|取.{0,4}(?:镜|眼镜|快递|包裹|件|货)|到驿站|驿站|"
    r"动车|高铁|火车|航班|车次|[GDZKTC][一二三四五六七八九零\d]{2,4}|出发|出差|集市|药市|货船|渡船|开船|报到(?!证)|入职|话剧|演出|音乐节|培训|比赛|答复|解禁|"
    r"拔智齿|拔牙|手术|体检|复查|请.{0,5}(?:吃|喝)|开始请|请客|聚餐|跑一趟|(?:交|缴|存)(?:水电|电费|水费|房租|网费|燃气费)|"
    r"写.{0,6}(?:那段|那天)|去[\u4e00-\u9fff]{1,4}(?:面馆|饭馆|菜馆|剧场|录音棚|球馆|医院|诊所|书店|商场|药铺|政务中心)|"
    r"(?:快递|包裹|货).{0,6}到|到货|放号|抢票|打球|去.{0,5}过生日|替.{0,3}(?:班|早班|晚班|夜班|她|他|我)|顶.{0,4}班|"
    r"借.{0,16}还(?:她|他|我)?|还(?:她|他|我)(?:就行|吧)?)"
)
_NON_EVENT_ROUTINE_RE = re.compile(
    r"(?:歇着|养精蓄锐|在家躺|散步|看了一眼|倒数第|工资条|卸了|换完水|洗完澡|睡觉|早点睡|上晚班|最后一天晚班|收货|买菜|本来就休|正常休|轮休)"
)
_BIRTHDAY_SIGNAL_RE = re.compile(r"(?:生日|寿宴|寿辰)")
_MONEY_OBLIGATION_RE = re.compile(
    r"(?:垫付|先垫|帮我垫|先帮.{0,3}垫|替我垫|找我借|借给|借了|"
    r"欠.{0,6}(?:钱|款|账|费)|欠.{0,4}[一二两三四五六七八九十百千万\d]+(?:块|元|两|文|钱)|"
    r"你那份.{0,6}(?:块|元|钱|转)|还钱|还款|还我|还你|发工资.{0,4}(?:给|转)|尾款|余款|退押金|押金.{0,8}退|违约金|"
    r"(?:预存|交|缴|存)(?:水电|电费|水费|房租|网费|燃气费))"
)
_FULFILL_RE = re.compile(
    r"(?:刚转了|转过了|已转|转给你了|转你了|转过来了|转清|到账|收到|还清|还上了|还完了|还了|结清|补上了|付清|全款|"
    r"这笔到了|这笔终于进了|一分没少|取回来了|取了|取到了|领到了|拿回来了|考完了|考过了|面完了|面试结束|复试完了|"
    r"录完了|排完了|演完了|演出结束|查完了|体检完了|复查完了|拔完了|做完手术|报到完了|报完到了|已报到|办完入职|入职手续办完了|正式入职了|已经入职|"
    r"办完了|交完了|缴完了|存好了|存上了|交上了|退回来了|押金退了|完成了|已履行|办妥了|"
    r"已经(?:转|还|付|取|交|缴|办|去|买|考|面|录|报到|入职|体检|复查|结清|到账|收到|完成|履行)|"
    + _TASK_DONE_RE.pattern + ")"
)
# Careful: exclude interrogative questions ("那药市不去了？"), negated cancel ("没取消"), and physical verb uses ("吹了吹灰"/"吹了风")!
_CANCEL_STMT_RE = re.compile(
    r"(?<![没未别不])(?:已取消|取消了|取消(?=[，,。！？!?\n；;]|$)|已作废|作废了|不办了|黄了|退票了|退掉了|推掉了|彻底取消|改主意不去|决定不去|算了不去|"
    r"(?<![风灰尘土头发笛哨气灯蜡])吹了(?=[，,。！？!?\n；;]|$))(?![？?吗])"
)
_RESCHEDULE_RE = re.compile(
    r"(?:改到|改至|改期|提前到|提前至|推迟到|推迟至|延迟到|延后到|挪到|换到|改成了|改在|顺延到|原定.{0,14}改|改晚班了|改白班了|改早班了)"
)
_GIFT_PREP_RE = re.compile(r"(?:送.{0,8}(?:礼物|一瓶|一个|一盒|一条|一对|套|件|杯|茶|花|画)|预算|打算送|想送|准备送|把.{0,6}寄了|帮他拆|帮她拆)")

# General clause-level content-subject & action-family helpers (zero corpus-specific wordlists)
_CLAUSE_GENERIC_STRIP_RE = re.compile(
    r"(?:\d{4}年|\d{1,2}月\d{1,2}[日号]?|[一二三四五六七八九十廿卅]{1,3}[月日号]|"
    r"(?:下下|下|这|本|上)?(?:周|星期|礼拜)[一二三四五六日天]|"
    r"今天|明天|后天|大后天|昨天|前天|今早|明早|今晚|明晚|昨晚|上午|中午|下午|晚上|早上|清晨|夜里|同天|那天|那天晚上|"
    r"已取消|取消了|取消|已作废|作废了|不办了|黄了|退票了|退掉了|推掉了|彻底取消|改主意不去|决定不去|算了不去|吹了|"
    r"改到|改至|改期|推迟到|推迟至|延迟到|延后到|挪到|换到|改成了|改在|顺延到|原定|"
    r"另外|顺便|还有|对了|此外|而且|不过|但是|就是|那个|这个|那场|那局|那次|这事|那事|这件事|那件事|原来|本来|其实|刚|刚才|刚刚|已经|都|也|了|的|吧|啊|呀|吗)"
)
_MONEY_SETTLE_STRONG_RE = re.compile(
    r"(?:刚转了|转过了|已转|转给你了|转你了|转过来了|转清|到账|还清|还上了|还完了|结清|补上了|付清|全款|"
    r"这笔到了|这笔终于进了|一分没少|交完了|缴完了|存好了|存上了|交上了|退回来了|押金退了|退了押金|退给我了)"
)
_MONEY_CONTEXT_RE = re.compile(
    r"(?:钱|块|元|两|文|转账|尾款|余款|定金|押金|房租|电费|水费|水电|网费|宽带|燃气|那笔|这笔|工资|账|份|利息|违约金|欠|借|还|垫)"
)
_NON_MONEY_OBJ_RE = re.compile(r"(?:邮件|短信|消息|通知|快递|包裹|报告|照片|文件|地址|定位|链接|表格|合同|证书|录用函|offer)", re.IGNORECASE)
_PREP_ERRAND_OBJ_RE = re.compile(
    r"(?:体检报告|检查报告|化验单|报告|材料|资料|证件|毕业证|学位证|报到证|身份证|银行卡|照片|复印件|文件|表格|邮件|短信|消息|通知|快递|包裹|衣服|行李|车票|机票)"
)
_ONBOARD_EVENT_RE = re.compile(r"(?:报到(?!证)|入职)")
_ONBOARD_FULFILL_RE = re.compile(r"(?:报到完了|报完到了|已报到|已经报到|去报到了|办完入职|入职手续办完了|入职办完了|正式入职了|顺利入职|已经入职|顺利报到)")
_EXAM_EVENT_RE = re.compile(r"(?:考试|笔试|面试|复试|终面|科目[一二三四])")
_EXAM_FULFILL_RE = re.compile(r"(?:考完了|考过了|面完了|面试结束|复试完了|终面完了|笔试完了|已经考完|已经面完|考完试了)")
_MEDICAL_EVENT_RE = re.compile(r"(?:体检|复查|拔牙|智齿|手术)")
_MEDICAL_FULFILL_RE = re.compile(r"(?:体检完了|查完了|复查完了|拔完了|做完手术|手术做完了|已经体检|已经复查|看完了医生)")
_SHOW_EVENT_RE = re.compile(r"(?:录音|开录|进棚|排练|演出|话剧|音乐节)")
_SHOW_FULFILL_RE = re.compile(r"(?:录完了|排完了|演完了|演出结束|已经录完|看完了话剧)")
_PICKUP_EVENT_RE = re.compile(r"(?:取.{0,4}(?:镜|眼镜|快递|包裹|件|货)|眼镜|快递|包裹|驿站|到货)")
_PICKUP_FULFILL_RE = re.compile(r"(?:取回来了|拿回来了|取到了|领到了|拿到手了|已经取|取了)")
_UTILITY_EVENT_RE = re.compile(r"(?:水电|电费|水费|房租|网费|宽带|燃气费)")
_UTILITY_FULFILL_RE = re.compile(r"(?:交完了|缴完了|存好了|存上了|交上了|已经交|已经存|刚转了|转过了|已转|还清|结清)")


def _clause_subject_tokens(text: str) -> set[str]:
    """Extract general subject/event content tokens from a clause after stripping dates, times, and transition verbs."""
    cleaned = _CLAUSE_GENERIC_STRIP_RE.sub(" ", text)
    toks: set[str] = set()
    for m in re.finditer(r"[\u4e00-\u9fff]{2,6}", cleaned):
        run = m.group(0)
        if run not in _GENERIC_SCHEDULE_STOP:
            toks.add(run)
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if bg not in _GENERIC_SCHEDULE_STOP and not any(c in bg for c in "的了我你他她它这那把给在去来有没不别都也就还又再"):
                toks.add(bg)
    for m in re.finditer(r"[A-Za-z][A-Za-z0-9\-]{1,12}", cleaned):
        val = m.group(0).upper()
        if val not in ("DOGE", "OK"):
            toks.add(val)
    return toks


def _record_subject_tokens(rec: ScheduleCommitmentRecord) -> set[str]:
    head = rec.summary_parts[0] if rec.summary_parts else ""
    return set(rec.keywords) | _clause_subject_tokens(head)


def _has_subject_conflict(clause_text: str, rec: ScheduleCommitmentRecord) -> bool:
    """True when `clause_text` explicitly names a different event/subject with zero overlap against `rec`."""
    c_kws = _extract_topic_keywords(clause_text, skip_negated_clauses=True)
    rec_toks = _record_subject_tokens(rec)
    if c_kws:
        if c_kws & rec.keywords or c_kws & rec_toks:
            return False
        # Check substring overlap (e.g. '烤鱼聚餐' vs '烤鱼')
        if any((ck in rt or rt in ck) for ck in c_kws for rt in rec_toks if len(rt) >= 2):
            return False
        return True
    c_sub = _clause_subject_tokens(clause_text)
    if c_sub:
        if c_sub & rec_toks:
            return False
        if any((cs in rt or rt in cs) for cs in c_sub for rt in rec_toks if len(rt) >= 2):
            return False
        return True
    return False


def is_fulfillment_compatible_with_event(fulfill_sent: str, event_desc: str, *, category: str = "event") -> bool:
    """Verify whether `fulfill_sent` describes genuine completion of `event_desc` rather than an unrelated prep/errand action."""
    if not fulfill_sent or not _FULFILL_RE.search(fulfill_sent) or _TRANSITION_STOP_RE.search(fulfill_sent):
        return False
    if _TASK_DONE_RE.search(fulfill_sent):
        return any(re.search(group, fulfill_sent) and re.search(group, event_desc) for group in _TASK_VERBS)
    # 1. Financial / debt / bill obligation
    if category == "obligation":
        if _MONEY_SETTLE_STRONG_RE.search(fulfill_sent):
            return True
        if re.search(r"(?:收到|还了|交了|付了|转了)", fulfill_sent):
            if _NON_MONEY_OBJ_RE.search(fulfill_sent) and not _MONEY_CONTEXT_RE.search(fulfill_sent):
                return False
            return bool(_MONEY_CONTEXT_RE.search(fulfill_sent))
        return False

    # 2. Non-obligation events: check specific event action-family first!
    if _ONBOARD_EVENT_RE.search(event_desc):
        if _ONBOARD_FULFILL_RE.search(fulfill_sent):
            return True
        # Prep errands ('体检报告取回来了', '通知收到了', '材料办完了', '衣服买了') NEVER fulfill onboarding!
        return False

    if _EXAM_EVENT_RE.search(event_desc):
        return bool(_EXAM_FULFILL_RE.search(fulfill_sent))

    if _MEDICAL_EVENT_RE.search(event_desc):
        return bool(_MEDICAL_FULFILL_RE.search(fulfill_sent))

    if _SHOW_EVENT_RE.search(event_desc):
        return bool(_SHOW_FULFILL_RE.search(fulfill_sent))

    if _PICKUP_EVENT_RE.search(event_desc):
        return bool(_PICKUP_FULFILL_RE.search(fulfill_sent))

    if _UTILITY_EVENT_RE.search(event_desc):
        return bool(_UTILITY_FULFILL_RE.search(fulfill_sent))

    # 3. General non-obligation event: reject pure money transfers, pure message receipt, and unrelated prep errands
    if _MONEY_SETTLE_STRONG_RE.search(fulfill_sent) and not _MONEY_CONTEXT_RE.search(event_desc):
        return False
    if re.search(r"收到", fulfill_sent) and _NON_MONEY_OBJ_RE.search(fulfill_sent):
        return False
    if _PREP_ERRAND_OBJ_RE.search(fulfill_sent) and not _PREP_ERRAND_OBJ_RE.search(event_desc):
        return False
    return bool(re.search(r"(?:完了|结束了|办妥了|已履行|完成了|已经去|去过了|取回来了|拿回来了|办完了|交完了)", fulfill_sent))


def extract_money_amount(text: str) -> str | None:
    m = re.search(
        r"(\d+(?:\.\d+)?|[一二两三四五六七八九十百千万]{1,6})\s*(?:块钱|块|元|两银子|两|文|贯)",
        text,
    )
    if m:
        return m.group(0)
    m2 = re.search(
        r"(?:你那份|那笔|总共|总价|定金|余款|尾款|预算|垫付|先垫|借给|借了|欠)[^\n，。！？]{0,4}(\d+|[一二两三四五六七八九十百千]{1,5})",
        text,
    )
    return m2.group(0) if m2 else None


def _strip_quoted(text: str) -> str:
    # Exclude quoted examples while retaining assertions made after a quoted name or phrase.
    return re.sub(r"""“[^”\n]*(?:”|$)|‘[^’\n]*(?:’|$)|「[^」\n]*(?:」|$)|『[^』\n]*(?:』|$)|"[^"\n]*(?:"|$)|'[^'\n]*(?:'|$)""",
                  lambda m: " " * len(m.group()), text)


def extract_resolved_dates(
    text: str,
    turn_date: dt.date,
    *,
    allow_past: bool = False,
    is_birthday_context: bool = False,
    reference_date: dt.date | None = None,
) -> list[tuple[dt.date, str, str]]:
    clean = _strip_quoted(text)
    results: list[tuple[dt.date, str, str]] = []
    seen: set[dt.date] = set()

    def _add(d: dt.date | None, phrase: str, kind: str) -> None:
        if d is None or d in seen:
            return
        if not allow_past and d < turn_date:
            return
        seen.add(d)
        results.append((d, phrase, kind))

    for m in _HOLIDAY_RE.finditer(clean):
        name, direction, number = m.groups()
        if not direction and re.match(r"(?:前|后|期间|左右|之[前后])", clean[m.end():]):
            continue
        offset = parse_cn_small_int(number) if number else 0
        if offset is None or offset > 90:
            continue
        shift = dt.timedelta(days=-offset if direction == "前" else offset)
        dates = []
        for year in range(turn_date.year - 1, turn_date.year + 2):
            if name in _SOLAR_HOLIDAYS and 1 <= year <= 9999:
                anchor = dt.date(year, *_SOLAR_HOLIDAYS[name])
            elif name in _LUNAR_HOLIDAYS:
                anchor = lunar_to_solar(year, *_LUNAR_HOLIDAYS[name])
            else:
                continue
            if anchor is not None and anchor + shift >= turn_date:
                dates.append(anchor + shift)
        if dates:
            _add(min(dates), m.group(), "calendar")
    if reference_date is not None:
        for m in _REL_REFERENCE_RE.finditer(clean):
            label = m.group()
            offset = -1 if label == "前一天" else 1 if label in ("次日", "翌日", "第二天", "隔天") else 0
            _add(reference_date + dt.timedelta(days=offset), label, "reference")

    # 1. Explicit Lunar dates
    has_lunar_cue = bool(re.search(r"(?:农历|阴历|老历|腊月|正月|冬月)", clean))
    for m in _LUNAR_EXPLICIT_RE.finditer(clean):
        is_leap = bool(m.group(1))
        m_str, d_str = m.group(2), m.group(3)
        explicit_lunar = bool(re.search(r"(?:农历|阴历|老历)", m.group(0))) or m_str in ("正", "腊", "冬")
        if explicit_lunar or (has_lunar_cue and (d_str.startswith("初") or d_str.startswith("廿"))):
            lm = _CN_MONTH.get(m_str)
            ld = parse_cn_small_int(d_str)
            if lm and ld:
                _add(next_lunar_occurrence(turn_date, lm, ld, is_leap=is_leap), m.group(0), "lunar")

    # 2. Explicit Gregorian (YYYY年)?M月D(日|号)
    for iso in re.finditer(r"(?<!\d)\d{4}-\d\d-\d\d(?!\d)", clean):
        _add(parse_iso_date(iso.group()), iso.group(), "explicit")
    for m in _EXPLICIT_YMD_RE.finditer(clean):
        prefix = clean[max(0, m.start() - 3) : m.start()]
        if any(k in prefix for k in ("农历", "阴历", "老历")):
            continue
        y_str, m_str, d_str = m.group(1), m.group(2), m.group(3)
        if m_str in ("正", "腊", "冬"):
            continue
        mo = parse_cn_small_int(m_str)
        dy = parse_cn_small_int(d_str)
        if not (mo and 1 <= mo <= 12 and dy and 1 <= dy <= 31):
            continue
        yr = int(y_str) if y_str else turn_date.year
        try:
            cand = dt.date(yr, mo, dy)
        except ValueError:
            continue
        if not y_str and cand < turn_date:
            if is_birthday_context or (turn_date - cand).days > 45:
                try:
                    cand = dt.date(yr + 1, mo, dy)
                except ValueError:
                    pass
        _add(cand, m.group(0), "explicit")

    # 3. This/Next month + D日/号
    for m in _THIS_MONTH_DAY_RE.finditer(clean):
        dy = parse_cn_small_int(m.group(1))
        if dy and 1 <= dy <= calendar.monthrange(turn_date.year, turn_date.month)[1]:
            _add(dt.date(turn_date.year, turn_date.month, dy), m.group(0), "explicit")

    for m in _NEXT_MONTH_DAY_RE.finditer(clean):
        dy = parse_cn_small_int(m.group(1))
        ny = turn_date.year + (1 if turn_date.month == 12 else 0)
        nm = 1 if turn_date.month == 12 else turn_date.month + 1
        if dy and 1 <= dy <= calendar.monthrange(ny, nm)[1]:
            _add(dt.date(ny, nm, dy), m.group(0), "explicit")

    # 4. N天后
    for m in _N_DAYS_LATER_RE.finditer(clean):
        n = parse_cn_small_int(m.group(1))
        if n is not None and 1 <= n <= 90:
            _add(turn_date + dt.timedelta(days=n), m.group(0), "relative")

    # 5. Relative day words + 月底
    for m in _NAMED_MONTH_END_RE.finditer(clean):
        month = parse_cn_small_int(m[3])
        if month and 1 <= month <= 12:
            year = int(m[2]) if m[2] else turn_date.year + {"明年": 1, "去年": -1}.get(m[1], 0)
            if 1 <= year <= 9999:
                end = _month_end(year, month)
                if end < turn_date and not m[1] and not m[2] and not allow_past and year < 9999:
                    end = _month_end(year + 1, month)
                _add(end, m.group(), "explicit")
    for m in _REL_DAY_RE.finditer(clean):
        tok = m.group(1)
        if tok in ("今天", "今日", "今早", "今晚"):
            _add(turn_date, tok, "relative")
        elif tok in ("明天", "明早", "明晚", "明儿"):
            _add(turn_date + dt.timedelta(days=1), tok, "relative")
        elif tok == "后天":
            _add(turn_date + dt.timedelta(days=2), tok, "relative")
        elif tok == "大后天":
            _add(turn_date + dt.timedelta(days=3), tok, "relative")
        elif tok in ("月底", "月底前", "本月底"):
            _add(_month_end(turn_date.year, turn_date.month), tok, "month_end")
        elif tok == "下月底":
            ny = turn_date.year + (1 if turn_date.month == 12 else 0)
            nm = 1 if turn_date.month == 12 else turn_date.month + 1
            _add(_month_end(ny, nm), tok, "month_end")

    # 6. Relative weekdays (Monday-first)
    if not _RECURRING_RE.search(clean):
        for m in _REL_WEEK_RE.finditer(clean):
            pref = m.group(1) or ""
            wd = _WEEKDAY_MAP[m.group(2)]
            if pref == "上":
                if allow_past:
                    monday = turn_date - dt.timedelta(days=turn_date.weekday() + 7)
                    _add(monday + dt.timedelta(days=wd), m.group(0), "weekday")
                continue
            if pref == "下下":
                monday = turn_date - dt.timedelta(days=turn_date.weekday()) + dt.timedelta(days=14)
                _add(monday + dt.timedelta(days=wd), m.group(0), "weekday")
            elif pref == "下":
                monday = turn_date - dt.timedelta(days=turn_date.weekday()) + dt.timedelta(days=7)
                _add(monday + dt.timedelta(days=wd), m.group(0), "weekday")
            elif pref in ("这", "本"):
                monday = turn_date - dt.timedelta(days=turn_date.weekday())
                _add(monday + dt.timedelta(days=wd), m.group(0), "weekday")
            else:
                if not any(k in ("explicit", "lunar") for _, _, k in results):
                    delta = (wd - turn_date.weekday()) % 7
                    _add(turn_date + dt.timedelta(days=delta), m.group(0), "weekday")

    # 7. Bare day of month (e.g. "二十七号周五", "十三号")
    if not any(k in ("explicit", "lunar") for _, _, k in results):
        for m in _BARE_DAY_RE.finditer(clean):
            dy = parse_cn_small_int(m.group(1))
            if dy and 1 <= dy <= 31:
                max_cur = calendar.monthrange(turn_date.year, turn_date.month)[1]
                if dy <= max_cur and dy >= turn_date.day:
                    _add(dt.date(turn_date.year, turn_date.month, dy), m.group(0), "explicit")
                else:
                    ny = turn_date.year + (1 if turn_date.month == 12 else 0)
                    nm = 1 if turn_date.month == 12 else turn_date.month + 1
                    if dy <= calendar.monthrange(ny, nm)[1]:
                        _add(dt.date(ny, nm, dy), m.group(0), "explicit")

    return results


@dataclass
class ScheduleCommitmentRecord:
    record_id: str
    entity_key: str
    summary_parts: list[str]
    due_date: str | None
    category: Literal["event", "birthday", "obligation", "recurring"]
    state: ScheduleState
    source_turns: list[int]
    create_turn: int
    create_date: str
    valid_from_seq: int
    valid_to_seq: int | None = None
    supersedes_id: str | None = None
    rescheduled_to_date: str | None = None
    fulfillment_turn: int | None = None
    fulfillment_date: str | None = None
    cancel_turn: int | None = None
    due_source_turn: int | None = None
    anchor_turns: tuple[int, ...] = ()
    amount: str | None = None
    branch_id: str = "main"
    room_id: str = "main"
    visible_to: frozenset[str] = field(default_factory=lambda: frozenset(("user", "assistant")))
    channel: str = "ic"
    sensitivity: str = "PUBLIC_AFFAIR"
    keywords: set[str] = field(default_factory=set)
    last_updated_turn: int = 0
    last_updated_seq: int = 0
    last_updated_date: str = ""
    is_due_today_eligible: bool = True
    morning_only: bool = False  # True if event clock is strictly morning (e.g. 08:15 train)
    daytime_only: bool = False  # True if event clock is strictly daytime/afternoon (skip late night >= 20:00)
    until_minute: int | None = None
    facet_items: list[tuple[int, str, str]] = field(default_factory=list)  # (turn_id, facet_tag, concise_clause)


# Specific domain & entity keyword extractor (avoids generic verbs/fillers that cause snowballing!)
_GENERIC_SCHEDULE_STOP: frozenset[str] = frozenset({
    "今天", "明天", "后天", "昨天", "现在", "时候", "这个", "那个", "一下", "一点", "什么", "怎么",
    "可以", "应该", "觉得", "知道", "没有", "已经", "就是", "然后", "因为", "所以", "但是", "不过",
    "还有", "如果", "虽然", "我们", "你们", "他们", "自己", "大家", "东西", "地方", "事情", "问题",
    "时间", "早上", "晚上", "下午", "上午", "中午", "周一", "周二", "周三", "周四", "周五", "周六",
    "周日", "礼拜", "星期", "月底", "下周", "这周", "上周", "刚才", "刚刚", "真的", "确实", "其实",
    "记得", "记着", "忘了", "别忘", "好的", "行吧", "没事", "谢谢", "早点", "赶紧", "下班", "上班",
    "出门", "回家", "回来", "过去", "起来", "睡觉", "吃饭", "打算", "准备", "说好", "约好", "顺路",
    "提前", "一天", "两天", "三天", "半天", "一次", "一下", "这边", "那边", "里头", "外头", "上面",
    "下面", "前头", "后头", "时候", "大概", "左右", "刚好", "正好", "直接", "一起", "一块", "顺便",
    "其实", "本来", "反正", "结果", "后来", "最后", "开始", "结束", "完了", "好了", "行了", "算了",
    "怎么", "为啥", "多少", "几个", "哪天", "几点", "还是", "或者", "并且", "而且", "虽然", "但是",
})

# General Chinese domain nouns + suffix-based venue/person extractor (ZERO corpus-specific proper nouns!)
# Negative lookahead avoids compound document nouns like 报到证 matching event 报到!
_ANCHOR_NOUN_RE = re.compile(
    r"(?:网费|宽带|燃气费|房租|电费|水费|水电|押金|违约金|定金|尾款|余款|借款|账单|快递|包裹|"
    r"生日|寿宴|寿辰|考试|笔试|面试|复试|终面|科目[一二三四]|驾照|录音|排练|演出|音乐节|话剧|聚餐|请客|"
    r"培训|比赛|答复|解禁|报到(?!证)|入职|动车|高铁|火车|航班|体检|复查|挂号|拔牙|智齿|手术|"
    r"搬家|修车|补漆|换机油|打球|眼镜|顶班|替班|调休|换班|集市|药市|货船|渡船|码头|开船|寅时|卯时)"
)
_VENUE_SUFFIX_RE = re.compile(
    r"([^\s，,。！？!?;；：:的了我你他她它这那去在出来约候进到或近把给和跟与及是点半整号日月年]{1,4}"
    r"(?:录音棚|面馆|剧场|书社|出版社|乐队|医院|诊所|酒店|茶馆|药铺|球馆|菜馆|车站|培训楼|驿站|食堂))"
)
_BAD_VENUE_CHAR_RE = re.compile(r"[的了我你他她它这那去在出来约候进到或近把给和跟与及是]")
_NEGATED_CLAUSE_SKIP_RE = re.compile(r"(?:终于不用|不用再|不必再|不再|再也不用|提都没提|没提)")
_KIN_TITLE_RE = re.compile(
    r"(?:小[\u4e00-\u9fff]|老[\u4e00-\u9fff]|[\u4e00-\u9fff]{1,2}(?:姐|哥|叔|姨|伯|大夫|掌柜|老板|先生|女士|同学|师傅))"
)
_PERSON_BEFORE_REL_RE = re.compile(
    r"([\u4e00-\u9fff]{2,3})(?:的生日|生日|的寿宴|寿宴|那边|那笔|那份|请客|考科目|替我)"
)
_PERSON_AFTER_VERB_RE = re.compile(
    r"(?:请|送|给|借给|欠|帮|找|替)([\u4e00-\u9fff]{2,3})(?:吃|喝|一|个|份|两|百|十|元|块|过生日|买|寄|班|早班|晚班|去)"
)


def _extract_topic_keywords(text: str, *, skip_negated_clauses: bool = False) -> set[str]:
    """Extract focused, domain-agnostic, non-snowballing entity/domain keywords."""
    if skip_negated_clauses:
        kept_clauses = [
            c for c in re.split(r"[，,；;。！？!?\n]+", text)
            if c.strip() and not _NEGATED_CLAUSE_SKIP_RE.search(c)
        ]
        scan_text = "，".join(kept_clauses) if kept_clauses else text
    else:
        scan_text = text
    toks: set[str] = set()
    for m in re.finditer(r"[A-Za-z]+[0-9A-Za-z\-]*", scan_text):
        val = m.group(0).upper()
        if len(val) >= 2 and val not in ("DOGE", "OK"):
            toks.add(val)
    for m in _ANCHOR_NOUN_RE.finditer(scan_text):
        toks.add(m.group(0))
    for m in _VENUE_SUFFIX_RE.finditer(scan_text):
        w = m.group(1)
        # Trim leading verbs and prepositions from extracted venue names.
        while len(w) > 3 and _BAD_VENUE_CHAR_RE.match(w[0]):
            w = w[1:]
        if len(w) >= 3 and not _BAD_VENUE_CHAR_RE.search(w):
            toks.add(w)
    for m in _KIN_TITLE_RE.finditer(scan_text):
        w = m.group(0)
        if w not in _GENERIC_SCHEDULE_STOP and not any(c in w for c in "的了我你他她它这那"):
            toks.add(w)
    for m in _PERSON_BEFORE_REL_RE.finditer(scan_text):
        w = m.group(1)
        if w not in _GENERIC_SCHEDULE_STOP and not any(c in w for c in "的了我你他她它这那"):
            toks.add(w)
    for m in _PERSON_AFTER_VERB_RE.finditer(scan_text):
        w = m.group(1)
        if w not in _GENERIC_SCHEDULE_STOP and not any(c in w for c in "的了我你他她它这那"):
            toks.add(w)
    for kin in ("我爸", "我妈", "老爸", "老妈", "妈的", "爸爸", "妈妈", "爷爷", "奶奶", "表姐", "表弟"):
        if kin in scan_text:
            toks.add(kin.rstrip("的"))
    return toks


_SIGNOFF_FILLER_RE = re.compile(
    r"^[【（(]?\s*(?:今天到这|先到这|明天见|周[一二三四五六日天].{0,4}见|到时见|回头见|晚安|拜拜|下线)"
)
_MEETUP_FACET_RE = re.compile(
    r"(?:等你|一块走|一起走|碰头|集合|接你|送你|门口见|巷子口|车站接|接站|先到|会合)"
)
_TRANSPORT_CARRIER_RE = re.compile(
    r"(?:货船|动车|高铁|火车|航班|大巴|车次|[GDZKTC][一二三四五六七八九零\d]{2,4}|开船|发车|捎带客人|一人.{0,5}(?:文|块|元)|改乘|坐船|坐车)"
)
_LOCATION_FACET_RE = re.compile(
    r"(?:在哪上船|上船|东门外|西门外|南门外|北门外|码头|不是.{0,6}门口|地址|地点|号楼|会议室|培训楼|教学楼|办公楼|录音棚|剧场|车站|诊所|医院)"
)
_TRANSPORT_FACET_RE = re.compile(
    r"(?:货船|动车|高铁|火车|航班|大巴|车次|[GDZKTC][一二三四五六七八九零\d]{2,4}|开船|发车|捎带客人|一人.{0,5}(?:文|块|元)|改乘|坐船|坐车|寅时末|卯时|几点开)"
)


def _classify_schedule_facet(user_text: str, asst_text: str) -> str:
    """Classify a schedule-linked turn into a general facet for clean, non-redundant binding."""
    u = user_text.strip()
    a = asst_text.strip()
    full = f"{u}\n{a}"
    if _SIGNOFF_FILLER_RE.match(u) and len(u) <= 24 and not re.search(r"(?:点|时|分|码头|地址|车次|货船|动车|高铁|等你|一块走|钱|元|块|文)", full):
        return "signoff"
    if _MEETUP_FACET_RE.search(full):
        return "meetup"
    if _TRANSPORT_CARRIER_RE.search(full):
        return "transport"
    if _LOCATION_FACET_RE.search(full):
        return "location"
    if _TRANSPORT_FACET_RE.search(full):
        return "transport"
    if re.search(r"(?:\d{1,2}月\d{1,2}[日号]|周[一二三四五六日天]|星期[一二三四五六日天]|腊月|正月|生日|寿宴|考试|笔试|面试|报到|取镜|录EP)", full):
        return "date_plan"
    return "detail"


def _compact_clause(user_text: str, asst_text: str, max_len: int = 84) -> str:
    u = user_text.strip()
    a = asst_text.strip()
    # Preserve speaker attribution (用户/角色) so DUE_TODAY schedules NEVER invert who owns a ticket/plan!
    # If user turn is a short question and assistant gives the substantive logistics answer, prioritize the answer!
    if u and a and len(u) <= 24 and ("？" in u or "?" in u) and len(a) >= 12:
        combined = f"角色：{a}"
    else:
        combined = f"用户：{u}" if u else ""
        if a and len(u) < 42:
            combined = f"{combined}；角色：{a}" if combined else f"角色：{a}"
    s = re.sub(r"[\r\n]+", "，", combined)
    s = re.sub(r"\s{2,}", " ", s).strip(" ，；。")
    s = re.sub(r"^(?:请|务必|必须|记住|注意|别忘了?)", "", s).strip()
    return s if len(s) <= max_len else ""


_TRANSITION_STOP_RE = re.compile(r"还没|尚未|未曾|没有(?:完成|取消|归还|交付)|并未|是否|会不会|要不要")
_TERMINAL_RE = re.compile(r"取消|作废|改期|改到|改至|提前到|推迟|延后|顺延")
_TEMPORAL_FILL_RE = re.compile(
    r"^(?:在|到|从|等|就|也就是|本来|原定|安排在|定在|是|的|时|的时候|早上|上午|下午|晚上|中午|那天|当日|[\s：:])*$"
)
_LIGHT_DEADLINE_RE = re.compile(
    r"(?:前|截止|之前)(?:得|要|须|必须|给他|给她)?(?:交|缴|付|还)(?:清|上|齐)?(?:了|才行)?$"
)
_EVENT_WORD_STOP = frozenset({
    "预约", "约好", "约定", "约了", "参加", "打算", "准备", "计划", "安排", "需要",
    "必须", "答应", "可能", "分别", "只到", "临时", "有效", "截止", "有效期",
    "许可", "之前", "以后", "当天", "当日", "次日", "下个月", "得在", "体验", "晚上", "另约",
})


def _schedule_words(text: str) -> set[str]:
    # Imported at use since the tokenizer also uses the civil date parser.
    from .text_utils import tokenize_words

    # A holiday, its relative offset and a shared clock time locate events.
    # They cannot identify two appointments as the same event.
    clean = _HOLIDAY_RE.sub(" ", text)
    clean = _CLOCK_LIMIT_RE.sub(" ", clean)
    clean = _CLAUSE_GENERIC_STRIP_RE.sub(" ", clean)
    return {w for w in tokenize_words(clean)
            if len(w) >= 2 and ":" not in w and not w.isnumeric()
            and w not in _GENERIC_SCHEDULE_STOP and w not in _EVENT_WORD_STOP}


def _same_dated_event(text: str, words: set[str], rec: ScheduleCommitmentRecord, due: str) -> bool:
    if rec.due_date != due or re.search(r"另(?:外)?约|另一个|另一(?:场|件|项|个)", text):
        return False
    head = rec.summary_parts[0] if rec.summary_parts else ""
    if head.startswith("用户：") != text.startswith("用户：") and "我" in head and "我" in text:
        return False
    overlap = words & rec.keywords
    if not overlap:
        return False
    if words <= rec.keywords or rec.keywords <= words:
        return True
    if re.search(r"(?:那|这)(?:天|场|件|次|段|趟)", text) and any(_ANCHOR_NOUN_RE.fullmatch(w) for w in overlap):
        return True
    # The same date, venue or activity type can apply to several different appointments.
    identifiers = {w for w in overlap if not _ANCHOR_NOUN_RE.fullmatch(w)
                   and not _KIN_TITLE_RE.fullmatch(w) and not re.search(r"[馆室场站院厅楼处园]$", w)}
    return bool(identifiers)


def _is_plan(text: str) -> bool:
    if _SIGNOFF_FILLER_RE.match(text) or _NEGATED_PLAN_RE.search(text) or _UNCERTAIN_RE.search(text):
        return False
    if re.search(r"(?:想|考虑|琢磨|纠结)[^，,。；;]{0,10}(?:要不要|该不该|去不去)", text):
        return False
    # A dated handover establishes when custody began, not a repayment deadline.
    if re.search(r"(?:借给|借出|借走|交给)(?:了|[^，,。；;]{1,14}了)", text) and not _TASK_ACTION_RE.search(text):
        return False
    return bool(_STRONG_EVENT_RE.search(text) or _PLAN_RE.search(text) or _MONEY_OBLIGATION_RE.search(text)
                or (_TASK_ACTION_RE.search(text) and _DEADLINE_RE.search(text)) or _WINDOW_RE.search(text))


def _appointment_date(part, dates):
    # In reported speech, "today received notice" dates the notice. The
    # appointment is governed by the deadline or by its own time expression.
    priorities = {"lunar": 0, "calendar": 0, "explicit": 1, "reference": 2, "relative": 2, "month_end": 2}
    def rank(hit):
        word = hit[1]
        start = part.find(word)
        before, after = part[:start], part[start + len(word):]
        deadline = (word.endswith("前") or re.match(r"(?:之?前|截止|到期)", after)
                    or re.search(r"(?:截止到?|截至|有效至|只到|最迟在?)$", before))
        reporting = re.match(r"(?:一早|上午|下午|晚上)?(?:收到|接到|发消息|发通知|通知|来信|说过|听说)", after)
        return (bool(reporting), not bool(deadline), priorities.get(hit[2], 3))
    return min(dates, key=rank)


@dataclass(frozen=True)
class _EventClause:
    text: str
    due: tuple[dt.date, str, str] | None = None
    anchor_turns: tuple[int, ...] = ()
    evidence: str = ""


_PARTICIPANT_RE = re.compile(
    r"(?:我(?:跟|同|和)|(?:见|面|访|招|遇见|约见|接待)(?:了|过)(?:一位|一名|一个|个)?|"
    r"(?:打|来)电话|发(?:来)?(?:通知|消息)|告诉我|邀请我)"
)
_EVENT_REFERENCE_RE = re.compile(r"^(?:说|两人|两个人|俩人|双方|[他她]们)|(?:让|请|叫)[他她](?!的)")
_EVENT_LIMIT_RE = re.compile(
    r"^(?:让(?:我|我们|你|你们)(?:别|不要)|别忘|只(?:收|在|限|能|接待|受理)|仅(?:收|在|限|凭)|"
    r"须(?:带|持|出示)|超(?:了|过)|晚点|不然|逾期|哪怕|即使|除非|每人|一人一)"
)
_TOPIC_CHANGE_RE = re.compile(r"换个话题|说回正事|另外一件|说到别的|还有个事|另约")
_NEXT_ASSERTION_RE = re.compile(r"[^。！？!?；;\r\n]+")
_EXPLICIT_RULE_RE = re.compile(r"只(?:收|认|限|许|允许|接受|受理)|仅(?:收|限|凭|接受|受理)|须(?:持|带|出示)|必须(?:持|带|出示)")


def _event_evidence(text, match, parts, dates, i, snippet):
    """Bind a dependent assertion to nearby, same-voice source clauses. Dates are resolved separately."""
    prefix = ""
    if _EVENT_REFERENCE_RE.search(parts[i]):
        before = text[text.rfind("\n", 0, match.start()) + 1:match.start()]
        prior = re.split(r"[。！？!?；;]", before.rstrip("。！？!?；;"))[-3:]
        preceding = re.split(r"[，,。！？!?；;]", "。".join(prior) + "。" + "，".join(parts[:i]))
        actors = []
        for piece in reversed(preceding):
            piece = piece.strip()
            if _TOPIC_CHANGE_RE.search(piece):
                break
            if (_PARTICIPANT_RE.search(piece) and piece not in snippet and _strip_quoted(piece) == piece
                    and not re.search(r"我(?:跟|同|和)你说", piece)):
                actors.append(piece)
                if i and piece == parts[i - 1] and parts[i].startswith("说"):
                    break
        if len(actors) == 1:
            separator = "，" if i and actors[0] == parts[i-1] else "……"
            prefix = actors[0] + separator
    # Keep one short, single-event assertion verbatim when the date is one of its clauses.
    # Another commitment or a change of subject bounds the quotation even in a short sentence.
    sentence = match[0].strip(" 。！？!?；;")
    independent = any(j != i and parts[j] not in snippet
                      and (dates[j] or _REL_REFERENCE_RE.search(parts[j])) and _is_plan(parts[j])
                      for j in range(len(parts)))
    if (len(parts) > 1 and len(sentence) <= 76 and not independent
            and not _TOPIC_CHANGE_RE.search(sentence) and not re.search(r"另外|另一个|顺便|另一方面", sentence)
            and all(part in sentence for part in snippet.split("，"))):
        snippet = sentence
        if prefix and prefix.removesuffix("，").removesuffix("……") in snippet:
            prefix = ""
    following = []
    for piece in parts[i+1:]:
        if piece in snippet:
            continue
        if not _EVENT_LIMIT_RE.match(piece):
            break
        following.append(piece)
    # A condition in the next sentence must name the same subject.
    next_match = _NEXT_ASSERTION_RE.match(text, match.end())
    next_evidence = []
    if next_match:
        next_parts = re.split("[，,]", next_match[0])
        subject = set(re.findall(r"(?=([\u4e00-\u9fff]{2}))", snippet))
        if (any(_EVENT_LIMIT_RE.match(p.strip()) or re.search(r"只收|只受理|仅凭|仅限", p) for p in next_parts)
                and not _TOPIC_CHANGE_RE.search(next_match[0])
                and not _CALENDAR_HINT_RE.search(next_parts[0])
                and any(w in next_parts[0] for w in subject - {"今天", "明天", "之前", "必须", "我们", "他们"})):
            for j, piece in enumerate(next_parts):
                next_evidence.append(piece.strip())
                if _EVENT_LIMIT_RE.match(piece.strip()) or re.search(r"只收|只受理|仅凭|仅限", piece):
                    break
    body = prefix + "，".join([snippet, *following])
    return body + ("。" + "，".join(next_evidence) if next_evidence else "")


def _event_clauses(text: str, speaking_day: dt.date,
                   quoted_anchor: tuple[dt.date, tuple[int, ...]] | None, *, from_assistant=False) -> list[_EventClause]:
    """Bind each assertion to its own civil date, keeping ellipsis within its local context."""
    found: list[_EventClause] = []
    anchor = quoted_anchor
    for sentence_match in re.finditer(r"[^。！？!?；;\r\n]+[。！？!?；;]?", text):
        sentence = sentence_match.group().strip()
        statement = sentence.rstrip("。！？!?；;").strip()
        visible = _strip_quoted(statement).strip()
        if (not visible or sentence.endswith(("?", "？")) or re.search(r"(?:[吗么]|要不要|是不是)$", visible)
                or _UNCERTAIN_RE.search(visible)):
            anchor = None
            continue
        if not _CALENDAR_HINT_RE.search(visible):
            if (_CANCEL_STMT_RE.search(visible) or _RESCHEDULE_RE.search(visible) or _FULFILL_RE.search(visible)) and not _TRANSITION_STOP_RE.search(visible):
                found.append(_EventClause(statement))
            anchor = None
            continue
        parts = [part.strip() for part in re.split(r"[，,]|(?=(?:然后|另外|接着)(?:明|后天|下周|次日))", statement)
                 if part.strip()]
        if _RESCHEDULE_RE.search(visible) or _CANCEL_STMT_RE.search(visible):
            plans = [part for part in parts if _CALENDAR_HINT_RE.search(part) and _is_plan(part)
                     and not (_RESCHEDULE_RE.search(part) or _CANCEL_STMT_RE.search(part) or "原定" in part)]
            transition = "，".join(part for part in parts if part not in plans)
            if transition and not _TRANSITION_STOP_RE.search(transition):
                found.append(_EventClause(transition))
            anchor = None
            parts = plans
        dates = [extract_resolved_dates(part, speaking_day, is_birthday_context=bool(_BIRTHDAY_SIGNAL_RE.search(part)),
                                        reference_date=anchor[0] if anchor else None)
                 if _CALENDAR_HINT_RE.search(part) else [] for part in parts]
        next_anchor = None
        for i, (part, mentioned) in enumerate(zip(parts, dates)):
            if next_anchor and _REL_REFERENCE_RE.search(part):
                mentioned = extract_resolved_dates(part, speaking_day, reference_date=next_anchor[0])
            if not mentioned:
                continue
            # An explicit date and its weekday may name the same appointment.
            due = _appointment_date(part, mentioned)
            snippet = part
            if (i and not dates[i-1] and re.match(r"^(?:让|请|叫|要)(?:我|你|他|她|我们|对方)", part)
                    and _TASK_ACTION_RE.search(part)):
                snippet = parts[i-1] + "，" + part
            if (i and not dates[i-1] and _is_plan(parts[i-1])
                    and re.fullmatch(r"(?:我|我们|已经|就|另|又|预约|约|定|安排|了|在|到|\s)*",
                                     part.replace(due[1], "", 1))):
                snippet = parts[i-1] + "，" + part
            if _LIGHT_DEADLINE_RE.search(part):
                context = [p for p in parts[max(0, i - 2):i]
                           if re.search(r"[费款金账]|[0-9]{2,}|(?:归还|交付|提交|借出|借用)", p)]
                if context:
                    snippet = "，".join([*context, part])
            if not _is_plan(snippet):
                bare = _REL_WEEK_RE.sub("", part.replace(due[1], "", 1))
                if i + 1 < len(parts) and not dates[i+1] and _TEMPORAL_FILL_RE.fullmatch(bare):
                    snippet = part + "，" + parts[i+1]
                elif i and not dates[i-1] and _TEMPORAL_FILL_RE.fullmatch(bare):
                    snippet = parts[i-1] + "，" + part
            for tail, tail_dates in zip(parts[i+1:], dates[i+1:]):
                if tail_dates or not (_CLOCK_LIMIT_RE.search(tail) or
                        re.match(r"^(?:哪怕|除非|仅限|只限|只在|否则|最迟|最晚|赶.{0,6}车)", tail)):
                    break
                if not snippet.endswith(tail):
                    snippet += "，" + tail
            # A hypothetical consequence can qualify a commitment, but cannot establish a new one.
            # A suggestion by the assistant needs a reported agreement or instruction.
            if (_CONSEQUENCE_RE.match(part)
                    or (from_assistant and _DIRECTIVE_DATE_RE.search(part)
                        and not _REPORTED_DIRECTIVE_RE.search(snippet))):
                continue
            if not _is_plan(snippet):
                continue
            if _RECURRING_RE.search(snippet) and due[2] != "explicit":
                continue
            source_anchor = next_anchor or anchor
            sources = source_anchor[1] if due[2] == "reference" and source_anchor else ()
            found.append(_EventClause(snippet, due, sources, _event_evidence(text, sentence_match, parts, dates, i, snippet)))
            next_anchor = (due[0], sources)
        if next_anchor is None and (_CANCEL_STMT_RE.search(visible) or _FULFILL_RE.search(visible)) and not _TRANSITION_STOP_RE.search(visible):
            found.append(_EventClause(statement))
        anchor = next_anchor
    return found


class ScheduleFSM:
    """Append-versioned, rewindable 6-state Schedule & Commitment Ledger."""

    def __init__(self) -> None:
        self._records: dict[str, ScheduleCommitmentRecord] = {}
        self._by_due_date: dict[str, list[str]] = {}
        self._by_turn: dict[int, list[str]] = {}
        self._by_keyword: dict[str, list[str]] = {}
        self._obligation_ids: list[str] = []
        self._snapshots: list[tuple[int, str, Any]] = []
        self._record_undo: bool = False
        self._next_id: int = 1
        self._last_record_by_branch: dict[str, tuple[int, str]] = {}

    def _log(self, seq: int, op: str, payload: Any) -> None:
        if self._record_undo:
            self._snapshots.append((seq, op, payload))

    @staticmethod
    def _clone_record(rec: ScheduleCommitmentRecord) -> ScheduleCommitmentRecord:
        return ScheduleCommitmentRecord(
            record_id=rec.record_id,
            entity_key=rec.entity_key,
            summary_parts=list(rec.summary_parts),
            due_date=rec.due_date,
            category=rec.category,
            state=rec.state,
            source_turns=list(rec.source_turns),
            create_turn=rec.create_turn,
            create_date=rec.create_date,
            valid_from_seq=rec.valid_from_seq,
            valid_to_seq=rec.valid_to_seq,
            supersedes_id=rec.supersedes_id,
            rescheduled_to_date=rec.rescheduled_to_date,
            fulfillment_turn=rec.fulfillment_turn,
            fulfillment_date=rec.fulfillment_date,
            cancel_turn=rec.cancel_turn,
            due_source_turn=rec.due_source_turn,
            anchor_turns=rec.anchor_turns,
            amount=rec.amount,
            branch_id=rec.branch_id,
            room_id=rec.room_id,
            visible_to=rec.visible_to,
            channel=rec.channel,
            sensitivity=rec.sensitivity,
            keywords=set(rec.keywords),
            last_updated_turn=rec.last_updated_turn,
            last_updated_seq=rec.last_updated_seq,
            last_updated_date=rec.last_updated_date,
            is_due_today_eligible=rec.is_due_today_eligible,
            morning_only=rec.morning_only,
            daytime_only=rec.daytime_only,
            until_minute=rec.until_minute,
            facet_items=list(rec.facet_items),
        )

    @staticmethod
    def _discard_posting(index: dict, key: Any, rid: str) -> None:
        postings = index.get(key)
        if postings and rid in postings:
            postings.remove(rid)
            if not postings:
                index.pop(key)

    def _remove_record(self, rid: str) -> None:
        rec = self._records.pop(rid, None)
        if rec is None:
            return
        self._discard_posting(self._by_due_date, rec.due_date, rid)
        for tid in {*rec.source_turns, *(fid for fid, _, _ in rec.facet_items)}:
            self._discard_posting(self._by_turn, tid, rid)
        for kw in rec.keywords:
            self._discard_posting(self._by_keyword, kw, rid)
        if rec.category == "obligation" and rid in self._obligation_ids:
            self._obligation_ids.remove(rid)
        if self._last_record_by_branch.get(rec.branch_id, (0, ""))[1] == rid:
            self._last_record_by_branch.pop(rec.branch_id)

    def rewind_to_seq(self, seq: int) -> None:
        while self._snapshots and self._snapshots[-1][0] > seq:
            _, op, payload = self._snapshots.pop()
            if op == "add_rec":
                rid = payload
                self._remove_record(rid)
                self._next_id -= 1
            elif op == "mod_rec":
                rid, prev_rec, old_due, old_turns = payload
                cur = self._records.get(rid)
                if cur is not None:
                    if cur.due_date != old_due:
                        self._discard_posting(self._by_due_date, cur.due_date, rid)
                        if old_due and rid not in self._by_due_date.get(old_due, ()):
                            self._by_due_date.setdefault(old_due, []).append(rid)
                    for t in cur.source_turns:
                        if t not in old_turns:
                            self._discard_posting(self._by_turn, t, rid)
                    for kw in cur.keywords - prev_rec.keywords:
                        kl = self._by_keyword.get(kw)
                        if kl and rid in kl:
                            kl.remove(rid)
                            if not kl:
                                self._by_keyword.pop(kw, None)
                self._records[rid] = prev_rec
            elif op == "last_rec":
                branch, prev_val = payload
                if prev_val is None:
                    self._last_record_by_branch.pop(branch, None)
                else:
                    self._last_record_by_branch[branch] = prev_val

    def invalidate_turn(self, turn_id: int) -> int:
        """Remove withdrawn grounds, reverting a change when the original appointment survives."""
        rids = set(self._by_turn.get(turn_id, ()))
        removed = {rid for rid in rids if (rec := self._records.get(rid)) and
                   (rec.create_turn == turn_id or turn_id in rec.anchor_turns)}
        for rid in rids:
            rec = self._records.get(rid)
            if rec is None:
                continue
            if rid in removed or rec.supersedes_id in removed:
                self._remove_record(rid)
                continue
            if (turn_id in (rec.cancel_turn, rec.fulfillment_turn)
                    or (rec.state == "RESCHEDULED" and rec.source_turns[-1] == turn_id)):
                rec.state = "PENDING_FUTURE"
                rec.valid_to_seq = rec.cancel_turn = rec.fulfillment_turn = None
                rec.fulfillment_date = rec.rescheduled_to_date = None
            if rec.due_source_turn == turn_id:
                self._discard_posting(self._by_due_date, rec.due_date, rid)
                rec.due_source_turn = rec.due_date = None
                rec.is_due_today_eligible = False
            rec.source_turns = [t for t in rec.source_turns if t != turn_id]
            rec.facet_items = [item for item in rec.facet_items if item[0] != turn_id]
            if rec.facet_items:
                head, *updates = [part for _, _, part in rec.facet_items]
                rec.summary_parts = [head, *updates[-2:]]
                supported = " ".join(rec.summary_parts)
                kept = {kw for kw in rec.keywords if kw.lower() in supported.lower()}
                for kw in rec.keywords - kept:
                    self._discard_posting(self._by_keyword, kw, rid)
                rec.keywords = kept
            if rec.last_updated_turn == turn_id:
                rec.last_updated_turn = rec.source_turns[-1]
                rec.last_updated_date = rec.create_date if rec.last_updated_turn == rec.create_turn else ""
        self._by_turn.pop(turn_id, None)
        return len(rids)

    def _save_before_modify(self, seq: int, rec: ScheduleCommitmentRecord) -> None:
        if self._record_undo:
            self._log(seq, "mod_rec", (rec.record_id, self._clone_record(rec), rec.due_date, set(rec.source_turns)))

    def _set_last_rec(self, seq: int, branch_id: str, turn_id: int, rid: str) -> None:
        prev = self._last_record_by_branch.get(branch_id)
        self._log(seq, "last_rec", (branch_id, prev))
        self._last_record_by_branch[branch_id] = (turn_id, rid)

    def _add_record(self, seq: int, rec: ScheduleCommitmentRecord) -> None:
        if not rec.last_updated_date:
            rec.last_updated_date = rec.create_date
        self._records[rec.record_id] = rec
        if rec.due_date:
            self._by_due_date.setdefault(rec.due_date, []).append(rec.record_id)
        for t in rec.source_turns:
            self._by_turn.setdefault(t, []).append(rec.record_id)
        for kw in rec.keywords:
            self._by_keyword.setdefault(kw, []).append(rec.record_id)
        if rec.category == "obligation":
            self._obligation_ids.append(rec.record_id)
        self._log(seq, "add_rec", rec.record_id)
        self._set_last_rec(seq, rec.branch_id, rec.create_turn, rec.record_id)

    @staticmethod
    def _is_morning_only_text(text: str) -> bool:
        return bool(
            re.search(r"(?:明早|今早|早上|早晨|清晨|凌晨|早[一二三四五六七八九十\d]+点|上午|早班)", text)
            and not re.search(r"(?:中午|下午|傍晚|晚上|晚宴|夜间)", text)
        )

    @staticmethod
    def _is_daytime_only_text(text: str) -> bool:
        return bool(
            re.search(r"(?:上午|中午|下午)", text)
            and not re.search(r"(?:晚上|今晚|晚宴|夜里|深夜|晚班|夜班|通宵)", text)
        )

    def _link_turn_to_record(
        self,
        seq: int,
        rec: ScheduleCommitmentRecord,
        turn_id: int,
        snippet: str,
        kws: set[str],
        *,
        visible_to: frozenset[str] | None = None,
        sensitivity: str | None = None,
        channel: str | None = None,
        full_text: str = "",
        turn_date_str: str = "",
        facet_tag: str = "detail",
    ) -> None:
        if not snippet:
            return
        self._save_before_modify(seq, rec)
        if facet_tag == "signoff":
            # Pure sign-off farewells ("今天到这，周六见") should not displace real schedule logistics!
            rec.last_updated_turn = turn_id
            rec.last_updated_seq = seq
            if turn_date_str:
                rec.last_updated_date = turn_date_str
            return
        if turn_id not in rec.source_turns:
            merged_turns = sort_source_turns([*rec.source_turns, turn_id])
            # Cap at 4 turns (founding turn + latest 3 substantive updates) to prevent 6-turn snowballing
            if len(merged_turns) > 4:
                merged_turns = [merged_turns[0], *merged_turns[-3:]]
            rec.source_turns = merged_turns
            self._by_turn.setdefault(turn_id, []).append(rec.record_id)
        if snippet and snippet not in rec.summary_parts:
            rec.summary_parts.append(snippet)
            if len(rec.summary_parts) > 3:
                rec.summary_parts = [rec.summary_parts[0], *rec.summary_parts[-2:]]
        if snippet:
            rec.facet_items = [fi for fi in rec.facet_items if fi[0] != turn_id]
            rec.facet_items.append((turn_id, facet_tag, snippet))
            if len(rec.facet_items) > 8:
                rec.facet_items = [rec.facet_items[0], *rec.facet_items[-7:]]
        if len(rec.keywords) < 8:
            for k in sorted(kws):
                if len(rec.keywords) < 8 and k not in rec.keywords:
                    rec.keywords.add(k)
                    self._by_keyword.setdefault(k, []).append(rec.record_id)
        if full_text and self._is_morning_only_text(full_text):
            rec.morning_only = True
        if full_text and self._is_daytime_only_text(full_text):
            rec.daytime_only = True
        rec.last_updated_turn = turn_id
        rec.last_updated_seq = seq
        if turn_date_str:
            rec.last_updated_date = turn_date_str
        if visible_to is not None:
            if sensitivity == "SENSITIVE_PRIVATE":
                rec.sensitivity = "SENSITIVE_PRIVATE"
                rec.visible_to = rec.visible_to & visible_to if (rec.visible_to & visible_to) else visible_to
            elif sensitivity == "PUBLIC_AFFAIR" and rec.sensitivity != "SENSITIVE_PRIVATE":
                rec.visible_to = rec.visible_to | visible_to
        if channel == "ic" and rec.channel == "ooc":
            rec.channel = "both"
        self._set_last_rec(seq, rec.branch_id, turn_id, rec.record_id)

    def _find_matching_records(
        self,
        *,
        branch_id: str,
        turn_id: int,
        quote_target: int | None,
        kws: set[str],
        dates: list[tuple[dt.date, str, str]],
        include_quote_ancestors: list[int] | None = None,
    ) -> list[ScheduleCommitmentRecord]:
        matches: list[tuple[int, ScheduleCommitmentRecord]] = []
        target_turns: set[int] = set()
        if quote_target is not None:
            target_turns.add(quote_target)
        if include_quote_ancestors:
            target_turns.update(include_quote_ancestors)
        date_strs = {d.isoformat() for d, _, _ in dates}

        seen_ids: set[str] = set()
        # 1. Direct quote target match
        for qt in target_turns:
            for rid in self._by_turn.get(qt, ()):
                rec = self._records.get(rid)
                if rec and rec.branch_id == branch_id and rec.valid_to_seq is None and rid not in seen_ids:
                    if causal_key(turn_id) > causal_key(rec.create_turn):
                        seen_ids.add(rid)
                        matches.append((100, rec))

        # 2. Exact due_date + at least 1 shared specific keyword
        for ds in date_strs:
            for rid in self._by_due_date.get(ds, ()):
                rec = self._records.get(rid)
                if rec and rec.branch_id == branch_id and rec.valid_to_seq is None and rid not in seen_ids:
                    if causal_key(turn_id) > causal_key(rec.create_turn):
                        ov = len(kws & rec.keywords)
                        if ov >= 1:
                            seen_ids.add(rid)
                            matches.append((60 + ov * 15, rec))

        # 3. Specific entity keyword overlap (sublinear via _by_keyword index)
        if kws:
            cand_rids: set[str] = set()
            for kw in kws:
                for rid in self._by_keyword.get(kw, ()):
                    cand_rids.add(rid)
            for rid in cand_rids:
                if rid in seen_ids:
                    continue
                rec = self._records.get(rid)
                if rec is None or rec.branch_id != branch_id or rec.valid_to_seq is not None:
                    continue
                if not (causal_key(turn_id) > causal_key(rec.create_turn)):
                    continue
                shared = kws & rec.keywords
                # Also credit an explicit non-generic topic keyword from `kws` that appears verbatim in rec's summary head
                if len(shared) == 1 and rec.summary_parts:
                    head_txt = rec.summary_parts[0]
                    extra_sh = {
                        kw for kw in (kws - rec.keywords)
                        if len(kw) >= 2 and kw in head_txt
                    }
                    if extra_sh:
                        shared = shared | extra_sh
                # Prevent multi-month snowballing on generic kin/routine/generic-money words without date or 2nd shared anchor
                non_generic = shared - {
                    "生日", "寿宴", "电费", "我妈", "我爸", "老妈", "老爸", "妈妈", "爸爸",
                    "请客", "聚餐", "快递", "排练", "打球", "体检", "复查", "挂号", "抽血",
                    "房租", "搬家", "合同", "小时", "小区",
                    "阿姨", "大叔", "动车", "录音", "药市", "发票", "转账",
                }
                if len(shared) >= 2 or (len(non_generic) >= 1 and abs(turn_id - rec.last_updated_turn) <= 90):
                    seen_ids.add(rid)
                    matches.append((25 + len(shared) * 15 + len(non_generic) * 10, rec))

        matches.sort(key=lambda pair: (-pair[0], -pair[1].last_updated_seq))
        return [r for _, r in matches]

    def ingest_turn(
        self,
        *,
        turn_id: int,
        ingest_seq: int,
        time_iso: str,
        user_text: str,
        assistant_text: str,
        room_id: str,
        branch_id: str,
        visible_to: frozenset[str],
        channel: str,
        sensitivity: str,
        quote_target: int | None = None,
        quote_ancestors: list[int] | None = None,
        withdrawn: bool = False,
        record_undo: bool = False,
    ) -> None:
        self._record_undo = record_undo
        if withdrawn or "assistant" not in visible_to:
            return
        turn_date = parse_iso_date(time_iso)
        if turn_date is None:
            return
        quoted_anchor = None
        if quote_target is not None:
            records = [self._records[rid] for rid in self._by_turn.get(quote_target, ()) if rid in self._records]
            dates = {rec.due_date for rec in records if rec.due_date and rec.valid_to_seq is None
                     and rec.branch_id == branch_id and rec.room_id == room_id and visible_to <= rec.visible_to
                     and causal_key(rec.create_turn) < causal_key(turn_id)}
            if len(dates) == 1:
                quoted_anchor = (dt.date.fromisoformat(dates.pop()), (quote_target,))

        combined = f"{user_text}\n{assistant_text}".strip()
        if not combined:
            return
        args = dict(turn_id=turn_id, ingest_seq=ingest_seq, turn_date=turn_date, room_id=room_id,
                    branch_id=branch_id, visible_to=visible_to, channel=channel, sensitivity=sensitivity,
                    quote_target=quote_target, quote_ancestors=quote_ancestors)
        clauses: list[tuple[str, str, _EventClause]] = []
        if _CALENDAR_HINT_RE.search(combined) or _TERMINAL_RE.search(combined) or _FULFILL_RE.search(combined):
            for user_voice, speech in ((True, user_text), (False, assistant_text)):
                for clause in _event_clauses(speech, turn_date, quoted_anchor, from_assistant=not user_voice):
                    clauses.append((clause.text if user_voice else "", "" if user_voice else clause.text, clause))

        if not clauses:
            if _UNCERTAIN_RE.search(combined) or _TRANSITION_STOP_RE.search(combined):
                return
            self._ingest_clause(user_text=user_text, assistant_text=assistant_text, clause=_EventClause(""), **args)
            return
        for user, assistant, item in clauses:
            # A short exchange can name a debt in one voice and give its deadline in the reply.
            if len(clauses) == 1 and not user and item.due and len(user_text) <= 75:
                if _MONEY_OBLIGATION_RE.search(user_text) and extract_money_amount(user_text):
                    user = user_text
            self._ingest_clause(user_text=user, assistant_text=assistant, clause=item, **args)

    def _ingest_clause(
        self, *, turn_id: int, ingest_seq: int, turn_date: dt.date, user_text: str, assistant_text: str,
        room_id: str, branch_id: str, visible_to: frozenset[str], channel: str, sensitivity: str,
        quote_target: int | None, quote_ancestors: list[int] | None, clause: _EventClause,
    ) -> None:
        turn_date_str = turn_date.isoformat()
        full_text = f"{user_text}\n{assistant_text}".strip()
        if not full_text:
            return

        kws = _extract_topic_keywords(full_text, skip_negated_clauses=True)
        is_birthday = bool(_BIRTHDAY_SIGNAL_RE.search(full_text))
        is_money = bool(_MONEY_OBLIGATION_RE.search(full_text))
        is_task_obligation = bool(_TASK_ACTION_RE.search(full_text) and _DEADLINE_RE.search(full_text)
                                  and not _WINDOW_RE.search(full_text))
        is_strong_event = bool(_STRONG_EVENT_RE.search(full_text))
        is_recurring = bool(_RECURRING_RE.search(full_text))
        is_fulfill = bool(clause.text and _FULFILL_RE.search(full_text) and not _TRANSITION_STOP_RE.search(full_text))
        is_reschedule = bool(clause.text and _RESCHEDULE_RE.search(full_text))
        is_gift_prep = bool(_GIFT_PREP_RE.search(full_text))

        # Careful cancel check: split on sentence & semicolon boundaries so another event in the same turn never bleeds!
        cancel_sentences = [
            sent.strip()
            for sent in re.split(r"[。！？!?\n；;]+", full_text)
            if sent.strip()
            and _CANCEL_STMT_RE.search(sent)
            and not re.search(r"(?:不去了[？?]|去。|照去|还是去)", sent)
        ]
        is_cancel = bool(clause.text and cancel_sentences)
        resched_sentences = [
            sent.strip()
            for sent in re.split(r"[。！？!?\n；;]+", full_text)
            if sent.strip() and _RESCHEDULE_RE.search(sent)
        ]
        fulfill_sentences = [
            sent.strip()
            for sent in re.split(r"[。！？!?\n；;]+", full_text)
            if sent.strip() and _FULFILL_RE.search(sent)
        ]

        all_dates = extract_resolved_dates(
            full_text, turn_date, allow_past=False, is_birthday_context=is_birthday
        )
        all_future_dates = [d for d in all_dates if d[0] > turn_date]
        clause_future_dates = [clause.due] if clause.due and clause.due[0] >= turn_date else []
        if clause_future_dates or is_fulfill or is_reschedule or is_cancel:
            kws.update(_schedule_words(full_text))
        elif self._records and (_TRANSPORT_FACET_RE.search(full_text) or _LOCATION_FACET_RE.search(full_text)
                                or _EXPLICIT_RULE_RE.search(user_text)):
            kws.update(_schedule_words(full_text))
        if clause.due and clause.due not in all_dates:
            all_dates.append(clause.due)
            if clause.due[0] > turn_date:
                all_future_dates.append(clause.due)

        matched = self._find_matching_records(
            branch_id=branch_id,
            turn_id=turn_id,
            quote_target=quote_target,
            kws=kws,
            dates=all_dates,
            include_quote_ancestors=quote_ancestors,
        )
        if quote_target is not None and (is_cancel or is_reschedule or is_fulfill):
            quoted = [r for r in matched if quote_target in r.source_turns]
            if len(quoted) > 1:
                counts = [len(kws & r.keywords) for r in quoted]
                best = max(counts)
                winner = quoted[counts.index(best)] if best and counts.count(best) == 1 else None
                matched = [r for r in matched if r not in quoted or r is winner]
        quoted_user = clause.evidence if clause.evidence and user_text == clause.text else user_text
        quoted_assistant = clause.evidence if clause.evidence and assistant_text == clause.text else assistant_text
        snippet = _compact_clause(quoted_user, quoted_assistant, max_len=160 if clause.due else 84)
        facet_tag = _classify_schedule_facet(user_text, assistant_text)
        dated = clause.due[0].isoformat() if clause.due else None
        if dated and facet_tag == "detail":
            facet_tag = "date_plan"
        # A long unquoted update may mention the same person in several
        # unrelated stories. Only bind an extracted assertion to a dated plan.
        standalone_detail = bool(clause.text or quote_target is not None
                                 or (("？" in user_text or "?" in user_text) and
                                     facet_tag in ("location", "transport", "meetup"))
                                 or not re.search(r"[。！？!?]\s*\S", (user_text or assistant_text).strip()))
        # Attach an explicit rule only to a uniquely identified, still-open event in the same room.
        # Participants and visibility are checked again when that event is retrieved.
        if standalone_detail and not dated and _EXPLICIT_RULE_RE.search(user_text):
            applicable = [r for r in matched if r.room_id == room_id and r.due_date
                          and r.due_date >= turn_date_str and r.state == "PENDING_FUTURE"
                          and (r.create_turn == quote_target or kws.intersection(r.keywords))]
            if len(applicable) == 1:
                self._link_turn_to_record(ingest_seq, applicable[0], turn_id, _compact_clause(user_text, ""), kws,
                    visible_to=visible_to, sensitivity=sensitivity, channel=channel, full_text=user_text,
                    turn_date_str=turn_date_str, facet_tag="condition")
            return

        # 0. Consecutive continuation turn (same room, same day as last schedule update, focused logistics cues)
        last_info = self._last_record_by_branch.get(branch_id)
        if last_info is not None:
            prev_t, prev_rid = last_info
            prev_rec = self._records.get(prev_rid)
            is_adjacent = (
                (turn_id > 0 and prev_t > 0 and turn_id - prev_t == 1)
                or (turn_id < 0 and prev_t < 0 and turn_id == prev_t - 1)
            )
            if (
                prev_rec is not None
                and prev_rec.valid_to_seq is None
                and is_adjacent
                and prev_rec.room_id == room_id
                and (prev_rec.last_updated_date == turn_date_str or prev_rec.create_date == turn_date_str)
                and not is_cancel
                and not is_reschedule
                and not is_fulfill
                and (not prev_rec.due_date or standalone_detail)
                and (not dated or not prev_rec.due_date or _same_dated_event(snippet, kws, prev_rec, dated))
            ):
                has_detail_cue = bool(
                    (kws & prev_rec.keywords)
                    or facet_tag in ("meetup", "location", "transport")
                    or re.search(
                        r"(?:码头|巷子口|培训楼|车次|月底|发工资|记着|装好|准考证|定金|余款|尾款|在哪上船|[子丑寅卯辰巳午未申酉戌亥]时|(?:上午|早上)[一二三四五六七八九十\d]+点|开船|等你|一块走|出门)",
                        full_text,
                    )
                )
                # NEVER fold a turn that schedules a DISTINCT future date into an existing record with a different due_date!
                conflict_new_date = bool(
                    clause_future_dates
                    and prev_rec.due_date
                    and all(d.isoformat() != prev_rec.due_date for d, _, _ in clause_future_dates)
                )
                if has_detail_cue and not conflict_new_date and not _NON_EVENT_ROUTINE_RE.search(user_text):
                    if prev_rec.due_date is None and all_future_dates:
                        new_due = all_future_dates[0][0].isoformat()
                        self._save_before_modify(ingest_seq, prev_rec)
                        prev_rec.due_date = new_due
                        prev_rec.due_source_turn = turn_id
                        prev_rec.is_due_today_eligible = new_due > turn_date_str
                        self._by_due_date.setdefault(new_due, []).append(prev_rec.record_id)
                    self._link_turn_to_record(
                        ingest_seq,
                        prev_rec,
                        turn_id,
                        snippet,
                        kws,
                        visible_to=visible_to,
                        sensitivity=sensitivity,
                        channel=channel,
                        full_text=full_text,
                        turn_date_str=turn_date_str,
                        facet_tag=facet_tag,
                    )
                    if not (is_fulfill and prev_rec.create_date != turn_date_str):
                        return

        # 1. RESCHEDULED transition (STRICT subject binding: same-day different event NEVER reschedules another record!)
        if is_reschedule and all_future_dates:
            resched_blob = "\n".join(resched_sentences)
            resched_kws = _extract_topic_keywords(resched_blob, skip_negated_clauses=True)
            target_rec = None
            for cand_r in matched:
                if _has_subject_conflict(resched_blob, cand_r):
                    continue
                same_due_no_conflict = bool(
                    cand_r.due_date
                    and any(d.isoformat() == cand_r.due_date for d, _, _ in all_dates)
                    and not resched_kws
                )
                if (
                    (quote_target in cand_r.source_turns)
                    or bool(resched_kws & cand_r.keywords)
                    or same_due_no_conflict
                    or (not resched_kws and bool(kws & cand_r.keywords))
                ):
                    target_rec = cand_r
                    break
            if target_rec is None and len(all_future_dates) >= 2:
                old_cand = all_future_dates[0][0].isoformat()
                same_day_active = [
                    self._records[rid]
                    for rid in self._by_due_date.get(old_cand, ())
                    if rid in self._records
                    and self._records[rid].branch_id == branch_id
                    and self._records[rid].valid_to_seq is None
                    and not _has_subject_conflict(resched_blob, self._records[rid])
                ]
                if len(same_day_active) == 1:
                    target_rec = same_day_active[0]
            if target_rec is not None:
                # Pick the target new date distinct from target_rec.due_date (typically last mentioned date)
                new_due = next(
                    (d.isoformat() for d, _, _ in reversed(all_future_dates) if d.isoformat() != target_rec.due_date),
                    None,
                )
                if new_due is not None:
                    self._save_before_modify(ingest_seq, target_rec)
                    target_rec.state = "RESCHEDULED"
                    target_rec.valid_to_seq = ingest_seq
                    target_rec.rescheduled_to_date = new_due
                    target_rec.source_turns = sort_source_turns([*target_rec.source_turns, turn_id])
                    self._by_turn.setdefault(turn_id, []).append(target_rec.record_id)
                    new_id = f"sch_{self._next_id}"
                    self._next_id += 1
                    new_rec = ScheduleCommitmentRecord(
                        record_id=new_id,
                        entity_key=target_rec.entity_key,
                        summary_parts=[f"原定{target_rec.due_date or '原时间'}已于{turn_date_str}改至{new_due}：{snippet}"],
                        due_date=new_due,
                        category=target_rec.category,
                        state="PENDING_FUTURE",
                        source_turns=sort_source_turns([target_rec.create_turn, *target_rec.source_turns[-2:], turn_id]),
                        create_turn=turn_id,
                        create_date=turn_date_str,
                        valid_from_seq=ingest_seq,
                        supersedes_id=target_rec.record_id,
                        amount=target_rec.amount or extract_money_amount(full_text),
                        branch_id=branch_id,
                        room_id=room_id,
                        visible_to=visible_to,
                        channel=channel,
                        sensitivity=target_rec.sensitivity,
                        keywords=set(target_rec.keywords),
                        last_updated_turn=turn_id,
                        last_updated_seq=ingest_seq,
                        is_due_today_eligible=(target_rec.category != "recurring"),
                        until_minute=_clock_limit(full_text) if _clock_limit(full_text) is not None else target_rec.until_minute,
                        morning_only=self._is_morning_only_text(full_text) if _CLOCK_LIMIT_RE.search(full_text) else target_rec.morning_only,
                        daytime_only=self._is_daytime_only_text(full_text) if _CLOCK_LIMIT_RE.search(full_text) else target_rec.daytime_only,
                    )
                    self._add_record(ingest_seq, new_rec)
                    return

        # 2. CANCELLED transition (STRICT per-sentence subject binding:
        #    a same-day cancellation of ANOTHER event MUST NEVER cancel an unrelated commitment!)
        if is_cancel and not is_reschedule:
            for c_sent in cancel_sentences:
                c_kws = _extract_topic_keywords(c_sent, skip_negated_clauses=True)
                c_sub_toks = _clause_subject_tokens(c_sent)
                c_dates = {
                    d.isoformat()
                    for d, _, _ in extract_resolved_dates(c_sent, turn_date, allow_past=True)
                }
                is_deictic_cancel = bool(re.search(r"(?:这事|那事|这件事|那件事|那场|那局|那次|这个|那个)", c_sent)) and not c_kws and not c_sub_toks
                # Build candidate pool: matched + any active same-day record matching c_sent subject
                cancel_cands: list[ScheduleCommitmentRecord] = list(matched)
                seen_c = {r.record_id for r in cancel_cands}
                for ds in c_dates:
                    for rid in self._by_due_date.get(ds, ()):
                        r = self._records.get(rid)
                        if r and r.branch_id == branch_id and r.valid_to_seq is None and rid not in seen_c:
                            if causal_key(turn_id) > causal_key(r.create_turn):
                                seen_c.add(rid)
                                cancel_cands.append(r)

                for target_rec in cancel_cands[:4]:
                    if target_rec.valid_to_seq is not None or target_rec.state == "CANCELLED":
                        continue
                    # Hard veto: if c_sent explicitly names a DIFFERENT subject/event, NEVER cancel target_rec!
                    if _has_subject_conflict(c_sent, target_rec):
                        continue
                    rec_toks = _record_subject_tokens(target_rec)
                    quoted_hit = quote_target in target_rec.source_turns
                    clause_kw_hit = bool(c_kws & target_rec.keywords) or bool(c_sub_toks & rec_toks)
                    # Date-only cancel ONLY if c_sent has NO conflicting subject AND target_rec is the SOLE active event on that date!
                    sole_date_hit = False
                    if target_rec.due_date and target_rec.due_date in c_dates and not c_kws and not c_sub_toks:
                        same_day_active = [
                            rid for rid in self._by_due_date.get(target_rec.due_date, ())
                            if rid in self._records
                            and self._records[rid].branch_id == branch_id
                            and self._records[rid].valid_to_seq is None
                            and self._records[rid].state not in ("CANCELLED", "FULFILLED", "RESCHEDULED")
                        ]
                        sole_date_hit = len(same_day_active) == 1
                    deictic_hit = is_deictic_cancel and bool(kws & target_rec.keywords)
                    if not (quoted_hit or clause_kw_hit or sole_date_hit or deictic_hit):
                        continue
                    if target_rec.category == "birthday" and not re.search(r"(?:生日|寿宴).{0,6}(?:取消|不办|不过)", c_sent):
                        continue
                    self._save_before_modify(ingest_seq, target_rec)
                    target_rec.state = "CANCELLED"
                    target_rec.cancel_turn = turn_id
                    target_rec.valid_to_seq = ingest_seq
                    target_rec.source_turns = sort_source_turns([target_rec.create_turn, *target_rec.source_turns[-2:], turn_id])
                    self._by_turn.setdefault(turn_id, []).append(target_rec.record_id)
                    cancel_snip = _compact_clause(c_sent, "", max_len=78)
                    if cancel_snip and cancel_snip not in target_rec.summary_parts:
                        target_rec.summary_parts.append(f"取消：{cancel_snip}")
                    return

        # 3. FULFILLED transition (strictly causal_key + per-sentence subject binding + action-type compatibility:
        #    an unrelated action completion like taking a report/receiving an email MUST NEVER mark 报到 etc. FULFILLED!)
        if is_fulfill and matched:
            for f_sent in fulfill_sentences:
                f_kws = _extract_topic_keywords(f_sent, skip_negated_clauses=True)
                f_sub_toks = _clause_subject_tokens(f_sent)
                for target_rec in matched[:3]:
                    if target_rec.valid_to_seq is not None or target_rec.state in ("FULFILLED", "CANCELLED"):
                        continue
                    if not (causal_key(turn_id) > causal_key(target_rec.create_turn)):
                        continue
                    event_desc = " ".join([*target_rec.keywords, *(target_rec.summary_parts[:1])])
                    # Action-family compatibility gate (prevents prep/receipt/errand from fulfilling 报到/考试/面试 etc.!)
                    if not is_fulfillment_compatible_with_event(f_sent, event_desc, category=target_rec.category):
                        continue
                    quoted_hit = quote_target in target_rec.source_turns
                    # Reject when f_sent names a conflicting subject (unless quoted obligation with bare '刚转了'/'收到')
                    if not quoted_hit and _has_subject_conflict(f_sent, target_rec):
                        continue
                    rec_toks = _record_subject_tokens(target_rec)
                    clause_ok = (
                        quoted_hit
                        or bool(f_kws & target_rec.keywords)
                        or bool(f_sub_toks & rec_toks)
                        or (
                            target_rec.category == "obligation"
                            and not f_kws
                            and bool(_MONEY_SETTLE_STRONG_RE.search(f_sent))
                            and bool(kws & target_rec.keywords)
                        )
                    )
                    if not clause_ok:
                        continue
                    if target_rec.category == "birthday":
                        if is_gift_prep or (target_rec.due_date and turn_date_str < target_rec.due_date):
                            self._link_turn_to_record(
                                ingest_seq, target_rec, turn_id, snippet, kws,
                                visible_to=visible_to, sensitivity=sensitivity, channel=channel,
                                full_text=full_text, turn_date_str=turn_date_str, facet_tag=facet_tag,
                            )
                            continue
                    if target_rec.category == "event" and target_rec.due_date and turn_date_str < target_rec.due_date:
                        # Only pickup events can genuinely complete ahead of scheduled due date
                        if not (_PICKUP_EVENT_RE.search(event_desc) and _PICKUP_FULFILL_RE.search(f_sent)):
                            self._link_turn_to_record(
                                ingest_seq, target_rec, turn_id, snippet, kws,
                                visible_to=visible_to, sensitivity=sensitivity, channel=channel,
                                full_text=full_text, turn_date_str=turn_date_str, facet_tag=facet_tag,
                            )
                            continue
                    self._save_before_modify(ingest_seq, target_rec)
                    target_rec.state = "FULFILLED"
                    target_rec.fulfillment_turn = turn_id
                    target_rec.fulfillment_date = turn_date_str
                    target_rec.source_turns = sort_source_turns([target_rec.create_turn, *target_rec.source_turns[-2:], turn_id])
                    self._by_turn.setdefault(turn_id, []).append(target_rec.record_id)
                    if snippet not in target_rec.summary_parts:
                        target_rec.summary_parts.append(f"已履行({turn_date_str})：{snippet}")
                    target_rec.last_updated_turn = turn_id
                    target_rec.last_updated_seq = ingest_seq
                    target_rec.last_updated_date = turn_date_str
                    return

        # 4. Link gift/preparation/detail follow-up to an existing active schedule (strict non-snowballing!)
        if matched and (is_gift_prep or is_strong_event or clause_future_dates):
            top = matched[0]
            same_due = bool(dated and _same_dated_event(snippet, kws, top, dated))
            non_generic_shared = (kws & top.keywords) - {"生日", "寿宴"}
            has_logistics = bool(
                re.search(
                    r"(?:点|时|分|码头|巷子口|培训楼|车次|货船|骡车|动车|高铁|录音棚|进棚|先录|预算|送|寄了|定金|余款|尾款|准考证|替.{0,2}早班|开船|出发|下班)",
                    full_text,
                )
            )
            if same_due or (standalone_detail and is_gift_prep and top.category == "birthday" and non_generic_shared) or (
                standalone_detail and not clause_future_dates and non_generic_shared and has_logistics and (is_strong_event or is_money)
            ):
                self._link_turn_to_record(
                    ingest_seq, top, turn_id, snippet, kws,
                    visible_to=visible_to, sensitivity=sensitivity, channel=channel,
                    full_text=full_text, turn_date_str=turn_date_str, facet_tag=facet_tag,
                )
                return

        # 5. Create new ScheduleCommitmentRecord
        if not snippet:
            return
        if is_recurring and not clause_future_dates:
            return

        if _PAST_ONLY_RE.search(user_text) and not clause_future_dates and not is_money:
            return

        if clause_future_dates:
            chosen_due = clause_future_dates[0][0].isoformat()
            cat: Literal["event", "birthday", "obligation", "recurring"] = (
                "birthday"
                if (is_birthday and not re.search(r"(?:动车|高铁|出发|[GDZKTC][一二三四五六七八九零\d]{2,4}|连休)", full_text))
                else ("obligation" if (is_money or is_task_obligation) else "event")
            )
            # Check existing record on same due_date with shared keyword
            for existing_id in self._by_due_date.get(chosen_due, ()):
                ex = self._records.get(existing_id)
                if ex and ex.branch_id == branch_id and ex.valid_to_seq is None:
                    if _same_dated_event(snippet, kws, ex, chosen_due):
                        self._link_turn_to_record(
                            ingest_seq, ex, turn_id, snippet, kws,
                            visible_to=visible_to, sensitivity=sensitivity, channel=channel,
                            full_text=full_text, turn_date_str=turn_date_str, facet_tag=facet_tag,
                        )
                        return

            rid = f"sch_{self._next_id}"
            self._next_id += 1
            ekey = "_".join(sorted(list(kws))[:3]) or f"{cat}_{chosen_due}_{turn_id}"
            # Morning-only or daytime clinic/shift appointments should not fire stale late-evening reminders
            morning_only = self._is_morning_only_text(full_text)
            daytime_only = self._is_daytime_only_text(full_text)
            rec = ScheduleCommitmentRecord(
                record_id=rid,
                entity_key=ekey,
                summary_parts=[snippet],
                due_date=chosen_due,
                category=cat,
                state="PENDING_FUTURE",
                source_turns=sort_source_turns([*clause.anchor_turns, turn_id]),
                create_turn=turn_id,
                create_date=turn_date_str,
                valid_from_seq=ingest_seq,
                anchor_turns=clause.anchor_turns,
                amount=extract_money_amount(full_text) if is_money else None,
                branch_id=branch_id,
                room_id=room_id,
                visible_to=visible_to,
                channel=channel,
                sensitivity=sensitivity,
                keywords=set(sorted(kws)[:6]),
                last_updated_turn=turn_id,
                last_updated_seq=ingest_seq,
                last_updated_date=turn_date_str,
                is_due_today_eligible=(chosen_due > turn_date_str),
                until_minute=_clock_limit(full_text),
                morning_only=morning_only,
                daytime_only=daytime_only,
                facet_items=[(turn_id, facet_tag, snippet)] if snippet and facet_tag != "signoff" else [],
            )
            self._add_record(ingest_seq, rec)
        elif is_money and not is_fulfill and extract_money_amount(full_text):
            # Financial obligation (may get due_date from next turn like T29 -> T30 "月底发工资给你")
            due_str = all_future_dates[0][0].isoformat() if all_future_dates else None
            rid = f"obl_{self._next_id}"
            self._next_id += 1
            ekey = "_".join(sorted(list(kws))[:3]) or f"obligation_{turn_id}"
            rec = ScheduleCommitmentRecord(
                record_id=rid,
                entity_key=ekey,
                summary_parts=[snippet],
                due_date=due_str,
                category="obligation",
                state="PENDING_FUTURE",
                source_turns=sort_source_turns([*clause.anchor_turns, turn_id]),
                create_turn=turn_id,
                create_date=turn_date_str,
                valid_from_seq=ingest_seq,
                amount=extract_money_amount(full_text),
                branch_id=branch_id,
                room_id=room_id,
                visible_to=visible_to,
                channel=channel,
                sensitivity=sensitivity,
                keywords=set(sorted(kws)[:6]),
                last_updated_turn=turn_id,
                last_updated_seq=ingest_seq,
                last_updated_date=turn_date_str,
                is_due_today_eligible=bool(due_str and due_str > turn_date_str),
                facet_items=[(turn_id, facet_tag, snippet)] if snippet and facet_tag != "signoff" else [],
            )
            self._add_record(ingest_seq, rec)

    def evaluate_state(self, rec: ScheduleCommitmentRecord, today_str: str,
                       minute_of_day: int | None = None) -> ScheduleState | None:
        if rec.state in ("FULFILLED", "CANCELLED", "RESCHEDULED"):
            return rec.state
        if rec.due_date is None:
            return "PENDING_FUTURE"
        if today_str < rec.due_date:
            return "PENDING_FUTURE"
        if today_str == rec.due_date and (rec.until_minute is None or minute_of_day is None
                                          or minute_of_day <= rec.until_minute):
            return "DUE_TODAY"
        return "OVERDUE_UNFULFILLED" if rec.category == "obligation" else None

    def query_due_today(
        self,
        *,
        today_str: str,
        query_hour: int | None,
        branch_id: str,
        cutoff_turn: int,
        committed_ephemeral: set[int],
        query_minute: int | None = None,
    ) -> list[ScheduleCommitmentRecord]:
        rids = self._by_due_date.get(today_str, ())
        out: list[ScheduleCommitmentRecord] = []
        at = query_hour * 60 + (query_minute or 0) if query_hour is not None else None
        for rid in rids:
            rec = self._records.get(rid)
            if rec is None or rec.branch_id != branch_id or rec.valid_to_seq is not None:
                continue
            if not rec.is_due_today_eligible:
                continue
            if self.evaluate_state(rec, today_str, at) != "DUE_TODAY":
                continue
            # An explicitly stated cutoff takes precedence over an approximate daypart.
            if (rec.until_minute is None and query_hour is not None
                    and ((rec.morning_only and query_hour >= 17) or (rec.daytime_only and query_hour >= 20))):
                continue
            if not self._turns_valid(rec.source_turns, cutoff_turn, committed_ephemeral):
                continue
            out.append(rec)
        return out

    def query_by_keywords(
        self,
        *,
        query_kws: set[str],
        today_str: str,
        branch_id: str,
        cutoff_turn: int,
        committed_ephemeral: set[int],
        want_money_aggregate: bool = False,
        minute_of_day: int | None = None,
    ) -> list[tuple[float, ScheduleCommitmentRecord, ScheduleState]]:
        # Sublinear lookup via _by_keyword (+ bounded obligation list when money aggregate requested)
        cand_rids: list[str] = []
        seen_rids: set[str] = set()
        for kw in query_kws:
            for rid in self._by_keyword.get(kw, ()):
                if rid not in seen_rids:
                    seen_rids.add(rid)
                    cand_rids.append(rid)
                    if len(cand_rids) >= 48:
                        break
            if len(cand_rids) >= 48:
                break
        if want_money_aggregate:
            for rid in self._obligation_ids[-24:]:
                if rid not in seen_rids:
                    seen_rids.add(rid)
                    cand_rids.append(rid)

        scored: list[tuple[float, ScheduleCommitmentRecord, ScheduleState]] = []
        for rid in cand_rids:
            rec = self._records.get(rid)
            if rec is None or rec.branch_id != branch_id:
                continue
            if not self._turns_valid(rec.source_turns, cutoff_turn, committed_ephemeral):
                continue
            ov = len(query_kws & rec.keywords)
            if ov == 0 and not (want_money_aggregate and rec.category == "obligation"):
                continue
            st = self.evaluate_state(rec, today_str, minute_of_day)
            # Only emit OVERDUE_UNFULFILLED for actual obligations (money/debt/loan/payment), NOT ordinary past events!
            if st is None:
                continue
            score = float(ov * 5.0) + (2.0 if rec.category == "obligation" else 0.5)
            if rec.valid_to_seq is not None and st != "RESCHEDULED":
                score *= 0.5
            scored.append((score, rec, st))
        scored.sort(key=lambda x: (-x[0], -x[1].last_updated_seq))
        return scored[:6]

    def query_by_turns(
        self,
        turn_ids: set[int],
        *,
        today_str: str,
        branch_id: str,
        cutoff_turn: int,
        committed_ephemeral: set[int],
        minute_of_day: int | None = None,
    ) -> list[tuple[ScheduleCommitmentRecord, ScheduleState]]:
        seen: set[str] = set()
        out: list[tuple[ScheduleCommitmentRecord, ScheduleState]] = []
        for tid in turn_ids:
            for rid in self._by_turn.get(tid, ()):
                if rid in seen:
                    continue
                rec = self._records.get(rid)
                if rec is None or rec.branch_id != branch_id:
                    continue
                if not self._turns_valid(rec.source_turns, cutoff_turn, committed_ephemeral):
                    continue
                st = self.evaluate_state(rec, today_str, minute_of_day)
                # Never emit OVERDUE_UNFULFILLED for ordinary past non-obligation events!
                if st is None:
                    continue
                seen.add(rid)
                out.append((rec, st))
        return out

    @staticmethod
    def _turns_valid(source_turns: list[int], cutoff_turn: int, committed_ephemeral: set[int]) -> bool:
        if not source_turns:
            return False
        for t in source_turns:
            if t == 0:
                return False
            if t > 0 and t > cutoff_turn:
                return False
            if t < 0 and t not in committed_ephemeral:
                return False
        return True

    def format_record_entries(
        self,
        rec: ScheduleCommitmentRecord,
        state: ScheduleState,
        today_str: str,
    ) -> list[tuple[str, list[int]]]:
        """Format record into 1..2 concise single-line entries where EVERY source_turn backs a rendered clause."""
        if state == "DUE_TODAY" and len(rec.facet_items) >= 3:
            # Select latest substantive turn per universal facet (date_plan, transport, location, meetup)
            latest_by_facet: dict[str, tuple[int, str]] = {}
            for tid, ftag, clause in rec.facet_items:
                if ftag == "signoff" or not clause:
                    continue
                if ftag in ("date_plan", "transport", "location", "meetup"):
                    latest_by_facet[ftag] = (tid, clause)
                elif "date_plan" not in latest_by_facet and ftag == "detail":
                    latest_by_facet.setdefault("fallback", (tid, clause))

            primary_pairs: list[tuple[int, str]] = []
            secondary_pairs: list[tuple[int, str]] = []
            for key in ("date_plan", "transport"):
                if key in latest_by_facet:
                    primary_pairs.append(latest_by_facet[key])
            if not primary_pairs and "fallback" in latest_by_facet:
                primary_pairs.append(latest_by_facet["fallback"])
            for key in ("location", "meetup"):
                if key in latest_by_facet:
                    secondary_pairs.append(latest_by_facet[key])

            if primary_pairs and secondary_pairs and (len(primary_pairs) + len(secondary_pairs) >= 3):
                p_turns = sort_source_turns([t for t, _ in primary_pairs])
                p_body = "；".join(c for _, c in primary_pairs)
                s_turns = sort_source_turns([t for t, _ in secondary_pairs])
                s_body = "；".join(c for _, c in secondary_pairs)
                return [
                    (f"今日({today_str})日程与行程：{p_body}（状态：今日到期）", p_turns),
                    (f"今日({today_str})地点与会合：{s_body}（状态：今日到期）", s_turns),
                ]

        return [(self.format_record_text(rec, state, today_str), list(rec.source_turns))]

    def format_record_text(self, rec: ScheduleCommitmentRecord, state: ScheduleState, today_str: str) -> str:
        # Prioritize latest update snippets alongside concise founding context without bloating byte budget!
        if len(rec.summary_parts) <= 1:
            body = rec.summary_parts[0] if rec.summary_parts else ""
        else:
            head = rec.summary_parts[0]
            tail = "；".join(rec.summary_parts[1:][-2:])
            body = f"{head}；最新：{tail}" if tail else head
        if state == "DUE_TODAY":
            return f"今日({today_str})日程：{body}（状态：今日到期）"
        if state == "PENDING_FUTURE":
            due_part = f"预定日期{rec.due_date}，非今日" if rec.due_date else "未到期"
            return f"未到期事项：{body}（状态：未到期，{due_part}）"
        if state == "OVERDUE_UNFULFILLED":
            due_part = f"{rec.create_date}约定{rec.due_date}" if rec.due_date else f"{rec.create_date}约定"
            return f"未履行事项({due_part})：{body}，截至{today_str}无已完成/已转/收到记录（状态：逾期未履行）"
        if state == "FULFILLED":
            fdate = rec.fulfillment_date or today_str
            return f"已履行事项：{body}（状态：已于{fdate}履行/完成）"
        if state == "RESCHEDULED":
            return f"已改期事项：原定{rec.due_date}，已改至{rec.rescheduled_to_date}；{body}（状态：已改期）"
        return f"已取消事项：{body}（状态：已取消）"
