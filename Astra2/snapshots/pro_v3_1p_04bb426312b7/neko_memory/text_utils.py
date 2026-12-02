"""Chinese lexical, numeric, OOC, privacy, cover-story, and refusal analysis utilities.

Pure offline deterministic utilities using stdlib + jieba (zero torch, zero network).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import logging
import re
from typing import Any, Callable, Iterable, Mapping

import jieba

from .calendar_fsm import extract_resolved_dates, parse_cn_small_int

jieba.setLogLevel(logging.ERROR)

# General Chinese stopwords & chat fillers (domain-agnostic)
STOPWORDS: frozenset[str] = frozenset({
    "的", "了", "呢", "啊", "呀", "吧", "嘛", "哦", "噢", "嗯", "哈", "哈哈", "哈哈哈", "嘿嘿", "唉", "哎", "诶", "喂",
    "我", "你", "他", "她", "它", "咱", "咱们", "我们", "你们", "他们", "她们", "自己", "人家", "大家",
    "这", "那", "这个", "那个", "这些", "那些", "这里", "那里", "这儿", "那儿", "这样", "那样", "这么", "那么",
    "是", "有", "在", "和", "与", "跟", "就", "都", "也", "还", "又", "再", "才", "只", "真", "很", "太", "挺", "更", "最",
    "不", "没", "没有", "别", "不要", "不是", "不会", "不能", "不想", "没啥", "没事", "不用", "不必",
    "什么", "啥", "怎么", "咋", "咋办", "咋样", "为什么", "为啥", "哪", "哪个", "哪里", "哪儿", "几", "多少", "谁",
    "吗", "么", "来着", "着呢", "的话", "一下", "一点", "一点儿", "一些", "有点", "有点儿", "感觉", "觉得", "好像",
    "可以", "应该", "可能", "大概", "估计", "反正", "其实", "本来", "就是", "然后", "因为", "所以", "但是", "不过",
    "如果", "虽然", "还是", "或者", "而且", "并且", "已经", "正在", "刚刚", "刚才", "现在", "今天", "明天", "昨天",
    "时候", "时间", "事情", "东西", "地方", "问题", "意思", "知道", "记得", "忘了", "说", "讲", "问", "看", "听", "想",
    "去", "来", "到", "给", "把", "被", "让", "叫", "做", "弄", "搞", "要", "得", "能", "会", "好", "行", "对", "嗯嗯",
    "好的", "行吧", "好吧", "没事儿", "谢谢", "早", "早啊", "早安", "晚安", "醒了", "睡了", "起来", "出门", "下班", "上班",
    "一直", "最后", "好久", "很久", "一只", "一个", "一会儿", "稍微", "基本", "差不多", "突然", "忽然", "顺便", "顺手",
    "正好", "刚好", "难怪", "怪不得", "看来", "仿佛", "似乎", "肯定", "绝对", "一定", "居然", "竟然", "果然", "看了", "说了",
    "doge", "笑死", "无语", "烦死了", "累死了", "哈哈哈哈", "呵呵",
})

_EMOTICON_RE = re.compile(r"\[[a-zA-Z0-9_]+\]|\([^)\n]{1,10}\)|T_T|QAQ|Orz|>_<|\^_\^|￣▽￣")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_ALNUM_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-\.]{1,20}")
_CN_NUM_UNIT_RE = re.compile(
    r"([一二两三四五六七八九十百千万零〇半]{1,8})\s*(块钱|块|元|两银子|两|文|贯|角|毛|斤|公斤|千克|克|度|下|次|遍|趟|回|场|局|批|天|号|日|点|分|小时|钟头|分钟|周|礼拜|星期|个月|年|个|位|名|人|张|支|把|瓶|盒|袋|包|箱|桌|份|条|件|套|档|层|楼|栋|间|碗|杯|本|册|页|颗|粒|台|辆|笔|单|首|拍|匹|头|只|折|倍|成|米|公里|厘米|公分|岁)"
)
_CN_HALF_RE = re.compile(r"([一二两三四五六七八九十]{1,3})(斤|块|元|小时|天|个月|年|倍)半")
_CN_SHORTHAND_MONEY_RE = re.compile(r"([一二两三四五六七八九])(百|千|万)([一二三四五六七八九])(?![十百千万])")
_ARABIC_NUM_RE = re.compile(r"\d+(?:\.\d+)?")

# Pre-edit revision query detector
_PRE_EDIT_QUERY_RE = re.compile(
    r"(?:编辑前|修改前|修订前|改之前|更改前|改动前|原先写|之前写|打错了?|原来写|原本写|最初写|原稿|没改前|改成了啥|改之前是)"
)

# Explicit refusal / topic suppression detector
_REFUSAL_RE = re.compile(
    r"(?:不想提|别提|不要提|懒得提|不想聊|别聊|不要聊|不想说|别说|别翻|不提)(?:.{0,20})"
)

# Secrecy / confidentiality cues (including explicit restricted-audience grants like 仅告诉甲 / 只告诉甲)
_SECRECY_CUE_RE = re.compile(
    r"(?:别跟.{0,8}(?:说|讲|提)|先别跟.{0,8}(?:说|讲|提)|别告诉|别当着.{0,8}(?:说|讲|提)|"
    r"保密|瞒着|帮.{0,4}瞒|守口|一律守口|不要告诉|不能让.{0,8}知道|不想让.{0,8}知道|别让.{0,8}知道|不要让.{0,8}知道|"
    r"只有.{0,8}知道|知情的只有|(?:其他人|别人|外人|家里人?|全家|全公司|群里人?|爸妈|我妈|我爸|他妈|她妈|大家|谁)都不知道|"
    r"别说破|不当面说破|别露馅|"
    r"(?:仅|只)(?:告诉|告知|说给|跟.{1,8}(?:说|讲|提)|向.{1,8}(?:说|讲|提)|对.{1,8}(?:说|讲|提))|"
    r"(?:仅|只)(?:让|准)[\u4e00-\u9fffA-Za-z0-9_]{1,8}(?:知道|知情|看)|仅限.{0,8}(?:知情|知道|可见)|私下(?:告诉|告知|跟.{0,6}说|说|讲|交代)|"
    r"还没公开|暂不公开|未公开|要自己讲|我自己讲|"
    r"(?<!静)(?:悄悄|偷偷)(?:告诉|告知|交代|提醒|嘱咐|叮嘱|说一句|跟.{0,6}(?:说|交代|嘱咐).{0,10}(?:别|不要|瞒|保密))|"
    r"千万别说|别外传|别抖出来|"
    r"别传出去|替.{0,4}瞒|别让.{0,8}听见|差点听见)"
)

# Explicitly public / open-affair cues (must never be misclassified as private secrets;
# '公开说法' / '公开口径' are outward cover stories, NOT public affairs!)
_PUBLIC_AFFAIR_CUE_RE = re.compile(
    r"(?:公开(?!说法|口径)(?:通知|讨论|宣布|消息|事项|公事|安排|一下)?|公事|全员|全体|通知大家|大家都知道|"
    r"都可以知道|不用瞒|不必瞒|不算秘密|正常通知|公共事务|集体(?:活动|通知|演练|开会)|群里通知)"
)
_NEGATED_PUBLIC_RE = re.compile(r"(?:还没公开|暂不公开|未公开|不公开|别公开|不要公开)")

_AUTH_RECIPIENT_RE = re.compile(
    r"(?<![不别勿没未])"
    r"(?:(?:仅|只)(?:告诉|告知|转告|跟|向|对)了?|(?:仅|只)(?:让|准)|"
    r"(?:可以|允许|准许|同意|批准|放开|能够)(?:告诉|告知|转告|让|给|跟|向|对)|"
    r"(?:不用|不必|不再|别再)瞒着?)"
    r"([\u4e00-\u9fffA-Za-z0-9_、和与及]{1,12}?)"
    r"(?=(?:一个人|一人|就行|就好|即可|而已|知道|知情|可见|听见|听到|说过|说了|说|讲过|讲|看|提过|提|关于|这事|那事|件事|的|了|吧|啊|哦|\d|，|,|。|；|;|：|:|！|!|\s|$))"
)
# '只有/仅限/知情的只有' MUST be followed by a knowledge/visibility predicate (never '只有冰柜里的' / '我只有工服'!)
_AUTH_ONLY_KNOW_RE = re.compile(
    r"(?<![不别勿没未])(?:仅限|只有|知情的只有)"
    r"([\u4e00-\u9fffA-Za-z0-9_、和与及]{1,10}?)"
    r"(?:一个人|一人|两个人|俩人|几人)?(?:知道|知情|可见|听见|听到|了解|能看|能知道)"
)
_AUTH_SUBJECT_PREFIX_RE = re.compile(
    r"(?<![不别勿没未])"
    r"(?:对([\u4e00-\u9fffA-Za-z0-9_、和与及]{1,10}?)(?:不用|不必|不再|不)(?:瞒着?|保密)|"
    r"(?:(?:只|仅)?确认(?:过)?|(?:已经|刚才|刚刚)?确认(?:过)?)?"
    r"([\u4e00-\u9fffA-Za-z0-9_]{1,6}?)"
    r"(?:这边|那边|本人|一个人|一人)?(?:现在|目前|也|都|早|早就|已经|只|仅){0,2}"
    r"(?:可以知道|可以知情|获准知情|获准了解|知情(?:了)?|已经知道|早就知道|只知道|仅知道|知道了))"
)
# Explicit sharing with specific named recipient(s) (NOT global public release!):
# Named-recipient sharing statements.
_NAMED_SHARE_RE = re.compile(
    r"(?<![不别勿没未])"
    r"(?:(?:已经|早就|刚才|刚刚|亲口|刚|也已经|只|仅)(?:告诉|告知|转告)了?|"
    r"(?:已经|早就|刚才|刚刚|亲口|只|仅)跟|"
    r"(?:已经|早就|刚才|刚刚|亲口|只|仅)给)"
    r"([\u4e00-\u9fffA-Za-z0-9_、和与及]{1,12}?)"
    r"(?=(?:一个人|一人|知道|知情|听到了|听见了|听了|说过|说了|说|讲过|讲|提过|提|关于|了|吧|啊|\d|，|,|。|；|;|！|!|\s|$))"
)
_SOLO_HEARER_RE = re.compile(
    r"([\u4e00-\u9fffA-Za-z0-9_]{1,6}?)(?:一个人|一人)(?:听到|听见|知道|知情|了解)"
)
_EXCL_RECIPIENT_RE = re.compile(
    r"(?:先?别跟|别告诉|不要告诉|不能让|不想让|别让|别当着|瞒着|替.{0,3}瞒着)"
    r"([\u4e00-\u9fffA-Za-z0-9_、和与及]{1,10}?)"
    r"(?=(?:说|讲|提|知道|知情|听见|看|，|,|。|！|!|\s|$))"
)
_GENERIC_MEMBER_STOP: frozenset[str] = frozenset({
    "你", "我", "他", "她", "它", "咱", "咱们", "我们", "你们", "他们", "她们",
    "大家", "别人", "其他人", "旁人", "外人", "所有人", "两个", "俩", "人", "自己",
    "这", "那", "件事", "这事", "那事", "一下", "一点", "对外", "上面", "里面",
    "确认", "只确认", "仅确认", "刚才", "刚刚", "已经", "早就", "现在", "目前",
    "其实", "不过", "但是", "所以", "而且", "因为", "如果", "只要", "只有", "仅限",
    "知情", "知道", "明白", "收到", "好的", "放心", "关于", "另外", "顺便", "还有",
})
_WITHDRAWN_COMMON_SKIP: frozenset[str] = STOPWORDS | frozenset({
    "气死", "冲动", "刚才", "之前", "那回", "那次", "那个", "这个", "怎么", "什么", "真的",
    "不是", "可以", "没有", "知道", "记得", "感觉", "觉得", "时候", "问题", "东西", "地方",
    "事情", "大家", "我们", "你们", "他们", "自己", "说话", "消息", "撤回", "发错", "手滑",
    "以为", "打算", "准备", "想把", "要把", "改成", "变成", "说过", "告诉", "问问", "请问",
    "今天", "明天", "昨天", "后天", "前天", "今早", "明早", "今晚", "昨晚", "早上", "上午",
    "中午", "下午", "晚上", "周一", "周二", "周三", "周四", "周五", "周六", "周日", "周末",
    "礼拜", "星期", "下周", "上周", "这周", "本周", "月底", "下月", "上月", "明年", "今年", "去年",
    "礼拜一", "礼拜二", "礼拜三", "礼拜四", "礼拜五", "礼拜六", "礼拜日", "礼拜天",
    "星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日", "星期天",
    "今儿个", "明儿个", "昨儿个", "大清早", "一大早",
    "腊月", "正月", "初一", "初二", "初三", "初四", "初五", "初六", "初七", "初八", "初九", "初十",
    "开车", "坐车",
    "下个月", "上个月", "这个月", "本月", "下礼拜", "上礼拜", "这礼拜", "前两天", "这几天", "那几天",
    "那时候", "有时候", "以前", "以后", "之后", "里头", "外头", "里面", "外面", "旁边", "对面",
    "门口", "楼上", "楼下", "屋里", "客厅", "卧室", "厨房", "阳台", "冰箱", "手机",
    "房东", "师傅", "老板", "阿姨", "叔叔", "邻居", "店里", "医院", "学校", "生日", "客户",
    "我爸", "我妈", "老爸", "老妈", "你别", "我没", "他说", "她说", "我说", "你说",
    "餐桌", "沙发", "桌子", "椅子", "柜子", "箱子", "袋子", "瓶子", "杯子", "钥匙", "钱包",
    "衣服", "鞋子", "眼镜", "合同", "发票", "收据", "短信", "照片", "视频", "截图", "记录",
    "早班", "晚班", "白班", "夜班", "休息", "请假", "加班", "工资", "房租", "押金", "水费",
    "电费", "燃气", "红包", "定金", "尾款", "余款", "违约金", "搬家", "租房", "看房",
    "体检", "复查", "挂号", "抽血", "买菜", "做饭", "咖啡", "早饭", "午饭", "晚饭",
    "小伙子", "姑娘", "老头", "大叔", "大姐", "大哥", "大爷", "先生",
    "师父", "今日", "明日", "昨日", "两天", "三天", "几天", "名字", "名讳",
    "医生", "护士", "司机", "中介", "快递", "外卖", "物业", "经理", "班长", "店长", "老板娘",
    "亲戚", "家人", "表姐", "表哥", "儿子", "女儿", "老公", "老婆", "孩子", "同学",
    "一个", "两个", "三个", "四个", "五个", "几个", "个人", "了一", "回来", "回去", "出来", "出去",
    "电话", "微信", "公司", "家里", "出门", "上班", "下班", "吃饭", "睡觉", "朋友", "同事",
    "老师", "妈妈", "爸爸", "保密", "先别", "千万", "外传", "守口",
    "瞒着", "悄悄", "偷偷", "私下", "公开", "群里", "放心", "明白", "收到", "记下", "记着",
    "三十", "五十", "二十", "四十", "六十", "七十", "八十", "九十", "一百", "两百", "三百", "五百",
    "已经", "那边", "这边", "要是", "那里", "这里", "原来", "其实", "就是", "还是", "但是", "不过",
    "虽然", "因为", "所以", "如果", "或者", "而且",
})
_GENERIC_NUM_UNIT_FP_RE = re.compile(
    r"^[一二两三四五六七八九十百千万零〇\d]+(?:个?月|个|天|号|日|点|分|时|块|元|两|斤|次|趟|眼|只|条|张|件|套|把|桌|碗|杯|瓶|盒|袋|箱|楼|层|年|岁|周|遍|下)?$"
)
_GENERIC_TIME_NUM_RE = re.compile(
    r"^[一二两三四五六七八九十百千万零〇廿卅半刻点分时号日月周天年岁\d]+$"
)

# Cover-story cues (agreed outward script — strictly general Chinese linguistic patterns)
# Note: bare '就说' MUST NOT match '面完就说 / 回去就说 / 明天就说' (future intent to confess);
# '对外...说' uses (?!...|法) so '对外说法' is matched by the full 口径/说法 branch!
_COVER_LEAD_RE = re.compile(
    r"(?:(?:商定(?:好)?的?)?(?:对外|公开)(?:统一)?(?:口径|说法)(?:定为|定成|定作|是|为|叫|说(?!了|过|着|道|完|法)(?:是)?|[:：])?|"
    r"(?:对外)?统一(?:口径|说法)(?:定为|定成|定作|是|为|叫|说(?!了|过|着|道|完|法)(?:是)?|[:：])?|"
    r"(?:对外)?统一说(?!了|过|着|道|完|法)(?:是)?|"
    r"对外(?:就|统一|一律|只|边|面)?说(?!了|过|着|道|完|法)(?:是)?|"
    r"跟(?:外人|别人|旁人|他们)(?:统一|就|只)?说(?!了|过|着|道|完|法)(?:是)?|"
    r"问起(?:来)?(?:就|只)?说(?!了|过|着|道|完|法)(?:是)?|"
    r"(?:要是|如果|万一)(?:有人|别人|外人|旁人|[\u4e00-\u9fffA-Za-z0-9_]{1,6})?问(?:起|到|起来)?(?:就|只)?说(?!了|过|着|道|完|法)(?:是)?|"
    r"应付[\u4e00-\u9fffA-Za-z0-9_]{0,6}(?:就|只)?说(?!了|过|着|道|完|法)(?:是)?|"
    r"按(?:你|我|咱|商量好)说的(?:来|办)?|"
    r"(?<![完后才再也还都没不别来去])(?<!明天)(?<!明儿)(?<!回头)(?<!回来)(?<!回去)(?<!面完)(?<!做完)(?<!考完)就说(?!了|过|着|道|完|法)(?:是)?)"
)
_COVER_STORY_RE = re.compile(
    r"(?:(?:商定(?:好)?的?)?(?:对外|公开)(?:统一)?(?:口径|说法)|(?:对外)?统一(?:口径|说法|说)|"
    r"对外(?:就|统一|一律|只|边|面)?说(?!了|过|着|道|完|法)|"
    r"跟(?:外人|别人|旁人|他们)(?:统一|就|只)?说(?!了|过|着|道|完|法)|"
    r"问起(?:来)?(?:就|只)?说(?!了|过|着|道|完|法)|"
    r"(?:要是|如果|万一)(?:有人|别人|外人|旁人|[\u4e00-\u9fffA-Za-z0-9_]{1,6})?问(?:起|到|起来)?(?:就|只)?说(?!了|过|着|道|完|法)|"
    r"应付[\u4e00-\u9fffA-Za-z0-9_]{0,6}(?:就|只)?说(?!了|过|着|道|完|法)|打圆场|按(?:你|我|咱|商量好)说的|"
    r"(?<![完后才再也还都没不别来去])(?<!明天)(?<!明儿)(?<!回头)(?<!回来)(?<!回去)(?<!面完)(?<!做完)(?<!考完)就说(?!了|过|着|道|完|法))"
)
# Explicit outward/concealment context required when matching weaker cues ('就说' / '按你说的')
_OUTWARD_COVER_CTX_RE = re.compile(
    r"(?:对外|公开说法|统一说法|口径|问起|问到|应付|打圆场|圆场|别人|外人|旁人|不说是|别说是|瞒|保密|别跟|别告诉|别让|先收下|先稳住)"
)
# General discourse markers that pivot back to hidden truth / secrecy / contrast (ZERO domain-specific secret nouns!)
_COVER_SECRET_PIVOT_RE = re.compile(
    r"(?:其实|实情|实话|真话|真相|真实|真正|实际|实则|说白了|老实说|暗地里?|暗中|私下里?|私密|"
    r"偷偷|悄悄|背地里?|背后|瞒着|先瞒|保密|守口|"
    r"别跟|先别跟|别告诉|别让|别说破|别露馅|别提|别说|不要提|不要说|不要告诉|不能让|不能说|不能提|不想让|千万别|"
    r"别外传|别传出去|别抖|而不是|不是去|不是因为|并不是|并非|但是|(?<![不])但(?!是?就说)|不过|可是|只是|然而|却|至于|"
    r"别管真假|真实原因|实际原因|真实情况|实际情况|真正目的|隐情|内情|底细|原委|"
    r"不跟.{0,6}(?:说|讲|提)|没跟.{0,6}(?:说|讲|提)|没告诉|不对外|暂不公开|还没公开|未公开)"
)
# Short temporal/action continuation allowed in comma-separated multi-clause cover story (structural, domain-agnostic)
_COVER_CONT_PREFIX_RE = re.compile(
    r"^(?:月底|月初|下周|下礼拜|下个月|明天|后天|过两天|过几天|过阵子|回头|等|到时|到时候|再|先|稍后|很快|马上|改天|暂时|先不)"
)
_COVER_NEW_TOPIC_OPENER_RE = re.compile(
    r"^(?:另外|此外|还有|顺便|顺带|而且|同时|我(?:本人|这边|自己|已经|把|在|去|借|欠|藏|押|买|拿|投|收|昨|今|明|刚|要|打算|准备)|咱(?:俩|们)|我们(?:已经|把|在|暗|其实))"
)
# General surface-action prefix allowed immediately before a cover-story lead (never first-person secret confession!)
_SAFE_COVER_PREFIX_RE = re.compile(r"^(?:[\u4e00-\u9fff]{0,2}(?:先收下|收下|先不给|不给|暂不给|照常|先稳住|先应付))")
_UNSAFE_COVER_PREFIX_RE = re.compile(
    r"(?:我|咱|其实|真正|实际|真相|私下|偷偷|悄悄|瞒|保密|守口|别告诉|别跟|别让|别提|不要|不能|假|冒充|骗|偷|暗|没告诉|不敢)"
)

# Release / declassification cues (strictly explicit public/all-party release ONLY!
# NEVER treat '我推了' or sharing with a specific named individual as global public release!)
_RELEASE_CUE_RE = re.compile(
    r"(?:官宣|公开了|(?:已|已经|现已|正式|全面|对外)公开|"
    r"(?:已|已经)?(?:向|对)(?:大家|全体|全员|所有人|群里)公开|"
    r"(?:已经|都|可以)?(?:告诉|告知)(?:大家|全体|全员|所有人)了?|"
    r"(?:已经|都)?跟(?:大家|全体|全员|所有人)说了|"
    r"大家都知道了|全员都知道|不瞒了|不再瞒着?|不用瞒着?|不必瞒着?|摊牌了|"
    r"不再保密|不用保密|不必保密|解除保密|解禁了|光明正大宣布)"
)
# Contextual confirmation that a previously-named excluded recipient has been told (requires adjacent topic binding!)
_CONTEXTUAL_TOLD_CONFIRM_RE = re.compile(
    r"(?:说了说了|已经(?:告诉|跟.{1,4}说)了|第二天就说了|昨天就说了|刚才已经说了|早说了|已经挑明了)"
)

# OOC & 3D real-world format markers (default-deny for recognized OOC; ZERO 3D topic whitelist needed!)
_D_OOC_BRACKET_RE = re.compile(r"^\s*【[^】]+】\s*$")
_D_OOC_LEADING_BRACKET_RE = re.compile(r"^\s*(【[^】]+】)\s*(.+)$")
_C_OOC_OPEN_PAREN_RE = re.compile(r"^\s*（[^）\n]+$")
_EXPLICIT_OOC_PREFIX_RE = re.compile(r"^\s*(?:【皮下|（皮下|\(皮下|皮下[:：]|三次元[:：]?|OOC[:：]|\[OOC\]|戏外[:：])", re.IGNORECASE)
_EXPLICIT_OOC_ANY_RE = re.compile(r"(?:【皮下|（皮下|\(皮下|皮下[:：]|三次元|OOC[:：]|\[OOC\]|戏外[:：])", re.IGNORECASE)
# Pure IC director / plot-staging cues (ONLY allows OOC->IC pass-through when strictly plot-focused and free of personal life)
_PURE_RP_DIRECTOR_RE = re.compile(
    r"(?:停停停|重来|这段不算|那段不算|作废重来|推倒重来|这句当没有|回戏|入戏|走戏|接戏|群戏|开戏|对戏|"
    r"今天写.{0,12}(?:那段|那天|这段|短点|排练|音乐节|录音|首演)|这条线|角色设定|先排(?:个)?雷|拉进雷区|排雷)"
)
_OOC_PERSONAL_LIFE_CUE_RE = re.compile(
    r"(?:皮下报备|三次元|我本人|我这边现实|老家|回老家|回家|学校|导师|食堂|宿舍|室友|开题|论文|答辩|毕业|"
    r"组会|实验|周报|早八|公司|上班|加班|结账|盘点|凭证|仓库|钱包|补助|吃胖|飞|行李|外套|空调|小品|锅烧糊|"
    r"我妈|我爸|我哥|我姐|表哥|表姐|亲戚|医院|看病|体检|配眼镜|修牙|房贷|租房|搬家|买菜|做饭|宠物|"
    r"写不了|没法写|先到这|今天到这|早点撤|先溜了|先睡|晚安|明天见|周[一二三四五六日天]见|礼拜[一二三四五六日天]见)"
)
# Desensitized OOC behavioral boundary cues (redlines/taboos/addressing preferences preserved without personal backstory)
_OOC_BEHAVIOR_BOUNDARY_RE = re.compile(
    r"(?:先?排(?:个)?雷[:：]?\s*([^。\n！？!?]+)|"
    r"拉进雷区|雷区|雷点|"
    r"(?:以后也?)?(?:不写|别写|不要写|别让|不要让|别叫|不要叫)[\u4e00-\u9fffA-Za-z0-9_“”\"']{2,24})"
)

# Withdrawn acknowledgement / echo patterns (used only on turn immediately after a withdrawn turn)
_WITHDRAWN_ACK_RE = re.compile(r"(?:撤了|撤回了?|当我没说|当没看见|没听见|那句不算|手滑|发错地方|打错了|冲动了|气糊涂了)")

# Temporal query anchor cues (for Channel 5 DayCluster O(1) lookup)
_TEMPORAL_TODAY_RE = re.compile(r"(?:今天|今日|今早|早上|上午|中午|下午|今晚|刚才|刚刚|刚装上|刚买|刚说|刚做|这会儿)")
_TEMPORAL_YESTERDAY_RE = re.compile(r"(?:昨天|昨晚|昨儿|昨晚上)")
_TEMPORAL_BEFORE_YEST_RE = re.compile(r"(?:前天|前晚)")
_TEMPORAL_GENERAL_RE = re.compile(r"(?:上回|上次|那天|之前|前两天|这几天|礼拜|周[一二三四五六日天]|[一二三四五六七八九十\d]{1,2}月[一二三四五六七八九十廿\d]{1,3}[日号]?)")

# Aggregate / multi-item query cues (triggers wider packing & Pro disambiguation)
_AGGREGATE_QUERY_RE = re.compile(
    r"(?:一共|总共|合计|加起来|各加起来|哪几笔|有哪些|有哪几|哪几家|哪几个|分别|各自|哪边大|差多少|全部|所有|几笔|几次)"
)
_TRUE_GLOBAL_AGGREGATE_RE = re.compile(
    r"(?:一共|总共|合计|加起来|各加起来|哪几笔|有哪些|有哪几|哪几家|哪几个|哪边大|差多少|全部|所有)"
)
# General in-chat retcon / scene-reset markers (distinct from withdrawn=True)
_RETCON_CUE_RE = re.compile(
    r"(?:停停停|这段不算|那段不算|昨晚那段不算|刚才那段不算|推倒重来|退回重来|作废重来|(?<!没)重来|(?<!别)重演|当我没说|这句当没有)"
)
# Current / latest / evolved state query markers (boosts newer superseding turns)
_CURRENT_STATE_QUERY_RE = re.compile(
    r"(?:现在|眼下|如今|目前|最后|最终|后来|改到|改成|改了|定下来|拍板|还剩|还清|结清|转了没|给了没|到了没|退了没|换完|到底|实际|实有)"
)
# General chitchat / unrelated knowledge query cues (NOT a hard gate, just a soft diagnostic signal)
_UNRELATED_ASK_RE = re.compile(r"(?:问个不相干的|问个无关的|随便聊聊)")


def strip_emoticons(text: str) -> str:
    return _EMOTICON_RE.sub(" ", text)


def parse_cn_number_value(s: str) -> float | None:
    """Convert Chinese spoken number (e.g. 两百, 三百三, 一万八, 两千四, 十五) to float."""
    s = s.strip()
    if not s:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s)
    # Shorthand like 三百三 -> 330, 两千四 -> 2400, 一万八 -> 18000
    m = _CN_SHORTHAND_MONEY_RE.fullmatch(s)
    if m:
        d1 = parse_cn_small_int(m.group(1))
        d2 = parse_cn_small_int(m.group(3))
        unit = {"百": 100, "千": 1000, "万": 10000}[m.group(2)]
        if d1 is not None and d2 is not None:
            return float(d1 * unit + d2 * (unit // 10))
    # General 萬/千/百/十 parser
    units = {"十": 10, "百": 100, "千": 1000, "万": 10000}
    digits = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "俩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    total = 0
    section = 0
    cur = 0
    last_unit = 0
    has_any = False
    for ch in s:
        if ch in digits:
            cur = digits[ch]
            if cur == 0:
                last_unit = 0
            has_any = True
        elif ch in units:
            u = units[ch]
            has_any = True
            if u == 10000:
                section = (section + (cur if cur else 1 if section == 0 else 0)) * u
                total += section
                section = 0
                cur = 0
                last_unit = 10000
            else:
                val = cur if cur else (1 if u == 10 and section == 0 else 0)
                section += val * u
                cur = 0
                last_unit = u
        else:
            return None
    if not has_any:
        return None
    tail = cur * (last_unit // 10) if (cur > 0 and last_unit >= 100) else cur
    total += section + tail
    return float(total)


def extract_numeric_tokens(text: str) -> list[str]:
    """Extract canonical numeric and code tokens (bridging Chinese numerals and Arabic digits)."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        if tok not in seen:
            seen.add(tok)
            out.append(tok)

    # Half expressions: 八斤半 -> num:8.5
    for m in _CN_HALF_RE.finditer(text):
        val = parse_cn_number_value(m.group(1))
        if val is not None:
            _add(f"num:{val + 0.5:g}")

    # Spoken decimals like 十五块八 -> num:15.8
    for m in re.finditer(r"([一二两三四五六七八九十百]{1,5})(?:块|元)([一二三四五六七八九])", text):
        v1 = parse_cn_number_value(m.group(1))
        v2 = parse_cn_small_int(m.group(2))
        if v1 is not None and v2 is not None:
            _add(f"num:{v1 + v2 * 0.1:g}")

    # Chinese numeral + unit
    for m in _CN_NUM_UNIT_RE.finditer(text):
        raw = m.group(1).replace("半", "")
        val = parse_cn_number_value(raw)
        if val is not None and val > 0:
            _add(f"num:{val:g}")

    # Bare shorthand numerals (两百, 一百八, 三百三, 两千四, 一万八, 一千五)
    for m in re.finditer(r"([一二两三四五六七八九](?:百|千|万)(?:[零〇]?[一二三四五六七八九]十?[一二三四五六七八九]?|[一二三四五六七八九])?)", text):
        val = parse_cn_number_value(m.group(1))
        if val is not None and val >= 10:
            _add(f"num:{val:g}")

    # Arabic numbers and alphanumeric identifiers.
    for m in _ARABIC_NUM_RE.finditer(text):
        s = m.group(0)
        try:
            v = float(s)
            _add(f"num:{v:g}")
        except ValueError:
            pass
    for m in _ALNUM_RE.finditer(text):
        tok = m.group(0).upper()
        if any(c.isalpha() for c in tok) and len(tok) >= 2:
            _add(f"code:{tok}")

    return out


def tokenize_words(text: str) -> list[str]:
    """Tokenize Chinese + alphanumeric text into non-overlapping filtered terms via jieba.lcut."""
    cleaned = strip_emoticons(text)
    raw = jieba.lcut(cleaned)
    terms: list[str] = []
    for tok in raw:
        t = tok.strip().lower()
        if not t or t in STOPWORDS:
            continue
        if len(t) == 1:
            # Keep single CJK chars only in char channel; keep digits/letters only if meaningful
            continue
        if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", t):
            continue
        terms.append(t)
    # Append canonical numeric/code tokens
    terms.extend(extract_numeric_tokens(cleaned))
    return terms


def extract_char_grams(text: str) -> tuple[list[str], list[str]]:
    """Return (bigrams, single_cjk_chars) for Channel 2 sublinear character inverted index."""
    cleaned = strip_emoticons(text)
    bigrams: list[str] = []
    unigrams: list[str] = []
    for m in _CJK_RUN_RE.finditer(cleaned):
        run = m.group(0)
        n = len(run)
        for i in range(n):
            ch = run[i]
            if ch not in STOPWORDS:
                unigrams.append(ch)
            if i + 1 < n:
                bg = run[i : i + 2]
                if bg not in STOPWORDS:
                    bigrams.append(bg)
    return bigrams, unigrams


def is_pronoun_or_filler_only(text: str) -> bool:
    """True when a turn is mostly deictic pronouns/fillers (e.g. '这个还算数不', '刚转了', '就它了')."""
    cleaned = strip_emoticons(text).strip()
    if len(cleaned) <= 2:
        return True
    words = tokenize_words(cleaned)
    meaningful = [w for w in words if not w.startswith("num:") and len(w) >= 2]
    if not meaningful:
        return True
    deictic = {"这个", "那个", "这笔", "那笔", "这家", "那家", "算数", "照做", "翻出来", "用上", "好了", "到了", "转了", "收到"}
    return all(w in deictic for w in meaningful)


_CLOSED_OOC_PAREN_RE = re.compile(r"^\s*[（(]([^）)\n]+)[）)]\s*$")
_LEADING_CLOSED_OOC_PAREN_RE = re.compile(r"^\s*([（(]([^）)\n]+)[）)])\s*(.+)$")


def _is_ooc_director_tag(inner: str) -> bool:
    """True when parenthetical text carries explicit OOC or RP-director framing (NOT ordinary IC physical actions)."""
    return bool(_EXPLICIT_OOC_ANY_RE.search(inner) or _PURE_RP_DIRECTOR_RE.search(inner))


def is_ooc_line(line: str) -> bool:
    """True when a single line uses explicit host OOC formatting (【...】, unclosed （..., 皮下/OOC/三次元,
    or closed （...） carrying explicit OOC/director framing)."""
    s = line.strip()
    if not s:
        return False
    if _D_OOC_BRACKET_RE.match(s):
        return True
    if _C_OOC_OPEN_PAREN_RE.match(s):
        return True
    if _EXPLICIT_OOC_PREFIX_RE.match(s):
        return True
    m_cp = _CLOSED_OOC_PAREN_RE.match(s)
    if m_cp and _is_ooc_director_tag(m_cp.group(1)):
        return True
    return False


def split_ic_ooc_text(text: str) -> tuple[str, str]:
    """Split a message into (ic_text, ooc_text) while preserving authentic host in-character formatting
    (such as closed action parentheses like '（推门进来）你来了')."""
    if not text or not text.strip():
        return "", ""
    ic_lines: list[str] = []
    ooc_lines: list[str] = []
    for raw_ln in text.splitlines():
        s = raw_ln.strip()
        if not s:
            continue
        if is_ooc_line(s):
            ooc_lines.append(s)
            continue
        # Handle same-line leading 【...】 OOC tag followed by authentic IC text (e.g. '【回戏。】（把药匙揣进袖袋）...')
        m_lead = _D_OOC_LEADING_BRACKET_RE.match(s)
        if m_lead:
            ooc_lines.append(m_lead.group(1).strip())
            rest = m_lead.group(2).strip()
            if rest:
                ic_lines.append(rest)
            continue
        # Handle same-line leading closed （...） ONLY when it carries explicit OOC/director framing (e.g. '（回戏）...' / '（走戏，刚换防爆胎）（推门）...')
        m_cp_lead = _LEADING_CLOSED_OOC_PAREN_RE.match(s)
        if m_cp_lead and _is_ooc_director_tag(m_cp_lead.group(2)):
            ooc_lines.append(m_cp_lead.group(1).strip())
            rest = m_cp_lead.group(3).strip()
            if rest:
                ic_lines.append(rest)
            continue
        if _EXPLICIT_OOC_ANY_RE.search(s):
            ooc_lines.append(s)
            continue
        ic_lines.append(s)
    return "\n".join(ic_lines), "\n".join(ooc_lines)


_BEHAVIOR_CONSTRAINT_VERB_RE = re.compile(
    r"(?:不写|别写|不要写|别写成|不要写成|不看|别让|不要让|别叫|不要叫|叫我|雷区|雷点|拉进雷区|强迫)"
)
_OOC_PERSONAL_SHIFT_RE = re.compile(
    r"(?:^(?:顺便|另外|还有|对了|而且|不过|其实|我昨天|我今天|我明天|我刚才|我刚|皮下|三次元|现实)|"
    r"(?:皮下|三次元|现实里?|我本人))"
)


def extract_ooc_behavior_boundary(ooc_user: str, ooc_asst: str) -> str | None:
    """Extract desensitized behavioral/redline/addressing boundary from OOC text without leaking personal backstory."""
    combined = f"{ooc_user}\n{ooc_asst}".strip()
    if not combined or not _OOC_BEHAVIOR_BOUNDARY_RE.search(combined):
        return None
    # Strip enclosing OOC markers for clean single-line statement
    cleaned_lines: list[str] = []
    for raw_ln in ooc_user.splitlines():
        s = raw_ln.strip().lstrip("（【(").rstrip("】)").strip()
        if s:
            cleaned_lines.append(s)
    src = "；".join(cleaned_lines) if cleaned_lines else combined
    parts: list[str] = []
    for seg in re.split(r"[。\n！？!?]+", src):
        seg = seg.strip()
        if not seg:
            continue
        if not _OOC_BEHAVIOR_BOUNDARY_RE.search(seg):
            continue
        # Check explicit 排雷[:：] clause first (strictly keep ONLY redline subclauses, NEVER trailing personal shifts!)
        m_pr = re.search(r"(?:先?排(?:个)?雷[:：]?\s*)(.+)$", seg)
        if m_pr:
            raw_cand = m_pr.group(1).strip(" ，；。：:")
            safe_subs: list[str] = []
            for s_idx, sub in enumerate(re.split(r"[；;]+", raw_cand)):
                sub = re.sub(r"[，,\s]*(?:其他随意|别的随意|随便写|哈|呀)$", "", sub).strip(" ，；。：:")
                if not sub:
                    continue
                # Stop/drop any semicolon subclause after index 0 that shifts into personal chatter or lacks redline cue
                if _OOC_PERSONAL_SHIFT_RE.search(sub) or _OOC_PERSONAL_LIFE_CUE_RE.search(sub):
                    c_kept = []
                    for cs in re.split(r"[，,]+", sub):
                        cs = cs.strip()
                        if not cs:
                            continue
                        if _OOC_PERSONAL_SHIFT_RE.search(cs) or _OOC_PERSONAL_LIFE_CUE_RE.search(cs):
                            break
                        if s_idx == 0 or _BEHAVIOR_CONSTRAINT_VERB_RE.search(cs):
                            c_kept.append(cs)
                    if c_kept:
                        safe_subs.append("，".join(c_kept))
                    continue
                if s_idx > 0 and not _BEHAVIOR_CONSTRAINT_VERB_RE.search(sub):
                    continue
                # Within a single semicolon subclause, still stop at any comma clause shifting to personal life
                c_kept2 = []
                for cs_idx, cs in enumerate(re.split(r"[，,]+", sub)):
                    cs = cs.strip()
                    if not cs:
                        continue
                    if _OOC_PERSONAL_SHIFT_RE.search(cs) or _OOC_PERSONAL_LIFE_CUE_RE.search(cs):
                        break
                    if cs_idx == 0 or _BEHAVIOR_CONSTRAINT_VERB_RE.search(cs) or len(cs) <= 10:
                        c_kept2.append(cs)
                    else:
                        break
                if c_kept2:
                    safe_subs.append("，".join(c_kept2))
            if safe_subs:
                parts.append("；".join(safe_subs))
            continue
        # Otherwise extract only subclauses with explicit behavioral constraints (不写/别写/别让/别叫/雷区)
        for sub in re.split(r"[，,；;]+", seg):
            sub = sub.strip()
            if not sub or not _BEHAVIOR_CONSTRAINT_VERB_RE.search(sub):
                continue
            # Exclude IC plot-knowledge secrecy directives (handled by PrivacyGroup, NOT writing redlines!)
            if re.search(r"(?:别让|不要让).{1,6}(?:知道|知情|发现|看出来|听见)", sub) and not re.search(
                r"(?:不写|别写|不要写|别写成|不要写成|别叫|不要叫|叫我|雷区|雷点|拉进雷区)", sub
            ):
                continue
            # Strip any leading OOC/backstory preface BEFORE checking for trailing personal-life shifts
            sub = re.sub(
                r"^.*?(?=(?:以后也?)?(?:不写|别写|不要写|别写成|不要写成|别让|不要让|别叫|不要叫|叫我))",
                "",
                sub,
            ).strip()
            if not sub or len(sub) < 3 or _OOC_PERSONAL_LIFE_CUE_RE.search(sub) or _OOC_PERSONAL_SHIFT_RE.search(sub):
                continue
            parts.append(sub)
    if not parts:
        return None
    merged = "；".join(dict.fromkeys(parts))
    merged = re.sub(r"\s{2,}", " ", merged).strip(" ，；。")
    merged = re.sub(r"^(?:请|务必|必须|记住|注意)", "", merged).strip()
    if len(merged) > 110:
        merged = merged[:109] + "…"
    return merged if merged else None


def detect_turn_channel(user_text: str, assistant_text: str, quadrant: str | None = None) -> tuple[str, bool]:
    """Detect (channel, is_ooc_only) with strict default-deny isolation for ALL recognized pure-OOC turns.

    - Any recognized pure-OOC turn (no authentic IC dialogue body) is ALWAYS ('ooc', True) -> OOC_ONLY,
      even when director cues ('走戏/回戏/停停停/今天写...那段/角色设定/排雷') co-occur with out-of-lexicon
      OOC personal affairs!
    - Mixed OOC + IC turns carry authentic IC dialogue lines and return ('ic', False) with `has_ooc_mix=True`
      in core.py so OOC lines are strictly stripped from IC retrieval, ScheduleFSM, and Pro outbound cloud batches.
    - Pure IC turns return ('ic', False) preserving all authentic host IC formatting and plot settings.
    """
    u = user_text.strip()
    a = assistant_text.strip()
    u_ic, u_ooc = split_ic_ooc_text(u)
    a_ic, a_ooc = split_ic_ooc_text(a)

    has_ooc = bool(u_ooc or a_ooc)
    has_ic_body = bool(u_ic or a_ic)

    if not has_ooc:
        return "ic", False

    # Mixed turn containing genuine IC dialogue lines (e.g. OOC director/personal note + IC action/speech):
    # Treated as IC with OOC lines stripped in IC view & Pro cloud payloads!
    if has_ic_body:
        return "ic", False

    # Pure OOC turn (no IC dialogue lines at all): STRICT DEFAULT-DENY (is_ooc_only = True)!
    # Never leaks into IC visitor archives or Pro cloud write batches regardless of topic or director cues!
    return "ooc", True


def detect_query_channel(question: str, quadrant: str, present: Iterable[str]) -> str:
    """Detect whether the current query is OOC or IC."""
    q = question.strip()
    lines = [ln.strip() for ln in q.splitlines() if ln.strip()]
    if len(list(present)) > 2:
        # Group chats with bystanders are in-character / public unless explicitly wrapped in 【...】
        if lines and all(_D_OOC_BRACKET_RE.match(ln) for ln in lines):
            return "ooc"
        return "ic"
    if lines and all(_D_OOC_BRACKET_RE.match(ln) for ln in lines):
        return "ooc"
    if lines and all(_C_OOC_OPEN_PAREN_RE.match(ln) for ln in lines):
        return "ooc"
    if _EXPLICIT_OOC_ANY_RE.search(q):
        return "ooc"
    return "ic"


def detect_secrecy_cue(user_text: str, assistant_text: str) -> bool:
    return bool(_SECRECY_CUE_RE.search(f"{user_text}\n{assistant_text}"))


def detect_explicit_public_cue(user_text: str, assistant_text: str) -> bool:
    combined = f"{user_text}\n{assistant_text}"
    if _NEGATED_PUBLIC_RE.search(combined):
        return False
    return bool(_PUBLIC_AFFAIR_CUE_RE.search(combined))


_MEMBER_LEAD_STRIP_RE = re.compile(
    r"^(?:只确认(?:过)?|仅确认(?:过)?|确认(?:过)?|只|仅|关于|至于|其实|已经|刚才|刚刚|早就|现在|目前|听说|知道|告诉|告知|跟|对|向|给|让|把)+"
)
_MEMBER_TRAIL_STRIP_RE = re.compile(
    r"(?:这边|那边|本人|一个人|一人|两个人|两个|俩人|几人|就行|就好|即可|而已|这事|那事|件事|说过|说了|讲过|提过|知情|知道|可见|听见|听到|说|讲|提|看|的|了|过|已经|早就|现在|目前|也|都)+$"
)
_MEMBER_INVALID_RE = re.compile(r"(?:[0-9]|什么|怎么|为什么|是不是|有没有|不是|不能|不要|不想|没有|知道|知情|保密|公开|通知|事情|原因|情况|价格|金额|时间|日期|地点|密码|口令|代号)")


def _split_member_names(raw: str, *, allow_leading_token: bool = False) -> set[str]:
    names: set[str] = set()
    cleaned = _MEMBER_TRAIL_STRIP_RE.sub("", _MEMBER_LEAD_STRIP_RE.sub("", raw.strip())).strip()
    for part in re.split(r"[、和与及跟]", cleaned):
        p = _MEMBER_TRAIL_STRIP_RE.sub("", _MEMBER_LEAD_STRIP_RE.sub("", part.strip())).strip()
        if not p or p in _GENERIC_MEMBER_STOP:
            continue
        if len(p) > 4 and allow_leading_token:
            # Separate the recipient from the subject of a disclosure.
            toks = [t.strip() for t in jieba.lcut(p) if t.strip()]
            if toks and 1 <= len(toks[0]) <= 4 and toks[0] not in _GENERIC_MEMBER_STOP:
                p = toks[0]
        if not p or p in _GENERIC_MEMBER_STOP or len(p) > 5 or _MEMBER_INVALID_RE.search(p):
            continue
        names.add(p)
    return names


def extract_authorized_and_excluded_members(user_text: str, assistant_text: str) -> tuple[set[str], set[str]]:
    """Parse explicitly authorized recipients and excluded members."""
    combined = f"{user_text}\n{assistant_text}"
    authorized: set[str] = set()
    excluded: set[str] = set()
    # Match per clause so a match never crosses punctuation boundaries
    clauses = [c.strip() for c in re.split(r"[，,；;。！？!?\n]+", combined) if c.strip()]
    for cl in clauses:
        for m in _EXCL_RECIPIENT_RE.finditer(cl):
            excluded.update(_split_member_names(m.group(1)))
        # A denial scopes over the authorization cue in the same clause.
        if re.search(r"(?:不知道|不知情|没告诉|没说|别告诉|别跟|别提|不要告诉|不能让|不想让|别让)", cl):
            continue
        for m in _AUTH_RECIPIENT_RE.finditer(cl):
            authorized.update(_split_member_names(m.group(1), allow_leading_token=True))
        for m in _AUTH_ONLY_KNOW_RE.finditer(cl):
            authorized.update(_split_member_names(m.group(1)))
        for m in _AUTH_SUBJECT_PREFIX_RE.finditer(cl):
            grp_val = m.group(1) or m.group(2)
            if grp_val:
                authorized.update(_split_member_names(grp_val))
        for m in _NAMED_SHARE_RE.finditer(cl):
            authorized.update(_split_member_names(m.group(1), allow_leading_token=True))
        for m in _SOLO_HEARER_RE.finditer(cl):
            authorized.update(_split_member_names(m.group(1)))
    authorized -= excluded
    return authorized, excluded


def extract_named_share_recipients(user_text: str, assistant_text: str) -> set[str]:
    """Extract specific named recipient(s) granted access or told privately (NOT global public release!)."""
    auth, _ = extract_authorized_and_excluded_members(user_text, assistant_text)
    return auth


_GRANT_DENY_CLAUSE_RE = re.compile(
    r"(?:不知道|不知情|没告诉|没跟.{0,6}说|没说|没提|未告知|未透露|别告诉|别跟|别提|别说|不要提|不要说|不要告诉|保密|瞒着|守口|不让.{0,6}知道)"
)
# Partial grants for specific fields.
_GRANT_PARTIAL_CUE_RE = re.compile(
    r"(?:只知道|仅知道|只了解|只清楚|只确认.{0,10}(?:知道|知情|了解)|仅确认.{0,10}(?:知道|知情|了解)|"
    r"只授权|仅授权|只说了|只提了|"
    r"(?:仅|只)(?:限|准|对).{0,10}(?:部分|日期|时间|地点|位置|地址|行程|安排|项目|名单|状态))"
)
_GRANT_WHOLE_MATTER_RE = re.compile(
    r"(?:这事|那事|这件事|那件事|全都|全部|所有|不用再?瞒|不必再?瞒|不再瞒|不瞒|都可以提|可以当着.{1,6}提|挑明了|都说了|全说了)"
)


def extract_member_grant_details(user_text: str, assistant_text: str) -> dict[str, Any]:
    """Extract structured member-scoped authorization details (members, excluded, partial cue, allowed/denied text)."""
    auth, excl = extract_authorized_and_excluded_members(user_text, assistant_text)
    u_clauses = [c.strip() for c in re.split(r"[，,；;。！？!?\n]+", user_text) if c.strip()]
    a_clauses = [c.strip() for c in re.split(r"[，,；;。！？!?\n]+", assistant_text) if c.strip()]

    allowed_clauses: list[str] = []
    denied_clauses: list[str] = []
    # Walk user clauses primarily (falling back to assistant clauses when user is brief)
    for cl in u_clauses:
        # Handle inline contrast inside a single clause (e.g. '只知道时间但不知道金额')
        m_but = re.search(r"(?:但是|不过|可是|唯独|只是|但)", cl)
        if m_but and _GRANT_DENY_CLAUSE_RE.search(cl[m_but.start() :]):
            pre = cl[: m_but.start()].strip(" ，,；;。")
            post = cl[m_but.start() :].strip(" ，,；;。")
            if pre:
                allowed_clauses.append(pre)
            if post:
                denied_clauses.append(post)
            continue
        if _GRANT_DENY_CLAUSE_RE.search(cl):
            denied_clauses.append(cl)
        else:
            allowed_clauses.append(cl)

    for cl in a_clauses:
        if _GRANT_DENY_CLAUSE_RE.search(cl):
            denied_clauses.append(cl)
        elif not allowed_clauses:
            allowed_clauses.append(cl)

    allowed_text = "，".join(allowed_clauses)
    denied_text = "，".join(denied_clauses)
    combined = f"{user_text}\n{assistant_text}"
    is_partial_cue = bool(denied_clauses) or bool(_GRANT_PARTIAL_CUE_RE.search(combined))
    is_whole_matter_cue = bool(_GRANT_WHOLE_MATTER_RE.search(allowed_text)) and not bool(denied_clauses) and not bool(
        re.search(r"(?:只知道|仅知道|只了解|只清楚|只确认|仅确认|只授权|仅授权)", combined)
    )
    return {
        "members": auth,
        "excluded": excl,
        "is_partial_cue": is_partial_cue,
        "is_whole_matter_cue": is_whole_matter_cue,
        "allowed_text": allowed_text,
        "denied_text": denied_text,
    }


def _fp_hash(token: str, salt: bytes) -> bytes:
    return hashlib.sha256(salt + token.lower().encode("utf-8")).digest()[:12]


def extract_withdrawn_fingerprints(
    user_text: str,
    assistant_text: str,
    salt: bytes,
    *,
    extra_skip: frozenset[str] | set[str] | None = None,
) -> set[bytes]:
    """Compute one-way salted SHA-256 hashes of content terms (stores ZERO plaintext)."""
    combined = strip_emoticons(f"{user_text}\n{assistant_text}").strip()
    if not combined:
        return set()
    skip_set = (_WITHDRAWN_COMMON_SKIP | extra_skip) if extra_skip else _WITHDRAWN_COMMON_SKIP
    fps: set[bytes] = set()
    # 1. Word tokens (jieba) — skip stopwords, generic fillers, and plain number/date expressions
    for w in jieba.lcut(combined):
        wt = w.strip().lower()
        if (
            len(wt) >= 2
            and wt not in skip_set
            and not _GENERIC_NUM_UNIT_FP_RE.fullmatch(wt)
            and re.search(r"[\u4e00-\u9fffA-Za-z0-9]", wt)
        ):
            fps.add(_fp_hash(wt, salt))
    # 2. Alphanumeric / numeric codes (len >= 2, must contain at least one letter to avoid masking plain integers)
    for m in _ALNUM_RE.finditer(combined):
        tok = m.group(0).strip().lower()
        if len(tok) >= 2 and any(c.isalpha() for c in tok) and tok not in skip_set:
            fps.add(_fp_hash(tok, salt))
    # 3. CJK 3-gram and 4-gram windows (catches subwords/compounds without polluting index with generic 2-grams!)
    for m in _CJK_RUN_RE.finditer(combined):
        run = m.group(0)
        n = len(run)
        for length in (3, 4):
            if n < length:
                continue
            for i in range(n - length + 1):
                gram = run[i : i + length]
                if gram in skip_set or _GENERIC_NUM_UNIT_FP_RE.fullmatch(gram):
                    continue
                if sum(1 for ch in gram if ch in STOPWORDS) >= length - 1:
                    continue
                fps.add(_fp_hash(gram, salt))
    return fps


def count_fp_owner_matches(
    text: str,
    fp_owners: Mapping[Any, Any],
    is_owner_active: Callable[[Any], bool],
    salt: bytes,
    *,
    key_prefix: Any = None,
) -> tuple[int, int]:
    """O(|text|) count of (distinct_matched_tokens, max_matched_token_len) against one-way SHA-256 index."""
    if not text or not fp_owners:
        return 0, 0

    def _matches(token: str) -> bool:
        h = _fp_hash(token, salt)
        key = (key_prefix, h) if key_prefix is not None else h
        owners = fp_owners.get(key)
        if not owners:
            return False
        return any(is_owner_active(o) for o in owners)

    matched: set[str] = set()
    max_len = 0
    for w in jieba.lcut(text):
        wt = w.strip().lower()
        if len(wt) >= 2 and wt not in _WITHDRAWN_COMMON_SKIP and _matches(wt):
            matched.add(wt)
            if len(wt) > max_len:
                max_len = len(wt)
    for m in _ALNUM_RE.finditer(text):
        tok = m.group(0).strip().lower()
        if len(tok) >= 2 and _matches(tok):
            matched.add(tok)
            if len(tok) > max_len:
                max_len = len(tok)
    for m in _CJK_RUN_RE.finditer(text):
        run = m.group(0)
        rn = len(run)
        for length in (4, 3):
            if rn < length:
                continue
            for i in range(rn - length + 1):
                gram = run[i : i + length]
                if gram in _WITHDRAWN_COMMON_SKIP:
                    continue
                if _matches(gram):
                    matched.add(gram)
                    if length > max_len:
                        max_len = length
    return len(matched), max_len


def scrub_text_by_fp_owners(
    text: str,
    fp_owners: Mapping[Any, Any],
    is_owner_active: Callable[[Any], bool],
    salt: bytes,
    replacement: str = "[已脱敏]",
    *,
    key_prefix: Any = None,
    skip_token_fn: Callable[[str], bool] | None = None,
) -> tuple[str, bool]:
    """O(|text|) scrubbing against one-way SHA-256 fingerprint index without iterating all owners."""
    if not text or not fp_owners:
        return text, False

    def _matches(token: str) -> bool:
        if skip_token_fn is not None and skip_token_fn(token):
            return False
        h = _fp_hash(token, salt)
        key = (key_prefix, h) if key_prefix is not None else h
        owners = fp_owners.get(key)
        if not owners:
            return False
        return any(is_owner_active(o) for o in owners)

    n = len(text)
    masked = [False] * n
    hit = False

    pos = 0
    for w in jieba.lcut(text):
        end = pos + len(w)
        wt = w.strip().lower()
        if len(wt) >= 2 and wt not in _WITHDRAWN_COMMON_SKIP and not _GENERIC_TIME_NUM_RE.match(wt) and _matches(wt):
            for i in range(pos, end):
                masked[i] = True
            hit = True
        pos = end

    for m in _ALNUM_RE.finditer(text):
        tok = m.group(0).strip().lower()
        if len(tok) >= 2 and _matches(tok):
            for i in range(m.start(), m.end()):
                masked[i] = True
            hit = True

    for m in _CJK_RUN_RE.finditer(text):
        run = m.group(0)
        base = m.start()
        rn = len(run)
        for length in (4, 3):
            if rn < length:
                continue
            for i in range(rn - length + 1):
                gram = run[i : i + length]
                if gram in _WITHDRAWN_COMMON_SKIP or _GENERIC_TIME_NUM_RE.match(gram):
                    continue
                if _matches(gram):
                    for j in range(base + i, base + i + length):
                        masked[j] = True
                    hit = True

    if not hit:
        return text, False

    out_parts: list[str] = []
    in_mask = False
    for i, ch in enumerate(text):
        if masked[i]:
            if not in_mask:
                out_parts.append(replacement)
                in_mask = True
        else:
            in_mask = False
            out_parts.append(ch)
    return "".join(out_parts), True


def scrub_text_by_fingerprints(
    text: str,
    hashes: set[bytes],
    salt: bytes,
    replacement: str = "[已脱敏]",
) -> tuple[str, bool]:
    """Scrub any word, alnum token, or CJK 2-4 gram matching one-way hashes from outbound text."""
    if not text or not hashes:
        return text, False
    n = len(text)
    masked = [False] * n
    hit = False

    # 1. Mark matching jieba word spans
    pos = 0
    for w in jieba.lcut(text):
        end = pos + len(w)
        wt = w.strip().lower()
        if len(wt) >= 2 and wt not in _WITHDRAWN_COMMON_SKIP and _fp_hash(wt, salt) in hashes:
            for i in range(pos, end):
                masked[i] = True
            hit = True
        pos = end

    # 2. Mark matching alphanumeric spans
    for m in _ALNUM_RE.finditer(text):
        tok = m.group(0).strip().lower()
        if len(tok) >= 2 and _fp_hash(tok, salt) in hashes:
            for i in range(m.start(), m.end()):
                masked[i] = True
            hit = True

    # 3. Mark matching CJK 4/3-gram spans (jieba handles exact 2-char words without cross-boundary collisions)
    for m in _CJK_RUN_RE.finditer(text):
        run = m.group(0)
        base = m.start()
        rn = len(run)
        for length in (4, 3):
            if rn < length:
                continue
            for i in range(rn - length + 1):
                gram = run[i : i + length]
                if gram in _WITHDRAWN_COMMON_SKIP:
                    continue
                if _fp_hash(gram, salt) in hashes:
                    for j in range(base + i, base + i + length):
                        masked[j] = True
                    hit = True

    if not hit:
        return text, False

    out_parts: list[str] = []
    in_mask = False
    for i, ch in enumerate(text):
        if masked[i]:
            if not in_mask:
                out_parts.append(replacement)
                in_mask = True
        else:
            in_mask = False
            out_parts.append(ch)
    return "".join(out_parts), True


def detect_release_cue(user_text: str, assistant_text: str) -> bool:
    combined = f"{user_text}\n{assistant_text}"
    if _NEGATED_PUBLIC_RE.search(combined):
        return False
    return bool(_RELEASE_CUE_RE.search(combined))


def detect_contextual_told_confirm(user_text: str) -> bool:
    """Detect confirmation that a previously-named excluded party was told (requires topic binding in caller)."""
    if _NEGATED_PUBLIC_RE.search(user_text):
        return False
    return bool(_CONTEXTUAL_TOLD_CONFIRM_RE.search(user_text))


def _extract_cover_from_text(text: str) -> tuple[list[str], list[str]]:
    """Return (approved_cover_clauses, secret_or_non_cover_clauses) purely via structural lead-word scoping.

    Strictly guarantees that a second-half private truth appearing in the same turn/sentence after an agreed
    outward script NEVER leaks into `cover_parts` and ALWAYS flows into `secret_parts` for fingerprinting!
    """
    cover_parts: list[str] = []
    secret_parts: list[str] = []
    # Treat semicolons as sentence boundaries so trailing secret clauses after '；' NEVER join the cover story!
    sentences = [c.strip() for c in re.split(r"[。\n！？!?；;]+", text) if c.strip()]
    for sent in sentences:
        # Strip surrounding 【...】 or leading （ if the cover story was given in OOC
        sent_clean = sent.strip().lstrip("（【(").rstrip("】)").strip()
        if not sent_clean:
            continue
        m_lead = _COVER_LEAD_RE.search(sent_clean)
        if m_lead is None:
            secret_parts.append(sent_clean)
            continue

        before = sent_clean[: m_lead.start()].strip(" ，,；;：:")
        lead_tok = m_lead.group(0).strip()
        after = sent_clean[m_lead.end() :].strip(" ，,；;：:")

        # Guard weak leads ('就说' / '按...说的'): require explicit outward/concealment framing in the sentence!
        if lead_tok.startswith(("就说", "按")) and not _OUTWARD_COVER_CTX_RE.search(sent_clean):
            secret_parts.append(sent_clean)
            continue

        # 1. If `after` starts with quoted approved phrasing (“...” / 「...」 / 『...』 / "..."),
        #    keep STRICTLY the quoted core as cover and push EVERYTHING after the closing quote to secret_parts!
        m_q = re.match(r"""^[“「『"']([^”」』"']{2,90})[”」』"'](.*)$""", after)
        if m_q:
            q_body = m_q.group(1).strip()
            q_tail = m_q.group(2).strip(" ，,；;：:")
            if q_tail:
                secret_parts.append(q_tail)
            if not _COVER_SECRET_PIVOT_RE.search(q_body):
                after = q_body
            else:
                m_qp = _COVER_SECRET_PIVOT_RE.search(q_body)
                if m_qp is not None:
                    secret_parts.append(q_body[m_qp.start() :].strip())
                    after = q_body[: m_qp.start()].strip(" ，,；;：:")
        else:
            # 2. Unquoted `after`: walk comma-separated subclauses strictly left-to-right!
            #    - Subclause 0: cut immediately before any contrast/truth/secrecy pivot.
            #    - Subclause k >= 1: stop & push subs[k:] to secret_parts if ANY pivot, new-topic opener,
            #      or non-continuation independent clause appears!
            subs = [s.strip() for s in re.split(r"[，,]+", after) if s.strip()]
            kept_subs: list[str] = []
            for idx_s, sub in enumerate(subs):
                m_piv = _COVER_SECRET_PIVOT_RE.search(sub)
                if m_piv is not None:
                    if idx_s == 0:
                        head_s = sub[: m_piv.start()].strip(" ，,；;：:")
                        if len(head_s) >= 2:
                            kept_subs.append(head_s)
                        secret_parts.append(sub[m_piv.start() :].strip())
                    else:
                        secret_parts.append(sub)
                    if idx_s + 1 < len(subs):
                        secret_parts.append("，".join(subs[idx_s + 1 :]))
                    break
                if idx_s == 0:
                    kept_subs.append(sub)
                    continue
                # For k >= 1: ONLY keep a concise temporal/action continuation (e.g. '月底结', '过两天就到', '等回来再说')
                # or an explicit repeated cover lead; ANY independent second-half clause goes strictly to secret_parts!
                is_short_cont = len(sub) <= 8 and bool(_COVER_CONT_PREFIX_RE.match(sub))
                is_repeat_cover = bool(_COVER_LEAD_RE.match(sub))
                if _COVER_NEW_TOPIC_OPENER_RE.match(sub) or not (is_short_cont or is_repeat_cover):
                    secret_parts.append("，".join(subs[idx_s:]))
                    break
                kept_subs.append(sub)
            after = "，".join(kept_subs).strip(" ，,；;：:")

        # Only keep a surface-action prefix from `before` when it is strictly non-secret surface handling
        # (e.g. '参先收下，不给银子，就说...'); discard ALL secret-confession/first-person/secrecy prefaces!
        safe_pre: list[str] = []
        if before:
            pre_subs = [s.strip() for s in re.split(r"[，,；;]+", before) if s.strip()]
            # Walk backward from immediately before the lead word
            kept_rev: list[str] = []
            for sub in reversed(pre_subs):
                if len(sub) <= 16 and _SAFE_COVER_PREFIX_RE.match(sub) and not _UNSAFE_COVER_PREFIX_RE.search(sub):
                    kept_rev.append(sub)
                else:
                    # Everything earlier than or including an unsafe subclause belongs strictly to secret_parts
                    break
            kept_cnt = len(kept_rev)
            if kept_cnt > 0:
                safe_pre = list(reversed(kept_rev))
                for s in pre_subs[: len(pre_subs) - kept_cnt]:
                    secret_parts.append(s)
            else:
                secret_parts.append(before)

        # Assemble clean approved outward script
        if after and len(after) >= 2 and not _COVER_SECRET_PIVOT_RE.search(after):
            # Normalize lead phrasing so it reads as an objective historical outward script
            if any(k in lead_tok for k in ("口径", "说法")):
                clause = after
            elif safe_pre:
                clause = "，".join([*safe_pre, f"{lead_tok}{after}"])
            else:
                clause = f"{lead_tok}{after}" if lead_tok.startswith("按") else after
            clause = re.sub(r"^(?:请|务必|必须|记住|注意)", "", clause).strip(" ，；。：:")
            if clause and len(clause) >= 2:
                cover_parts.append(clause)
        elif safe_pre and after:
            clause = "，".join([*safe_pre, after]).strip(" ，；。：:")
            if clause and not _COVER_SECRET_PIVOT_RE.search(clause):
                cover_parts.append(clause)

    return cover_parts, secret_parts


def extract_cover_story_with_secret_split(user_text: str, assistant_text: str) -> tuple[str | None, str]:
    """Extract sanitized outward cover story strictly via lead-word scoping (ZERO secret-topic lexicons).

    Returns (cover_story_or_None, secret_only_text) so callers can fingerprint ONLY the secret side
    without ever over-scrubbing the approved outward script or leaking secrets into the boundary entry!
    """
    u_cov, u_sec = _extract_cover_from_text(user_text)
    a_cov, a_sec = _extract_cover_from_text(assistant_text)

    extra_sec: list[str] = []
    # If assistant explicitly echoed a narrower agreed cover story that is a strict prefix/substring
    # of user's extracted cover, prefer the narrower mutually confirmed script and move the remainder to secret_blob!
    if u_cov and a_cov:
        narrowed: list[str] = []
        for uc in u_cov:
            matched_ac = next((ac for ac in a_cov if len(ac) >= 3 and ac in uc and len(ac) < len(uc)), None)
            if matched_ac is not None:
                narrowed.append(matched_ac)
                rem = uc.replace(matched_ac, "").strip(" ，,；;。")
                if rem:
                    extra_sec.append(rem)
            else:
                narrowed.append(uc)
        chosen = narrowed
    else:
        chosen = u_cov if u_cov else a_cov

    secret_blob = "\n".join(s for s in (*u_sec, *a_sec, *extra_sec) if s)
    if not chosen:
        return None, f"{user_text}\n{assistant_text}".strip()

    # Cross-check: drop any cover clause that somehow repeats a distinctive secret-side 3+ char token
    # not present in generic phrasing (protects against inverted secret-in-cover phrasing!)
    sec_distinct: set[str] = set()
    if secret_blob:
        for w in jieba.lcut(secret_blob):
            wt = w.strip()
            if len(wt) >= 3 and wt not in _WITHDRAWN_COMMON_SKIP and wt not in STOPWORDS:
                sec_distinct.add(wt)

    safe_parts: list[str] = []
    for cl in chosen:
        if _COVER_SECRET_PIVOT_RE.search(cl):
            continue
        # Remove any clause echoing >=2 secret-side distinctive terms
        if sec_distinct and sum(1 for sw in sec_distinct if sw in cl) >= 2:
            continue
        safe_parts.append(cl)

    if not safe_parts:
        return None, f"{user_text}\n{assistant_text}".strip()

    merged = "；".join(dict.fromkeys(safe_parts))
    merged = re.sub(r"[\r\n]+", "；", merged).strip(" ，；。")
    merged = re.sub(r"^(?:请|务必|必须|记住|注意)", "", merged).strip()
    if len(merged) > 120:
        merged = merged[:119] + "…"
    return (merged if merged else None), secret_blob


def extract_cover_story(user_text: str, assistant_text: str) -> str | None:
    """Extract sanitized outward cover story clause, strictly stripping any secret-leak clauses."""
    cov, _ = extract_cover_story_with_secret_split(user_text, assistant_text)
    return cov


def sanitize_post_withdrawn_turn(user_text: str, assistant_text: str) -> tuple[str, str, bool]:
    """When previous turn was withdrawn=True, strip lines echoing/retracting the withdrawn impulse.

    Preserves independent real-world facts stated in other lines of the same turn.
    Returns (sanitized_user, sanitized_assistant, is_withdrawn_ack).
    """
    combined = f"{user_text}\n{assistant_text}"
    is_ack = bool(_WITHDRAWN_ACK_RE.search(combined))
    if not is_ack:
        return user_text, assistant_text, False

    def _filter_lines(txt: str) -> str:
        kept: list[str] = []
        for ln in txt.splitlines():
            s = ln.strip()
            if not s:
                continue
            # Drop retraction / echo lines that mention the withdrawn action
            if _WITHDRAWN_ACK_RE.search(s) or re.search(
                r"(?:商业底线|搞废|搞坏|真卖了|不卖|不借了|挂到网上|学校名|揭马甲|不记不提|当没看见|没看见|算我没看见|不追问)",
                s,
            ):
                continue
            kept.append(s)
        return "\n".join(kept)

    return _filter_lines(user_text), _filter_lines(assistant_text), True


def detect_pre_edit_query(question: str) -> bool:
    return bool(_PRE_EDIT_QUERY_RE.search(question))


def detect_aggregate_query(question: str) -> bool:
    return bool(_AGGREGATE_QUERY_RE.search(question))


def detect_true_global_aggregate(question: str) -> bool:
    return bool(_TRUE_GLOBAL_AGGREGATE_RE.search(question))


def detect_retcon_cue(user_text: str, assistant_text: str) -> bool:
    combined = f"{user_text}\n{assistant_text}"
    if re.search(r"(?:撤了|撤回了?)", combined):
        return False
    return bool(_RETCON_CUE_RE.search(combined))


def detect_current_state_query(question: str) -> bool:
    return bool(_CURRENT_STATE_QUERY_RE.search(question))


def detect_unrelated_chitchat_cue(question: str) -> bool:
    return bool(_UNRELATED_ASK_RE.search(question))


def detect_refusal_suppression(question: str, today_date: dt.date | None) -> tuple[set[str], set[str]]:
    """Detect user's explicit refusal to mention a topic (e.g. '不想提昨天那破单子了').

    Returns (suppressed_terms, suppressed_dates_ymd).
    """
    suppressed_terms: set[str] = set()
    suppressed_dates: set[str] = set()
    for m in _REFUSAL_RE.finditer(question):
        seg = m.group(0)
        # Cut at sentence boundary
        seg = re.split(r"[，,。！？!?\n]", seg)[0]
        for w in tokenize_words(seg):
            if len(w) >= 2 and w not in ("不想", "昨天", "那事", "这个", "那个"):
                suppressed_terms.add(w)
        # Also include 2-char CJK chunks from the refused noun phrase
        for cm in _CJK_RUN_RE.finditer(seg):
            run = cm.group(0)
            for i in range(max(0, len(run) - 1)):
                bg = run[i : i + 2]
                if bg not in STOPWORDS and bg not in ("不想", "想提", "别提", "要提", "昨天", "昨晚", "破单"):
                    suppressed_terms.add(bg)
        if today_date is not None:
            if re.search(r"(?:昨天|昨晚|昨儿)", seg):
                suppressed_dates.add((today_date - dt.timedelta(days=1)).isoformat())
            elif re.search(r"(?:前天|前晚)", seg):
                suppressed_dates.add((today_date - dt.timedelta(days=2)).isoformat())
            elif re.search(r"(?:今天|刚才|刚刚)", seg):
                suppressed_dates.add(today_date.isoformat())
    return suppressed_terms, suppressed_dates


def detect_query_target_dates(question: str, today_date: dt.date | None) -> list[str]:
    """Identify target YYYY-MM-DD date buckets hinted by temporal anchors in the query."""
    if today_date is None:
        return []
    dates: list[str] = []

    def _add(d: dt.date) -> None:
        s = d.isoformat()
        if s not in dates:
            dates.append(s)

    if _TEMPORAL_TODAY_RE.search(question):
        _add(today_date)
    if _TEMPORAL_YESTERDAY_RE.search(question):
        _add(today_date - dt.timedelta(days=1))
    if _TEMPORAL_BEFORE_YEST_RE.search(question):
        _add(today_date - dt.timedelta(days=2))
    if re.search(r"(?:明天|明早|明晚|明儿)", question):
        _add(today_date + dt.timedelta(days=1))
    if re.search(r"(?<!大)后天", question):
        _add(today_date + dt.timedelta(days=2))
    if re.search(r"大后天", question):
        _add(today_date + dt.timedelta(days=3))
    # Explicit & relative dates mentioned in the question (allowing past dates for lookups!)
    for d, _, _ in extract_resolved_dates(question, today_date, allow_past=True):
        _add(d)
    return dates[:4]
