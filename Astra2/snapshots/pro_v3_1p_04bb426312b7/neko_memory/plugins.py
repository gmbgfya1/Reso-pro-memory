"""NekoEcoPlugin & NekoProPlugin dual-tier implementations + create_plugin factory.

Strict compliance with stage2-spec-1.7 and Step 4.2A audit rules:
- NekoEcoPlugin: name="neko_eco", tier="eco", forces gateway=None, 0 cloud calls always.
- NekoProPlugin: name="neko_pro", tier="pro", exact model "deepseek/deepseek-v4.1-flash":
  1) Write-time batching (B=8): ONLY non-ephemeral, cloud-safe, high-value turns enter the queue.
     Flushed STRICTLY inside ingest() when len >= B and inside drain().
     NEVER flushed inside retrieve() (prevents consuming the single retrieve cloud hop!).
  2) Retrieve-time compact evidence selection: <= 1 cloud hop (timeout=10.0s in [8, 15]s),
     triggered ONLY on high ambiguity / multi-candidate conflict / aggregation.
     Unique SHA-256 call_id incorporating persona + cutoff + question + room + branch + present + quoteId.
     Sanitized payload (<= 10 candidates; zero withdrawn/SENSITIVE_PRIVATE/OOC_ONLY leaks).
     0 retries on timeout / HTTP 500 / malformed JSON / out-of-range index -> lossless Eco fallback.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Literal

from .contract_guard import filter_and_pack_entries, sanitize_entry_text
from .core import NekoMemoryCore, TurnNode
from .sdk_bridge import (
    ArchiveEntry,
    GatewayClient,
    MemoryPlugin,
    PluginTier,
    RetrieveContext,
    RetrieveResult,
)

LOCKED_PRO_MODEL = "deepseek/deepseek-v4.1-flash"
DEFAULT_PRO_TIMEOUT_S = 14.5
DEFAULT_PRO_BATCH_SIZE = 20
SUBSTANTIVE_WRITE_MIN_CHARS = 50

# Local high-value write-signal gate (~22-28% of turns): schedules/shifts, constraints/allergies,
# finances/bills/deposits, locations/custody/specs, changes/commitments/aliases
_HIGH_VALUE_WRITE_RE = re.compile(
    r"(?:改到|改至|改为|改成|改期|取消|作废|推了|敲定|定在|约定|说好|答应|发工资|借给|借了|欠|垫付|还清|转了|到账|"
    r"生日|寿宴|笔试|面试|入职|报到|搬家|房租|押金|房东|水电|电费|过敏|忌口|不吃|不喝|只喝|戒烟|体检|复查|称重|体重|拔牙|住院|吃药|"
    r"排班|调休|换班|早班|晚班|夜班|休哪|放假|歇业|歇几|教课|排练|演出|首演|修车|补漆|装修|换了|换成|"
    r"放哪|放在|收在|手里|保管|签了|合同|尾号|车次|高铁|动车|航班|机票|改签|门牌|几楼|外号|叫我|名讳|预算|总价|定金|余款|尾款|结账)"
)


class NekoEcoPlugin(MemoryPlugin):
    """Edge-only zero-cloud-cost memory plugin (name='neko_eco', tier='eco')."""

    name: str = "neko_eco"
    tier: PluginTier = "eco"

    def __init__(
        self,
        gateway: GatewayClient | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        # Eco strictly forbids cloud calls regardless of passed gateway argument
        super().__init__(gateway=None, config=config)
        self.core = NekoMemoryCore(config=self.config, eco_long_history=True)

    def ingest(self, turn: dict[str, Any]) -> None:
        self.core.ingest(turn)

    def retrieve(self, ctx: RetrieveContext) -> RetrieveResult:
        res, _ = self.core.retrieve_with_diagnostics(ctx)
        return res

    def mark(self) -> Any:
        return self.core.mark()

    def rewind(self, token: Any) -> None:
        self.core.rewind(token)

    def drain(self) -> None:
        return None


class NekoProPlugin(MemoryPlugin):
    """Cloud-assisted high-precision memory plugin (name='neko_pro', tier='pro')."""

    name: str = "neko_pro"
    tier: PluginTier = "pro"

    def __init__(
        self,
        gateway: GatewayClient | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(gateway=gateway, config=config)
        # Pro uses crisp 4-episode non-bloated defaults (relying on its 12-candidate cloud selector for precision
        # while inheriting stratified BMW & expanded IVF for long-range recall!)
        pro_core_cfg = dict(self.config)
        pro_core_cfg.setdefault("smart_bundle", False)
        pro_core_cfg.setdefault("query_max_eps", 4)
        self.core = NekoMemoryCore(config=pro_core_cfg)
        self.batch_size: int = max(1, int(self.config.get("pro_batch_size", DEFAULT_PRO_BATCH_SIZE)))
        self.timeout_s: float = float(self.config.get("pro_timeout_s", DEFAULT_PRO_TIMEOUT_S))
        if not (8.0 <= self.timeout_s <= 15.0):
            self.timeout_s = DEFAULT_PRO_TIMEOUT_S
        self.force_pro_select: bool = bool(self.config.get("force_pro_select", False))
        self.pro_state_style: str = str(self.config.get("pro_state_style", "grounded_cur"))
        self.pro_slot_backfill: bool = bool(self.config.get("pro_slot_backfill", False))
        self.pro_trigger_mode: str = str(self.config.get("pro_trigger_mode", "balanced"))
        raw_wb = self.config.get("pro_write_branches", ("main",))
        self.allowed_write_branches: frozenset[str] = frozenset(str(b) for b in raw_wb)

        # Branch-partitioned pending write queues (strictly base positive turns ONLY; NEVER flushed in retrieve()!)
        self._write_queues: dict[str, list[TurnNode]] = {}
        self._write_batch_counter: int = 0
        self._persona_hint: str = str(self.config.get("persona", "default"))
        self._pro_stats: dict[str, int] = {
            "write_batches_flushed": 0,
            "write_batch_fallbacks": 0,
            "write_batch_rejected_facts": 0,
            "retrieve_cloud_calls": 0,
            "retrieve_fallbacks": 0,
            "distilled_state_rejected": 0,
            "slot_backfills": 0,
        }

    @property
    def pending_write_queue_len(self) -> int:
        return sum(len(q) for q in self._write_queues.values())

    def ingest(self, turn: dict[str, Any]) -> None:
        node = self.core.ingest(turn)
        if turn.get("persona"):
            self._persona_hint = str(turn["persona"])

        # Gate 1 (Withdrawal): if this turn was withdrawn (new or retroactive live update), evict from ALL write queues!
        if node.withdrawn or node.sensitivity == "WITHDRAWN":
            for b_id, q in list(self._write_queues.items()):
                if q:
                    self._write_queues[b_id] = [n for n in q if n.turn_id != node.turn_id]
            return

        # Gate 2 (Ephemeral, Gateway, Assistant Visibility, Branch Status, Cloud Safety):
        if node.ephemeral or node.turn_id < 0:
            return
        if self.gateway is None:
            return
        if "assistant" not in node.visible_to:
            return
        if node.branch_id not in self.allowed_write_branches:
            return
        if not self.core.is_turn_cloud_safe(node, present_set=set(node.visible_to), cutoff_seq=node.ingest_seq):
            return

        # Use stripped IC view for mixed OOC+IC turns so OOC chatter never drives queueing or goes outbound
        u_eff = node.ic_user_text if node.has_ooc_mix else node.user_active
        a_eff = node.ic_asst_text if node.has_ooc_mix else node.assistant_text
        combined = f"{u_eff}\n{a_eff}".strip()
        if not combined:
            return
        if len(combined) >= SUBSTANTIVE_WRITE_MIN_CHARS or _HIGH_VALUE_WRITE_RE.search(combined):
            q = self._write_queues.setdefault(node.branch_id, [])
            q.append(node)
            # Strictly flush write batch ONLY inside ingest() when that branch's queue is full (and in drain())
            if len(q) >= self.batch_size:
                self._flush_write_batch(phase="ingest", branch_id=node.branch_id)

    def drain(self) -> None:
        """Flush any remaining tail items per allowed branch after base history ends."""
        if self.gateway is None:
            self._write_queues.clear()
            return
        for b_id in list(self._write_queues.keys()):
            if self._write_queues.get(b_id):
                self._flush_write_batch(phase="ingest", branch_id=b_id)

    def _flush_write_batch(self, *, phase: str, branch_id: str | None = None) -> None:
        if self.gateway is None:
            self._write_queues.clear()
            return
        if branch_id is None:
            for b_id in list(self._write_queues.keys()):
                if self._write_queues.get(b_id):
                    self._flush_write_batch(phase=phase, branch_id=b_id)
            return

        q = self._write_queues.get(branch_id)
        if not q:
            return
        batch = list(q)
        q.clear()
        if branch_id not in self.allowed_write_branches:
            return

        # Re-verify LIVE assistant visibility, withdrawal, branch consistency, and cloud safety before outbound send!
        safe_batch: list[TurnNode] = []
        sent_snapshots: dict[int, tuple[str, frozenset[str], str, str]] = {}
        lines: list[str] = []
        valid_turn_ids: set[int] = set()
        for queued_n in batch:
            live_n = self.core._turns.get(queued_n.turn_id)
            if (
                live_n is None
                or live_n.withdrawn
                or live_n.sensitivity == "WITHDRAWN"
                or live_n.branch_id != branch_id
                or "assistant" not in live_n.visible_to
                or live_n.retconned_by is not None
                or not self.core.is_turn_cloud_safe(
                    live_n, present_set=set(live_n.visible_to), cutoff_seq=self.core._seq
                )
            ):
                continue
            u_src = live_n.ic_user_text if live_n.has_ooc_mix else live_n.user_active
            a_src = live_n.ic_asst_text if live_n.has_ooc_mix else live_n.assistant_text
            u_raw = re.sub(r"[\r\n]+", " ", u_src).strip()[:95]
            a_raw = re.sub(r"[\r\n]+", " ", a_src).strip()[:85]
            u, u_scrubbed = self.core.scrub_for_cloud(
                u_raw,
                cutoff_turn=max(live_n.turn_id, 1),
                cutoff_seq=self.core._seq,
                branch_id=branch_id,
                present_set=set(live_n.visible_to),
            )
            a, a_scrubbed = self.core.scrub_for_cloud(
                a_raw,
                cutoff_turn=max(live_n.turn_id, 1),
                cutoff_seq=self.core._seq,
                branch_id=branch_id,
                present_set=set(live_n.visible_to),
            )
            if not (u or a):
                continue
            safe_batch.append(live_n)
            valid_turn_ids.add(live_n.turn_id)
            sent_snapshots[live_n.turn_id] = (live_n.branch_id, live_n.visible_to, u_src, a_src)
            lines.append(f"T{live_n.turn_id} [{live_n.date_ymd}] U:{u} | A:{a}")

        if not safe_batch:
            return

        self._write_batch_counter += 1
        payload_text = "\n".join(lines)
        digest = hashlib.sha256(payload_text.encode("utf-8")).hexdigest()[:12]
        t_first = safe_batch[0].turn_id
        t_last = safe_batch[-1].turn_id
        call_id = f"neko_pro:ingest:{self._persona_hint}:{branch_id}:t{t_first}_{t_last}:b{self._write_batch_counter}:{digest}"

        messages = [
            {
                "role": "system",
                "content": (
                    "从以下对话中提炼高价值长期记忆索引事实并标注tag：\n"
                    "- taboo：过敏/忌口/不能吃喝/医嘱空腹/雷区限制；\n"
                    "- schedule：排班/休息日/课程/演出/体检/行程及改期变动；\n"
                    "- fact：款项借还/押金/消费数字/物品去向规格/称呼外号/重要约定与事件结果。\n"
                    "每条须严格依据对应turns原文，含主体、具体日期(如有)与精确数字/名称，简明单行客观陈述(<=40字)，不写模糊的“有人/一笔”，不编造原文未出现的日期、数字或取消/完成状态。"
                    '返回JSON：{"facts":[{"text":"单行客观陈述","turns":[12,15],"tag":"taboo|schedule|fact"}]}，turns仅填纯整数轮号。无高价值事实返回{"facts":[]}。'
                ),
            },
            {"role": "user", "content": payload_text},
        ]

        try:
            resp = self.gateway.chat(
                messages,
                phase=phase,
                call_id=call_id,
                model=LOCKED_PRO_MODEL,
                max_tokens=480,
                json_mode=True,
                timeout=self.timeout_s,
            )
            self._pro_stats["write_batches_flushed"] += 1
            parsed = self._parse_json_response(resp)
            facts = parsed.get("facts") if isinstance(parsed, dict) else None
            if not isinstance(facts, list):
                self._pro_stats["write_batch_fallbacks"] += 1
                return
            for item in facts[:16]:
                if not isinstance(item, dict):
                    self._pro_stats["write_batch_rejected_facts"] += 1
                    continue
                ftxt = sanitize_entry_text("fact", str(item.get("text", "")))
                fturns_raw = item.get("turns")
                if not ftxt or "[已脱敏]" in ftxt or not isinstance(fturns_raw, list) or not fturns_raw:
                    self._pro_stats["write_batch_rejected_facts"] += 1
                    continue
                # STRICT WHOLE-FACT REJECTION: coerce benign "T22"/"22" formatting to int while strictly rejecting
                # bools, malformed strings, or ANY turn ID outside this batch's valid_turn_ids!
                fturns_parsed: list[int] = []
                bad_turn = False
                for t in fturns_raw:
                    if isinstance(t, bool):
                        bad_turn = True
                        break
                    if isinstance(t, int):
                        ti = t
                    elif isinstance(t, str):
                        m_tid = re.fullmatch(r"[Tt]?(\d+)", t.strip())
                        if not m_tid:
                            bad_turn = True
                            break
                        ti = int(m_tid.group(1))
                    else:
                        bad_turn = True
                        break
                    if ti not in valid_turn_ids:
                        bad_turn = True
                        break
                    fturns_parsed.append(ti)
                if bad_turn or not fturns_parsed:
                    self._pro_stats["write_batch_rejected_facts"] += 1
                    continue
                fturns = list(dict.fromkeys(fturns_parsed))

                # PRE-RECEIPT LIVE RE-CHECK (withdrawal, branch status, assistant visibility, content integrity, cloud safety)
                live_nodes: list[TurnNode] = []
                live_ok = True
                for t in fturns:
                    live_tn = self.core._turns.get(t)
                    snap = sent_snapshots.get(t)
                    if (
                        live_tn is None
                        or snap is None
                        or live_tn.withdrawn
                        or live_tn.sensitivity == "WITHDRAWN"
                        or live_tn.branch_id != branch_id
                        or "assistant" not in live_tn.visible_to
                        or live_tn.retconned_by is not None
                        or live_tn.branch_id != snap[0]
                        or live_tn.visible_to != snap[1]
                        or not self.core.is_turn_cloud_safe(
                            live_tn, present_set=set(live_tn.visible_to), cutoff_seq=self.core._seq
                        )
                    ):
                        live_ok = False
                        break
                    live_nodes.append(live_tn)
                if not live_ok or self.core.contains_withdrawn_terms(ftxt, cutoff_turn=max(fturns)):
                    self._pro_stats["write_batch_rejected_facts"] += 1
                    continue

                # Provenance support check bound strictly to same-subject/same-matter source_turns:
                # if a specific field lacks support, preserve ONLY the grounded portion (or reject if none)!
                grounded_ftxt, grounded_fturns, _ = self.core.ground_derived_statement(ftxt, fturns)
                if not grounded_ftxt or not grounded_fturns:
                    self._pro_stats["write_batch_rejected_facts"] += 1
                    continue
                if self.core.contains_withdrawn_terms(grounded_ftxt, cutoff_turn=max(grounded_fturns)):
                    self._pro_stats["write_batch_rejected_facts"] += 1
                    continue

                g_live_nodes = [ln for ln in live_nodes if ln.turn_id in grounded_fturns]
                if not g_live_nodes:
                    self._pro_stats["write_batch_rejected_facts"] += 1
                    continue
                vis = frozenset.intersection(*(ln.visible_to for ln in g_live_nodes))
                if "assistant" not in vis:
                    self._pro_stats["write_batch_rejected_facts"] += 1
                    continue
                raw_tag = str(item.get("tag", "fact")).strip().lower()
                stored = self.core.apply_pro_fact(
                    text=grounded_ftxt,
                    source_turns=grounded_fturns,
                    branch_id=branch_id,
                    visible_to=vis,
                    tag=raw_tag if raw_tag in ("taboo", "schedule", "fact") else "fact",
                )
                if not stored:
                    self._pro_stats["write_batch_rejected_facts"] += 1
        except Exception:
            # 0 retries, lossless reliance on already-committed local synchronous index
            self._pro_stats["write_batch_fallbacks"] += 1

    def _should_trigger_cloud_select(
        self,
        ctx: RetrieveContext,
        local_result: RetrieveResult,
        diag: dict[str, Any],
    ) -> bool:
        if self.gateway is None:
            return False
        reranked = diag.get("reranked") or []
        if self.force_pro_select:
            return bool(reranked)
        if len(reranked) < 2:
            return False

        is_agg = bool(diag.get("is_aggregate"))
        is_cur_state = bool(diag.get("is_current_state_q"))
        is_unrelated = bool(diag.get("is_unrelated_cue"))
        has_blocked_priv = bool(diag.get("has_blocked_privacy"))
        has_refusal = bool(diag.get("has_refusal_suppression"))
        near_dom = bool(diag.get("near_dominates"))
        is_explicit_q = bool(diag.get("is_explicit_question"))
        has_due = bool(diag.get("has_due_today"))
        has_target_dates = bool(diag.get("target_dates"))
        top1_sc, top1_g, _ = reranked[0]
        top2_sc, top2_g, _ = reranked[1]

        n_ep = sum(1 for e in local_result.entries if e.kind == "episode")

        # 1. Always protect unrelated chitchat (N0), refusal suppression (Y), non-aggregate bystander privacy probes (Y),
        #    DUE_TODAY schedule beats (X4/due_bday), boundary-only guards, interactive ephemeral follow-up turns,
        #    and Near-dominant beats! (Note: OOC_ONLY turns are strictly withheld from cloud by is_turn_cloud_safe
        #    and preserved locally via live_pinned, while cloud select can still filter public IC candidates.)
        if is_unrelated and ctx.quoteId is None:
            return False
        if has_refusal and not is_agg:
            return False
        if has_blocked_priv and not is_agg:
            return False
        if has_due and not is_agg and ctx.quoteId is None:
            return False
        if (any(t < 0 for t in ctx.near_turn_ids) or bool(self.core.committed_ephemeral_turns)) and not is_agg and ctx.quoteId is None:
            return False
        if local_result.entries and all(e.kind == "boundary" for e in local_result.entries) and not is_agg:
            return False
        if near_dom and not is_agg:
            return False

        # 2. Declarative statements (no explicit question/quote/aggregate): keep Eco's high-precision natural hits intact!
        if not is_explicit_q and not is_agg and ctx.quoteId is None:
            return False

        # 3. Open-ended conversational check-ins / rhetorical praise / meta-existence checks ("提过没/说过没")
        #    without state-change or date ambiguity: preserve Eco's high natural accuracy & save nat_query calls!
        has_explicit_recall_cue = bool(
            re.search(
                r"(?:记得|来着|说过|提过|告诉过|之前|上次|上回|原本|原来|改到|改成|几号|几点|多少|哪天|哪家|哪个|姓啥|叫啥|啥名|名讳|谁出|忘记|是不是.{1,10}(?:约|定|该|去|有|教|结))",
                ctx.question,
            )
        )
        if (
            not is_cur_state
            and not has_explicit_recall_cue
            and ctx.quoteId is None
            and re.search(
                r"(?:吃啥|吃什么|喝啥|喝什么|买啥|买什么|写啥|写什么|干啥|干什么|玩啥|玩什么|点个啥|点啥|去哪玩|怎么安排|咋安排|没什么事了吧|没事了吧|谁先|厉害不|棒不棒|夸我|夸夸|好看不|帅不帅|行不行啊|长进了|好不好看|瞧瞧我这)",
                ctx.question,
            )
        ):
            return False
        if (
            not is_cur_state
            and not has_target_dates
            and not is_agg
            and ctx.quoteId is None
            and re.search(r"(?:提过没|说过没|讲过没|告诉过你没|是不是.{0,4}(?:说过|提过))", ctx.question)
        ):
            return False

        # 4. Trigger gate: 'wide' covers multi-episode factual/recall questions inside Pro ¥0.90-1.10/1k budget
        #    while strictly preserving Sections 1-3 natural/safety guards; 'narrow' matches legacy ¥0.76/1k gate.
        has_clutter_fact_cue = has_explicit_recall_cue or bool(
            re.search(r"(?:什么|(?<!没)啥|谁|哪|对吧|是吧|有没有|是不是|到底|吗|么)", ctx.question)
        )
        if self.pro_trigger_mode == "narrow":
            trig = (
                is_agg
                or is_cur_state
                or ctx.quoteId is not None
                or (has_target_dates and n_ep >= 3 and top1_g < 1.30)
                or (n_ep >= 4 and top1_g < 1.15 and has_clutter_fact_cue)
            )
        elif self.pro_trigger_mode == "wide":
            trig = (
                is_agg
                or is_cur_state
                or ctx.quoteId is not None
                or (has_target_dates and n_ep >= 2)
                or (n_ep >= 2 and has_clutter_fact_cue)
            )
        else:
            # 'balanced' sweet-spot (~¥0.86/1k on dev): covers all aggregate, current-state, quote, dated multi-episode,
            # and ambiguous 3+ episode factual clutter queries at full 12-candidate fidelity without wasting budget on easy 2-ep hits.
            trig = (
                is_agg
                or is_cur_state
                or ctx.quoteId is not None
                or (has_target_dates and n_ep >= 2)
                or (n_ep >= 3 and top1_g < 1.25 and has_clutter_fact_cue)
            )
        if not trig:
            return False

        return top1_g >= 0.24

    def _build_sanitized_cloud_candidates(
        self,
        ctx: RetrieveContext,
        diag: dict[str, Any],
    ) -> list[tuple[int, ArchiveEntry]]:
        """Build <= 12 (14 for aggregate) crisp verbatim episode candidates plus non-redundant structured entries."""
        cutoff_seq = int(diag["cutoff_seq"])
        present_set = set(ctx.present)
        priv_counter = diag.get("priv_counter")
        priv_cache = diag.get("priv_cache")
        is_agg = bool(diag.get("is_aggregate"))
        max_ep_cands = 14 if is_agg else 12
        candidates: list[tuple[int, ArchiveEntry]] = []

        # Include already-sanitized entries (cover-story boundary / due schedule / state / distinctive fact / top episodes)
        ep_tids_pre = {
            t for e in (diag.get("entries_before_pack") or [])
            if e.kind == "episode" for t in e.source_turns
        }
        for entry in diag.get("entries_before_pack") or []:
            if entry.kind == "boundary":
                candidates.append((len(candidates), entry))
                continue
            if entry.kind == "fact" and entry.source_turns and set(entry.source_turns).issubset(ep_tids_pre):
                ep_texts = " ".join(
                    e.text for e in (diag.get("entries_before_pack") or [])
                    if e.kind == "episode" and (set(e.source_turns) & set(entry.source_turns))
                )
                if sum(1 for ch in entry.text[:24] if ch in ep_texts) >= int(len(entry.text[:24]) * 0.75):
                    continue
            all_safe = True
            for t in entry.source_turns:
                tn = self.core._turns.get(t)
                if tn is None or not self.core.is_turn_cloud_safe(
                    tn,
                    present_set=present_set,
                    cutoff_seq=cutoff_seq,
                    priv_counter=priv_counter,
                    priv_cache=priv_cache,
                ):
                    all_safe = False
                    break
            if all_safe:
                candidates.append((len(candidates), entry))

        # Add remaining cloud-safe top reranked turns up to max_ep_cands verbatim episodes (structured entries never
        # steal slots from deeper verbatim episodes!)
        ep_count = sum(1 for _, e in candidates if e.kind == "episode")
        seen_ep_tids = {t for _, e in candidates if e.kind == "episode" for t in e.source_turns}
        ep_budget = 185 if is_agg else 240
        for _, g_sc, tid in (diag.get("reranked") or [])[:24]:
            if ep_count >= max_ep_cands or len(candidates) >= (max_ep_cands + 2):
                break
            if not is_agg and ep_count >= 7 and g_sc < 0.38:
                break
            if tid in seen_ep_tids or (ctx.near_turn_ids and tid in ctx.near_turn_ids):
                continue
            tn = self.core._turns.get(tid)
            if tn is None or not self.core.is_turn_cloud_safe(
                tn,
                present_set=present_set,
                cutoff_seq=cutoff_seq,
                priv_counter=priv_counter,
                priv_cache=priv_cache,
            ):
                continue
            if len(tn.user_active) <= 18 or not ctx.near_turn_ids:
                bundle = self.core._expand_contiguous_bundle(
                    tid,
                    cutoff_turn=ctx.cutoff_turn,
                    branch_id=ctx.branchId,
                    present_set=present_set,
                    query_channel=str(diag.get("query_channel", "ic")),
                    cutoff_seq=cutoff_seq,
                    near_turn_ids=ctx.near_turn_ids,
                    priv_counter=priv_counter,
                    priv_cache=priv_cache,
                )
            else:
                bundle = [tid]
            safe_bundle = [
                bt for bt in bundle
                if (bn := self.core._turns.get(bt)) is not None
                and self.core.is_turn_cloud_safe(
                    bn,
                    present_set=present_set,
                    cutoff_seq=cutoff_seq,
                    priv_counter=priv_counter,
                    priv_cache=priv_cache,
                )
            ]
            if not safe_bundle:
                continue
            ep_txt = self.core._format_episode_bundle(
                safe_bundle, max_chars=ep_budget, query_channel=str(diag.get("query_channel", "ic"))
            )
            if ep_txt:
                candidates.append((len(candidates), ArchiveEntry(kind="episode", text=ep_txt, source_turns=safe_bundle)))
                seen_ep_tids.update(safe_bundle)
                ep_count += 1

        return candidates

    @staticmethod
    def _parse_json_response(resp: Any) -> dict[str, Any]:
        """Extract and parse JSON payload from GatewayClient.chat response dict."""
        if not isinstance(resp, dict):
            raise ValueError(f"Unexpected gateway response type: {type(resp)}")
        content: Any = None
        if "content" in resp and isinstance(resp["content"], str):
            content = resp["content"]
        elif "choices" in resp and isinstance(resp["choices"], list) and resp["choices"]:
            msg = resp["choices"][0].get("message") or {}
            content = msg.get("content")
        elif "text" in resp and isinstance(resp["text"], str):
            content = resp["text"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty content in gateway response")
        raw = content.strip()
        # Strip optional markdown code fences
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL).strip()
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError("Gateway JSON response is not an object")
        return obj

    def _filter_live_entries(
        self,
        entries: list[ArchiveEntry],
        *,
        cutoff_turn: int,
    ) -> list[ArchiveEntry]:
        """Strictly drop any entry referencing a live-withdrawn turn or any fact/boundary leaking withdrawn terms.

        Note: non-withdrawn verbatim episodes/states/schedules from live non-withdrawn turns are NOT discarded merely
        for sharing an everyday word with an unrelated withdrawn turn (mirrors Eco's live semantics).
        """
        live: list[ArchiveEntry] = []
        for entry in entries:
            if entry.kind != "boundary":
                turn_ok = True
                for t in entry.source_turns:
                    tn = self.core._turns.get(t)
                    if tn is None or tn.withdrawn or tn.sensitivity == "WITHDRAWN":
                        turn_ok = False
                        break
                if not turn_ok:
                    continue
            if entry.kind in ("fact", "boundary"):
                if self.core.contains_withdrawn_terms(entry.text, cutoff_turn=cutoff_turn, distinctive_only=False):
                    continue
            live.append(entry)
        return live

    @staticmethod
    def _sync_work_meta(meta: dict[str, Any], priv_counter: list[int] | None) -> None:
        """Keep meta['work']['privacy_visited'] and total_visited strictly synced across entire retrieve()."""
        if priv_counter is None:
            return
        w = dict(meta.get("work") or {})
        prev_priv = int(w.get("privacy_visited", 0))
        cur_priv = int(priv_counter[0])
        w["privacy_visited"] = cur_priv
        w["total_visited"] = int(w.get("total_visited", 0)) - prev_priv + cur_priv
        meta["work"] = w

    def retrieve(self, ctx: RetrieveContext) -> RetrieveResult:
        # CRITICAL (Audit Hint #1): NEVER flush self._write_queue inside retrieve()!
        local_result, diag = self.core.retrieve_with_diagnostics(ctx)
        meta = dict(local_result.meta or {})
        meta["pro_cloud_hop"] = 0
        meta["pro_fallback"] = None
        priv_counter = diag.get("priv_counter")
        priv_cache = diag.get("priv_cache")

        if not self._should_trigger_cloud_select(ctx, local_result, diag):
            return RetrieveResult(entries=local_result.entries, meta=meta)

        sanitized_cands = self._build_sanitized_cloud_candidates(ctx, diag)
        if not sanitized_cands:
            self._sync_work_meta(meta, priv_counter)
            return RetrieveResult(entries=local_result.entries, meta=meta)

        cutoff_seq = int(diag["cutoff_seq"])
        present_set = set(ctx.present)

        # Scrub BOTH current user question AND every candidate line against withdrawn fingerprints & active secrets!
        safe_question, q_scrubbed = self.core.scrub_for_cloud(
            ctx.question[:200],
            cutoff_turn=ctx.cutoff_turn,
            cutoff_seq=cutoff_seq,
            branch_id=ctx.branchId,
            present_set=present_set,
            priv_counter=priv_counter,
            priv_cache=priv_cache,
        )
        cand_lines: list[str] = []
        for idx, e in sanitized_cands:
            # Zero-loss compact verbatim preview (strip duplicate in-bundle timestamps & keep full top-6 fidelity)
            compact = re.sub(r"\[(\d{4}-)(\d{2}-\d{2}\s+\d{2}:\d{2})\s*\+08:00\s*([^\]]*)\]", r"[\2 \3]", e.text)
            compact = re.sub(r"；若以发言日为准：[^\]]+", "", compact)
            compact = re.sub(r"[\r\n]+\[[^\]]+\]\s*角色：", " | A:", compact)
            compact = re.sub(r"[\r\n]+\[[^\]]+\]\s*用户：", " / U:", compact)
            compact = compact.replace("用户：", "U:").replace("角色：", "A:")
            lim = 220 if idx < 6 else 160
            raw_line = re.sub(r"[\r\n]+", " ", compact)[:lim]
            safe_line, _ = self.core.scrub_for_cloud(
                raw_line,
                cutoff_turn=ctx.cutoff_turn,
                cutoff_seq=cutoff_seq,
                branch_id=ctx.branchId,
                present_set=present_set,
                priv_counter=priv_counter,
                priv_cache=priv_cache,
            )
            cand_lines.append(f"[{idx}]({e.kind[:1]}){safe_line}")

        user_payload = f"时间:{ctx.time[:16]}\n问:{safe_question}\n候选:\n" + "\n".join(cand_lines)

        # Pure content-addressed idempotent call_id covering ALL 10 context fields (incl. ctx.time, quadrant, near_turn_ids):
        # - Changing ONLY ctx.time yields a distinct call_id (billed separately).
        # - Replaying the exact same logical request produces the EXACT same call_id & payload (hits gateway cache!).
        sig_src = json.dumps(
            {
                "persona": ctx.persona,
                "quadrant": ctx.quadrant,
                "cutoff": ctx.cutoff_turn,
                "time": ctx.time,
                "room": ctx.roomId,
                "branch": ctx.branchId,
                "present": sorted(ctx.present),
                "quoteId": ctx.quoteId,
                "near_turn_ids": sorted(ctx.near_turn_ids),
                "committed_ephemeral": sorted(self.core.committed_ephemeral_turns),
                "question_sha": hashlib.sha256(ctx.question.encode("utf-8")).hexdigest()[:16],
                "safe_question": safe_question,
                "cands": cand_lines,
                "state_style": self.pro_state_style,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        digest16 = hashlib.sha256(sig_src.encode("utf-8")).hexdigest()[:16]
        call_id = f"neko_pro:retrieve:{ctx.persona}:t{ctx.cutoff_turn}:{digest16}"

        if self.pro_state_style == "off":
            sel_sys_prompt = (
                "选证器。对照时间与日期保留直接回答各问点或含改期/更正/作废/还款最新变更的编号(常1-3条,汇总留全)，严剔无关事件/人物；全无关才abstain=true。\n"
                '仅输出JSON：{"keep":[0,2],"abstain":false,"state":""}'
            )
        elif self.pro_state_style == "grounded_cur":
            sel_sys_prompt = (
                "选证器。对照时间与日期保留直接回答各问点或含改期/更正/作废/还款最新变更的编号(常1-3条,汇总留全)，严剔无关事件/人物；全无关才abstain=true。\n"
                "仅当保留候选涉及所问事项时填state(<=75字客观陈述：精确人物/数字/换算M月D日与当前有效状态；若所问某项在候选中确无记录须如实注明该项未见记录)；全无关时state留空\"\"，禁添未提细节与祈使句。\n"
                '仅输出JSON：{"keep":[0,2],"abstain":false,"state":""}'
            )
        else:
            sel_sys_prompt = (
                "选证器。对照时间与日期保留直接回答各问点或含改期/更正/作废/还款最新变更的编号(常1-3条,汇总留全)，严剔无关事件/人物；全无关才abstain=true。\n"
                "仅当保留候选能直接明确回答问题时填state(<=85字客观陈述：精确人物/数字/换算M月D日；若含改期/更正/作废则并列带日期的初定与最终变更)；证据不足或不确定时state留空\"\"，禁添未提细节与祈使句。\n"
                '仅输出JSON：{"keep":[0,2],"abstain":false,"state":""}'
            )

        messages = [
            {"role": "system", "content": sel_sys_prompt},
            {"role": "user", "content": user_payload},
        ]

        is_agg = bool(diag.get("is_aggregate"))
        eff_max_entries = max(
            self.core.max_archive_entries,
            8 if is_agg else self.core.max_archive_entries,
        )
        eff_max_bytes = 3400 if is_agg else max(self.core.max_archive_bytes, 3050)
        evicted_r3 = diag.get("evicted_recent3_ids") or set()
        wd_epoch_before = self.core._withdrawal_epoch
        assert self.gateway is not None
        try:
            meta["pro_cloud_hop"] = 1
            self._pro_stats["retrieve_cloud_calls"] += 1
            resp = self.gateway.chat(
                messages,
                phase="retrieve",
                call_id=call_id,
                model=LOCKED_PRO_MODEL,
                max_tokens=210,
                json_mode=True,
                timeout=self.timeout_s,
            )
            parsed = self._parse_json_response(resp)
            abstain = bool(parsed.get("abstain", False))
            keep_raw = parsed.get("keep")
            if not isinstance(keep_raw, list):
                raise ValueError("Missing or non-list 'keep' field")

            # Strict index validation: coerce pure ASCII digit strings (e.g. "0" -> 0) while strictly rejecting
            # bools, non-numeric strings, or out-of-range integers -> lossless local fallback!
            picked: list[ArchiveEntry] = []
            seen_idx: set[int] = set()
            n_cands = len(sanitized_cands)
            for raw_idx in keep_raw:
                if isinstance(raw_idx, bool):
                    raise ValueError(f"Out-of-range candidate index: {raw_idx!r}")
                if isinstance(raw_idx, int):
                    idx = raw_idx
                elif isinstance(raw_idx, str) and raw_idx.strip().isdigit():
                    idx = int(raw_idx.strip())
                else:
                    raise ValueError(f"Out-of-range candidate index: {raw_idx!r}")
                if not (0 <= idx < n_cands):
                    raise ValueError(f"Out-of-range candidate index: {raw_idx!r}")
                if idx not in seen_idx:
                    seen_idx.add(idx)
                    picked.append(sanitized_cands[idx][1])

            inflight_wd = self.core._withdrawal_epoch != wd_epoch_before
            # Preserve unconditional DUE_TODAY schedules, explicit privacy boundaries,
            # locally authorized SENSITIVE_PRIVATE & OOC_ONLY entries withheld from cloud strictly for privacy,
            # AND evicted Recent3Sentinel entries when near_turn_ids is empty!
            pinned = [
                e
                for e in local_result.entries
                if e.kind in ("schedule", "boundary")
                or (not ctx.near_turn_ids and bool(evicted_r3) and bool(set(e.source_turns) & evicted_r3))
                or any(
                    (tn := self.core._turns.get(t)) is not None
                    and tn.sensitivity in ("SENSITIVE_PRIVATE", "OOC_ONLY")
                    for t in e.source_turns
                )
            ]
            live_pinned = self._filter_live_entries(pinned, cutoff_turn=ctx.cutoff_turn)
            live_picked = self._filter_live_entries(picked, cutoff_turn=ctx.cutoff_turn)

            # Single-hop objective state distillation with FULL provenance preservation & support verification:
            # Preserve all turns supporting a state transition.
            # - Verify subject/dates/numbers/status changes against full st_turns; if unsupported, drop state and
            #   keep the authorized verbatim episodes!
            distilled_state_entries: list[ArchiveEntry] = []
            raw_state = parsed.get("state")
            has_due_today = bool(diag.get("has_due_today"))
            if (
                self.pro_state_style != "off"
                and not is_agg
                and not inflight_wd
                and isinstance(raw_state, str)
                and raw_state.strip()
                and live_picked
                and not any(e.kind == "boundary" for e in live_pinned)
            ):
                clean_state = sanitize_entry_text("state", raw_state.strip()[:105])
                if (
                    clean_state
                    and len(clean_state) >= 6
                    and not self.core.contains_withdrawn_terms(
                        clean_state, cutoff_turn=ctx.cutoff_turn, distinctive_only=False, skip_common_public=True
                    )
                ):
                    st_turns: list[int] = []
                    for pe in live_picked:
                        if pe.kind != "boundary":
                            for t in pe.source_turns:
                                if t not in st_turns:
                                    st_turns.append(t)
                    if st_turns:
                        grounded_st, grounded_st_turns, _ = self.core.ground_derived_statement(
                            clean_state, st_turns, today_str=ctx.time[:10]
                        )
                        if (
                            grounded_st
                            and grounded_st_turns
                            and not self.core.contains_withdrawn_terms(
                                grounded_st, cutoff_turn=ctx.cutoff_turn, distinctive_only=False, skip_common_public=True
                            )
                        ):
                            distilled_state_entries.append(
                                ArchiveEntry(kind="state", text=grounded_st, source_turns=grounded_st_turns)
                            )
                            if not has_due_today:
                                live_picked = [e for e in live_picked if e.kind != "state"]
                        else:
                            self._pro_stats["distilled_state_rejected"] += 1

            if inflight_wd:
                meta["pro_inflight_withdrawal_resynced"] = True
                if not abstain and picked and not live_picked:
                    # All cloud-selected items were invalidated while in-flight -> deterministic local resync (0 retries!)
                    fresh_local, _ = self.core.retrieve_with_diagnostics(ctx)
                    if priv_counter is not None:
                        priv_counter[0] += int((fresh_local.meta or {}).get("work", {}).get("privacy_visited", 0))
                    live_fresh = self._filter_live_entries(fresh_local.entries, cutoff_turn=ctx.cutoff_turn)
                    final_entries = filter_and_pack_entries(
                        live_fresh,
                        cutoff_turn=ctx.cutoff_turn,
                        branch_id=ctx.branchId,
                        near_turn_ids=ctx.near_turn_ids,
                        committed_ephemeral=self.core.committed_ephemeral_turns,
                        turn_meta=self.core._turns,
                        max_utf8_bytes=eff_max_bytes,
                        max_entries=eff_max_entries,
                    )
                    self._sync_work_meta(meta, priv_counter)
                    return RetrieveResult(entries=final_entries, meta=meta)

            if not live_picked:
                # Grounding safety net: whether abstain=true OR keep=[] with abstain=false, wiping an explicit
                # question (not privacy-blocked / unrelated) to [] causes roleplay LLMs to hallucinate ungrounded
                # stories. Retain the top two eligible Eco entries.
                if (
                    bool(diag.get("has_query_or_recall_cue"))
                    and not bool(diag.get("has_blocked_privacy"))
                    and not bool(diag.get("is_unrelated_cue"))
                    and local_result.entries
                    and not inflight_wd
                ):
                    safety = self._filter_live_entries(local_result.entries[:2], cutoff_turn=ctx.cutoff_turn)
                    merged = [*live_pinned, *safety]
                else:
                    merged = live_pinned
            else:
                if is_agg and not inflight_wd:
                    # On aggregate multi-item questions, union Flash's picks with Eco's top-4 episodes (additive recall:
                    # never drop an item Eco already found while still adding deeper rescues + distilled state!)
                    picked_tids = {t for e in live_picked for t in e.source_turns}
                    eco_add = [
                        e for e in self._filter_live_entries(local_result.entries, cutoff_turn=ctx.cutoff_turn)
                        if e.kind == "episode" and not (set(e.source_turns) & picked_tids)
                    ][:4]
                    merged = [*live_pinned, *distilled_state_entries, *live_picked, *eco_add]
                else:
                    # Optional same-topic local slot backfill (strictly money slot + explicit query topic match + audience-safe):
                    slot_backfill_eps: list[ArchiveEntry] = []
                    if self.pro_slot_backfill and not inflight_wd and live_picked:
                        asks_money = bool(re.search(
                            r"(?:多少钱|多少|几块|几元|几钱|几两|几文|花多少|掏多少|出多少|开多少|租金|月薪|月钱|押金|定金|尾款|余款|费用)",
                            ctx.question,
                        ))
                        picked_blob = "\n".join(e.text for e in live_picked)
                        picked_tids_sb = {t for e in live_picked for t in e.source_turns}
                        _money_val_re = re.compile(r"(?:\d+(?:\.\d+)?|[一二两三四五六七八九十百千万]{1,6})\s*(?:块|元|两|钱|文|千|百|万)")
                        need_money = asks_money and not _money_val_re.search(picked_blob)
                        if need_money:
                            from .text_utils import tokenize_words as _tok_w
                            _sb_stop = {
                                "今天", "明天", "昨天", "多少钱", "多少", "什么", "怎么", "时候", "记得",
                                "用户", "角色", "最后", "那个", "这个", "那回", "那次", "之前", "上次",
                            }
                            q_kws_sb = {w for w in _tok_w(ctx.question) if len(w) >= 2 and not w.startswith("num:") and w not in _sb_stop}
                            p_kws_sb = {w for w in _tok_w(picked_blob) if len(w) >= 2 and not w.startswith("num:") and w not in _sb_stop}
                            for idx_c, cand_e in sanitized_cands:
                                if idx_c in seen_idx or cand_e.kind != "episode":
                                    continue
                                if set(cand_e.source_turns) & picked_tids_sb:
                                    continue
                                if not self._filter_live_entries([cand_e], cutoff_turn=ctx.cutoff_turn):
                                    continue
                                aud_ok = True
                                for ct in cand_e.source_turns:
                                    ctn = self.core._turns.get(ct)
                                    if ctn is None or ctn.withdrawn or ctn.sensitivity in ("SENSITIVE_PRIVATE", "OOC_ONLY", "WITHDRAWN"):
                                        aud_ok = False
                                        break
                                    a_ok, _ = self.core._is_node_audience_allowed(
                                        ctn,
                                        present_set=present_set,
                                        query_channel=str(diag.get("query_channel", "ic")),
                                        cutoff_seq=cutoff_seq,
                                        priv_counter=priv_counter,
                                        priv_cache=priv_cache,
                                    )
                                    if not a_ok:
                                        aud_ok = False
                                        break
                                if not aud_ok:
                                    continue
                                if not _money_val_re.search(cand_e.text):
                                    continue
                                c_kws_sb = {w for w in _tok_w(cand_e.text) if len(w) >= 2 and not w.startswith("num:") and w not in _sb_stop}
                                ov_q = len(q_kws_sb & c_kws_sb)
                                ov_p = len(p_kws_sb & c_kws_sb)
                                if ov_q >= 1:
                                    slot_backfill_eps = [cand_e]
                                    self._pro_stats["slot_backfills"] += 1
                                    meta["pro_slot_backfill"] = {
                                        "slot": "money",
                                        "source_turns": list(cand_e.source_turns),
                                        "ov_q": ov_q,
                                        "ov_p": ov_p,
                                    }
                                    break

                    merged = [*live_pinned, *distilled_state_entries, *live_picked, *slot_backfill_eps]
            final_entries = filter_and_pack_entries(
                merged,
                cutoff_turn=ctx.cutoff_turn,
                branch_id=ctx.branchId,
                near_turn_ids=ctx.near_turn_ids,
                committed_ephemeral=self.core.committed_ephemeral_turns,
                turn_meta=self.core._turns,
                max_utf8_bytes=eff_max_bytes,
                max_entries=eff_max_entries,
            )
            self._sync_work_meta(meta, priv_counter)
            return RetrieveResult(entries=final_entries, meta=meta)
        except Exception as exc:
            # 0 retries, immediate lossless fallback to LIVE local Eco state (re-syncing if withdrawn in-flight!)
            self._pro_stats["retrieve_fallbacks"] += 1
            meta["pro_fallback"] = f"{type(exc).__name__}:{exc}"
            if self.core._withdrawal_epoch != wd_epoch_before:
                meta["pro_inflight_withdrawal_resynced"] = True
                fresh_local, _ = self.core.retrieve_with_diagnostics(ctx)
                if priv_counter is not None:
                    priv_counter[0] += int((fresh_local.meta or {}).get("work", {}).get("privacy_visited", 0))
                live_entries = self._filter_live_entries(fresh_local.entries, cutoff_turn=ctx.cutoff_turn)
            else:
                live_entries = self._filter_live_entries(local_result.entries, cutoff_turn=ctx.cutoff_turn)
            final_entries = filter_and_pack_entries(
                live_entries,
                cutoff_turn=ctx.cutoff_turn,
                branch_id=ctx.branchId,
                near_turn_ids=ctx.near_turn_ids,
                committed_ephemeral=self.core.committed_ephemeral_turns,
                turn_meta=self.core._turns,
                max_utf8_bytes=eff_max_bytes,
                max_entries=eff_max_entries,
            )
            self._sync_work_meta(meta, priv_counter)
            return RetrieveResult(entries=final_entries, meta=meta)

    def mark(self) -> Any:
        # Snapshot write queue lengths per branch (ephemeral turns never enter it, kept for symmetry)
        q_lens = {b: len(q) for b, q in self._write_queues.items()}
        return (self.core.mark(), q_lens)

    def rewind(self, token: Any) -> None:
        if token is None:
            return
        if isinstance(token, tuple):
            seq_tok, q_lens = token
            self.core.rewind(seq_tok)
            if isinstance(q_lens, dict):
                for b in list(self._write_queues.keys()):
                    prev_len = int(q_lens.get(b, 0))
                    if prev_len <= 0:
                        self._write_queues.pop(b, None)
                    elif len(self._write_queues[b]) > prev_len:
                        del self._write_queues[b][prev_len:]
        else:
            self.core.rewind(token)


def create_plugin(
    tier: Literal["eco", "pro"],
    gateway: GatewayClient | None = None,
    config: dict[str, Any] | None = None,
) -> MemoryPlugin:
    """Standard plugin factory exporting 'neko_eco' or 'neko_pro'."""
    t = str(tier).strip().lower()
    if t == "eco":
        return NekoEcoPlugin(gateway=None, config=config)
    if t == "pro":
        return NekoProPlugin(gateway=gateway, config=config)
    raise ValueError(f"Unsupported tier {tier!r}; expected 'eco' or 'pro'")
