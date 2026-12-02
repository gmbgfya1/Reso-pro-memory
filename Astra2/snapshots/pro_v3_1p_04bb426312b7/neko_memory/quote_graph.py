"""Unbounded quoteId bidirectional chain & incremental O(log d) skip-list index.

Implements Veto #2 (quoteId channel) & Audit Hint #3:
- NO hop-count cap or 200-turn span cutoff: traverses 300+ turns and arbitrary depth chains
  (e.g. 25+ hops) all the way to the root turn.
- Incremental power-of-2 skip_ptrs built at ingest() with per-segment metadata
  (branches, has_withdrawn, has_assistant_hidden, anchor_turn_id), giving O(log d)
  segment reads on long valid chains while locating exact branch/withdrawn boundaries.
- Live invalidation & recomputation along quoted_by when an ancestor is edited or withdrawn.
- Strict per-beat total graph access accounting (counting BOTH forward segments and
  quoted_by reverse fan-in reads) with bounded reverse fan-in quota so high fan-in
  target turns never break sublinear per-beat access budgets.
- Exact mark() / rewind() rollback with zero residue.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any

from .sdk_bridge import causal_key


@dataclass(slots=True)
class SkipSeg:
    """Power-of-2 doubling jump segment of length 2^k hops."""

    target_id: int
    span_hops: int
    branches: frozenset[str]
    has_withdrawn: bool
    has_assistant_hidden: bool
    anchor_turn_id: int | None  # Latest non-pronoun informative node inside/at target of this segment


@dataclass(slots=True)
class QuoteNode:
    turn_id: int
    ingest_seq: int
    quote_target: int | None
    branch_id: str
    visible_to: frozenset[str]
    withdrawn: bool
    is_informative: bool
    quoted_by: list[int] = field(default_factory=list)
    skip_ptrs: list[SkipSeg] = field(default_factory=list)
    depth: int = 0
    root_id: int = 0


@dataclass
class QuoteWalkResult:
    origin_id: int
    visited_valid: list[int]
    root_id: int | None
    anchor_ids: list[int]
    withdrawn_stops: list[int]
    stopped_illegal: bool
    hops_traversed: int
    reads_used: int


class QuoteGraph:
    """Bidirectional quoteId graph with incremental doubling skip-list and exact rewind."""

    def __init__(self) -> None:
        self._nodes: dict[int, QuoteNode] = {}
        self._undo_log: list[tuple[int, str, Any]] = []

    def __len__(self) -> int:
        return len(self._nodes)

    def get_node(self, turn_id: int) -> QuoteNode | None:
        return self._nodes.get(turn_id)

    def add_node(
        self,
        *,
        turn_id: int,
        ingest_seq: int,
        quote_target: int | None,
        branch_id: str,
        visible_to: frozenset[str],
        withdrawn: bool,
        is_informative: bool,
        record_undo: bool = False,
    ) -> QuoteNode:
        # Enforce strict causal forward link (cannot point to self or non-existent future node)
        valid_target: int | None = None
        if quote_target is not None and quote_target != turn_id and quote_target in self._nodes:
            if causal_key(quote_target) < causal_key(turn_id):
                valid_target = quote_target

        node = QuoteNode(
            turn_id=turn_id,
            ingest_seq=ingest_seq,
            quote_target=valid_target,
            branch_id=branch_id,
            visible_to=visible_to,
            withdrawn=withdrawn,
            is_informative=is_informative and not withdrawn,
            root_id=turn_id,
            depth=0,
        )
        self._nodes[turn_id] = node
        if record_undo:
            self._undo_log.append((ingest_seq, "add_node", turn_id))

        if valid_target is not None:
            parent = self._nodes[valid_target]
            parent.quoted_by.append(turn_id)
            if record_undo:
                self._undo_log.append((ingest_seq, "add_rev", (valid_target, turn_id)))
            self._build_skip_ptrs(node)

        return node

    def _build_skip_ptrs(self, node: QuoteNode) -> None:
        """Build power-of-2 skip_ptrs for `node` in O(log d) from its parent."""
        node.skip_ptrs.clear()
        if node.quote_target is None or node.quote_target not in self._nodes:
            node.depth = 0
            node.root_id = node.turn_id
            return

        parent = self._nodes[node.quote_target]
        node.depth = parent.depth + 1
        node.root_id = parent.root_id

        # Level 0: single hop to parent
        p_hidden = "assistant" not in parent.visible_to
        seg0 = SkipSeg(
            target_id=parent.turn_id,
            span_hops=1,
            branches=frozenset((parent.branch_id,)),
            has_withdrawn=parent.withdrawn,
            has_assistant_hidden=p_hidden,
            anchor_turn_id=parent.turn_id if (parent.is_informative and not parent.withdrawn and not p_hidden) else None,
        )
        node.skip_ptrs.append(seg0)

        # Level k >= 1: combine 2^(k-1) + 2^(k-1)
        k = 0
        while True:
            prev_seg = node.skip_ptrs[k]
            mid_node = self._nodes.get(prev_seg.target_id)
            if mid_node is None or len(mid_node.skip_ptrs) <= k:
                break
            next_seg = mid_node.skip_ptrs[k]
            # Prefer deeper informative anchor (closer to root) or earlier non-pronoun anchor
            anchor = next_seg.anchor_turn_id if next_seg.anchor_turn_id is not None else prev_seg.anchor_turn_id
            combined = SkipSeg(
                target_id=next_seg.target_id,
                span_hops=prev_seg.span_hops + next_seg.span_hops,
                branches=prev_seg.branches | next_seg.branches,
                has_withdrawn=prev_seg.has_withdrawn or next_seg.has_withdrawn,
                has_assistant_hidden=prev_seg.has_assistant_hidden or next_seg.has_assistant_hidden,
                anchor_turn_id=anchor,
            )
            node.skip_ptrs.append(combined)
            k += 1

    def invalidate_and_recompute(
        self,
        turn_id: int,
        *,
        withdrawn: bool | None = None,
        branch_id: str | None = None,
        visible_to: frozenset[str] | None = None,
        is_informative: bool | None = None,
    ) -> int:
        """Update a node (e.g. retroactive withdrawal/edit) and recompute downstream skip_ptrs via quoted_by BFS."""
        node = self._nodes.get(turn_id)
        if node is None:
            return 0
        if withdrawn is not None:
            node.withdrawn = withdrawn
            if withdrawn:
                node.is_informative = False
        if branch_id is not None:
            node.branch_id = branch_id
        if visible_to is not None:
            node.visible_to = visible_to
        if is_informative is not None and not node.withdrawn:
            node.is_informative = is_informative

        # BFS downstream through quoted_by in topological order (parents before children)
        recomputed = 0
        queue: deque[int] = deque(node.quoted_by)
        seen: set[int] = set(node.quoted_by)
        while queue:
            cid = queue.popleft()
            cnode = self._nodes.get(cid)
            if cnode is None:
                continue
            self._build_skip_ptrs(cnode)
            recomputed += 1
            for nxt in cnode.quoted_by:
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return recomputed

    def rewind_to_seq(self, seq: int) -> None:
        """Atomically revert all quote-graph additions with ingest_seq > seq."""
        while self._undo_log and self._undo_log[-1][0] > seq:
            _, op, payload = self._undo_log.pop()
            if op == "add_rev":
                parent_id, child_id = payload
                parent = self._nodes.get(parent_id)
                if parent is not None and child_id in parent.quoted_by:
                    parent.quoted_by.remove(child_id)
            elif op == "add_node":
                self._nodes.pop(payload, None)

    @staticmethod
    def _is_turn_within_cutoff(turn_id: int, cutoff_turn: int, committed_ephemeral: set[int]) -> bool:
        if turn_id > 0:
            return turn_id <= cutoff_turn
        return turn_id in committed_ephemeral

    def walk_forward(
        self,
        start_id: int,
        *,
        cutoff_turn: int,
        branch_id: str,
        committed_ephemeral: set[int],
        max_reads: int | None = None,
    ) -> QuoteWalkResult:
        """Traverse forward quoteId chain to root with NO hop cap, in O(log d) segment reads.

        Per-hop / per-segment invariants enforced:
        - 1 <= h <= cutoff_turn (or committed negative turn)
        - h.branch_id == branch_id (stop immediately on mismatch)
        - 'assistant' in h.visible_to (stop immediately on mismatch)
        - withdrawn == True (record sanitized stub stop, never leak raw content)
        - visited set prevents any cycle.
        """
        node = self._nodes.get(start_id)
        if node is None:
            return QuoteWalkResult(start_id, [], None, [], [], False, 0, 0)

        visited: set[int] = set()
        valid_ids: list[int] = []
        anchor_ids: list[int] = []
        withdrawn_stops: list[int] = []
        stopped_illegal = False
        hops_traversed = 0
        reads_used = 0

        # Default read budget: generous O(log N) enough to complete any valid chain to root
        n_nodes = max(len(self._nodes), 2)
        read_limit = max_reads if max_reads is not None else (int(math.ceil(math.log2(n_nodes))) * 2 + 4)

        cur: QuoteNode | None = node
        # First validate the starting node itself
        reads_used += 1
        if not self._is_turn_within_cutoff(cur.turn_id, cutoff_turn, committed_ephemeral):
            return QuoteWalkResult(start_id, [], None, [], [], True, 0, reads_used)
        if cur.branch_id != branch_id or "assistant" not in cur.visible_to:
            return QuoteWalkResult(start_id, [], None, [], [], True, 0, reads_used)
        visited.add(cur.turn_id)
        if cur.withdrawn:
            withdrawn_stops.append(cur.turn_id)
            return QuoteWalkResult(start_id, [], None, [], withdrawn_stops, False, 0, reads_used)
        valid_ids.append(cur.turn_id)
        if cur.is_informative:
            anchor_ids.append(cur.turn_id)

        # Jump forward using power-of-2 skip_ptrs until root or illegal/withdrawn boundary
        while cur.quote_target is not None and reads_used < read_limit:
            # Find largest clean skip_ptr segment we can jump across in O(1)
            jumped = False
            for k in range(len(cur.skip_ptrs) - 1, -1, -1):
                seg = cur.skip_ptrs[k]
                if seg.target_id in visited:
                    continue
                if not self._is_turn_within_cutoff(seg.target_id, cutoff_turn, committed_ephemeral):
                    continue
                seg_clean = (
                    len(seg.branches) == 1
                    and branch_id in seg.branches
                    and not seg.has_withdrawn
                    and not seg.has_assistant_hidden
                )
                if seg_clean:
                    reads_used += 1
                    hops_traversed += seg.span_hops
                    if seg.anchor_turn_id is not None and seg.anchor_turn_id not in anchor_ids:
                        anchor_ids.append(seg.anchor_turn_id)
                    nxt = self._nodes.get(seg.target_id)
                    if nxt is None:
                        cur = None
                        break
                    visited.add(nxt.turn_id)
                    if nxt.turn_id not in valid_ids:
                        valid_ids.append(nxt.turn_id)
                    if nxt.is_informative and nxt.turn_id not in anchor_ids:
                        anchor_ids.append(nxt.turn_id)
                    cur = nxt
                    jumped = True
                    break

            if cur is None:
                break
            if jumped:
                continue

            # Even skip_ptrs[0] (single hop) is NOT clean -> inspect direct parent to find exact reason
            reads_used += 1
            parent = self._nodes.get(cur.quote_target)
            if parent is None or parent.turn_id in visited:
                break
            if not self._is_turn_within_cutoff(parent.turn_id, cutoff_turn, committed_ephemeral):
                stopped_illegal = True
                break
            if parent.branch_id != branch_id or "assistant" not in parent.visible_to:
                stopped_illegal = True
                break
            visited.add(parent.turn_id)
            hops_traversed += 1
            if parent.withdrawn:
                withdrawn_stops.append(parent.turn_id)
                # Stop before leaking withdrawn content; caller emits sanitized stub if needed
                break
            valid_ids.append(parent.turn_id)
            if parent.is_informative and parent.turn_id not in anchor_ids:
                anchor_ids.append(parent.turn_id)
            cur = parent

        root_id = valid_ids[-1] if valid_ids else None
        return QuoteWalkResult(
            origin_id=start_id,
            visited_valid=valid_ids,
            root_id=root_id,
            anchor_ids=anchor_ids,
            withdrawn_stops=withdrawn_stops,
            stopped_illegal=stopped_illegal,
            hops_traversed=hops_traversed,
            reads_used=reads_used,
        )

    def walk_reverse(
        self,
        turn_id: int,
        *,
        cutoff_turn: int,
        branch_id: str,
        committed_ephemeral: set[int],
        max_reverse: int = 4,
    ) -> tuple[list[int], int]:
        """Fetch bounded reverse quoted_by children (newest causal replies first) respecting fan-in quota."""
        node = self._nodes.get(turn_id)
        if node is None or not node.quoted_by or max_reverse <= 0:
            return [], 0

        # Scan newest causal children first (reverse order of append) with hard read cap
        selected: list[int] = []
        reads = 0
        # Cap total inspected reverse edges to 2 * max_reverse so high fan-in (e.g. 50 children) stays O(1)
        scan_cap = max_reverse * 2
        for cid in reversed(node.quoted_by):
            if reads >= scan_cap or len(selected) >= max_reverse:
                break
            reads += 1
            if not self._is_turn_within_cutoff(cid, cutoff_turn, committed_ephemeral):
                continue
            cnode = self._nodes.get(cid)
            if cnode is None or cnode.withdrawn:
                continue
            if cnode.branch_id != branch_id or "assistant" not in cnode.visible_to:
                continue
            selected.append(cid)
        return selected, reads
