# SPDX-FileCopyrightText: 2026 PyFlow Contributors
# SPDX-License-Identifier: MIT
"""Unit tests for FactStore and monotone Relation* containers."""

from __future__ import annotations

from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.context import Ctx
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.points_to_set import PointsToSet
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.state import (
    FactDelta,
    FactStore,
    PointerAnalysisState,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.variable import Variable


def test_fact_store_cursor_delta_tracking_and_idempotent_hydrate() -> None:
    store = FactStore()
    tags = store.get_or_create_set("tags")
    flags = store.get_or_create_map(
        "flags",
        merge_fn=lambda old, new: ((True, old[1] or new[1]), (True, old[1] or new[1]) != old),
    )
    variants = store.get_or_create_multimap("variants")
    ordered = store.get_or_create_multimap("ordered", ordered=True)
    events = store.get_or_create_seq("events", dedup=True)

    c0 = store.cursor()
    tags.add("a")
    tags.add("a")
    flags["x"] = (True, False)
    variants["C"].add(1)
    ordered["S"].append("first")
    ordered["S"].append("first")
    events.append("ev1")
    events.append("ev1")

    delta1, c1 = store.snapshot_delta(c0)
    assert dict(delta1.entries) == {
        "tags": frozenset({"a"}),
        "flags": {"x": (True, False)},
        "variants": {"C": frozenset({1})},
        "ordered": {"S": ("first",)},
        "events": ("ev1",),
    }

    # Unchanged snapshot yields empty delta without advancing cursor content.
    empty_delta, c1_same = store.snapshot_delta(c1)
    assert empty_delta.is_empty
    assert c1_same == c1

    # Second mutation batch only captures incremental delta.
    flags["x"] = (True, True)
    variants["C"].add(2)
    ordered["S"].append("second")
    delta2, c2 = store.snapshot_delta(c1)
    assert dict(delta2.entries) == {
        "flags": {"x": (True, True)},
        "variants": {"C": frozenset({2})},
        "ordered": {"S": ("second",)},
    }
    assert c2.epoch > c1.epoch

    # Hydrating into another FactStore is idempotent and preserves reactive callbacks.
    target = FactStore()
    t_tags = target.get_or_create_set("tags")
    t_flags = target.get_or_create_map(
        "flags",
        merge_fn=lambda old, new: ((True, old[1] or new[1]), (True, old[1] or new[1]) != old),
    )
    t_variants = target.get_or_create_multimap("variants")
    t_ordered = target.get_or_create_multimap("ordered", ordered=True)
    t_events = target.get_or_create_seq("events", dedup=True)

    seen_sub = []
    seen_hook = []
    t_tags.subscribe(lambda added: seen_sub.append(("sub", tuple(added))))

    applied1 = target.hydrate(
        delta1,
        on_hydrate={"tags": lambda added: seen_hook.append(("hook", tuple(added)))},
    )
    assert set(applied1) == {"tags", "flags", "variants", "ordered", "events"}
    assert seen_sub == [("sub", ("a",))]
    assert seen_hook == [("hook", ("a",))]

    epoch_before_replay = target.epoch
    applied_replay = target.hydrate(
        delta1,
        on_hydrate={"tags": lambda added: seen_hook.append(("hook", tuple(added)))},
    )
    assert applied_replay == {}
    assert target.epoch == epoch_before_replay
    assert len(seen_sub) == 1
    assert len(seen_hook) == 1

    target.hydrate(delta2)
    assert t_tags == {"a"}
    assert t_flags["x"] == (True, True)
    assert set(t_variants["C"]) == {1, 2}
    assert list(t_ordered["S"]) == ["first", "second"]
    assert list(t_events) == ["ev1"]


def test_fact_store_extract_unhydrated_excludes_hydrated_baseline() -> None:
    store = FactStore(track_local=True)
    s_rel = store.get_or_create_set("items")
    m_rel = store.get_or_create_map(
        "presence",
        merge_fn=lambda old, new: ((True, old[1] or new[1]), (True, old[1] or new[1]) != old),
    )
    mm_rel = store.get_or_create_multimap("edges")
    seq_rel = store.get_or_create_seq("log", dedup=True)
    local_only = store.get_or_create_set("local_cache", export_in_summary=False)
    parent_only = store.get_or_create_set("events_like", hydrate_in_summary=False)

    # Pre-hydration local fact that also arrives later in hydrated upstream delta.
    s_rel.add("shared_pre")
    s_rel.add("child_only")
    mm_rel["K"].add("pre_edge")
    local_only.add("cache_entry")

    upstream = FactDelta(
        entries=(
            ("items", frozenset({"shared_pre", "upstream_only"})),
            ("presence", {"f": (True, False), "g": (True, False)}),
            ("edges", {"K": frozenset({"pre_edge", "up_edge"})}),
            ("log", ("up_ev",)),
            ("events_like", frozenset({"ignored_in_summary"})),
        )
    )
    store.hydrate(upstream, mark_hydrated=True, summary_mode=True)

    # Child solver sees upstream items, skips hydrate_in_summary=False, and adds local delta.
    assert "upstream_only" in s_rel
    assert "ignored_in_summary" not in parent_only
    m_rel["g"] = (True, True)
    mm_rel["K"].add("child_edge")
    seq_rel.append("child_ev")

    delta = store.extract_unhydrated(summary_only=True)
    delta_dict = delta.as_dict()
    assert delta_dict == {
        "items": frozenset({"child_only"}),
        "presence": {"g": (True, True)},
        "edges": {"K": frozenset({"child_edge"})},
        "log": ("child_ev",),
    }


def test_state_points_to_relation_lazy_cursor_and_widening_delta(
    module_scope, simple_context, object_factory
) -> None:
    state = PointerAnalysisState()
    var_a = state.get_variable(module_scope, simple_context, Variable("a"))
    var_b = state.get_variable(module_scope, simple_context, Variable("b"))
    obj1 = object_factory()
    obj2 = object_factory()
    obj3 = object_factory()

    # Populate before taking the first cursor (verifies lazy history backfill).
    state.set_points_to(var_a, PointsToSet.singleton(obj1, state.arena))
    c0 = state.facts.cursor()
    from_start, _ = state.facts.snapshot_delta(None)
    assert dict(from_start.get("points_to")) == {var_a: PointsToSet.singleton(obj1, state.arena)}

    state.set_points_to(var_a, PointsToSet.singleton(obj2, state.arena))
    state.set_points_to(var_b, PointsToSet.singleton(obj3, state.arena))
    delta1, c1 = state.facts.snapshot_delta(c0)
    pts_delta = delta1.get("points_to")
    assert set(pts_delta[var_a]) == {obj2}
    assert set(pts_delta[var_b]) == {obj3}

    # Widening via replace_points_to snapshots full replacement.
    widened = PointsToSet.singleton(obj3, state.arena)
    state.replace_points_to(var_a, widened)
    delta2, _ = state.facts.snapshot_delta(c1)
    assert delta2.get("points_to")[var_a] == widened
    assert isinstance(var_a, Ctx)
