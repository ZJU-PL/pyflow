"""Rebuild live Python dependencies when composing module summaries.

A summary can transfer facts and flow edges, but not callbacks closing over
the temporary solver. Keep registrations next to their replay functions.
Only the arguments enter the FactStore; callbacks belong to the receiving
solver. Replay after variables are loaded, before adding dependent calls.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, ParamSpec

from pyflow.ir.canonical import ImportModule

from ..constraints import (
    AllocConstraint,
    AttrWriteConstraint,
    AwaitConstraint,
    BaseResolutionConstraint,
    CallConstraint,
    LoadSubscrConstraint,
    RaiseConstraint,
    SuperResolveConstraint,
)
from ..context import Ctx
from ..object import AllocKind
from ..points_to_set import PointsToSet

if TYPE_CHECKING:
    from ..solver import PointerSolver

_Args = ParamSpec("_Args")


class SummaryDependencies:
    """Own the registration and staged replay of Python-specific dependencies."""

    def __init__(self, solver: "PointerSolver"):
        self.solver = solver
        self._rules = []
        # A retry must see any live namespace and default slots first.
        self.namespace_view = self._register("summary_namespace_views", self._restore_view)
        self.key_comparison = self._register("summary_key_comparisons", self._restore_comparison)
        self.default_slot = self._register("summary_default_slots", self._restore_slot)
        self.retry_call = self._register("summary_default_calls", self._retry_call)
        self._live_calls = solver.state.facts.get_or_create_set(
            "summary_live_calls", hydrate_in_summary=False
        )
        self._class_accesses = solver.state.facts.get_or_create_multimap(
            "summary_class_accesses", hydrate_in_summary=False
        )

    def _register(self, name: str, restore: Callable[_Args, None]) -> Callable[_Args, bool]:
        """Pair a positional replay signature with a deduplicating fact table.

        The recorder returns True when the current solver defers this work,
        allowing diagnostics such as a missing argument to wait for composition.
        """
        table = self.solver.state.facts.get_or_create_set(name, hydrate_in_summary=False)
        self._rules.append((table, restore))

        def record(*args):
            if not self.solver._is_summary_solver:
                return False
            table.add(args)
            return True

        return record

    def watch_call(self, scope, call):
        """Re-run operations that observe mutations even with unchanged arguments.

        Use the source site: an unbound or starred builtin may have been
        normalized into a different CallConstraint before it reached the model.
        """
        if self.solver._is_summary_solver:
            self._live_calls.add((scope, call.call_site))

    def _restore_view(self, scope, context, view):
        manager = self.solver.builtin_manager
        if manager is not None:
            manager.get_handler().connect_attribute_mapping(scope, context, view.instance, view)

    def _restore_comparison(self, scope, container, probe):
        manager = self.solver.builtin_manager
        if manager is not None:
            manager.get_handler().watch_key_comparisons(scope, container, probe)

    def _restore_slot(self, owner, name, offset):
        self.solver.calls.call_service._runtime_default_slot(self.solver, owner, name, offset)

    def _retry_call(self, scope, context, call, callee):
        state = self.solver.state
        self.solver._apply_call(
            scope,
            state.get_variable(scope, context, call.callee),
            call,
            PointsToSet.singleton(callee, arena=state.arena),
        )

    def record_class_access(self, scope, obj, operation, lookup_class, fields):
        if not self.solver._is_summary_solver:
            return
        resolver = self.solver.attributes.resolver
        cls = lookup_class or obj.class_obj
        access = (scope, obj, operation, lookup_class)
        for field in fields:
            binding = resolver._class_lookup_source(self.solver, cls, field)
            self._class_accesses.add(binding, access)

    def hydrate(self, payload, is_summary_solver):
        """Rebuild indexes before the solver bulk-loads the points-to sets.

        FactStore already notifies ordinary relation subscribers, including
        traceback and wildcard readers. Only restore transient hooks here.
        """
        state = self.solver.state
        field_ctx_cache = state._field_ctx_cache

        def _on_field_accesses(added):
            for pair, fa in added.items():
                field_ctx_cache[pair] = payload.field_ctx_cache_entries.get(pair) or Ctx(
                    pair[0].context, None, fa
                )
                state.record_object_attr_field(pair[0], pair[1])

        def _on_dynamic_attr_written(added):
            for obj in added:
                state._activate_dynamic_attr_obj(obj)

        def _on_protocol_fields(added):
            for key_pf in added:
                for callback in state._protocol_field_listeners.pop(key_pf, ()):
                    callback()

        def _on_length_mutated_lists(added):
            for list_obj in added:
                state.dependencies.notify_growth(("list-length-mutated", list_obj))

        def _on_sequence_copy_sources(added):
            for seq_obj, entries in added.items():
                for src_entry in entries:
                    src_scope, src_context, src_var, _elem_var = src_entry
                    src_ctx = state.get_variable(src_scope, src_context, src_var)
                    state.dependencies.subscribe(
                        ("hydrated-seq-copy", seq_obj, src_entry),
                        (src_ctx,),
                        lambda s=seq_obj: state.sync_sequence_copy_sources(s),
                        run_initial=False,
                    )
                state.sync_sequence_copy_sources(seq_obj)

        def _on_class_variants(added):
            for cls_obj in added:
                state.notify_class_variants_growth(cls_obj)

        def _on_class_hierarchy_bases(added):
            if self.solver.class_hierarchy is None:
                return
            for cls_obj, bases in added.items():
                if self.solver.class_hierarchy.has_class(cls_obj):
                    self.solver.class_hierarchy.update_bases(cls_obj, list(bases))
                else:
                    self.solver.class_hierarchy.add_class(cls_obj, list(bases))

        applied_facts = state.facts.hydrate(
            payload.fact_delta,
            mark_hydrated=is_summary_solver,
            summary_mode=is_summary_solver,
            on_hydrate={
                "field_accesses": _on_field_accesses,
                "dynamic_attr_written": _on_dynamic_attr_written,
                "populated_protocol_fields": _on_protocol_fields,
                "length_mutated_lists": _on_length_mutated_lists,
                "sequence_copy_sources": _on_sequence_copy_sources,
                "class_variants": _on_class_variants,
                "effective_base_sequences": lambda _added: state._builtin_base_name_cache.clear(),
                "class_hierarchy_bases": _on_class_hierarchy_bases,
                "constraint_definitions": self.restore_definitions,
            },
        )
        self.restore_namespaces(applied_facts)
        added_seq_indices = applied_facts.get("sequence_copy_indices")
        if added_seq_indices:
            added_seq_sources = applied_facts.get("sequence_copy_sources") or {}
            for seq_obj in added_seq_indices:
                if seq_obj not in added_seq_sources:
                    state.sync_sequence_copy_sources(seq_obj)
        return applied_facts

    def restore_definitions(self, definitions):
        """Restore watchers not indexed by a trigger variable."""
        solver = self.solver
        for scope, context, constraint in definitions:
            solver.state._index_constraint_definition(scope, context, constraint)
            if isinstance(constraint, (AwaitConstraint, RaiseConstraint)):
                solver.calls.on_new_constraint(solver, scope, context, constraint)
            elif (
                isinstance(constraint, AllocConstraint)
                and constraint.alloc_site.kind is AllocKind.MODULE
                and isinstance(constraint.alloc_site.stmt, ImportModule)
                and constraint.alloc_site.stmt.is_star
            ):
                solver.dynamic._watch_star_exports(scope, context, constraint)

    def restore_namespaces(self, facts):
        manager = self.solver.builtin_manager
        if manager is not None:
            for scope, namespace in facts.get("module_globals_dicts", {}).items():
                manager.get_handler().connect_module_namespace(scope, namespace)

    def restore_bindings(self, facts):
        solver = self.solver
        for obj, reads in facts.get("class_reassignment_accesses", {}).items():
            solver.attributes.resolver.connect_reassigned_class_accesses(solver, obj, reads)
        if not solver._is_summary_solver:
            for table, restore in self._rules:
                for args in facts.get(table.name, ()):
                    restore(*args)

    def restore_class_accesses(self, facts, payload):
        """Refresh only bindings that gained candidates outside their SCC."""
        solver = self.solver
        state = solver.state
        for binding, reads in facts.get(self._class_accesses.name, {}).items():

            def refresh(reads=reads):
                for read in reads:
                    solver.attributes.resolver.apply_instance_access(solver, *read)

            old = payload.pfg_node_pts.get(binding, state._empty_pts)
            state.dependencies.subscribe_once_nonempty(
                ("hydrated-class-reads", payload.scc_uid, binding),
                (binding,),
                refresh,
                already_nonempty=bool(state.get_points_to(binding) - old),
            )

    def restore_constraint(self, scope, trigger, constraint):
        """Restore secondary sources; the solver already indexes the trigger."""
        solver = self.solver
        state = solver.state
        context = scope.context

        def variable(var):
            return state.get_variable(scope, context, var)

        def refresh():
            solver.processor.handle_constraint(
                solver, trigger, scope, constraint, state.get_points_to(trigger)
            )

        if isinstance(constraint, AttrWriteConstraint):
            if getattr(constraint.attr, "name", constraint.attr) == "__dict__":
                solver.attributes.handle_constraint(
                    solver, trigger, scope, constraint, state.get_points_to(trigger)
                )
        elif isinstance(constraint, LoadSubscrConstraint):
            state.dependencies.subscribe(
                ("hydrated-load-subscr-base", scope, context, constraint),
                (variable(constraint.base),),
                refresh,
                run_initial=False,
            )
        elif isinstance(constraint, BaseResolutionConstraint):
            base = variable(constraint.base)
            state.dependencies.subscribe(
                ("hydrated-base-res", constraint.owner, constraint.position, base),
                (base,),
                lambda: solver.processor.handle_new_constraint(solver, scope, constraint),
                run_initial=False,
            )
        elif isinstance(constraint, SuperResolveConstraint):
            sources = [trigger]
            for var in (constraint.class_var, constraint.instance_var):
                if var is not None:
                    sources.append(variable(var))
            state.dependencies.subscribe(
                ("hydrated-super", scope, constraint),
                sources,
                refresh,
                run_initial=False,
            )
        elif isinstance(constraint, CallConstraint):
            self._restore_call(scope, trigger, constraint)

    def _restore_call(self, scope, trigger, call):
        state = self.solver.state
        args = (*call.args, *(arg for _, arg in call.kwargs))
        replay = (scope, call.call_site) in self._live_calls or any(
            name is None for name, _ in call.kwargs
        )
        if not args and not replay:
            return

        def refresh():
            targets = state.get_points_to(trigger)
            if targets:
                self.solver._apply_call(scope, trigger, call, targets)

        sources = tuple(
            dict.fromkeys(state.get_variable(scope, scope.context, arg) for arg in args)
        )
        state.dependencies.subscribe(
            ("hydrated-call-args", scope, call), sources, refresh, run_initial=replay
        )
