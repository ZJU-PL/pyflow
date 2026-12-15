"""Lazy module resolution, SCC summary hydration, and module materialization."""

from __future__ import annotations

import logging
from collections import deque
from typing import Any

from pyflow.analysis.alias.kcfa.ir import IRModule
from pyflow.ir.canonical import ImportModule

from ..constraints import (
    AllocConstraint,
    AttrWriteConstraint,
    AwaitConstraint,
    BaseResolutionConstraint,
    CallConstraint,
    Constraint,
    LoadSubscrConstraint,
    RaiseConstraint,
    SuperResolveConstraint,
)
from ..context import AbstractContext, Ctx, Scope
from ..object import AllocKind, AllocSite, BuiltinFunctionObject, BuiltinMethodObject, ModuleObject
from ..pointer_flow_graph import NormalNode
from ..points_to_set import PointsToSet
from ..unknown_tracker import UnknownKind
from ..variable import Variable, VariableKind

logger = logging.getLogger(__name__)


class _SolverModulesMixin:
    """Lazy module resolution, SCC summary hydration, and module materialization."""

    MAX_LAZY_MODULES = 150

    def resolve_module_by_name(self, name: str):
        """Return the module IR for dotted ``name``, loading it if necessary."""
        graph = self.state.scope_manager.module_graph
        existing = None
        for node in graph.nodes:
            if node.get_qualname() == name:
                existing = node
                break
        if existing is None:
            candidate = self.state.scope_manager.get_module(name)
            if isinstance(candidate, IRModule):
                existing = candidate
        if existing is not None:
            if existing in self._lazy_expanded_modules or bool(
                getattr(graph, "succs", {}).get(existing)
            ):
                return existing
            had_succs = bool(getattr(graph, "succs", {}).get(existing))
            expanded = self._lazy_load_module(name)
            target_mod = expanded if expanded is not None else existing
            if not had_succs and bool(getattr(graph, "succs", {}).get(target_mod)):
                self._refresh_reexpanded_module(target_mod)
            return target_mod
        return self._lazy_load_module(name)

    def _refresh_reexpanded_module(self, module_ir) -> None:
        self._shared_module_summaries.pop(module_ir, None)
        self._hydrated_summaries.pop(module_ir, None)
        if self.ir_translator is not None:
            self.ir_translator._scope_constraints.pop(module_ir, None)
        self._synced_ssa_scopes.discard(module_ir)
        mod_obj = self._module_objects.get(module_ir)
        if mod_obj is None:
            return
        ctx_scope = self.state.get_internal_scope(mod_obj)
        if ctx_scope is None or self.ir_translator is None:
            return
        for constraint in self.ir_translator.translate_module(module_ir):
            self.add_constraint(ctx_scope, ctx_scope.context, constraint)

    def _lower_lazy_module(self, module: IRModule) -> None:
        """Run the prerequisite single-pass lowering for an on-demand module."""
        if self.state.scope_manager.get_ir(module, "canonical_ir") is not None:
            return
        try:
            from pyflow.analysis.alias.kcfa.world.world import World

            analysis_manager = getattr(World(), "analysis_manager", None)
        except Exception:
            analysis_manager = None
        if analysis_manager is None:
            return
        analysis_manager.analysis("lower", module)

    def _lazy_load_module(self, name: str):
        """Best-effort load of a module reached only through a dynamic import.

        Resolves the requested module, performs a bounded transitive BFS over its
        dependencies (and lightweight ancestor package ``__init__.py`` modules)
        so dynamic imports such as plugin packages or fallback extractors carry
        complete module graphs and IR.
        """
        if getattr(self, "_lazy_modules_loaded", 0) >= self.MAX_LAZY_MODULES:
            return None
        try:
            from pyflow.analysis.alias.kcfa.world.world import World

            world = World()
            resolved = world.namespace_manager.resolve_import(name)
        except Exception:
            return None
        if resolved is None:
            return None
        namespace, path = resolved
        scope_manager = self.state.scope_manager
        try:
            target_module = scope_manager.add_module(namespace, path)
        except Exception:
            return None
        if not isinstance(target_module, IRModule):
            return None

        graph = scope_manager.module_graph
        already_graphed = target_module in graph.nodes
        if not already_graphed:
            self._lazy_modules_loaded = getattr(self, "_lazy_modules_loaded", 0) + 1
            graph.add_node(target_module)
        self._lazy_expanded_modules.add(target_module)
        try:
            self._lower_lazy_module(target_module)
        except Exception:
            return None

        max_depth = getattr(getattr(world, "config", None), "import_level", -1)
        bfs_queue = deque([(namespace, target_module, 0)])
        visited = {target_module}

        # Register ancestor packages (e.g. ``pkg``, ``pkg.sub``) in the module
        # graph; enqueue only compact packages so star-reexport barrels don't
        # exhaust MAX_LAZY_MODULES for unrelated submodules.
        parts = name.split(".")
        for end_idx in range(1, len(parts)):
            if getattr(self, "_lazy_modules_loaded", 0) >= self.MAX_LAZY_MODULES:
                break
            pkg_name = ".".join(parts[:end_idx])
            try:
                pkg_res = world.namespace_manager.resolve_import(pkg_name)
            except Exception:
                pkg_res = None
            if pkg_res is None:
                continue
            pkg_ns, pkg_path = pkg_res
            try:
                pkg_mod = scope_manager.add_module(pkg_ns, pkg_path)
            except Exception:
                continue
            if not isinstance(pkg_mod, IRModule):
                continue
            if pkg_mod not in graph.nodes:
                self._lazy_modules_loaded = getattr(self, "_lazy_modules_loaded", 0) + 1
                graph.add_node(pkg_mod)
            try:
                self._lower_lazy_module(pkg_mod)
            except Exception:
                continue
            if pkg_mod not in visited:
                pkg_imports = scope_manager.get_ir(pkg_mod, "imports") or ()
                if len(pkg_imports) <= 24:
                    visited.add(pkg_mod)
                    bfs_queue.append((pkg_ns, pkg_mod, 0))

        while bfs_queue:
            cur_ns, cur_mod, depth = bfs_queue.popleft()
            if max_depth >= 0 and depth >= max_depth:
                continue
            try:
                imports = scope_manager.get_ir(cur_mod, "imports") or ()
            except Exception:
                imports = ()
            for stmt in imports:
                try:
                    dependency = world.namespace_manager.get_import(cur_ns, stmt)
                except Exception:
                    continue
                if dependency is None:
                    continue
                dep_ns, dep_path = dependency
                dep_known = scope_manager.get_module(dep_ns.to_str())
                if (
                    dep_known is None
                    and getattr(self, "_lazy_modules_loaded", 0) >= self.MAX_LAZY_MODULES
                ):
                    continue
                try:
                    dep_module = scope_manager.add_module(dep_ns, dep_path)
                except Exception:
                    continue
                if not isinstance(dep_module, IRModule):
                    continue
                if dep_module not in graph.nodes:
                    self._lazy_modules_loaded = getattr(self, "_lazy_modules_loaded", 0) + 1
                    graph.add_node(dep_module)
                if scope_manager.get_ir(dep_module, "canonical_ir") is None:
                    try:
                        self._lower_lazy_module(dep_module)
                    except Exception:
                        continue
                try:
                    graph.add_edge(cur_mod, stmt, dep_module)
                except Exception:
                    continue
                if dep_module not in visited:
                    visited.add(dep_module)
                    bfs_queue.append((dep_ns, dep_module, depth + 1))

        self._cached_module_sccs = None
        return target_module

    def _get_module_sccs(self):
        graph = self.state.scope_manager.module_graph
        nodes = getattr(graph, "nodes", ()) or ()
        succs = getattr(graph, "succs", {}) or {}
        sig = (len(nodes), sum(len(v) for v in succs.values()))
        if self._cached_module_sccs is None or self._cached_module_graph_sig != sig:
            from ..module_analysis import compute_module_sccs

            self._cached_module_sccs = compute_module_sccs(graph)
            self._cached_module_graph_sig = sig
        return self._cached_module_sccs

    def _reregister_hydrated_dependencies(
        self,
        c_scope: "Scope",
        trigger_var: "Ctx[Any]",
        constraint: "Constraint",
    ) -> None:
        """Re-attach cross-variable dependencies for hydrated SCC constraints.

        A summarized SCC's ``DependencyManager`` closures belong to the
        transient sub-solver and are discarded once extracted.  If a secondary
        input (such as ``getattr``'s attribute-name argument or a subscript base)
        later grows in the parent solver, re-attaching those subscriptions
        triggers incremental updates. Operations that also observe mutable
        keys or class registrations need an initial pass to restore those
        listeners even when argument identities do not change.
        """
        state = self.state
        context = c_scope.context
        if isinstance(constraint, AttrWriteConstraint) and (
            getattr(constraint.attr, "name", constraint.attr) == "__dict__"
        ):
            # Keys added in a sibling module need new attribute/key edges
            # even when the identities of both objects were already known.
            self.attributes.handle_constraint(
                self, trigger_var, c_scope, constraint, state.get_points_to(trigger_var)
            )
            return
        if isinstance(constraint, LoadSubscrConstraint):
            base_ctx = state.get_variable(c_scope, context, constraint.base)
            state.dependencies.subscribe(
                ("hydrated-load-subscr-base", c_scope, context, constraint),
                (base_ctx,),
                lambda c=constraint, s=c_scope, tv=trigger_var: self.processor.handle_constraint(
                    self, tv, s, c, state.get_points_to(tv)
                ),
                run_initial=False,
            )
            return
        if isinstance(constraint, BaseResolutionConstraint):
            base_ctx = state.get_variable(c_scope, context, constraint.base)
            state.dependencies.subscribe(
                ("hydrated-base-res", constraint.owner, constraint.position, base_ctx),
                (base_ctx,),
                lambda c=constraint, s=c_scope, b=base_ctx: self.processor.handle_new_constraint(
                    self, s, c
                ),
                run_initial=False,
            )
            return
        if isinstance(constraint, SuperResolveConstraint):
            sources = [trigger_var]
            if constraint.class_var is not None:
                sources.append(state.get_variable(c_scope, context, constraint.class_var))
            if constraint.instance_var is not None:
                sources.append(state.get_variable(c_scope, context, constraint.instance_var))
            state.dependencies.subscribe(
                ("hydrated-super", c_scope, constraint),
                sources,
                lambda c=constraint, s=c_scope, tv=trigger_var: self.processor.handle_constraint(
                    self, tv, s, c, state.get_points_to(tv)
                ),
                run_initial=False,
            )
            return
        if isinstance(constraint, CallConstraint):
            watch = [state.get_variable(c_scope, context, arg) for arg in constraint.args]
            watch.extend(state.get_variable(c_scope, context, arg) for _, arg in constraint.kwargs)
            restore_listeners = not self._is_summary_solver and (
                any(name is None for name, _ in constraint.kwargs)
                or any(
                    (isinstance(obj, BuiltinFunctionObject) and obj.function_name == "vars")
                    or (
                        isinstance(obj, BuiltinMethodObject)
                        and obj.method_name in {"update", "__subclasses__"}
                    )
                    for obj in state.get_points_to(trigger_var)
                )
            )
            if not watch and not restore_listeners:
                return
            state.dependencies.subscribe(
                ("hydrated-call-args", c_scope, constraint),
                tuple(dict.fromkeys(watch)),
                lambda c=constraint, s=c_scope, tv=trigger_var: (
                    None
                    if state.get_points_to(tv).is_empty()
                    else self._apply_call(s, tv, c, state.get_points_to(tv))
                ),
                run_initial=restore_listeners,
            )

    def _apply_module_summary(self, summary, context: "AbstractContext") -> "ModuleObject":
        """Hydrate a pre-solved module summary and its SCC state into this solver."""
        module_ir = summary.module_ir
        if module_ir is not None and module_ir in self._hydrated_summaries:
            existing = self._module_objects.get(module_ir)
            if existing is not None:
                return existing

        is_summary_solver = getattr(self, "_is_summary_solver", False)

        mod_obj = summary.canonical_module_obj
        if mod_obj is None:
            empty_ctx = self.context_selector.empty_context() if self.context_selector else context
            mod_obj = ModuleObject(
                empty_ctx,
                AllocSite.from_ir_node(module_ir, AllocKind.MODULE),
                module_ir,
            )
        mod_scope = summary.module_scope
        if mod_scope is None and module_ir is not None:
            empty_ctx = self.context_selector.empty_context() if self.context_selector else context
            mod_scope = Scope.new(mod_obj, None, empty_ctx, module_ir, None)

        if module_ir is not None:
            self._hydrated_summaries[module_ir] = summary
            self._modules.add(module_ir)
            self._module_objects[module_ir] = mod_obj
        if mod_scope is not None:
            self.state.set_internal_scope(mod_obj, mod_scope)
            if module_ir is not None and getattr(module_ir, "get_qualname", lambda: "")() == "sys":
                self._flush_pending_sys_modules()

        payload = summary.scc_payload
        if payload is not None:
            for dep_ir in payload.imported_modules:
                if dep_ir is not module_ir and dep_ir not in self._hydrated_summaries:
                    dep_summary = self._shared_module_summaries.get(dep_ir)
                    if dep_summary is not None:
                        self._apply_module_summary(dep_summary, context)

        if payload is None:
            if mod_scope is not None:
                for var_name, pts in summary.exports.items():
                    cvar = self.state.get_variable(
                        mod_scope,
                        mod_scope.context,
                        Variable(var_name, VariableKind.GLOBAL),
                    )
                    self.state.set_points_to(cvar, pts)
                    self.state.set_points_to(self.state.normal_node(cvar), pts)
            return mod_obj

        if payload.scc_uid in self._hydrated_scc_ids:
            return mod_obj
        self._hydrated_scc_ids.add(payload.scc_uid)

        self._hydrate_scc_payload(
            payload,
            summary=summary,
            module_ir=module_ir,
            is_summary_solver=is_summary_solver,
            handle_closability=True,
        )
        return mod_obj

    def _hydrate_scc_payload(
        self,
        payload,
        *,
        summary,
        module_ir,
        is_summary_solver: bool,
        handle_closability: bool,
    ) -> None:
        track_hydrated = is_summary_solver
        state = self.state
        arena = state.arena
        empty_pts = state._empty_pts
        env = state._env
        normal_nodes = state._normal_nodes
        pfg_succs = state.pointer_flow_graph.succs
        constraints_by_var = state.constraints._by_variable
        deps_by_source = state.dependencies._by_source
        heap_regs = state._heap.heap
        field_ctx_cache = state._field_ctx_cache
        points_to_rel = state._points_to_rel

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
            if self.class_hierarchy is None:
                return
            for cls_obj, bases in added.items():
                if self.class_hierarchy.has_class(cls_obj):
                    self.class_hierarchy.update_bases(cls_obj, list(bases))
                else:
                    self.class_hierarchy.add_class(cls_obj, list(bases))

        def _on_constraint_definitions(added):
            for c_scope, c_context, constraint in added:
                state._index_constraint_definition(c_scope, c_context, constraint)
                if isinstance(constraint, (AwaitConstraint, RaiseConstraint)):
                    # Restore watchers for awaitables and exception causes
                    # supplied by a different SCC.
                    self.calls.on_new_constraint(self, c_scope, c_context, constraint)
                if (
                    isinstance(constraint, AllocConstraint)
                    and constraint.alloc_site.kind is AllocKind.MODULE
                    and isinstance(constraint.alloc_site.stmt, ImportModule)
                    and constraint.alloc_site.stmt.is_star
                ):
                    self.dynamic._watch_star_exports(c_scope, c_context, constraint)

        applied_facts = state.facts.hydrate(
            payload.fact_delta,
            mark_hydrated=track_hydrated,
            summary_mode=is_summary_solver,
            on_hydrate={
                "field_accesses": _on_field_accesses,
                "traceback_sources": state._connect_traceback_sources,
                "dynamic_attr_written": _on_dynamic_attr_written,
                "populated_protocol_fields": _on_protocol_fields,
                "length_mutated_lists": _on_length_mutated_lists,
                "sequence_copy_sources": _on_sequence_copy_sources,
                "class_variants": _on_class_variants,
                "effective_base_sequences": lambda _added: state._builtin_base_name_cache.clear(),
                "class_hierarchy_bases": _on_class_hierarchy_bases,
                "constraint_definitions": _on_constraint_definitions,
            },
        )
        if self.builtin_manager is not None:
            for module_scope, namespace in applied_facts.get("module_globals_dicts", {}).items():
                self.builtin_manager.get_handler().connect_module_namespace(module_scope, namespace)
        added_seq_indices = applied_facts.get("sequence_copy_indices")
        if added_seq_indices:
            added_seq_sources = applied_facts.get("sequence_copy_sources") or {}
            for seq_obj in added_seq_indices:
                if seq_obj not in added_seq_sources:
                    state.sync_sequence_copy_sources(seq_obj)

        bucket_groups = (payload.var_reg_buckets,)
        if not is_summary_solver and payload.query_var_reg_buckets:
            bucket_groups = (payload.var_reg_buckets, payload.query_var_reg_buckets)
        has_prebuilt_buckets = bool(payload.var_reg_buckets) or not payload.scope_vars
        for bucket_list in bucket_groups:
            for reg_bucket_key, reg_entries in bucket_list:
                existing_bucket = heap_regs.get(reg_bucket_key)
                if existing_bucket is None:
                    heap_regs[reg_bucket_key] = dict(reg_entries)
                else:
                    for reg_name_key, cvar in reg_entries.items():
                        if reg_name_key not in existing_bucket:
                            existing_bucket[reg_name_key] = cvar

        arena_matches = payload.arena is arena
        item_groups = (
            (payload.scope_vars, False),
            (payload.heap_fields, True),
        )
        if not is_summary_solver and payload.query_scope_vars:
            item_groups = (
                *item_groups,
                (payload.query_scope_vars, False),
            )

        super_mask = arena.super_mask
        has_super_vars = bool(payload.fact_delta.get("super_vars"))
        has_proto_listeners = bool(state._protocol_field_listeners)
        for items, is_heap_fields in item_groups:
            if not items:
                continue
            if not has_prebuilt_buckets and not is_heap_fields:
                for cvar in items:
                    content = cvar.content
                    if type(content) is Variable:
                        reg_bucket_key = (
                            (cvar.scope.module,)
                            if content.kind == VariableKind.GLOBAL
                            else (cvar.context, cvar.scope)
                        )
                        reg_name_key = (
                            content.name
                            if content.ssa_version is None
                            else (content.name, content.ssa_version)
                        )
                        reg_bucket = heap_regs.get(reg_bucket_key)
                        if reg_bucket is None:
                            heap_regs[reg_bucket_key] = {reg_name_key: cvar}
                        elif reg_name_key not in reg_bucket:
                            reg_bucket[reg_name_key] = cvar

            can_bulk = (
                arena_matches
                and not (is_heap_fields and has_proto_listeners)
                and env.keys().isdisjoint(items)
                and normal_nodes.keys().isdisjoint(items)
                and (not deps_by_source or deps_by_source.keys().isdisjoint(items))
                and (not constraints_by_var or constraints_by_var.keys().isdisjoint(items))
            )
            if can_bulk:
                env.update(items)
                if track_hydrated:
                    points_to_rel.record_hydrated_batch(items)
                continue

            for cvar, pts in items.items():
                if not arena_matches and pts.arena is not arena:
                    pts = pts.rebase(arena)
                if super_mask and not has_super_vars and (pts.objs_mask & super_mask):
                    state._super_vars.add(cvar)

                old_pts = env.get(cvar, empty_pts)
                if old_pts is pts:
                    if track_hydrated:
                        points_to_rel.record_hydrated_baseline(cvar, pts)
                    continue
                if old_pts is empty_pts:
                    diff = pts
                else:
                    diff = pts - old_pts
                if track_hydrated:
                    points_to_rel.record_hydrated_baseline(cvar, pts)
                if diff.is_empty():
                    continue

                node = normal_nodes.get(cvar)
                if node is None:
                    has_listeners = bool(constraints_by_var.get(cvar)) or bool(
                        deps_by_source.get(cvar)
                    )
                else:
                    has_listeners = (
                        bool(pfg_succs.get(node))
                        or bool(constraints_by_var.get(cvar))
                        or bool(deps_by_source.get(cvar))
                        or bool(deps_by_source.get(node))
                    )
                if not has_listeners and old_pts is empty_pts and node is None:
                    env[cvar] = pts
                    if is_heap_fields and has_proto_listeners:
                        state._notify_field_population(cvar.content)
                elif not has_listeners:
                    state.set_points_to(cvar, diff)
                    if node is not None:
                        state.set_points_to(node, diff)
                else:
                    if node is None:
                        node = state.normal_node(cvar)
                    state._worklist.add((getattr(cvar, "scope", None), node, diff))

        for obj, reads in applied_facts.get("class_reassignment_accesses", {}).items():
            self.attributes.resolver.connect_reassigned_class_accesses(self, obj, reads)

        if not is_summary_solver:
            if self.builtin_manager is not None:
                for owner, ctx, view in applied_facts.get("summary_namespace_views", ()):
                    self.builtin_manager.get_handler().connect_attribute_mapping(
                        owner, ctx, view.instance, view
                    )
                for owner, container, probe in applied_facts.get("summary_key_comparisons", ()):
                    self.builtin_manager.get_handler().watch_key_comparisons(
                        owner, container, probe
                    )
            for owner, name, offset in applied_facts.get("summary_default_slots", ()):
                self.calls.call_service._runtime_default_slot(self, owner, name, offset)
            # An isolated summary cannot rule out defaults supplied by other
            # imported modules. Repeat signature checks in the composed state.
            for caller, ctx, call, callee in applied_facts.get("summary_default_calls", ()):
                self._apply_call(
                    caller,
                    state.get_variable(caller, ctx, call.callee),
                    call,
                    PointsToSet.singleton(callee, arena=arena),
                )
            if payload.pfg_node_pts:
                for node, pts in payload.pfg_node_pts.items():
                    if not arena_matches and pts.arena is not arena:
                        pts = pts.rebase(arena)
                    old_pts = env.get(node, empty_pts)
                    if old_pts is pts:
                        continue
                    diff = pts if old_pts is empty_pts else (pts - old_pts)
                    if diff.is_empty():
                        continue
                    raw_node = node.var if isinstance(node, NormalNode) else node
                    has_listeners = (
                        bool(pfg_succs.get(node))
                        or bool(constraints_by_var.get(raw_node))
                        or bool(deps_by_source.get(raw_node))
                        or bool(deps_by_source.get(node))
                    )
                    if not has_listeners and old_pts is empty_pts:
                        env[node] = pts
                    elif not has_listeners:
                        state.set_points_to(node, diff)
                    else:
                        state._worklist.add((None, node, diff))

            for base_obj, r_scope, r_ctx, target_ctx in payload.dynamic_attr_readers:
                state.register_dynamic_attr_reader(r_scope, r_ctx, base_obj, target_ctx)

            # Other imported modules may have added class members before
            # this reader was hydrated, or may add them later. Rebuild the
            # instance lookup only for bindings that gain new candidates.
            for binding, reads in applied_facts.get("summary_class_accesses", {}).items():

                def refresh(reads=reads):
                    for read in reads:
                        self.attributes.resolver.apply_instance_access(self, *read)

                old = payload.pfg_node_pts.get(binding, empty_pts)
                state.dependencies.subscribe_once_nonempty(
                    ("hydrated-class-reads", payload.scc_uid, binding),
                    (binding,),
                    refresh,
                    already_nonempty=bool(state.get_points_to(binding) - old),
                )

            for edge in payload.call_edges:
                state.call_graph.add_edge(edge)

            for c_scope, trigger_var, constraint in payload.constraints:
                state.constraints.add(c_scope, trigger_var, constraint)
                self._summarized_constraints.add((c_scope, constraint))
                self._reregister_hydrated_dependencies(c_scope, trigger_var, constraint)

            for site in applied_facts.get("deferred_summary_calls", ()):
                self._summarized_constraints.discard(site)
                self._unresolved_calls.add(site)

            for edge in payload.pfg_edges:
                if payload.fixpoint_complete or (
                    isinstance(edge.source, NormalNode) and isinstance(edge.target, NormalNode)
                ):
                    # Remember even empty sources. Otherwise a later payload
                    # can bulk-insert their first values without notifying
                    # the already hydrated outgoing edges.
                    if isinstance(edge.source, NormalNode):
                        normal_nodes.setdefault(edge.source.var, edge.source)
                    state._add_points_flow_edge(edge)

            for kind, loc, msg, ctx_str in payload.unknown_records:
                self._unknown_tracker.record(kind, loc, msg, context=ctx_str)

            for var, reasons in payload.incomplete_variables.items():
                for reason in reasons:
                    self.mark_semantic_incomplete(
                        variables=(var,),
                        kind=reason["kind"],
                        message=reason["message"],
                    )

            for sc, reasons in payload.incomplete_scopes.items():
                for reason in reasons:
                    self.mark_semantic_incomplete(
                        scopes=(sc,),
                        kind=reason["kind"],
                        message=reason["message"],
                    )

            for reason in payload.global_incomplete_reasons:
                self.mark_semantic_incomplete(
                    kind=reason["kind"],
                    message=reason["message"],
                )

        for g_scope, g_context, g_constraint in payload.guard_constraints:
            self._apply_guard_narrow(g_scope, g_context, g_constraint)

        if not payload.semantic_complete:
            self._semantic_complete = False
        if not payload.frontend_complete:
            self.mark_frontend_incomplete()

        if handle_closability:
            if not payload.fixpoint_complete:
                if not is_summary_solver:
                    budget_msg = (
                        f"module summary for {summary.module_name} did not converge "
                        "within summary budget"
                    )
                    self.mark_semantic_incomplete(
                        variables=tuple(payload.incomplete_budget_vars),
                        scopes=tuple(payload.all_scopes),
                        kind=UnknownKind.SOLVER_BUDGET.value,
                        message=budget_msg,
                    )
                    # An unfinished module can still mutate an imported
                    # object also used by a sibling. Resolve these scopes
                    # after all entry imports, regardless of hydration order.
                    self.register_post_fixpoint_check(
                        lambda: self._mark_truncated_import_effects(
                            module_ir, payload.imported_modules, budget_msg
                        )
                    )
                if module_ir is not None:
                    self._non_closable_modules.add(module_ir)
                for scc_mod_obj in payload.fact_delta.get("internal_scopes", {}):
                    if isinstance(scc_mod_obj, ModuleObject):
                        self._non_closable_modules.add(scc_mod_obj.ir)
            else:
                self._closed_function_summaries.update(payload.closed_functions)

    def _mark_truncated_import_effects(self, module_ir, imported_modules, message):
        graph = self.state.scope_manager.module_graph
        pending = [module_ir, *imported_modules]
        seen = set()
        scopes = set()
        while pending:
            module = pending.pop()
            if module is None or module in seen:
                continue
            seen.add(module)
            pending.extend(graph.succs.get(module, ()))
            obj = self._module_objects.get(module)
            if obj is not None:
                scope = self.state.get_internal_scope(obj)
                if scope is not None:
                    scopes.add(scope)
        if scopes:
            self.mark_semantic_incomplete(
                scopes=scopes, kind=UnknownKind.SOLVER_BUDGET.value, message=message
            )

    def materialize_module(
        self,
        scope: "Scope",
        context: "AbstractContext",
        module_ir,
        alloc_site: AllocSite,
    ) -> "ModuleObject":
        """Create (once) the ``ModuleObject`` for an already-loaded module IR.

        Shared by static imports and by ``importlib.import_module``, which
        reaches the same module without an ``IRImport`` statement.
        """
        if module_ir in self._module_objects:
            return self._module_objects[module_ir]

        if getattr(self.config, "modular_summaries", True):
            summary = self._shared_module_summaries.get(module_ir)
            if summary is not None:
                return self._apply_module_summary(summary, context)

            if module_ir not in self._active_scc and module_ir not in self._solving_modules:
                sccs, mod_to_scc = self._get_module_sccs()
                scc_idx = mod_to_scc.get(module_ir)
                scc_modules = sccs[scc_idx] if scc_idx is not None else (module_ir,)
                if module_ir not in self._active_scc:
                    from ..module_analysis import solve_dependency_scc

                    empty_ctx = (
                        self.context_selector.empty_context()
                        if self.context_selector is not None
                        else context
                    )
                    scc_uid = tuple(m.get_qualname() for m in scc_modules)
                    solved_summaries = solve_dependency_scc(
                        parent_solver=self,
                        trigger_module_ir=module_ir,
                        scc_modules=scc_modules,
                        scc_uid=scc_uid,
                        empty_context=empty_ctx,
                    )
                    self._shared_module_summaries.update(solved_summaries)
                    summary = self._shared_module_summaries.get(module_ir)
                    if summary is not None:
                        return self._apply_module_summary(summary, context)

        self._modules.add(module_ir)
        module_ctx = (
            self.context_selector.empty_context() if self.context_selector is not None else context
        )
        mod_alloc_site = AllocSite.from_ir_node(module_ir, AllocKind.MODULE)
        module_obj = ModuleObject(module_ctx, mod_alloc_site, module_ir)
        self._module_objects[module_ir] = module_obj

        ctx_scope = Scope.new(module_obj, None, module_ctx, module_ir, None)

        self.state.set_internal_scope(module_obj, ctx_scope)
        if getattr(module_ir, "get_qualname", lambda: "")() == "sys":
            self._flush_pending_sys_modules()
        for msg in self._truncated_project_imports.get(module_ir, ()):
            self.mark_semantic_incomplete(
                scopes=(ctx_scope,),
                kind=UnknownKind.IMPORT_DEPTH.value,
                message=msg,
            )
        for msg in self._unresolved_project_imports.get(module_ir, ()):
            self.mark_semantic_incomplete(
                scopes=(ctx_scope,),
                kind=UnknownKind.IMPORT_NOT_FOUND.value,
                message=msg,
            )
        self.initialize_builtins(ctx_scope, module_ctx)

        # translate the IRs in the imported module
        for constraint in self.ir_translator.translate_module(module_ir, alloc_site.stmt):
            self.add_constraint(ctx_scope, module_ctx, constraint)

        return module_obj
