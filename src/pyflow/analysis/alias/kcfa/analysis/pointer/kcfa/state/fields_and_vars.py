"""Dynamic attribute wiring, points-to updates, field access, variable resolution, and closures."""

from __future__ import annotations

from collections import deque
from typing import (
    Any,
    Callable,
    Deque,
    Dict,
    FrozenSet,
    Hashable,
    Iterable,
    List,
    Optional,
    Set,
    TYPE_CHECKING,
    Union,
)

from pyflow.analysis.alias.kcfa.ir.canonical import IRScopeGraph
from pyflow.analysis.alias.kcfa.ir.ir_statements import IRClass, IRFunc, IRImport, IRModule

from ..context import AbstractContext, Ctx, Scope
from ..heap_model import Field, FieldKind, dynamic_attr, elem_only, key
from ..object import (
    AbstractObject,
    CoroutineObject,
    FunctionObject,
    GeneratorObject,
    ListObject,
    MethodObject,
    TupleObject,
)
from ..pointer_flow_graph import NormalNode, PointerFlowEdge, PointerFlowKind, PointerFlowNode
from ..points_to_set import PointsToSet
from ..variable import FieldAccess, Variable, VariableKind

if TYPE_CHECKING:
    from pyflow.analysis.alias.kcfa.world.scope_manager import ScopeManager

from .structures import (
    AttributePresence,
    _BUILTIN_METHODS_BY_TYPE,
    _DYNAMIC_ATTR_FIELD,
    _EMPTY_BUILTIN_METHODS,
    _PROTOCOL_HOOK_FIELDS,
)


class _FieldsAndVarsStateMixin:
    """Dynamic attribute wiring, points-to updates, field access, variable resolution, and closures."""

    def _notify_field_population(self, fa: FieldAccess) -> None:
        fld = fa.field
        if fld == _DYNAMIC_ATTR_FIELD:
            self._activate_dynamic_attr_obj(fa.obj)
        elif fld in _PROTOCOL_HOOK_FIELDS:
            key = (fa.obj, fld)
            if key not in self._populated_protocol_fields:
                self._populated_protocol_fields.add(key)
            listeners = self._protocol_field_listeners.pop(key, ())
            for callback in listeners:
                callback()

    def _activate_dynamic_attr_obj(
        self,
        obj: "AbstractObject",
        dynamic_field: Optional[Ctx[FieldAccess]] = None,
    ) -> None:
        if obj in self._dynamic_attr_written and not self._pending_dynamic_attr_readers.get(obj):
            return
        self._dynamic_attr_written.add(obj)
        pending = self._pending_dynamic_attr_readers.pop(obj, ())
        if not pending:
            return
        if dynamic_field is None:
            r_scope, r_ctx, _ = pending[0]
            dynamic_field = self.raw_field(r_scope, r_ctx, obj, _DYNAMIC_ATTR_FIELD)
        for _r_scope, _r_ctx, target_ctx in pending:
            self._add_var_points_flow(dynamic_field, target_ctx)

    def register_dynamic_attr_reader(
        self,
        scope: "Scope",
        context: "AbstractContext",
        base_obj: "AbstractObject",
        target_ctx: Ctx[Any],
    ) -> None:
        if base_obj in self._dynamic_attr_written:
            dynamic_field = self.raw_field(scope, context, base_obj, _DYNAMIC_ATTR_FIELD)
            self._add_var_points_flow(dynamic_field, target_ctx)
        else:
            self._pending_dynamic_attr_readers[base_obj].append((scope, context, target_ctx))

    def activate_dynamic_attr_writer(
        self,
        scope: "Scope",
        context: "AbstractContext",
        base_obj: "AbstractObject",
    ) -> Ctx[FieldAccess]:
        dynamic_field = self.raw_field(scope, context, base_obj, _DYNAMIC_ATTR_FIELD)
        self._activate_dynamic_attr_obj(base_obj, dynamic_field)
        return dynamic_field

    def register_dynamic_attr_wildcard_reader(
        self,
        base_obj: "AbstractObject",
        target_ctx: Ctx[Any],
    ) -> None:
        """Forward all existing and future non-dunder writes on ``base_obj`` to ``getattr(obj, dyn)``."""
        readers = self._dynamic_attr_wildcard_readers[base_obj]
        if target_ctx not in readers:
            readers.append(target_ctx)
        for field_ctx in self._named_attr_writers.get(base_obj, ()):
            self._add_var_points_flow(field_ctx, target_ctx)

    def register_named_attr_writer(
        self,
        base_obj: "AbstractObject",
        field_ctx: Ctx[FieldAccess],
    ) -> None:
        """Record a non-dunder named write on ``base_obj`` and notify any wildcard ``getattr`` readers."""
        key_pair = (base_obj, field_ctx)
        if key_pair not in self._named_attr_writer_seen:
            self._named_attr_writer_seen.add(key_pair)
            self._named_attr_writers[base_obj].append(field_ctx)
        for target_ctx in self._dynamic_attr_wildcard_readers.get(base_obj, ()):
            self._add_var_points_flow(field_ctx, target_ctx)

    def is_protocol_field_populated(self, obj: "AbstractObject", field: "Field") -> bool:
        return (obj, field) in self._populated_protocol_fields

    def register_protocol_field_listener(
        self,
        obj: "AbstractObject",
        field: "Field",
        callback: Any,
    ) -> None:
        key = (obj, field)
        if key in self._populated_protocol_fields:
            callback()
            return
        self._protocol_field_listeners[key].append(callback)

    def set_points_to(self, var: Union["Ctx[Any]", "PointerFlowNode"], pts: PointsToSet) -> bool:
        """Set points-to set for variable.

        Performs union with existing points-to set.

        Args:
            var: Variable to update
            pts: Points-to set to add

        Returns:
            True if points-to set changed
        """
        if pts.arena is not self.arena:
            pts = pts.rebase(self.arena)
        old_pts = self._env.get(var)
        if old_pts is None:
            if pts.is_empty():
                return False
            if type(var) is NormalNode:
                var_pts = self._env.get(var.var)
                if var_pts is not None:
                    self._normal_nodes.setdefault(var.var, var)
                    old_pts = var_pts
        if old_pts is None:
            self._env[var] = pts
            new_pts = pts
        else:
            new_pts = old_pts.union(pts)
            if new_pts == old_pts:
                if type(var) is NormalNode and var not in self._env:
                    self._env[var] = old_pts
                return False
            self._env[var] = new_pts

        raw_var = var.var if type(var) is NormalNode else var
        if self._dirty_env_keys is not None:
            self._dirty_env_keys.add(raw_var)
        super_mask = self.arena.super_mask
        if super_mask and (new_pts.objs_mask & super_mask):
            self._super_vars.add(raw_var)

        self.dependencies.notify_growth(raw_var)
        if var is not raw_var:
            self.dependencies.notify_growth(var)
        if type(raw_var) is Ctx and type(raw_var.content) is FieldAccess:
            self._notify_field_population(raw_var.content)

        # Debug monitoring
        if self._debug_monitor and self._debug_monitor.enabled:
            diff = new_pts - old_pts if old_pts is not None else new_pts
            added_objs = [str(obj) for obj in diff]
            self._debug_monitor.record_points_to_update(
                variable_str=str(var),
                old_size=len(old_pts) if old_pts is not None else 0,
                new_size=len(new_pts),
                added_objects=added_objs,
            )

        return True

    def replace_points_to(
        self,
        var: Union["Ctx[Any]", "PointerFlowNode"],
        pts: PointsToSet,
    ) -> bool:
        """Replace a points-to value after an explicit widening step.

        Ordinary propagation is monotone and must use :meth:`set_points_to`.
        Widening changes the abstraction itself, replacing concrete objects
        with summary objects that subsume them, so it needs a distinct and
        deliberately narrow update operation.
        """
        if pts.arena is not self.arena:
            pts = pts.rebase(self.arena)
        old_pts = self._env.get(var)
        if old_pts is None and type(var) is NormalNode:
            var_pts = self._env.get(var.var)
            if var_pts is not None:
                self._normal_nodes.setdefault(var.var, var)
                old_pts = var_pts
        if old_pts is None:
            old_pts = self._empty_pts
        if pts == old_pts:
            if type(var) is NormalNode and var not in self._env and old_pts is not self._empty_pts:
                self._env[var] = old_pts
            return False
        self._env[var] = pts
        raw_var = var.var if type(var) is NormalNode else var
        if self._dirty_env_keys is not None:
            self._dirty_env_keys.add(raw_var)
        super_mask = self.arena.super_mask
        if super_mask and (pts.objs_mask & super_mask):
            self._super_vars.add(raw_var)
        self.dependencies.notify_growth(raw_var)
        if var is not raw_var:
            self.dependencies.notify_growth(var)
        if not pts.is_empty() and type(raw_var) is Ctx and type(raw_var.content) is FieldAccess:
            self._notify_field_population(raw_var.content)
        return True

    def has_field(
        self, scope: "Scope", context: "AbstractContext", obj: "AbstractObject", field: "Field"
    ) -> Optional["FieldAccess"]:
        """Check if the field access exists in the object.

        Args:
            obj: Object to query
            field: Field to query

        Returns:
            Points-to set for field (empty if not found)
        """
        # TODO here is just a trivial mock and did not consider the complex features such as inheritance and MRO.

        field_access = self._field_accesses.get((obj, field), None)
        return field_access

    def mark_field_presence(
        self,
        obj: "AbstractObject",
        field: "Field",
        *,
        must_exist: bool = False,
    ) -> None:
        """Record a monotone may/must-exist fact for ``obj.field``."""
        key_pair = (obj, field)
        _, old_must = self._field_presence.get(key_pair, (False, False))
        self._field_presence[key_pair] = (True, old_must or must_exist)
        if self._dirty_field_presence_keys is not None:
            self._dirty_field_presence_keys.add(key_pair)

    def get_attribute_presence(
        self,
        obj: "AbstractObject",
        field: "Field",
    ) -> AttributePresence:
        may_exist, must_exist = self._field_presence.get((obj, field), (False, False))
        field_ctx = self._field_ctx_cache.get((obj, field))
        if field_ctx is not None:
            points_to = self.get_points_to(field_ctx)
        else:
            field_access = self._field_accesses.get((obj, field))
            if field_access is not None:
                field_ctx = Ctx(obj.context, None, field_access)
                self._field_ctx_cache[(obj, field)] = field_ctx
                points_to = self.get_points_to(field_ctx)
            else:
                points_to = self._empty_pts
        if not points_to.is_empty():
            may_exist = True
        return AttributePresence(may_exist, must_exist, points_to)

    def sync_sequence_copy_sources(self, seq_obj: "AbstractObject") -> None:
        """Synchronize positional ``key(i)`` and fallback ``elem_only()`` edges for ``seq_obj``."""
        entries = self._sequence_copy_sources.get(seq_obj)
        if not entries:
            return
        indices = list(self._sequence_copy_indices.get(seq_obj, ()))
        for src_scope, src_context, src_var, elem_var in tuple(entries):
            src_ctx = self.get_variable(src_scope, src_context, src_var)
            elem_ctx = self.get_variable(src_scope, src_context, elem_var)
            seq_elem_only = self.get_field(src_scope, src_context, seq_obj, elem_only())
            for src_obj in self.get_points_to(src_ctx):
                is_precise_seq = (
                    isinstance(src_obj, (ListObject, TupleObject))
                    and src_obj in self._precise_container_objects
                )
                if not is_precise_seq:
                    elem_key = (seq_obj, elem_ctx)
                    if elem_key not in self._sequence_copy_elem_only_wired:
                        self._sequence_copy_elem_only_wired.add(elem_key)
                        self._add_var_points_flow(elem_ctx, seq_elem_only)
                    continue
                precise_pair = (seq_obj, src_obj)
                if precise_pair not in self._sequence_copy_precise_wired:
                    self._sequence_copy_precise_wired.add(precise_pair)
                    src_elem_only = self.get_field(src_scope, src_context, src_obj, elem_only())
                    self._add_var_points_flow(src_elem_only, seq_elem_only)
                for idx in indices:
                    edge_key = (seq_obj, src_obj, idx)
                    if edge_key in self._sequence_copy_wired:
                        continue
                    self._sequence_copy_wired.add(edge_key)
                    if src_obj in self._sequence_copy_sources:
                        self.ensure_sequence_copy_index(src_obj, idx)
                    src_key = self.get_field(src_scope, src_context, src_obj, key(idx))
                    dst_key = self.get_field(src_scope, src_context, seq_obj, key(idx))
                    self._add_var_points_flow(src_key, dst_key)

    def ensure_sequence_copy_index(self, seq_obj: "AbstractObject", index: int) -> None:
        """Demand-propagate positional ``key(index)`` across ``list(src)``/``tuple(src)`` copies."""
        pending = [seq_obj]
        seen = set()
        while pending:
            cur = pending.pop()
            if cur in seen:
                continue
            seen.add(cur)
            entries = self._sequence_copy_sources.get(cur)
            if not entries:
                continue
            self._sequence_copy_indices[cur].add(index)
            for src_scope, src_context, src_var, _elem_var in tuple(entries):
                src_ctx = self.get_variable(src_scope, src_context, src_var)
                dst_key = self.get_field(src_scope, src_context, cur, key(index))
                for src_obj in self.get_points_to(src_ctx):
                    if (
                        isinstance(src_obj, (ListObject, TupleObject))
                        and src_obj in self._precise_container_objects
                    ):
                        edge_key = (cur, src_obj, index)
                        if edge_key not in self._sequence_copy_wired:
                            self._sequence_copy_wired.add(edge_key)
                            src_key = self.get_field(src_scope, src_context, src_obj, key(index))
                            self._add_var_points_flow(src_key, dst_key)
                        if (
                            src_obj in self._sequence_copy_sources
                            and index not in self._sequence_copy_indices.get(src_obj, ())
                        ):
                            pending.append(src_obj)

    def raw_field(
        self,
        scope: "Scope",
        context: "AbstractContext",
        obj: "AbstractObject",
        field: "Field",
    ) -> "Ctx[FieldAccess]":
        """Return the exact heap cell for ``obj`` and ``field``.

        This operation never performs MRO lookup, descriptor dispatch, method
        binding, or ``super`` resolution.  Those are semantic queries layered
        over raw cells by processors.
        """
        cached_ctx = self._field_ctx_cache.get((obj, field))
        if cached_ctx is not None:
            return cached_ctx
        field_access = self._field_accesses.get((obj, field))
        if field_access is None:
            field_access = self._variable_factory.make_field_access(obj, field)
            self.set_field(scope, context, obj, field, field_access)
            return self._field_ctx_cache[(obj, field)]
        cached_ctx = Ctx(obj.context, None, field_access)
        self._field_ctx_cache[(obj, field)] = cached_ctx
        return cached_ctx

    def raw_field_points_to(
        self,
        obj: "AbstractObject",
        field: "Field",
    ) -> PointsToSet:
        """Return the current points-to set for an existing raw field cell.

        Unlike :meth:`raw_field`, this is a read-only fixed-point query: it
        does not allocate a field cell, install pointer-flow edges, or notify
        dependencies when the requested field has never been observed.
        """
        field_ctx = self._field_ctx_cache.get((obj, field))
        if field_ctx is None:
            field_access = self._field_accesses.get((obj, field))
            if field_access is None:
                return self._empty_pts
            field_ctx = Ctx(obj.context, None, field_access)
            self._field_ctx_cache[(obj, field)] = field_ctx
        return self.get_points_to(field_ctx)

    def get_field(
        self,
        scope: "Scope",
        context: "AbstractContext",
        obj: "AbstractObject",
        field: "Field",
    ) -> "Ctx[FieldAccess]":
        """Compatibility alias for exact raw heap storage."""
        return self.raw_field(scope, context, obj, field)

    def _get_builtin_methods_for_type(self, builtin_type: str) -> FrozenSet[str]:
        """Get the set of known methods for a builtin type.

        Args:
            builtin_type: Type name (e.g., "list", "dict", "set")

        Returns:
            Set of method names
        """
        return _BUILTIN_METHODS_BY_TYPE.get(builtin_type, _EMPTY_BUILTIN_METHODS)

    def set_field(
        self,
        scope: "Scope",
        context: "AbstractContext",
        obj: "AbstractObject",
        field: "Field",
        field_access: "FieldAccess",
    ) -> None:
        """Set field access for object field.

        Performs union with existing points-to set.

        Args:
            obj: Object to update
            field: Field to update

        Returns:
            Field access for object field
        """
        assert isinstance(
            field_access, FieldAccess
        ), f"field_access must be a FieldAccess, but got {type(field_access)}"
        key_pair = (obj, field)
        self._field_accesses[key_pair] = field_access
        self._field_ctx_cache[key_pair] = Ctx(obj.context, None, field_access)
        if self._dirty_field_access_keys is not None:
            self._dirty_field_access_keys.add(key_pair)
        self.record_object_attr_field(obj, field)

    def record_object_attr_field(self, obj: "AbstractObject", field: "Field") -> None:
        """Index a concrete attribute field on ``obj`` and notify listeners."""
        if (
            field.kind is FieldKind.ATTRIBUTE
            and field.name
            and field != dynamic_attr()
            and field.name != "<unknown>"
            and not field.name.startswith("$")
            and not field.name.startswith("__pyflow_comp_")
        ):
            attrs = self._object_attr_fields[obj]
            if field.name not in attrs:
                attrs.add(field.name)
                self.dependencies.notify_growth(("object-attr-fields", obj))

    def get_variable(
        self, scope: "Scope", context: "AbstractContext", var: "Variable"
    ) -> "Ctx[Variable]":
        var_kind = var.kind
        var_name = var.name
        ssa_version = var.ssa_version
        if (
            ssa_version is None
            and var_kind in (VariableKind.LOCAL, VariableKind.PARAMETER, VariableKind.TEMPORARY)
            and not var_name.startswith("$const")
        ):
            registers = self._heap.heap.get((context, scope))
            if registers is not None:
                cvar = registers.get(var_name)
                if cvar is not None:
                    return cvar
            resolved_var = (
                var
                if type(var) is Variable
                else self._variable_factory.make_variable(var_name, var_kind)
            )
            cvar = Ctx(context, scope, resolved_var)
            if registers is None:
                self._heap.heap[(context, scope)] = {var_name: cvar}
            else:
                registers[var_name] = cvar
            return cvar

        owner_scope = scope
        owner_context = context

        if var_kind == VariableKind.GLOBAL:
            owner_scope = scope.module
            owner_context = scope.module.context
        elif var_kind == VariableKind.NONLOCAL:
            from ..object import FunctionObject

            func_obj = getattr(scope, "obj", None)
            if isinstance(func_obj, FunctionObject):
                captured = self._heap.get_nonlocal_vars(func_obj).get(var.name)
                if captured is not None:
                    return captured
            cur = scope.parent
            seen_scopes = set()
            first_func: Optional["Scope"] = None
            while cur is not None and cur not in seen_scopes:
                seen_scopes.add(cur)
                cur_stmt = getattr(cur, "stmt", None)
                if (
                    cur is scope.module
                    or isinstance(cur_stmt, IRModule)
                    or (isinstance(cur_stmt, IRScopeGraph) and cur_stmt.lexical.kind == "module")
                ):
                    break
                if isinstance(cur_stmt, IRFunc) or (
                    isinstance(cur_stmt, IRScopeGraph) and cur_stmt.lexical.kind == "function"
                ):
                    if first_func is None:
                        first_func = cur
                    if var.name in cur_stmt.get_global_vars():
                        break
                    for candidate_kind in (
                        VariableKind.CELL,
                        VariableKind.LOCAL,
                        VariableKind.PARAMETER,
                    ):
                        found = self._get_variable_direct(
                            cur, cur.context, var.name, candidate_kind
                        )
                        if found is not None:
                            return found
                    if self._ir_func_binds_name(cur_stmt, var.name):
                        return self.get_variable(
                            cur,
                            cur.context,
                            self._variable_factory.make_variable(var.name, VariableKind.LOCAL),
                        )
                cur = getattr(cur, "parent", None)
            if first_func is not None:
                return self.get_variable(
                    first_func,
                    first_func.context,
                    self._variable_factory.make_variable(var.name, VariableKind.LOCAL),
                )
            owner_scope = scope.parent
            owner_context = scope.parent.context
            var_kind = VariableKind.LOCAL
        elif var_kind == VariableKind.CELL:
            from ..object import FunctionObject, GeneratorObject, CoroutineObject

            # For closure-captured variables, first try to resolve from the
            # function object's captured cell vars before falling back.
            func_obj = getattr(scope, "obj", None)
            if isinstance(func_obj, (GeneratorObject, CoroutineObject)):
                func_obj = func_obj.func_obj
            if isinstance(func_obj, FunctionObject):
                captured = self._heap.get_cell_vars(func_obj).get(var.name)
                if captured is not None:
                    return captured
            if var.name == "__class__":
                # ``__class__`` is an implicit per-defining-class cell created
                # by Python for methods that reference ``super()`` or
                # ``__class__``.  Never fall back to a shared module global,
                # which would merge unrelated classes in the same module.
                resolved_cls_scope = None
                if isinstance(func_obj, MethodObject):
                    defining_cls = func_obj.defining_class or func_obj.class_obj
                    if defining_cls is not None:
                        resolved_cls_scope = self.get_internal_scope(defining_cls)
                if resolved_cls_scope is None:
                    cur = scope.parent
                    seen_cls_scopes = set()
                    while cur is not None and cur not in seen_cls_scopes:
                        seen_cls_scopes.add(cur)
                        cur_stmt = getattr(cur, "stmt", None)
                        if isinstance(cur_stmt, IRClass) or (
                            isinstance(cur_stmt, IRScopeGraph) and cur_stmt.lexical.kind == "class"
                        ):
                            resolved_cls_scope = cur
                            break
                        cur_obj = getattr(cur, "obj", None)
                        if isinstance(cur_obj, MethodObject):
                            defining_cls = cur_obj.defining_class or cur_obj.class_obj
                            if defining_cls is not None:
                                resolved_cls_scope = self.get_internal_scope(defining_cls)
                                if resolved_cls_scope is not None:
                                    break
                        cur = getattr(cur, "parent", None)
                if resolved_cls_scope is not None:
                    owner_scope = resolved_cls_scope
                    owner_context = resolved_cls_scope.context
                else:
                    owner_scope = scope
                    owner_context = context
            else:
                owner_scope = scope.parent or scope
                owner_context = owner_scope.context if owner_scope else context
                cur = owner_scope
                seen_scopes = set()
                while cur is not None and cur not in seen_scopes:
                    seen_scopes.add(cur)
                    cur_stmt = getattr(cur, "stmt", None)
                    if (
                        cur is scope.module
                        or isinstance(cur_stmt, IRModule)
                        or (
                            isinstance(cur_stmt, IRScopeGraph) and cur_stmt.lexical.kind == "module"
                        )
                    ):
                        break
                    is_fn = isinstance(cur_stmt, IRFunc) or (
                        isinstance(cur_stmt, IRScopeGraph) and cur_stmt.lexical.kind == "function"
                    )
                    if is_fn and var.name in cur_stmt.get_global_vars():
                        break
                    for candidate_kind in (
                        VariableKind.CELL,
                        VariableKind.LOCAL,
                        VariableKind.PARAMETER,
                    ):
                        found = self._get_variable_direct(
                            cur, cur.context, var.name, candidate_kind
                        )
                        if found is not None:
                            return found
                    if is_fn and self._ir_func_binds_name(cur_stmt, var.name):
                        return self.get_variable(
                            cur,
                            cur.context,
                            self._variable_factory.make_variable(var.name, VariableKind.LOCAL),
                        )
                    cur = getattr(cur, "parent", None)
                module_scope = (
                    getattr(getattr(func_obj, "container_scope", None), "module", None)
                    if isinstance(func_obj, FunctionObject)
                    else None
                ) or scope.module
                if module_scope is not None:
                    return self.get_variable(
                        module_scope,
                        module_scope.context,
                        self._variable_factory.make_variable(var.name, VariableKind.GLOBAL),
                    )
        else:
            owner_scope = scope
            owner_context = context

        ssa_version = getattr(var, "ssa_version", None)
        if (
            var.name.startswith("$const_")
            and var.name[7:].isdigit()
            and ssa_version is None
            and scope.module
        ):
            owner_scope = scope.module
            owner_context = scope.module.context
            var_kind = VariableKind.TEMPORARY
        elif (
            var.name.startswith("$const")
            and ssa_version is None
            and scope.module
            and scope != scope.module
        ):
            module_cvar = self._get_variable_direct(
                scope.module, scope.module.context, var.name, var_kind, ssa_version=ssa_version
            )
            if module_cvar is not None:
                return module_cvar

        cvar = self._get_variable_direct(
            owner_scope, owner_context, var.name, var_kind, ssa_version=ssa_version
        )
        if cvar is None:
            resolved_var = (
                var
                if type(var) is Variable and var.kind == var_kind
                else self._variable_factory.make_variable(
                    var.name, var_kind, ssa_version=ssa_version
                )
            )
            cvar = Ctx(owner_context, owner_scope, resolved_var)
            self.set_variable(owner_scope, owner_context, resolved_var, cvar)
        return cvar

    def _ir_func_binds_name(self, func_ir: Any, name: str) -> bool:
        """Return whether ``name`` is bound as a local/parameter in ``func_ir``."""
        if isinstance(func_ir, IRScopeGraph):
            return name in func_ir.lexical.locals or name in func_ir.lexical.arg_names
        if name in func_ir.get_global_vars() or name in func_ir.get_nonlocal_vars():
            return False
        if name in func_ir.get_arg_names():
            return True
        scope_mgr = getattr(self, "scope_manager", None)
        stmts = scope_mgr.get_ir(func_ir, "ir") if scope_mgr is not None else None
        if not stmts:
            return False
        for stmt in stmts:
            if isinstance(stmt, IRFunc):
                if stmt.name == name:
                    return True
                # PEP 572 walrus targets inside a generator expression bind in
                # the enclosing function scope.
                if stmt.name.startswith("$func_") and name in stmt.get_nonlocal_vars():
                    return True
            elif isinstance(stmt, IRClass) and stmt.name == name:
                return True
            if isinstance(stmt, IRImport):
                bound = stmt.asname if stmt.asname is not None else stmt.name.split(".", 1)[0]
                if bound == name:
                    return True
            elif name in (stmt.get_stores() or ()):
                return True
        return False

    def set_variable(
        self, scope: "Scope", context: "AbstractContext", var: "Variable", ctx_var: "Ctx[Variable]"
    ):
        self._heap.set_variable(scope, context, var, ctx_var)

    def get_cell_var(self, obj: FunctionObject, name: str) -> Optional[Ctx["Variable"]]:
        return self._heap.get_cell_vars(obj).get(name, None)

    def get_nonlocal_var(self, obj: FunctionObject, name: str) -> Optional[Ctx["Variable"]]:
        return self._heap.get_nonlocal_vars(obj).get(name, None)

    def get_global_var(self, obj: FunctionObject, name: str) -> Optional[Ctx["Variable"]]:
        return self._heap.get_global_vars(obj).get(name, None)

    def get_cell_vars(self, obj: FunctionObject) -> Dict[str, Ctx["Variable"]]:
        return self._heap.get_cell_vars(obj)

    def get_nonlocal_vars(self, obj: FunctionObject) -> Dict[str, Ctx["Variable"]]:
        return self._heap.get_nonlocal_vars(obj)

    def get_global_vars(self, obj: FunctionObject) -> Dict[str, Ctx["Variable"]]:
        return self._heap.get_global_vars(obj)

    def set_cell_vars(self, obj: FunctionObject, vars):
        self._heap.cell_vars[obj] = vars

    def set_nonlocal_vars(self, obj: FunctionObject, vars):
        self._heap.nonlocal_vars[obj] = vars

    def set_global_vars(self, obj: FunctionObject, vars):
        self._heap.global_vars[obj] = vars

    def _get_variable_direct(
        self,
        scope: "Scope",
        context: "AbstractContext",
        var_name: str,
        var_kind: VariableKind,
        ssa_version: Optional[int] = None,
    ) -> Optional["Ctx[Variable]"]:
        assert isinstance(var_name, str), f"var_name must be a string, but got {type(var_name)}"

        return self._heap.get_variable_direct(
            scope, context, var_name, var_kind, ssa_version=ssa_version
        )

    def _add_var_points_flow(self, src: Ctx[Any], tgt: Ctx[Any]):
        assert isinstance(src, Ctx), f"src must be a Ctx, but got {type(src)}"
        assert isinstance(tgt, Ctx), f"tgt must be a Ctx, but got {type(tgt)}"
        if src != tgt:
            pfg = self.pointer_flow_graph
            src_node = pfg.get_representative(self.normal_node(src))
            tgt_node = pfg.get_representative(self.normal_node(tgt))
            if src_node != tgt_node:
                self._add_points_flow_edge(
                    PointerFlowEdge(
                        src_node,
                        tgt_node,
                        PointerFlowKind.NORMAL,
                    )
                )

    def _add_points_flow_edge(self, edge: PointerFlowEdge):
        pfg = self.pointer_flow_graph
        orig_edge = edge
        src = pfg.get_representative(edge.source)
        tgt = pfg.get_representative(edge.target)
        if src is not edge.source or tgt is not edge.target:
            if src == tgt and edge.kind is PointerFlowKind.NORMAL:
                return
            if edge.kind is PointerFlowKind.NORMAL:
                edge = PointerFlowEdge(src, tgt, PointerFlowKind.NORMAL)
            elif src is not edge.source:
                edge = PointerFlowEdge(src, edge.target, edge.kind)
            if edge is not orig_edge and getattr(edge.target, "edges", None) is not None:
                idx = edge.target.edges.get(orig_edge)
                if idx is not None and edge not in edge.target.edges:
                    edge.target.add_edge(edge, idx)

        if pfg.add_edge(edge):
            src_pts = self.get_points_to(edge.source)
            if src_pts.is_empty():
                return
            work_tgt = pfg.get_representative(edge.target)
            pts = pfg.flow_through_edge(edge, src_pts) - self.get_points_to(work_tgt)
            if not pts.is_empty():
                scope = work_tgt.var.scope if isinstance(work_tgt, NormalNode) else None
                self._worklist.add((scope, work_tgt, pts))

    def on_each_object(
        self,
        key: Hashable,
        source: Union["Ctx[Any]", "PointerFlowNode"],
        handler: Callable[["AbstractObject"], None],
        *,
        obj_types: Any = None,
        run_initial: bool = True,
        immediate: bool = False,
    ) -> bool:
        """Invoke ``handler(obj)`` once for every object entering ``source``.

        Unlike manual ``subscribe`` + full-set loops, deltas are tracked centrally
        so callback order and late source arrivals cannot skip objects or repeat work.
        """
        seen: Set[AbstractObject] = set()
        last_pts: Optional[PointsToSet] = None

        def step() -> None:
            nonlocal last_pts
            pts = self.get_points_to(source)
            if pts == last_pts:
                return
            delta = pts - last_pts if last_pts is not None and pts.arena is last_pts.arena else pts
            last_pts = pts
            for obj in delta:
                if obj in seen:
                    continue
                seen.add(obj)
                if obj_types is not None and not isinstance(obj, obj_types):
                    continue
                handler(obj)

        added = self.dependencies.subscribe(
            key,
            (source,),
            step,
            run_initial=(False if immediate else run_initial),
        )
        if immediate and added:
            step()
        return added

    def on_each_pair(
        self,
        key: Hashable,
        left_source: Union["Ctx[Any]", "PointerFlowNode"],
        right_source: Union["Ctx[Any]", "PointerFlowNode"],
        handler: Callable[["AbstractObject", "AbstractObject"], None],
        *,
        left_types: Any = None,
        right_types: Any = None,
        run_initial: bool = True,
        immediate: bool = False,
    ) -> bool:
        """Invoke ``handler(left_obj, right_obj)`` once per Cartesian object pair."""
        seen_left_list: List[AbstractObject] = []
        seen_left_set: Set[AbstractObject] = set()
        seen_right_list: List[AbstractObject] = []
        seen_right_set: Set[AbstractObject] = set()
        last_left_pts: Optional[PointsToSet] = None
        last_right_pts: Optional[PointsToSet] = None

        def step() -> None:
            nonlocal last_left_pts, last_right_pts
            left_pts = self.get_points_to(left_source)
            right_pts = self.get_points_to(right_source)
            if left_pts == last_left_pts and right_pts == last_right_pts:
                return
            left_delta = (
                left_pts - last_left_pts
                if last_left_pts is not None and left_pts.arena is last_left_pts.arena
                else left_pts
            )
            right_delta = (
                right_pts - last_right_pts
                if last_right_pts is not None and right_pts.arena is last_right_pts.arena
                else right_pts
            )
            last_left_pts = left_pts
            last_right_pts = right_pts

            new_left: List[AbstractObject] = []
            for obj in left_delta:
                if obj in seen_left_set:
                    continue
                seen_left_set.add(obj)
                if left_types is None or isinstance(obj, left_types):
                    new_left.append(obj)

            new_right: List[AbstractObject] = []
            for obj in right_delta:
                if obj in seen_right_set:
                    continue
                seen_right_set.add(obj)
                if right_types is None or isinstance(obj, right_types):
                    new_right.append(obj)

            if new_left and seen_right_list:
                for left_obj in new_left:
                    for right_obj in seen_right_list:
                        handler(left_obj, right_obj)
            if new_right:
                seen_left_list.extend(new_left)
                for left_obj in seen_left_list:
                    for right_obj in new_right:
                        handler(left_obj, right_obj)
                seen_right_list.extend(new_right)
            elif new_left:
                seen_left_list.extend(new_left)

        sources = (left_source,) if left_source == right_source else (left_source, right_source)
        added = self.dependencies.subscribe(
            key,
            sources,
            step,
            run_initial=(False if immediate else run_initial),
        )
        if immediate and added:
            step()
        return added

    def on_each_reachable_object(
        self,
        key: Hashable,
        root_source: Union["Ctx[Any]", "PointerFlowNode"],
        expand_fn: Callable[["AbstractObject"], Iterable[Union["Ctx[Any]", "PointerFlowNode"]]],
        handler: Callable[["AbstractObject"], None],
        *,
        expand_types: Any = None,
        obj_types: Any = None,
        run_initial: bool = True,
        immediate: bool = False,
    ) -> bool:
        """Traverse objects from ``root_source`` across dynamically added sources."""
        seen_objs: Set[AbstractObject] = set()
        watched_sources: Set[Hashable] = {root_source}
        last_pts: Dict[Hashable, PointsToSet] = {}

        def step() -> None:
            pending_sources: Deque[Hashable] = deque()
            for src in tuple(watched_sources):
                pts = self.get_points_to(src)
                if last_pts.get(src) != pts:
                    pending_sources.append(src)
            while pending_sources:
                src = pending_sources.popleft()
                pts = self.get_points_to(src)
                prev = last_pts.get(src)
                if prev == pts:
                    continue
                delta = pts - prev if prev is not None and pts.arena is prev.arena else pts
                last_pts[src] = pts
                for obj in delta:
                    if obj in seen_objs:
                        continue
                    seen_objs.add(obj)
                    if obj_types is None or isinstance(obj, obj_types):
                        handler(obj)
                    if expand_types is None or isinstance(obj, expand_types):
                        extra_srcs = [s for s in expand_fn(obj) if s not in watched_sources]
                        if extra_srcs:
                            watched_sources.update(extra_srcs)
                            self.dependencies.add_sources(key, extra_srcs)
                            pending_sources.extend(extra_srcs)

        added = self.dependencies.subscribe(
            key,
            (root_source,),
            step,
            run_initial=(False if immediate else run_initial),
        )
        if immediate and added:
            step()
        return added
