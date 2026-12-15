"""Model container allocation and element flow for pointer analysis."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Optional

from pyflow.ir.canonical import AllocDict, AllocSequence, ConstOperand, ContainerKind, Reg
from .processor import Processor
from ..object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    BuiltinInstanceObject,
    ByteArrayObject,
    ClassObject,
    ConstantObject,
    DictObject,
    DictViewObject,
    InstanceObject,
    ListObject,
    SetObject,
    TupleObject,
)
from ..heap_model import attr, dict_keys, elem, elem_only, key
from ..points_to_set import PointsToSet
from ..constraints import (
    AllocConstraint,
    AttrReadConstraint,
    CallConstraint,
    CopyConstraint,
    LoadSubscrConstraint,
    StoreSubscrConstraint,
    LoadConstraint,
    StoreConstraint,
)
from ..context import CallSite
from ..variable import Variable, VariableKind
from ..stable_key import stable_token

if TYPE_CHECKING:
    from ..pointer_flow_graph import NormalNode
    from ..solver import PointerSolver
    from ..context import Ctx, Scope, AbstractContext
    from ..constraints import AllocConstraint, Constraint


class ContainerProcessor(Processor):
    """Handle container allocations and subscript load/store constraints.

    With index sensitivity enabled, constant keys receive precise synthetic
    fields while a generic element field preserves sound flow for unknown keys.
    """

    def __init__(self, index_sensitive: bool = True):
        """Initialize the processor and optionally retain constant indices."""
        self.index_sensitive = index_sensitive
        self._installed_slice_ops: set[tuple] = set()

    def handle_allocation(
        self,
        solver: "PointerSolver",
        target: "Ctx[Any]",
        scope: "Scope",
        context: "AbstractContext",
        c: "AllocConstraint",
    ) -> bool:
        state = solver.state

        obj = None

        if c.alloc_site.kind == AllocKind.LIST and self.index_sensitive:
            obj = self._alloc_list(scope, context, c)

        elif c.alloc_site.kind == AllocKind.TUPLE and self.index_sensitive:
            obj = self._alloc_tuple(scope, context, c)

        elif c.alloc_site.kind == AllocKind.DICT and self.index_sensitive:
            obj = self._alloc_dict(scope, context, c)

        elif c.alloc_site.kind == AllocKind.SET and self.index_sensitive:
            obj = self._alloc_set(scope, context, c)

        if obj is not None:
            state._heap.set_obj(scope, context, c.alloc_site, obj)
            state.obj_scope[obj] = scope
            if (
                self._literal_positions_are_complete(c.alloc_site)
                or target in state._precise_container_targets
            ):
                state._precise_container_objects.add(obj)
            solver.handle_new_points_to(
                target, scope, PointsToSet.singleton(obj, arena=state.arena)
            )
            return True

        return False

    def _alloc_list(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "ListObject":
        """Allocate list object."""
        obj = ListObject(context, c.alloc_site)
        return obj

    def _alloc_tuple(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "TupleObject":
        """Allocate tuple object."""
        obj = TupleObject(context, c.alloc_site)
        return obj

    def _alloc_dict(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "DictObject":
        """Allocate dict object."""
        obj = DictObject(context, c.alloc_site)
        return obj

    def _alloc_set(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "SetObject":
        """Allocate set object."""
        obj = SetObject(context, c.alloc_site)
        return obj

    @staticmethod
    def _literal_positions_are_complete(alloc_site) -> bool:
        """Whether a literal has a key cell for every element."""
        explicit = getattr(alloc_site, "positions_complete", None)
        if explicit is not None:
            return explicit
        stmt = getattr(alloc_site, "stmt", None)
        if isinstance(stmt, AllocSequence) and stmt.kind in (
            ContainerKind.LIST,
            ContainerKind.TUPLE,
        ):
            return all(isinstance(op, Reg) and not starred for op, starred in stmt.elements)
        if isinstance(stmt, AllocDict):
            return all(
                isinstance(val, Reg) and isinstance(key_op, (ConstOperand, Reg))
                for key_op, val in stmt.entries
            )
        return False

    def handle_constraint(
        self,
        solver: "PointerSolver",
        target: "Ctx[Any]",
        scope: "Scope",
        constraint: "Constraint",
        pts: "PointsToSet",
    ) -> bool:
        if isinstance(constraint, LoadSubscrConstraint):
            return self._apply_load_subscr(solver, scope, target, constraint, pts)
        elif isinstance(constraint, StoreSubscrConstraint):
            return self._apply_store_subscr(solver, scope, target, constraint, pts)
        return False

    @staticmethod
    def _literal_sequence_length(obj: Any) -> Optional[int]:
        """Return the statically known length of a literal sequence object.

        ``None`` means the length cannot be determined (non-literal container,
        starred element, or an unsupported literal form).
        """
        alloc_site = getattr(obj, "alloc_site", None)
        explicit_len = getattr(alloc_site, "literal_length", None)
        if explicit_len is not None:
            return explicit_len
        if getattr(alloc_site, "positions_complete", None) is False:
            return None
        stmt = getattr(alloc_site, "stmt", None)
        if (
            isinstance(stmt, AllocSequence)
            and stmt.kind in (ContainerKind.LIST, ContainerKind.TUPLE)
            and not any(starred for _, starred in stmt.elements)
        ):
            return len(stmt.elements)
        return None

    @staticmethod
    def _propagate_sequence_copy_index(state, base_objects: PointsToSet, index: int) -> None:
        """Demand-propagate positional ``key(index)`` through ``list(src)``/``tuple(src)``."""
        for obj in base_objects:
            if obj in state._sequence_copy_sources:
                state.ensure_sequence_copy_index(obj, index)

    def _add_negative_index_loads(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        c: "LoadSubscrConstraint",
        index_value: Any,
        base_objects: PointsToSet,
    ) -> None:
        """Resolve ``seq[-n]`` against a literal sequence's known length."""
        if not isinstance(index_value, int) or isinstance(index_value, bool) or index_value >= 0:
            return
        for base_obj in base_objects:
            if not isinstance(base_obj, (ListObject, TupleObject)):
                continue
            if isinstance(base_obj, ListObject):
                state = solver.state

                def fallback_elem(b_obj=base_obj) -> None:
                    if state.is_list_length_mutated(b_obj):
                        solver.add_constraint(
                            scope,
                            scope.context,
                            LoadConstraint(c.base, elem(), c.target),
                        )

                state.dependencies.subscribe(
                    ("load-neg-list-len", scope, scope.context, c, base_obj),
                    (("list-length-mutated", base_obj),),
                    fallback_elem,
                    run_initial=True,
                )
            length = self._literal_sequence_length(base_obj)
            if length is None or index_value < -length:
                continue
            solver.add_constraint(
                scope,
                scope.context,
                LoadConstraint(c.base, key(length + index_value), c.target),
            )

    def _apply_load_subscr(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        variable: "Ctx",
        c: "LoadSubscrConstraint",
        pts: "PointsToSet",
    ):
        """Apply load constraint: target = base[index].

        Soundness rules:

        * A statically known index yields a precise ``key(...)`` load.  For
          sequences, negative indices are normalised against the literal
          length (``seq[-1]`` becomes the last element).
        * ``elem_only()`` may only replace the generic fallback when *every*
          index value is a known constant addressing a precise literal
          container.  Otherwise an unknown index (for example a loop counter)
          must fall back to ``elem()``; ``elem_only()`` holds only positions
          that could not be determined statically and therefore cannot stand
          in for an arbitrary index.
        """
        state = solver.state
        base_ctx = state.get_variable(scope, scope.context, c.base)
        index_ctx = state.get_variable(scope, scope.context, c.index)
        state.dependencies.subscribe(
            ("load-subscr-base", scope, scope.context, c),
            (base_ctx,),
            lambda: self._apply_load_subscr(
                solver, scope, index_ctx, c, state.get_points_to(index_ctx)
            ),
        )
        base_objects = state.get_points_to(base_ctx)
        if base_objects.is_empty():
            return True

        constant_indices = [obj for obj in pts if isinstance(obj, ConstantObject)]
        for index_obj in constant_indices:
            if (
                isinstance(index_obj.value, int)
                and not isinstance(index_obj.value, bool)
                and index_obj.value >= 0
            ):
                self._propagate_sequence_copy_index(state, base_objects, index_obj.value)
            field = key(index_obj.value)
            solver.add_constraint(scope, scope.context, LoadConstraint(c.base, field, c.target))
            self._add_negative_index_loads(solver, scope, c, index_obj.value, base_objects)

        has_slice_index = any(
            isinstance(obj, BuiltinInstanceObject) and obj.builtin_type == "slice" for obj in pts
        )
        if has_slice_index:
            for obj in base_objects:
                if (
                    isinstance(obj, InstanceObject)
                    and state.builtin_base_name(obj.class_obj) is None
                ):
                    state.dependencies.subscribe(
                        ("load-subscr-builtin-base", scope, scope.context, c, obj.class_obj),
                        (("class-variants", obj.class_obj),),
                        lambda: self._apply_load_subscr(
                            solver, scope, index_ctx, c, state.get_points_to(index_ctx)
                        ),
                    )
            for kind, cls_type, builtin_name in (
                (AllocKind.LIST, ListObject, "list"),
                (AllocKind.TUPLE, TupleObject, "tuple"),
            ):
                matched = any(
                    isinstance(obj, cls_type) and not isinstance(obj, ByteArrayObject)
                    for obj in base_objects
                )
                if not matched:
                    matched = any(
                        isinstance(obj, InstanceObject)
                        and (
                            state.builtin_base_name(obj.class_obj) == builtin_name
                            or (
                                kind is AllocKind.TUPLE
                                and solver._is_namedtuple_class(obj.class_obj)
                            )
                        )
                        for obj in base_objects
                    )
                if not matched:
                    continue
                slice_key = ("load-slice", scope, scope.context, c, kind)
                if slice_key in self._installed_slice_ops:
                    continue
                self._installed_slice_ops.add(slice_key)
                c_tok = stable_token((scope, scope.context, c.base, c.index, c.target))
                slice_site = AllocSite.synthetic(
                    kind,
                    ("load-slice", c_tok, kind.value),
                    site=c.site,
                    positions_complete=False,
                )
                slice_var = Variable(
                    name=f"$slice_result@{c_tok}@{kind.value}", kind=VariableKind.TEMPORARY
                )
                slice_elem = Variable(
                    name=f"$slice_elem@{c_tok}@{kind.value}", kind=VariableKind.TEMPORARY
                )
                solver.add_constraint(
                    scope,
                    scope.context,
                    AllocConstraint(target=slice_var, alloc_site=slice_site),
                )
                solver.add_constraint(
                    scope, scope.context, LoadConstraint(c.base, elem(), slice_elem)
                )
                solver.add_constraint(
                    scope, scope.context, StoreConstraint(slice_var, elem(), slice_elem)
                )
                solver.add_constraint(
                    scope, scope.context, StoreConstraint(slice_var, elem_only(), slice_elem)
                )
                solver.add_constraint(scope, scope.context, CopyConstraint(slice_var, c.target))

        non_slice_non_const = any(
            not isinstance(obj, ConstantObject)
            and not (isinstance(obj, BuiltinInstanceObject) and obj.builtin_type == "slice")
            for obj in pts
        )
        if has_slice_index or non_slice_non_const:
            for base in base_objects:
                view = isinstance(base, BuiltinInstanceObject) and base.builtin_type == "memoryview"
                if not view and not isinstance(base, ByteArrayObject):
                    continue
                # A bytearray slice copies its elements. A sliced view still
                # references the original exporter and shares writes with it.
                token = ("buffer-slice", scope, scope.context, c, base)
                if token in self._installed_slice_ops:
                    continue
                self._installed_slice_ops.add(token)
                site = AllocSite.synthetic(
                    AllocKind.OBJECT if view else AllocKind.LIST,
                    ("buffer-slice", stable_token(c)),
                    site=c.site,
                )
                result = (
                    BuiltinInstanceObject(scope.context, site, "memoryview")
                    if view
                    else ByteArrayObject(scope.context, site)
                )
                solver.handle_new_points_to(
                    state.get_variable(scope, scope.context, c.target),
                    scope,
                    PointsToSet.singleton(result, arena=state.arena),
                )
                source_elem = state.raw_field(scope, scope.context, base, elem())
                result_elem = state.raw_field(scope, scope.context, result, elem())
                state._add_var_points_flow(source_elem, result_elem)
                if view:
                    state._add_var_points_flow(result_elem, source_elem)
                    state._add_var_points_flow(
                        state.raw_field(scope, scope.context, base, attr("obj")),
                        state.raw_field(scope, scope.context, result, attr("obj")),
                    )
        # Dispatch user-defined ``__index__`` (sequence indices) and ``__hash__``
        # (dict keys) when an instance is used as a subscript index.
        has_dict_base = any(
            isinstance(obj, DictObject)
            or (
                isinstance(obj, InstanceObject) and state.builtin_base_name(obj.class_obj) == "dict"
            )
            for obj in base_objects
        )
        for idx_obj in pts:
            if not isinstance(idx_obj, InstanceObject):
                continue
            idx_cls = getattr(idx_obj, "class_obj", None)
            if not isinstance(idx_cls, ClassObject):
                continue
            state.dependencies.subscribe(
                ("subscr-index-cls", scope, scope.context, c, idx_cls),
                (("class-variants", idx_cls),),
                lambda: self._apply_load_subscr(
                    solver, scope, index_ctx, c, state.get_points_to(index_ctx)
                ),
                run_initial=False,
            )
            has_index = False
            has_hash = False
            for type_ref in state.types.mro(state.types.ref(idx_cls)):
                target = getattr(type_ref, "target", None)
                if isinstance(target, ClassObject):
                    try:
                        declared = target.ir.get_definitely_declared_names()
                    except Exception:
                        continue
                    if "__index__" in declared:
                        has_index = True
                    if "__hash__" in declared:
                        has_hash = True
            dunders_to_dispatch = []
            if has_index:
                dunders_to_dispatch.append("__index__")
            if has_hash and has_dict_base:
                dunders_to_dispatch.append("__hash__")
            for dunder_name in dunders_to_dispatch:
                idx_key = (f"subscr-{dunder_name}-dunder", scope, scope.context, c, idx_obj)
                if idx_key in self._installed_slice_ops:
                    continue
                self._installed_slice_ops.add(idx_key)
                tok = stable_token(idx_key)
                idx_holder = Variable(f"$index_recv@{tok}", VariableKind.TEMPORARY)
                idx_holder_ctx = state.get_variable(scope, scope.context, idx_holder)
                solver.handle_new_points_to(
                    idx_holder_ctx,
                    scope,
                    PointsToSet.singleton(idx_obj, arena=state.arena),
                )
                idx_fn = Variable(f"$index_fn@{tok}", VariableKind.TEMPORARY)
                idx_site = CallSite(
                    statement=c.site if c.site is not None else idx_cls.ir,
                    scope_name=scope.stmt.get_qualname(),
                )
                solver.add_constraint(
                    scope,
                    scope.context,
                    AttrReadConstraint(
                        base=idx_holder,
                        attr=dunder_name,
                        target=idx_fn,
                        call_site=idx_site,
                    ),
                )
                solver._schedule_optional_call(
                    scope,
                    scope.context,
                    state.get_variable(scope, scope.context, idx_fn),
                    idx_key,
                    lambda _callee: (),
                    (),
                    None,
                    idx_site,
                )
        if pts:
            has_str_base = any(
                (isinstance(obj, BuiltinInstanceObject) and obj.builtin_type == "str")
                or (isinstance(obj, ConstantObject) and isinstance(obj.value, str))
                or getattr(getattr(obj, "alloc_site", None), "kind", None) is AllocKind.STRING
                for obj in base_objects
            )
            if (
                has_str_base
                and ("load-subscr-str", scope, scope.context, c) not in self._installed_slice_ops
            ):
                self._installed_slice_ops.add(("load-subscr-str", scope, scope.context, c))
                target_ctx = state.get_variable(scope, scope.context, c.target)
                c_tok = stable_token((scope, scope.context, c.base, c.index, c.target))
                str_obj = AbstractObject(
                    context=scope.context,
                    alloc_site=AllocSite(
                        stmt=c.site if c.site is not None else f"<str-subscr:{c_tok}>",
                        kind=AllocKind.STRING,
                    ),
                )
                solver.handle_new_points_to(
                    target_ctx,
                    scope,
                    PointsToSet.singleton(str_obj, arena=state.arena),
                )
            has_bytes_base = any(
                (isinstance(obj, BuiltinInstanceObject) and obj.builtin_type == "bytes")
                or (isinstance(obj, ConstantObject) and isinstance(obj.value, bytes))
                for obj in base_objects
            )
            if has_bytes_base:
                target_ctx = state.get_variable(scope, scope.context, c.target)
                c_tok = stable_token((scope, scope.context, c.base, c.index, c.target))
                if (has_slice_index or non_slice_non_const) and (
                    "load-subscr-bytes-slice",
                    scope,
                    scope.context,
                    c,
                ) not in self._installed_slice_ops:
                    self._installed_slice_ops.add(
                        ("load-subscr-bytes-slice", scope, scope.context, c)
                    )
                    bytes_obj = BuiltinInstanceObject(
                        context=scope.context,
                        alloc_site=AllocSite(
                            stmt=c.site if c.site is not None else f"<bytes-subscr:{c_tok}>",
                            kind=AllocKind.OBJECT,
                        ),
                        builtin_type="bytes",
                    )
                    solver.handle_new_points_to(
                        target_ctx,
                        scope,
                        PointsToSet.singleton(bytes_obj, arena=state.arena),
                    )
                if (
                    non_slice_non_const
                    or any(
                        isinstance(idx.value, int) and not isinstance(idx.value, bool)
                        for idx in constant_indices
                    )
                ) and (
                    "load-subscr-bytes-int",
                    scope,
                    scope.context,
                    c,
                ) not in self._installed_slice_ops:
                    self._installed_slice_ops.add(
                        ("load-subscr-bytes-int", scope, scope.context, c)
                    )
                    int_obj = AbstractObject(
                        context=scope.context,
                        alloc_site=AllocSite(
                            stmt=c.site if c.site is not None else f"<bytes-idx:{c_tok}>",
                            kind=AllocKind.INTEGER,
                        ),
                    )
                    solver.handle_new_points_to(
                        target_ctx,
                        scope,
                        PointsToSet.singleton(int_obj, arena=state.arena),
                    )
        unresolved_negative_index = any(
            isinstance(idx.value, int)
            and not isinstance(idx.value, bool)
            and idx.value < 0
            and any(
                isinstance(base_obj, (ListObject, TupleObject))
                and (
                    self._literal_sequence_length(base_obj) is None
                    or (isinstance(base_obj, ListObject) and state.is_list_length_mutated(base_obj))
                )
                for base_obj in base_objects
            )
            for idx in constant_indices
        )
        precise = (
            bool(pts)
            and not has_slice_index
            and not non_slice_non_const
            and not unresolved_negative_index
            # Reads of a namespace view already redirect string keys to
            # named attribute cells and elem_only to dynamic writes.
            and all(
                obj in state._precise_container_objects
                or (
                    isinstance(obj, DictViewObject)
                    and all(isinstance(idx.value, str) for idx in constant_indices)
                )
                for obj in base_objects
            )
        )
        if precise:
            # Literal containers mirror key(i) and elem(); only values added
            # through an unknown position need the generic fallback.
            solver.add_constraint(
                scope,
                scope.context,
                LoadConstraint(c.base, elem_only(), c.target),
            )
        elif non_slice_non_const or not has_slice_index:
            # Always include elem() for containers whose key cells may not be
            # complete (append/update/starred unpacking, custom containers) and
            # for any index that is not a known constant.
            solver.add_constraint(
                scope,
                scope.context,
                LoadConstraint(c.base, elem(), c.target),
            )
        return True

    def _apply_store_subscr(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        variable: "Ctx",
        c: "StoreSubscrConstraint",
        pts: "PointsToSet",
    ):
        """Apply store constraint: base[index] = source."""

        state = solver.state
        # An empty index set means "the index is not known", not "no store
        # happens": keep the write visible through the generic element cell.
        unknown_index = len(pts) == 0
        negative_int_index = False
        stored_elem = False
        has_slice_index = False
        for index_obj in pts:
            if isinstance(index_obj, ConstantObject):
                field = key(index_obj.value)
                solver.add_constraint(
                    scope, scope.context, StoreConstraint(c.base, field, c.source)
                )
                stored_elem = True
                if (
                    isinstance(index_obj.value, int)
                    and not isinstance(index_obj.value, bool)
                    and index_obj.value < 0
                ):
                    negative_int_index = True
            elif isinstance(index_obj, BuiltinInstanceObject) and index_obj.builtin_type == "slice":
                has_slice_index = True
            else:
                unknown_index = True
        if has_slice_index:
            c_tok = stable_token((scope, scope.context, c.base, c.index, c.source))
            slice_src = Variable(name=f"$slice_store_elem@{c_tok}", kind=VariableKind.TEMPORARY)
            solver.add_constraint(scope, scope.context, LoadConstraint(c.source, elem(), slice_src))
            handler = solver.builtin_manager.get_handler() if solver.builtin_manager else None
            if handler is not None:
                slice_call = CallConstraint(
                    callee=Variable(name=f"$slice_store_iter@{c_tok}", kind=VariableKind.TEMPORARY),
                    args=(c.source,),
                    kwargs=(),
                    target=slice_src,
                    call_site=CallSite(
                        statement=c.site if c.site is not None else scope.stmt,
                        scope_name=scope.stmt.get_qualname(),
                    ),
                )
                for sub_c in handler._emit_iterable_elem_reads(
                    scope, scope.context, slice_call, c.source, slice_src, f"slice_store_{c_tok}"
                ):
                    solver.add_constraint(scope, scope.context, sub_c)
            solver.add_constraint(scope, scope.context, StoreConstraint(c.base, elem(), slice_src))
            solver.add_constraint(
                scope, scope.context, StoreConstraint(c.base, elem_only(), slice_src)
            )
        if unknown_index or stored_elem:
            solver.add_constraint(scope, scope.context, StoreConstraint(c.base, elem(), c.source))
        if unknown_index or negative_int_index:
            solver.add_constraint(
                scope, scope.context, StoreConstraint(c.base, elem_only(), c.source)
            )
        # Remember the key objects so ``keys()``/``items()``/iteration can
        # enumerate them (``key(name)`` cells are not enumerable).
        solver.add_constraint(scope, scope.context, StoreConstraint(c.base, dict_keys(), c.index))
        return True

    def handle_new_constraint(
        self, solver: "PointerSolver", scope: "Scope", constraint: "Constraint"
    ) -> bool:
        state = solver.state
        if isinstance(constraint, LoadSubscrConstraint):
            index = state.get_variable(scope, scope.context, constraint.index)
            state.constraints.add(scope, index, constraint)
            index_pts = state.get_points_to(index)
            if len(index_pts) > 0:
                self._apply_load_subscr(solver, scope, index, constraint, index_pts)
            else:
                solver.record_empty_subscript(scope, constraint)
            return True
        elif isinstance(constraint, StoreSubscrConstraint):
            index = state.get_variable(scope, scope.context, constraint.index)
            state.constraints.add(scope, index, constraint)
            index_pts = state.get_points_to(index)
            if len(index_pts) > 0:
                self._apply_store_subscr(solver, scope, index, constraint, index_pts)
            else:
                solver.record_empty_subscript(scope, constraint)
            return True
        return False
