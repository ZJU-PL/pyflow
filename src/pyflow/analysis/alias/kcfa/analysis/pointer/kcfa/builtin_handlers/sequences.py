"""List, tuple, set constructors, container accessors/mutators, and sequence operators."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List, Optional, Set

from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..constraints import (
    AllocConstraint,
    AttrReadConstraint,
    CallConstraint,
    CopyConstraint,
    LoadConstraint,
    LoadSubscrConstraint,
    StoreConstraint,
    StoreSubscrConstraint,
)
from ..heap_model import attr, dict_keys, elem, elem_only, key
from ..object import (
    AllocKind,
    AllocSite,
    BuiltinClassObject,
    BuiltinFunctionObject,
    BuiltinInstanceObject,
    BuiltinMethodObject,
    ClassObject,
    ConstantObject,
    FrozenSetObject,
    GeneratorObject,
    InstanceObject,
    ByteArrayObject,
    ListObject,
    TupleObject,
)
from ..pointer_flow_graph import NormalNode
from ..points_to_set import PointsToSet
from ..variable import Variable

if TYPE_CHECKING:
    from ..config import Config
    from ..constraints import Constraint
    from ..context import AbstractContext, Ctx, Scope
    from ..object import AbstractObject
    from ..solver import PointerSolver
    from ..state import PointerAnalysisState
    from ..variable import FieldAccess

logger = logging.getLogger(__name__)
EXCEPTION_BUILTINS = BUILTIN_EXCEPTION_NAMES


class _SequenceBuiltinsMixin:
    """List, tuple, set constructors, container accessors/mutators, and sequence operators."""

    def _populate_sequence_from_iterable(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        seq_obj: "AbstractObject",
        prefix: str,
    ) -> List["Constraint"]:
        """Populate a synchronous ``list(src)``/``tuple(src)`` while preserving positional keys."""
        target_ctx = self.state.get_variable(scope, context, call.target)
        self._solver.handle_new_points_to(
            target_ctx, scope, PointsToSet.singleton(seq_obj, arena=self.state.arena)
        )
        self.state._precise_container_objects.add(seq_obj)
        if not call.args:
            return []

        source_var = call.args[0]
        elem_var = self._make_temp_var(f"{prefix}_elem", call)
        constraints = self._emit_iterable_elem_reads(
            scope, context, call, source_var, elem_var, prefix, note_target=call.target
        )
        constraints.append(StoreConstraint(base=call.target, field=elem(), source=elem_var))
        entry = (scope, context, source_var, elem_var)
        entries = self.state._sequence_copy_sources[seq_obj]
        if entry not in entries:
            entries.append(entry)

        self._defer_on_source(
            (f"{prefix}-positional-copy", scope, context, call, seq_obj),
            scope,
            context,
            source_var,
            lambda: self.state.sync_sequence_copy_sources(seq_obj),
        )
        return constraints

    def _handle_list_constructor(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle list() constructor call.

        ``list(mapping)`` yields the mapping's **keys**; every other iterable
        contributes its ``elem()`` values.
        """
        constraints = []

        if not call.target:
            return constraints

        solver = self._solver
        if solver is None:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.LIST)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
            if len(call.args) > 0:
                constraints.extend(
                    self._copy_iteration_values(scope, context, call, call.args[0], "list_ctor")
                )
            return constraints

        list_obj = ListObject(context, AllocSite(stmt=call.stmt, kind=AllocKind.LIST))
        return self._populate_sequence_from_iterable(scope, context, call, list_obj, "list_ctor")

    def _emit_iterable_elem_reads(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        source_var: "Variable",
        elem_var: "Variable",
        prefix: str,
        *,
        note_target: Optional["Variable"] = None,
    ) -> List["Constraint"]:
        """Populate ``elem_var`` from containers, mappings, and custom iterables."""
        solver = self._solver
        if solver is None:
            return [LoadConstraint(base=source_var, field=elem(), target=elem_var)]

        def emit() -> None:
            source_ctx = self.state.get_variable(scope, context, source_var)
            points = self.state.get_points_to(source_ctx)
            if not points:
                return
            self._emit_string_iteration_values(scope, context, points, elem_var, call.stmt)
            for field in (elem(), dict_keys()):
                if field not in self._iteration_fields(points):
                    continue
                solver.add_constraint(
                    scope,
                    context,
                    LoadConstraint(base=source_var, field=field, target=elem_var),
                )
            needs_dunder_iter = False
            needs_getitem_iter = False
            for obj in points:
                if isinstance(obj, ClassObject):
                    if self._class_has_metaclass_dunder(obj, "__iter__"):
                        needs_dunder_iter = True
                    elif self._class_has_metaclass_dunder(obj, "__getitem__"):
                        needs_getitem_iter = True
                    continue
                if not isinstance(obj, InstanceObject):
                    continue
                if isinstance(getattr(obj, "class_obj", None), ClassObject):
                    self.state.dependencies.subscribe(
                        (
                            "iter-elem-cls",
                            scope,
                            context,
                            call,
                            source_var,
                            elem_var,
                            obj.class_obj,
                        ),
                        (("class-variants", obj.class_obj),),
                        emit,
                        run_initial=False,
                    )
                has_iter, has_getitem, is_container = self._instance_iter_capabilities(obj)
                if has_iter or (not has_getitem and not is_container):
                    needs_dunder_iter = True
                elif has_getitem and not is_container:
                    needs_getitem_iter = True
            if needs_getitem_iter:
                self._install_getitem_elem_call(
                    scope,
                    context,
                    call,
                    source_var,
                    elem_var,
                    context,
                    key_tag=f"{prefix}-getitem",
                )
            if needs_dunder_iter:
                install_key = ("iter-elem-dunder", scope, context, call, source_var, elem_var)
                if install_key not in self._installed_iteration_helpers:
                    self._installed_iteration_helpers.add(install_key)
                    iter_method = self._make_temp_var(f"optional_callee@{prefix}_iter_m", call)
                    iter_obj = self._make_temp_var(f"{prefix}_iter_obj", call)
                    next_method = self._make_temp_var(f"optional_callee@{prefix}_next_m", call)
                    direct_next = self._make_temp_var(f"optional_callee@{prefix}_direct_next", call)
                    for src, attr_name, fn_var, tgt in (
                        (source_var, "__iter__", iter_method, iter_obj),
                        (iter_obj, "__next__", next_method, elem_var),
                        (source_var, "__next__", direct_next, elem_var),
                    ):
                        solver.add_constraint(
                            scope,
                            context,
                            AttrReadConstraint(
                                base=src,
                                attr=attr_name,
                                target=fn_var,
                                call_site=call.call_site,
                            ),
                        )
                        solver.add_constraint(
                            scope,
                            context,
                            CallConstraint(
                                callee=fn_var,
                                args=(),
                                kwargs=(),
                                target=tgt,
                                call_site=call.call_site,
                            ),
                        )

                    def emit_iter_result(io=iter_obj) -> None:
                        iter_ctx = self.state.get_variable(scope, context, io)
                        iter_points = self.state.get_points_to(iter_ctx)
                        if not iter_points:
                            return
                        self._emit_string_iteration_values(
                            scope, context, iter_points, elem_var, call.stmt
                        )
                        for field in (elem(), dict_keys()):
                            if field not in self._iteration_fields(iter_points):
                                continue
                            solver.add_constraint(
                                scope,
                                context,
                                LoadConstraint(base=io, field=field, target=elem_var),
                            )

                    self._defer_on_source(
                        (f"{prefix}-iter-result", scope, context, call, iter_obj, elem_var),
                        scope,
                        context,
                        iter_obj,
                        emit_iter_result,
                    )

            needs_getitem_iter = False
            for obj in points:
                if isinstance(obj, ClassObject):
                    if not self._class_has_metaclass_dunder(
                        obj, "__iter__"
                    ) and self._class_has_metaclass_dunder(obj, "__getitem__"):
                        needs_getitem_iter = True
                        break
                    continue
                if not isinstance(obj, InstanceObject):
                    continue
                if isinstance(getattr(obj, "class_obj", None), ClassObject):
                    self.state.dependencies.subscribe(
                        (
                            f"{prefix}-iter-elem-cls",
                            scope,
                            context,
                            call,
                            source_var,
                            elem_var,
                            obj.class_obj,
                        ),
                        (("class-variants", obj.class_obj),),
                        emit,
                        run_initial=False,
                    )
                has_iter, has_getitem, is_container = self._instance_iter_capabilities(obj)
                if has_getitem and not has_iter and not is_container:
                    needs_getitem_iter = True
                    break
            if needs_getitem_iter:
                gi_key = ("iter-elem-getitem", scope, context, call, source_var, elem_var)
                if gi_key not in self._installed_iteration_helpers:
                    self._installed_iteration_helpers.add(gi_key)
                    idx_var = self._make_temp_var(f"{prefix}_gi_idx", call)
                    idx_ctx = self.state.get_variable(scope, context, idx_var)
                    idx_const = ConstantObject(
                        context,
                        AllocSite.constant(0, token=("iter_elem_gi_idx", id(call)), site=call.stmt),
                        0,
                    )
                    solver.handle_new_points_to(
                        idx_ctx, scope, PointsToSet.singleton(idx_const, arena=self.state.arena)
                    )
                    gi_var = self._make_temp_var(f"optional_callee@{prefix}_gi", call)
                    solver.add_constraint(
                        scope,
                        context,
                        AttrReadConstraint(
                            base=source_var,
                            attr="__getitem__",
                            target=gi_var,
                            call_site=call.call_site,
                        ),
                    )
                    solver.add_constraint(
                        scope,
                        context,
                        CallConstraint(
                            callee=gi_var,
                            args=(idx_var,),
                            kwargs=(),
                            target=elem_var,
                            call_site=call.call_site,
                        ),
                    )

        self._defer_on_source(
            (f"{prefix}-iter-elem", scope, context, call, source_var, elem_var),
            scope,
            context,
            source_var,
            emit,
        )
        return []

    def _copy_iteration_values(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        source_var: "Variable",
        prefix: str,
    ) -> List["Constraint"]:
        """Copy a source iterable's iteration values onto ``call.target``."""
        elem_var = self._make_temp_var(f"{prefix}_elem", call)
        constraints = self._emit_iterable_elem_reads(
            scope, context, call, source_var, elem_var, prefix, note_target=call.target
        )
        constraints.append(StoreConstraint(base=call.target, field=elem(), source=elem_var))
        return constraints

    def _handle_tuple_constructor(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle tuple() constructor call."""
        constraints = []

        if not call.target:
            return constraints

        if self._solver is None:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.TUPLE)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

            if len(call.args) > 0:
                constraints.extend(
                    self._copy_iteration_values(scope, context, call, call.args[0], "tuple_ctor")
                )

            return constraints

        tuple_obj = TupleObject(context, AllocSite(stmt=call.stmt, kind=AllocKind.TUPLE))
        return self._populate_sequence_from_iterable(scope, context, call, tuple_obj, "tuple_ctor")

    def _handle_frozenset_constructor(self, scope, context, call):
        if not call.target or self._solver is None:
            return self._handle_set_constructor(scope, context, call)
        target = self.state.get_variable(scope, context, call.target)
        result = FrozenSetObject(context, AllocSite(call.stmt, AllocKind.SET))
        self._solver.handle_new_points_to(
            target, scope, PointsToSet.singleton(result, arena=self.state.arena)
        )
        if not call.args:
            return []
        source = self.state.get_variable(scope, context, call.args[0])
        self.state.on_each_object(
            ("frozenset-identity", scope, context, call),
            source,
            lambda obj: self._solver.handle_new_points_to(
                target, scope, PointsToSet.singleton(obj, arena=self.state.arena)
            ),
            obj_types=FrozenSetObject,
        )
        return self._copy_iteration_values(scope, context, call, call.args[0], "frozenset_ctor")

    def _handle_set_constructor(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle set() constructor call."""
        constraints = []

        if not call.target:
            return constraints

        alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.SET)
        constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        if len(call.args) > 0:
            constraints.extend(
                self._copy_iteration_values(scope, context, call, call.args[0], "set_ctor")
            )

        return constraints

    def _mark_receiver_list_length_mutated(
        self,
        scope: "Scope",
        context: "AbstractContext",
        receiver_var: "Variable",
        call: "CallConstraint",
    ) -> None:
        """Mark all current and future ``ListObject`` receivers as length-mutated."""
        if self.state is None:
            return
        base_ctx_var = self.state.get_variable(scope, context, receiver_var)

        def propagate() -> None:
            for obj in self.state.get_points_to(base_ctx_var):
                if isinstance(obj, ListObject):
                    self.state.mark_list_length_mutated(obj)

        self.state.dependencies.subscribe(
            ("list-len-mutate", scope, context, call, receiver_var),
            (base_ctx_var,),
            propagate,
            run_initial=True,
        )

    def _handle_list_append(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle list.append(x).

        Stores x to list.elem() by directly setting up PFG edge and also adding
        a StoreConstraint as a fallback for cases where the receiver's points-to
        set is populated after this call.
        """
        constraints = []

        if len(call.args) > 0 and method_obj.receiver_var:
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            # Get the first argument (the item to append)
            item_var = call.args[0]
            if isinstance(method_obj.receiver, ByteArrayObject):
                self._install_user_special_method_call(scope, context, call, item_var, "__index__")

            # Get contextualized variables
            base_ctx_var = self.state.get_variable(scope, context, method_obj.receiver_var)
            item_ctx_var = self.state.get_variable(scope, context, item_var)

            # Directly set up the PFG edge from item to receiver.elem()
            # This handles cases where the receiver already has objects
            base_pts = self.state.get_points_to(base_ctx_var)
            for base_obj in base_pts:
                field_access = self.state.get_field(scope, context, base_obj, elem())
                self.state._add_var_points_flow(item_ctx_var, field_access)
                positional_only = self.state.get_field(scope, context, base_obj, elem_only())
                self.state._add_var_points_flow(item_ctx_var, positional_only)

            # ALSO add a StoreConstraint as fallback for lazy resolution
            # This ensures the store is captured even if the list object is created later
            constraints.append(
                StoreConstraint(base=method_obj.receiver_var, field=elem(), source=item_var)
            )
            constraints.append(
                StoreConstraint(base=method_obj.receiver_var, field=elem_only(), source=item_var)
            )

        return constraints

    def _handle_list_extend(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle list.extend(iterable).

        Loads from iterable.elem() and stores to list.elem().
        """
        constraints = []

        # Similar to append, but loads from iterable
        if len(call.args) > 0 and method_obj.receiver_var:
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            iterable_var = call.args[0]
            elem_var = self._make_temp_var("list_extend_elem", call)
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope, context, call, iterable_var, elem_var, "list_extend"
                )
            )
            if isinstance(method_obj.receiver, ByteArrayObject):
                self._install_user_special_method_call(scope, context, call, elem_var, "__index__")
            constraints.append(
                StoreConstraint(
                    base=method_obj.receiver_var,
                    field=elem(),
                    source=elem_var,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=method_obj.receiver_var,
                    field=elem_only(),
                    source=elem_var,
                )
            )

        return constraints

    def _handle_list_insert(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle list.insert(index, x).

        Stores x to list.elem().
        """
        constraints = []

        if len(call.args) > 0:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")
        if len(call.args) > 1 and method_obj.receiver_var:
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            item_var = call.args[1]  # Second arg is the item
            if isinstance(method_obj.receiver, ByteArrayObject):
                self._install_user_special_method_call(scope, context, call, item_var, "__index__")
            # Add constraint to store item to receiver.elem()
            constraints.append(
                StoreConstraint(
                    base=method_obj.receiver_var,
                    field=elem(),
                    source=item_var,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=method_obj.receiver_var,
                    field=elem_only(),
                    source=item_var,
                )
            )
            constraints.extend(
                self._demote_positional_list(scope, context, call, method_obj.receiver_var)
            )

        return constraints

    def _handle_list_pop(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle list.pop([index]).

        Loads from list.elem() to return value.
        """
        constraints = []

        if method_obj.receiver_var:
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            if len(call.args) > 0:
                self._install_user_special_method_call(
                    scope, context, call, call.args[0], "__index__"
                )
                constraints.extend(
                    self._demote_positional_list(scope, context, call, method_obj.receiver_var)
                )
        if call.target and method_obj.receiver_var:
            if len(call.args) > 0:
                index_var = call.args[0]
                constraints.append(
                    LoadSubscrConstraint(
                        target=call.target,
                        base=method_obj.receiver_var,
                        index=index_var,
                        site=call.stmt,
                    )
                )
            else:
                constraints.append(
                    LoadConstraint(
                        base=method_obj.receiver_var,
                        field=elem(),
                        target=call.target,
                    )
                )

        return constraints

    def _handle_container_getitem(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle container.__getitem__(key).

        For lists/tuples: loads from elem()
        For dicts: loads from key(k) if constant, else elem()
        """
        constraints = []

        if call.target and len(call.args) > 0 and method_obj.receiver_var:
            index_var = call.args[0]
            # Add LoadSubscrConstraint which will be resolved based on index type
            # This will be handled in solver's _apply_load_subscr
            constraints.append(
                LoadSubscrConstraint(
                    target=call.target,
                    base=method_obj.receiver_var,
                    index=index_var,
                    site=call.stmt,
                )
            )

        return constraints

    def _handle_container_setitem(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle container.__setitem__(key, value).

        Stores value to appropriate field based on key type.
        """
        constraints = []

        if len(call.args) > 1 and method_obj.receiver_var:
            key_var = call.args[0]
            value_var = call.args[1]
            container = self._infer_container_type(method_obj.receiver)
            if container in {"list", "bytearray", "memoryview"}:
                self._install_user_special_method_call(scope, context, call, key_var, "__index__")
            if (
                container in {"bytearray", "memoryview"}
                or self._binary_type(method_obj.receiver) == "bytearray"
            ):
                self._install_user_special_method_call(scope, context, call, value_var, "__index__")
                item = self._make_temp_var("byte_store_item", call)
                constraints.append(LoadConstraint(base=value_var, field=elem(), target=item))
                self._install_user_special_method_call(scope, context, call, item, "__index__")
            # Add StoreSubscrConstraint
            constraints.append(
                StoreSubscrConstraint(
                    base=method_obj.receiver_var,
                    index=key_var,
                    source=value_var,
                    site=call.stmt,
                )
            )

        return constraints

    def _demote_positional_list(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        list_var: "Variable",
    ) -> List["Constraint"]:
        """Mirror ``elem()`` into ``elem_only()`` per-list after index-shifting mutations.

        Wiring per-object edges (``obj.elem() -> obj.elem_only()``) preserves
        ``elem_only ⊆ elem`` without cross-contaminating unrelated objects
        sharing a polymorphic ``list_var``.
        """
        if self._solver is None:
            elem_var = self._make_temp_var("list_demoted_elem", call)
            return [
                LoadConstraint(base=list_var, field=elem(), target=elem_var),
                StoreConstraint(base=list_var, field=elem_only(), source=elem_var),
            ]
        list_ctx = self.state.get_variable(scope, context, list_var)
        wired: Set[object] = set()

        def sync_demote() -> None:
            for obj in self.state.get_points_to(list_ctx):
                if not isinstance(obj, ListObject) or obj in wired:
                    continue
                wired.add(obj)
                self.state._add_var_points_flow(
                    self.state.raw_field(scope, context, obj, elem()),
                    self.state.raw_field(scope, context, obj, elem_only()),
                )

        self.state.dependencies.subscribe(
            ("list-demote-positional", scope, context, call, list_var),
            (list_ctx,),
            sync_demote,
            run_initial=True,
        )
        return []

    def _handle_container_delitem(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``del container[key]``: shift positional list reads or hash dict keys."""
        container_type = self._infer_container_type(method_obj.receiver)
        if container_type == "dict" and call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__hash__")
        if container_type == "list" and method_obj.receiver_var is not None:
            if call.args:
                self._install_user_special_method_call(
                    scope, context, call, call.args[0], "__index__"
                )
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            return self._demote_positional_list(scope, context, call, method_obj.receiver_var)
        return []

    def _handle_container_iter(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle container.__iter__().

        Creates iterator object that yields container elements.
        """
        constraints = []

        if call.target and method_obj.receiver_var:
            if isinstance(method_obj.receiver, GeneratorObject) or (
                isinstance(method_obj.receiver, BuiltinInstanceObject)
                and method_obj.receiver.builtin_type in {"iterator", "file"}
            ):
                return [CopyConstraint(source=method_obj.receiver_var, target=call.target)]
            # Create iterator object
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.ITERATOR)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

            # Link iterator to container elements
            # The iterator's elem() field should point to container's elem()
            container_type = self._infer_container_type(method_obj.receiver)
            if container_type == "dict":
                key_var = self._make_temp_var("dict_iter_key", call)
                constraints.append(
                    LoadConstraint(
                        base=method_obj.receiver_var,
                        field=dict_keys(),
                        target=key_var,
                    )
                )
                constraints.append(
                    StoreConstraint(
                        base=call.target,
                        field=elem(),
                        source=key_var,
                    )
                )
            else:
                elem_var = self._make_temp_var("iter_elem", call)
                constraints.append(
                    LoadConstraint(
                        base=method_obj.receiver_var,
                        field=elem(),
                        target=elem_var,
                    )
                )
                constraints.append(
                    StoreConstraint(
                        base=call.target,
                        field=elem(),
                        source=elem_var,
                    )
                )

        return constraints

    def _handle_container_inplace_binop(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``list.__iadd__``, ``list.__imul__`` and ``X.__ior__``.

        In-place container operators mutate the receiver and return it.  The
        additional ``elem_only`` stores preserve soundness for later
        constant-index reads, which no longer fall back to ``elem()`` for
        literal containers.
        """
        container_type = self._infer_container_type(method_obj.receiver)
        if not method_obj.receiver_var:
            return []
        constraints: List["Constraint"] = []
        if container_type == "list" and call.args:
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            if method_obj.method_name == "__imul__":
                self._install_user_special_method_call(
                    scope, context, call, call.args[0], "__index__"
                )
            else:
                for idx, argument in enumerate(call.args):
                    elem_var = self._make_temp_var(f"inplace_list_elem_{idx}", call)
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope, context, call, argument, elem_var, f"list_iadd_{idx}"
                        )
                    )
                    constraints.append(
                        StoreConstraint(base=method_obj.receiver_var, field=elem(), source=elem_var)
                    )
                    constraints.append(
                        StoreConstraint(
                            base=method_obj.receiver_var,
                            field=elem_only(),
                            source=elem_var,
                        )
                    )
        elif container_type == "dict" and call.args:
            if method_obj.method_name == "__ior__":
                constraints.extend(self._handle_dict_update(scope, context, call, method_obj))
            else:
                for argument in call.args:
                    elem_var = self._make_temp_var("inplace_dict_elem", call)
                    keys_var = self._make_temp_var("inplace_dict_keys", call)
                    constraints.append(LoadConstraint(base=argument, field=elem(), target=elem_var))
                    constraints.append(
                        StoreConstraint(base=method_obj.receiver_var, field=elem(), source=elem_var)
                    )
                    constraints.append(
                        StoreConstraint(
                            base=method_obj.receiver_var,
                            field=elem_only(),
                            source=elem_var,
                        )
                    )
                    constraints.append(
                        LoadConstraint(base=argument, field=dict_keys(), target=keys_var)
                    )
                    constraints.append(
                        StoreConstraint(
                            base=method_obj.receiver_var,
                            field=dict_keys(),
                            source=keys_var,
                        )
                    )
        elif container_type == "set" and call.args:
            store_into_recv = method_obj.method_name not in {
                "difference_update",
                "__isub__",
            }
            for idx, (argument, is_starred) in enumerate(call.iter_args()):
                if is_starred:
                    outer_var = self._make_temp_var(f"inplace_set_star_{idx}", call)
                    elem_var = self._make_temp_var(f"inplace_set_star_elem_{idx}", call)
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope, context, call, argument, outer_var, f"iset_star_{idx}"
                        )
                    )
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope, context, call, outer_var, elem_var, f"iset_elem_{idx}"
                        )
                    )
                else:
                    elem_var = self._make_temp_var(f"inplace_set_elem_{idx}", call)
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope, context, call, argument, elem_var, f"iset_arg_{idx}"
                        )
                    )
                if store_into_recv:
                    constraints.append(
                        StoreConstraint(base=method_obj.receiver_var, field=elem(), source=elem_var)
                    )
        if call.target:
            constraints.append(CopyConstraint(source=method_obj.receiver_var, target=call.target))
        return constraints

    def _handle_container_binop(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``seq + seq``, ``seq * n``, and ``dict | dict``.

        The result is a fresh container of the receiver's kind whose generic
        element field receives the element flow of every container operand.
        Without this, ``l = l + [x]`` and ``d = d | other`` produced empty
        points-to sets while still reporting the analysis as complete.
        """
        container_type = self._infer_container_type(method_obj.receiver)
        if method_obj.method_name in {"__or__", "__ror__"} and (
            isinstance(
                method_obj.receiver,
                (ClassObject, BuiltinClassObject, BuiltinFunctionObject),
            )
            or (
                isinstance(method_obj.receiver, BuiltinInstanceObject)
                and method_obj.receiver.builtin_type == "UnionType"
            )
        ):
            return self._handle_type_union_binop(scope, context, call, method_obj)
        kind = {
            "list": AllocKind.LIST,
            "tuple": AllocKind.TUPLE,
            "set": AllocKind.SET,
            "dict": AllocKind.DICT,
        }.get(container_type)
        if kind is None:
            # Numeric arithmetic produces a fresh scalar of the same kind.
            # Without this, ``n - 1`` (and every derived index/value) was an
            # empty points-to set while the result claimed to be complete.
            numeric_kind = getattr(getattr(method_obj.receiver, "alloc_site", None), "kind", None)
            if isinstance(method_obj.receiver, ConstantObject):
                value = method_obj.receiver.value
                if isinstance(value, bool):
                    numeric_kind = AllocKind.BOOLEAN
                elif isinstance(value, int):
                    numeric_kind = AllocKind.INTEGER
                elif isinstance(value, float):
                    numeric_kind = AllocKind.FLOAT
            if numeric_kind in (AllocKind.INTEGER, AllocKind.BOOLEAN):
                if call.target:
                    return [
                        AllocConstraint(
                            target=call.target,
                            alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.INTEGER),
                        )
                    ]
                return []
            if numeric_kind is AllocKind.FLOAT:
                if call.target:
                    return [
                        AllocConstraint(
                            target=call.target,
                            alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.FLOAT),
                        )
                    ]
                return []
            if self._is_string_like(method_obj.receiver):
                if method_obj.method_name in {"__mul__", "__rmul__"} and call.args:
                    self._install_user_special_method_call(
                        scope, context, call, call.args[0], "__index__"
                    )
                if method_obj.method_name == "__mod__" and call.args:
                    arg_var = call.args[0]
                    template = getattr(method_obj.receiver, "value", None)
                    forward = not self._binary_type(method_obj.receiver) and (
                        not isinstance(template, str)
                        or (template.startswith("%") and template.endswith(("s", "r", "a")))
                    )
                    self._emit_user_format_hooks(
                        scope, context, call, arg_var, include_format=False, forward_result=forward
                    )
                    elem_var = self._make_temp_var("str_mod_elem", call)
                    self._emit_user_format_hooks(
                        scope, context, call, elem_var, include_format=False, forward_result=forward
                    )
                    self._install_str_percent_mapping_reads(
                        scope, context, call, method_obj, arg_var, elem_var
                    )
                    constraints = [LoadConstraint(base=arg_var, field=elem(), target=elem_var)]
                else:
                    constraints = []
                if self._binary_type(method_obj.receiver):
                    return constraints + self._handle_binary_result(
                        scope, context, call, method_obj
                    )
                if call.target:
                    constraints.append(
                        AllocConstraint(
                            target=call.target,
                            alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.STRING),
                        )
                    )
                return constraints
        if kind is None or not call.target or not method_obj.receiver_var:
            if method_obj.method_name in {"__mul__", "__rmul__"} and self._is_string_like(
                method_obj.receiver
            ):
                for arg in call.args:
                    self._install_user_special_method_call(scope, context, call, arg, "__index__")
            return []

        if method_obj.method_name in {"__mul__", "__rmul__"} and container_type in {
            "list",
            "tuple",
        }:
            for arg in call.args:
                self._install_user_special_method_call(scope, context, call, arg, "__index__")

        if isinstance(method_obj.receiver, ByteArrayObject):
            constraints = self._handle_binary_result(scope, context, call, method_obj)
        elif isinstance(method_obj.receiver, FrozenSetObject) and self._solver is not None:
            result = (
                method_obj.receiver
                if method_obj.method_name == "copy"
                else FrozenSetObject(context, AllocSite(call.stmt, AllocKind.SET))
            )
            self._solver.handle_new_points_to(
                self.state.get_variable(scope, context, call.target),
                scope,
                PointsToSet.singleton(result, arena=self.state.arena),
            )
            constraints = []
        else:
            constraints = [
                AllocConstraint(target=call.target, alloc_site=AllocSite(stmt=call.stmt, kind=kind))
            ]
        sources = [(method_obj.receiver_var, "recv")]
        is_set_filter_op = method_obj.method_name in {
            "difference",
            "__sub__",
        }
        if not is_set_filter_op:
            sources.extend((argument, f"arg{index}") for index, argument in enumerate(call.args))
        elif container_type in {"set", "frozenset"}:
            for index, argument in enumerate(call.args):
                rhs_elem = self._make_temp_var(f"set_filter_rhs_{index}", call)
                constraints.extend(
                    self._emit_iterable_elem_reads(
                        scope, context, call, argument, rhs_elem, f"cbinop_filter_{index}"
                    )
                )
        for source, label in sources:
            elem_var = self._make_temp_var(f"container_binop_elem_{label}", call)
            if (
                label != "recv"
                and container_type in {"set", "frozenset"}
                and method_obj.method_name
                in {"union", "symmetric_difference", "intersection", "__and__", "__or__", "__xor__"}
            ):
                constraints.extend(
                    self._emit_iterable_elem_reads(
                        scope, context, call, source, elem_var, f"cbinop_{label}"
                    )
                )
            else:
                constraints.append(LoadConstraint(base=source, field=elem(), target=elem_var))
            constraints.append(StoreConstraint(base=call.target, field=elem(), source=elem_var))
            if container_type == "dict":
                keys_var = self._make_temp_var(f"container_binop_keys_{label}", call)
                constraints.append(LoadConstraint(base=source, field=dict_keys(), target=keys_var))
                constraints.append(
                    StoreConstraint(base=call.target, field=dict_keys(), source=keys_var)
                )
        return constraints

    def _handle_type_union_binop(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model PEP 604 ``A | B`` type unions (``types.UnionType``)."""
        if not call.target or self._solver is None:
            return []
        solver = self._solver
        state = self.state
        union_obj = BuiltinInstanceObject(
            context=context,
            alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT),
            builtin_type="UnionType",
        )
        target_ctx = state.get_variable(scope, context, call.target)
        solver.handle_new_points_to(
            target_ctx, scope, PointsToSet.singleton(union_obj, arena=state.arena)
        )
        args_tuple = TupleObject(
            context=context,
            alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.TUPLE),
        )
        args_attr_ctx = state.raw_field(scope, context, union_obj, attr("__args__"))
        solver.handle_new_points_to(
            args_attr_ctx, scope, PointsToSet.singleton(args_tuple, arena=state.arena)
        )
        union_elem_ctx = state.raw_field(scope, context, union_obj, elem())
        tuple_elem_ctx = state.raw_field(scope, context, args_tuple, elem())
        state._add_var_points_flow(union_elem_ctx, tuple_elem_ctx)

        def publish_member(member_obj: "AbstractObject") -> None:
            if (
                isinstance(member_obj, BuiltinInstanceObject)
                and member_obj.builtin_type == "UnionType"
            ):
                nested_elem = state.raw_field(scope, context, member_obj, elem())
                state._add_var_points_flow(nested_elem, union_elem_ctx)
            else:
                solver.handle_new_points_to(
                    union_elem_ctx,
                    scope,
                    PointsToSet.singleton(member_obj, arena=state.arena),
                )

        publish_member(method_obj.receiver)
        if call.args:
            rhs_var = call.args[0]
            rhs_ctx = state.get_variable(scope, context, rhs_var)
            seen_rhs: Set["AbstractObject"] = set()

            def sync_rhs() -> None:
                for obj in state.get_points_to(rhs_ctx):
                    if obj not in seen_rhs:
                        seen_rhs.add(obj)
                        publish_member(obj)

            state.dependencies.subscribe(
                ("type-union-rhs", scope, context, call, union_obj),
                (rhs_ctx,),
                sync_rhs,
                run_initial=True,
            )
        return []

    def _handle_container_pop(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle container.pop(...) for list/dict/set."""
        constraints = []
        if not method_obj.receiver_var:
            return constraints

        container_type = self._infer_container_type(method_obj.receiver)
        if container_type == "dict" and len(call.args) > 0:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__hash__")
        if container_type == "list":
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            if len(call.args) > 0:
                self._install_user_special_method_call(
                    scope, context, call, call.args[0], "__index__"
                )
                constraints.extend(
                    self._demote_positional_list(scope, context, call, method_obj.receiver_var)
                )
        if not call.target:
            return constraints
        if container_type == "dict":
            if len(call.args) > 0:
                key_var = call.args[0]
                constraints.append(
                    LoadSubscrConstraint(
                        target=call.target,
                        base=method_obj.receiver_var,
                        index=key_var,
                        site=call.stmt,
                    )
                )
                if len(call.args) > 1:
                    default_var = call.args[1]
                    constraints.append(
                        CopyConstraint(
                            source=default_var,
                            target=call.target,
                        )
                    )
        elif container_type in {"list", "tuple", "set"}:
            if len(call.args) > 0 and container_type == "list":
                index_var = call.args[0]
                constraints.append(
                    LoadSubscrConstraint(
                        target=call.target,
                        base=method_obj.receiver_var,
                        index=index_var,
                        site=call.stmt,
                    )
                )
            else:
                constraints.append(
                    LoadConstraint(
                        base=method_obj.receiver_var,
                        field=elem(),
                        target=call.target,
                    )
                )
        return constraints

    def _handle_container_update(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle update() for dict/set by receiver type."""
        container_type = self._infer_container_type(method_obj.receiver)
        if container_type == "dict":
            return self._handle_dict_update(scope, context, call, method_obj)
        if container_type == "set":
            return self._handle_set_update(scope, context, call, method_obj)
        return []

    def _handle_set_add(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle set.add(x).

        Stores x to set.elem().
        """
        constraints = []

        if len(call.args) > 0 and method_obj.receiver_var:
            item_var = call.args[0]
            # Store item to receiver.elem()
            constraints.append(
                StoreConstraint(
                    base=method_obj.receiver_var,
                    field=elem(),
                    source=item_var,
                )
            )

        return constraints

    def _handle_set_update(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``set.update(*iterables)``."""
        constraints: List["Constraint"] = []

        if method_obj.receiver_var:
            for idx, (iterable_var, is_starred) in enumerate(call.iter_args()):
                if is_starred:
                    outer_var = self._make_temp_var(f"set_update_star_{idx}", call)
                    elem_var = self._make_temp_var(f"set_update_star_elem_{idx}", call)
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope, context, call, iterable_var, outer_var, f"set_upd_star_{idx}"
                        )
                    )
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope, context, call, outer_var, elem_var, f"set_upd_elem_{idx}"
                        )
                    )
                else:
                    elem_var = self._make_temp_var(f"set_update_elem_{idx}", call)
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope, context, call, iterable_var, elem_var, f"set_upd_{idx}"
                        )
                    )
                constraints.append(
                    StoreConstraint(
                        base=method_obj.receiver_var,
                        field=elem(),
                        source=elem_var,
                    )
                )

        return constraints

    def _handle_set_discard(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``set.discard(x)`` including key ``__hash__`` and element ``__eq__`` hooks."""
        if call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__hash__")
        return self._emit_container_eq_hooks(scope, context, call, method_obj)

    def _handle_container_contains(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``x in container`` including ``__hash__`` and ``__eq__`` hooks."""
        constraints = self._handle_bool_method(scope, context, call, method_obj)
        if not call.args or method_obj.receiver_var is None:
            return constraints
        ctype = self._infer_container_type(method_obj.receiver)
        if self._binary_type(method_obj.receiver):
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")
        if ctype in {"dict", "set", "frozenset"}:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__hash__")
            member_field = dict_keys() if ctype == "dict" else elem()
            member_var = self._make_temp_var("contains_member", call)
            self._install_user_special_method_call(
                scope, context, call, member_var, "__eq__", call_args=(call.args[0],)
            )
            self._install_user_special_method_call(
                scope, context, call, call.args[0], "__eq__", call_args=(member_var,)
            )
            constraints.append(
                LoadConstraint(base=method_obj.receiver_var, field=member_field, target=member_var)
            )
        elif ctype in {"list", "tuple", "dict_values"}:
            constraints.extend(self._emit_container_eq_hooks(scope, context, call, method_obj))
        return constraints

    def _emit_container_eq_hooks(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Invoke ``__eq__`` between container elements and the searched value."""
        if method_obj.receiver_var is None or not call.args:
            return []
        if self._infer_container_type(method_obj.receiver) not in {
            "list",
            "tuple",
            "set",
            "frozenset",
            "dict_values",
        }:
            return []
        elem_var = self._make_temp_var(f"seq_eq_elem_{method_obj.method_name}", call)
        self._install_user_special_method_call(
            scope, context, call, elem_var, "__eq__", call_args=(call.args[0],)
        )
        self._install_user_special_method_call(
            scope, context, call, call.args[0], "__eq__", call_args=(elem_var,)
        )
        return [LoadConstraint(base=method_obj.receiver_var, field=elem(), target=elem_var)]

    def _handle_set_predicate(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``set.issubset`` / ``issuperset`` / ``isdisjoint(iterable)``."""
        constraints: List["Constraint"] = []
        if call.args:
            elem_var = self._make_temp_var(f"set_pred_elem_{method_obj.method_name}", call)
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope, context, call, call.args[0], elem_var, f"set_{method_obj.method_name}"
                )
            )
            self._install_user_special_method_call(scope, context, call, elem_var, "__hash__")
        constraints.extend(self._handle_bool_method(scope, context, call, method_obj))
        return constraints

    def _handle_sequence_search(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``seq.index(x[, start[, stop]])`` and ``seq.count(x)``."""
        # Bytes accept an integer-like needle as well as integer bounds.
        start = 0 if self._binary_type(method_obj.receiver) else 1
        for arg in call.args[start:]:
            self._install_user_special_method_call(scope, context, call, arg, "__index__")
        constraints = []
        if method_obj.method_name in {"index", "count"} and start:
            constraints.extend(self._emit_container_eq_hooks(scope, context, call, method_obj))
        constraints.extend(self._handle_len_method(scope, context, call, method_obj))
        return constraints

    def _handle_set_remove(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``set.remove(x)`` and ``list.remove(x)``."""
        if call.args and self._binary_type(method_obj.receiver) == "bytearray":
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")
        if call.args and self._infer_container_type(method_obj.receiver) == "set":
            self._install_user_special_method_call(scope, context, call, call.args[0], "__hash__")
        constraints = self._emit_container_eq_hooks(scope, context, call, method_obj)
        if (
            self._infer_container_type(method_obj.receiver) == "list"
            and method_obj.receiver_var is not None
        ):
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            constraints.extend(
                self._demote_positional_list(scope, context, call, method_obj.receiver_var)
            )
        return constraints

    def _handle_list_sort(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle list.sort(*, key=None, reverse=False)."""
        constraints: List["Constraint"] = []
        if method_obj.receiver_var is not None:
            elem_var = self._make_temp_var("sort_elem", call)
            constraints.append(
                LoadConstraint(
                    base=method_obj.receiver_var,
                    field=elem(),
                    target=elem_var,
                )
            )
            self._emit_key_callback_calls(scope, context, call, (elem_var,))
            constraints.extend(
                self._demote_positional_list(scope, context, call, method_obj.receiver_var)
            )
        return constraints
