"""Dict constructors, mapping mutators/views, pair unpacking, and fromkeys/popitem."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..constraints import (
    AllocConstraint,
    CallConstraint,
    CopyConstraint,
    LoadConstraint,
    LoadSubscrConstraint,
    StoreConstraint,
    StoreSubscrConstraint,
)
from ..heap_model import attr, dict_keys, elem, elem_only, is_dunder_name, key
from ..object import (
    AllocKind,
    AllocSite,
    BuiltinClassObject,
    BuiltinFunctionObject,
    BuiltinInstanceObject,
    BuiltinMethodObject,
    ClassObject,
    ConstantObject,
    DictObject,
    DictViewObject,
    InstanceObject,
    TupleObject,
)
from ..points_to_set import PointsToSet
from ..stable_key import stable_token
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


class _MappingBuiltinsMixin:
    """Dict constructors, mapping mutators/views, pair unpacking, and fromkeys/popitem."""

    def _handle_dict_constructor(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle dict() constructor call."""
        constraints = []

        if not call.target:
            return constraints

        alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.DICT)
        constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
        constraints.extend(self.populate_dict_from_call_args(scope, context, call, call.target))
        return constraints

    def populate_dict_from_call_args(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        target_var: "Variable",
    ) -> List["Constraint"]:
        """Populate ``target_var`` using ``dict(*args, **kwargs)`` initialization semantics."""
        constraints: List["Constraint"] = []
        if len(call.args) > 0:
            constraints.extend(
                self._populate_dict_from_iterable(
                    scope, context, call, call.args[0], target_var=target_var
                )
            )

        for kw_name, kw_var in call.kwargs:
            if kw_name is None:
                expanded_elem_var = self._make_temp_var("dict_ctor_kwargs_elem", call)
                constraints.append(
                    LoadConstraint(
                        base=kw_var,
                        field=elem(),
                        target=expanded_elem_var,
                    )
                )
                constraints.append(
                    StoreConstraint(
                        base=target_var,
                        field=elem(),
                        source=expanded_elem_var,
                    )
                )
                constraints.append(
                    StoreConstraint(
                        base=target_var,
                        field=elem_only(),
                        source=expanded_elem_var,
                    )
                )
                continue

            constraints.append(
                StoreConstraint(
                    base=target_var,
                    field=key(kw_name),
                    source=kw_var,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=target_var,
                    field=elem(),
                    source=kw_var,
                )
            )

        return constraints

    def _populate_dict_from_iterable(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        source_var: "Variable",
        *,
        target_var: Optional["Variable"] = None,
    ) -> List["Constraint"]:
        """Populate ``dict(target)`` from a mapping or an iterable of pairs.

        ``dict(mapping)`` copies keys and values; ``dict(pairs)`` (for example
        ``dict(zip(keys, values))``) unpacks each pair.  Both forms used to be
        modelled as "the iterable's elements are the values", which silently
        returned the pair tuple for ``d[key]``.
        """
        dst_var = target_var if target_var is not None else call.target
        if dst_var is None:
            return []
        solver = self._solver
        if solver is None:
            elem_var = self._make_temp_var("dict_ctor_elem", call)
            return [
                LoadConstraint(base=source_var, field=elem(), target=elem_var),
                StoreConstraint(base=dst_var, field=elem(), source=elem_var),
                StoreConstraint(base=dst_var, field=elem_only(), source=elem_var),
            ]

        def is_dict_like(obj) -> bool:
            return isinstance(obj, DictObject) or (
                isinstance(obj, InstanceObject)
                and self.state.builtin_base_name(obj.class_obj) == "dict"
            )

        def emit() -> None:
            source_ctx = self.state.get_variable(scope, context, source_var)
            points = self.state.get_points_to(source_ctx)
            if not points:
                return
            if any(is_dict_like(obj) for obj in points):
                for field, suffix in ((dict_keys(), "key"), (elem(), "value")):
                    tmp_var = self._make_temp_var(f"dict_ctor_{suffix}", call)
                    solver.add_constraint(
                        scope,
                        context,
                        LoadConstraint(base=source_var, field=field, target=tmp_var),
                    )
                    solver.add_constraint(
                        scope,
                        context,
                        StoreConstraint(base=dst_var, field=field, source=tmp_var),
                    )
                    if suffix == "value":
                        solver.add_constraint(
                            scope,
                            context,
                            StoreConstraint(base=dst_var, field=elem_only(), source=tmp_var),
                        )
            if any(not is_dict_like(obj) for obj in points):
                self._install_pair_unpacking(
                    scope,
                    context,
                    call,
                    source_var,
                    target_var=dst_var,
                )

        self._defer_on_source(
            ("dict-ctor-source", scope, context, call, dst_var), scope, context, source_var, emit
        )
        return []

    def _install_pair_unpacking(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        source_var: "Variable",
        *,
        target_var: "Variable",
        tag: str = "dict-pair-unpack",
    ) -> None:
        """Unpack ``(key, value)`` pairs flowing from ``source_var`` into ``target_var``."""
        solver = self._solver
        assert solver is not None
        install_key = (tag, scope, context, call, target_var, source_var)
        if install_key in self._installed_iteration_helpers:
            return
        self._installed_iteration_helpers.add(install_key)

        # ``dict(xs)`` / ``d.update(xs)`` iterates ``xs`` and unpacks each
        # element, so unwrap one level before reading positions 0 and 1.
        suffix = stable_token(install_key)
        pair_var = self._make_temp_var(f"dict_pair_{suffix}", call)
        key_var = self._make_temp_var(f"dict_pair_key_{suffix}", call)
        val_var = self._make_temp_var(f"dict_pair_value_{suffix}", call)
        solver.add_constraint(
            scope, context, LoadConstraint(base=source_var, field=elem(), target=pair_var)
        )
        solver.add_constraint(
            scope, context, LoadConstraint(base=pair_var, field=key(0), target=key_var)
        )
        solver.add_constraint(
            scope, context, LoadConstraint(base=pair_var, field=key(1), target=val_var)
        )
        solver.add_constraint(
            scope, context, LoadConstraint(base=pair_var, field=elem_only(), target=val_var)
        )
        solver.add_constraint(
            scope, context, StoreConstraint(base=target_var, field=elem(), source=val_var)
        )
        solver.add_constraint(
            scope, context, StoreConstraint(base=target_var, field=elem_only(), source=val_var)
        )
        solver.add_constraint(
            scope, context, StoreConstraint(base=target_var, field=dict_keys(), source=key_var)
        )

        key_ctx = self.state.get_variable(scope, context, key_var)

        def emit_keyed() -> None:
            for key_obj in self.state.get_points_to(key_ctx):
                if not isinstance(key_obj, ConstantObject):
                    continue
                value = key_obj.value
                if isinstance(value, bool) or not isinstance(value, (str, int)):
                    continue
                solver.add_constraint(
                    scope,
                    context,
                    StoreConstraint(base=target_var, field=key(value), source=val_var),
                )

        self.state.dependencies.subscribe(("dict-pair-key", install_key), (key_ctx,), emit_keyed)
        emit_keyed()

    def _handle_dict_get(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle dict.get(key, default=None).

        Loads from dict.key(k) if constant, else dict.elem().
        """
        constraints = []

        if len(call.args) > 0:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__hash__")
        if call.target and len(call.args) > 0 and method_obj.receiver_var:
            key_var = call.args[0]
            # Add LoadSubscrConstraint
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

        return constraints

    def _handle_dict_update(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle mapping, pair-iterable, starred, and keyword dict updates."""
        constraints: List["Constraint"] = []
        recv_var = method_obj.receiver_var
        if not recv_var:
            return constraints

        sources = []
        for index, (argument, starred) in enumerate(call.iter_args()):
            source = argument
            if starred:
                source = self._make_temp_var(f"dict_update_star_{index}", call)
                constraints.append(LoadConstraint(base=argument, field=elem(), target=source))
            sources.append(source)

        named_kwargs: List[Tuple[str, "Variable"]] = []
        for name, argument in call.kwargs:
            if name is None:
                sources.append(argument)
            else:
                named_kwargs.append((name, argument))

        solver = self._solver
        if named_kwargs:
            if solver is None:
                for name, argument in named_kwargs:
                    constraints.extend(
                        [
                            StoreConstraint(base=recv_var, field=key(name), source=argument),
                            StoreConstraint(base=recv_var, field=elem(), source=argument),
                            StoreConstraint(base=recv_var, field=elem_only(), source=argument),
                        ]
                    )
            else:
                recv_ctx = self.state.get_variable(scope, context, recv_var)
                wired_kwargs: Set[Tuple[object, str]] = set()

                def sync_named_kwargs() -> None:
                    for dst_obj in self.state.get_points_to(recv_ctx):
                        for kw_name, kw_arg in named_kwargs:
                            kw_edge = (dst_obj, kw_name)
                            if kw_edge in wired_kwargs:
                                continue
                            arg_ctx = self.state.get_variable(scope, context, kw_arg)
                            if isinstance(dst_obj, DictViewObject):
                                wired_kwargs.add(kw_edge)
                                dst_af = self.state.raw_field(
                                    scope, context, dst_obj.instance, attr(kw_name)
                                )
                                self.state._add_var_points_flow(arg_ctx, dst_af)
                                if not is_dunder_name(kw_name):
                                    self.state.register_named_attr_writer(dst_obj.instance, dst_af)
                            else:
                                wired_kwargs.add(kw_edge)
                                self.state._add_var_points_flow(
                                    arg_ctx,
                                    self.state.raw_field(scope, context, dst_obj, key(kw_name)),
                                )
                                self.state._add_var_points_flow(
                                    arg_ctx, self.state.raw_field(scope, context, dst_obj, elem())
                                )
                                key_obj = ConstantObject(
                                    context, AllocSite(call.stmt, AllocKind.CONSTANT), kw_name
                                )
                                dst_keys = self.state.raw_field(
                                    scope, context, dst_obj, dict_keys()
                                )
                                self.state._worklist.add(
                                    (
                                        scope,
                                        self.state.normal_node(dst_keys),
                                        PointsToSet.singleton(key_obj, arena=self.state.arena),
                                    )
                                )

                self.state.dependencies.subscribe(
                    ("dict-update-named-kwargs", scope, context, call, recv_var),
                    (recv_ctx,),
                    sync_named_kwargs,
                    run_initial=True,
                )

        for index, source in enumerate(sources):
            if solver is None:
                value_var = self._make_temp_var(f"dict_update_value_{index}", call)
                constraints.append(LoadConstraint(base=source, field=elem(), target=value_var))
                constraints.append(StoreConstraint(base=recv_var, field=elem(), source=value_var))
                constraints.append(
                    StoreConstraint(base=recv_var, field=elem_only(), source=value_var)
                )
                continue

            def emit(src_var: "Variable" = source, src_idx: int = index) -> None:
                src_ctx = self.state.get_variable(scope, context, src_var)
                points = self.state.get_points_to(src_ctx)
                if not points:
                    return
                if any(isinstance(obj, DictObject) for obj in points):
                    src_var_ctx = self.state.get_variable(scope, context, src_var)
                    recv_ctx = self.state.get_variable(scope, context, recv_var)
                    seen_src_objs: Set[DictObject] = set()
                    wired_keys: Set[Tuple[DictObject, object, object]] = set()
                    wired_unknown: Set[Tuple[DictObject, object]] = set()
                    subscribed_view_unknown: Set[Tuple[DictObject, object]] = set()

                    def sync_known_keys(
                        src_c: "Ctx[Any]" = src_var_ctx, dst_ctx: "Ctx[Any]" = recv_ctx
                    ) -> None:
                        for src_obj in self.state.get_points_to(src_c):
                            if not isinstance(src_obj, DictObject):
                                continue
                            if src_obj not in seen_src_objs:
                                seen_src_objs.add(src_obj)
                                keys_field = self.state.raw_field(
                                    scope, context, src_obj, dict_keys()
                                )

                                def copy_keys(
                                    s_obj: DictObject = src_obj,
                                    k_ctx: "Ctx[Any]" = keys_field,
                                ) -> None:
                                    dst_objs = list(self.state.get_points_to(dst_ctx))
                                    if not dst_objs:
                                        return
                                    for k_obj in self.state.get_points_to(k_ctx):
                                        if not isinstance(k_obj, ConstantObject) or not isinstance(
                                            k_obj.value, (str, int, float, bool)
                                        ):
                                            continue
                                        src_kf = self.state.raw_field(
                                            scope, context, s_obj, key(k_obj.value)
                                        )
                                        for dst_obj in dst_objs:
                                            edge_id = (s_obj, dst_obj, k_obj.value)
                                            if edge_id in wired_keys:
                                                continue
                                            if isinstance(dst_obj, DictViewObject):
                                                wired_keys.add(edge_id)
                                                if isinstance(k_obj.value, str):
                                                    dst_af = self.state.raw_field(
                                                        scope,
                                                        context,
                                                        dst_obj.instance,
                                                        attr(k_obj.value),
                                                    )
                                                    self.state._add_var_points_flow(src_kf, dst_af)
                                                    if not is_dunder_name(k_obj.value):
                                                        self.state.register_named_attr_writer(
                                                            dst_obj.instance, dst_af
                                                        )
                                            else:
                                                wired_keys.add(edge_id)
                                                dst_kf = self.state.raw_field(
                                                    scope, context, dst_obj, key(k_obj.value)
                                                )
                                                self.state._add_var_points_flow(src_kf, dst_kf)
                                                self.state._add_var_points_flow(
                                                    src_kf,
                                                    self.state.raw_field(
                                                        scope, context, dst_obj, elem()
                                                    ),
                                                )

                                self.state.dependencies.subscribe(
                                    (
                                        "dict-update-known-keys",
                                        scope,
                                        context,
                                        call,
                                        recv_var,
                                        src_idx,
                                        src_obj,
                                    ),
                                    (keys_field, dst_ctx),
                                    copy_keys,
                                    run_initial=True,
                                )

                            is_precise_src = src_obj in self.state._precise_container_objects
                            src_unk_field = elem_only() if is_precise_src else elem()
                            src_unk_ctx = self.state.raw_field(
                                scope, context, src_obj, src_unk_field
                            )
                            src_keys_ctx = self.state.raw_field(
                                scope, context, src_obj, dict_keys()
                            )
                            for dst_obj in self.state.get_points_to(dst_ctx):
                                pair = (src_obj, dst_obj)
                                if isinstance(dst_obj, DictViewObject):
                                    if pair in subscribed_view_unknown:
                                        continue
                                    subscribed_view_unknown.add(pair)

                                    def sync_view_dynamic(
                                        s_unk: "Ctx[Any]" = src_unk_ctx,
                                        inst: "AbstractObject" = dst_obj.instance,
                                    ) -> None:
                                        if not self.state.get_points_to(s_unk):
                                            return
                                        dyn_field = self.state.activate_dynamic_attr_writer(
                                            scope, context, inst
                                        )
                                        self.state._add_var_points_flow(s_unk, dyn_field)

                                    self.state.dependencies.subscribe(
                                        (
                                            "dict-update-view-dyn",
                                            scope,
                                            context,
                                            call,
                                            recv_var,
                                            src_idx,
                                            src_obj,
                                            dst_obj,
                                        ),
                                        (src_unk_ctx,),
                                        sync_view_dynamic,
                                        run_initial=True,
                                    )
                                else:
                                    if pair in wired_unknown:
                                        continue
                                    wired_unknown.add(pair)
                                    self.state._add_var_points_flow(
                                        src_keys_ctx,
                                        self.state.raw_field(scope, context, dst_obj, dict_keys()),
                                    )
                                    self.state._add_var_points_flow(
                                        src_unk_ctx,
                                        self.state.raw_field(scope, context, dst_obj, elem()),
                                    )
                                    self.state._add_var_points_flow(
                                        src_unk_ctx,
                                        self.state.raw_field(scope, context, dst_obj, elem_only()),
                                    )

                    self.state.dependencies.subscribe(
                        ("dict-update-known-key-sources", scope, context, call, recv_var, src_idx),
                        (src_var_ctx, recv_ctx),
                        sync_known_keys,
                        run_initial=True,
                    )
                if any(not isinstance(obj, DictObject) for obj in points):
                    self._install_pair_unpacking(
                        scope,
                        context,
                        call,
                        src_var,
                        target_var=recv_var,
                        tag=f"dict-update-pair-{src_idx}",
                    )

            self._defer_on_source(
                ("dict-update-source", scope, context, call, recv_var, index),
                scope,
                context,
                source,
                emit,
            )

        return constraints

    def _handle_dict_setdefault(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle dict.setdefault(key, default)."""
        constraints = []

        if len(call.args) > 0 and method_obj.receiver_var:
            key_var = call.args[0]
            if len(call.args) > 1:
                default_var = call.args[1]
                constraints.append(
                    StoreSubscrConstraint(
                        base=method_obj.receiver_var,
                        index=key_var,
                        source=default_var,
                    )
                )
                if call.target:
                    constraints.append(
                        CopyConstraint(
                            source=default_var,
                            target=call.target,
                        )
                    )
            if call.target:
                constraints.append(
                    LoadSubscrConstraint(
                        target=call.target,
                        base=method_obj.receiver_var,
                        index=key_var,
                    )
                )

        return constraints

    def _handle_dict_keys(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle dict.keys()."""
        constraints = []

        if call.target and method_obj.receiver_var:
            # Create dict_keys view object (supports iteration and set operations)
            if self._solver is not None:
                view_obj = BuiltinInstanceObject(
                    context,
                    AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT),
                    "dict_keys",
                )
                target_ctx = self.state.get_variable(scope, context, call.target)
                self._solver.handle_new_points_to(
                    target_ctx, scope, PointsToSet.singleton(view_obj, arena=self.state.arena)
                )
            else:
                alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
                constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
            key_var = self._make_temp_var("dict_keys_elem", call)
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

        return constraints

    def _handle_dict_values(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle dict.values()."""
        constraints = []

        if call.target and method_obj.receiver_var:
            # Create dict_values object that yields dict values
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
            elem_var = self._make_temp_var("dict_values_elem", call)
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

    def _alloc_precise_tuple(
        self,
        scope: "Scope",
        context: "AbstractContext",
        target_var: "Variable",
        alloc_stmt,
    ) -> Optional["Constraint"]:
        """Allocate a tuple with complete positional ``key(i)`` cells."""
        alloc_site = AllocSite(stmt=alloc_stmt, kind=AllocKind.TUPLE)
        if self._solver is not None:
            tuple_obj = TupleObject(context, alloc_site)
            target_ctx = self.state.get_variable(scope, context, target_var)
            self._solver.handle_new_points_to(
                target_ctx, scope, PointsToSet.singleton(tuple_obj, arena=self.state.arena)
            )
            self.state._precise_container_objects.add(tuple_obj)
            return None
        return AllocConstraint(target=target_var, alloc_site=alloc_site)

    def _handle_dict_items(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle dict.items()."""
        constraints = []

        if call.target and method_obj.receiver_var:
            # Create dict_items view object (supports iteration and set operations)
            if self._solver is not None:
                view_obj = BuiltinInstanceObject(
                    context,
                    AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT),
                    "dict_keys",
                )
                target_ctx = self.state.get_variable(scope, context, call.target)
                self._solver.handle_new_points_to(
                    target_ctx, scope, PointsToSet.singleton(view_obj, arena=self.state.arena)
                )
            else:
                alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
                constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
            tuple_var = self._make_temp_var("dict_items_tuple", call)
            alloc_constraint = self._alloc_precise_tuple(scope, context, tuple_var, call.stmt)
            if alloc_constraint is not None:
                constraints.append(alloc_constraint)
            constraints.append(
                StoreConstraint(
                    base=call.target,
                    field=elem(),
                    source=tuple_var,
                )
            )

            value_var = self._make_temp_var("dict_items_value", call)
            constraints.append(
                LoadConstraint(
                    base=method_obj.receiver_var,
                    field=elem(),
                    target=value_var,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=tuple_var,
                    field=key(1),
                    source=value_var,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=tuple_var,
                    field=elem(),
                    source=value_var,
                )
            )

            key_var = self._make_temp_var("dict_items_key", call)
            constraints.append(
                LoadConstraint(
                    base=method_obj.receiver_var,
                    field=dict_keys(),
                    target=key_var,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=tuple_var,
                    field=key(0),
                    source=key_var,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=tuple_var,
                    field=elem(),
                    source=key_var,
                )
            )

        return constraints

    def _handle_dict_popitem(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``dict.popitem()`` returning a ``(key, value)`` pair."""
        if not call.target or method_obj.receiver_var is None:
            return []
        key_var = self._make_temp_var("popitem_key", call)
        val_var = self._make_temp_var("popitem_val", call)
        constraints: List["Constraint"] = []
        alloc_constraint = self._alloc_precise_tuple(scope, context, call.target, call.stmt)
        if alloc_constraint is not None:
            constraints.append(alloc_constraint)
        constraints.extend(
            [
                LoadConstraint(base=method_obj.receiver_var, field=dict_keys(), target=key_var),
                LoadConstraint(base=method_obj.receiver_var, field=elem(), target=val_var),
                StoreConstraint(base=call.target, field=key(0), source=key_var),
                StoreConstraint(base=call.target, field=key(1), source=val_var),
                StoreConstraint(base=call.target, field=elem(), source=key_var),
                StoreConstraint(base=call.target, field=elem(), source=val_var),
            ]
        )
        return constraints

    def _handle_dict_fromkeys(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``dict.fromkeys(iterable, value=None)`` and dict subclasses."""
        recv = method_obj.receiver
        is_dict_subclass = (
            isinstance(recv, ClassObject)
            and self.state is not None
            and self.state.builtin_base_name(recv) == "dict"
        )
        is_dict_ctor = (
            (isinstance(recv, BuiltinFunctionObject) and recv.function_name == "dict")
            or (isinstance(recv, BuiltinClassObject) and recv.builtin_name == "dict")
            or is_dict_subclass
            or self._infer_container_type(recv) == "dict"
        )
        if not is_dict_ctor:
            return self._handle_generic_method(scope, context, call, method_obj)
        constraints: List["Constraint"] = []
        if not call.target or not call.args:
            return constraints
        if is_dict_subclass and self._solver is not None:
            inst = InstanceObject(
                context=context,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT),
                class_obj=recv,
            )
            target_ctx = self.state.get_variable(scope, context, call.target)
            self._solver.handle_new_points_to(
                target_ctx, scope, PointsToSet.singleton(inst, arena=self.state.arena)
            )
        else:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.DICT)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
        key_var = self._make_temp_var("fromkeys_key", call)
        constraints.extend(
            self._emit_iterable_elem_reads(
                scope, context, call, call.args[0], key_var, "fromkeys_key"
            )
        )
        constraints.append(StoreConstraint(base=call.target, field=dict_keys(), source=key_var))
        if len(call.args) > 1:
            value_var = call.args[1]
        else:
            value_var = self._make_temp_var("fromkeys_default", call)
            default_ctx = self.state.get_variable(scope, context, value_var)
            none_obj = ConstantObject(context, AllocSite(call.stmt, AllocKind.CONSTANT), None)
            self.state._worklist.add(
                (
                    scope,
                    self.state.normal_node(default_ctx),
                    PointsToSet.singleton(none_obj, arena=self.state.arena),
                )
            )
        constraints.append(StoreConstraint(base=call.target, field=elem(), source=value_var))
        constraints.append(StoreConstraint(base=call.target, field=elem_only(), source=value_var))
        return constraints
