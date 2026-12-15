"""Generator/async-generator methods and namedtuple runtime helpers."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any, List, Set, Tuple

from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..constraints import (
    AllocConstraint,
    AttrReadConstraint,
    CallConstraint,
    CopyConstraint,
    LoadConstraint,
    StoreConstraint,
)
from ..heap_model import attr, dict_keys, elem, elem_only, key
from ..object import (
    AllocKind,
    AllocSite,
    BuiltinInstanceObject,
    BuiltinMethodObject,
    ClassObject,
    ConstantObject,
    CoroutineObject,
    DictObject,
    GeneratorObject,
    InstanceObject,
    ListObject,
    TupleObject,
)
from ..points_to_set import PointsToSet
from ..processor.calls.frame_channels import (
    AWAIT_RESULT_FIELD,
    CAUGHT_EXC_VAR,
    RAISED_EXC_FIELD,
    RAISED_EXC_VAR,
    SENT_FIELD,
    YIELD_FROM_DELEGATE_FIELD,
    YIELD_FROM_RETURN_FIELD,
    is_suspendable_object,
)
from ..stable_key import stable_token
from ..variable import Variable, VariableKind
from pyflow.ir.canonical import AllocSequence, ConstOperand, ContainerKind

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


class _GeneratorAndTupleBuiltinsMixin:
    """Generator/async-generator methods and namedtuple runtime helpers."""

    def _handle_namedtuple_fields_method(self, scope, context, call, method_obj):
        """Export or replace fields without merging values from different names."""
        solver = self._solver
        if solver is None or call.target is None:
            return []
        receiver = method_obj.receiver
        cls = receiver.class_obj
        names = tuple(spec["name"] for spec in solver._dataclass_field_specs(cls))
        if method_obj.method_name == "_asdict":
            mapping = DictObject(
                context,
                AllocSite.synthetic(
                    AllocKind.DICT,
                    ("namedtuple-asdict", stable_token(call)),
                    site=call.stmt,
                    literal_keys=names,
                ),
            )
            self.state._precise_container_objects.add(mapping)
            solver.handle_new_points_to(
                self.state.get_variable(scope, context, call.target),
                scope,
                PointsToSet.singleton(mapping, arena=self.state.arena),
            )
            keys = self.state.raw_field(scope, context, mapping, dict_keys())
            for name in names:
                value = self.state.raw_field(scope, context, receiver, attr(name))
                for field in (key(name), elem()):
                    self.state._add_var_points_flow(
                        value, self.state.raw_field(scope, context, mapping, field)
                    )
                key_obj = ConstantObject(
                    context,
                    AllocSite.constant(name, token=("namedtuple-key", name), site=call.stmt),
                    name,
                )
                solver.handle_new_points_to(
                    keys, scope, PointsToSet.singleton(key_obj, arena=self.state.arena)
                )
            return []

        # _replace builds a fresh instance, retaining fields not overridden.
        token = stable_token(receiver)
        constructor = self._make_temp_var(f"nt_replace_cls_{token}", call)
        solver.handle_new_points_to(
            self.state.get_variable(scope, context, constructor),
            scope,
            PointsToSet.singleton(cls, arena=self.state.arena),
        )
        constraints = []
        kwargs = []
        for name in names:
            arg, speculative, reads = self._extract_keyword_arg(
                scope, context, call, name, "nt_replace"
            )
            constraints.extend(reads)
            if arg is None or speculative:
                arg = arg or self._make_temp_var(f"nt_replace_{token}_{name}", call)
                self.state._add_var_points_flow(
                    self.state.raw_field(scope, context, receiver, attr(name)),
                    self.state.get_variable(scope, context, arg),
                )
            kwargs.append((name, arg))
        constraints.append(
            CallConstraint(
                callee=constructor,
                args=(),
                kwargs=tuple(kwargs),
                target=call.target,
                call_site=call.call_site,
            )
        )
        return constraints

    def _handle_namedtuple_make(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``NamedTuple._make(iterable)`` as ``cls(*iterable)``."""
        cls_obj = getattr(method_obj, "receiver", None)
        solver = self._solver
        if not isinstance(cls_obj, ClassObject) or solver is None or not call.args:
            return []
        cls_var = self._make_temp_var(f"nt_make_cls_{stable_token(cls_obj)}", call)
        cls_ctx = self.state.get_variable(scope, context, cls_var)
        solver.handle_new_points_to(
            cls_ctx, scope, PointsToSet.singleton(cls_obj, arena=self.state.arena)
        )
        return [
            CallConstraint(
                callee=cls_var,
                args=(call.args[0],),
                kwargs=(),
                target=call.target,
                call_site=call.call_site,
                starred=(True,),
            )
        ]

    def _namedtuple_field_name_lists(
        self, scope: "Scope", context: "AbstractContext", fields_var: "Variable"
    ) -> Tuple[List[List[str]], List["Ctx[Any]"]]:
        """Collect all currently resolvable namedtuple field-name lists and cells to watch."""
        fields_ctx = self.state.get_variable(scope, context, fields_var)
        results: List[List[str]] = []
        watch_cells: List["Ctx[Any]"] = []
        for obj in self.state.get_points_to(fields_ctx):
            if isinstance(obj, ConstantObject) and isinstance(obj.value, str):
                names = [name for name in re.split(r"[,\s]+", obj.value.strip()) if name]
                if names:
                    results.append(names)
                continue
            site = getattr(obj, "alloc_site", None)
            stmt = getattr(site, "stmt", None)
            elem_count: int | None = None
            if (
                isinstance(stmt, AllocSequence)
                and stmt.kind in (ContainerKind.LIST, ContainerKind.TUPLE)
                and not any(starred for _, starred in stmt.elements)
            ):
                elem_count = len(stmt.elements)
                direct_names = [
                    op.value
                    for op, _ in stmt.elements
                    if isinstance(op, ConstOperand) and isinstance(op.value, str)
                ]
                if len(direct_names) == elem_count and direct_names:
                    results.append(direct_names)
                    continue
            elif (
                isinstance(obj, (ListObject, TupleObject))
                and getattr(site, "positions_complete", None) is not False
            ):
                elem_count = getattr(site, "literal_length", None)
            if not elem_count:
                continue
            # Lowering materializes element string constants through indexed container
            # fields; recover the ordered names from the precise key(i) cells and
            # watch those cells so callers react once populated.
            scope_obj = self.state.get_internal_scope(obj) or scope
            options = []
            for index in range(elem_count):
                field_ctx = self.state.raw_field(scope_obj, obj.context, obj, key(index))
                watch_cells.append(field_ctx)
                candidates = list(self.state.get_points_to(field_ctx))
                for item in tuple(candidates):
                    if isinstance(item, (TupleObject, ListObject)):
                        first = self.state.raw_field(scope_obj, item.context, item, key(0))
                        watch_cells.append(first)
                        candidates.extend(self.state.get_points_to(first))
                options.append(
                    sorted(
                        {
                            v.value
                            for v in candidates
                            if isinstance(v, ConstantObject) and isinstance(v.value, str)
                        }
                    )
                )
            if all(options):
                # Binding consumes one field at a time. Cover each alternative
                # at its position without taking a Cartesian product.
                ordered = [names[0] for names in options]
                results.append(ordered)
                for index, names in enumerate(options):
                    for name in names[1:]:
                        results.append(ordered[:index] + [name] + ordered[index + 1 :])
        return results, watch_cells

    def _namedtuple_field_names(
        self, scope: "Scope", context: "AbstractContext", fields_var: "Variable"
    ) -> List[str]:
        lists, _ = self._namedtuple_field_name_lists(scope, context, fields_var)
        return lists[0] if lists else []

    def _handle_namedtuple_init(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Populate a namedtuple instance field-by-field (reactively)."""
        if len(call.args) < 3:
            return []
        obj_var, fields_var, args_var = call.args[0], call.args[1], call.args[2]
        kwargs_var = call.args[3] if len(call.args) > 3 else None
        defaults_var = call.args[4] if len(call.args) > 4 else None
        solver = self._solver
        if solver is None:
            constraints: List["Constraint"] = []
            names = self._namedtuple_field_names(scope, context, fields_var)
            for index, name in enumerate(names):
                value_var = self._make_temp_var(f"namedtuple_value_{index}", call)
                constraints.append(
                    LoadConstraint(base=args_var, field=key(index), target=value_var)
                )
                constraints.append(
                    StoreConstraint(base=obj_var, field=attr(name), source=value_var)
                )
            if kwargs_var is not None:
                for name in names:
                    kw_var = self._make_temp_var(f"namedtuple_kw_{name}", call)
                    constraints.append(
                        LoadConstraint(base=kwargs_var, field=key(name), target=kw_var)
                    )
                    constraints.append(
                        StoreConstraint(base=obj_var, field=attr(name), source=kw_var)
                    )
            return constraints

        fields_ctx = self.state.get_variable(scope, context, fields_var)
        defaults_ctx = (
            self.state.get_variable(scope, context, defaults_var)
            if defaults_var is not None
            else None
        )
        emitted_pos: Set[Tuple[int, str]] = set()
        emitted_kw: Set[str] = set()
        emitted_def: Set[Tuple[Any, ...]] = set()
        watched_cells: Set[object] = set()

        def sync_init() -> None:
            name_lists, extra_cells = self._namedtuple_field_name_lists(scope, context, fields_var)
            new_cells = [c for c in extra_cells if c not in watched_cells]
            if new_cells:
                watched_cells.update(new_cells)
                self.state.dependencies.subscribe(
                    ("namedtuple-init-cells", scope, context, call, len(watched_cells)),
                    tuple(new_cells),
                    sync_init,
                    run_initial=False,
                )
            for names in name_lists:
                for index, name in enumerate(names):
                    pair = (index, name)
                    if pair not in emitted_pos:
                        emitted_pos.add(pair)
                        value_var = self._make_temp_var(f"namedtuple_value_{index}_{name}", call)
                        solver.add_constraint(
                            scope,
                            context,
                            LoadConstraint(base=args_var, field=key(index), target=value_var),
                        )
                        solver.add_constraint(
                            scope,
                            context,
                            LoadConstraint(base=args_var, field=elem_only(), target=value_var),
                        )
                        solver.add_constraint(
                            scope,
                            context,
                            StoreConstraint(base=obj_var, field=attr(name), source=value_var),
                        )
                    if kwargs_var is not None and name not in emitted_kw:
                        emitted_kw.add(name)
                        kw_var = self._make_temp_var(f"namedtuple_kw_{name}", call)
                        solver.add_constraint(
                            scope,
                            context,
                            LoadConstraint(base=kwargs_var, field=key(name), target=kw_var),
                        )
                        solver.add_constraint(
                            scope,
                            context,
                            StoreConstraint(base=obj_var, field=attr(name), source=kw_var),
                        )
                if defaults_ctx is not None:
                    for def_obj in self.state.get_points_to(defaults_ctx):
                        if isinstance(def_obj, ConstantObject) and def_obj.value is None:
                            continue
                        site = getattr(def_obj, "alloc_site", None)
                        stmt = getattr(site, "stmt", None)
                        dlen: int | None = None
                        if isinstance(def_obj, (ListObject, TupleObject)):
                            if (
                                isinstance(stmt, AllocSequence)
                                and stmt.kind in (ContainerKind.LIST, ContainerKind.TUPLE)
                                and not any(starred for _, starred in stmt.elements)
                            ):
                                dlen = len(stmt.elements)
                            elif getattr(site, "positions_complete", None) is True:
                                dlen = getattr(site, "literal_length", None)
                        if dlen is not None and dlen <= len(names):
                            offset = len(names) - dlen
                            def_scope = self.state.get_internal_scope(def_obj) or scope
                            for i in range(dlen):
                                field_name = names[offset + i]
                                dkey = ("lit", def_obj, i, field_name)
                                if dkey in emitted_def:
                                    continue
                                emitted_def.add(dkey)
                                def_var = self._make_temp_var(
                                    f"namedtuple_def_{offset + i}_{field_name}_{stable_token(def_obj)}",
                                    call,
                                )
                                def_var_ctx = self.state.get_variable(scope, context, def_var)
                                src_cell = self.state.raw_field(
                                    def_scope, def_obj.context, def_obj, key(i)
                                )
                                self.state._add_var_points_flow(src_cell, def_var_ctx)
                                solver.add_constraint(
                                    scope,
                                    context,
                                    StoreConstraint(
                                        base=obj_var, field=attr(field_name), source=def_var
                                    ),
                                )
                        else:
                            def_scope = self.state.get_internal_scope(def_obj) or scope
                            src_elem = self.state.raw_field(
                                def_scope, def_obj.context, def_obj, elem()
                            )
                            for field_name in names:
                                dkey = ("elem", def_obj, field_name)
                                if dkey in emitted_def:
                                    continue
                                emitted_def.add(dkey)
                                def_var = self._make_temp_var(
                                    f"namedtuple_def_any_{field_name}_{stable_token(def_obj)}",
                                    call,
                                )
                                def_var_ctx = self.state.get_variable(scope, context, def_var)
                                self.state._add_var_points_flow(src_elem, def_var_ctx)
                                solver.add_constraint(
                                    scope,
                                    context,
                                    StoreConstraint(
                                        base=obj_var, field=attr(field_name), source=def_var
                                    ),
                                )

        watch_sources = (fields_ctx, defaults_ctx) if defaults_ctx is not None else (fields_ctx,)
        self.state.dependencies.subscribe(
            ("namedtuple-init", scope, context, call),
            watch_sources,
            sync_init,
            run_initial=True,
        )
        return []

    def _handle_namedtuple_fields(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Normalize ``collections.namedtuple`` field specifications into a tuple (reactively)."""
        if not call.target:
            return []
        if not call.args:
            return [
                AllocConstraint(
                    target=call.target, alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.TUPLE)
                )
            ]
        solver = self._solver
        if solver is None:
            return self._handle_tuple_constructor(scope, context, call)

        tuple_obj = TupleObject(context, AllocSite(stmt=call.stmt, kind=AllocKind.TUPLE))
        target_ctx = self.state.get_variable(scope, context, call.target)
        solver.handle_new_points_to(
            target_ctx, scope, PointsToSet.singleton(tuple_obj, arena=self.state.arena)
        )
        self.state._precise_container_objects.add(tuple_obj)
        elem_var = self.state.get_field(scope, context, tuple_obj, elem())
        elem_only_var = self.state.get_field(scope, context, tuple_obj, elem_only())

        fields_ctx = self.state.get_variable(scope, context, call.args[0])
        emitted_str: Set[Tuple[int, str]] = set()
        wired_objs: Set[object] = set()

        def sync_fields() -> None:
            for obj in self.state.get_points_to(fields_ctx):
                if isinstance(obj, ConstantObject) and isinstance(obj.value, str):
                    names = [name for name in re.split(r"[,\s]+", obj.value.strip()) if name]
                    for index, name in enumerate(names):
                        pair = (index, name)
                        if pair in emitted_str:
                            continue
                        emitted_str.add(pair)
                        const_obj = ConstantObject(
                            context,
                            AllocSite(f"<namedtuple-field:{index}:{name}>", AllocKind.CONSTANT),
                            name,
                        )
                        pts = PointsToSet.singleton(const_obj, arena=self.state.arena)
                        idx_var = self.state.get_field(scope, context, tuple_obj, key(index))
                        solver.handle_new_points_to(idx_var, scope, pts)
                        solver.handle_new_points_to(elem_var, scope, pts)
                    continue
                if obj in wired_objs:
                    continue
                wired_objs.add(obj)
                site = getattr(obj, "alloc_site", None)
                stmt = getattr(site, "stmt", None)
                elem_count: int | None = None
                if isinstance(obj, (ListObject, TupleObject)):
                    if (
                        isinstance(stmt, AllocSequence)
                        and stmt.kind in (ContainerKind.LIST, ContainerKind.TUPLE)
                        and not any(starred for _, starred in stmt.elements)
                    ):
                        elem_count = len(stmt.elements)
                    elif getattr(site, "positions_complete", None) is not False:
                        elem_count = getattr(site, "literal_length", None)
                if elem_count is not None:
                    scope_obj = self.state.get_internal_scope(obj) or scope
                    for index in range(elem_count):
                        src_key = self.state.raw_field(scope_obj, obj.context, obj, key(index))
                        dst_key = self.state.get_field(scope, context, tuple_obj, key(index))

                        def project(item, dst=dst_key):
                            if isinstance(item, (TupleObject, ListObject)):
                                first = self.state.raw_field(scope, item.context, item, key(0))
                                self.state._add_var_points_flow(first, dst)
                                self.state._add_var_points_flow(first, elem_var)
                            else:
                                pts = PointsToSet.singleton(item, arena=self.state.arena)
                                solver.handle_new_points_to(dst, scope, pts)
                                solver.handle_new_points_to(elem_var, scope, pts)

                        self.state.on_each_object(
                            ("namedtuple-field-name", tuple_obj, src_key, dst_key), src_key, project
                        )
                    src_elem_only = self.state.raw_field(scope_obj, obj.context, obj, elem_only())
                    self.state._add_var_points_flow(src_elem_only, elem_only_var)
                    self.state._add_var_points_flow(src_elem_only, elem_var)
                else:
                    scope_obj = self.state.get_internal_scope(obj) or scope
                    src_elem = self.state.raw_field(scope_obj, obj.context, obj, elem())
                    self.state._add_var_points_flow(src_elem, elem_var)
                    self.state._add_var_points_flow(src_elem, elem_only_var)

        self.state.dependencies.subscribe(
            ("namedtuple-fields", scope, context, call),
            (fields_ctx,),
            sync_fields,
            run_initial=True,
        )
        return []

    def _emit_generator_stop_iteration(
        self, call: "CallConstraint", gen_var: "Variable"
    ) -> List["Constraint"]:
        """Synthesize ``StopIteration(value=gen.$yield_from_return)`` for exception handlers."""
        stop_site = AllocSite.synthetic(
            AllocKind.OBJECT,
            ("stop_iter", id(call)),
            name="StopIteration",
            site=call.stmt,
        )
        stop_var = self._make_temp_var("gen_stop_iteration", call)
        args_var = self._make_temp_var("gen_stop_args", call)
        ret_var = self._make_temp_var("gen_stop_value", call)
        raised_var = self._make_temp_var("gen_body_raised", call)
        return [
            AllocConstraint(
                target=stop_var,
                alloc_site=stop_site,
            ),
            LoadConstraint(
                base=gen_var,
                field=attr(YIELD_FROM_RETURN_FIELD),
                target=ret_var,
            ),
            LoadConstraint(
                base=gen_var,
                field=attr(AWAIT_RESULT_FIELD),
                target=ret_var,
            ),
            LoadConstraint(
                base=gen_var,
                field=attr(RAISED_EXC_FIELD),
                target=raised_var,
            ),
            StoreConstraint(
                base=stop_var,
                field=attr("value"),
                source=ret_var,
            ),
            AllocConstraint(target=args_var, alloc_site=AllocSite(call.stmt, AllocKind.TUPLE)),
            StoreConstraint(base=args_var, field=key(0), source=ret_var),
            StoreConstraint(base=args_var, field=elem(), source=ret_var),
            StoreConstraint(base=stop_var, field=attr("args"), source=args_var),
            CopyConstraint(
                source=stop_var,
                target=Variable(name=RAISED_EXC_VAR, kind=VariableKind.TEMPORARY),
            ),
            CopyConstraint(
                source=stop_var,
                target=Variable(name=CAUGHT_EXC_VAR, kind=VariableKind.TEMPORARY),
            ),
            CopyConstraint(
                source=raised_var,
                target=Variable(name=RAISED_EXC_VAR, kind=VariableKind.TEMPORARY),
            ),
            CopyConstraint(
                source=raised_var,
                target=Variable(name=CAUGHT_EXC_VAR, kind=VariableKind.TEMPORARY),
            ),
        ]

    def _handle_generator_next(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``generator.__next__()`` yielding from ``elem()``."""
        if (
            isinstance(method_obj.receiver, BuiltinInstanceObject)
            and method_obj.receiver.builtin_type == "iterator"
        ):
            if method_obj.receiver_var is not None and call.target is not None:
                return [
                    LoadConstraint(base=method_obj.receiver_var, field=elem(), target=call.target)
                ]
            return []
        if not isinstance(method_obj.receiver, GeneratorObject):
            return self._handle_generic_method(scope, context, call, method_obj)
        if method_obj.receiver_var is None:
            return []
        constraints: List["Constraint"] = self._emit_generator_stop_iteration(
            call, method_obj.receiver_var
        )
        if call.target is not None:
            constraints.append(
                LoadConstraint(
                    base=method_obj.receiver_var,
                    field=elem(),
                    target=call.target,
                )
            )
        return constraints

    @staticmethod
    def _is_gen_or_coro(obj: Any) -> bool:
        return is_suspendable_object(obj)

    def _forward_delegate_method(self, scope, context, call, method_obj):
        """Follow live yield-from chains to user iterators, including late delegates."""
        solver = self._solver
        if solver is None:
            return
        seen = set()
        name = method_obj.method_name

        def visit(obj):
            if obj in seen:
                return
            seen.add(obj)
            if self._is_gen_or_coro(obj):
                field = self.state.raw_field(scope, context, obj, attr(YIELD_FROM_DELEGATE_FIELD))
                self.state.on_each_object(
                    ("delegate-method", scope, context, call, name, obj), field, visit
                )
            elif isinstance(obj, InstanceObject):
                # Do not synthesize another generator.send/throw on a cycle.
                token = stable_token(obj, name)
                receiver = self._make_temp_var(f"delegate@{token}", call)
                fn = self._make_temp_var(f"optional_callee@delegate@{token}", call)
                solver.handle_new_points_to(
                    self.state.get_variable(scope, context, receiver),
                    scope,
                    PointsToSet.singleton(obj, arena=self.state.arena),
                )
                solver.add_constraint(
                    scope, context, AttrReadConstraint(receiver, name, fn, call.call_site)
                )
                solver.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=fn,
                        args=call.args,
                        kwargs=call.kwargs,
                        target=None if name == "close" else call.target,
                        iteration_owner=None if name == "close" else receiver,
                        call_site=call.call_site,
                        starred=call.starred,
                    ),
                )

        visit(method_obj.receiver)

    def _handle_generator_close(self, scope, context, call, method_obj):
        if not self._is_gen_or_coro(method_obj.receiver):
            return self._handle_generic_method(scope, context, call, method_obj)
        self._forward_delegate_method(scope, context, call, method_obj)
        if call.target is None or method_obj.receiver_var is None:
            return []
        return [
            AllocConstraint(
                target=call.target,
                alloc_site=AllocSite.constant(
                    None, token=("generator-close", call.call_site), site=call.stmt
                ),
            ),
            LoadConstraint(
                base=method_obj.receiver_var,
                field=attr(YIELD_FROM_RETURN_FIELD),
                target=call.target,
            ),
        ]

    def _handle_generator_send(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``generator/coroutine.send(value)`` writing ``$sent`` and returning ``elem()``."""
        if not self._is_gen_or_coro(method_obj.receiver):
            return self._handle_generic_method(scope, context, call, method_obj)
        if method_obj.receiver_var is None:
            return []
        constraints: List["Constraint"] = self._emit_generator_stop_iteration(
            call, method_obj.receiver_var
        )
        if len(call.args) > 0:
            self._forward_delegate_method(scope, context, call, method_obj)
            constraints.append(
                StoreConstraint(
                    base=method_obj.receiver_var,
                    field=attr(SENT_FIELD),
                    source=call.args[0],
                )
            )
        if call.target is not None:
            constraints.append(
                LoadConstraint(
                    base=method_obj.receiver_var,
                    field=elem(),
                    target=call.target,
                )
            )
        return constraints

    def _handle_generator_throw(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``generator/coroutine.throw(exc[, val[, tb]])`` injecting exc into the generator."""
        if not self._is_gen_or_coro(method_obj.receiver):
            return self._handle_generic_method(scope, context, call, method_obj)
        if method_obj.receiver_var is None:
            return []
        asynchronous = method_obj.method_name == "athrow"
        constraints = (
            self._handle_async_generator_next(scope, context, call, method_obj)
            if asynchronous
            else self._emit_generator_stop_iteration(call, method_obj.receiver_var)
        )
        solver = self._solver
        if solver is not None and len(call.args) > 0:
            if not asynchronous:
                self._forward_delegate_method(scope, context, call, method_obj)
            recv_ctx = self.state.get_variable(scope, context, method_obj.receiver_var)
            exc_args = [self.state.get_variable(scope, context, call.args[0])]
            if len(call.args) > 1:
                exc_args.append(self.state.get_variable(scope, context, call.args[1]))
                # Legacy throw(exc_type, value, traceback) constructs the
                # exception when value is not already an exception instance.
                instance = self._make_temp_var("throw_exception", call)
                constraints.append(
                    CallConstraint(
                        callee=call.args[0],
                        args=(call.args[1],),
                        kwargs=(),
                        target=instance,
                        call_site=call.call_site,
                    )
                )
                exc_args.append(self.state.get_variable(scope, context, instance))
            wired_gens: Set[Any] = set()

            def route_into_gen(gen_obj: Any) -> None:
                if not self._is_gen_or_coro(gen_obj) or gen_obj in wired_gens:
                    return
                gen_scope = self.state.obj_scope.get(gen_obj)
                if gen_scope is None:
                    return
                wired_gens.add(gen_obj)
                caught_ctx = self.state.get_variable(
                    gen_scope,
                    gen_scope.context,
                    Variable(name=CAUGHT_EXC_VAR, kind=VariableKind.TEMPORARY),
                )
                raised_ctx = self.state.get_variable(
                    gen_scope,
                    gen_scope.context,
                    Variable(name=RAISED_EXC_VAR, kind=VariableKind.TEMPORARY),
                )
                for exc_ctx in exc_args:
                    self.state._add_var_points_flow(exc_ctx, caught_ctx)
                    self.state._add_var_points_flow(exc_ctx, raised_ctx)
                delegate_field = self.state.raw_field(
                    gen_scope, gen_scope.context, gen_obj, attr(YIELD_FROM_DELEGATE_FIELD)
                )

                def route_delegates(df=delegate_field) -> None:
                    for sub_gen in self.state.get_points_to(df):
                        route_into_gen(sub_gen)

                self.state.dependencies.subscribe(
                    ("generator-throw-delegate", scope, context, call, gen_obj),
                    (delegate_field,),
                    route_delegates,
                    run_initial=True,
                )

            def route_throw() -> None:
                for gen_obj in self.state.get_points_to(recv_ctx):
                    route_into_gen(gen_obj)

            self.state.dependencies.subscribe(
                ("generator-throw", scope, context, call, method_obj.receiver_var),
                (recv_ctx,),
                route_throw,
                run_initial=True,
            )
        if not asynchronous and call.target is not None:
            constraints.append(
                LoadConstraint(
                    base=method_obj.receiver_var,
                    field=elem(),
                    target=call.target,
                )
            )
        return constraints

    def _handle_async_generator_iter(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Return an async generator itself from ``__aiter__``."""
        if call.target is None or method_obj.receiver_var is None:
            return []
        if isinstance(method_obj.receiver, GeneratorObject):
            return [CopyConstraint(source=method_obj.receiver_var, target=call.target)]
        return self._handle_generic_method(scope, context, call, method_obj)

    def _async_generator_exceptions(self, call, receiver):
        """Propagate frame exceptions through the awaitable returned by a resume."""
        if receiver is None or call.target is None:
            return []
        raised = self._make_temp_var("async_generator_raised", call)
        return [
            LoadConstraint(base=receiver, field=attr(RAISED_EXC_FIELD), target=raised),
            StoreConstraint(base=call.target, field=attr(RAISED_EXC_FIELD), source=raised),
        ]

    def _handle_async_generator_next(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model an async generator's ``__anext__`` awaitable result."""
        if call.target is None or method_obj.receiver_var is None:
            return []
        if not isinstance(method_obj.receiver, GeneratorObject):
            return self._handle_generic_method(scope, context, call, method_obj)

        yielded_var = self._make_temp_var("async_generator_yield", call)
        return [
            *self._async_generator_exceptions(call, method_obj.receiver_var),
            AllocConstraint(
                target=call.target,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.COROUTINE),
            ),
            LoadConstraint(
                base=method_obj.receiver_var,
                field=elem(),
                target=yielded_var,
            ),
            StoreConstraint(
                base=call.target,
                field=attr("$await_result"),
                source=yielded_var,
            ),
        ]

    def _handle_async_generator_send(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``async_generator.asend(value)``."""
        if not isinstance(method_obj.receiver, GeneratorObject):
            return self._handle_generic_method(scope, context, call, method_obj)
        constraints: List["Constraint"] = []
        if method_obj.receiver_var is not None and len(call.args) > 0:
            constraints.append(
                StoreConstraint(
                    base=method_obj.receiver_var,
                    field=attr(SENT_FIELD),
                    source=call.args[0],
                )
            )
        constraints.extend(self._handle_async_generator_next(scope, context, call, method_obj))
        return constraints

    def _handle_async_generator_close(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``async_generator.aclose()`` returning an awaitable yielding ``None``."""
        if not call.target:
            return []
        none_var = self._make_temp_var("async_generator_close_none", call)
        none_ctx = self.state.get_variable(scope, context, none_var)
        none_obj = ConstantObject(context, AllocSite(call.stmt, AllocKind.CONSTANT), None)
        self.state._worklist.add(
            (
                scope,
                self.state.normal_node(none_ctx),
                PointsToSet.singleton(none_obj, arena=self.state.arena),
            )
        )
        return [
            *self._async_generator_exceptions(call, method_obj.receiver_var),
            AllocConstraint(
                target=call.target,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.COROUTINE),
            ),
            StoreConstraint(base=call.target, field=attr("$await_result"), source=none_var),
        ]
