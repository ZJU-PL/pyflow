"""Iteration protocols (iter/next/aiter/anext) and functional sequence builtins."""

from __future__ import annotations

import ast
import logging
from typing import TYPE_CHECKING, List, Optional, Set, Tuple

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
    AbstractObject,
    AllocKind,
    AllocSite,
    ClassObject,
    ConstantObject,
    DictObject,
    GeneratorObject,
    InstanceObject,
    ListObject,
    SetObject,
    TupleObject,
)
from ..points_to_set import PointsToSet
from ..type_ref import TypeRefKind
from ..variable import Variable
from pyflow.analysis.alias.kcfa.ir.ir_statements import Goto, IRAssign, IRCall, JumpIfFalse, Label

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


class _IterationBuiltinsMixin:
    """Iteration protocols (iter/next/aiter/anext) and functional sequence builtins."""

    def _handle_iter(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle ``iter(iterable)``.

        Python iterates mappings over their keys and every other container over
        its elements, so the source type decides which heap field to read.  The
        source's points-to set may not be known yet; the loads are therefore
        re-emitted whenever it grows.  User-defined iterables are dispatched
        through ``__iter__`` so their protocol implementation is honoured.
        """
        constraints = []

        if not call.target or len(call.args) == 0:
            return constraints

        if len(call.args) >= 2:
            # ``iter(callable, sentinel)`` invokes ``callable()`` repeatedly and
            # compares each yielded value with ``sentinel`` until equal.
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
            elem_var = self._make_temp_var("iter_sentinel_elem", call)
            self._install_user_special_method_call(
                scope, context, call, call.args[1], "__eq__", call_args=(elem_var,)
            )
            self._install_user_special_method_call(
                scope, context, call, elem_var, "__eq__", call_args=(call.args[1],)
            )
            return [
                AllocConstraint(target=call.target, alloc_site=alloc_site),
                CallConstraint(
                    callee=call.args[0],
                    args=(),
                    kwargs=(),
                    target=elem_var,
                    call_site=call.call_site,
                ),
                StoreConstraint(base=call.target, field=elem(), source=elem_var),
                StoreConstraint(base=call.target, field=elem_only(), source=elem_var),
            ]

        iterable_var = call.args[0]
        alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
        constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        solver = self._solver
        if solver is None:
            elem_var = self._make_temp_var("iter_elem", call)
            constraints.append(LoadConstraint(base=iterable_var, field=elem(), target=elem_var))
            constraints.append(StoreConstraint(base=call.target, field=elem(), source=elem_var))
            return constraints

        def emit() -> None:
            source_ctx = self.state.get_variable(scope, context, iterable_var)
            points = self.state.get_points_to(source_ctx)
            if not points:
                return
            string_elem_var = self._make_temp_var("iter_string_elem", call)
            self._emit_string_iteration_values(scope, context, points, string_elem_var, call.stmt)
            solver.add_constraint(
                scope,
                context,
                StoreConstraint(base=call.target, field=elem(), source=string_elem_var),
            )
            for field, suffix in ((elem(), "elem"), (dict_keys(), "key")):
                if field not in self._iteration_fields(points):
                    continue
                tmp_var = self._make_temp_var(f"iter_{suffix}", call)
                solver.add_constraint(
                    scope,
                    context,
                    LoadConstraint(base=iterable_var, field=field, target=tmp_var),
                )
                solver.add_constraint(
                    scope,
                    context,
                    StoreConstraint(base=call.target, field=elem(), source=tmp_var),
                )
            needs_dunder_iter = False
            needs_getitem_iter = False
            gen_objs = [obj for obj in points if isinstance(obj, GeneratorObject)]
            if gen_objs:
                target_ctx = self.state.get_variable(scope, context, call.target)
                solver.handle_new_points_to(
                    target_ctx,
                    scope,
                    PointsToSet.from_objects(gen_objs, arena=self.state.arena),
                )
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
                        ("iter-source-cls", scope, context, call, obj.class_obj),
                        (("class-variants", obj.class_obj),),
                        emit,
                        run_initial=False,
                    )
                has_iter, has_getitem, is_container = self._instance_iter_capabilities(obj)
                if has_iter or (not has_getitem and not is_container):
                    needs_dunder_iter = True
                elif has_getitem and not is_container:
                    needs_getitem_iter = True
            if needs_dunder_iter:
                self._install_dunder_iter_call(scope, context, call, iterable_var)
            if needs_getitem_iter:
                self._install_getitem_iter_call(scope, context, call, iterable_var, context)

        self._defer_on_source(
            ("iter-source", scope, context, call), scope, context, iterable_var, emit
        )
        return constraints

    def _class_has_metaclass_dunder(self, cls_obj: ClassObject, dunder_name: str) -> bool:
        """Return True if any user metaclass of ``cls_obj`` declares ``dunder_name``."""
        candidates = []
        for variant in self.state.class_variants(cls_obj):
            meta_ref = variant.metaclass
            if meta_ref.kind is TypeRefKind.USER and isinstance(meta_ref.target, ClassObject):
                candidates.append(meta_ref.target)
        class_scope = cls_obj.container_scope
        for meta_var in cls_obj.metaclass_variables:
            meta_ctx = self.state.get_variable(class_scope, class_scope.context, meta_var)
            for meta_obj in self.state.get_points_to(meta_ctx):
                if isinstance(meta_obj, ClassObject):
                    candidates.append(meta_obj)
        for meta_cls in candidates:
            for type_ref in self.state.types.mro(self.state.types.ref(meta_cls)):
                target = getattr(type_ref, "target", None)
                if isinstance(target, ClassObject):
                    try:
                        if dunder_name in target.ir.get_definitely_declared_names():
                            return True
                    except Exception:
                        continue
        return False

    def _instance_iter_capabilities(self, obj: "InstanceObject") -> Tuple[bool, bool, bool]:
        """Return ``(has_iter, has_getitem, is_container_subclass)`` for ``obj``."""
        is_container = self._infer_container_type(obj) is not None
        cls = getattr(obj, "class_obj", None)
        if not isinstance(cls, ClassObject):
            return False, False, is_container
        has_iter = False
        has_getitem = False
        for type_ref in self.state.types.mro(self.state.types.ref(cls)):
            target = getattr(type_ref, "target", None)
            if isinstance(target, ClassObject):
                try:
                    declared = target.ir.get_definitely_declared_names()
                except Exception:
                    declared = ()
                if "__iter__" in declared:
                    has_iter = True
                if "__getitem__" in declared:
                    has_getitem = True
        return has_iter, has_getitem, is_container

    def _install_getitem_elem_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        source_var: "Variable",
        target_var: "Variable",
        alloc_ctx: "AbstractContext",
        *,
        key_tag: str = "iter-getitem",
    ) -> None:
        """Model sequence fallback via ``source.__getitem__(0)`` into ``target_var``."""
        solver = self._solver
        assert solver is not None
        install_key = (key_tag, scope, context, call, source_var, target_var)
        if install_key in self._installed_iteration_helpers:
            return
        self._installed_iteration_helpers.add(install_key)

        idx_var = self._make_temp_var(f"{key_tag}_idx", call)
        idx_ctx = self.state.get_variable(scope, context, idx_var)
        idx_int = AbstractObject(
            alloc_ctx,
            AllocSite.synthetic(
                AllocKind.INTEGER, ("iter_getitem_idx", id(call), key_tag), site=call.stmt
            ),
        )
        solver.handle_new_points_to(
            idx_ctx, scope, PointsToSet.singleton(idx_int, arena=self.state.arena)
        )

        getitem_var = self._make_temp_var(f"{key_tag}_dunder", call)
        solver.add_constraint(
            scope,
            context,
            AttrReadConstraint(
                base=source_var,
                attr="__getitem__",
                target=getitem_var,
                call_site=call.call_site,
            ),
        )
        solver.add_constraint(
            scope,
            context,
            CallConstraint(
                callee=getitem_var,
                args=(idx_var,),
                kwargs=(),
                target=target_var,
                call_site=call.call_site,
            ),
        )

    def _install_getitem_iter_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        source_var: "Variable",
        alloc_ctx: "AbstractContext",
    ) -> None:
        """Model sequence fallback ``iter(x)`` via ``x.__getitem__(0)``."""
        solver = self._solver
        assert solver is not None
        elem_out = self._make_temp_var("iter_getitem_elem", call)
        self._install_getitem_elem_call(
            scope,
            context,
            call,
            source_var,
            elem_out,
            alloc_ctx,
            key_tag="iter-getitem",
        )
        store_key = ("iter-getitem-store", scope, context, call)
        if store_key not in self._installed_iteration_helpers:
            self._installed_iteration_helpers.add(store_key)
            solver.add_constraint(
                scope,
                context,
                StoreConstraint(base=call.target, field=elem(), source=elem_out),
            )

    def _install_dunder_iter_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        source_var: "Variable",
    ) -> None:
        """Dispatch ``iter(x)`` for user objects to ``x.__iter__()``."""
        solver = self._solver
        assert solver is not None
        install_key = ("iter-dunder", scope, context, call)
        if install_key in self._installed_iteration_helpers:
            return
        self._installed_iteration_helpers.add(install_key)
        method_var = self._make_temp_var("iter_dunder", call)
        solver.add_constraint(
            scope,
            context,
            AttrReadConstraint(
                base=source_var,
                attr="__iter__",
                target=method_var,
                call_site=call.call_site,
            ),
        )
        solver.add_constraint(
            scope,
            context,
            CallConstraint(
                callee=method_var,
                args=(),
                kwargs=(),
                target=call.target,
                call_site=call.call_site,
            ),
        )

    def _handle_next(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle next(iterator).

        Loads from iterator.elem().
        """
        constraints = []

        if len(call.args) > 0:
            iterator_var = call.args[0]

            # Load from iterator.elem()
            if call.target:
                constraints.append(
                    LoadConstraint(base=iterator_var, field=elem(), target=call.target)
                )
                if len(call.args) > 1 and not self._is_for_loop_next_probe(scope, call):
                    constraints.append(CopyConstraint(source=call.args[1], target=call.target))

            solver = self._solver
            if solver is not None:

                def emit_user_next() -> None:
                    source_ctx = self.state.get_variable(scope, context, iterator_var)
                    pts = self.state.get_points_to(source_ctx)
                    if any(isinstance(obj, GeneratorObject) for obj in pts):
                        for gen_c in self._emit_generator_stop_iteration(call, iterator_var):
                            solver.add_constraint(scope, context, gen_c)
                    if not any(isinstance(obj, InstanceObject) for obj in pts):
                        return
                    method_var = self._make_temp_var("next_dunder", call)
                    solver.add_constraint(
                        scope,
                        context,
                        AttrReadConstraint(
                            base=iterator_var,
                            attr="__next__",
                            target=method_var,
                            call_site=call.call_site,
                        ),
                    )
                    solver.add_constraint(
                        scope,
                        context,
                        CallConstraint(
                            callee=method_var,
                            args=(),
                            kwargs=(),
                            target=call.target,
                            call_site=call.call_site,
                        ),
                    )

                self._defer_on_source(
                    ("next-source", scope, context, call),
                    scope,
                    context,
                    iterator_var,
                    emit_user_next,
                )

        return constraints

    def _handle_aiter(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle ``aiter(async_iterable)``."""
        if not call.target or not call.args:
            return []
        iterable_var = call.args[0]
        constraints: List["Constraint"] = [CopyConstraint(source=iterable_var, target=call.target)]
        solver = self._solver
        if solver is not None:
            installed = False

            def emit_user_aiter() -> None:
                nonlocal installed
                if installed:
                    return
                src_ctx = self.state.get_variable(scope, context, iterable_var)
                if not any(
                    isinstance(obj, InstanceObject) for obj in self.state.get_points_to(src_ctx)
                ):
                    return
                installed = True
                method_var = self._make_temp_var("aiter_dunder", call)
                solver.add_constraint(
                    scope,
                    context,
                    AttrReadConstraint(
                        base=iterable_var,
                        attr="__aiter__",
                        target=method_var,
                        call_site=call.call_site,
                    ),
                )
                solver.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=method_var,
                        args=(),
                        kwargs=(),
                        target=call.target,
                        call_site=call.call_site,
                    ),
                )

            self._defer_on_source(
                ("aiter-source", scope, context, call),
                scope,
                context,
                iterable_var,
                emit_user_aiter,
            )
        return constraints

    def _handle_anext(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle ``anext(async_iterator[, default])``."""
        if not call.target or not call.args:
            return []
        iterator_var = call.args[0]
        yielded_var = self._make_temp_var("anext_elem", call)
        constraints: List["Constraint"] = [
            AllocConstraint(
                target=call.target,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.COROUTINE),
            ),
            LoadConstraint(base=iterator_var, field=elem(), target=yielded_var),
            StoreConstraint(base=call.target, field=attr("$await_result"), source=yielded_var),
        ]
        if len(call.args) > 1:
            constraints.append(
                StoreConstraint(base=call.target, field=attr("$await_result"), source=call.args[1])
            )
        solver = self._solver
        if solver is not None:
            installed = False

            def emit_user_anext() -> None:
                nonlocal installed
                if installed:
                    return
                src_ctx = self.state.get_variable(scope, context, iterator_var)
                if not any(
                    isinstance(obj, InstanceObject) for obj in self.state.get_points_to(src_ctx)
                ):
                    return
                installed = True
                method_var = self._make_temp_var("anext_dunder", call)
                solver.add_constraint(
                    scope,
                    context,
                    AttrReadConstraint(
                        base=iterator_var,
                        attr="__anext__",
                        target=method_var,
                        call_site=call.call_site,
                    ),
                )
                solver.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=method_var,
                        args=(),
                        kwargs=(),
                        target=call.target,
                        call_site=call.call_site,
                    ),
                )

            self._defer_on_source(
                ("anext-source", scope, context, call),
                scope,
                context,
                iterator_var,
                emit_user_anext,
            )
        return constraints

    def _is_for_loop_next_probe(self, scope, call: "CallConstraint") -> bool:
        """Recognise the synthetic next/default comparison guarding a for body."""
        from pyflow.analysis.alias.kcfa.ir.canonical import (
            Branch as CanonBranch,
            Call as CanonCall,
            CompareOp as CanonCompareOp,
            CompareOpKind,
            ConstOperand,
            IRScopeGraph,
            Reg,
        )

        target = call.target
        statement = call.call_site.statement
        if target is None or not target.name.startswith("$") or len(call.args) < 2:
            return False
        if isinstance(statement, CanonCall):
            canon = (
                scope.stmt
                if isinstance(scope.stmt, IRScopeGraph)
                else self.state.scope_manager.get_ir(scope.stmt, "canonical_ir")
            )
            if not isinstance(canon, IRScopeGraph):
                return False
            for blk in canon.blocks:
                for idx, ins in enumerate(blk.instrs):
                    if ins is not statement:
                        continue
                    guard_regs = set()
                    for follow in blk.instrs[idx + 1 :]:
                        if (
                            isinstance(follow, CanonCompareOp)
                            and follow.op is CompareOpKind.IS_NOT
                            and isinstance(follow.left, Reg)
                            and follow.left.name == target.name
                            and isinstance(follow.right, ConstOperand)
                            and follow.right.value is None
                        ):
                            guard_regs.add(follow.target)
                    if (
                        isinstance(blk.terminator, CanonBranch)
                        and blk.terminator.cond in guard_regs
                    ):
                        return True
                    return False
            return False
        if not isinstance(statement, IRCall):
            return False
        statements = self.state.scope_manager.get_ir(scope.stmt, "ir") or ()
        call_index = next((i for i, item in enumerate(statements) if item is statement), None)
        if call_index is None:
            return False

        default_name = call.args[1].name
        guard_name = None
        for candidate in statements[call_index + 1 : call_index + 6]:
            if isinstance(candidate, IRAssign):
                expression = candidate.get_rval()
                if (
                    isinstance(expression, ast.Compare)
                    and len(expression.ops) == 1
                    and isinstance(expression.ops[0], ast.IsNot)
                    and isinstance(expression.left, ast.Name)
                    and expression.left.id == target.name
                    and isinstance(expression.comparators[0], ast.Name)
                    and expression.comparators[0].id == default_name
                ):
                    guard_name = candidate.get_lval().id
            elif (
                guard_name is not None
                and isinstance(candidate, JumpIfFalse)
                and isinstance(candidate.test, ast.Name)
                and candidate.test.id == guard_name
            ):
                return True
            elif (
                guard_name is not None
                and isinstance(candidate, Goto)
                and candidate.label is not None
            ):
                # Loop-back ``next(..., sentinel)`` ends with ``goto loop_head``
                # right back to the ``Label`` before ``if not guard goto exit``.
                target_idx = getattr(candidate.label, "idx", None)
                label_pos = next(
                    (
                        i
                        for i, stmt in enumerate(statements)
                        if isinstance(stmt, Label)
                        and (
                            stmt is candidate.label
                            or (target_idx is not None and stmt.idx == target_idx)
                        )
                    ),
                    None,
                )
                if label_pos is not None:
                    for follow in statements[label_pos + 1 : label_pos + 4]:
                        if isinstance(follow, Label):
                            continue
                        if (
                            isinstance(follow, JumpIfFalse)
                            and isinstance(follow.test, ast.Name)
                            and follow.test.id == guard_name
                        ):
                            return True
                        break
        return False

    def _handle_enumerate(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle enumerate(iterable, start=0).

        Creates enumerate iterator that yields (index, item) tuples.
        """
        constraints = []
        if len(call.args) > 1:
            self._install_user_special_method_call(scope, context, call, call.args[1], "__index__")
        start_var = next((v for k, v in call.kwargs if k == "start"), None)
        if start_var is not None:
            self._install_user_special_method_call(scope, context, call, start_var, "__index__")

        if call.target and len(call.args) >= 1:
            # Create enumerate iterator
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
            tuple_var = self._make_temp_var("enumerate_tuple", call)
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

            item_var = self._make_temp_var("enumerate_item", call)
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope,
                    context,
                    call,
                    call.args[0],
                    item_var,
                    "enumerate",
                    note_target=call.target,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=tuple_var,
                    field=key(1),
                    source=item_var,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=tuple_var,
                    field=elem(),
                    source=item_var,
                )
            )

            index_var = self._make_temp_var("enumerate_index", call)
            constraints.append(
                AllocConstraint(
                    target=index_var,
                    alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.INTEGER),
                )
            )
            constraints.append(
                StoreConstraint(
                    base=tuple_var,
                    field=key(0),
                    source=index_var,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=tuple_var,
                    field=elem(),
                    source=index_var,
                )
            )

        return constraints

    def _handle_zip(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle zip(*iterables)."""
        constraints = []

        if call.target:
            # Create zip iterator
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
            tuple_var = self._make_temp_var("zip_tuple", call)
            has_starred = any(call.starred)
            if has_starred:
                constraints.append(
                    AllocConstraint(
                        target=tuple_var,
                        alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.TUPLE),
                    )
                )
            else:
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
            for idx, (iterable_var, is_starred) in enumerate(call.iter_args()):
                if is_starred:
                    outer_var = self._make_temp_var(f"zip_star_outer_{idx}", call)
                    inner_var = self._make_temp_var(f"zip_star_inner_{idx}", call)
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope,
                            context,
                            call,
                            iterable_var,
                            outer_var,
                            f"zip_star_{idx}",
                            note_target=call.target,
                        )
                    )
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope,
                            context,
                            call,
                            outer_var,
                            inner_var,
                            f"zip_star_elem_{idx}",
                            note_target=call.target,
                        )
                    )
                    constraints.append(
                        StoreConstraint(
                            base=tuple_var,
                            field=elem(),
                            source=inner_var,
                        )
                    )
                    continue
                elem_var = self._make_temp_var(f"zip_elem_{idx}", call)
                constraints.extend(
                    self._emit_iterable_elem_reads(
                        scope,
                        context,
                        call,
                        iterable_var,
                        elem_var,
                        f"zip_{idx}",
                        note_target=call.target,
                    )
                )
                if not has_starred:
                    constraints.append(
                        StoreConstraint(
                            base=tuple_var,
                            field=key(idx),
                            source=elem_var,
                        )
                    )
                constraints.append(
                    StoreConstraint(
                        base=tuple_var,
                        field=elem(),
                        source=elem_var,
                    )
                )

        return constraints

    def _handle_map(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle map(func, *iterables)."""
        constraints = []

        if call.target and len(call.args) > 1:
            # Create map iterator
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
            func_var = call.args[0]
            elem_vars = []
            call_starred = []
            for idx, (iterable_var, is_starred) in enumerate(call.iter_args()):
                if idx == 0:
                    continue
                if is_starred:
                    outer_var = self._make_temp_var(f"map_star_outer_{idx}", call)
                    inner_var = self._make_temp_var(f"map_star_inner_{idx}", call)
                    starred_list_var = self._make_temp_var(f"map_star_list_{idx}", call)
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope,
                            context,
                            call,
                            iterable_var,
                            outer_var,
                            f"map_star_{idx}",
                            note_target=call.target,
                        )
                    )
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope,
                            context,
                            call,
                            outer_var,
                            inner_var,
                            f"map_star_elem_{idx}",
                            note_target=call.target,
                        )
                    )
                    constraints.append(
                        AllocConstraint(
                            target=starred_list_var,
                            alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.LIST),
                        )
                    )
                    constraints.append(
                        StoreConstraint(
                            base=starred_list_var,
                            field=elem(),
                            source=inner_var,
                        )
                    )
                    elem_vars.append(starred_list_var)
                    call_starred.append(True)
                    continue
                elem_var = self._make_temp_var(f"map_elem_{idx}", call)
                constraints.extend(
                    self._emit_iterable_elem_reads(
                        scope,
                        context,
                        call,
                        iterable_var,
                        elem_var,
                        f"map_{idx}",
                        note_target=call.target,
                    )
                )
                elem_vars.append(elem_var)
                call_starred.append(False)
            result_var = self._make_temp_var("map_result", call)
            constraints.append(
                CallConstraint(
                    callee=func_var,
                    args=tuple(elem_vars),
                    kwargs=call.kwargs,
                    target=result_var,
                    call_site=call.call_site,
                    starred=tuple(call_starred),
                )
            )
            constraints.append(
                StoreConstraint(
                    base=call.target,
                    field=elem(),
                    source=result_var,
                )
            )

        return constraints

    def _handle_filter(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle filter(func, iterable).

        Creates filter iterator linked to iterable elements.
        """
        constraints = []

        if call.target and len(call.args) > 1:
            func_var = call.args[0]
            iterable_var = call.args[1]

            # Create filter iterator
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

            # Link to iterable elements
            elem_var = self._make_temp_var("filter_elem", call)
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope, context, call, iterable_var, elem_var, "filter", note_target=call.target
                )
            )
            pred_var = self._make_temp_var("filter_pred", call)
            solver = self._solver
            if solver is None:
                constraints.append(
                    CallConstraint(
                        callee=func_var,
                        args=(elem_var,),
                        kwargs=(),
                        target=pred_var,
                        call_site=call.call_site,
                    )
                )
            else:
                func_ctx = self.state.get_variable(scope, context, func_var)
                filtered_fn = self._make_temp_var("filter_fn", call)
                filtered_ctx = self.state.get_variable(scope, context, filtered_fn)
                emitted_filter = False

                def dispatch_filter_fn() -> None:
                    nonlocal emitted_filter
                    pts = self.state.get_points_to(func_ctx)
                    has_none = any(isinstance(o, ConstantObject) and o.value is None for o in pts)
                    if has_none:
                        self._install_user_truth_protocol(scope, context, call, elem_var)
                    callables = [
                        o for o in pts if not (isinstance(o, ConstantObject) and o.value is None)
                    ]
                    if not callables:
                        return
                    solver.handle_new_points_to(
                        filtered_ctx,
                        scope,
                        PointsToSet.from_objects(callables, arena=self.state.arena),
                    )
                    if emitted_filter:
                        return
                    emitted_filter = True
                    solver.add_constraint(
                        scope,
                        context,
                        CallConstraint(
                            callee=filtered_fn,
                            args=(elem_var,),
                            kwargs=(),
                            target=pred_var,
                            call_site=call.call_site,
                        ),
                    )

                self._defer_on_source(
                    ("filter-fn", scope, context, call),
                    scope,
                    context,
                    func_var,
                    dispatch_filter_fn,
                )
            constraints.append(
                StoreConstraint(
                    base=call.target,
                    field=elem(),
                    source=elem_var,
                )
            )

        return constraints

    def _handle_reversed(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle reversed(sequence).

        Creates reverse iterator linked to sequence elements.
        """
        constraints = []

        if call.target and len(call.args) == 1:
            sequence_var = call.args[0]

            # Create reverse iterator
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

            # Link to sequence elements and custom __reversed__ protocol
            elem_var = self._make_temp_var("reversed_elem", call)
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope,
                    context,
                    call,
                    sequence_var,
                    elem_var,
                    "reversed",
                    note_target=call.target,
                )
            )
            self._install_user_special_method_call(scope, context, call, sequence_var, "__len__")
            rev_method = self._make_temp_var("optional_callee@reversed_dunder", call)
            rev_iter = self._make_temp_var("reversed_custom", call)
            constraints.append(
                AttrReadConstraint(
                    base=sequence_var,
                    attr="__reversed__",
                    target=rev_method,
                    call_site=call.call_site,
                )
            )
            constraints.append(
                CallConstraint(
                    callee=rev_method,
                    args=(),
                    kwargs=(),
                    target=rev_iter,
                    call_site=call.call_site,
                )
            )
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope,
                    context,
                    call,
                    rev_iter,
                    elem_var,
                    "reversed_iter",
                    note_target=call.target,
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

    def _extract_keyword_arg(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        kw_name: str,
        prefix: str,
    ) -> Tuple[Optional["Variable"], bool, List["Constraint"]]:
        """Extract a builtin keyword argument from explicit ``name=val`` and ``**mapping``."""
        explicit_var = next((val for name, val in call.kwargs if name == kw_name), None)
        dstar_vars = [val for name, val in call.kwargs if name is None]
        if not dstar_vars:
            return explicit_var, False, []
        kw_out = self._make_temp_var(f"{prefix}_kw_{kw_name}", call)
        constraints: List["Constraint"] = []
        if explicit_var is not None:
            constraints.append(CopyConstraint(source=explicit_var, target=kw_out))
        solver = self._solver
        kw_out_ctx = self.state.get_variable(scope, context, kw_out) if solver is not None else None
        for idx, dstar_var in enumerate(dstar_vars):
            constraints.append(LoadConstraint(base=dstar_var, field=key(kw_name), target=kw_out))
            constraints.append(LoadConstraint(base=dstar_var, field=elem_only(), target=kw_out))
            if solver is not None and kw_out_ctx is not None:
                seen_objs: Set[object] = set()

                def sync_dstar(
                    d_var: "Variable" = dstar_var,
                    d_idx: int = idx,
                    seen: Set[object] = seen_objs,
                ) -> None:
                    d_ctx = self.state.get_variable(scope, context, d_var)
                    for obj in self.state.get_points_to(d_ctx):
                        if obj in seen:
                            continue
                        if (
                            isinstance(obj, DictObject)
                            and obj in self.state._precise_container_objects
                        ):
                            continue
                        seen.add(obj)
                        if isinstance(obj, InstanceObject) and (
                            self.state.builtin_base_name(obj.class_obj) != "dict"
                            or self._instance_has_mapping_keys(obj)
                        ):
                            _k_var, v_var = self._install_custom_mapping_kv(
                                scope,
                                context,
                                call,
                                d_var,
                                tag=f"{prefix}-dstar-{kw_name}-{d_idx}",
                            )
                            v_ctx = self.state.get_variable(scope, context, v_var)
                            self.state._add_var_points_flow(v_ctx, kw_out_ctx)
                        else:
                            self.state._add_var_points_flow(
                                self.state.raw_field(scope, context, obj, elem()),
                                kw_out_ctx,
                            )

                self._defer_on_source(
                    (f"{prefix}-kw-dstar", scope, context, call, kw_name, idx),
                    scope,
                    context,
                    dstar_var,
                    sync_dstar,
                )
        return kw_out, explicit_var is None, constraints

    def _emit_key_callback_calls(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        item_vars: Tuple["Variable", ...],
    ) -> None:
        """Invoke a ``key=`` callback passed to ``sorted``, ``min``, ``max``, or ``list.sort``."""
        solver = self._solver
        if solver is None or not item_vars:
            return
        key_var, from_dstar_only, kw_constraints = self._extract_keyword_arg(
            scope, context, call, "key", "key_cb"
        )
        for sub_c in kw_constraints:
            solver.add_constraint(scope, context, sub_c)
        if key_var is None or from_dstar_only:
            for idx, item_var in enumerate(item_vars):
                peer_var = item_vars[(idx + 1) % len(item_vars)]
                for dunder_name in ("__lt__", "__gt__"):
                    self._install_user_special_method_call(
                        scope,
                        context,
                        call,
                        item_var,
                        dunder_name,
                        call_args=(peer_var,),
                    )
            if key_var is None:
                return
        key_ctx = self.state.get_variable(scope, context, key_var)
        filtered_key = self._make_temp_var("key_fn", call)
        filtered_ctx = self.state.get_variable(scope, context, filtered_key)
        emitted_call = False

        def dispatch_key_fn() -> None:
            nonlocal emitted_call
            key_pts = self.state.get_points_to(key_ctx)
            callable_objs = [
                obj
                for obj in key_pts
                if not (isinstance(obj, ConstantObject) and obj.value is None)
            ]
            if not callable_objs:
                return
            solver.handle_new_points_to(
                filtered_ctx,
                scope,
                PointsToSet.from_objects(callable_objs, arena=self.state.arena),
            )
            if emitted_call:
                return
            emitted_call = True
            for idx, item_var in enumerate(item_vars):
                result_var = self._make_temp_var(f"key_result_{idx}", call)
                solver.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=filtered_key,
                        args=(item_var,),
                        kwargs=(),
                        target=result_var,
                        call_site=call.call_site,
                    ),
                )
                for dunder_name in ("__lt__", "__gt__"):
                    self._install_user_special_method_call(
                        scope,
                        context,
                        call,
                        result_var,
                        dunder_name,
                        call_args=(result_var,),
                    )

        self._defer_on_source(
            ("key-callback", scope, context, call),
            scope,
            context,
            key_var,
            dispatch_key_fn,
        )

    def _handle_sorted(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle sorted(iterable, *, key=None, reverse=False).

        Creates new list with elements from iterable and invokes key callbacks.
        """
        constraints = []

        if len(call.args) > 0:
            elem_var = self._make_temp_var("sorted_elem", call)
            if call.starred and call.starred[0]:
                outer_var = self._make_temp_var("sorted_star_outer", call)
                constraints.extend(
                    self._emit_iterable_elem_reads(
                        scope,
                        context,
                        call,
                        call.args[0],
                        outer_var,
                        "sorted_star",
                        note_target=call.target,
                    )
                )
                constraints.extend(
                    self._emit_iterable_elem_reads(
                        scope,
                        context,
                        call,
                        outer_var,
                        elem_var,
                        "sorted",
                        note_target=call.target,
                    )
                )
            else:
                constraints.extend(
                    self._emit_iterable_elem_reads(
                        scope,
                        context,
                        call,
                        call.args[0],
                        elem_var,
                        "sorted",
                        note_target=call.target,
                    )
                )
            self._emit_key_callback_calls(scope, context, call, (elem_var,))
            if call.target:
                alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.LIST)
                constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
                constraints.append(
                    StoreConstraint(
                        base=call.target,
                        field=elem(),
                        source=elem_var,
                    )
                )

        return constraints

    def _handle_min_max(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle ``min``/``max``: the result is one of the compared values.

        ``min(values)`` yields an element of ``values``; the multi-argument
        form ``min(a, b)`` yields one of the arguments.  Returning a fresh
        opaque OBJECT made element flow disappear while the analysis still
        reported itself complete.
        """
        constraints: List["Constraint"] = []
        if not call.args:
            return constraints
        if len(call.args) == 1 and not any(call.starred):
            item_var = self._make_temp_var("minmax_elem", call)
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope, context, call, call.args[0], item_var, "minmax", note_target=call.target
                )
            )
            self._emit_key_callback_calls(scope, context, call, (item_var,))
            if call.target:
                constraints.append(CopyConstraint(source=item_var, target=call.target))
                default_var, _from_dstar, def_constraints = self._extract_keyword_arg(
                    scope, context, call, "default", "minmax"
                )
                constraints.extend(def_constraints)
                if default_var is not None:
                    constraints.append(CopyConstraint(source=default_var, target=call.target))
        else:
            key_inputs: List["Variable"] = []
            for idx, (argument, is_starred) in enumerate(call.iter_args()):
                if is_starred:
                    item_var = self._make_temp_var(f"minmax_star_elem_{idx}", call)
                    constraints.extend(
                        self._emit_iterable_elem_reads(
                            scope,
                            context,
                            call,
                            argument,
                            item_var,
                            f"minmax_star_{idx}",
                            note_target=call.target,
                        )
                    )
                    key_inputs.append(item_var)
                    if call.target:
                        constraints.append(CopyConstraint(source=item_var, target=call.target))
                    if len(call.args) == 1:
                        inner_var = self._make_temp_var(f"minmax_star_inner_{idx}", call)
                        constraints.extend(
                            self._emit_iterable_elem_reads(
                                scope,
                                context,
                                call,
                                item_var,
                                inner_var,
                                f"minmax_star_inner_{idx}",
                                note_target=call.target,
                            )
                        )
                        key_inputs.append(inner_var)
                        if call.target:
                            constraints.append(CopyConstraint(source=inner_var, target=call.target))
                else:
                    key_inputs.append(argument)
                    if call.target:
                        constraints.append(CopyConstraint(source=argument, target=call.target))
            if key_inputs:
                self._emit_key_callback_calls(scope, context, call, tuple(key_inputs))
            if call.target:
                default_var, _from_dstar, def_constraints = self._extract_keyword_arg(
                    scope, context, call, "default", "minmax_multi"
                )
                constraints.extend(def_constraints)
                if default_var is not None:
                    constraints.append(CopyConstraint(source=default_var, target=call.target))
        return constraints

    def _handle_range(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle range(...)."""
        constraints = []
        for arg in call.args:
            self._install_user_special_method_call(scope, context, call, arg, "__index__")

        if call.target:
            # Create range object
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
            elem_var = self._make_temp_var("range_elem", call)
            constraints.append(
                AllocConstraint(
                    target=elem_var,
                    alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.INTEGER),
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

    def _handle_sum(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Model ``sum(iterable, start)``.

        ``sum`` is usually scalar, but ``sum(list_of_lists, [])`` is the
        idiomatic flattening idiom.  Seed the result with the start value and
        copy the iterable's elements onto it.  A container start keeps its
        identity and elements; a scalar start is left untouched.
        """
        constraints = []
        if not call.target:
            return constraints
        if len(call.args) > 1:
            start_var = call.args[1]
            start_from_dstar = False
        else:
            start_var, start_from_dstar, start_constraints = self._extract_keyword_arg(
                scope, context, call, "start", "sum"
            )
            constraints.extend(start_constraints)
        if start_var is not None:
            constraints.append(CopyConstraint(source=start_var, target=call.target))
        if start_var is None or start_from_dstar:
            constraints.append(
                AllocConstraint(
                    target=call.target,
                    alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.INTEGER),
                )
            )
        solver = self._solver
        if solver is None or not call.args:
            return constraints

        source_var = call.args[0]
        target_var = call.target
        sum_item_var = self._make_temp_var("sum_item", call)
        constraints.extend(
            self._emit_iterable_elem_reads(
                scope,
                context,
                call,
                source_var,
                sum_item_var,
                "sum_item",
                note_target=call.target,
            )
        )
        self._install_user_special_method_call(
            scope,
            context,
            call,
            target_var,
            "__add__",
            call_args=(sum_item_var,),
            forward_result=True,
        )
        self._install_user_special_method_call(
            scope,
            context,
            call,
            sum_item_var,
            "__radd__",
            call_args=(target_var,),
            forward_result=True,
        )
        last: set = set()

        def emit() -> None:
            target_ctx = self.state.get_variable(scope, context, target_var)
            target_points = self.state.get_points_to(target_ctx)
            if not any(
                isinstance(obj, (ListObject, TupleObject, SetObject)) for obj in target_points
            ):
                return
            source_ctx = self.state.get_variable(scope, context, source_var)
            points = self.state.get_points_to(source_ctx)
            fields = tuple(
                (field, suffix)
                for field, suffix in ((elem(), "elem"), (dict_keys(), "key"))
                if field in self._iteration_fields(points)
            )
            signature = (frozenset(points), frozenset(field for field, _ in fields))
            if signature in last:
                return
            last.add(signature)
            for field, suffix in fields:
                tmp_var = self._make_temp_var(f"sum_{suffix}", call)
                flat_var = self._make_temp_var(f"sum_flat_{suffix}", call)
                solver.add_constraint(
                    scope,
                    context,
                    LoadConstraint(base=source_var, field=field, target=tmp_var),
                )
                solver.add_constraint(
                    scope,
                    context,
                    LoadConstraint(base=tmp_var, field=elem(), target=flat_var),
                )
                solver.add_constraint(
                    scope,
                    context,
                    StoreConstraint(base=target_var, field=elem(), source=tmp_var),
                )
                solver.add_constraint(
                    scope,
                    context,
                    StoreConstraint(base=target_var, field=elem_only(), source=tmp_var),
                )
                solver.add_constraint(
                    scope,
                    context,
                    StoreConstraint(base=target_var, field=elem(), source=flat_var),
                )
                solver.add_constraint(
                    scope,
                    context,
                    StoreConstraint(base=target_var, field=elem_only(), source=flat_var),
                )

        source_ctx = self.state.get_variable(scope, context, source_var)
        target_ctx = self.state.get_variable(scope, context, target_var)
        self.state.dependencies.subscribe(("sum-source", scope, context, call), (source_ctx,), emit)
        self.state.dependencies.subscribe(("sum-target", scope, context, call), (target_ctx,), emit)
        emit()
        return constraints
