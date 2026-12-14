"""Scalar, numeric, buffer, string, exception, and generic builtin handlers."""

from __future__ import annotations

import _string
import ast
import logging
import re
import string
from typing import TYPE_CHECKING, Any, List, Optional, Set, Tuple

from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..constraints import (
    AllocConstraint,
    AttrReadConstraint,
    CallConstraint,
    CopyConstraint,
    LoadConstraint,
    LoadSubscrConstraint,
    StoreConstraint,
)
from ..heap_model import attr, elem, elem_only, key
from ..object import (
    AllocKind,
    AllocSite,
    BuiltinInstanceObject,
    BuiltinMethodObject,
    ClassObject,
    ConstantObject,
    FunctionObject,
    InstanceObject,
    ListObject,
    MethodObject,
    ObjectFactory,
    SlotDescriptorObject,
    TupleObject,
)
from ..pointer_flow_graph import NormalNode
from ..points_to_set import PointsToSet
from ..stable_key import stable_token
from ..variable import Variable, VariableKind
from pyflow.analysis.alias.kcfa.ir.ir_statements import IRCall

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


class _PrimitiveBuiltinsMixin:
    """Scalar, numeric, buffer, string, exception, and generic builtin handlers."""

    def _handle_len(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle len(obj)."""
        constraints = []

        if call.args:
            self._mark_opaque_truth_protocol_incomplete(scope, context, call, "len")
            self._install_user_special_method_call(scope, context, call, call.args[0], "__len__")

        if call.target:
            # Create int object
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.INTEGER)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        return constraints

    def _handle_open(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle open() by returning a modeled file instance."""
        if call.target:
            target_ctx = self.state.get_variable(scope, context, call.target)
            file_obj = ObjectFactory.create_builtin_instance("file", context, call.stmt)
            self.state._worklist.add(
                (
                    scope,
                    self.state.normal_node(target_ctx),
                    PointsToSet.singleton(file_obj, arena=self.state.arena),
                )
            )
        return []

    def _handle_enter_method(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``__enter__`` on a builtin context manager.

        Native context managers such as file objects return themselves from
        ``__enter__``.  Propagating the receiver keeps their members visible
        inside the ``with`` body instead of replacing them with an opaque
        summary object.
        """
        if call.target:
            target_ctx = self.state.get_variable(scope, context, call.target)
            self.state._worklist.add(
                (
                    scope,
                    self.state.normal_node(target_ctx),
                    PointsToSet.singleton(method_obj.receiver, arena=self.state.arena),
                )
            )
        return []

    def _handle_bool(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle bool(obj)."""
        constraints = []

        if call.args:
            self._mark_opaque_truth_protocol_incomplete(scope, context, call, "bool")
            self._install_user_truth_protocol(scope, context, call, call.args[0])

        if call.target:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.BOOLEAN)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        return constraints

    def _handle_int(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle int(obj[, base])."""
        constraints = []
        if call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__int__")
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")
        if len(call.args) > 1:
            self._install_user_special_method_call(scope, context, call, call.args[1], "__index__")
        base_var = next((v for k, v in call.kwargs if k == "base"), None)
        if base_var is not None:
            self._install_user_special_method_call(scope, context, call, base_var, "__index__")

        if call.target:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.INTEGER)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        return constraints

    def _handle_float(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle float(obj)."""
        constraints = []
        if call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__float__")
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")

        if call.target:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.FLOAT)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        return constraints

    def _handle_str(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle str(obj)."""
        constraints = []
        if call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__str__")
            self._install_user_special_method_call(scope, context, call, call.args[0], "__repr__")

        if call.target:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.STRING)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        return constraints

    def _handle_repr(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle repr(obj) / ascii(obj)."""
        if call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__repr__")
        return self._handle_generic_precise(scope, context, call)

    def _handle_format(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle format(value, format_spec)."""
        if call.args:
            spec_var = call.args[1] if len(call.args) > 1 else None
            self._emit_user_format_hooks(
                scope, context, call, call.args[0], include_format=True, spec_var=spec_var
            )
        return self._handle_generic_precise(scope, context, call)

    def _handle_hash(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle hash(obj)."""
        if call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__hash__")
        return self._handle_generic_precise(scope, context, call)

    def _handle_index_to_str(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Model ``bin(x)``/``oct(x)``/``hex(x)``/``chr(x)`` triggering user ``__index__``."""
        if call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")
        if not call.target:
            return []
        return [
            AllocConstraint(
                target=call.target,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.STRING),
            )
        ]

    def _handle_slice(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Allocate a ``slice`` object recognized by container subscripting."""
        for arg in call.args:
            self._install_user_special_method_call(scope, context, call, arg, "__index__")
        if not call.target:
            return []
        target_var = self.state.get_variable(scope, context, call.target)
        slice_obj = BuiltinInstanceObject(
            context=context,
            alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT),
            builtin_type="slice",
        )
        self.state._worklist.add(
            (
                scope,
                NormalNode(target_var),
                PointsToSet.singleton(slice_obj, arena=self.state.arena),
            )
        )
        return []

    def _handle_round(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle round(obj[, ndigits])."""
        if call.args:
            self._install_user_special_method_call(
                scope,
                context,
                call,
                call.args[0],
                "__round__",
                call_args=call.args[1:],
                forward_result=True,
            )
        if len(call.args) > 1:
            self._install_user_special_method_call(scope, context, call, call.args[1], "__index__")
        ndigits_var = next((v for k, v in call.kwargs if k == "ndigits"), None)
        if ndigits_var is not None:
            self._install_user_special_method_call(scope, context, call, ndigits_var, "__index__")
        return self._handle_generic_precise(scope, context, call)

    def _handle_abs(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle abs(obj)."""
        if call.args:
            self._install_user_special_method_call(
                scope,
                context,
                call,
                call.args[0],
                "__abs__",
                forward_result=True,
            )
        return self._handle_generic_precise(scope, context, call)

    def _handle_bytes(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle bytes(obj)."""
        constraints: List["Constraint"] = []
        if call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__bytes__")
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")
            elem_var = self._make_temp_var("bytes_elem", call)
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope, context, call, call.args[0], elem_var, "bytes"
                )
            )
            self._install_user_special_method_call(scope, context, call, elem_var, "__index__")
        constraints.extend(self._handle_generic_precise(scope, context, call))
        return constraints

    def _handle_bytearray(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle mutable bytearray(...) buffers as mutable containers."""
        constraints: List["Constraint"] = []
        if call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__bytes__")
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")
            elem_var = self._make_temp_var("bytearray_elem", call)
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope, context, call, call.args[0], elem_var, "bytearray"
                )
            )
            self._install_user_special_method_call(scope, context, call, elem_var, "__index__")
        if call.target and self._solver is not None:
            ba_obj = ListObject(context, AllocSite(stmt=call.stmt, kind=AllocKind.LIST))
            self._bytearray_objects.add(ba_obj)
            constraints.extend(
                self._populate_sequence_from_iterable(
                    scope, context, call, ba_obj, "bytearray_ctor"
                )
            )
        else:
            constraints.extend(self._handle_list_constructor(scope, context, call))
        return constraints

    def _handle_memoryview(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle ``memoryview(obj)`` with bidirectional element aliasing to ``obj``."""
        if not call.target:
            return []
        solver = self._solver
        if solver is None:
            return []
        mv_obj = BuiltinInstanceObject(
            context=context,
            alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT),
            builtin_type="memoryview",
        )
        target_ctx = self.state.get_variable(scope, context, call.target)
        solver.handle_new_points_to(
            target_ctx, scope, PointsToSet.singleton(mv_obj, arena=self.state.arena)
        )
        if call.args:
            buf_var = call.args[0]
            mv_elem = self.state.get_field(scope, context, mv_obj, elem())
            wired_buffers: Set["AbstractObject"] = set()

            def link_buffer() -> None:
                buf_ctx = self.state.get_variable(scope, context, buf_var)
                for buf_obj in self.state.get_points_to(buf_ctx):
                    if buf_obj in wired_buffers:
                        continue
                    wired_buffers.add(buf_obj)
                    buf_elem = self.state.get_field(scope, context, buf_obj, elem())
                    self.state._add_var_points_flow(buf_elem, mv_elem)
                    self.state._add_var_points_flow(mv_elem, buf_elem)
                    if isinstance(buf_obj, ListObject):
                        buf_only = self.state.get_field(scope, context, buf_obj, elem_only())
                        self.state._add_var_points_flow(mv_elem, buf_only)

            self._defer_on_source(
                ("memoryview-buffer", scope, context, call),
                scope,
                context,
                buf_var,
                link_buffer,
            )
        return []

    def _handle_memoryview_tolist(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Return a list containing elements from ``memoryview.tolist()``."""
        if not call.target:
            return []
        constraints: List["Constraint"] = [
            AllocConstraint(
                target=call.target, alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.LIST)
            )
        ]
        if method_obj.receiver_var is not None:
            elem_var = self._make_temp_var("mv_tolist_elem", call)
            constraints.extend(
                [
                    LoadConstraint(base=method_obj.receiver_var, field=elem(), target=elem_var),
                    StoreConstraint(base=call.target, field=elem(), source=elem_var),
                ]
            )
        return constraints

    def _handle_memoryview_view(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Forward ``memoryview.toreadonly()`` / ``memoryview.cast(...)`` to alias receiver."""
        if call.target and method_obj.receiver_var is not None:
            return [CopyConstraint(source=method_obj.receiver_var, target=call.target)]
        return []

    def _handle_pow(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle ``pow(base, exp[, mod])`` with user ``__pow__``/``__rpow__`` dispatch."""
        if call.args:
            self._install_user_special_method_call(
                scope,
                context,
                call,
                call.args[0],
                "__pow__",
                call_args=call.args[1:],
                forward_result=True,
            )
        if len(call.args) >= 2:
            self._install_user_special_method_call(
                scope,
                context,
                call,
                call.args[1],
                "__rpow__",
                call_args=(call.args[0],),
                forward_result=True,
            )
        return self._handle_generic_precise(scope, context, call)

    def _handle_divmod(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle ``divmod(a, b)`` with tuple return and user ``__divmod__``/``__rdivmod__``."""
        if len(call.args) >= 2:
            self._install_user_special_method_call(
                scope,
                context,
                call,
                call.args[0],
                "__divmod__",
                call_args=(call.args[1],),
                forward_result=True,
            )
            self._install_user_special_method_call(
                scope,
                context,
                call,
                call.args[1],
                "__rdivmod__",
                call_args=(call.args[0],),
                forward_result=True,
            )
        if not call.target:
            return []
        scalar_var = self._make_temp_var("divmod_scalar", call)
        return [
            AllocConstraint(
                target=call.target, alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.TUPLE)
            ),
            AllocConstraint(
                target=scalar_var,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.INTEGER),
            ),
            StoreConstraint(base=call.target, field=key(0), source=scalar_var),
            StoreConstraint(base=call.target, field=key(1), source=scalar_var),
            StoreConstraint(base=call.target, field=elem(), source=scalar_var),
        ]

    def _handle_complex(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle ``complex(real[, imag])`` with user ``__complex__``/``__float__``/``__index__``."""
        for arg in call.args[:2]:
            self._install_user_special_method_call(
                scope,
                context,
                call,
                arg,
                "__complex__",
                forward_result=True,
            )
            self._install_user_special_method_call(scope, context, call, arg, "__float__")
            self._install_user_special_method_call(scope, context, call, arg, "__index__")
        for kw_name in ("real", "imag"):
            kw_var = next((v for k, v in call.kwargs if k == kw_name), None)
            if kw_var is not None:
                self._install_user_special_method_call(scope, context, call, kw_var, "__complex__")
                self._install_user_special_method_call(scope, context, call, kw_var, "__float__")
                self._install_user_special_method_call(scope, context, call, kw_var, "__index__")
        return self._handle_generic_precise(scope, context, call)

    def _handle_all_any(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle ``all(iterable)`` and ``any(iterable)``."""
        constraints: List["Constraint"] = []
        if call.args:
            elem_var = self._make_temp_var("bool_iter_elem", call)
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope, context, call, call.args[0], elem_var, "all_any", note_target=call.target
                )
            )
            self._install_user_truth_protocol(scope, context, call, elem_var)
        if call.target:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.BOOLEAN)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
        return constraints

    def _handle_callable(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle callable(obj)."""
        constraints = []

        if call.target:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.BOOLEAN)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        return constraints

    def _handle_print(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle ``print(*args, ...)`` invoking ``__str__`` on printed values."""
        constraints: List["Constraint"] = []
        for idx, (arg_var, is_starred) in enumerate(call.iter_args()):
            if is_starred:
                elem_var = self._make_temp_var(f"print_star_{idx}", call)
                constraints.append(LoadConstraint(base=arg_var, field=elem(), target=elem_var))
                self._emit_user_format_hooks(scope, context, call, elem_var, include_format=False)
            else:
                self._emit_user_format_hooks(scope, context, call, arg_var, include_format=False)
        constraints.extend(self._handle_generic_builtin(scope, context, call, "print"))
        return constraints

    def _install_str_percent_mapping_reads(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
        arg_var: "Variable",
        elem_var: "Variable",
    ) -> None:
        """Invoke ``mapping.__getitem__(k)`` for ``'%(k)s' % mapping`` format templates."""
        solver = self._solver
        if solver is None:
            return
        state = self.state
        receiver_ctx = (
            state.get_variable(scope, context, method_obj.receiver_var)
            if getattr(method_obj, "receiver_var", None) is not None
            else None
        )
        emitted_keys: Set[Any] = set()

        def emit_for_template(template: Any) -> None:
            matches = (
                re.findall(rb"%\(([^)]+)\)", template)
                if isinstance(template, bytes)
                else re.findall(r"%\(([^)]+)\)", template)
            )
            for match_key in matches:
                if match_key in emitted_keys:
                    continue
                emitted_keys.add(match_key)
                tag = stable_token((template, match_key))
                key_var = self._make_temp_var(f"str_pct_key_{tag}", call)
                key_ctx = state.get_variable(scope, context, key_var)
                key_const = ConstantObject(
                    context,
                    AllocSite(stmt=call.stmt, kind=AllocKind.CONSTANT),
                    match_key,
                )
                solver.handle_new_points_to(
                    key_ctx, scope, PointsToSet.singleton(key_const, arena=state.arena)
                )
                gi_var = self._make_temp_var(f"optional_callee@str_pct_gi_{tag}", call)
                solver.add_constraint(
                    scope,
                    context,
                    AttrReadConstraint(
                        base=arg_var,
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
                        args=(key_var,),
                        kwargs=(),
                        target=elem_var,
                        call_site=call.call_site,
                    ),
                )

        def sync_templates() -> None:
            recv = getattr(method_obj, "receiver", None)
            if isinstance(recv, ConstantObject) and isinstance(recv.value, (str, bytes)):
                emit_for_template(recv.value)
            if receiver_ctx is not None:
                for obj in state.get_points_to(receiver_ctx):
                    if isinstance(obj, ConstantObject) and isinstance(obj.value, (str, bytes)):
                        emit_for_template(obj.value)

        if receiver_ctx is not None:
            state.dependencies.subscribe(
                ("str-pct-mapping", scope, context, call, method_obj),
                (receiver_ctx,),
                sync_templates,
                run_initial=True,
            )
        else:
            sync_templates()

    def _handle_input(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle ``input(prompt=...)`` returning a ``str``."""
        constraints: List["Constraint"] = []
        if call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__str__")
            self._install_user_special_method_call(scope, context, call, call.args[0], "__repr__")
        if call.target:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.STRING)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
        return constraints

    def _handle_generic_precise(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Model a scalar builtin with an opaque, capability-free result."""
        return self._handle_generic_builtin(scope, context, call, "scalar")

    def _handle_bool_result(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Model a builtin whose result is a boolean."""
        return self._handle_bool(scope, context, call)

    def _handle_len_method(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model dunder/search methods returning an integer (``__len__``, ``find``, ...)."""
        if method_obj.method_name in {"find", "rfind", "rindex"} and len(call.args) > 1:
            for bound_arg in call.args[1:]:
                self._install_user_special_method_call(scope, context, call, bound_arg, "__index__")
        return self._handle_len(scope, context, call)

    def _handle_bool_method(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model dunder/predicate methods returning a boolean (``__bool__``, ``startswith``, ...)."""
        if method_obj.method_name in {"startswith", "endswith"} and len(call.args) > 1:
            for bound_arg in call.args[1:]:
                self._install_user_special_method_call(scope, context, call, bound_arg, "__index__")
        return self._handle_bool(scope, context, call)

    def _handle_float_method(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model dunder methods returning a float (``__float__``)."""
        return self._handle_float(scope, context, call)

    def _handle_generic_constructor(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint", builtin_name: str
    ) -> List["Constraint"]:
        """Handle generic builtin constructor."""
        constraints = []

        if call.target:
            logger.debug(f"Generic constructor: {builtin_name}")
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        return constraints

    def _handle_exception_constructor(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Allocate an exception and retain its constructor arguments in ``args``."""
        if not call.target:
            return []

        exception_args = tuple(call.args) + tuple(argument for _, argument in call.kwargs)
        args_var = Variable(
            name=f"$exception_args@{call.call_site.short_id()}",
            kind=VariableKind.TEMPORARY,
        )
        constraints: List["Constraint"] = [
            AllocConstraint(
                target=call.target,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT),
            ),
            AllocConstraint(
                target=args_var,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.TUPLE),
            ),
            StoreConstraint(base=call.target, field=attr("args"), source=args_var),
        ]
        for index, argument in enumerate(exception_args):
            constraints.append(StoreConstraint(base=args_var, field=key(index), source=argument))
            constraints.append(StoreConstraint(base=args_var, field=elem(), source=argument))
        return constraints

    def _handle_exception_group_constructor(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Model ``ExceptionGroup.exceptions`` as a tuple of its members."""
        constraints = self._handle_exception_constructor(scope, context, call)
        if not call.target:
            return constraints
        if self._solver is not None:
            eg_obj = BuiltinInstanceObject(
                context=context,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT),
                builtin_type="ExceptionGroup",
            )
            target_ctx = self.state.get_variable(scope, context, call.target)
            self._solver.handle_new_points_to(
                target_ctx, scope, PointsToSet.singleton(eg_obj, arena=self.state.arena)
            )
        if len(call.args) < 2:
            return constraints

        exceptions_var = self._make_temp_var("exception_group_members", call)
        members_var = self._make_temp_var("exception_group_member", call)
        alloc_site = self._exception_group_alloc_sites.get(id(call))
        if alloc_site is None:
            alloc_site = IRCall(
                ast.Call(func=ast.Name(id="tuple", ctx=ast.Load()), args=[], keywords=[])
            )
            self._exception_group_alloc_sites[id(call)] = alloc_site
        constraints.extend(
            [
                AllocConstraint(
                    target=exceptions_var,
                    # ``args`` already allocates a tuple at ``call.stmt``;
                    # this distinct synthetic site avoids reusing that object.
                    alloc_site=AllocSite(stmt=alloc_site, kind=AllocKind.TUPLE),
                ),
                LoadConstraint(base=call.args[1], field=elem(), target=members_var),
                StoreConstraint(
                    base=exceptions_var,
                    field=elem(),
                    source=members_var,
                ),
                StoreConstraint(
                    base=call.target,
                    field=attr("exceptions"),
                    source=exceptions_var,
                ),
            ]
        )
        return constraints

    def _emit_exception_group_condition_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """If ``split``/``subgroup`` receives a callable predicate, invoke it on members."""
        if not call.args or method_obj.receiver_var is None or self._solver is None:
            return []
        cond_var = call.args[0]
        cond_ctx = self.state.get_variable(scope, context, cond_var)
        excs_var = self._make_temp_var("eg_cond_excs", call)
        member_var = self._make_temp_var("eg_cond_member", call)
        installed = False

        def emit_pred() -> None:
            nonlocal installed
            if installed:
                return
            pts = self.state.get_points_to(cond_ctx)
            if not any(
                getattr(obj, "alloc_site", None) is not None
                and obj.alloc_site.kind in {AllocKind.FUNCTION, AllocKind.METHOD}
                for obj in pts
            ):
                return
            installed = True
            self._solver.add_constraint(
                scope,
                context,
                LoadConstraint(
                    base=method_obj.receiver_var, field=attr("exceptions"), target=excs_var
                ),
            )
            self._solver.add_constraint(
                scope,
                context,
                LoadConstraint(base=excs_var, field=elem(), target=member_var),
            )
            self._solver.add_constraint(
                scope,
                context,
                CallConstraint(
                    callee=cond_var,
                    args=(member_var,),
                    kwargs=(),
                    target=None,
                    call_site=call.call_site,
                ),
            )

        self.state.dependencies.subscribe(
            ("eg-cond-pred", scope, context, call), (cond_ctx,), emit_pred, run_initial=True
        )
        return []

    def _handle_exception_group_split(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``ExceptionGroup.split(condition)`` returning ``(matched, rest)``."""
        constraints = self._emit_exception_group_condition_call(scope, context, call, method_obj)
        if not call.target or method_obj.receiver_var is None:
            return constraints
        constraints.extend(
            [
                AllocConstraint(
                    target=call.target,
                    alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.TUPLE),
                ),
                StoreConstraint(base=call.target, field=key(0), source=method_obj.receiver_var),
                StoreConstraint(base=call.target, field=key(1), source=method_obj.receiver_var),
                StoreConstraint(base=call.target, field=elem(), source=method_obj.receiver_var),
            ]
        )
        return constraints

    def _handle_exception_group_subgroup(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``ExceptionGroup.subgroup(condition)`` and ``derive(excs)``."""
        constraints = self._emit_exception_group_condition_call(scope, context, call, method_obj)
        if call.target and method_obj.receiver_var is not None:
            constraints.append(CopyConstraint(source=method_obj.receiver_var, target=call.target))
        return constraints

    def _handle_slot_descriptor_get(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``__get__(inst, owner=None)`` on slot, function, classmethod, and staticmethod descriptors."""
        recv = method_obj.receiver
        if isinstance(recv, (FunctionObject, MethodObject)):
            if not call.target or self._solver is None:
                return []
            solver = self._solver
            state = self.state
            target_ctx = state.get_variable(scope, context, call.target)
            raw_fn = FunctionObject(
                context=recv.context,
                alloc_site=recv.alloc_site,
                ir=recv.ir,
                container_scope=recv.container_scope,
            )
            if getattr(recv.ir, "is_static_method", False):
                solver.handle_new_points_to(
                    target_ctx, scope, PointsToSet.singleton(raw_fn, arena=state.arena)
                )
                return []
            if not call.args:
                solver.handle_new_points_to(
                    target_ctx, scope, PointsToSet.singleton(recv, arena=state.arena)
                )
                return []
            inst_ctx = state.get_variable(scope, context, call.args[0])
            owner_ctx = (
                state.get_variable(scope, context, call.args[1]) if len(call.args) > 1 else None
            )
            watched = (inst_ctx, owner_ctx) if owner_ctx is not None else (inst_ctx,)
            is_cm = getattr(recv.ir, "is_class_method", False)
            is_prop = getattr(recv.ir, "is_getter", False)
            emitted: Set["AbstractObject"] = set()
            prop_getter_ctx = None
            if is_prop:
                getter_var = self._make_temp_var("prop_dunder_getter", call)
                prop_getter_ctx = state.get_variable(scope, context, getter_var)
                solver.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=getter_var,
                        args=(),
                        kwargs=(),
                        target=call.target,
                        call_site=call.call_site,
                    ),
                )

            def sync_bind() -> None:
                if is_cm:
                    owners = []
                    if owner_ctx is not None:
                        for o in state.get_points_to(owner_ctx):
                            if isinstance(o, ClassObject):
                                owners.append(o)
                    for i_obj in state.get_points_to(inst_ctx):
                        if isinstance(i_obj, InstanceObject):
                            owners.append(i_obj.class_obj)
                        elif isinstance(i_obj, ClassObject):
                            owners.append(i_obj)
                    for owner_cls in owners:
                        bound = MethodObject(
                            recv.context,
                            recv.alloc_site,
                            recv.container_scope,
                            recv.ir,
                            owner_cls,
                            None,
                        )
                        if bound not in emitted:
                            emitted.add(bound)
                            solver.handle_new_points_to(
                                target_ctx, scope, PointsToSet.singleton(bound, arena=state.arena)
                            )
                    return

                for i_obj in state.get_points_to(inst_ctx):
                    if isinstance(i_obj, ConstantObject) and i_obj.value is None:
                        bound_obj: "AbstractObject" = recv if is_prop else raw_fn
                    elif isinstance(i_obj, InstanceObject):
                        bound_obj = MethodObject(
                            recv.context,
                            recv.alloc_site,
                            recv.container_scope,
                            recv.ir,
                            i_obj.class_obj,
                            i_obj,
                        )
                        if is_prop and prop_getter_ctx is not None:
                            if bound_obj not in emitted:
                                emitted.add(bound_obj)
                                solver.handle_new_points_to(
                                    prop_getter_ctx,
                                    scope,
                                    PointsToSet.singleton(bound_obj, arena=state.arena),
                                )
                            continue
                    elif isinstance(i_obj, ClassObject):
                        bound_obj = MethodObject(
                            recv.context,
                            recv.alloc_site,
                            recv.container_scope,
                            recv.ir,
                            i_obj,
                            i_obj,
                        )
                    else:
                        bound_obj = raw_fn
                    if bound_obj not in emitted:
                        emitted.add(bound_obj)
                        solver.handle_new_points_to(
                            target_ctx,
                            scope,
                            PointsToSet.singleton(bound_obj, arena=state.arena),
                        )

            state.dependencies.subscribe(
                ("fn-descriptor-get", scope, context, call, recv),
                watched,
                sync_bind,
                run_initial=True,
            )
            return []
        if not isinstance(recv, SlotDescriptorObject):
            return self._handle_generic_method(scope, context, call, method_obj)
        if not call.target or not call.args:
            return []
        return [
            LoadConstraint(
                base=call.args[0],
                field=attr(recv.slot_name),
                target=call.target,
            )
        ]

    def _handle_slot_descriptor_set(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``Cls.slot.__set__(inst, value)``."""
        recv = method_obj.receiver
        if not isinstance(recv, SlotDescriptorObject):
            return self._handle_generic_method(scope, context, call, method_obj)
        if len(call.args) < 2:
            return []
        return [
            StoreConstraint(
                base=call.args[0],
                field=attr(recv.slot_name),
                source=call.args[1],
            )
        ]

    def _handle_slot_descriptor_delete(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``Cls.slot.__delete__(inst)``."""
        if not isinstance(method_obj.receiver, SlotDescriptorObject):
            return self._handle_generic_method(scope, context, call, method_obj)
        return []

    def _handle_generic_builtin(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint", function_name: str
    ) -> List["Constraint"]:
        """Handle generic builtin function."""
        constraints = []

        if call.target:
            logger.debug(f"Generic builtin function: {function_name}")
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        return constraints

    def _handle_string_join(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``sep.join(iterable)`` producing exact constant strings for short positional sequences."""
        constraints: List["Constraint"] = []
        if call.args:
            join_elem = self._make_temp_var("str_join_elem", call)
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope, context, call, call.args[0], join_elem, "str_join"
                )
            )
        if not call.target:
            return constraints
        constraints.append(
            AllocConstraint(
                target=call.target,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.STRING),
            )
        )
        solver = self._solver
        if solver is None or not call.args:
            return constraints

        state = self.state
        target_ctx = state.get_variable(scope, context, call.target)
        items_ctx = state.get_variable(scope, context, call.args[0])
        receiver_ctx = (
            state.get_variable(scope, context, method_obj.receiver_var)
            if getattr(method_obj, "receiver_var", None) is not None
            else None
        )
        dep_key = ("str-join", scope, context, call, method_obj)
        watched: Set[Any] = {items_ctx}
        if receiver_ctx is not None:
            watched.add(receiver_ctx)
        emitted_values: Set[str] = set()

        def emit_joined() -> None:
            seps: Set[str] = set()
            recv = getattr(method_obj, "receiver", None)
            if isinstance(recv, ConstantObject) and isinstance(recv.value, str):
                seps.add(recv.value)
            if receiver_ctx is not None:
                for obj in state.get_points_to(receiver_ctx):
                    if isinstance(obj, ConstantObject) and isinstance(obj.value, str):
                        seps.add(obj.value)
            if not seps:
                return

            new_watchers: List[Any] = []
            produced: List[str] = []
            for seq_obj in state.get_points_to(items_ctx):
                if not isinstance(seq_obj, (ListObject, TupleObject)):
                    continue
                seq_elem_ctx = state.raw_field(scope, context, seq_obj, elem())
                if seq_elem_ctx not in watched:
                    watched.add(seq_elem_ctx)
                    new_watchers.append(seq_elem_ctx)
                rval = getattr(
                    getattr(seq_obj.alloc_site, "stmt", None), "get_rval", lambda: None
                )()
                literal_len = (
                    len(rval.elts)
                    if isinstance(rval, (ast.List, ast.Tuple))
                    and not any(isinstance(elt, ast.Starred) for elt in rval.elts)
                    else None
                )
                pos_choices: List[List[str]] = []
                valid_seq = True
                max_idx = min(6, literal_len) if literal_len is not None else 6
                for idx in range(max_idx):
                    if literal_len is not None:
                        f_ctx = state.raw_field(scope, context, seq_obj, key(idx))
                    else:
                        f_ctx = state._field_ctx_cache.get((seq_obj, key(idx)))
                        if f_ctx is None:
                            fa = state._field_accesses.get((seq_obj, key(idx)))
                            if fa is not None:
                                f_ctx = state.raw_field(scope, context, seq_obj, key(idx))
                        if f_ctx is None:
                            break
                    if f_ctx not in watched:
                        watched.add(f_ctx)
                        new_watchers.append(f_ctx)
                    consts = sorted(
                        {
                            obj.value
                            for obj in state.get_points_to(f_ctx)
                            if isinstance(obj, ConstantObject) and isinstance(obj.value, str)
                        }
                    )
                    if not consts:
                        valid_seq = False
                        continue
                    pos_choices.append(consts)
                if not valid_seq or not pos_choices:
                    continue
                total = len(seps)
                for choices in pos_choices:
                    total *= len(choices)
                    if total > 128:
                        break
                if total > 128:
                    continue
                from itertools import product

                for sep in seps:
                    for combo in product(*pos_choices):
                        val = sep.join(combo)
                        if val not in emitted_values:
                            emitted_values.add(val)
                            produced.append(val)

            if new_watchers:
                state.dependencies.subscribe(
                    ("str-join-fields", scope, context, call, method_obj, len(watched)),
                    tuple(watched),
                    emit_joined,
                )
            if produced:
                const_objs = [
                    ConstantObject(
                        context,
                        AllocSite(f"<str-join:{val}>", AllocKind.CONSTANT),
                        val,
                    )
                    for val in produced
                ]
                solver.handle_new_points_to(
                    target_ctx, scope, PointsToSet.from_objects(const_objs, arena=state.arena)
                )

        state.dependencies.subscribe(dep_key, tuple(watched), emit_joined)
        emit_joined()
        return constraints

    def _handle_string_result(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model a ``str`` method that returns another string.

        Keeping the result typed as a string is what makes chains such as
        ``name.strip().lower().split(",")`` resolve; the previous generic
        handler returned an untyped object that broke the chain.
        """
        constraints: List["Constraint"] = []
        if method_obj.method_name == "format":
            for idx, (arg_var, is_starred) in enumerate(call.iter_args()):
                if is_starred:
                    elem_var = self._make_temp_var(f"str_fmt_star_{idx}", call)
                    constraints.append(LoadConstraint(base=arg_var, field=elem(), target=elem_var))
                    self._emit_user_format_hooks(
                        scope, context, call, elem_var, include_format=True
                    )
                else:
                    self._emit_user_format_hooks(scope, context, call, arg_var, include_format=True)
            for idx, (kw_name, kw_var) in enumerate(call.kwargs):
                if kw_name is None:
                    elem_var = self._make_temp_var(f"str_fmt_kw_{idx}", call)
                    constraints.append(LoadConstraint(base=kw_var, field=elem(), target=elem_var))
                    self._emit_user_format_hooks(
                        scope, context, call, elem_var, include_format=True
                    )
                else:
                    self._emit_user_format_hooks(scope, context, call, kw_var, include_format=True)
            self._install_str_format_field_accesses(
                scope, context, call, method_obj, is_format_map=False
            )
        elif method_obj.method_name == "format_map" and call.args:
            elem_var = self._make_temp_var("str_fmt_map_val", call)
            constraints.append(LoadConstraint(base=call.args[0], field=elem(), target=elem_var))
            self._emit_user_format_hooks(scope, context, call, elem_var, include_format=True)
            self._install_str_format_field_accesses(
                scope, context, call, method_obj, is_format_map=True
            )
        elif method_obj.method_name == "translate" and call.args:
            if self._solver is not None:
                key_var = self._make_temp_var("str_translate_ord", call)
                key_ctx = self.state.get_variable(scope, context, key_var)
                key_const = ConstantObject(
                    context, AllocSite(stmt=call.stmt, kind=AllocKind.CONSTANT), 97
                )
                self._solver.handle_new_points_to(
                    key_ctx, scope, PointsToSet.singleton(key_const, arena=self.state.arena)
                )
                gi_var = self._make_temp_var("optional_callee@str_translate_gi", call)
                constraints.append(
                    AttrReadConstraint(
                        base=call.args[0],
                        attr="__getitem__",
                        target=gi_var,
                        call_site=call.call_site,
                    )
                )
                constraints.append(
                    CallConstraint(
                        callee=gi_var,
                        args=(key_var,),
                        kwargs=(),
                        target=None,
                        call_site=call.call_site,
                    )
                )
        elif method_obj.method_name == "replace" and len(call.args) > 2:
            self._install_user_special_method_call(scope, context, call, call.args[2], "__index__")
        elif (
            method_obj.method_name in {"ljust", "rjust", "center", "zfill", "expandtabs"}
            and call.args
        ):
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")
        if call.target:
            constraints.append(
                AllocConstraint(
                    target=call.target,
                    alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.STRING),
                )
            )
        return constraints

    def _install_str_format_field_accesses(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
        *,
        is_format_map: bool,
    ) -> None:
        """Emit attribute/subscript reads implied by constant ``str.format`` templates.

        Templates such as ``"{0.a}".format(obj)`` or ``"{x.a[0].b}".format(x=obj)``
        perform live attribute and subscript lookups on the formatted arguments
        (triggering properties, descriptors, ``__getattr__``, and ``__getitem__``).
        """
        solver = self._solver
        if solver is None:
            return
        state = self.state
        receiver_ctx = (
            state.get_variable(scope, context, method_obj.receiver_var)
            if getattr(method_obj, "receiver_var", None) is not None
            else None
        )
        emitted_templates: Set[str] = set()
        kw_map = {k: v for k, v in call.kwargs if k is not None}
        has_starred = any(call.starred)
        has_double_star = any(k is None for k, _ in call.kwargs)

        def resolve_root(first: Any, auto_idx: int, tag: str) -> Optional[Variable]:
            if is_format_map:
                if not call.args:
                    return None
                root_var = self._make_temp_var(f"str_fmt_map_root_{tag}", call)
                solver.add_constraint(
                    scope,
                    context,
                    LoadConstraint(base=call.args[0], field=key(first), target=root_var),
                )
                solver.add_constraint(
                    scope, context, LoadConstraint(base=call.args[0], field=elem(), target=root_var)
                )
                key_var = self._make_temp_var(f"str_fmt_map_key_{tag}", call)
                key_ctx = state.get_variable(scope, context, key_var)
                key_const = ConstantObject(
                    context,
                    AllocSite(stmt=call.stmt, kind=AllocKind.CONSTANT),
                    first,
                )
                solver.handle_new_points_to(
                    key_ctx, scope, PointsToSet.singleton(key_const, arena=state.arena)
                )
                gi_var = self._make_temp_var(f"optional_callee@str_fmt_map_gi_{tag}", call)
                solver.add_constraint(
                    scope,
                    context,
                    AttrReadConstraint(
                        base=call.args[0],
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
                        args=(key_var,),
                        kwargs=(),
                        target=root_var,
                        call_site=call.call_site,
                    ),
                )
                return root_var
            if first == "":
                idx = auto_idx
            elif isinstance(first, int):
                idx = first
            elif isinstance(first, str):
                if first in kw_map:
                    return kw_map[first]
                if has_double_star:
                    root_var = self._make_temp_var(f"str_fmt_kwroot_{tag}", call)
                    for k_name, k_var in call.kwargs:
                        if k_name is None:
                            solver.add_constraint(
                                scope,
                                context,
                                LoadConstraint(base=k_var, field=key(first), target=root_var),
                            )
                            solver.add_constraint(
                                scope,
                                context,
                                LoadConstraint(base=k_var, field=elem(), target=root_var),
                            )
                    return root_var
                return None
            else:
                return None
            if not has_starred:
                if 0 <= idx < len(call.args):
                    return call.args[idx]
                return None
            root_var = self._make_temp_var(f"str_fmt_posroot_{tag}", call)
            for a_idx, (a_var, is_star) in enumerate(call.iter_args()):
                if is_star:
                    solver.add_constraint(
                        scope, context, LoadConstraint(base=a_var, field=elem(), target=root_var)
                    )
                elif a_idx == idx:
                    solver.add_constraint(
                        scope, context, CopyConstraint(source=a_var, target=root_var)
                    )
            return root_var

        def process_template(template: str) -> None:
            if template in emitted_templates:
                return
            emitted_templates.add(template)
            try:
                parsed = list(string.Formatter().parse(template))
            except (ValueError, KeyError, IndexError):
                return
            auto_idx = 0
            field_specs: List[str] = []
            for _, field_name, format_spec, _ in parsed:
                if field_name is not None:
                    field_specs.append(field_name)
                if format_spec and "{" in format_spec:
                    try:
                        for _, nested_name, _, _ in string.Formatter().parse(format_spec):
                            if nested_name is not None:
                                field_specs.append(nested_name)
                    except (ValueError, KeyError, IndexError):
                        pass
            for f_pos, field_name in enumerate(field_specs):
                try:
                    first, rest_iter = _string.formatter_field_name_split(field_name)
                    rest = list(rest_iter)
                except (ValueError, KeyError, IndexError):
                    continue
                cur_auto = auto_idx
                if first == "":
                    auto_idx += 1
                if not rest and not is_format_map:
                    continue
                tag = stable_token((template, f_pos, field_name))
                cur_var = resolve_root(first, cur_auto, tag)
                if cur_var is None:
                    continue
                for step_idx, (is_attr, seg) in enumerate(rest):
                    next_var = self._make_temp_var(f"str_fmt_step_{tag}_{step_idx}", call)
                    if is_attr:
                        solver.add_constraint(
                            scope,
                            context,
                            AttrReadConstraint(
                                base=cur_var,
                                attr=str(seg),
                                target=next_var,
                                call_site=call.call_site,
                            ),
                        )
                    else:
                        idx_var = self._make_temp_var(f"str_fmt_idx_{tag}_{step_idx}", call)
                        idx_ctx = state.get_variable(scope, context, idx_var)
                        idx_obj = ConstantObject(
                            context,
                            AllocSite(f"<str-fmt-idx:{tag}:{step_idx}>", AllocKind.CONSTANT),
                            seg,
                        )
                        solver.handle_new_points_to(
                            idx_ctx, scope, PointsToSet.singleton(idx_obj, arena=state.arena)
                        )
                        solver.add_constraint(
                            scope,
                            context,
                            LoadSubscrConstraint(
                                target=next_var,
                                base=cur_var,
                                index=idx_var,
                                site=call.call_site.statement,
                            ),
                        )
                    cur_var = next_var
                self._emit_user_format_hooks(scope, context, call, cur_var, include_format=True)

        def sync_templates() -> None:
            recv = getattr(method_obj, "receiver", None)
            if isinstance(recv, ConstantObject) and isinstance(recv.value, str):
                process_template(recv.value)
            if receiver_ctx is not None:
                for obj in state.get_points_to(receiver_ctx):
                    if isinstance(obj, ConstantObject) and isinstance(obj.value, str):
                        process_template(obj.value)

        if receiver_ctx is not None:
            state.dependencies.subscribe(
                ("str-format-fields", scope, context, call, method_obj),
                (receiver_ctx,),
                sync_templates,
                run_initial=True,
            )
        else:
            sync_templates()

    def _handle_string_split(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``split``/``splitlines``/``partition`` (and ``ExceptionGroup.split``)."""
        if (
            method_obj.method_name == "split"
            and isinstance(method_obj.receiver, BuiltinInstanceObject)
            and method_obj.receiver.builtin_type in {"ExceptionGroup", "BaseExceptionGroup"}
        ):
            return self._handle_exception_group_split(scope, context, call, method_obj)
        if method_obj.method_name in {"split", "rsplit"}:
            if len(call.args) > 1:
                self._install_user_special_method_call(
                    scope, context, call, call.args[1], "__index__"
                )
            ms_var = next((v for k, v in call.kwargs if k == "maxsplit"), None)
            if ms_var is not None:
                self._install_user_special_method_call(scope, context, call, ms_var, "__index__")
        constraints: List["Constraint"] = []
        if not call.target:
            return constraints
        constraints.append(
            AllocConstraint(
                target=call.target,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.LIST),
            )
        )
        solver = self._solver
        if solver is None or method_obj.method_name != "split" or len(call.args) > 1 or call.kwargs:
            element_var = self._make_temp_var("str_split_elem", call)
            constraints.append(
                AllocConstraint(
                    target=element_var,
                    alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.STRING),
                )
            )
            constraints.append(StoreConstraint(base=call.target, field=key(0), source=element_var))
            constraints.append(StoreConstraint(base=call.target, field=elem(), source=element_var))
            return constraints

        state = self.state
        receiver_ctx = (
            state.get_variable(scope, context, method_obj.receiver_var)
            if getattr(method_obj, "receiver_var", None) is not None
            else None
        )
        sep_ctx = state.get_variable(scope, context, call.args[0]) if call.args else None
        watched = [ctx for ctx in (receiver_ctx, sep_ctx) if ctx is not None]
        emitted_parts: Set[Tuple[int, str]] = set()
        emitted_fallback = False

        def emit_fallback() -> None:
            nonlocal emitted_fallback
            if emitted_fallback:
                return
            emitted_fallback = True
            element_var = self._make_temp_var("str_split_elem", call)
            solver.add_constraint(
                scope,
                context,
                AllocConstraint(
                    target=element_var,
                    alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.STRING),
                ),
            )
            solver.add_constraint(
                scope, context, StoreConstraint(base=call.target, field=key(0), source=element_var)
            )
            solver.add_constraint(
                scope, context, StoreConstraint(base=call.target, field=elem(), source=element_var)
            )

        def emit_split() -> None:
            recv_objs = []
            recv = getattr(method_obj, "receiver", None)
            if isinstance(recv, ConstantObject) and isinstance(recv.value, str):
                recv_objs.append(recv)
            if receiver_ctx is not None:
                recv_objs.extend(state.get_points_to(receiver_ctx))
            if not recv_objs:
                return

            if sep_ctx is not None:
                sep_objs = list(state.get_points_to(sep_ctx))
                if not sep_objs:
                    return
            else:
                sep_objs = [None]

            const_strings = []
            for obj in recv_objs:
                if isinstance(obj, ConstantObject) and isinstance(obj.value, str):
                    const_strings.append(obj.value)
                else:
                    emit_fallback()

            const_seps: List[Optional[str]] = []
            for sep_obj in sep_objs:
                if sep_obj is None:
                    const_seps.append(None)
                elif isinstance(sep_obj, ConstantObject) and (
                    isinstance(sep_obj.value, str) or sep_obj.value is None
                ):
                    const_seps.append(sep_obj.value)
                else:
                    emit_fallback()

            for text in dict.fromkeys(const_strings):
                for sep in dict.fromkeys(const_seps):
                    if sep == "":
                        continue
                    parts = text.split(sep)
                    if len(parts) > 32:
                        emit_fallback()
                        continue
                    for idx, part in enumerate(parts):
                        if (idx, part) in emitted_parts:
                            continue
                        emitted_parts.add((idx, part))
                        part_var = self._make_temp_var(f"str_split_part_{idx}", call)
                        part_ctx = state.get_variable(scope, context, part_var)
                        part_obj = ConstantObject(
                            context,
                            AllocSite(stmt=call.stmt, kind=AllocKind.CONSTANT),
                            part,
                        )
                        solver.handle_new_points_to(
                            part_ctx, scope, PointsToSet.singleton(part_obj, arena=state.arena)
                        )
                        solver.add_constraint(
                            scope,
                            context,
                            StoreConstraint(base=call.target, field=key(idx), source=part_var),
                        )
                        solver.add_constraint(
                            scope,
                            context,
                            StoreConstraint(base=call.target, field=elem(), source=part_var),
                        )

        if watched:
            state.dependencies.subscribe(
                ("str-split", scope, context, call, method_obj),
                tuple(watched),
                emit_split,
                run_initial=True,
            )
        else:
            emit_split()
        return constraints

    def _handle_generic_method(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle generic builtin method."""
        constraints = []

        if call.target:
            logger.debug(f"Generic builtin method: {method_obj.method_name}")
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        return constraints
