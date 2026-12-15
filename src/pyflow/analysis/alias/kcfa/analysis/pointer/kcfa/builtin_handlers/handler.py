"""Core builtin API handler assembling domain mixins and summary manager."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..constraints import AllocConstraint, CallConstraint
from ..heap_model import Field, FieldKind, attr, dict_keys, elem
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
    ListObject,
    NativeObject,
    SetObject,
    TupleObject,
)
from ..pointer_flow_graph import NormalNode
from ..points_to_set import PointsToSet
from ..stable_key import stable_token
from ..type_ref import TypeRefKind
from ..variable import Variable, VariableKind

if TYPE_CHECKING:
    from ..config import Config
    from ..constraints import Constraint
    from ..context import AbstractContext, Ctx, Scope
    from ..object import AbstractObject
    from ..solver import PointerSolver
    from ..state import PointerAnalysisState
    from ..variable import FieldAccess

from .sequences import _SequenceBuiltinsMixin
from .mappings import _MappingBuiltinsMixin
from .iteration import _IterationBuiltinsMixin
from .reflection import _ReflectionBuiltinsMixin
from .primitives import _PrimitiveBuiltinsMixin
from .generators_and_tuples import _GeneratorAndTupleBuiltinsMixin
from .flow_specs import (
    BuiltinFlowSpec,
    FUNCTION_FLOW_SPECS,
    GENERIC_OBJECT_METHOD_SPEC,
    METHOD_FLOW_SPECS,
)

logger = logging.getLogger(__name__)
EXCEPTION_BUILTINS = BUILTIN_EXCEPTION_NAMES
__all__ = ["BuiltinAPIHandler", "BuiltinSummaryManager"]


class BuiltinAPIHandler(
    _SequenceBuiltinsMixin,
    _MappingBuiltinsMixin,
    _IterationBuiltinsMixin,
    _ReflectionBuiltinsMixin,
    _PrimitiveBuiltinsMixin,
    _GeneratorAndTupleBuiltinsMixin,
):
    """Model Python builtin functions and methods via pointer-flow constraints."""

    # Builtin container types
    CONTAINER_TYPES = {"list", "dict", "tuple", "set", "frozenset"}

    # List methods that modify elements
    LIST_MUTATOR_METHODS = {"append", "extend", "insert", "__setitem__"}
    LIST_ACCESSOR_METHODS = {"__getitem__", "__iter__", "pop", "index"}

    # Dict methods
    DICT_MUTATOR_METHODS = {"__setitem__", "update", "setdefault"}
    DICT_ACCESSOR_METHODS = {"__getitem__", "get", "pop", "keys", "values", "items", "__iter__"}

    # Set methods
    SET_MUTATOR_METHODS = {"add", "update", "discard", "remove"}
    SET_ACCESSOR_METHODS = {"__iter__", "pop"}

    # Iterator/functional builtins
    ITERATOR_BUILTINS = {"iter", "next", "enumerate", "zip", "map", "filter", "reversed", "range"}

    # Scalar/type builtins
    TYPE_BUILTINS = {
        "len",
        "isinstance",
        "issubclass",
        "type",
        "object",
        "bool",
        "int",
        "float",
        "str",
        "bytes",
    }

    def __init__(self, state: "PointerAnalysisState", config: "Config"):
        """Initialize builtin handler.

        Args:
            state: Pointer analysis state
            config: Analysis configuration
        """
        self.state = state
        self.config = config
        self._solver: Optional["PointerSolver"] = None
        self._installed_iteration_helpers: Set = set()
        self._method_handlers: Dict[str, callable] = self._init_method_handlers()
        self._function_handlers: Dict[str, callable] = self._init_function_handlers()

    def bind_solver(self, solver: "PointerSolver") -> None:
        """Attach the active solver so handlers can install deferred flows.

        Some builtins (``iter``, ``list``, ``dict``) must inspect the argument's
        points-to set to decide which heap field carries the iteration values.
        The set may still be empty when the call is first processed, so the
        handler installs a dependency and re-emits the loads when it grows.
        """
        self._solver = solver

    @staticmethod
    def _iteration_fields(points: "PointsToSet") -> Set["Field"]:
        """Return the fields that carry an object's iteration values.

        Python iterates a mapping over its *keys*; every other modelled
        container (and every generator) iterates ``elem()``.
        """
        fields: Set["Field"] = set()
        for obj in points:
            if isinstance(obj, DictObject):
                fields.add(dict_keys())
            else:
                fields.add(elem())
        return fields

    def _note_unmodelled_string_iteration(
        self,
        scope: "Scope",
        context: "AbstractContext",
        points: "PointsToSet",
        target_var: Optional["Variable"],
    ) -> None:
        """Report string iteration as incomplete instead of silently empty.

        Characters are not modelled, so ``for c in text`` used to produce an
        empty loop body while the result claimed to be complete.
        """
        solver = self._solver
        if solver is None or target_var is None:
            return
        if not any(
            (isinstance(obj, ConstantObject) and isinstance(obj.value, (str, bytes)))
            or (
                not isinstance(obj, ConstantObject)
                and getattr(getattr(obj, "alloc_site", None), "kind", None) is AllocKind.STRING
            )
            or (isinstance(obj, BuiltinInstanceObject) and obj.builtin_type in {"str", "bytes"})
            for obj in points
        ):
            return
        target_ctx = self.state.get_variable(scope, context, target_var)
        solver.mark_semantic_incomplete(
            variables=(target_ctx,),
            kind="unknown_builtin",
            message="iteration over a string/bytes value yields characters, which are not modelled",
        )

    def _emit_string_iteration_values(
        self,
        scope: "Scope",
        context: "AbstractContext",
        source_points: "PointsToSet",
        target_var: "Variable",
        stmt,
    ) -> None:
        """Emit conservative element types for ``str`` and ``bytes`` iteration.

        A string iterator yields newly-created one-character strings; a bytes
        iterator yields integer values.  The analysis does not track the
        concrete character or byte value, but retaining the result's builtin
        type is enough to preserve subsequent calls, attributes, and aliases.
        The summary objects are allocated at the iteration call site and are
        therefore distinct from the source string itself.
        """
        if self._solver is None:
            return
        result_objects = []
        seen_types: Set[str] = set()
        for obj in source_points:
            if isinstance(obj, ConstantObject):
                if isinstance(obj.value, bytes):
                    builtin_type = "int"
                elif isinstance(obj.value, str):
                    builtin_type = "str"
                else:
                    continue
            elif isinstance(obj, BuiltinInstanceObject) and obj.builtin_type in {"str", "bytes"}:
                builtin_type = "int" if obj.builtin_type == "bytes" else "str"
            elif getattr(getattr(obj, "alloc_site", None), "kind", None) is AllocKind.STRING:
                # AllocKind.STRING represents a string result.  Bytes results
                # are represented by BuiltinInstanceObject("bytes") above.
                builtin_type = "str"
            else:
                continue
            if builtin_type in seen_types:
                continue
            seen_types.add(builtin_type)
            result_objects.append(
                BuiltinInstanceObject(
                    context=context,
                    alloc_site=AllocSite(stmt=stmt, kind=AllocKind.OBJECT),
                    builtin_type=builtin_type,
                )
            )
        if result_objects:
            target_ctx = self.state.get_variable(scope, context, target_var)
            self._solver.handle_new_points_to(
                target_ctx,
                scope,
                PointsToSet.from_objects(result_objects, arena=self.state.arena),
            )

    def _defer_on_source(
        self,
        dependency_key,
        scope: "Scope",
        context: "AbstractContext",
        source_var: "Variable",
        emit,
    ) -> bool:
        """Run ``emit`` now and again whenever ``source_var`` grows."""
        solver = self._solver
        if solver is None:
            return False
        source_ctx = self.state.get_variable(scope, context, source_var)
        self.state.dependencies.subscribe(dependency_key, (source_ctx,), emit)
        emit()
        return True

    def _make_temp_var(self, prefix: str, call: "CallConstraint") -> "Variable":
        """Create a temporary variable unique to the call site."""
        return Variable(
            name=f"${prefix}@{call.call_site.short_id()}",
            kind=VariableKind.TEMPORARY,
        )

    def _install_user_special_method_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        receiver: "Variable",
        method_name: str,
        call_args: Tuple["Variable", ...] = (),
        forward_result: bool = False,
    ) -> None:
        """Model user special-method side effects behind scalar builtins."""
        solver = self._solver
        if solver is None:
            return

        method_var = self._make_temp_var(
            f"optional_callee@protocol_{method_name}_{stable_token(receiver)}", call
        )
        receiver_ctx = self.state.get_variable(scope, context, receiver)
        method_ctx = self.state.get_variable(scope, context, method_var)
        dispatched_meta: Set[Tuple[ClassObject, ClassObject]] = set()
        installed_call = False

        def dispatch_meta_variants(cls_obj: ClassObject) -> None:
            for variant in self.state.class_variants(cls_obj):
                meta_ref = variant.metaclass
                if meta_ref.kind is not TypeRefKind.USER or not isinstance(
                    meta_ref.target, ClassObject
                ):
                    continue
                meta_cls = meta_ref.target
                pair = (cls_obj, meta_cls)
                if pair in dispatched_meta:
                    continue
                if not any(
                    ref.kind is TypeRefKind.USER
                    and isinstance(ref.target, ClassObject)
                    and method_name in ref.target.ir.get_definitely_declared_names()
                    for ref in self.state.types.mro(self.state.types.ref(meta_cls))
                ):
                    continue
                dispatched_meta.add(pair)
                tok = stable_token((scope, context, call, cls_obj, meta_cls, method_name))
                cls_holder = self._make_temp_var(f"meta_proto_cls_{tok}", call)
                cls_holder_ctx = self.state.get_variable(scope, context, cls_holder)
                solver.handle_new_points_to(
                    cls_holder_ctx,
                    scope,
                    PointsToSet.singleton(cls_obj, arena=self.state.arena),
                )
                meta_fn = self._make_temp_var(
                    f"optional_callee@meta_proto_{method_name}_{tok}", call
                )
                meta_fn_ctx = self.state.get_variable(scope, context, meta_fn)
                if not solver.processor.handle_field_read(
                    solver, scope, context, meta_cls, attr(method_name), meta_fn
                ):
                    meta_field = self.state.raw_field(
                        meta_cls.container_scope,
                        meta_cls.container_scope.context,
                        meta_cls,
                        attr(method_name),
                    )
                    self.state._add_var_points_flow(meta_field, meta_fn_ctx)
                solver.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=meta_fn,
                        args=(cls_holder, *call_args),
                        kwargs=(),
                        target=call.target if forward_result else None,
                        call_site=call.call_site,
                    ),
                )

        def on_receiver_obj(obj: "AbstractObject") -> None:
            nonlocal installed_call
            if isinstance(obj, InstanceObject):
                if not solver.processor.handle_dunder_read(
                    solver, scope, context, obj, attr(method_name), method_var
                ):
                    raw_field = self.state.raw_field(scope, context, obj, attr(method_name))
                    self.state._add_var_points_flow(raw_field, method_ctx)
                if not installed_call:
                    installed_call = True
                    solver.add_constraint(
                        scope,
                        context,
                        CallConstraint(
                            callee=method_var,
                            args=call_args,
                            kwargs=(),
                            target=call.target if forward_result else None,
                            call_site=call.call_site,
                        ),
                    )
            elif isinstance(obj, ClassObject):
                dispatch_meta_variants(obj)
                self.state.dependencies.subscribe(
                    (
                        "builtin-user-meta-protocol",
                        scope,
                        context,
                        call,
                        receiver,
                        method_name,
                        obj,
                    ),
                    (("class-variants", obj),),
                    lambda c=obj: dispatch_meta_variants(c),
                    run_initial=False,
                )

        self.state.on_each_object(
            (
                "builtin-user-protocol",
                scope,
                context,
                call,
                receiver,
                method_name,
                call_args,
                forward_result,
            ),
            receiver_ctx,
            on_receiver_obj,
            immediate=True,
        )

    def _emit_user_format_hooks(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        receiver: "Variable",
        *,
        include_format: bool,
        spec_var: Optional["Variable"] = None,
        forward_result: bool = False,
    ) -> None:
        """Emit ``__format__``/``__str__``/``__repr__`` side-effect calls on ``receiver``."""
        if include_format:
            if spec_var is None:
                spec_var = self._make_temp_var("fmt_spec", call)
                spec_ctx = self.state.get_variable(scope, context, spec_var)
                empty_str = ConstantObject(
                    context, AllocSite(stmt=call.stmt, kind=AllocKind.CONSTANT), ""
                )
                self.state._worklist.add(
                    (
                        scope,
                        NormalNode(spec_ctx),
                        PointsToSet.singleton(empty_str, arena=self.state.arena),
                    )
                )
            self._install_user_special_method_call(
                scope,
                context,
                call,
                receiver,
                "__format__",
                call_args=(spec_var,),
                forward_result=forward_result,
            )
        for name in ("__str__", "__repr__"):
            self._install_user_special_method_call(
                scope, context, call, receiver, name, forward_result=forward_result
            )

    def _user_truth_method(self, instance: InstanceObject) -> Optional[str]:
        """Resolve Python's ``__bool__``-before-``__len__`` truth protocol."""
        for variant in self.state.class_variants(instance.class_obj):
            for type_ref in variant.mro:
                if type_ref.kind is TypeRefKind.USER and isinstance(type_ref.target, ClassObject):
                    ir = type_ref.target.ir
                    if hasattr(ir, "subscopes"):
                        methods = {
                            sub.name
                            for sub in ir.subscopes
                            if getattr(getattr(sub, "lexical", None), "kind", None) == "function"
                        }
                    else:
                        methods = set()
                    if "__bool__" in methods:
                        return "__bool__"
                    if "__len__" in methods:
                        return "__len__"
                elif type_ref.kind is TypeRefKind.BUILTIN and type_ref.name in {
                    "list",
                    "dict",
                    "set",
                    "tuple",
                    "str",
                }:
                    return "__len__"
        return None

    def _install_user_truth_protocol(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        receiver: "Variable",
    ) -> None:
        """Invoke only the special method Python selects for each user type."""
        solver = self._solver
        if solver is None:
            return

        method_vars: Dict[str, Variable] = {}
        seen_pairs: Set[Tuple[InstanceObject, str]] = set()
        seen_meta_classes: Set[ClassObject] = set()
        dispatched_meta: Set[Tuple[ClassObject, ClassObject, str]] = set()

        def emit() -> None:
            receiver_ctx = self.state.get_variable(scope, context, receiver)
            for obj in self.state.get_points_to(receiver_ctx):
                if isinstance(obj, ClassObject):
                    if obj not in seen_meta_classes:
                        seen_meta_classes.add(obj)
                        self.state.dependencies.subscribe(
                            ("builtin-user-meta-truth", scope, context, call, receiver, obj),
                            (("class-variants", obj),),
                            emit,
                            run_initial=False,
                        )
                    for variant in self.state.class_variants(obj):
                        meta_ref = variant.metaclass
                        if meta_ref.kind is not TypeRefKind.USER or not isinstance(
                            meta_ref.target, ClassObject
                        ):
                            continue
                        meta_cls = meta_ref.target
                        mro_classes = [
                            ref.target
                            for ref in self.state.types.mro(self.state.types.ref(meta_cls))
                            if ref.kind is TypeRefKind.USER and isinstance(ref.target, ClassObject)
                        ]
                        meta_method = None
                        for candidate_name in ("__bool__", "__len__"):
                            if any(
                                candidate_name in mc.ir.get_definitely_declared_names()
                                for mc in mro_classes
                            ):
                                meta_method = candidate_name
                                break
                        if meta_method is None:
                            continue
                        m_key = (obj, meta_cls, meta_method)
                        if m_key in dispatched_meta:
                            continue
                        dispatched_meta.add(m_key)
                        tok = stable_token((scope, context, call, obj, meta_cls, meta_method))
                        cls_holder = self._make_temp_var(f"meta_truth_cls_{tok}", call)
                        cls_holder_ctx = self.state.get_variable(scope, context, cls_holder)
                        solver.handle_new_points_to(
                            cls_holder_ctx,
                            scope,
                            PointsToSet.singleton(obj, arena=self.state.arena),
                        )
                        meta_fn = self._make_temp_var(
                            f"optional_callee@meta_truth_{meta_method}_{tok}", call
                        )
                        meta_fn_ctx = self.state.get_variable(scope, context, meta_fn)
                        if not solver.processor.handle_field_read(
                            solver, scope, context, meta_cls, attr(meta_method), meta_fn
                        ):
                            meta_field = self.state.raw_field(
                                meta_cls.container_scope,
                                meta_cls.container_scope.context,
                                meta_cls,
                                attr(meta_method),
                            )
                            self.state._add_var_points_flow(meta_field, meta_fn_ctx)
                        solver.add_constraint(
                            scope,
                            context,
                            CallConstraint(
                                callee=meta_fn,
                                args=(cls_holder,),
                                kwargs=(),
                                target=None,
                                call_site=call.call_site,
                            ),
                        )
                    continue
                if not isinstance(obj, InstanceObject):
                    continue
                method_name = self._user_truth_method(obj)
                if method_name is None:
                    continue
                pair = (obj, method_name)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                method_var = method_vars.get(method_name)
                if method_var is None:
                    method_var = self._make_temp_var(f"optional_callee@truth_{method_name}", call)
                    method_vars[method_name] = method_var
                    solver.add_constraint(
                        scope,
                        context,
                        CallConstraint(
                            callee=method_var,
                            args=(),
                            kwargs=(),
                            target=None,
                            call_site=call.call_site,
                        ),
                    )
                if not solver.processor.handle_dunder_read(
                    solver, scope, context, obj, attr(method_name), method_var
                ):
                    raw_field = self.state.raw_field(scope, context, obj, attr(method_name))
                    method_ctx = self.state.get_variable(scope, context, method_var)
                    self.state._add_var_points_flow(raw_field, method_ctx)

        self._defer_on_source(
            ("builtin-truth-protocol", scope, context, call),
            scope,
            context,
            receiver,
            emit,
        )

    def _mark_opaque_truth_protocol_incomplete(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint", method: str
    ) -> None:
        """Do not claim completeness for opaque native truth/length methods."""
        if self._solver is None or not call.args:
            return

        def mark_if_opaque() -> None:
            receiver = self.state.get_variable(scope, context, call.args[0])
            if any(isinstance(obj, NativeObject) for obj in self.state.get_points_to(receiver)):
                self._solver.mark_semantic_incomplete(
                    scopes=(scope,),
                    kind="native_truth_protocol",
                    message=f"native __{method}__ behavior is not modeled exhaustively",
                )

        self._defer_on_source(
            ("native-truth-protocol", scope, context, call, method),
            scope,
            context,
            call.args[0],
            mark_if_opaque,
        )

    @staticmethod
    def _is_string_like(obj: "AbstractObject") -> bool:
        """Whether ``obj`` is a string literal or a modelled string value."""
        if isinstance(obj, ConstantObject):
            return isinstance(obj.value, (str, bytes))
        if isinstance(obj, BuiltinInstanceObject):
            return obj.builtin_type in {"str", "bytes"}
        return getattr(getattr(obj, "alloc_site", None), "kind", None) is AllocKind.STRING

    def _infer_container_type(self, receiver: "AbstractObject") -> Optional[str]:
        """Infer builtin container type name from receiver object."""
        if isinstance(receiver, BuiltinInstanceObject):
            if receiver.builtin_type in {"dict_keys", "dict_items"}:
                return "set"
            if receiver.builtin_type == "dict_values":
                return "dict_values"
            return receiver.builtin_type
        if isinstance(receiver, InstanceObject) and self.state is not None:
            return self.state.builtin_base_name(receiver.class_obj)
        if isinstance(receiver, ListObject):
            return "list"
        if isinstance(receiver, (DictObject, DictViewObject)):
            return "dict"
        if isinstance(receiver, TupleObject):
            return "tuple"
        if isinstance(receiver, SetObject):
            return "set"
        return None

    def _resolve_attr_names(
        self,
        scope: "Scope",
        context: "AbstractContext",
        name_var: "Variable",
    ) -> Tuple[Set[str], bool]:
        """Resolve constant attribute names from name_var points-to set."""
        ctx_name = self.state.get_variable(scope, context, name_var)
        name_pts = self.state.get_points_to(ctx_name)
        const_names: Set[str] = set()
        has_non_const = False
        for obj in name_pts:
            if isinstance(obj, ConstantObject) and isinstance(obj.value, str):
                const_names.add(obj.value)
            else:
                has_non_const = True
        if len(name_pts) == 0:
            has_non_const = True
        return const_names, has_non_const

    def _collect_known_attr_names(
        self,
        scope: "Scope",
        context: "AbstractContext",
        base_var: "Variable",
    ) -> Set[str]:
        """Collect known attribute names for objects in base_var points-to set."""
        ctx_base = self.state.get_variable(scope, context, base_var)
        base_pts = self.state.get_points_to(ctx_base)
        names: Set[str] = set()
        if not base_pts:
            return names
        for obj, field in self.state._field_accesses.keys():
            if obj in base_pts and field.kind == FieldKind.ATTRIBUTE and field.name:
                names.add(field.name)
        return names

    def _apply_flow_spec(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        spec: BuiltinFlowSpec,
        method_obj: Optional["BuiltinMethodObject"] = None,
    ) -> List["Constraint"]:
        """Execute a declarative ``BuiltinFlowSpec`` summary."""
        if spec.opaque_truth_method is not None and call.args:
            self._mark_opaque_truth_protocol_incomplete(
                scope, context, call, spec.opaque_truth_method
            )

        for hook in spec.hooks:
            if hook.arg_index is not None:
                if len(call.args) <= hook.arg_index or len(call.args) < hook.min_args:
                    continue
                receivers = (call.args[hook.arg_index],)
            elif hook.arg_slice_start is not None:
                if len(call.args) < hook.min_args or len(call.args) <= hook.arg_slice_start:
                    continue
                receivers = call.args[hook.arg_slice_start :]
            elif hook.kw_name is not None:
                kw_val = next((v for k, v in call.kwargs if k == hook.kw_name), None)
                if kw_val is None:
                    continue
                receivers = (kw_val,)
            else:
                continue

            if hook.extra_args_from == "rest":
                extra_args = call.args[1:]
            elif hook.extra_args_from == "arg0":
                extra_args = (call.args[0],) if call.args else ()
            else:
                extra_args = ()

            for recv_var in receivers:
                if hook.truth_protocol:
                    self._install_user_truth_protocol(scope, context, call, recv_var)
                for dunder in hook.methods:
                    self._install_user_special_method_call(
                        scope,
                        context,
                        call,
                        recv_var,
                        dunder,
                        call_args=extra_args,
                        forward_result=hook.forward_result,
                    )

        if spec.delegate_spec is not None:
            return self._apply_flow_spec(
                scope,
                context,
                call,
                FUNCTION_FLOW_SPECS[spec.delegate_spec],
                method_obj=method_obj,
            )

        if spec.return_const_none:
            if call.target:
                none_ctx = self.state.get_variable(scope, context, call.target)
                none_obj = ConstantObject(context, AllocSite(call.stmt, AllocKind.CONSTANT), None)
                self.state._worklist.add(
                    (
                        scope,
                        NormalNode(none_ctx),
                        PointsToSet.singleton(none_obj, arena=self.state.arena),
                    )
                )
            if (
                spec.demote_list_receiver
                and method_obj is not None
                and self._infer_container_type(method_obj.receiver) == "list"
                and method_obj.receiver_var is not None
            ):
                return self._demote_positional_list(scope, context, call, method_obj.receiver_var)
            return []

        if spec.generic_name is not None:
            return self._handle_generic_builtin(scope, context, call, spec.generic_name)

        if spec.alloc_kind is not None and call.target:
            return [
                AllocConstraint(
                    target=call.target,
                    alloc_site=AllocSite(stmt=call.stmt, kind=spec.alloc_kind),
                )
            ]
        return []

    def _make_function_spec_handler(self, spec: BuiltinFlowSpec):
        return lambda scope, context, call: self._apply_flow_spec(scope, context, call, spec)

    def _make_method_spec_handler(self, spec: BuiltinFlowSpec):
        return lambda scope, context, call, method_obj: self._apply_flow_spec(
            scope, context, call, spec, method_obj=method_obj
        )

    def _handle_len_method(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model dunder/search methods returning an integer."""
        return self._apply_flow_spec(
            scope, context, call, METHOD_FLOW_SPECS["__len__"], method_obj=method_obj
        )

    def _handle_bool_method(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model dunder/predicate methods returning a boolean."""
        return self._apply_flow_spec(
            scope, context, call, METHOD_FLOW_SPECS["__bool__"], method_obj=method_obj
        )

    def _handle_generic_method(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle generic builtin method."""
        return self._apply_flow_spec(
            scope, context, call, GENERIC_OBJECT_METHOD_SPEC, method_obj=method_obj
        )

    def _init_method_handlers(self) -> Dict[str, callable]:
        """Initialize method handler dispatch table."""
        handlers = {
            name: self._make_method_spec_handler(spec) for name, spec in METHOD_FLOW_SPECS.items()
        }
        handlers.update(
            {
                # List methods
                "append": self._handle_list_append,
                "extend": self._handle_list_extend,
                "insert": self._handle_list_insert,
                "__getitem__": self._handle_container_getitem,
                "__setitem__": self._handle_container_setitem,
                "__delitem__": self._handle_container_delitem,
                "__iter__": self._handle_container_iter,
                "__add__": self._handle_container_binop,
                "__mul__": self._handle_container_binop,
                "__rmul__": self._handle_container_binop,
                "__sub__": self._handle_container_binop,
                "__truediv__": self._handle_container_binop,
                "__floordiv__": self._handle_container_binop,
                "__mod__": self._handle_container_binop,
                "__pow__": self._handle_container_binop,
                "__and__": self._handle_container_binop,
                "__or__": self._handle_container_binop,
                "__ror__": self._handle_container_binop,
                "__xor__": self._handle_container_binop,
                "__lshift__": self._handle_container_binop,
                "__rshift__": self._handle_container_binop,
                "__iadd__": self._handle_container_inplace_binop,
                "__imul__": self._handle_container_inplace_binop,
                "__iand__": self._handle_container_inplace_binop,
                "__isub__": self._handle_container_inplace_binop,
                "__ixor__": self._handle_container_inplace_binop,
                "__ior__": self._handle_container_inplace_binop,
                "__neg__": self._handle_container_binop,
                "__pos__": self._handle_container_binop,
                "__abs__": self._handle_container_binop,
                "__invert__": self._handle_container_binop,
                "copy": self._handle_container_binop,
                "union": self._handle_container_binop,
                "intersection": self._handle_container_binop,
                "difference": self._handle_container_binop,
                "symmetric_difference": self._handle_container_binop,
                "pop": self._handle_container_pop,
                "send": self._handle_generator_send,
                "throw": self._handle_generator_throw,
                "sort": self._handle_list_sort,
                "fromkeys": self._handle_dict_fromkeys,
                "asend": self._handle_async_generator_send,
                "aclose": self._handle_async_generator_close,
                "athrow": self._handle_async_generator_next,
                "__subclasses__": self._handle_class_subclasses,
                "__class_getitem__": self._handle_class_getitem,
                "_make": self._handle_namedtuple_make,
                "_asdict": self._handle_namedtuple_fields_method,
                "_replace": self._handle_namedtuple_fields_method,
                "__replace__": self._handle_namedtuple_fields_method,
                # Dict methods
                "get": self._handle_dict_get,
                "setdefault": self._handle_dict_setdefault,
                "popitem": self._handle_dict_popitem,
                "update": self._handle_container_update,
                "keys": self._handle_dict_keys,
                "values": self._handle_dict_values,
                "items": self._handle_dict_items,
                # Set methods
                "add": self._handle_set_add,
                "discard": self._handle_set_discard,
                "remove": self._handle_set_remove,
                "intersection_update": self._handle_container_inplace_binop,
                "difference_update": self._handle_container_inplace_binop,
                "symmetric_difference_update": self._handle_container_inplace_binop,
                "issubset": self._handle_set_predicate,
                "issuperset": self._handle_set_predicate,
                "isdisjoint": self._handle_set_predicate,
                # Context manager & iterator/object protocol methods
                "__enter__": self._handle_enter_method,
                "__next__": self._handle_generator_next,
                "__aiter__": self._handle_async_generator_iter,
                "__anext__": self._handle_async_generator_next,
                "__getattribute__": self._handle_object_getattribute,
                "__setattr__": self._handle_object_setattr,
                "__delattr__": self._handle_object_delattr,
                "__call__": self._handle_type_call,
                "__contains__": self._handle_container_contains,
                # String methods
                "upper": self._handle_string_result,
                "lower": self._handle_string_result,
                "strip": self._handle_string_result,
                "lstrip": self._handle_string_result,
                "rstrip": self._handle_string_result,
                "casefold": self._handle_string_result,
                "capitalize": self._handle_string_result,
                "title": self._handle_string_result,
                "swapcase": self._handle_string_result,
                "join": self._handle_string_join,
                "replace": self._handle_string_result,
                "translate": self._handle_string_result,
                "removeprefix": self._handle_string_result,
                "removesuffix": self._handle_string_result,
                "format": self._handle_string_result,
                "format_map": self._handle_string_result,
                "zfill": self._handle_string_result,
                "center": self._handle_string_result,
                "ljust": self._handle_string_result,
                "rjust": self._handle_string_result,
                "expandtabs": self._handle_string_result,
                "encode": self._handle_binary_result,
                "fromhex": self._handle_binary_result,
                "tobytes": self._handle_binary_result,
                "hex": self._handle_string_result,
                "decode": self._handle_string_result,
                "__str__": self._handle_string_result,
                "__repr__": self._handle_string_result,
                "split": self._handle_string_split,
                "subgroup": self._handle_exception_group_subgroup,
                "derive": self._handle_exception_group_subgroup,
                "__get__": self._handle_slot_descriptor_get,
                "__set__": self._handle_slot_descriptor_set,
                "__delete__": self._handle_slot_descriptor_delete,
                "rsplit": self._handle_string_split,
                "splitlines": self._handle_string_split,
                "partition": self._handle_string_split,
                "rpartition": self._handle_string_split,
                "index": self._handle_sequence_search,
                "count": self._handle_sequence_search,
                # Memoryview buffer methods
                "tolist": self._handle_memoryview_tolist,
                "toreadonly": self._handle_memoryview_view,
                "cast": self._handle_memoryview_view,
            }
        )
        return handlers

    def _init_function_handlers(self) -> Dict[str, callable]:
        """Initialize function handler dispatch table."""
        handlers = {
            name: self._make_function_spec_handler(spec)
            for name, spec in FUNCTION_FLOW_SPECS.items()
        }
        handlers.update(
            {
                # Container constructors
                "list": self._handle_list_constructor,
                "dict": self._handle_dict_constructor,
                "tuple": self._handle_tuple_constructor,
                "set": self._handle_set_constructor,
                "frozenset": self._handle_frozenset_constructor,
                # Iterator functions
                "iter": self._handle_iter,
                "next": self._handle_next,
                "aiter": self._handle_aiter,
                "anext": self._handle_anext,
                "enumerate": self._handle_enumerate,
                "zip": self._handle_zip,
                "map": self._handle_map,
                "filter": self._handle_filter,
                "reversed": self._handle_reversed,
                "sorted": self._handle_sorted,
                "range": self._handle_range,
                "slice": self._handle_slice,
                # Type/object/protocol functions
                "isinstance": self._handle_isinstance,
                "issubclass": self._handle_issubclass,
                "type": self._handle_type,
                "object": self._handle_object,
                "open": self._handle_open,
                # Side-effect / iterable / special scalar functions
                "print": self._handle_print,
                "sum": self._handle_sum,
                "min": self._handle_min_max,
                "max": self._handle_min_max,
                "bytes": self._handle_bytes,
                "format": self._handle_format,
                "divmod": self._handle_divmod,
                "bytearray": self._handle_bytearray,
                "memoryview": self._handle_memoryview,
                "all": self._handle_all_any,
                "any": self._handle_all_any,
                # Introspection/dynamic attribute functions
                "getattr": self._handle_getattr,
                "setattr": self._handle_setattr,
                "hasattr": self._handle_hasattr,
                "delattr": self._handle_delattr,
                "vars": self._handle_vars,
                "dir": self._handle_dir,
                "_namedtuple_init": self._handle_namedtuple_init,
                "_namedtuple_fields": self._handle_namedtuple_fields,
                "_match_class_attr": self._handle_match_class_attr,
                "globals": self._handle_globals,
                "locals": self._handle_locals,
                # Object-oriented functions
                "super": self._handle_super,
                "ExceptionGroup": self._handle_exception_group_constructor,
                "BaseExceptionGroup": self._handle_exception_group_constructor,
            }
        )
        for exception_name in EXCEPTION_BUILTINS:
            handlers.setdefault(exception_name, self._handle_exception_constructor)
        return handlers

    def is_precise_builtin(self, builtin_obj: "AbstractObject") -> bool:
        """Return whether a dedicated handler exists for ``builtin_obj``."""
        if isinstance(builtin_obj, BuiltinClassObject):
            return builtin_obj.builtin_name in self._function_handlers
        if isinstance(builtin_obj, BuiltinFunctionObject):
            return builtin_obj.function_name in self._function_handlers
        if isinstance(builtin_obj, BuiltinMethodObject):
            return builtin_obj.method_name in self._method_handlers
        return False

    def handle_builtin_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        builtin_obj: "AbstractObject",
    ) -> List["Constraint"]:
        """Handle a call to a builtin function or method.

        Returns constraints to be added to the solver for lazy processing.

        Args:
            scope: Current scope
            context: Current context
            call: Call constraint
            builtin_obj: Builtin object being called

        Returns:
            List of constraints to process
        """
        constraints = []

        # Dispatch based on builtin object type
        if isinstance(builtin_obj, BuiltinClassObject):
            # Calling a builtin class as constructor
            handler = self._function_handlers.get(builtin_obj.builtin_name)
            if handler:
                constraints = handler(scope, context, call)
            else:
                # Generic constructor
                constraints = self._handle_generic_constructor(
                    scope, context, call, builtin_obj.builtin_name
                )

        elif isinstance(builtin_obj, BuiltinFunctionObject):
            # Calling a builtin function
            handler = self._function_handlers.get(builtin_obj.function_name)
            if handler:
                constraints = handler(scope, context, call)
            else:
                # Generic builtin function
                constraints = self._handle_generic_builtin(
                    scope, context, call, builtin_obj.function_name
                )

        elif isinstance(builtin_obj, BuiltinMethodObject):
            # Calling a builtin method
            recv = getattr(builtin_obj, "receiver", None)
            if isinstance(recv, (BuiltinFunctionObject, BuiltinClassObject)):
                recv_type_name = getattr(recv, "function_name", None) or getattr(
                    recv, "builtin_name", None
                )
                if (
                    builtin_obj.method_name == "__getitem__"
                    and len(call.args) == 1
                    and not (call.starred and call.starred[0])
                ):
                    return self._handle_class_getitem(scope, context, call, builtin_obj)
                if (
                    recv_type_name in self.state.BUILTIN_METHOD_BASES
                    and builtin_obj.method_name
                    not in {
                        "__new__",
                        "__init__",
                        "__class_getitem__",
                        "__subclasses__",
                        "fromkeys",
                        "fromhex",
                    }
                    and not (
                        builtin_obj.method_name in {"__or__", "__ror__"} and len(call.args) == 1
                    )
                    and len(call.args) >= 1
                    and not (call.starred and call.starred[0])
                ):
                    rebound_receiver = BuiltinInstanceObject(
                        context=builtin_obj.context,
                        alloc_site=builtin_obj.alloc_site,
                        builtin_type=recv_type_name,
                    )
                    builtin_obj = BuiltinMethodObject(
                        context=builtin_obj.context,
                        alloc_site=builtin_obj.alloc_site,
                        method_name=builtin_obj.method_name,
                        receiver=rebound_receiver,
                        receiver_var=call.args[0],
                    )
                    call = CallConstraint(
                        callee=call.callee,
                        args=call.args[1:],
                        kwargs=call.kwargs,
                        target=call.target,
                        call_site=call.call_site,
                        starred=call.starred[1:] if call.starred else (),
                    )
            if (
                isinstance(builtin_obj.receiver, BuiltinInstanceObject)
                and builtin_obj.receiver.builtin_type == "file"
                and builtin_obj.method_name in {"read", "readline", "readlines", "__next__"}
            ):
                return self._handle_file_read(scope, context, call, builtin_obj)
            handler = self._method_handlers.get(builtin_obj.method_name)
            if handler:
                # Pass both the receiver object and the method object (which has receiver_var)
                constraints = handler(scope, context, call, builtin_obj)
            else:
                # Generic method
                constraints = self._handle_generic_method(scope, context, call, builtin_obj)

        return constraints


class BuiltinSummaryManager:
    """Backward-compatible wrapper around BuiltinAPIHandler.

    This maintains the old interface while delegating to the new handler.
    """

    def __init__(self, config: "Config"):
        """Initialize builtin summary manager.

        Args:
            config: Analysis configuration
        """
        self.config = config
        self._handler: Optional[BuiltinAPIHandler] = None

    def set_state(self, state: "PointerAnalysisState", solver=None):
        """Set the analysis state (called by solver)."""
        self._handler = BuiltinAPIHandler(state, self.config)
        if solver is not None:
            self._handler.bind_solver(solver)

    def get_handler(self) -> Optional[BuiltinAPIHandler]:
        """Get the builtin API handler."""
        return self._handler

    def has_summary(self, function_name: str) -> bool:
        """Check if function has a summary."""
        if not self._handler:
            return False
        return (
            function_name in self._handler._function_handlers
            or function_name in BuiltinAPIHandler.CONTAINER_TYPES
            or function_name in BuiltinAPIHandler.ITERATOR_BUILTINS
            or function_name in BuiltinAPIHandler.TYPE_BUILTINS
        )
