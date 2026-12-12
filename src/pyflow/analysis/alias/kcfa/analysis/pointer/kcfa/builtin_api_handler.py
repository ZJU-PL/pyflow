"""Builtin function and method handling for pointer analysis.

This module provides handlers for Python builtin functions and methods that
model their pointer effects using PFG edges and lazy constraints.

Design:
- Builtin classes/functions/methods are represented as specialized objects
- Operations use PFG edges for direct dataflows
- Lazy constraints are added when new objects might be created later
"""

import ast
import re
from typing import List, Optional, Dict, Set, Tuple, TYPE_CHECKING
import logging

from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.constraints import (
    AllocConstraint,
    CallConstraint,
    CopyConstraint,
    AttrReadConstraint,
    AttrWriteConstraint,
    AttrDeleteConstraint,
    LoadConstraint,
    LoadSubscrConstraint,
    StoreConstraint,
    StoreSubscrConstraint,
    ContainerPreciseConstraint,
    SuperResolveConstraint,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.heap_model import (
    Field,
    FieldKind,
    attr,
    dict_keys,
    elem,
    elem_only,
    is_dunder_name,
    key,
    unknown,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.variable import (
    Variable,
    VariableKind,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.builtin_types import (
    BUILTIN_EXCEPTION_NAMES,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
    AllocKind,
    AllocSite,
    BuiltinClassObject,
    BuiltinFunctionObject,
    BuiltinInstanceObject,
    BuiltinMethodObject,
    ClassObject,
    ConstantObject,
    DictViewObject,
    FunctionObject,
    GeneratorObject,
    InstanceObject,
    ListObject,
    DictObject,
    MethodObject,
    SetObject,
    TupleObject,
    ModuleObject,
    NativeObject,
    ObjectFactory,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.type_ref import TypeRefKind
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.stable_key import stable_token
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.pointer_flow_graph import (
    NormalNode,
)
from pyflow.analysis.alias.kcfa.ir.ir_statements import (
    Goto,
    IRAssign,
    IRCall,
    JumpIfFalse,
    Label,
)
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.points_to_set import PointsToSet
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.variable import (
    Variable,
    VariableKind,
)

if TYPE_CHECKING:
    from .constraints import Constraint, CallConstraint, LoadConstraint, StoreConstraint
    from .variable import Variable, FieldAccess
    from .context import AbstractContext, Ctx, Scope
    from .config import Config
    from .state import PointerAnalysisState
    from .solver import PointerSolver
    from .object import (
        AbstractObject,
        BuiltinInstanceObject,
        BuiltinMethodObject,
        BuiltinClassObject,
        BuiltinFunctionObject,
    )

logger = logging.getLogger(__name__)

__all__ = ["BuiltinAPIHandler", "BuiltinSummaryManager"]


#: Builtin exception classes: their construction has no capability effect and
#: needs no dedicated per-class handler.
EXCEPTION_BUILTINS = BUILTIN_EXCEPTION_NAMES


class BuiltinAPIHandler:
    """Handler for builtin function and method operations.

    Uses PFG edges for direct dataflows and constraints for lazy processing.
    """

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
        self._exception_group_alloc_sites: Dict[int, IRCall] = {}
        self._synthetic_alloc_sites: Dict[tuple, IRStatement] = {}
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

        method_var = self._make_temp_var(f"optional_callee@protocol_{method_name}", call)
        seen_instances: Set[InstanceObject] = set()
        installed_call = False

        def emit() -> None:
            nonlocal installed_call
            receiver_ctx = self.state.get_variable(scope, context, receiver)
            for obj in self.state.get_points_to(receiver_ctx):
                if not isinstance(obj, InstanceObject) or obj in seen_instances:
                    continue
                seen_instances.add(obj)
                if not solver.processor.handle_dunder_read(
                    solver, scope, context, obj, attr(method_name), method_var
                ):
                    raw_field = self.state.raw_field(scope, context, obj, attr(method_name))
                    method_ctx = self.state.get_variable(scope, context, method_var)
                    self.state._add_var_points_flow(raw_field, method_ctx)
            if seen_instances and not installed_call:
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

        self._defer_on_source(
            ("builtin-user-protocol", scope, context, call, receiver, method_name),
            scope,
            context,
            receiver,
            emit,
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
                scope, context, call, receiver, "__format__", call_args=(spec_var,)
            )
        self._install_user_special_method_call(scope, context, call, receiver, "__str__")
        self._install_user_special_method_call(scope, context, call, receiver, "__repr__")

    def _user_truth_method(self, instance: InstanceObject) -> Optional[str]:
        """Resolve Python's ``__bool__``-before-``__len__`` truth protocol."""
        for variant in self.state.class_variants(instance.class_obj):
            for type_ref in variant.mro:
                if type_ref.kind is TypeRefKind.USER and isinstance(type_ref.target, ClassObject):
                    class_body = type_ref.target.ir.get_ast().body
                    methods = {
                        stmt.name
                        for stmt in class_body
                        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                    }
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

        def emit() -> None:
            receiver_ctx = self.state.get_variable(scope, context, receiver)
            for obj in self.state.get_points_to(receiver_ctx):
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

    def _init_method_handlers(self) -> Dict[str, callable]:
        """Initialize method handler dispatch table."""
        return {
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
            "__sub__": self._handle_container_binop,
            "__truediv__": self._handle_container_binop,
            "__floordiv__": self._handle_container_binop,
            "__mod__": self._handle_container_binop,
            "__pow__": self._handle_container_binop,
            "__and__": self._handle_container_binop,
            "__or__": self._handle_container_binop,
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
            "throw": self._handle_generic_method,
            "sort": self._handle_list_sort,
            "reverse": self._handle_no_effect_method,
            "clear": self._handle_no_effect_method,
            "fromkeys": self._handle_dict_fromkeys,
            "asend": self._handle_async_generator_send,
            "aclose": self._handle_async_generator_close,
            "athrow": self._handle_async_generator_next,
            "__subclasses__": self._handle_class_subclasses,
            "__class_getitem__": self._handle_class_getitem,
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
            "update": self._handle_container_update,
            "intersection_update": self._handle_container_inplace_binop,
            "difference_update": self._handle_container_inplace_binop,
            "symmetric_difference_update": self._handle_container_inplace_binop,
            # File methods
            "read": self._handle_generic_method,
            "readline": self._handle_generic_method,
            "readlines": self._handle_generic_method,
            "write": self._handle_generic_method,
            "writelines": self._handle_generic_method,
            "close": self._handle_generic_method,
            "flush": self._handle_generic_method,
            "seek": self._handle_generic_method,
            "tell": self._handle_generic_method,
            "truncate": self._handle_generic_method,
            "isatty": self._handle_generic_method,
            "fileno": self._handle_generic_method,
            "readable": self._handle_generic_method,
            "writable": self._handle_generic_method,
            "seekable": self._handle_generic_method,
            "reconfigure": self._handle_no_effect_method,
            "detach": self._handle_generic_method,
            "__enter__": self._handle_enter_method,
            "__exit__": self._handle_generic_method,
            "__next__": self._handle_generator_next,
            "__aiter__": self._handle_async_generator_iter,
            "__anext__": self._handle_async_generator_next,
            "__new__": self._handle_generic_method,
            "__init__": self._handle_generic_method,
            "__init_subclass__": self._handle_generic_method,
            "__getattribute__": self._handle_object_getattribute,
            "__setattr__": self._handle_object_setattr,
            "__delattr__": self._handle_object_delattr,
            "__call__": self._handle_type_call,
            "__len__": self._handle_len_method,
            "__bool__": self._handle_bool_method,
            "__contains__": self._handle_bool_method,
            "__index__": self._handle_len_method,
            "__hash__": self._handle_len_method,
            "__int__": self._handle_len_method,
            "__float__": self._handle_float_method,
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
            "removeprefix": self._handle_string_result,
            "removesuffix": self._handle_string_result,
            "format": self._handle_string_result,
            "format_map": self._handle_string_result,
            "zfill": self._handle_string_result,
            "center": self._handle_string_result,
            "ljust": self._handle_string_result,
            "rjust": self._handle_string_result,
            "expandtabs": self._handle_string_result,
            "encode": self._handle_string_result,
            "hex": self._handle_string_result,
            "decode": self._handle_string_result,
            "__str__": self._handle_string_result,
            "__repr__": self._handle_string_result,
            "split": self._handle_string_split,
            "rsplit": self._handle_string_split,
            "splitlines": self._handle_string_split,
            "partition": self._handle_string_split,
            "rpartition": self._handle_string_split,
            "startswith": self._handle_bool_method,
            "endswith": self._handle_bool_method,
            "isdigit": self._handle_bool_method,
            "isalpha": self._handle_bool_method,
            "isalnum": self._handle_bool_method,
            "isspace": self._handle_bool_method,
            "isidentifier": self._handle_bool_method,
            "islower": self._handle_bool_method,
            "isupper": self._handle_bool_method,
            "isnumeric": self._handle_bool_method,
            "isdecimal": self._handle_bool_method,
            "find": self._handle_len_method,
            "rfind": self._handle_len_method,
            "index": self._handle_len_method,
            "rindex": self._handle_len_method,
            "count": self._handle_len_method,
            # Memoryview buffer methods
            "tolist": self._handle_memoryview_tolist,
            "tobytes": self._handle_generic_method,
            "toreadonly": self._handle_memoryview_view,
            "cast": self._handle_memoryview_view,
            "release": self._handle_no_effect_method,
        }

    def _init_function_handlers(self) -> Dict[str, callable]:
        """Initialize function handler dispatch table."""
        handlers = {
            # Container constructors
            "list": self._handle_list_constructor,
            "dict": self._handle_dict_constructor,
            "tuple": self._handle_tuple_constructor,
            "set": self._handle_set_constructor,
            "frozenset": self._handle_set_constructor,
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
            # Type/scalar functions
            "len": self._handle_len,
            "isinstance": self._handle_isinstance,
            "issubclass": self._handle_issubclass,
            "type": self._handle_type,
            "object": self._handle_object,
            "open": self._handle_open,
            "bool": self._handle_bool,
            "int": self._handle_int,
            "float": self._handle_float,
            "str": self._handle_str,
            "callable": self._handle_callable,
            # Side-effect-only functions whose result carries no capability
            "print": self._handle_print,
            "input": self._handle_input,
            "exit": self._handle_generic_precise,
            "quit": self._handle_generic_precise,
            # Scalar helpers whose results never carry a capability
            "sum": self._handle_sum,
            "min": self._handle_min_max,
            "max": self._handle_min_max,
            "bytes": self._handle_bytes,
            "round": self._handle_round,
            "abs": self._handle_abs,
            "repr": self._handle_repr,
            "hash": self._handle_hash,
            "id": self._handle_generic_precise,
            "chr": self._handle_generic_precise,
            "ord": self._handle_generic_precise,
            "hex": self._handle_generic_precise,
            "oct": self._handle_generic_precise,
            "bin": self._handle_generic_precise,
            "format": self._handle_format,
            "divmod": self._handle_divmod,
            "pow": self._handle_pow,
            "ascii": self._handle_repr,
            "complex": self._handle_complex,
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
            handler = self._method_handlers.get(builtin_obj.method_name)
            if handler:
                # Pass both the receiver object and the method object (which has receiver_var)
                constraints = handler(scope, context, call, builtin_obj)
            else:
                # Generic method
                constraints = self._handle_generic_method(scope, context, call, builtin_obj)

        return constraints

    def _handle_class_subclasses(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``cls.__subclasses__()`` as a reactive list of direct subclasses."""
        if not call.target:
            return []
        base_cls = getattr(method_obj, "receiver", None)
        if not isinstance(base_cls, ClassObject):
            return [
                AllocConstraint(
                    target=call.target, alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.LIST)
                )
            ]
        solver = self._solver
        if solver is None:
            return [
                AllocConstraint(
                    target=call.target, alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.LIST)
                )
            ]

        target_ctx = self.state.get_variable(scope, context, call.target)
        list_obj = ListObject(context, AllocSite(stmt=call.stmt, kind=AllocKind.LIST))
        solver.handle_new_points_to(
            target_ctx, scope, PointsToSet.singleton(list_obj, arena=self.state.arena)
        )
        elem_var = self.state.get_field(scope, context, list_obj, elem())
        elem_only_var = self.state.get_field(scope, context, list_obj, elem_only())

        def sync() -> None:
            for candidate, variants in tuple(self.state._class_variants.items()):
                if candidate is base_cls:
                    continue
                if any(
                    ref.kind is TypeRefKind.USER and ref.target == base_cls
                    for variant in variants
                    for ref in variant.effective_bases
                ):
                    pts = PointsToSet.singleton(candidate, arena=self.state.arena)
                    solver.handle_new_points_to(elem_var, scope, pts)
                    solver.handle_new_points_to(elem_only_var, scope, pts)

        self.state.dependencies.subscribe(
            ("class-subclasses", scope, context, call, base_cls),
            (("class-variants-any",),),
            sync,
            run_initial=True,
        )
        return []

    def _handle_class_getitem(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model builtin/generic ``cls[item]`` subscription returning ``cls``."""
        if not call.target:
            return []
        if method_obj.receiver_var is not None:
            return [CopyConstraint(source=method_obj.receiver_var, target=call.target)]
        if method_obj.receiver is not None and self._solver is not None:
            target_ctx = self.state.get_variable(scope, context, call.target)
            self._solver.handle_new_points_to(
                target_ctx,
                scope,
                PointsToSet.singleton(method_obj.receiver, arena=self.state.arena),
            )
        return []

    # ===== Container Constructors =====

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
        self.state._sequence_copy_sources[seq_obj] = (scope, context, source_var, elem_var)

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
            if any(isinstance(obj, InstanceObject) for obj in points):
                install_key = ("iter-elem-dunder", scope, context, call, source_var, elem_var)
                if install_key in self._installed_iteration_helpers:
                    return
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

                def emit_iter_result() -> None:
                    iter_ctx = self.state.get_variable(scope, context, iter_obj)
                    iter_points = self.state.get_points_to(iter_ctx)
                    if not iter_points:
                        return
                    for field in (elem(), dict_keys()):
                        if field not in self._iteration_fields(iter_points):
                            continue
                        solver.add_constraint(
                            scope,
                            context,
                            LoadConstraint(base=iter_obj, field=field, target=elem_var),
                        )

                self._defer_on_source(
                    (f"{prefix}-iter-result", scope, context, call, iter_obj, elem_var),
                    scope,
                    context,
                    iter_obj,
                    emit_iter_result,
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

    # ===== List Methods =====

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
            constraints.append(
                LoadConstraint(
                    base=iterable_var,
                    field=elem(),
                    target=elem_var,
                )
            )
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

        if len(call.args) > 1 and method_obj.receiver_var:
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            item_var = call.args[1]  # Second arg is the item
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
            constraints.extend(self._demote_positional_list(call, method_obj.receiver_var))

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
        if call.target and method_obj.receiver_var:
            if len(call.args) > 0:
                index_var = call.args[0]
                constraints.append(
                    LoadSubscrConstraint(
                        target=call.target,
                        base=method_obj.receiver_var,
                        index=index_var,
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

    # ===== Container Methods =====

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
            # Add StoreSubscrConstraint
            constraints.append(
                StoreSubscrConstraint(
                    base=method_obj.receiver_var,
                    index=key_var,
                    source=value_var,
                )
            )

        return constraints

    def _demote_positional_list(
        self, call: "CallConstraint", list_var: "Variable"
    ) -> List["Constraint"]:
        """Mirror ``elem()`` into ``elem_only()`` after index-shifting list mutations."""
        elem_var = self._make_temp_var("list_demoted_elem", call)
        return [
            LoadConstraint(base=list_var, field=elem(), target=elem_var),
            StoreConstraint(base=list_var, field=elem_only(), source=elem_var),
        ]

    def _handle_container_delitem(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``del container[key]``: shift positional list reads when receiver is a list."""
        if (
            self._infer_container_type(method_obj.receiver) == "list"
            and method_obj.receiver_var is not None
        ):
            return self._demote_positional_list(call, method_obj.receiver_var)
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
            # Create iterator object
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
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
            for argument in call.args:
                elem_var = self._make_temp_var("inplace_list_elem", call)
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
        elif container_type == "dict" and call.args:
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
            if method_obj.method_name not in {"difference_update", "__isub__"}:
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
                        constraints.append(
                            LoadConstraint(base=argument, field=elem(), target=elem_var)
                        )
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
                if method_obj.method_name == "__mod__" and call.args:
                    arg_var = call.args[0]
                    self._emit_user_format_hooks(
                        scope, context, call, arg_var, include_format=False
                    )
                    elem_var = self._make_temp_var("str_mod_elem", call)
                    self._emit_user_format_hooks(
                        scope, context, call, elem_var, include_format=False
                    )
                    constraints = [LoadConstraint(base=arg_var, field=elem(), target=elem_var)]
                    if call.target:
                        constraints.append(
                            AllocConstraint(
                                target=call.target,
                                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.STRING),
                            )
                        )
                    return constraints
                if call.target:
                    recv_is_bytes = (
                        isinstance(method_obj.receiver, ConstantObject)
                        and isinstance(method_obj.receiver.value, bytes)
                    ) or (
                        isinstance(method_obj.receiver, BuiltinInstanceObject)
                        and method_obj.receiver.builtin_type == "bytes"
                    )
                    if recv_is_bytes:
                        target_var = self.state.get_variable(scope, context, call.target)
                        bytes_obj = BuiltinInstanceObject(
                            context=context,
                            alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT),
                            builtin_type="bytes",
                        )
                        self.state._worklist.add(
                            (
                                scope,
                                NormalNode(target_var),
                                PointsToSet.singleton(bytes_obj, arena=self.state.arena),
                            )
                        )
                        return []
                    return [
                        AllocConstraint(
                            target=call.target,
                            alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.STRING),
                        )
                    ]
                return []
        if kind is None or not call.target or not method_obj.receiver_var:
            return []

        constraints: List["Constraint"] = [
            AllocConstraint(target=call.target, alloc_site=AllocSite(stmt=call.stmt, kind=kind))
        ]
        sources = [(method_obj.receiver_var, "recv")]
        if method_obj.method_name not in {"difference", "__sub__", "intersection", "__and__"}:
            sources.extend((argument, f"arg{index}") for index, argument in enumerate(call.args))
        for source, label in sources:
            elem_var = self._make_temp_var(f"container_binop_elem_{label}", call)
            constraints.append(LoadConstraint(base=source, field=elem(), target=elem_var))
            constraints.append(StoreConstraint(base=call.target, field=elem(), source=elem_var))
            if container_type == "dict":
                keys_var = self._make_temp_var(f"container_binop_keys_{label}", call)
                constraints.append(LoadConstraint(base=source, field=dict_keys(), target=keys_var))
                constraints.append(
                    StoreConstraint(base=call.target, field=dict_keys(), source=keys_var)
                )
        return constraints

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
        if container_type == "list":
            self._mark_receiver_list_length_mutated(scope, context, method_obj.receiver_var, call)
            if len(call.args) > 0:
                constraints.extend(self._demote_positional_list(call, method_obj.receiver_var))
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

    # ===== Dict Methods =====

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

        if call.target and len(call.args) > 0 and method_obj.receiver_var:
            key_var = call.args[0]
            # Add LoadSubscrConstraint
            constraints.append(
                LoadSubscrConstraint(
                    target=call.target,
                    base=method_obj.receiver_var,
                    index=key_var,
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

    # ===== Set Methods =====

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
        """Handle set.update(iterable)."""
        constraints = []

        if len(call.args) > 0 and method_obj.receiver_var:
            iterable_var = call.args[0]
            elem_var = self._make_temp_var("set_update_elem", call)
            constraints.append(
                LoadConstraint(
                    base=iterable_var,
                    field=elem(),
                    target=elem_var,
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
        """Handle set.discard(x)."""
        # No-op for pointer analysis
        return []

    def _handle_set_remove(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``set.remove(x)`` and ``list.remove(x)``."""
        if (
            self._infer_container_type(method_obj.receiver) == "list"
            and method_obj.receiver_var is not None
        ):
            return self._demote_positional_list(call, method_obj.receiver_var)
        return []

    # ===== Iterator Functions =====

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
            # yields its returned values until ``sentinel`` is seen.
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
            elem_var = self._make_temp_var("iter_sentinel_elem", call)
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
            for obj in points:
                if not isinstance(obj, InstanceObject):
                    continue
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

    def _instance_iter_capabilities(self, obj: "InstanceObject") -> Tuple[bool, bool, bool]:
        """Return ``(has_iter, has_getitem, is_container_subclass)`` for ``obj``."""
        if self._infer_container_type(obj) is not None:
            return False, False, True
        cls = getattr(obj, "class_obj", None)
        if not isinstance(cls, ClassObject):
            return False, False, False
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
        return has_iter, has_getitem, False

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
        install_key = ("iter-getitem", scope, context, call)
        if install_key in self._installed_iteration_helpers:
            return
        self._installed_iteration_helpers.add(install_key)

        idx_site_stmt = self._synthetic_alloc_sites.get(("iter_getitem_idx", id(call)))
        if idx_site_stmt is None:
            idx_site_stmt = IRAssign(
                ast.Assign(
                    targets=[ast.Name(id="$iter_idx", ctx=ast.Store())],
                    value=ast.Constant(value=0),
                )
            )
            self._synthetic_alloc_sites[("iter_getitem_idx", id(call))] = idx_site_stmt

        idx_var = self._make_temp_var("iter_getitem_idx", call)
        idx_ctx = self.state.get_variable(scope, context, idx_var)
        idx_const = ConstantObject(
            alloc_ctx, AllocSite(stmt=idx_site_stmt, kind=AllocKind.CONSTANT), 0
        )
        solver.handle_new_points_to(
            idx_ctx, scope, PointsToSet.singleton(idx_const, arena=self.state.arena)
        )

        getitem_var = self._make_temp_var("iter_getitem_dunder", call)
        elem_out = self._make_temp_var("iter_getitem_elem", call)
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
                target=elem_out,
                call_site=call.call_site,
            ),
        )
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

        if call.target and len(call.args) > 0:
            iterator_var = call.args[0]

            # Load from iterator.elem()
            constraints.append(LoadConstraint(base=iterator_var, field=elem(), target=call.target))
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
        target = call.target
        statement = call.call_site.statement
        if (
            target is None
            or not target.name.startswith("$")
            or len(call.args) < 2
            or not isinstance(statement, IRCall)
        ):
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
        """Handle enumerate(iterable).

        Creates enumerate iterator that yields (index, item) tuples.
        """
        constraints = []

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
        key_var = next((val for name, val in call.kwargs if name == "key"), None)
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

        self._defer_on_source(
            ("key-callback", scope, context, call),
            scope,
            context,
            key_var,
            dispatch_key_fn,
        )

    def _handle_no_effect_method(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle sound in-place container methods returning ``None`` (``clear``, ``reverse``)."""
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
            method_obj.method_name == "reverse"
            and self._infer_container_type(method_obj.receiver) == "list"
            and method_obj.receiver_var is not None
        ):
            return self._demote_positional_list(call, method_obj.receiver_var)
        return []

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
            constraints.extend(self._demote_positional_list(call, method_obj.receiver_var))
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
        """Handle ``dict.fromkeys(iterable, value=None)``."""
        recv = method_obj.receiver
        is_dict_ctor = (
            (isinstance(recv, BuiltinFunctionObject) and recv.function_name == "dict")
            or (isinstance(recv, BuiltinClassObject) and recv.builtin_name == "dict")
            or self._infer_container_type(recv) == "dict"
        )
        if not is_dict_ctor:
            return self._handle_generic_method(scope, context, call, method_obj)
        constraints: List["Constraint"] = []
        if not call.target or not call.args:
            return constraints
        alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.DICT)
        constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
        key_var = self._make_temp_var("fromkeys_key", call)
        constraints.append(LoadConstraint(base=call.args[0], field=elem(), target=key_var))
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

    def _handle_sorted(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle sorted(iterable, *, key=None, reverse=False).

        Creates new list with elements from iterable and invokes key callbacks.
        """
        constraints = []

        if len(call.args) > 0:
            elem_var = self._make_temp_var("sorted_elem", call)
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope, context, call, call.args[0], elem_var, "sorted", note_target=call.target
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
                default_var = next((val for name, val in call.kwargs if name == "default"), None)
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
                else:
                    key_inputs.append(argument)
                    if call.target:
                        constraints.append(CopyConstraint(source=argument, target=call.target))
            if key_inputs:
                self._emit_key_callback_calls(scope, context, call, tuple(key_inputs))
            if call.target:
                default_var = next((val for name, val in call.kwargs if name == "default"), None)
                if default_var is not None:
                    constraints.append(CopyConstraint(source=default_var, target=call.target))
        return constraints

    def _handle_range(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle range(...)."""
        constraints = []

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

    # ===== Type/Scalar Functions =====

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

    def _handle_isinstance(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle isinstance(obj, type)."""
        constraints = []

        if call.target:
            # Create bool object
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.BOOLEAN)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        return constraints

    def _handle_issubclass(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle issubclass(cls, classinfo)."""
        constraints = []

        if call.target:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.BOOLEAN)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        return constraints

    def _handle_type(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle type(obj)."""
        constraints = []

        if call.target and len(call.args) == 1:
            arg_var = call.args[0]
            arg_ctx = self.state.get_variable(scope, context, arg_var)
            target_ctx = self.state.get_variable(scope, context, call.target)

            def sync_type() -> None:
                for obj in self.state.get_points_to(arg_ctx):
                    resolved_type = None
                    if isinstance(obj, InstanceObject):
                        resolved_type = obj.class_obj
                    elif isinstance(obj, (ClassObject, BuiltinClassObject)):
                        resolved_type = obj
                    elif isinstance(obj, BuiltinInstanceObject):
                        resolved_type = ObjectFactory.create_builtin_class(
                            obj.builtin_type, context
                        )
                    elif isinstance(obj, ListObject):
                        resolved_type = ObjectFactory.create_builtin_class("list", context)
                    elif isinstance(obj, DictObject):
                        resolved_type = ObjectFactory.create_builtin_class("dict", context)
                    elif isinstance(obj, TupleObject):
                        resolved_type = ObjectFactory.create_builtin_class("tuple", context)
                    elif isinstance(obj, SetObject):
                        resolved_type = ObjectFactory.create_builtin_class("set", context)
                    elif isinstance(obj, ConstantObject):
                        resolved_type = ObjectFactory.create_builtin_class(
                            type(obj.value).__name__, context
                        )
                    elif isinstance(obj, MethodObject):
                        resolved_type = ObjectFactory.create_builtin_class("method", context)
                    elif isinstance(obj, FunctionObject):
                        resolved_type = ObjectFactory.create_builtin_class("function", context)
                    if resolved_type is not None:
                        self.state._worklist.add(
                            (
                                scope,
                                self.state.normal_node(target_ctx),
                                PointsToSet.singleton(resolved_type, arena=self.state.arena),
                            )
                        )

            self.state.dependencies.subscribe(
                ("builtin-type-arg", scope, context, call, arg_ctx),
                (arg_ctx,),
                sync_type,
                run_initial=True,
            )
            # Keep lazy ``__class__`` read so custom metaclasses / overridden
            # ``__class__`` descriptors also contribute.
            constraints.append(
                AttrReadConstraint(
                    base=arg_var,
                    attr="__class__",
                    target=call.target,
                    call_site=call.call_site,
                )
            )

        return constraints

    def _handle_object(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle object()."""
        constraints = []

        if call.target:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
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
        """Handle int(obj)."""
        constraints = []
        if call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__int__")
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")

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

    def _handle_slice(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Allocate a ``slice`` object recognized by container subscripting."""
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
        if call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__bytes__")
        return self._handle_generic_precise(scope, context, call)

    def _handle_bytearray(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle mutable bytearray(...) buffers as mutable containers."""
        if call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__bytes__")
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")
        return self._handle_list_constructor(scope, context, call)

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
        """Handle ``complex(...)`` with user ``__complex__``/``__float__``/``__index__``."""
        if call.args:
            self._install_user_special_method_call(
                scope,
                context,
                call,
                call.args[0],
                "__complex__",
                forward_result=True,
            )
            self._install_user_special_method_call(scope, context, call, call.args[0], "__float__")
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")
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
        """Handle print(*args): its result is ``None`` and carries no capability."""
        return self._handle_generic_builtin(scope, context, call, "print")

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
            constraints.append(CopyConstraint(source=call.args[1], target=call.target))
        else:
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
                solver.add_constraint(
                    scope,
                    context,
                    LoadConstraint(base=source_var, field=field, target=tmp_var),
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

        source_ctx = self.state.get_variable(scope, context, source_var)
        target_ctx = self.state.get_variable(scope, context, target_var)
        self.state.dependencies.subscribe(("sum-source", scope, context, call), (source_ctx,), emit)
        self.state.dependencies.subscribe(("sum-target", scope, context, call), (target_ctx,), emit)
        emit()
        return constraints

    def _namedtuple_field_names(
        self, scope: "Scope", context: "AbstractContext", fields_var: "Variable"
    ) -> List[str]:
        fields_ctx = self.state.get_variable(scope, context, fields_var)
        for obj in self.state.get_points_to(fields_ctx):
            if isinstance(obj, ConstantObject) and isinstance(obj.value, str):
                names = [name for name in re.split(r"[,\s]+", obj.value.strip()) if name]
                if names:
                    return names
            stmt = getattr(getattr(obj, "alloc_site", None), "stmt", None)
            rval = stmt.get_rval() if hasattr(stmt, "get_rval") else None
            if not isinstance(rval, (ast.List, ast.Tuple)):
                continue
            names = [
                element.value
                for element in rval.elts
                if isinstance(element, ast.Constant) and isinstance(element.value, str)
            ]
            if len(names) == len(rval.elts) and names:
                return names
            # Three-address lowering replaces string literals with constant
            # temporaries; recover the ordered names from the precise key(i)
            # cells instead.
            scope_obj = self.state.get_internal_scope(obj) or scope
            ordered = []
            for index in range(len(rval.elts)):
                field_ctx = self.state.raw_field(scope_obj, obj.context, obj, key(index))
                values = [
                    value.value
                    for value in self.state.get_points_to(field_ctx)
                    if isinstance(value, ConstantObject) and isinstance(value.value, str)
                ]
                if len(values) != 1:
                    ordered = []
                    break
                ordered.append(values[0])
            if len(ordered) == len(rval.elts):
                return ordered
        return []

    def _handle_namedtuple_init(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Populate a namedtuple instance field-by-field."""
        constraints = []
        if len(call.args) < 3:
            return constraints
        obj_var, fields_var, args_var = call.args[0], call.args[1], call.args[2]
        kwargs_var = call.args[3] if len(call.args) > 3 else None
        names = self._namedtuple_field_names(scope, context, fields_var)
        if not names:
            return constraints
        for index, name in enumerate(names):
            value_var = self._make_temp_var(f"namedtuple_value_{index}", call)
            constraints.append(LoadConstraint(base=args_var, field=key(index), target=value_var))
            constraints.append(StoreConstraint(base=obj_var, field=attr(name), source=value_var))
        if kwargs_var is not None:
            for name in names:
                kw_var = self._make_temp_var(f"namedtuple_kw_{name}", call)
                constraints.append(LoadConstraint(base=kwargs_var, field=key(name), target=kw_var))
                constraints.append(StoreConstraint(base=obj_var, field=attr(name), source=kw_var))
        return constraints

    def _handle_namedtuple_fields(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Normalize ``collections.namedtuple`` field specifications into a tuple."""
        if not call.target:
            return []
        if not call.args:
            return [
                AllocConstraint(
                    target=call.target, alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.TUPLE)
                )
            ]
        names = self._namedtuple_field_names(scope, context, call.args[0])
        solver = self._solver
        if not names or solver is None:
            return self._handle_tuple_constructor(scope, context, call)
        tuple_obj = TupleObject(context, AllocSite(stmt=call.stmt, kind=AllocKind.TUPLE))
        target_ctx = self.state.get_variable(scope, context, call.target)
        solver.handle_new_points_to(
            target_ctx, scope, PointsToSet.singleton(tuple_obj, arena=self.state.arena)
        )
        self.state._precise_container_objects.add(tuple_obj)
        elem_var = self.state.get_field(scope, context, tuple_obj, elem())
        for index, name in enumerate(names):
            const_obj = ConstantObject(
                context,
                AllocSite(f"<namedtuple-field:{index}:{name}>", AllocKind.CONSTANT),
                name,
            )
            pts = PointsToSet.singleton(const_obj, arena=self.state.arena)
            idx_var = self.state.get_field(scope, context, tuple_obj, key(index))
            solver.handle_new_points_to(idx_var, scope, pts)
            solver.handle_new_points_to(elem_var, scope, pts)
        return []

    _SELF_MATCHING_BUILTINS = frozenset(
        {
            "bool",
            "bytearray",
            "bytes",
            "dict",
            "float",
            "frozenset",
            "int",
            "list",
            "set",
            "str",
            "tuple",
        }
    )

    def _handle_match_class_attr(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Resolve positional ``MatchClass`` captures from ``__match_args__`` at solve time."""
        if not call.target or len(call.args) < 3:
            return []
        subject_var, cls_var, idx_var = call.args[0], call.args[1], call.args[2]
        solver = self._solver
        if solver is None:
            return []

        emitted: Set[Tuple[Any, ...]] = set()
        target_ctx = self.state.get_variable(scope, context, call.target)

        def emit_copy() -> None:
            marker = ("copy",)
            if marker in emitted:
                return
            emitted.add(marker)
            solver.add_constraint(
                scope,
                context,
                CopyConstraint(source=subject_var, target=call.target),
            )

        def emit_attr_read(attr_name: str) -> None:
            marker = ("attr", attr_name)
            if marker in emitted:
                return
            emitted.add(marker)
            solver.add_constraint(
                scope,
                context,
                AttrReadConstraint(
                    base=subject_var,
                    attr=attr_name,
                    target=call.target,
                    call_site=call.call_site,
                ),
            )

        def emit_unknown(message: str) -> None:
            marker = ("unknown", message)
            if marker in emitted:
                return
            emitted.add(marker)
            solver.mark_semantic_incomplete(
                variables=(target_ctx,),
                scopes=(scope,),
                kind="match_class_unmodeled",
                message=message,
            )
            solver.add_constraint(
                scope,
                context,
                AllocConstraint(
                    target=call.target,
                    alloc_site=AllocSite(call.call_site.statement, AllocKind.UNKNOWN),
                ),
            )

        def resolve_tuple_attr(tuple_obj: "AbstractObject", index: int) -> bool:
            if not isinstance(tuple_obj, (TupleObject, ListObject)):
                return False
            idx_field = self.state.get_field(scope, context, tuple_obj, key(index))
            self.state.dependencies.subscribe(
                ("match-args-idx", scope, context, call, tuple_obj, index),
                (idx_field,),
                resolve,
            )
            found = False
            for item in self.state.get_points_to(idx_field):
                if isinstance(item, ConstantObject):
                    if item.value is None:
                        emit_copy()
                        found = True
                    elif isinstance(item.value, str):
                        emit_attr_read(item.value)
                        found = True
            return found

        def resolve() -> None:
            idx_ctx = self.state.get_variable(scope, context, idx_var)
            indices = {
                obj.value
                for obj in self.state.get_points_to(idx_ctx)
                if isinstance(obj, ConstantObject) and isinstance(obj.value, int)
            }
            if not indices:
                return
            cls_ctx = self.state.get_variable(scope, context, cls_var)
            cls_objs = self.state.get_points_to(cls_ctx)
            if not cls_objs:
                return
            for cls_obj in cls_objs:
                if isinstance(cls_obj, BuiltinClassObject):
                    if cls_obj.builtin_name in self._SELF_MATCHING_BUILTINS and 0 in indices:
                        emit_copy()
                    else:
                        emit_unknown(
                            f"builtin class {cls_obj.builtin_name} has no modeled __match_args__"
                        )
                    continue
                if isinstance(cls_obj, BuiltinFunctionObject):
                    if cls_obj.function_name in self._SELF_MATCHING_BUILTINS and 0 in indices:
                        emit_copy()
                    else:
                        emit_unknown(
                            f"builtin {cls_obj.function_name} has no modeled __match_args__"
                        )
                    continue
                if not isinstance(cls_obj, ClassObject):
                    emit_unknown("match class pattern target has unmodeled __match_args__")
                    continue

                resolved_for_cls = False
                for type_ref in self.state.types.mro(self.state.types.ref(cls_obj)):
                    if type_ref.kind is TypeRefKind.USER and isinstance(
                        type_ref.target, ClassObject
                    ):
                        mro_cls = type_ref.target
                        match_args_field = self.state.raw_field(
                            mro_cls.container_scope,
                            mro_cls.container_scope.context,
                            mro_cls,
                            attr("__match_args__"),
                        )
                        self.state.dependencies.subscribe(
                            ("match-args-cls", scope, context, call, mro_cls),
                            (match_args_field,),
                            resolve,
                        )
                        for tuple_obj in self.state.get_points_to(match_args_field):
                            for index in indices:
                                if resolve_tuple_attr(tuple_obj, index):
                                    resolved_for_cls = True
                        if resolved_for_cls:
                            break
                if resolved_for_cls:
                    continue

                declares_match_args = any(
                    type_ref.kind is TypeRefKind.USER
                    and isinstance(type_ref.target, ClassObject)
                    and "__match_args__" in type_ref.target.ir.get_definitely_declared_names()
                    for type_ref in self.state.types.mro(self.state.types.ref(cls_obj))
                )
                if declares_match_args:
                    continue

                if solver._is_dataclass_class(cls_obj) or solver._is_namedtuple_class(cls_obj):
                    specs = solver._dataclass_field_specs(cls_obj)
                    positional = [
                        spec["name"]
                        for spec in specs
                        if spec.get("init") and not spec.get("kw_only")
                    ]
                    matched_dc = False
                    for index in indices:
                        if 0 <= index < len(positional):
                            emit_attr_read(positional[index])
                            matched_dc = True
                    if matched_dc or any(index < len(positional) for index in indices):
                        continue

                emit_unknown(f"class {cls_obj.ir.name} __match_args__ is not statically modeled")

        self.state.dependencies.subscribe(
            ("match-class-attr", scope, context, call),
            (
                self.state.get_variable(scope, context, cls_var),
                self.state.get_variable(scope, context, idx_var),
            ),
            resolve,
        )
        resolve()
        return []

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
        """Model dunder methods returning an integer (``__len__``, ...)."""
        return self._handle_len(scope, context, call)

    def _handle_bool_method(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model dunder methods returning a boolean (``__bool__``, ...)."""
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

    def _emit_dynamic_attr_constraints(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        name_var: "Variable",
        build_constraint,
        op_tag: str,
    ) -> List["Constraint"]:
        """Subscribe dynamic attribute operations to growing ``name_var`` values."""
        solver = self._solver
        if solver is None:
            const_names, has_non_const = self._resolve_attr_names(scope, context, name_var)
            constraints = [build_constraint(name) for name in sorted(const_names)]
            if has_non_const or not const_names:
                constraints.append(build_constraint(unknown()))
            return constraints

        emitted_names: Set[str] = set()
        emitted_unknown = False

        def emit() -> None:
            nonlocal emitted_unknown
            const_names, has_non_const = self._resolve_attr_names(scope, context, name_var)
            for name in sorted(const_names):
                if name in emitted_names:
                    continue
                emitted_names.add(name)
                solver.add_constraint(scope, context, build_constraint(name))
            if not emitted_unknown and (has_non_const or not emitted_names):
                emitted_unknown = True
                solver.add_constraint(scope, context, build_constraint(unknown()))

        self._defer_on_source((op_tag, scope, context, call), scope, context, name_var, emit)
        return []

    def _handle_getattr(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle getattr(obj, name, default=None)."""
        constraints = []

        if not call.target or len(call.args) < 2:
            return constraints

        base_var = call.args[0]
        name_var = call.args[1]
        constraints.extend(
            self._emit_dynamic_attr_constraints(
                scope,
                context,
                call,
                name_var,
                lambda attr_name: AttrReadConstraint(
                    base=base_var,
                    attr=attr_name,
                    target=call.target,
                    call_site=call.call_site,
                ),
                "dynamic-getattr",
            )
        )

        if len(call.args) > 2:
            default_var = call.args[2]
            constraints.append(
                CopyConstraint(
                    source=default_var,
                    target=call.target,
                )
            )

        return constraints

    def _handle_setattr(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle setattr(obj, name, value)."""
        if len(call.args) < 3:
            return []

        base_var = call.args[0]
        name_var = call.args[1]
        value_var = call.args[2]
        return self._emit_dynamic_attr_constraints(
            scope,
            context,
            call,
            name_var,
            lambda attr_name: AttrWriteConstraint(
                base=base_var,
                attr=attr_name,
                source=value_var,
                call_site=call.call_site,
            ),
            "dynamic-setattr",
        )

    def _handle_hasattr(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle hasattr(obj, name)."""
        constraints = []

        if call.target:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.BOOLEAN)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        if len(call.args) < 2:
            return constraints

        base_var = call.args[0]
        name_var = call.args[1]
        temp_var = self._make_temp_var("hasattr_value", call)
        constraints.extend(
            self._emit_dynamic_attr_constraints(
                scope,
                context,
                call,
                name_var,
                lambda attr_name: AttrReadConstraint(
                    base=base_var,
                    attr=attr_name,
                    target=temp_var,
                    call_site=call.call_site,
                ),
                "dynamic-hasattr",
            )
        )

        return constraints

    def _handle_delattr(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle delattr(obj, name)."""
        if len(call.args) < 2:
            return []

        base_var = call.args[0]
        name_var = call.args[1]
        return self._emit_dynamic_attr_constraints(
            scope,
            context,
            call,
            name_var,
            lambda attr_name: AttrDeleteConstraint(
                base=base_var,
                attr=attr_name,
                call_site=call.call_site,
            ),
            "dynamic-delattr",
        )

    def _resolve_object_attr_hook_args(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> Optional[Tuple["Variable", Tuple["Variable", ...]]]:
        """Resolve ``(base_var, hook_args)`` for ``object.__*attr__`` or ``super()`` hooks."""
        recv = method_obj.receiver
        if (
            isinstance(recv, BuiltinFunctionObject) and recv.function_name == "object" and call.args
        ) or (isinstance(recv, BuiltinClassObject) and recv.builtin_name == "object" and call.args):
            return call.args[0], tuple(call.args[1:])
        if isinstance(recv, (BuiltinFunctionObject, BuiltinClassObject)):
            return None
        if method_obj.receiver_var is not None:
            return method_obj.receiver_var, tuple(call.args)
        base_var = self._make_temp_var("super_attr_recv", call)
        base_ctx = self.state.get_variable(scope, context, base_var)
        self.state._worklist.add(
            (
                scope,
                NormalNode(base_ctx),
                PointsToSet.singleton(recv, arena=self.state.arena),
            )
        )
        return base_var, tuple(call.args)

    def _dispatch_object_attr_hook(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
        *,
        min_args: int,
        needs_target: bool,
        build_constraint,
        op_tag: str,
    ) -> List["Constraint"]:
        """Dispatch ``object.__*attr__`` or ``super().__*attr__`` via dynamic attr constraints."""
        resolved = self._resolve_object_attr_hook_args(scope, context, call, method_obj)
        if resolved is None:
            return self._handle_generic_method(scope, context, call, method_obj)
        base_var, hook_args = resolved
        if (needs_target and not call.target) or len(hook_args) < min_args:
            return []
        name_var = hook_args[0]
        return self._emit_dynamic_attr_constraints(
            scope,
            context,
            call,
            name_var,
            lambda attr_name: build_constraint(base_var, attr_name, hook_args),
            op_tag,
        )

    def _handle_object_getattribute(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``object.__getattribute__(obj, name)`` and ``super().__getattribute__(name)``."""
        return self._dispatch_object_attr_hook(
            scope,
            context,
            call,
            method_obj,
            min_args=1,
            needs_target=True,
            build_constraint=lambda base_var, attr_name, _args: AttrReadConstraint(
                base=base_var,
                attr=attr_name,
                target=call.target,
                call_site=call.call_site,
            ),
            op_tag="object-getattribute",
        )

    def _handle_object_setattr(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``object.__setattr__(obj, name, value)`` and ``super().__setattr__(name, value)``."""
        return self._dispatch_object_attr_hook(
            scope,
            context,
            call,
            method_obj,
            min_args=2,
            needs_target=False,
            build_constraint=lambda base_var, attr_name, hook_args: AttrWriteConstraint(
                base=base_var,
                attr=attr_name,
                source=hook_args[1],
                call_site=call.call_site,
            ),
            op_tag="object-setattr",
        )

    def _handle_object_delattr(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``object.__delattr__(obj, name)`` and ``super().__delattr__(name)``."""
        return self._dispatch_object_attr_hook(
            scope,
            context,
            call,
            method_obj,
            min_args=1,
            needs_target=False,
            build_constraint=lambda base_var, attr_name, _args: AttrDeleteConstraint(
                base=base_var,
                attr=attr_name,
                call_site=call.call_site,
            ),
            op_tag="object-delattr",
        )

    @staticmethod
    def _collect_scope_names(target_scope: "Scope") -> Set[str]:
        ast_node = getattr(target_scope, "stmt", None)
        ast_node = getattr(ast_node, "stmt", ast_node)
        names: Set[str] = set()
        if isinstance(ast_node, ast.AST):
            for node in ast.walk(ast_node):
                if isinstance(node, ast.Name):
                    names.add(node.id)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.add(node.name)
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    for alias in node.names:
                        names.add(alias.asname or alias.name.split(".", 1)[0])
        return {name for name in names if name.isidentifier() and not name.startswith("$")}

    def _scope_dict(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        *,
        globals_only: bool,
    ) -> List["Constraint"]:
        if not call.target:
            return []
        target_scope = scope.module if globals_only else scope
        solver = self._solver
        if globals_only and solver is not None and target_scope is not None:
            state = solver.state
            globals_dict = state._module_globals_dicts.get(target_scope)
            if globals_dict is None:
                globals_dict = DictObject(
                    target_scope.context,
                    AllocSite(stmt=target_scope.stmt, kind=AllocKind.DICT),
                )
                state._module_globals_dicts[target_scope] = globals_dict
                state.obj_scope[globals_dict] = target_scope
                state._precise_container_objects.add(globals_dict)
                mod_dict_var = Variable("$module_globals_dict", VariableKind.TEMPORARY)
                mod_dict_ctx = state.get_variable(target_scope, target_scope.context, mod_dict_var)
                solver.handle_new_points_to(
                    mod_dict_ctx,
                    target_scope,
                    PointsToSet.singleton(globals_dict, arena=state.arena),
                )
                for name in sorted(self._collect_scope_names(target_scope)):
                    source = Variable(name, VariableKind.GLOBAL)
                    key_name = f"$scope_key@module@{name}"
                    key_var = Variable(key_name, VariableKind.TEMPORARY)
                    key_assign = IRAssign(
                        ast.Assign(
                            targets=[ast.Name(id=key_name, ctx=ast.Store())],
                            value=ast.Constant(value=name),
                        )
                    )
                    solver.add_constraint(
                        target_scope,
                        target_scope.context,
                        AllocConstraint(
                            target=key_var,
                            alloc_site=AllocSite.from_ir_node(key_assign, AllocKind.CONSTANT),
                        ),
                    )
                    solver.add_constraint(
                        target_scope,
                        target_scope.context,
                        StoreConstraint(base=mod_dict_var, field=key(name), source=source),
                    )
                    solver.add_constraint(
                        target_scope,
                        target_scope.context,
                        StoreConstraint(base=mod_dict_var, field=elem(), source=source),
                    )
                    solver.add_constraint(
                        target_scope,
                        target_scope.context,
                        StoreConstraint(base=mod_dict_var, field=dict_keys(), source=key_var),
                    )
            target_ctx = state.get_variable(scope, context, call.target)
            solver.handle_new_points_to(
                target_ctx,
                scope,
                PointsToSet.singleton(globals_dict, arena=state.arena),
            )
            return []

        constraints: List["Constraint"] = [
            AllocConstraint(
                target=call.target,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.DICT),
            )
        ]
        for name in sorted(self._collect_scope_names(target_scope)):
            source_globals = globals_only or target_scope is scope.module
            source = Variable(
                name,
                VariableKind.GLOBAL if source_globals else VariableKind.LOCAL,
            )
            key_name = f"$scope_key@{call.call_site.short_id()}@{name}"
            key_var = Variable(key_name, VariableKind.TEMPORARY)
            key_assign = IRAssign(
                ast.Assign(
                    targets=[ast.Name(id=key_name, ctx=ast.Store())],
                    value=ast.Constant(value=name),
                )
            )
            constraints.append(
                AllocConstraint(
                    target=key_var,
                    alloc_site=AllocSite.from_ir_node(key_assign, AllocKind.CONSTANT),
                )
            )
            constraints.append(StoreConstraint(base=call.target, field=key(name), source=source))
            constraints.append(StoreConstraint(base=call.target, field=elem(), source=source))
            constraints.append(StoreConstraint(base=call.target, field=dict_keys(), source=key_var))
        constraints.append(ContainerPreciseConstraint(target=call.target))
        return constraints

    def _handle_globals(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        return self._scope_dict(scope, context, call, globals_only=True)

    def _handle_locals(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        return self._scope_dict(scope, context, call, globals_only=False)

    def _handle_vars(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle ``vars()`` and ``vars(obj)``."""
        constraints = []

        if not call.args:
            return self._handle_locals(scope, context, call)
        if not call.target:
            return constraints

        base_var = call.args[0]
        alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.DICT)
        constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        solver = self._solver
        if solver is not None:
            # ``vars(obj)`` is a live view of an instance's namespace.  Keep
            # the plain dict for non-instance objects, and add a view for every
            # instance the base may hold so writes through ``vars(obj)`` reach
            # the instance's attribute cells.
            def emit_view() -> None:
                base_ctx = self.state.get_variable(scope, context, base_var)
                target_ctx = self.state.get_variable(scope, context, call.target)
                for obj in self.state.get_points_to(base_ctx):
                    if not isinstance(obj, InstanceObject):
                        continue
                    view = DictViewObject(
                        context=context,
                        alloc_site=AllocSite(f"<dict-view:{stable_token(obj)}>", AllocKind.DICT),
                        instance=obj,
                    )
                    solver.handle_new_points_to(
                        target_ctx,
                        scope,
                        PointsToSet.singleton(view, arena=self.state.arena),
                    )

            self.state.dependencies.subscribe(
                ("vars-view", scope, context, call),
                (self.state.get_variable(scope, context, base_var),),
                emit_view,
            )
            emit_view()

        attr_names = self._collect_known_attr_names(scope, context, base_var)
        for idx, name in enumerate(sorted(attr_names)):
            val_var = self._make_temp_var(f"vars_attr_{idx}", call)
            constraints.append(
                AttrReadConstraint(
                    base=base_var,
                    attr=name,
                    target=val_var,
                    call_site=call.call_site,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=call.target,
                    field=key(name),
                    source=val_var,
                )
            )
            constraints.append(
                StoreConstraint(
                    base=call.target,
                    field=elem(),
                    source=val_var,
                )
            )

        unknown_var = self._make_temp_var("vars_unknown", call)
        constraints.append(
            AttrReadConstraint(
                base=base_var,
                attr=unknown(),
                target=unknown_var,
                call_site=call.call_site,
            )
        )
        constraints.append(
            StoreConstraint(
                base=call.target,
                field=elem(),
                source=unknown_var,
            )
        )

        return constraints

    def _handle_dir(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle dir(obj): expose module/object attribute names as string constants."""
        if not call.target:
            return []
        alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.LIST)
        constraints: List["Constraint"] = [
            AllocConstraint(target=call.target, alloc_site=alloc_site)
        ]
        elem_var = self._make_temp_var("dir_elem", call)
        constraints.append(
            AllocConstraint(
                target=elem_var,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.STRING),
            )
        )
        constraints.append(StoreConstraint(base=call.target, field=elem(), source=elem_var))
        solver = self._solver
        if solver is None or not call.args:
            return constraints

        arg_ctx = self.state.get_variable(scope, context, call.args[0])
        target_ctx = self.state.get_variable(scope, context, call.target)
        emitted_names: Set[str] = set()

        def populate_dir() -> None:
            list_objs = [
                obj for obj in self.state.get_points_to(target_ctx) if isinstance(obj, ListObject)
            ]
            if not list_objs:
                return
            discovered: Set[str] = set()
            for obj in self.state.get_points_to(arg_ctx):
                if isinstance(obj, ModuleObject):
                    mod_scope = self.state.get_internal_scope(obj)
                    if mod_scope is not None:
                        discovered.update(solver._module_bound_names(mod_scope))
                        mod_ir = getattr(mod_scope, "stmt", None)
                        if mod_ir is not None and self.state.scope_manager is not None:
                            for sub in self.state.scope_manager.get_subscopes(mod_ir):
                                sub_name = getattr(sub, "name", None)
                                if sub_name:
                                    discovered.add(sub_name)
                elif isinstance(obj, (InstanceObject, ClassObject)):
                    for owner, fld in list(self.state._field_accesses.keys()):
                        if owner == obj and fld.kind == FieldKind.ATTRIBUTE and fld.name:
                            discovered.add(fld.name)
            new_names = sorted(
                n for n in discovered if n and n not in emitted_names and not n.startswith("$")
            )
            if not new_names:
                return
            emitted_names.update(new_names)
            const_objs = [
                ConstantObject(
                    context,
                    AllocSite(f"<dir-name:{n}>", AllocKind.CONSTANT),
                    n,
                )
                for n in new_names
            ]
            pts = PointsToSet.from_objects(const_objs, arena=self.state.arena)
            for list_obj in list_objs:
                list_elem = self.state.get_field(scope, context, list_obj, elem())
                solver.handle_new_points_to(list_elem, scope, pts)

        self.state.dependencies.subscribe(
            ("dir-names", scope, context, call),
            (arg_ctx, target_ctx),
            populate_dir,
        )
        populate_dir()
        return constraints

    # ===== Object-Oriented Functions =====

    def _handle_super(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle super() builtin for MRO-based method resolution.

        Creates a SuperObject that enables parent class field access:

        Supported forms:
        - super() - no args, uses __class__ cell var and first param
        - super(Class, instance) - explicit class and instance

        The SuperObject is created via AllocConstraint. A SuperResolveConstraint
        then populates it with current_class and instance_obj. When fields are
        accessed on the SuperObject, state.get_field() uses InheritanceConstraint
        to resolve through parent classes via PFG edges.

        Design:
        1. AllocConstraint creates SuperObject allocation
        2. SuperResolveConstraint resolves class/instance from args
        3. Field access on SuperObject triggers InheritanceConstraint
        4. Parent class fields flow to super field via PFG edges
        5. Methods are bound to instance_obj when called
        """
        constraints = []

        if not call.target:
            return constraints

        # Create SuperObject allocation
        alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
        constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        # Add SuperResolveConstraint to populate current_class and instance_obj
        # This constraint applies when the target's points-to set contains SuperObject
        if len(call.args) >= 2:
            # super(Class, instance) - explicit form
            class_var = call.args[0]
            instance_var = call.args[1]
            constraints.append(
                SuperResolveConstraint(
                    target=call.target,
                    class_var=class_var,
                    instance_var=instance_var,
                    implicit=False,
                )
            )
        elif len(call.args) == 1:
            # super(Class) - unbound descriptor form
            constraints.append(
                SuperResolveConstraint(
                    target=call.target,
                    class_var=call.args[0],
                    instance_var=None,
                    implicit=False,
                )
            )
        else:
            # super() - implicit form, needs to look up __class__ and first param
            # The constraint examines the enclosing scope when applied
            constraints.append(
                SuperResolveConstraint(
                    target=call.target, class_var=None, instance_var=None, implicit=True
                )
            )

        return constraints

    # ===== Generic Handlers =====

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
        if not call.target or len(call.args) < 2:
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
                pos_choices: List[List[str]] = []
                valid_seq = True
                for idx in range(6):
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
                        break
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
        elif method_obj.method_name == "format_map" and call.args:
            elem_var = self._make_temp_var("str_fmt_map_val", call)
            constraints.append(LoadConstraint(base=call.args[0], field=elem(), target=elem_var))
            self._emit_user_format_hooks(scope, context, call, elem_var, include_format=True)
        if call.target:
            constraints.append(
                AllocConstraint(
                    target=call.target,
                    alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.STRING),
                )
            )
        return constraints

    def _handle_string_split(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``split``/``splitlines``/``partition``: a sequence of strings."""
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

    def _handle_type_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``type.__call__(cls, *args)`` as default instantiation.

        Reached through ``super().__call__(...)`` in a metaclass ``__call__``.
        The builtin method object carries the concrete class in ``receiver``.
        """
        solver = self._solver
        receiver = method_obj.receiver
        if solver is not None and isinstance(receiver, ClassObject):
            solver._handle_class_instantiation(scope, context, call, receiver)
            return []
        return self._handle_generic_method(scope, context, call, method_obj)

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

    def _emit_generator_stop_iteration(
        self, call: "CallConstraint", gen_var: "Variable"
    ) -> List["Constraint"]:
        """Synthesize ``StopIteration(value=gen.$yield_from_return)`` for exception handlers."""
        stop_site = self._synthetic_alloc_sites.get(("stop_iter", id(call)))
        if stop_site is None:
            stop_site = IRCall(
                ast.Call(func=ast.Name(id="StopIteration", ctx=ast.Load()), args=[], keywords=[])
            )
            self._synthetic_alloc_sites[("stop_iter", id(call))] = stop_site
        stop_var = self._make_temp_var("gen_stop_iteration", call)
        ret_var = self._make_temp_var("gen_stop_value", call)
        return [
            AllocConstraint(
                target=stop_var,
                alloc_site=AllocSite(stmt=stop_site, kind=AllocKind.OBJECT),
            ),
            LoadConstraint(
                base=gen_var,
                field=attr("$yield_from_return"),
                target=ret_var,
            ),
            StoreConstraint(
                base=stop_var,
                field=attr("value"),
                source=ret_var,
            ),
            CopyConstraint(
                source=stop_var,
                target=Variable(name="$raised_exception", kind=VariableKind.TEMPORARY),
            ),
            CopyConstraint(
                source=stop_var,
                target=Variable(name="$caught_exception", kind=VariableKind.TEMPORARY),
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

    def _handle_generator_send(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``generator.send(value)`` writing ``$sent`` and returning ``elem()``."""
        if not isinstance(method_obj.receiver, GeneratorObject):
            return self._handle_generic_method(scope, context, call, method_obj)
        if method_obj.receiver_var is None:
            return []
        constraints: List["Constraint"] = self._emit_generator_stop_iteration(
            call, method_obj.receiver_var
        )
        if len(call.args) > 0:
            constraints.append(
                StoreConstraint(
                    base=method_obj.receiver_var,
                    field=attr("$sent"),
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
                    field=attr("$sent"),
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
            AllocConstraint(
                target=call.target,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.COROUTINE),
            ),
            StoreConstraint(base=call.target, field=attr("$await_result"), source=none_var),
        ]


# Maintain backward compatibility with old BuiltinSummaryManager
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
