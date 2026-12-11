"""Resolve ordinary Python calls encountered by the pointer solver."""

from abc import ABC, abstractmethod
import ast
import logging
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Dict, List, Set, Tuple

from .processor import Processor
from ..pointer_flow_graph import GuardNode, PointerFlowEdge, PointerFlowKind
from ..points_to_set import PointsToSet
from ..constraints import (
    AllocConstraint,
    AwaitConstraint,
    CallConstraint,
    LoadConstraint,
    StoreConstraint,
    argument_source_signature,
)
from ..object import (
    AbstractObject,
    AllocKind,
    FunctionObject,
    MethodObject,
    ClassObject,
    InstanceObject,
    BuiltinObject,
    BuiltinFunctionObject,
    BuiltinMethodObject,
    BuiltinClassObject,
    SuperObject,
    BuiltinInstanceObject,
    AllocSite,
    ConstantObject,
    CoroutineObject,
    GeneratorObject,
    ListObject,
    TupleObject,
    DictObject,
    DictViewObject,
    NativeObject,
)
from ..context import Ctx, Scope, AbstractContext
from ..variable import VariableKind, Variable
from ..unknown_tracker import UnknownKind
from ..heap_model import key, attr, dict_keys, elem, elem_only, value
from ..call_binding import bind_arguments, mapping_key_hints, star_lengths
from ..stable_key import stable_token
from ..type_ref import ClassConstructionKind, TypeRefKind
from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from pyflow.analysis.alias.kcfa.graph.call_graph import CallEdge, CallKind
from pyflow.analysis.alias.kcfa.ir.ir_statements import IRFunc, IRAssign, IRRaise, IRCatchException

if TYPE_CHECKING:
    from ..pointer_flow_graph import NormalNode
    from ..solver import PointerSolver
    from ..constraints import CallConstraint, Constraint

logger = logging.getLogger(__name__)

__all__ = ["CallResolver", "PythonCallService", "NormalCallProcessor"]


def _module_qualname(scope_or_module) -> Optional[str]:
    """Return the dotted module name for a module IR, module scope, or scope."""
    if scope_or_module is None:
        return None
    getter = getattr(scope_or_module, "get_qualname", None)
    if callable(getter):
        return str(getter())
    stmt = getattr(scope_or_module, "stmt", None)
    if stmt is not None and hasattr(stmt, "get_qualname"):
        return str(stmt.get_qualname())
    return None


class PythonCallService(Processor):
    """Single dispatcher and binder for every ordinary Python callable.

    Functions and bound methods receive argument-to-parameter flow; class calls
    create instances; builtin calls delegate to builtin summaries; and callable
    instances are resolved through their ``__call__`` attribute.
    """

    def __init__(self) -> None:
        self._default_alloc_sites: Dict[Tuple[IRFunc, str, int, AllocKind], AllocSite] = {}
        self._installed_metaclass_call_edges = set()
        self._applied_default_metaclass_calls = set()
        self._installed_thread_runs = set()

    def handle_new_constraint(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        constraint: "Constraint",
    ) -> bool:
        return False

    def handle_constraint(
        self,
        solver: "PointerSolver",
        target: "Ctx[Any]",
        scope: "Scope",
        constraint: "Constraint",
        pts: "PointsToSet",
    ) -> bool:
        return False

    def handle_call(
        self,
        solver: "PointerSolver",
        target: "Ctx[Any]",
        scope: "Scope",
        constraint: "Constraint",
        callee_obj: "AbstractObject",
    ) -> bool:
        if isinstance(callee_obj, MethodObject):
            return self._handle_method_call(solver, scope, scope.context, constraint, callee_obj)
        if isinstance(callee_obj, FunctionObject):
            return self._handle_function_call(solver, scope, scope.context, constraint, callee_obj)
        if (
            isinstance(
                callee_obj,
                (
                    BuiltinObject,
                    BuiltinFunctionObject,
                    BuiltinMethodObject,
                    BuiltinClassObject,
                    BuiltinInstanceObject,
                ),
            )
            or callee_obj.kind == AllocKind.BUILTIN
        ):
            return self._handle_builtin_call(solver, scope, scope.context, constraint, callee_obj)
        if isinstance(callee_obj, ClassObject):
            return self._handle_class_call(solver, scope, scope.context, constraint, callee_obj)
        if isinstance(callee_obj, InstanceObject):
            return self._handle_object_call(solver, scope, scope.context, constraint, callee_obj)
        return self._handle_object_call(solver, scope, scope.context, constraint, callee_obj)

    def _handle_builtin_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        builtin_obj: "AbstractObject",
    ) -> bool:
        handler = solver.builtin_manager.get_handler() if solver.builtin_manager else None
        builtin_name = (
            getattr(builtin_obj, "function_name", None)
            or getattr(builtin_obj, "builtin_name", None)
            or getattr(builtin_obj, "method_name", None)
            or getattr(builtin_obj, "name", None)
            or str(builtin_obj)
        )
        if builtin_name == "__import__" and self._handle_builtin_import_call(
            solver, scope, context, call
        ):
            return True
        if isinstance(builtin_obj, BuiltinFunctionObject):
            precise = handler is not None and builtin_name in handler._function_handlers
        elif isinstance(builtin_obj, BuiltinClassObject):
            precise = handler is not None and builtin_name in handler._function_handlers
        elif isinstance(builtin_obj, BuiltinMethodObject):
            precise = handler is not None and builtin_name in handler._method_handlers
        else:
            precise = False

        if builtin_name in {"exec", "eval", "compile"}:
            precise = True
        elif (
            isinstance(builtin_obj, BuiltinMethodObject)
            and builtin_name == "__get__"
            and isinstance(getattr(builtin_obj, "receiver", None), SuperObject)
        ):
            precise = True
        elif (
            isinstance(builtin_obj, BuiltinMethodObject)
            and builtin_name == "__class_getitem__"
            and isinstance(
                getattr(builtin_obj, "receiver", None),
                (BuiltinClassObject, BuiltinFunctionObject, ClassObject),
            )
        ):
            precise = True

        handled = solver._handle_builtin_call(scope, context, call, builtin_obj)
        if precise and handled:
            return True

        affected = []
        if call.target is not None:
            affected.append(solver.state.get_variable(scope, context, call.target))
        dynamic_scope = builtin_name in {"exec", "eval", "compile"}
        solver.mark_semantic_incomplete(
            variables=affected,
            scopes=(scope,) if dynamic_scope else (),
            kind=UnknownKind.UNKNOWN_BUILTIN.value,
            message=f"no exhaustive summary for builtin {builtin_name}",
        )
        solver._unknown_tracker.record(
            UnknownKind.UNKNOWN_BUILTIN,
            str(call.call_site),
            f"No precise summary for builtin call: {builtin_name}",
            context=str(context),
        )
        if call.target and not handled:
            unknown_obj = AbstractObject(
                context=context,
                alloc_site=AllocSite(call.call_site.statement, AllocKind.UNKNOWN),
            )
            target_var = solver.state.get_variable(scope, context, call.target)
            solver.handle_new_points_to(
                target_var,
                scope,
                PointsToSet.singleton(unknown_obj, arena=solver.state.arena),
            )
        return True

    def _analyze_function_body(
        self,
        solver: "PointerSolver",
        func_obj: "FunctionObject",
        func_ir: IRFunc,
        callee_scope: "Scope",
        call_context: "AbstractContext",
        call: "CallConstraint",
    ) -> bool:
        analysis_key = (func_obj, call_context)
        if analysis_key in solver._analyzed_functions:
            return False
        solver._analyzed_functions.add(analysis_key)

        old_scope = solver.ir_translator._current_scope
        solver.ir_translator._current_scope = func_ir
        try:
            body_constraints = solver.ir_translator.translate_function(func_ir)
        except TimeoutError:
            raise
        except Exception as e:
            solver.mark_semantic_incomplete(scopes=(callee_scope,))
            solver._unknown_tracker.record(
                UnknownKind.TRANSLATION_ERROR,
                str(call.call_site),
                f"Error translating function body: {str(e)}",
                context=func_ir.get_name(),
            )
            if solver.config.verbose:
                logger.warning(f"[UNKNOWN] Translation error for {func_ir.get_name()}: {e}")
            body_constraints = []
        finally:
            solver.ir_translator._current_scope = old_scope

        for constraint in body_constraints:
            solver.add_constraint(callee_scope, call_context, constraint)
        return bool(body_constraints)

    @staticmethod
    def _validate_call(solver, scope, context, func_ir, call, *, leading_positional=0):
        binding = bind_arguments(
            solver.state,
            scope,
            context,
            func_ir.args,
            call,
            leading_positional=leading_positional,
        )
        if binding.definitely_invalid:
            solver._unknown_tracker.record(
                UnknownKind.INVALID_CALL,
                str(call.call_site),
                "; ".join(binding.diagnostics) or "definitely invalid call",
                context=func_ir.get_qualname(),
            )
        return binding

    def _handle_class_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        class_obj: "ClassObject",
    ) -> bool:
        base_variables = self._effective_base_variables(class_obj)
        construction = solver.state.classes.construction_state(class_obj)
        if construction.kind is ClassConstructionKind.INVALID:
            return True
        if construction.kind is ClassConstructionKind.PENDING:
            sources = [("class-variants", class_obj)]
            sources.extend(
                solver.state.get_variable(
                    class_obj.container_scope,
                    class_obj.container_scope.context,
                    source_var,
                )
                for source_var in (
                    *class_obj.metaclass_variables,
                    *base_variables,
                )
            )
            solver.state.dependencies.subscribe(
                ("pending-class-call", class_obj, call),
                sources,
                lambda: self._handle_class_call(solver, scope, context, call, class_obj),
            )
            return True
        if construction.kind is ClassConstructionKind.UNKNOWN:
            affected = (
                (solver.state.get_variable(scope, context, call.target),) if call.target else ()
            )
            solver.mark_semantic_incomplete(
                variables=affected,
                scopes=() if affected else (scope,),
                message="; ".join(construction.reasons),
            )
            self._store_exception_args(
                solver, scope, context, call, class_obj, construction.variants
            )
            self._apply_default_metaclass_call(solver, scope, call, class_obj)
            return True
        if construction.kind is ClassConstructionKind.FEASIBLE:
            self._store_exception_args(
                solver, scope, context, call, class_obj, construction.variants
            )
            for variant in construction.variants:
                metaclass = variant.metaclass
                if metaclass.kind is TypeRefKind.USER and isinstance(metaclass.target, ClassObject):
                    self._apply_metaclass_object(
                        solver,
                        scope,
                        class_obj,
                        call,
                        metaclass.target,
                    )
                elif metaclass.kind is TypeRefKind.BUILTIN:
                    self._apply_default_metaclass_call(solver, scope, call, class_obj)
                else:
                    affected = (
                        (solver.state.get_variable(scope, context, call.target),)
                        if call.target
                        else ()
                    )
                    solver.mark_semantic_incomplete(
                        variables=affected,
                        scopes=() if affected else (scope,),
                    )
                    self._apply_default_metaclass_call(solver, scope, call, class_obj)
            return True
        raise AssertionError(f"unknown class construction state: {construction.kind}")

    @staticmethod
    def _store_exception_args(solver, scope, context, call, class_obj, variants) -> None:
        """Model BaseException.args for user-defined exception subclasses."""
        is_exception = any(
            ref.kind is TypeRefKind.BUILTIN and ref.name in BUILTIN_EXCEPTION_NAMES
            for variant in variants
            for ref in variant.mro
        )
        if not is_exception or call.target is None:
            return

        arguments = tuple(call.args) + tuple(argument for _, argument in call.kwargs)
        args_var = solver.variable_factory.make_variable(
            f"$exception_args@{call.call_site.short_id()}", VariableKind.TEMPORARY
        )
        solver.add_constraint(
            scope,
            context,
            AllocConstraint(
                target=args_var,
                alloc_site=AllocSite(call.call_site.statement, AllocKind.TUPLE),
            ),
        )
        for index, argument in enumerate(arguments):
            solver.add_constraint(
                scope,
                context,
                StoreConstraint(base=args_var, field=key(index), source=argument),
            )
            solver.add_constraint(
                scope,
                context,
                StoreConstraint(base=args_var, field=elem(), source=argument),
            )
        solver.add_constraint(
            scope,
            context,
            StoreConstraint(base=call.target, field=attr("args"), source=args_var),
        )

    def _apply_metaclass_object(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        class_obj: "ClassObject",
        call: "CallConstraint",
        meta_obj: "AbstractObject",
    ) -> None:
        context = scope.context
        if not isinstance(meta_obj, ClassObject):
            affected = (
                (solver.state.get_variable(scope, context, call.target),) if call.target else ()
            )
            solver.mark_semantic_incomplete(
                variables=affected,
                scopes=() if affected else (scope,),
            )
            self._apply_default_metaclass_call(solver, scope, call, class_obj)
            return

        receiver_var = Variable(
            name=(f"$metaclass_receiver@{call.call_site.short_id()}@" f"{stable_token(class_obj)}"),
            kind=VariableKind.TEMPORARY,
        )
        receiver_ctx = solver.state.get_variable(scope, context, receiver_var)
        solver.handle_new_points_to(
            receiver_ctx, scope, PointsToSet.singleton(class_obj, arena=solver.state.arena)
        )

        edge_key = (class_obj, call, meta_obj)
        if edge_key not in self._installed_metaclass_call_edges:
            self._installed_metaclass_call_edges.add(edge_key)
            meta_scope = solver.state.get_internal_scope(meta_obj)
            if meta_scope is None:
                affected = (
                    (solver.state.get_variable(scope, context, call.target),) if call.target else ()
                )
                solver.mark_semantic_incomplete(
                    variables=affected,
                    scopes=() if affected else (scope,),
                )
                self._apply_default_metaclass_call(solver, scope, call, class_obj)
            else:
                call_var = Variable(
                    name=(
                        f"$metaclass_call@{call.call_site.short_id()}@" f"{stable_token(meta_obj)}"
                    ),
                    kind=VariableKind.TEMPORARY,
                )
                call_ctx = solver.state.get_variable(scope, context, call_var)
                if not solver.processor.handle_field_read(
                    solver,
                    scope,
                    context,
                    meta_obj,
                    attr("__call__"),
                    call_var,
                ):
                    call_field = solver.state.raw_field(
                        meta_scope,
                        meta_scope.context,
                        meta_obj,
                        attr("__call__"),
                    )
                    solver.state._add_var_points_flow(call_field, call_ctx)
                solver.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=call_var,
                        args=(receiver_var, *call.args),
                        kwargs=call.kwargs,
                        target=call.target,
                        call_site=call.call_site,
                        starred=(False, *call.starred),
                    ),
                )

            for base_var in self._effective_base_variables(meta_obj):
                base_ctx = solver.state.get_variable(
                    meta_obj.container_scope,
                    meta_obj.container_scope.context,
                    base_var,
                )
                solver.state.dependencies.subscribe(
                    ("metaclass-mro", class_obj, call, meta_obj, base_var),
                    (base_ctx,),
                    lambda meta_obj=meta_obj: self._apply_metaclass_object(
                        solver, scope, class_obj, call, meta_obj
                    ),
                )

        default_possible = self._metaclass_default_call_possible(solver, meta_obj)
        if default_possible is True:
            self._apply_default_metaclass_call(solver, scope, call, class_obj)
        # When a custom ``__call__`` overrides construction, its body decides
        # the result.  ``super().__call__(...)`` inside it resolves to
        # ``type.__call__`` (see AttributeResolver._install_builtin_super_candidate),
        # which performs the default instantiation, so no extra marking is
        # needed here.

    def _metaclass_default_call_possible(
        self,
        solver: "PointerSolver",
        meta_obj: "ClassObject",
        seen: Optional[set["ClassObject"]] = None,
    ) -> Optional[bool]:
        """Return whether some current MRO alternative reaches type.__call__."""
        if "__call__" in meta_obj.ir.get_definitely_declared_names():
            return False
        if seen is None:
            seen = set()
        if meta_obj in seen:
            return True
        seen.add(meta_obj)
        base_variables = self._effective_base_variables(meta_obj)
        if not base_variables:
            return True

        position_options = []
        for base_var in base_variables:
            base_ctx = solver.state.get_variable(
                meta_obj.container_scope,
                meta_obj.container_scope.context,
                base_var,
            )
            options = tuple(solver.state.get_points_to(base_ctx))
            if not options:
                return None
            position_options.append(options)

        count = 1
        for options in position_options:
            count *= len(options)
        if count > solver.state.MAX_BASE_COMBINATIONS:
            return True

        for bases in product(*position_options):
            tuple_has_custom_call = False
            for base_obj in bases:
                if not isinstance(base_obj, ClassObject):
                    continue
                base_default = self._metaclass_default_call_possible(solver, base_obj, set(seen))
                if base_default is None:
                    return None
                if base_default is False:
                    tuple_has_custom_call = True
                    break
            if not tuple_has_custom_call:
                return True
        return False

    @staticmethod
    def _effective_base_variables(
        class_obj: "ClassObject",
    ) -> tuple[Variable, ...]:
        return class_obj.effective_base_variables or class_obj.base_variables

    def _apply_default_metaclass_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        call: "CallConstraint",
        class_obj: "ClassObject",
    ) -> None:
        # The same translated constructor constraint can be activated in
        # several calling contexts.  Deduplicating without the caller scope
        # silently drops every allocation after the first context.
        key = (scope, class_obj, call)
        if key in self._applied_default_metaclass_calls:
            return
        self._applied_default_metaclass_calls.add(key)
        solver._handle_class_instantiation(scope, scope.context, call, class_obj)

    def _handle_object_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        callee_obj: "AbstractObject",
    ) -> bool:
        if call.callee.name.startswith("$call@"):
            return False
        call_var = solver.variable_factory.make_variable(f"$call@{call.call_site.short_id()}")
        ctx_call_var = solver.state.get_variable(scope, context, call_var)
        if not solver.processor.handle_field_read(
            solver,
            scope,
            context,
            callee_obj,
            attr("__call__"),
            call_var,
        ):
            call_field = solver.state.raw_field(scope, context, callee_obj, attr("__call__"))
            solver.state._add_var_points_flow(call_field, ctx_call_var)
        solver.add_constraint(
            scope,
            context,
            CallConstraint(
                callee=call_var,
                args=call.args,
                kwargs=call.kwargs,
                target=call.target,
                call_site=call.call_site,
                starred=call.starred,
            ),
        )
        return True

    def _make_default_alloc_site(
        self,
        func_ir: IRFunc,
        param_name: str,
        default_index: int,
        kind: AllocKind,
        value: Any,
    ) -> AllocSite:
        key = (func_ir, param_name, default_index, kind)
        alloc_site = self._default_alloc_sites.get(key)
        if alloc_site is None:
            default_var_name = self._default_var_name(func_ir, param_name, default_index, kind)
            const_assign = IRAssign(
                ast.Assign(
                    targets=[ast.Name(id=default_var_name, ctx=ast.Store())],
                    value=ast.Constant(value=value),
                )
            )
            alloc_site = AllocSite.from_ir_node(const_assign, kind)
            self._default_alloc_sites[key] = alloc_site
        return alloc_site

    @staticmethod
    def _default_var_name(
        func_ir: IRFunc, param_name: str, default_index: int, kind: AllocKind
    ) -> str:
        return f"$default_{kind.value}_{stable_token(func_ir)}_" f"{param_name}_{default_index}"

    def _materialize_default(
        self,
        solver: "PointerSolver",
        func_ir: IRFunc,
        def_scope: Scope,
        def_context: AbstractContext,
        param_name: str,
        default_index: int,
        default_expr: ast.expr,
        callee_obj: Optional["AbstractObject"] = None,
    ) -> "Ctx[Variable]":
        default_var_name = self._default_var_name(
            func_ir, param_name, default_index, AllocKind.CONSTANT
        )
        default_var = solver.variable_factory.make_variable(default_var_name)
        default_ctx_var = solver.state.get_variable(def_scope, def_context, default_var)

        if isinstance(default_expr, ast.Constant):
            alloc_site = self._make_default_alloc_site(
                func_ir=func_ir,
                param_name=param_name,
                default_index=default_index,
                kind=AllocKind.CONSTANT,
                value=default_expr.value,
            )
            solver.add_constraint(
                def_scope,
                def_context,
                AllocConstraint(target=default_var, alloc_site=alloc_site),
            )
            return default_ctx_var

        # Non-constant defaults on class methods (such as ``args=()``) are
        # lowered to temporaries inside the defining class scope rather than
        # ``def_scope``.
        owner_class = getattr(callee_obj, "defining_class", None) or getattr(
            callee_obj, "class_obj", None
        )
        class_scope = (
            solver.state.get_internal_scope(owner_class)
            if isinstance(owner_class, ClassObject)
            else None
        )
        eval_scope = class_scope if class_scope is not None else def_scope
        eval_context = eval_scope.context if class_scope is not None else def_context

        # A default such as ``def f(x=module_value): ...`` is evaluated in the
        # scope containing the definition.  ``variable_factory.make_variable``
        # defaults to LOCAL, which silently pointed at ``[local]name`` in a
        # module scope while the module binding was ``[global]name``.
        if isinstance(default_expr, ast.Name):
            target_scope = eval_scope if default_expr.id.startswith("$") else def_scope
            target_context = eval_context if default_expr.id.startswith("$") else def_context
            source_var = solver.variable_factory.make_variable(
                default_expr.id,
                self._default_variable_kind(target_scope, default_expr.id),
            )
            source_ctx = solver.state.get_variable(target_scope, target_context, source_var)
            solver.state._add_var_points_flow(source_ctx, default_ctx_var)
            if not default_expr.id.startswith("$") and class_scope is not None:
                cls_var = solver.variable_factory.make_variable(default_expr.id, VariableKind.LOCAL)
                cls_ctx = solver.state.get_variable(class_scope, class_scope.context, cls_var)
                solver.state._add_var_points_flow(cls_ctx, default_ctx_var)
            return default_ctx_var

        if isinstance(default_expr, ast.Attribute) and isinstance(default_expr.value, ast.Name):
            target_scope = eval_scope if default_expr.value.id.startswith("$") else def_scope
            target_context = eval_context if default_expr.value.id.startswith("$") else def_context
            base_kind = self._default_variable_kind(target_scope, default_expr.value.id)
            base_var = solver.variable_factory.make_variable(default_expr.value.id, base_kind)
            solver.add_constraint(
                target_scope,
                target_context,
                LoadConstraint(
                    base=base_var,
                    field=attr(default_expr.attr),
                    target=default_var,
                ),
            )
            if target_scope is not def_scope:
                solver.state._add_var_points_flow(
                    solver.state.get_variable(target_scope, target_context, default_var),
                    default_ctx_var,
                )
            return default_ctx_var

        alloc_site = self._make_default_alloc_site(
            func_ir=func_ir,
            param_name=param_name,
            default_index=default_index,
            kind=AllocKind.UNKNOWN,
            value=None,
        )
        solver.add_constraint(
            def_scope,
            def_context,
            AllocConstraint(target=default_var, alloc_site=alloc_site),
        )
        return default_ctx_var

    @staticmethod
    def _default_variable_kind(def_scope: "Scope", name: str) -> VariableKind:
        """Return the variable kind used by a name in a definition scope."""
        from pyflow.analysis.alias.kcfa.ir.ir_statements import IRModule

        if name.startswith("$"):
            return VariableKind.TEMPORARY
        return (
            VariableKind.GLOBAL
            if isinstance(getattr(def_scope, "stmt", None), IRModule)
            else VariableKind.LOCAL
        )

    #: Runtime module-import helper modelled by resolving the named module IR.
    _DYNAMIC_IMPORT_QUALNAMES = frozenset({"importlib", "importlib.__init__"})
    _DYNAMIC_IMPORT_FUNCTION = "import_module"
    _PKGUTIL_QUALNAMES = frozenset({"pkgutil", "pkgutil.__init__"})

    def _handle_dynamic_import_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        func_obj: "AbstractObject",
    ) -> bool:
        """Resolve ``importlib.import_module(...)`` statically and reactively.

        The vendored stub returns an opaque ``_Module`` placeholder, so every
        attribute read on the result was lost.  Subscribe to the module-name
        variable so string values arriving through helpers, dicts, or
        ``str.join`` still trigger module loading and binding.
        """
        kw_map = {k: v for k, v in call.kwargs if k is not None}
        name_arg = call.args[0] if call.args else kw_map.get("name")
        if name_arg is None or call.target is None:
            return False
        module_scope = getattr(func_obj.container_scope, "module", None)
        if _module_qualname(module_scope) not in self._DYNAMIC_IMPORT_QUALNAMES:
            return False
        func_ir = func_obj.alloc_site.stmt
        if getattr(func_ir, "name", None) != self._DYNAMIC_IMPORT_FUNCTION:
            return False

        state = solver.state
        name_ctx = state.get_variable(scope, context, name_arg)
        package_arg = call.args[1] if len(call.args) > 1 else kw_map.get("package")
        package_ctx = (
            state.get_variable(scope, context, package_arg) if package_arg is not None else None
        )
        alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.MODULE)
        target_var = state.get_variable(scope, context, call.target)
        resolved_names: set = set()
        reported_unresolved = False

        def _mark_unresolved() -> None:
            nonlocal reported_unresolved
            if reported_unresolved:
                return
            reported_unresolved = True
            solver.mark_semantic_incomplete(
                variables=(target_var,),
                kind=UnknownKind.UNKNOWN_BUILTIN.value,
                message="dynamic import target is not loaded; import_module result is unresolved",
            )
            unknown_obj = AbstractObject(
                context=context,
                alloc_site=AllocSite(call.call_site.statement, AllocKind.UNKNOWN),
            )
            solver.handle_new_points_to(
                target_var,
                scope,
                PointsToSet.singleton(unknown_obj, arena=state.arena),
            )

        def resolve_dynamic() -> None:
            name_pts = state.get_points_to(name_ctx)
            if name_pts.is_empty():
                return
            package_pts = state.get_points_to(package_ctx) if package_ctx is not None else None
            requested = sorted(
                {
                    obj.value
                    for obj in name_pts
                    if isinstance(obj, ConstantObject) and isinstance(obj.value, str) and obj.value
                }
            )
            saw_unresolved = any(
                not (isinstance(obj, ConstantObject) and isinstance(obj.value, str) and obj.value)
                for obj in name_pts
            )
            package_candidates = [None]
            if package_ctx is not None:
                pkgs = sorted(
                    {
                        obj.value
                        for obj in package_pts
                        if isinstance(obj, ConstantObject) and isinstance(obj.value, str)
                    }
                )
                if pkgs:
                    package_candidates = pkgs

            for req_name in requested:
                if req_name.startswith(".") and package_ctx is not None and package_pts.is_empty():
                    continue
                req_resolved = False
                for pkg in package_candidates:
                    qualified = self._qualify_dynamic_import(req_name, pkg, scope)
                    if qualified is None:
                        continue
                    solver._subscribe_sys_modules(scope, context, target_var, qualified)
                    key_entry = (qualified,)
                    if key_entry in resolved_names:
                        req_resolved = True
                        continue
                    module_ir = solver.resolve_module_by_name(qualified)
                    if module_ir is None:
                        continue
                    module_obj = solver.materialize_module(scope, context, module_ir, alloc_site)
                    resolved_names.add(key_entry)
                    solver.handle_new_points_to(
                        target_var, scope, PointsToSet.singleton(module_obj, arena=state.arena)
                    )
                    req_resolved = True
                if not req_resolved:
                    saw_unresolved = True

            if saw_unresolved:
                _mark_unresolved()

        watch_vars = (name_ctx, package_ctx) if package_ctx is not None else (name_ctx,)
        state.dependencies.subscribe(
            ("dynamic-import", scope, context, call, func_obj),
            watch_vars,
            resolve_dynamic,
        )
        solver.register_post_fixpoint_check(
            lambda: (
                solver.mark_semantic_incomplete(
                    variables=(target_var,),
                    kind=UnknownKind.UNKNOWN_BUILTIN.value,
                    message="dynamic import target is not loaded; import_module result is unresolved",
                )
                if not resolved_names and not reported_unresolved
                else None
            )
        )
        resolve_dynamic()
        return True

    def _handle_builtin_import_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
    ) -> bool:
        """Resolve ``__import__(name, globals=..., locals=..., fromlist=..., level=...)``."""
        kw_map = {k: v for k, v in call.kwargs if k is not None}
        name_arg = call.args[0] if call.args else kw_map.get("name")
        if name_arg is None or call.target is None:
            return False

        state = solver.state
        name_ctx = state.get_variable(scope, context, name_arg)
        fromlist_arg = call.args[3] if len(call.args) > 3 else kw_map.get("fromlist")
        fromlist_ctx = (
            state.get_variable(scope, context, fromlist_arg) if fromlist_arg is not None else None
        )
        level_arg = call.args[4] if len(call.args) > 4 else kw_map.get("level")
        level_ctx = state.get_variable(scope, context, level_arg) if level_arg is not None else None
        alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.MODULE)
        target_var = state.get_variable(scope, context, call.target)
        bound_modules: set = set()
        reported_unresolved = False

        def _mark_unresolved() -> None:
            nonlocal reported_unresolved
            if reported_unresolved:
                return
            reported_unresolved = True
            solver.mark_semantic_incomplete(
                variables=(target_var,),
                kind=UnknownKind.UNKNOWN_BUILTIN.value,
                message="dynamic __import__ target could not be resolved",
            )
            unknown_obj = AbstractObject(
                context=context,
                alloc_site=AllocSite(call.call_site.statement, AllocKind.UNKNOWN),
            )
            solver.handle_new_points_to(
                target_var,
                scope,
                PointsToSet.singleton(unknown_obj, arena=state.arena),
            )

        def resolve_builtin_import(*, allow_empty_optional: bool = False) -> None:
            name_pts = state.get_points_to(name_ctx)
            if name_pts.is_empty():
                return
            if (
                not allow_empty_optional
                and fromlist_ctx is not None
                and state.get_points_to(fromlist_ctx).is_empty()
            ):
                return
            if (
                not allow_empty_optional
                and level_ctx is not None
                and state.get_points_to(level_ctx).is_empty()
            ):
                return
            requested = sorted(
                {
                    obj.value
                    for obj in name_pts
                    if isinstance(obj, ConstantObject) and isinstance(obj.value, str) and obj.value
                }
            )
            saw_unresolved = any(
                not (isinstance(obj, ConstantObject) and isinstance(obj.value, str) and obj.value)
                for obj in name_pts
            )
            level = 0
            if level_ctx is not None:
                for obj in state.get_points_to(level_ctx):
                    if isinstance(obj, ConstantObject) and isinstance(obj.value, int):
                        level = max(0, obj.value)
                        break

            has_fromlist = False
            if fromlist_ctx is not None:
                for fl_obj in state.get_points_to(fromlist_ctx):
                    if isinstance(fl_obj, ConstantObject):
                        if fl_obj.value:
                            has_fromlist = True
                    elif isinstance(fl_obj, (ListObject, TupleObject)):
                        if not state.raw_field_points_to(fl_obj, elem()).is_empty():
                            has_fromlist = True
                        elif state.has_field(scope, context, fl_obj, key(0)) is not None:
                            has_fromlist = True

            for req_name in requested:
                rel_name = ("." * level + req_name) if level > 0 else req_name
                qualified = self._qualify_dynamic_import(rel_name, None, scope)
                if qualified is None:
                    saw_unresolved = True
                    continue
                target_name = qualified if has_fromlist else qualified.split(".", 1)[0]
                solver._subscribe_sys_modules(scope, context, target_var, target_name)
                leaf_ir = solver.resolve_module_by_name(qualified)
                if leaf_ir is None and target_name == qualified:
                    saw_unresolved = True
                    continue
                if leaf_ir is not None:
                    leaf_mod = solver.materialize_module(scope, context, leaf_ir, alloc_site)
                    if has_fromlist:
                        if leaf_mod not in bound_modules:
                            bound_modules.add(leaf_mod)
                            solver.handle_new_points_to(
                                target_var,
                                scope,
                                PointsToSet.singleton(leaf_mod, arena=state.arena),
                            )
                        continue
                top_ir = solver.resolve_module_by_name(target_name)
                if top_ir is None:
                    saw_unresolved = True
                    continue
                top_mod = solver.materialize_module(scope, context, top_ir, alloc_site)
                if top_mod not in bound_modules:
                    bound_modules.add(top_mod)
                    solver.handle_new_points_to(
                        target_var, scope, PointsToSet.singleton(top_mod, arena=state.arena)
                    )

            if saw_unresolved:
                _mark_unresolved()

        watch = [name_ctx]
        if fromlist_ctx is not None:
            watch.append(fromlist_ctx)
        if level_ctx is not None:
            watch.append(level_ctx)
        state.dependencies.subscribe(
            ("builtin-import", scope, context, call),
            tuple(watch),
            resolve_builtin_import,
        )
        solver.register_post_fixpoint_check(
            lambda: (
                resolve_builtin_import(allow_empty_optional=True),
                (
                    solver.mark_semantic_incomplete(
                        variables=(target_var,),
                        kind=UnknownKind.UNKNOWN_BUILTIN.value,
                        message="dynamic __import__ target could not be resolved",
                    )
                    if not bound_modules and not reported_unresolved
                    else None
                ),
            )
        )
        resolve_builtin_import()
        return True

    _BARE_DECORATOR_WRAPPERS = {
        "functools.lru_cache": "_wrap_lru_cache",
        "click.command": "_wrap_command",
        "click.group": "_wrap_group",
        "pytest.fixture": "_wrap_fixture",
        "tenacity.retry": "_wrap_retry",
        "typing_extensions.dataclass_transform": "_wrap_dataclass_transform",
        "attrs.define": "_wrap_attrs_cls",
        "attrs.frozen": "_wrap_attrs_cls",
        "attrs.mutable": "_wrap_attrs_cls",
        "attr.s": "_wrap_attrs_cls",
        "attr.attrs": "_wrap_attrs_cls",
        "attr.define": "_wrap_attrs_cls",
        "attr.frozen": "_wrap_attrs_cls",
        "attr.mutable": "_wrap_attrs_cls",
        "celery.shared_task": "_wrap_shared_task",
        "triton.jit": "_wrap_triton_jit",
        "torch.jit.ignore": "_wrap_ignore",
    }

    _BARE_METHOD_DECORATOR_WRAPPERS = {
        "click.Group.command": "_wrap_member_command",
        "click.Group.group": "_wrap_member_group",
        "typer.Typer.command": "_wrap_typer_command",
        "mcp.server.fastmcp.FastMCP.tool": "_wrap_tool",
        "celery.Celery.task": "_wrap_task",
    }

    def _dispatch_bare_decorator(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        callee_obj: "AbstractObject",
        wrap_callee_var: "Variable",
        *,
        on_retry,
    ) -> bool:
        """Invoke a wrapper helper when a configurable decorator is used bare (`@dec`)."""
        state = solver.state
        arg0_ctx = state.get_variable(scope, context, call.args[0])
        pts = state.get_points_to(arg0_ctx)
        if pts.is_empty():
            state.dependencies.subscribe(
                ("bare-decorator-arg0", scope, context, call, callee_obj),
                (arg0_ctx,),
                on_retry,
            )
            return True

        callable_types = (
            FunctionObject,
            MethodObject,
            ClassObject,
            BuiltinFunctionObject,
            BuiltinClassObject,
        )
        callables = [obj for obj in pts if isinstance(obj, callable_types)]
        if not callables:
            return False

        callable_arg = solver.variable_factory.make_variable(
            f"$bare_wrap_func@{call.call_site.short_id()}"
        )
        callable_arg_ctx = state.get_variable(scope, context, callable_arg)
        solver.handle_new_points_to(
            callable_arg_ctx,
            scope,
            PointsToSet.from_objects(callables, arena=state.arena),
        )
        key_token = ("bare-decorator-wrap", scope, context, call, callee_obj)
        if key_token not in solver._scheduled_optional_calls:
            solver._scheduled_optional_calls.add(key_token)
            solver.add_constraint(
                scope,
                context,
                CallConstraint(
                    callee=wrap_callee_var,
                    args=(callable_arg,),
                    kwargs=(),
                    target=call.target,
                    call_site=call.call_site,
                ),
            )
        return len(callables) == len(pts)

    def _handle_lru_cache_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        func_obj: FunctionObject,
    ) -> bool:
        """Handle bare decorator calls (e.g. ``@functools.lru_cache``, ``@click.command``)."""
        func_ir = func_obj.alloc_site.stmt
        wrapper_name = self._BARE_DECORATOR_WRAPPERS.get(func_ir.get_qualname())
        if wrapper_name is None:
            return False
        if len(call.args) != 1 or call.kwargs or (call.starred and call.starred[0]):
            return False
        mod_scope = getattr(func_obj.container_scope, "module", None)
        if mod_scope is None:
            return False

        state = solver.state
        wrap_global = state.get_variable(
            mod_scope, mod_scope.context, Variable(wrapper_name, VariableKind.GLOBAL)
        )
        wrap_local = solver.variable_factory.make_variable(
            f"$lru_wrap_callee@{call.call_site.short_id()}"
        )
        wrap_local_ctx = state.get_variable(scope, context, wrap_local)
        state._add_var_points_flow(wrap_global, wrap_local_ctx)
        return self._dispatch_bare_decorator(
            solver,
            scope,
            context,
            call,
            func_obj,
            wrap_local,
            on_retry=lambda: self._handle_function_call(solver, scope, context, call, func_obj),
        )

    def _handle_bare_method_decorator_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: MethodObject,
        holder_obj: AbstractObject,
    ) -> bool:
        """Handle bare bound-method decorators such as ``@cli.command`` and ``@mcp.tool``."""
        func_ir = method_obj.alloc_site.stmt
        wrapper_method = self._BARE_METHOD_DECORATOR_WRAPPERS.get(func_ir.get_qualname())
        if wrapper_method is None:
            return False
        if len(call.args) != 1 or call.kwargs or (call.starred and call.starred[0]):
            return False

        state = solver.state
        holder_var = solver.variable_factory.make_variable(
            f"$bare_holder@{call.call_site.short_id()}@{stable_token(holder_obj)}"
        )
        holder_var_ctx = state.get_variable(scope, context, holder_var)
        solver.handle_new_points_to(
            holder_var_ctx, scope, PointsToSet.singleton(holder_obj, arena=state.arena)
        )
        wrap_local = solver.variable_factory.make_variable(
            f"$bare_method_wrap@{call.call_site.short_id()}@{stable_token(holder_obj)}"
        )
        solver.add_constraint(
            scope,
            context,
            LoadConstraint(base=holder_var, field=attr(wrapper_method), target=wrap_local),
        )
        return self._dispatch_bare_decorator(
            solver,
            scope,
            context,
            call,
            method_obj,
            wrap_local,
            on_retry=lambda: self._handle_method_call(solver, scope, context, call, method_obj),
        )

    def _handle_fastapi_depends_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        func_obj: FunctionObject,
    ) -> bool:
        """Resolve ``fastapi.Depends`` / ``fastapi.Security`` across sync, async, and yield providers."""
        func_ir = func_obj.alloc_site.stmt
        if func_ir.get_qualname() not in {"fastapi.Depends", "fastapi.Security"}:
            return False

        kw_map = {k: v for k, v in call.kwargs if k is not None}
        dep_arg = call.args[0] if call.args else kw_map.get("dependency")
        if dep_arg is None:
            if call.target is not None:
                target_ctx = solver.state.get_variable(scope, context, call.target)
                none_obj = ConstantObject(
                    context,
                    AllocSite(call.call_site.statement, AllocKind.CONSTANT),
                    None,
                )
                solver.handle_new_points_to(
                    target_ctx,
                    scope,
                    PointsToSet.singleton(none_obj, arena=solver.state.arena),
                )
            return True

        state = solver.state
        dep_ctx = state.get_variable(scope, context, dep_arg)
        raw_res_var = solver.variable_factory.make_variable(
            f"$depends_raw@{call.call_site.short_id()}"
        )
        raw_res_ctx = state.get_variable(scope, context, raw_res_var)
        sig_callee_vars: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], "Variable"] = {}

        target_ctx = (
            state.get_variable(scope, context, call.target) if call.target is not None else None
        )

        def _required_injected_signature(
            dep_obj: "AbstractObject",
        ) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
            is_bound_method = isinstance(dep_obj, MethodObject)
            func_ir = None
            if isinstance(dep_obj, (FunctionObject, MethodObject)):
                stmt = getattr(dep_obj.alloc_site, "stmt", None)
                if isinstance(stmt, IRFunc):
                    func_ir = stmt
            if func_ir is None or not hasattr(func_ir, "args"):
                return (), ()
            fn_args = func_ir.args
            positional = list(getattr(fn_args, "posonlyargs", ())) + list(fn_args.args)
            first_user = 1 if is_bound_method else 0
            num_defaults = len(getattr(fn_args, "defaults", ()))
            req_pos_end = max(first_user, len(positional) - num_defaults)
            req_pos = tuple(p.arg for p in positional[first_user:req_pos_end])
            kwonly_args = list(getattr(fn_args, "kwonlyargs", ()))
            kw_defaults = list(getattr(fn_args, "kw_defaults", ()))
            req_kw = tuple(
                param.arg
                for idx, param in enumerate(kwonly_args)
                if idx >= len(kw_defaults) or kw_defaults[idx] is None
            )
            return req_pos, req_kw

        def _injected_param_var(param_name: str, kind_tag: str) -> "Variable":
            param_var = solver.variable_factory.make_variable(
                f"$depends_param@{call.call_site.short_id()}@{kind_tag}@{param_name}",
                VariableKind.TEMPORARY,
            )
            param_ctx = state.get_variable(scope, context, param_var)
            injected_obj = NativeObject(
                context=context,
                alloc_site=AllocSite(
                    f"<native:fastapi.Depends.{param_name}>",
                    AllocKind.NATIVE,
                ),
                access_path=f"fastapi.Depends.{param_name}",
            )
            solver.handle_new_points_to(
                param_ctx,
                scope,
                PointsToSet.singleton(injected_obj, arena=state.arena),
            )
            return param_var

        def forward_non_none_deps() -> None:
            deps = [
                obj
                for obj in state.get_points_to(dep_ctx)
                if not (isinstance(obj, ConstantObject) and obj.value is None)
            ]
            if not deps:
                return
            by_sig: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], List["AbstractObject"]] = {}
            for dep_obj in deps:
                by_sig.setdefault(_required_injected_signature(dep_obj), []).append(dep_obj)

            for sig_key, sig_deps in by_sig.items():
                dep_callee_var = sig_callee_vars.get(sig_key)
                if dep_callee_var is None:
                    sig_tag = f"sig{len(sig_callee_vars)}"
                    dep_callee_var = solver.variable_factory.make_variable(
                        f"$depends_callee@{call.call_site.short_id()}@{sig_tag}"
                    )
                    sig_callee_vars[sig_key] = dep_callee_var
                dep_callee_ctx = state.get_variable(scope, context, dep_callee_var)
                solver.handle_new_points_to(
                    dep_callee_ctx,
                    scope,
                    PointsToSet.from_objects(sig_deps, arena=state.arena),
                )
                key_token = ("fastapi-depends-call", scope, context, call, sig_key)
                if key_token not in solver._scheduled_optional_calls:
                    solver._scheduled_optional_calls.add(key_token)
                    req_pos, req_kw = sig_key
                    injected_pos = tuple(
                        _injected_param_var(name, f"pos{idx}") for idx, name in enumerate(req_pos)
                    )
                    injected_kw = tuple(
                        (name, _injected_param_var(name, f"kw{idx}"))
                        for idx, name in enumerate(req_kw)
                    )
                    solver.add_constraint(
                        scope,
                        context,
                        CallConstraint(
                            callee=dep_callee_var,
                            args=injected_pos,
                            kwargs=injected_kw,
                            target=raw_res_var,
                            call_site=call.call_site,
                        ),
                    )

        seen_raw: set = set()

        def forward_resolved_result() -> None:
            if target_ctx is None:
                return
            for obj in state.get_points_to(raw_res_ctx):
                if obj in seen_raw:
                    continue
                seen_raw.add(obj)
                if isinstance(obj, GeneratorObject):
                    yield_field = state.raw_field(scope, context, obj, elem())
                    state._add_var_points_flow(yield_field, target_ctx)
                elif isinstance(obj, CoroutineObject) or (
                    getattr(getattr(obj, "alloc_site", None), "kind", None) is AllocKind.COROUTINE
                ):
                    await_field = state.raw_field(scope, context, obj, attr("$await_result"))
                    state._add_var_points_flow(await_field, target_ctx)
                else:
                    solver.handle_new_points_to(
                        target_ctx, scope, PointsToSet.singleton(obj, arena=state.arena)
                    )

        state.dependencies.subscribe(
            ("fastapi-depends-arg", scope, context, call),
            (dep_ctx,),
            forward_non_none_deps,
            run_initial=True,
        )
        if target_ctx is not None:
            state.dependencies.subscribe(
                ("fastapi-depends-result", scope, context, call),
                (raw_res_ctx,),
                forward_resolved_result,
                run_initial=True,
            )
        return True

    _ASYNCIO_RUN_QUALNAMES = frozenset(
        {
            "asyncio.run",
            "asyncio.Runner.run",
            "asyncio.events.AbstractEventLoop.run_until_complete",
            "asyncio.events.BaseEventLoop.run_until_complete",
        }
    )

    def _handle_asyncio_run_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        func_obj: "AbstractObject",
    ) -> bool:
        """Await coroutine arguments passed to bundled ``asyncio.run`` / loop runners."""
        func_ir = getattr(func_obj.alloc_site, "stmt", None)
        if not isinstance(func_ir, IRFunc):
            return False
        if func_ir.get_qualname() not in self._ASYNCIO_RUN_QUALNAMES:
            return False
        coro_var = call.args[0] if call.args else None
        if coro_var is None:
            for kw_name, kw_var in call.kwargs:
                if kw_name in {"main", "coro", "future"}:
                    coro_var = kw_var
                    break
        if coro_var is None:
            return False
        solver.add_constraint(
            scope,
            context,
            AwaitConstraint(
                awaitable=coro_var,
                target=call.target,
                site=call.call_site.statement,
            ),
        )
        return True

    def _handle_threading_run_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: MethodObject,
        holder_obj: "AbstractObject",
    ) -> bool:
        """Dispatch ``threading.Thread.run`` per concrete Thread instance.

        Without receiver-isolated dispatch, ``Thread.start() -> self.run()``
        merges every ``Thread`` allocation into one 1-CFA call site and smears
        one thread's ``args``/``kwargs`` onto every other thread's ``target``.
        """
        func_ir = getattr(method_obj.alloc_site, "stmt", None)
        if not isinstance(func_ir, IRFunc):
            return False
        if func_ir.get_qualname() != "threading.Thread.run":
            return False
        if not isinstance(holder_obj, InstanceObject):
            return False
        if call.args or call.kwargs:
            return False

        run_key = (scope, context, call, holder_obj)
        if run_key in self._installed_thread_runs:
            return True
        self._installed_thread_runs.add(run_key)

        state = solver.state
        tok = stable_token(holder_obj)
        site_id = call.call_site.short_id()
        target_fn_var = solver.variable_factory.make_variable(
            f"$thread_target@{site_id}@{tok}", VariableKind.TEMPORARY
        )
        args_var = solver.variable_factory.make_variable(
            f"$thread_args@{site_id}@{tok}", VariableKind.TEMPORARY
        )
        kwargs_var = solver.variable_factory.make_variable(
            f"$thread_kwargs@{site_id}@{tok}", VariableKind.TEMPORARY
        )

        def wire_non_none(field_name: str, dst_var: Variable) -> None:
            raw_src = state.raw_field(scope, context, holder_obj, attr(field_name))
            dst_ctx = state.get_variable(scope, context, dst_var)
            guard = GuardNode(
                lambda _edge, pts: PointsToSet.from_objects(
                    (
                        obj
                        for obj in pts
                        if not (isinstance(obj, ConstantObject) and obj.value is None)
                    ),
                    arena=state.arena,
                )
            )
            state._add_points_flow_edge(
                PointerFlowEdge(state.normal_node(raw_src), guard, PointerFlowKind.NORMAL)
            )
            state._add_points_flow_edge(
                PointerFlowEdge(guard, state.normal_node(dst_ctx), PointerFlowKind.NORMAL)
            )

        wire_non_none("_target", target_fn_var)
        wire_non_none("_args", args_var)
        wire_non_none("_kwargs", kwargs_var)

        solver.add_constraint(
            scope,
            context,
            CallConstraint(
                callee=target_fn_var,
                args=(args_var,),
                kwargs=((None, kwargs_var),),
                target=call.target,
                call_site=call.call_site,
                starred=(True,),
            ),
        )
        return True

    def _handle_pkgutil_iter_modules(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        func_obj: "AbstractObject",
    ) -> bool:
        """Enumerate direct submodules for ``pkgutil.iter_modules(path, prefix)``."""
        if call.target is None:
            return False
        module_scope = getattr(func_obj.container_scope, "module", None)
        if _module_qualname(module_scope) not in self._PKGUTIL_QUALNAMES:
            return False
        func_ir = func_obj.alloc_site.stmt
        func_name = getattr(func_ir, "name", None)
        if func_name not in {"iter_modules", "walk_packages"}:
            return False

        state = solver.state
        kw_map = {k: v for k, v in call.kwargs if k is not None}
        path_arg = call.args[0] if call.args else kw_map.get("path")
        prefix_arg = call.args[1] if len(call.args) > 1 else kw_map.get("prefix")
        path_ctx = state.get_variable(scope, context, path_arg) if path_arg is not None else None
        prefix_ctx = (
            state.get_variable(scope, context, prefix_arg) if prefix_arg is not None else None
        )

        target_var = state.get_variable(scope, context, call.target)
        list_alloc = AllocSite(stmt=call.stmt, kind=AllocKind.LIST)
        result_list = ListObject(context, list_alloc)
        state._precise_container_objects.add(result_list)
        solver.handle_new_points_to(
            target_var, scope, PointsToSet.singleton(result_list, arena=state.arena)
        )
        emitted_entries: set = set()
        elem_field = state.get_field(scope, context, result_list, elem())
        idx_counter = [0]

        def resolve_iter_modules() -> bool:
            prefixes = [""]
            if prefix_ctx is not None:
                found_prefixes = sorted(
                    {
                        obj.value
                        for obj in state.get_points_to(prefix_ctx)
                        if isinstance(obj, ConstantObject) and isinstance(obj.value, str)
                    }
                )
                if found_prefixes:
                    prefixes = found_prefixes

            search_dirs: list = []
            if path_ctx is not None:
                for path_obj in state.get_points_to(path_ctx):
                    if path_obj in solver._module_for_path_list:
                        mod_obj = solver._module_for_path_list[path_obj]
                        mod_file = getattr(getattr(mod_obj, "ir", None), "filename", None)
                        if isinstance(mod_file, str):
                            search_dirs.append(Path(mod_file).parent)
                    if isinstance(path_obj, (ListObject, TupleObject)):
                        for f in (elem(), key(0)):
                            for p_const in state.raw_field_points_to(path_obj, f):
                                if isinstance(p_const, ConstantObject) and isinstance(
                                    p_const.value, str
                                ):
                                    p = Path(p_const.value)
                                    if p.is_dir():
                                        search_dirs.append(p)

            if not search_dirs:
                try:
                    from pyflow.analysis.alias.kcfa.world.world import World

                    ns_mgr = World().namespace_manager
                except Exception:
                    ns_mgr = None
                if ns_mgr is not None:
                    for pfx in prefixes:
                        pkg_name = pfx.rstrip(".")
                        if not pkg_name:
                            continue
                        res = ns_mgr.resolve_import(pkg_name)
                        if res is not None:
                            _, pkg_file = res
                            p = Path(pkg_file)
                            if p.name == "__init__.py" and p.parent.is_dir():
                                search_dirs.append(p.parent)

            seen_dirs = []
            for d in search_dirs:
                if d not in seen_dirs and d.is_dir():
                    seen_dirs.append(d)

            recursive = func_name == "walk_packages"
            discovered: list = []
            for pkg_dir in seen_dirs:
                for pfx in prefixes:
                    queue_dirs = [(pkg_dir, pfx)]
                    while queue_dirs and len(discovered) < 64:
                        cur_dir, cur_pfx = queue_dirs.pop(0)
                        try:
                            children = sorted(cur_dir.iterdir(), key=lambda x: x.name)
                        except OSError:
                            continue
                        for child in children:
                            if len(discovered) >= 64:
                                break
                            if (
                                child.is_file()
                                and child.suffix == ".py"
                                and child.name != "__init__.py"
                            ):
                                mod_stem = child.stem
                                if mod_stem.isidentifier():
                                    discovered.append((f"{cur_pfx}{mod_stem}", False))
                            elif (
                                child.is_dir()
                                and (child / "__init__.py").is_file()
                                and child.name.isidentifier()
                            ):
                                full_pkg = f"{cur_pfx}{child.name}"
                                discovered.append((full_pkg, True))
                                if recursive:
                                    queue_dirs.append((child, f"{full_pkg}."))

            for full_name, is_pkg in discovered:
                if (full_name, is_pkg) in emitted_entries:
                    continue
                emitted_entries.add((full_name, is_pkg))
                entry_idx = idx_counter[0]
                idx_counter[0] += 1
                tuple_obj = TupleObject(
                    context,
                    AllocSite(f"<pkgutil-entry:{full_name}:{entry_idx}>", AllocKind.TUPLE),
                )
                state._precise_container_objects.add(tuple_obj)
                finder_const = ConstantObject(
                    context,
                    AllocSite(f"<pkgutil-finder:{full_name}>", AllocKind.CONSTANT),
                    None,
                )
                name_const = ConstantObject(
                    context,
                    AllocSite(f"<pkgutil-modname:{full_name}>", AllocKind.CONSTANT),
                    full_name,
                )
                ispkg_const = ConstantObject(
                    context,
                    AllocSite(f"<pkgutil-ispkg:{full_name}>", AllocKind.CONSTANT),
                    is_pkg,
                )
                finder_pts = PointsToSet.singleton(finder_const, arena=state.arena)
                name_pts = PointsToSet.singleton(name_const, arena=state.arena)
                ispkg_pts = PointsToSet.singleton(ispkg_const, arena=state.arena)
                solver.handle_new_points_to(
                    state.get_field(scope, context, tuple_obj, key(0)), scope, finder_pts
                )
                solver.handle_new_points_to(
                    state.get_field(scope, context, tuple_obj, key(1)), scope, name_pts
                )
                solver.handle_new_points_to(
                    state.get_field(scope, context, tuple_obj, key(2)), scope, ispkg_pts
                )
                solver.handle_new_points_to(
                    state.get_field(scope, context, tuple_obj, elem()),
                    scope,
                    finder_pts.union(name_pts).union(ispkg_pts),
                )
                entry_pts = PointsToSet.singleton(tuple_obj, arena=state.arena)
                solver.handle_new_points_to(
                    state.get_field(scope, context, result_list, key(entry_idx)),
                    scope,
                    entry_pts,
                )
                solver.handle_new_points_to(elem_field, scope, entry_pts)
            return True

        watch = [c for c in (path_ctx, prefix_ctx) if c is not None]
        if watch:
            state.dependencies.subscribe(
                ("pkgutil-iter", scope, context, call, func_obj),
                tuple(watch),
                resolve_iter_modules,
            )
        return resolve_iter_modules()

    @staticmethod
    def _qualify_dynamic_import(name: str, package: Optional[str], scope: "Scope") -> Optional[str]:
        """Resolve an absolute or relative ``import_module`` name."""
        if not name.startswith("."):
            return name
        base = package
        if base is None:
            qualname = _module_qualname(scope) or ""
            base = qualname
            if base.endswith(".__init__"):
                base = base[: -len(".__init__")]
            elif "." in base:
                base = base.rsplit(".", 1)[0]
        dots = len(name) - len(name.lstrip("."))
        remainder = name.lstrip(".")
        parts = base.split(".") if base else []
        if dots - 1 > len(parts):
            return None
        if dots > 1:
            parts = parts[: len(parts) - (dots - 1)]
        if remainder:
            parts.append(remainder)
        return ".".join(part for part in parts if part)

    def _connect_call_return_target(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        ret_var: Ctx[Any],
    ) -> None:
        """Connect ``ret_var`` to ``call.target``, unwrapping bare stub ``_decorator`` closures."""
        target_var = solver.state.get_variable(scope, context, call.target)
        if not (
            call.target is not None
            and "_bare_decorated@" in call.target.name
            and len(call.args) == 1
        ):
            solver.state._add_var_points_flow(ret_var, target_var)
            return

        state = solver.state
        unwrap_var = solver.variable_factory.make_variable(
            f"$bare_dec_closure@{call.call_site.short_id()}"
        )
        unwrap_ctx = state.get_variable(scope, context, unwrap_var)
        seen_rets: set = set()

        def route_bare_decorator_return() -> None:
            passthrough: list = []
            wrappers: list = []
            for obj in state.get_points_to(ret_var):
                if obj in seen_rets:
                    continue
                seen_rets.add(obj)
                if (
                    isinstance(obj, FunctionObject)
                    and obj.ir.name == "_decorator"
                    and len(getattr(obj.ir.args, "args", ())) == 1
                ):
                    wrappers.append(obj)
                else:
                    passthrough.append(obj)
            if passthrough:
                solver.handle_new_points_to(
                    target_var, scope, PointsToSet.from_objects(passthrough, arena=state.arena)
                )
            if wrappers:
                solver.handle_new_points_to(
                    unwrap_ctx, scope, PointsToSet.from_objects(wrappers, arena=state.arena)
                )
                unwrap_key = ("bare-dec-closure-unwrap", scope, context, call)
                if unwrap_key not in solver._scheduled_optional_calls:
                    solver._scheduled_optional_calls.add(unwrap_key)
                    solver.add_constraint(
                        scope,
                        context,
                        CallConstraint(
                            callee=unwrap_var,
                            args=(call.args[0],),
                            kwargs=(),
                            target=call.target,
                            call_site=call.call_site,
                        ),
                    )

        state.dependencies.subscribe(
            ("bare-dec-return-route", scope, context, call, ret_var),
            (ret_var,),
            route_bare_decorator_return,
            run_initial=True,
        )

    @staticmethod
    def _connect_raised_exception(
        solver, caller_scope, caller_context, callee_scope, callee_context
    ):
        """Flow explicit exceptions from an analyzed callee into its caller."""
        callee_raised = solver.variable_factory.make_variable(
            "$raised_exception", VariableKind.TEMPORARY
        )
        callee_raised_var = solver.state.get_variable(callee_scope, callee_context, callee_raised)
        caller_caught = solver.variable_factory.make_variable(
            "$caught_exception", VariableKind.TEMPORARY
        )
        caller_caught_var = solver.state.get_variable(caller_scope, caller_context, caller_caught)
        solver.state._add_var_points_flow(callee_raised_var, caller_caught_var)

        caller_ir = getattr(caller_scope, "stmt", None)
        callee_ir = getattr(callee_scope, "stmt", None)
        scope_mgr = getattr(solver.state, "scope_manager", None)
        if caller_ir is not None and scope_mgr is not None:
            caller_has_catch = any(
                isinstance(st, IRCatchException) for st in scope_mgr.get_ir(caller_ir, "ir") or ()
            )
            if not caller_has_catch:
                caller_raised = solver.variable_factory.make_variable(
                    "$raised_exception", VariableKind.TEMPORARY
                )
                caller_raised_var = solver.state.get_variable(
                    caller_scope, caller_context, caller_raised
                )
                solver.state._add_var_points_flow(callee_raised_var, caller_raised_var)

        callee_caught = solver.variable_factory.make_variable(
            "$caught_exception", VariableKind.TEMPORARY
        )
        has_bare_raise = False
        if callee_ir is not None and scope_mgr is not None:
            for st in scope_mgr.get_ir(callee_ir, "ir") or ():
                if isinstance(st, IRRaise) and st.exc is None:
                    has_bare_raise = True
                    break
        if has_bare_raise:
            callee_caught_var = solver.state.get_variable(
                callee_scope, callee_context, callee_caught
            )
            solver.state._add_var_points_flow(caller_caught_var, callee_caught_var)

    def _handle_method_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "MethodObject",
    ) -> bool:
        # logger.info(f"Handling method call: {call.call_site} -> {method_obj.alloc_site.stmt.get_qualname()}")

        if not isinstance(method_obj, MethodObject):
            logger.info(f"is not method object, {type(method_obj)} got!")
            return False

        func_ir: IRFunc = method_obj.alloc_site.stmt
        assert isinstance(
            func_ir, IRFunc
        ), f"MethodObject alloc site stmt should be IRFunc, {type(func_ir)} got!"
        if func_ir.is_static_method:
            return self._handle_function_call(solver, scope, context, call, method_obj)

        if func_ir.is_class_method:
            holder_obj = method_obj.class_obj
        else:
            holder_obj = method_obj.instance_obj
            if holder_obj is None:
                if call.callee.name.startswith(
                    (
                        "$optional_callee@fstr_",
                        "$optional_callee@protocol_",
                        "$optional_callee@truth_",
                        "$optional_callee@binop:",
                        "$optional_callee@rbinop:",
                        "$optional_callee@unaryop:",
                        "$optional_callee@getitem:",
                        "$optional_callee@setitem:",
                        "$optional_callee@delitem:",
                        "$optional_callee@iter:",
                        "$optional_callee@next:",
                        "$optional_callee@enter:",
                        "$optional_callee@exit:",
                    )
                ):
                    return True
                return self._handle_function_call(solver, scope, context, call, method_obj)

        if not holder_obj:
            logger.info(f"No holder got in {method_obj}")
            return False

        if self._defer_unpack_dependent_call(
            solver,
            scope,
            context,
            call,
            method_obj,
            lambda: self._handle_method_call(solver, scope, context, call, method_obj),
        ):
            return True

        if isinstance(holder_obj, ClassObject) and func_ir.get_qualname() in {
            "abc.ABCMeta.register",
            "abc.ABC.register",
        }:
            solver._opaque_isinstance_classes.add(holder_obj)

        if self._handle_bare_method_decorator_call(
            solver, scope, context, call, method_obj, holder_obj
        ):
            return True

        if self._handle_asyncio_run_call(solver, scope, context, call, method_obj):
            return True

        if self._handle_threading_run_call(solver, scope, context, call, method_obj, holder_obj):
            return True

        self_var = solver.state.get_variable(
            scope,
            context,
            solver.variable_factory.make_variable(
                f"$self@{call.call_site.short_id()}@{stable_token(holder_obj)}"
            ),
        )
        solver.handle_new_points_to(
            self_var, scope, PointsToSet.singleton(holder_obj, arena=solver.state.arena)
        )

        binding = self._validate_call(solver, scope, context, func_ir, call, leading_positional=1)
        if binding.definitely_invalid:
            return True

        args = tuple(
            (solver.state.get_variable(scope, context, arg), is_starred)
            for arg, is_starred in call.iter_args()
        )
        kwargs = tuple(
            (name, solver.state.get_variable(scope, context, arg)) for name, arg in call.kwargs
        )

        call_context = solver.context_selector.select_call_context(
            call.call_site,
            context,
            holder_obj,
            params=argument_source_signature(args, kwargs, receiver=holder_obj),
        )

        if self._try_closed_summary_call(
            solver=solver,
            scope=scope,
            context=context,
            call=call,
            callable_obj=method_obj,
            func_ir=func_ir,
            call_context=call_context,
            self_var=self_var,
        ):
            return True

        logger.debug(f"Handling function call: {call.call_site} -> {method_obj.alloc_site.stmt}")

        definition_scope = method_obj.container_scope
        # A bound receiver is an argument, not an additional context policy.
        # Keeping it in Scope.obj implicitly adds object sensitivity even to
        # 0-CFA, and recursive allocations then duplicate the entire body.
        # Receiver-sensitive policies already encode it in call_context.
        body_obj = self._body_function(method_obj)
        callee_scope = Scope.new(
            body_obj,
            definition_scope.module,
            call_context,
            func_ir,
            definition_scope,
        )
        assert holder_obj

        if func_ir.is_class_method:
            call_kind = CallKind.CLASS
        else:
            call_kind = CallKind.INSTANCE
        call_edge = CallEdge(
            kind=call_kind, callsite=Ctx(context, scope, call.call_site), callee=callee_scope
        )
        # if self.state.call_graph.has_edge(edge):
        #     return False

        self._dispatch_closure(solver, method_obj, call_context, scope, callee_scope)

        self._install_parameter_flows(
            solver,
            method_obj,
            call,
            scope,
            callee_scope,
            context,
            call_context,
            self_var,
        )

        self._analyze_function_body(solver, body_obj, func_ir, callee_scope, call_context, call)

        if call.target:
            ret = solver.variable_factory.make_variable("$return", VariableKind.TEMPORARY)
            ret_var = solver.state.get_variable(callee_scope, call_context, ret)
            self._connect_call_return_target(solver, scope, context, call, ret_var)

        self._connect_raised_exception(solver, scope, context, callee_scope, call_context)

        solver.state.call_graph.add_edge(call_edge)
        logger.debug(f"Adding call edge: {call_edge}")

        # Debug monitoring: record call edge creation
        if solver._debug_monitor and solver._debug_monitor.enabled:
            caller_name = str(
                scope.stmt.get_qualname() if hasattr(scope.stmt, "get_qualname") else scope.stmt
            )
            callee_name = str(
                call_edge.callee.stmt.get_qualname()
                if hasattr(call_edge.callee.stmt, "get_qualname")
                else call_edge.callee.stmt
            )
            solver._debug_monitor.record_call_edge_created(
                caller=caller_name,
                callee=callee_name,
                call_site=str(call.call_site),
                callee_type="method",
            )

        return True

    @staticmethod
    def _body_function(func_obj):
        if isinstance(func_obj, MethodObject) and func_obj.instance_obj is not None:
            return func_obj.inherit_into(func_obj.class_obj)
        return func_obj

    def _handle_function_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        func_obj: "AbstractObject",
    ) -> bool:
        """Handle function call: analyze function body with parameter bindings.
        1. Selects calling context
        2. Translates function body to constraints
        3. Generates parameter passing constraints
        4. Connects return value to caller
        5. Adds call edge to call graph
        """
        # logger.info(f"Handling function call: {call.call_site} -> {func_obj.alloc_site.stmt}")

        if not isinstance(func_obj, FunctionObject):
            logger.info(f"is not function object, {type(func_obj)} got!")
            return False

        if self._handle_dynamic_import_call(solver, scope, context, call, func_obj):
            return True

        if self._handle_pkgutil_iter_modules(solver, scope, context, call, func_obj):
            return True

        if self._handle_lru_cache_call(solver, scope, context, call, func_obj):
            return True

        if self._handle_fastapi_depends_call(solver, scope, context, call, func_obj):
            return True

        if self._handle_asyncio_run_call(solver, scope, context, call, func_obj):
            return True

        if self._defer_unpack_dependent_call(
            solver,
            scope,
            context,
            call,
            func_obj,
            lambda: self._handle_function_call(solver, scope, context, call, func_obj),
        ):
            return True

        func_ir: IRFunc = func_obj.alloc_site.stmt
        if (
            call.callee.name.startswith(
                (
                    "$optional_callee@fstr_",
                    "$optional_callee@protocol_",
                    "$optional_callee@truth_",
                )
            )
            and not getattr(func_ir, "is_static_method", False)
            and func_ir.args.args
            and func_ir.args.args[0].arg == "self"
        ):
            return True

        binding = self._validate_call(solver, scope, context, func_ir, call)
        if binding.definitely_invalid:
            return True

        args = tuple(
            (solver.state.get_variable(scope, context, arg), is_starred)
            for arg, is_starred in call.iter_args()
        )
        kwargs = tuple(
            (name, solver.state.get_variable(scope, context, arg)) for name, arg in call.kwargs
        )

        call_context = solver.context_selector.select_call_context(
            call.call_site,
            context,
            None,  # No receiver ffor regular functions
            params=argument_source_signature(args, kwargs),
        )

        if self._try_closed_summary_call(
            solver=solver,
            scope=scope,
            context=context,
            call=call,
            callable_obj=func_obj,
            func_ir=func_ir,
            call_context=call_context,
            self_var=None,
        ):
            return True

        logger.debug(f"Handling function call: {call.call_site} -> {func_obj.alloc_site.stmt}")

        definition_scope = func_obj.container_scope
        callee_scope = Scope.new(
            func_obj,
            definition_scope.module,
            call_context,
            func_ir,
            definition_scope,
        )
        call_kind = CallKind.STATIC if func_ir.is_static_method else CallKind.FUNCTION
        call_edge = CallEdge(
            kind=call_kind, callsite=Ctx(context, scope, call.call_site), callee=callee_scope
        )
        # if self.state.call_graph.has_edge(edge):
        #     return False

        self._dispatch_closure(solver, func_obj, call_context, scope, callee_scope)

        self._install_parameter_flows(
            solver,
            func_obj,
            call,
            scope,
            callee_scope,
            context,
            call_context,
        )

        self._analyze_function_body(solver, func_obj, func_ir, callee_scope, call_context, call)

        if call.target:
            ret = solver.variable_factory.make_variable("$return", VariableKind.TEMPORARY)
            ret_var = solver.state.get_variable(callee_scope, call_context, ret)
            target_var = solver.state.get_variable(scope, context, call.target)
            if solver.config.verbose:
                logger.info(f"[RETURN] Connecting return: {ret_var} -> {target_var}")
                logger.info(
                    f"  Callee scope: {callee_scope.stmt.get_qualname() if hasattr(callee_scope.stmt, 'get_qualname') else callee_scope.stmt}, context={call_context}"
                )
                logger.info(
                    f"  Caller scope (input): {scope.stmt.get_qualname() if hasattr(scope.stmt, 'get_qualname') else scope.stmt}, context={context}"
                )
                logger.info(
                    f"  Target var scope (result): {target_var.scope.stmt.get_qualname() if hasattr(target_var.scope.stmt, 'get_qualname') else target_var.scope.stmt}, context={target_var.context}"
                )
                logger.info(f"  Call target var: {call.target.name}, kind={call.target.kind}")
            self._connect_call_return_target(solver, scope, context, call, ret_var)

        self._connect_raised_exception(solver, scope, context, callee_scope, call_context)

        solver.state.call_graph.add_edge(call_edge)
        logger.debug(f"Adding call edge: {call_edge}")

        # Debug monitoring: record call edge creation
        if solver._debug_monitor and solver._debug_monitor.enabled:
            caller_name = str(
                scope.stmt.get_qualname() if hasattr(scope.stmt, "get_qualname") else scope.stmt
            )
            callee_name = str(
                call_edge.callee.stmt.get_qualname()
                if hasattr(call_edge.callee.stmt, "get_qualname")
                else call_edge.callee.stmt
            )
            solver._debug_monitor.record_call_edge_created(
                caller=caller_name,
                callee=callee_name,
                call_site=str(call.call_site),
                callee_type="function",
            )

        return True

    @staticmethod
    def _match_closed_call_args(
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        func_ir: IRFunc,
        call: "CallConstraint",
        self_var: Optional["Ctx[Variable]"],
    ):
        if any(call.starred) or any(name is None for name, _ in call.kwargs):
            return None
        func_args = getattr(func_ir, "args", None)
        if func_args is None:
            return () if not call.args and not call.kwargs and self_var is None else None
        if func_args.vararg is not None or func_args.kwarg is not None:
            return None
        posonly = tuple(getattr(func_args, "posonlyargs", ()) or ())
        regular = tuple(getattr(func_args, "args", ()) or ())
        kwonly = tuple(getattr(func_args, "kwonlyargs", ()) or ())
        pos_params = posonly + regular
        total_params = len(pos_params) + len(kwonly)

        pos_supplied = []
        if self_var is not None:
            pos_supplied.append(self_var)
        for arg in call.args:
            pos_supplied.append(solver.state.get_variable(scope, context, arg))
        if len(pos_supplied) > len(pos_params):
            return None

        matched = [None] * total_params
        for idx, val in enumerate(pos_supplied):
            matched[idx] = val

        pos_kw_map = {param.arg: len(posonly) + idx for idx, param in enumerate(regular)}
        kwonly_map = {param.arg: len(pos_params) + idx for idx, param in enumerate(kwonly)}
        for kw_name, kw_arg in call.kwargs:
            if kw_name in pos_kw_map:
                target_idx = pos_kw_map[kw_name]
                if matched[target_idx] is not None:
                    return None
                matched[target_idx] = solver.state.get_variable(scope, context, kw_arg)
            elif kw_name in kwonly_map:
                target_idx = kwonly_map[kw_name]
                if matched[target_idx] is not None:
                    return None
                matched[target_idx] = solver.state.get_variable(scope, context, kw_arg)
            else:
                return None

        if any(slot is None for slot in matched):
            return None
        return tuple(matched)

    def _try_closed_summary_call(
        self,
        *,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        callable_obj: "FunctionObject",
        func_ir: IRFunc,
        call_context: "AbstractContext",
        self_var: Optional["Ctx[Variable]"],
    ) -> bool:
        if not getattr(solver.config, "modular_summaries", True):
            return False
        definition_scope = callable_obj.container_scope
        def_module_ir = getattr(getattr(definition_scope, "module", None), "stmt", None)
        if (
            def_module_ir is None
            or def_module_ir in solver._active_scc
            or def_module_ir in solver._non_closable_modules
            or def_module_ir not in solver._hydrated_summaries
        ):
            return False

        matched_vars = self._match_closed_call_args(solver, scope, context, func_ir, call, self_var)
        if matched_vars is None:
            return False

        summary = solver._closed_function_summaries.get(func_ir)
        if summary is None:
            if solver.ir_translator is None:
                return False
            old_scope = solver.ir_translator._current_scope
            solver.ir_translator._current_scope = func_ir
            try:
                body_constraints = solver.ir_translator.translate_function(func_ir)
            except Exception:
                return False
            finally:
                solver.ir_translator._current_scope = old_scope

            from ..module_analysis import compute_closed_function_summary

            empty_ctx = (
                solver.context_selector.empty_context() if solver.context_selector else context
            )
            summary = compute_closed_function_summary(
                func_ir,
                body_constraints,
                index_sensitive=solver.config.index_sensitive,
                scope_manager=solver.state.scope_manager,
                arena=solver.state.arena,
                empty_context=empty_ctx,
            )
            solver._closed_function_summaries[func_ir] = summary

        if not summary.summary_closed:
            return False

        body_obj = self._body_function(callable_obj) if self_var is not None else callable_obj
        callee_scope = Scope.new(
            body_obj,
            definition_scope.module,
            call_context,
            func_ir,
            definition_scope,
        )
        if func_ir.is_static_method:
            call_kind = CallKind.STATIC
        elif self_var is not None and func_ir.is_class_method:
            call_kind = CallKind.CLASS
        elif self_var is not None:
            call_kind = CallKind.INSTANCE
        else:
            call_kind = CallKind.FUNCTION

        call_edge = CallEdge(
            kind=call_kind,
            callsite=Ctx(context, scope, call.call_site),
            callee=callee_scope,
        )
        if call.target is not None:
            target_var = solver.state.get_variable(scope, context, call.target)
            for param_idx in summary.param_to_return:
                solver.state._add_var_points_flow(matched_vars[param_idx], target_var)
            if summary.return_objects is not None and not summary.return_objects.is_empty():
                solver.handle_new_points_to(target_var, scope, summary.return_objects)

        solver.state.call_graph.add_edge(call_edge)
        if solver._debug_monitor and solver._debug_monitor.enabled:
            caller_name = str(
                scope.stmt.get_qualname() if hasattr(scope.stmt, "get_qualname") else scope.stmt
            )
            callee_name = str(
                call_edge.callee.stmt.get_qualname()
                if hasattr(call_edge.callee.stmt, "get_qualname")
                else call_edge.callee.stmt
            )
            solver._debug_monitor.record_call_edge_created(
                caller=caller_name,
                callee=callee_name,
                call_site=str(call.call_site),
                callee_type="method" if self_var is not None else "function",
            )
        return True

    @staticmethod
    def _defer_unpack_dependent_call(
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        callee_obj: "AbstractObject",
        retry,
    ) -> bool:
        """Retry argument binding whenever a ``*``/``**`` source grows.

        A callee can become known before its unpacking sources.  Treating an
        empty source as an unknown iterable activates infeasible calls and
        makes binding depend on worklist order.  Subscriptions are retained
        after the first retry so later source alternatives are processed too.
        """
        sources = [
            solver.state.get_variable(scope, context, argument)
            for argument, is_starred in call.iter_args()
            if is_starred
        ]
        sources.extend(
            solver.state.get_variable(scope, context, argument)
            for name, argument in call.kwargs
            if name is None
        )
        if not sources:
            return False
        key = ("unpack-call", scope, context, call, callee_obj)
        solver.state.dependencies.subscribe(key, sources, retry)
        return any(solver.state.get_points_to(source).is_empty() for source in sources)

    def _dispatch_closure(
        self,
        solver: "PointerSolver",
        callee_obj: "FunctionObject",
        call_context: "AbstractContext",
        scope: "Scope",
        callee_scope: "Scope",
    ):
        """Dispatch closure: dispatch closure variables to the callee."""
        state = solver.state

        cell_vars = state.get_cell_vars(callee_obj)
        for name, var in cell_vars.items():
            target_var = state.get_variable(
                callee_scope, call_context, solver.variable_factory.make_variable(name)
            )
            state._add_var_points_flow(var, target_var)

        nonlocal_vars = state.get_nonlocal_vars(callee_obj)
        for name, var in nonlocal_vars.items():
            if var is not None:
                state.set_variable(callee_scope, call_context, var.content, var)

        global_vars = state.get_global_vars(callee_obj)
        for name, var in global_vars.items():
            definition_module = callee_obj.container_scope.module
            captured = state.get_variable(
                definition_module,
                definition_module.context,
                solver.variable_factory.make_variable(name, VariableKind.GLOBAL),
            )
            state.set_variable(callee_scope, call_context, captured.content, captured)

    @staticmethod
    def _known_star_lengths(state, source_var: "Ctx[Variable]"):
        return star_lengths(state, source_var)

    @staticmethod
    def _mapping_key_sets(state, source_var: "Ctx[Variable]"):
        return mapping_key_hints(state, source_var)

    def _expanded_argument(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        source: "Variable",
        label: str,
        fields,
    ) -> "Ctx[Variable]":
        target = solver.variable_factory.make_variable(
            f"$expand@{call.call_site.short_id()}@{label}",
            VariableKind.TEMPORARY,
        )
        for field in fields:
            solver.add_constraint(
                scope,
                context,
                LoadConstraint(base=source, field=field, target=target),
            )
        return solver.state.get_variable(scope, context, target)

    def _install_parameter_flows(
        self,
        solver: "PointerSolver",
        callee_obj: "FunctionObject",
        call: "CallConstraint",
        scope: "Scope",
        callee_scope: "Scope",
        context: "AbstractContext",
        call_context: "AbstractContext",
        self_var: Optional["Ctx[Variable]"] = None,
    ) -> None:
        """Install flows for a call already accepted by ``bind_arguments``."""
        state = solver.state

        method_obj = callee_obj
        func_ir: IRFunc = method_obj.alloc_site.stmt
        func_name = func_ir.get_qualname()

        if hasattr(func_ir, "args"):
            func_args = func_ir.args
            positional_params = []
            if hasattr(func_args, "posonlyargs") and func_args.posonlyargs:
                positional_params.extend(func_args.posonlyargs)
            if func_args.args:
                positional_params.extend(func_args.args)

            arg_vars = []
            # Parallel to ``arg_vars``: True when the value is a speculative
            # expansion of an ``*args`` source whose length is unknown.  Such a
            # value may occupy the slot, but it must not preempt a known
            # ``**kwargs`` binding for the same parameter.
            arg_uncertain = []
            if self_var is not None:
                arg_vars.append(self_var)
                arg_uncertain.append(False)
            starred_sources = []
            uncertain_star_values = []
            plain_after_uncertain_star = []
            saw_uncertain_star = False
            raw_args = tuple(call.iter_args())
            for source_index, (source, is_starred) in enumerate(raw_args):
                source_var = state.get_variable(scope, context, source)
                if not is_starred:
                    arg_vars.append(source_var)
                    arg_uncertain.append(saw_uncertain_star)
                    if saw_uncertain_star:
                        plain_after_uncertain_star.append(source_var)
                    continue
                known_lengths = self._known_star_lengths(state, source_var)
                future_plain = sum(
                    not later_starred for _, later_starred in raw_args[source_index + 1 :]
                )
                positional_room = max(
                    0,
                    len(positional_params) - len(arg_vars) - future_plain,
                )
                if known_lengths is None:
                    saw_uncertain_star = True
                    expansion_count = positional_room
                else:
                    expansion_count = max(known_lengths, default=0)
                    if not func_args.vararg:
                        expansion_count = min(expansion_count, positional_room)
                for item_index in range(expansion_count):
                    fields = [key(item_index)]
                    if known_lengths is None:
                        fields.append(elem())
                    arg_vars.append(
                        self._expanded_argument(
                            solver,
                            scope,
                            context,
                            call,
                            source,
                            f"star{source_index}:{item_index}",
                            fields,
                        )
                    )
                    arg_uncertain.append(known_lengths is None)
                starred_sources.append((source_index, source, known_lengths))

                if known_lengths is None:
                    uncertain_star_values.append(
                        self._expanded_argument(
                            solver,
                            scope,
                            context,
                            call,
                            source,
                            f"star{source_index}:any-position",
                            (elem(),),
                        )
                    )

            # Unknown unpacking may occupy any remaining positional slot.  The
            # following plain arguments consequently also have multiple valid
            # alignments.  Join all feasible formal flows instead of selecting
            # one flattened sequence.
            first_user_param = 1 if self_var is not None else 0
            uncertain_positional_values = [
                *uncertain_star_values,
                *plain_after_uncertain_star,
            ]
            for param in positional_params[first_user_param:]:
                param_var = state.get_variable(
                    callee_scope,
                    call_context,
                    solver.variable_factory.make_variable(param.arg),
                )
                for possible_value in uncertain_positional_values:
                    state._add_var_points_flow(possible_value, param_var)

            kwarg_vars = {}
            dstar_sources = []
            for keyword_index, (name, source) in enumerate(call.kwargs):
                source_var = state.get_variable(scope, context, source)
                if name is None:
                    dstar_sources.append((keyword_index, source, source_var))
                else:
                    kwarg_vars[name] = source_var

            keyword_parameters = [*positional_params, *func_args.kwonlyargs]
            maybe_dstar_params = set()
            dstar_source_entries = (
                [
                    (source, source_var, self._mapping_key_sets(state, source_var))
                    for _, source, source_var in dstar_sources
                ]
                if dstar_sources
                else ()
            )
            for param in keyword_parameters:
                param_name = param.arg
                if param_name in kwarg_vars or not dstar_sources:
                    continue
                maybe_dstar_params.add(param_name)
                target = solver.variable_factory.make_variable(
                    f"$dstar@{call.call_site.short_id()}@{param_name}",
                    VariableKind.TEMPORARY,
                )
                target_ctx = state.get_variable(scope, context, target)
                for source, source_var, key_sets in dstar_source_entries:
                    solver.add_constraint(
                        scope,
                        context,
                        LoadConstraint(base=source, field=key(param_name), target=target),
                    )
                    if key_sets is not None and any(param_name in keys for keys in key_sets):
                        continue
                    solver.add_constraint(
                        scope,
                        context,
                        LoadConstraint(base=source, field=elem_only(), target=target),
                    )
                    seen_non_precise: Set[Any] = set()

                    def forward_imprecise_dstar(
                        src_var: "Ctx[Variable]" = source_var,
                        tgt_ctx: "Ctx[Variable]" = target_ctx,
                        seen: Set[Any] = seen_non_precise,
                    ) -> None:
                        for src_obj in state.get_points_to(src_var):
                            if src_obj in seen:
                                continue
                            if (
                                isinstance(src_obj, DictObject)
                                and src_obj in state._precise_container_objects
                            ):
                                continue
                            seen.add(src_obj)
                            if isinstance(src_obj, NativeObject):
                                solver.handle_new_points_to(
                                    tgt_ctx,
                                    scope,
                                    PointsToSet.singleton(src_obj.child("*"), arena=state.arena),
                                )
                            elif isinstance(src_obj, DictViewObject):
                                state._add_var_points_flow(
                                    state.raw_field(scope, context, src_obj.instance, elem()),
                                    tgt_ctx,
                                )
                            else:
                                state._add_var_points_flow(
                                    state.raw_field(scope, context, src_obj, elem()),
                                    tgt_ctx,
                                )
                                state._add_var_points_flow(
                                    state.raw_field(scope, context, src_obj, value()),
                                    tgt_ctx,
                                )

                    state.dependencies.subscribe(
                        ("dstar-param-fallback", scope, context, call, source_var, param_name),
                        (source_var,),
                        forward_imprecise_dstar,
                        run_initial=True,
                    )
                kwarg_vars[param_name] = target_ctx

            positional_defaults = {}
            if func_args.defaults:
                first_default_idx = len(positional_params) - len(func_args.defaults)
                for idx, default_expr in enumerate(func_args.defaults):
                    param = positional_params[first_default_idx + idx]
                    positional_defaults[param.arg] = (default_expr, first_default_idx + idx)

            def _bind_positional_default(name: str, target_var: "Ctx[Variable]") -> bool:
                default_entry = positional_defaults.get(name)
                if default_entry is None:
                    return False
                default_expr, default_idx = default_entry
                def_scope = callee_obj.container_scope
                default_ctx = self._materialize_default(
                    solver=solver,
                    func_ir=func_ir,
                    def_scope=def_scope,
                    def_context=def_scope.context,
                    param_name=name,
                    default_index=default_idx,
                    default_expr=default_expr,
                    callee_obj=callee_obj,
                )
                state._add_var_points_flow(default_ctx, target_var)
                return True

            # Track which parameters have been bound
            arg_index = 0
            consumed_kwargs = set()  # Track which keyword arguments have been matched

            # 1. Handle positional-only parameters (Python 3.8+)
            # These can ONLY be filled by positional arguments, not keywords
            if hasattr(func_args, "posonlyargs") and func_args.posonlyargs:
                for param in func_args.posonlyargs:
                    param_name = param.arg
                    param_var = state.get_variable(
                        callee_scope,
                        call_context,
                        solver.variable_factory.make_variable(param_name),
                    )

                    if arg_index < len(arg_vars):
                        # Bind positional argument to parameter
                        state._add_var_points_flow(arg_vars[arg_index], param_var)
                        if arg_uncertain[arg_index]:
                            if param_name in kwarg_vars:
                                state._add_var_points_flow(kwarg_vars[param_name], param_var)
                            _bind_positional_default(param_name, param_var)
                        arg_index += 1
                    elif not _bind_positional_default(param_name, param_var):
                        solver._unknown_tracker.record(
                            UnknownKind.MISSING_ARGUMENT,
                            str(call.call_site),
                            f"Required positional-only parameter {param_name} not provided",
                            context=func_name,
                        )

            # 2. Handle regular positional/keyword parameters
            # These can be filled by either positional OR keyword arguments
            if func_args.args:
                for param_idx, param in enumerate(func_args.args):
                    param_name = param.arg
                    param_var = state.get_variable(
                        callee_scope,
                        call_context,
                        solver.variable_factory.make_variable(param_name),
                    )

                    # Python assigns positional arguments first.  A simultaneous
                    # keyword was rejected by the pre-call binder as a duplicate.
                    if arg_index < len(arg_vars):
                        # Bind positional argument to parameter
                        state._add_var_points_flow(arg_vars[arg_index], param_var)
                        if arg_uncertain[arg_index]:
                            if param_name in kwarg_vars:
                                # An unknown-length ``*args`` may or may not reach
                                # this slot; the explicit keyword remains feasible.
                                state._add_var_points_flow(kwarg_vars[param_name], param_var)
                                consumed_kwargs.add(param_name)
                            if param_name not in kwarg_vars or param_name in maybe_dstar_params:
                                _bind_positional_default(param_name, param_var)
                        arg_index += 1
                    elif param_name in kwarg_vars:
                        # Bind keyword argument to parameter
                        state._add_var_points_flow(kwarg_vars[param_name], param_var)
                        consumed_kwargs.add(param_name)
                        if param_name in maybe_dstar_params:
                            _bind_positional_default(param_name, param_var)
                    elif not _bind_positional_default(param_name, param_var):
                        # Missing required parameter - this is an error in real Python
                        solver._unknown_tracker.record(
                            UnknownKind.MISSING_ARGUMENT,
                            str(call.call_site),
                            f"Required parameter {param_name} not provided",
                            context=func_name,
                        )

            # 3. Handle *args (vararg) - collects remaining positional arguments
            if func_args.vararg:
                vararg_name = func_args.vararg.arg
                vararg_var = state.get_variable(
                    callee_scope, call_context, solver.variable_factory.make_variable(vararg_name)
                )

                # Create a tuple object to hold the varargs
                vararg_alloc = AllocSite(f"{call.call_site}:*args", AllocKind.TUPLE)
                vararg_tuple_obj = TupleObject(call_context, vararg_alloc)

                # Add the tuple to the vararg parameter
                solver.handle_new_points_to(
                    vararg_var,
                    callee_scope,
                    PointsToSet.singleton(vararg_tuple_obj, arena=state.arena),
                )

                # All remaining positional arguments go into *args.  Each value
                # is stored at its index *and* through ``elem()`` so that a
                # later ``f(*args)`` expansion can read the tuple generically.
                generic_element = state.get_field(
                    callee_scope, call_context, vararg_tuple_obj, elem()
                )
                for i in range(arg_index, len(arg_vars)):
                    # Store each remaining argument as an element of the tuple
                    field = key(i - arg_index)
                    element_var = state.get_field(
                        callee_scope, call_context, vararg_tuple_obj, field
                    )
                    state._add_var_points_flow(arg_vars[i], element_var)
                    state._add_var_points_flow(arg_vars[i], generic_element)
                for source_index, source, known_lengths in starred_sources:
                    if known_lengths is not None:
                        continue
                    expanded = self._expanded_argument(
                        solver,
                        scope,
                        context,
                        call,
                        source,
                        f"star{source_index}:rest",
                        (elem(),),
                    )
                    state._add_var_points_flow(expanded, generic_element)
                for possible_value in plain_after_uncertain_star:
                    state._add_var_points_flow(possible_value, generic_element)
            elif arg_index < len(arg_vars):
                # Too many positional arguments and no *args to catch them
                solver._unknown_tracker.record(
                    UnknownKind.MISSING_ARGUMENT,
                    str(call.call_site),
                    f"Too many positional arguments: expected {arg_index}, got {len(arg_vars)}",
                    context=func_name,
                )

            # 4. Handle keyword-only parameters
            # These MUST be provided by keyword arguments (or use defaults)
            if func_args.kwonlyargs:
                for kw_idx, param in enumerate(func_args.kwonlyargs):
                    param_name = param.arg
                    param_var = state.get_variable(
                        callee_scope,
                        call_context,
                        solver.variable_factory.make_variable(param_name),
                    )

                    # Check if provided as keyword argument
                    if param_name in kwarg_vars:
                        # Bind keyword argument to parameter
                        state._add_var_points_flow(kwarg_vars[param_name], param_var)
                        consumed_kwargs.add(param_name)
                        if (
                            param_name in maybe_dstar_params
                            and func_args.kw_defaults
                            and kw_idx < len(func_args.kw_defaults)
                            and func_args.kw_defaults[kw_idx] is not None
                        ):
                            default_ctx = self._materialize_default(
                                solver=solver,
                                func_ir=func_ir,
                                def_scope=callee_obj.container_scope,
                                def_context=callee_obj.container_scope.context,
                                param_name=param_name,
                                default_index=kw_idx,
                                default_expr=func_args.kw_defaults[kw_idx],
                                callee_obj=callee_obj,
                            )
                            state._add_var_points_flow(default_ctx, param_var)
                    elif func_args.kw_defaults and kw_idx < len(func_args.kw_defaults):
                        # Check if there's a default value
                        kw_default = func_args.kw_defaults[kw_idx]
                        if kw_default is not None:
                            # Has a default value
                            def_scope = callee_obj.container_scope
                            def_context = def_scope.context
                            default_ctx = self._materialize_default(
                                solver=solver,
                                func_ir=func_ir,
                                def_scope=def_scope,
                                def_context=def_context,
                                param_name=param_name,
                                default_index=kw_idx,
                                default_expr=kw_default,
                                callee_obj=callee_obj,
                            )
                            state._add_var_points_flow(default_ctx, param_var)
                        else:
                            # Missing required keyword-only parameter
                            solver._unknown_tracker.record(
                                UnknownKind.MISSING_ARGUMENT,
                                str(call.call_site),
                                f"Required keyword-only parameter {param_name} not provided",
                                context=func_name,
                            )
                    else:
                        # Missing required keyword-only parameter with no default
                        solver._unknown_tracker.record(
                            UnknownKind.MISSING_ARGUMENT,
                            str(call.call_site),
                            f"Required keyword-only parameter {param_name} not provided",
                            context=func_name,
                        )

            # 5. Handle **kwargs (kwarg) - collects remaining keyword arguments
            # ``maybe_dstar_params`` entries are *speculative* bindings read out
            # of a ``**mapping`` argument; they were never written as keywords
            # at the call site.  Reporting them as "unexpected keyword
            # arguments" fired for every ``fn(*args, **kwargs)`` forwarder when
            # the callee also had positional parameters.
            remaining_kwargs = {
                k: v
                for k, v in kwarg_vars.items()
                if k not in consumed_kwargs and k not in maybe_dstar_params
            }

            if func_args.kwarg:
                kwarg_name = func_args.kwarg.arg
                kwarg_var = state.get_variable(
                    callee_scope, call_context, solver.variable_factory.make_variable(kwarg_name)
                )

                # Create a dict object to hold the kwargs
                kwarg_alloc = AllocSite(f"{call.call_site}:**kwargs", AllocKind.DICT)
                kwarg_dict_obj = DictObject(call_context, kwarg_alloc)
                state._precise_container_objects.add(kwarg_dict_obj)

                # Add the dict to the kwarg parameter
                solver.handle_new_points_to(
                    kwarg_var,
                    callee_scope,
                    PointsToSet.singleton(kwarg_dict_obj, arena=state.arena),
                )

                # Store all remaining keyword arguments into the **kwargs dict
                for kw_name, kw_var in remaining_kwargs.items():
                    # Use the keyword name as the dict key (field)
                    field = key(kw_name)
                    dict_value_var = state.get_field(
                        callee_scope, call_context, kwarg_dict_obj, field
                    )
                    state._add_var_points_flow(kw_var, dict_value_var)
                    # Also expose the value through ``elem()`` so that
                    # ``kwargs.items()`` / ``values()`` / iteration see the
                    # keyword arguments (dict literals do the same).
                    elem_var = state.get_field(callee_scope, call_context, kwarg_dict_obj, elem())
                    state._add_var_points_flow(kw_var, elem_var)
                    # Keep the *key* as a real string constant so that
                    # ``kwargs.items()`` yields usable names.
                    key_var_name = f"$kw_key@{call.call_site.short_id()}@{kw_name}"
                    key_stmt = IRAssign(
                        ast.Assign(
                            targets=[ast.Name(id=key_var_name, ctx=ast.Store())],
                            value=ast.Constant(value=kw_name),
                        )
                    )
                    key_var = state.get_variable(
                        callee_scope,
                        call_context,
                        solver.variable_factory.make_variable(key_var_name, VariableKind.TEMPORARY),
                    )
                    solver.add_constraint(
                        callee_scope,
                        call_context,
                        AllocConstraint(
                            target=solver.variable_factory.make_variable(
                                key_var_name, VariableKind.TEMPORARY
                            ),
                            alloc_site=AllocSite.from_ir_node(key_stmt, AllocKind.CONSTANT),
                        ),
                    )
                    keys_field = state.get_field(
                        callee_scope, call_context, kwarg_dict_obj, dict_keys()
                    )
                    state._add_var_points_flow(key_var, keys_field)
                dict_value_var = state.get_field(
                    callee_scope,
                    call_context,
                    kwarg_dict_obj,
                    elem(),
                )
                dict_only_var = state.get_field(
                    callee_scope,
                    call_context,
                    kwarg_dict_obj,
                    elem_only(),
                )
                dict_keys_var = state.get_field(
                    callee_scope,
                    call_context,
                    kwarg_dict_obj,
                    dict_keys(),
                )
                for keyword_index, source, source_var in dstar_sources:
                    seen_dstar_objs: Set[Any] = set()
                    wired_dstar_keys: Set[Tuple[Any, str]] = set()

                    def forward_dstar_to_kwargs(
                        src_var: "Ctx[Variable]" = source_var,
                        kw_idx: int = keyword_index,
                        seen: Set[Any] = seen_dstar_objs,
                        wired_keys: Set[Tuple[Any, str]] = wired_dstar_keys,
                    ) -> None:
                        for src_obj in state.get_points_to(src_var):
                            if src_obj in seen:
                                continue
                            seen.add(src_obj)
                            if (
                                isinstance(src_obj, DictObject)
                                and src_obj in state._precise_container_objects
                            ):
                                src_elem_only = state.raw_field(
                                    scope, context, src_obj, elem_only()
                                )
                                state._add_var_points_flow(src_elem_only, dict_value_var)
                                state._add_var_points_flow(src_elem_only, dict_only_var)
                                src_keys_ctx = state.raw_field(scope, context, src_obj, dict_keys())

                                def copy_precise_dstar_keys(
                                    s_obj: "AbstractObject" = src_obj,
                                    k_ctx: "Ctx[Variable]" = src_keys_ctx,
                                ) -> None:
                                    for k_obj in state.get_points_to(k_ctx):
                                        if not isinstance(k_obj, ConstantObject) or not isinstance(
                                            k_obj.value, str
                                        ):
                                            continue
                                        k_name = k_obj.value
                                        if k_name in consumed_kwargs:
                                            continue
                                        edge_id = (s_obj, k_name)
                                        if edge_id in wired_keys:
                                            continue
                                        wired_keys.add(edge_id)
                                        src_kf = state.raw_field(scope, context, s_obj, key(k_name))
                                        dst_kf = state.get_field(
                                            callee_scope,
                                            call_context,
                                            kwarg_dict_obj,
                                            key(k_name),
                                        )
                                        state._add_var_points_flow(src_kf, dst_kf)
                                        state._add_var_points_flow(src_kf, dict_value_var)
                                        solver.handle_new_points_to(
                                            dict_keys_var,
                                            callee_scope,
                                            PointsToSet.singleton(k_obj, arena=state.arena),
                                        )

                                state.dependencies.subscribe(
                                    (
                                        "dstar-forward-keys",
                                        scope,
                                        context,
                                        call,
                                        kw_idx,
                                        src_obj,
                                    ),
                                    (src_keys_ctx,),
                                    copy_precise_dstar_keys,
                                    run_initial=True,
                                )
                            elif isinstance(src_obj, NativeObject):
                                child_pts = PointsToSet.singleton(
                                    src_obj.child("*"), arena=state.arena
                                )
                                solver.handle_new_points_to(dict_value_var, callee_scope, child_pts)
                                solver.handle_new_points_to(dict_only_var, callee_scope, child_pts)
                            elif isinstance(src_obj, DictViewObject):
                                src_elem = state.raw_field(scope, context, src_obj.instance, elem())
                                state._add_var_points_flow(src_elem, dict_value_var)
                                state._add_var_points_flow(src_elem, dict_only_var)
                            else:
                                for fld in (elem(), value()):
                                    src_fld = state.raw_field(scope, context, src_obj, fld)
                                    state._add_var_points_flow(src_fld, dict_value_var)
                                    state._add_var_points_flow(src_fld, dict_only_var)

                    state.dependencies.subscribe(
                        ("dstar-forward", scope, context, call, keyword_index),
                        (source_var,),
                        forward_dstar_to_kwargs,
                        run_initial=True,
                    )
            elif remaining_kwargs:
                # Unexpected keyword arguments and no **kwargs to catch them
                extra_kw_names = ", ".join(remaining_kwargs.keys())
                solver._unknown_tracker.record(
                    UnknownKind.MISSING_ARGUMENT,
                    str(call.call_site),
                    f"Unexpected keyword arguments: {extra_kw_names}",
                    context=func_name,
                )


# Compatibility for downstream code that imported the historical processor
# name.  There is intentionally only one implementation and one shared
# instance per analysis.
NormalCallProcessor = PythonCallService
CallResolver = PythonCallService
