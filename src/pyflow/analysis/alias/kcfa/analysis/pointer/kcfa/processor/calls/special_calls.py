"""Dynamic imports, bare decorators, FastAPI Depends, asyncio.run, threading, and pkgutil."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.ir.canonical import IRScopeGraph
from pyflow.analysis.alias.kcfa.ir.ir_statements import IRFunc

from .frame_channels import AWAIT_RESULT_FIELD, is_suspendable_object
from ...constraints import AwaitConstraint, CallConstraint, LoadConstraint
from ...context import AbstractContext, Scope
from ...heap_model import attr, elem, key
from ...object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    BuiltinClassObject,
    BuiltinFunctionObject,
    ClassObject,
    ConstantObject,
    CoroutineObject,
    FunctionObject,
    GeneratorObject,
    InstanceObject,
    ListObject,
    MethodObject,
    NativeObject,
    TupleObject,
)
from ...pointer_flow_graph import GuardNode, PointerFlowEdge, PointerFlowKind
from ...points_to_set import PointsToSet
from ...stable_key import stable_token
from ...unknown_tracker import UnknownKind
from ...variable import Variable, VariableKind

if TYPE_CHECKING:
    from ...constraints import Constraint
    from ...pointer_flow_graph import NormalNode
    from ...solver import PointerSolver

logger = logging.getLogger(__name__)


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


class _SpecialCallsMixin:
    """Dynamic imports, bare decorators, FastAPI Depends, asyncio.run, threading, and pkgutil."""

    _DYNAMIC_IMPORT_QUALNAMES = frozenset({"importlib", "importlib.__init__"})
    _DYNAMIC_IMPORT_FUNCTION = "import_module"
    _PKGUTIL_QUALNAMES = frozenset({"pkgutil", "pkgutil.__init__"})

    _BARE_DECORATOR_WRAPPERS = {
        "dataclasses.dataclass": "_wrap_dataclass",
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

    _ASYNCIO_RUN_QUALNAMES = frozenset(
        {
            "asyncio.run",
            "asyncio.Runner.run",
            "asyncio.events.AbstractEventLoop.run_until_complete",
            "asyncio.events.BaseEventLoop.run_until_complete",
        }
    )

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
        on_empty_fallback,
    ) -> bool:
        """Invoke a wrapper helper when a configurable decorator is used bare (`@dec`)."""
        state = solver.state
        arg0_ctx = state.get_variable(scope, context, call.args[0])
        # Always subscribe to ``arg0_ctx`` so late-arriving callable or
        # non-callable values are processed monotonically regardless of
        # worklist order.
        state.dependencies.subscribe(
            ("bare-decorator-arg0", scope, context, call, callee_obj),
            (arg0_ctx,),
            on_retry,
            run_initial=False,
        )
        pts = state.get_points_to(arg0_ctx)
        if pts.is_empty():
            flush_key = ("bare-decorator-empty", scope, context, call, callee_obj)

            def _flush_empty_bare() -> bool:
                if not state.get_points_to(arg0_ctx).is_empty():
                    return False
                # ``arg0`` stayed empty through fixpoint; fall back to
                # normal decorator-factory call so the decorated function
                # is never dropped.
                on_empty_fallback()
                return True

            solver.schedule_fallback(flush_key, _flush_empty_bare, stratum=1)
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

    def _dispatch_special_function_call(
        self,
        solver: "PointerSolver",
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        func_obj: FunctionObject,
        *,
        skip_bare_decorator: bool = False,
    ) -> bool:
        """Dispatch stdlib/framework special function calls through a single routing gate."""
        if self._handle_dynamic_import_call(solver, scope, context, call, func_obj):
            return True
        if self._handle_pkgutil_iter_modules(solver, scope, context, call, func_obj):
            return True
        qualname = func_obj.ir.get_qualname()
        if not skip_bare_decorator and qualname in self._BARE_DECORATOR_WRAPPERS:
            if self._handle_lru_cache_call(solver, scope, context, call, func_obj):
                return True
        if qualname in {"fastapi.Depends", "fastapi.Security"}:
            return self._handle_fastapi_depends_call(solver, scope, context, call, func_obj)
        if qualname in self._ASYNCIO_RUN_QUALNAMES:
            return self._handle_asyncio_run_call(solver, scope, context, call, func_obj)
        return False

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
        qualname = func_ir.get_qualname()
        wrapper_name = self._BARE_DECORATOR_WRAPPERS.get(qualname)
        if wrapper_name is None:
            return False
        mod_scope = getattr(func_obj.container_scope, "module", None)
        if mod_scope is None:
            return False

        # ``@dataclass(...)`` in decorator-factory form passes no positional class
        # argument; return the single-arg wrapper directly instead of running
        # ``wrap(cls)`` with ``cls=None`` and merging unrelated dataclasses.
        if qualname == "dataclasses.dataclass" and len(call.args) == 0:
            if call.target is None:
                return True
            wrap_global = solver.state.get_variable(
                mod_scope, mod_scope.context, Variable(wrapper_name, VariableKind.GLOBAL)
            )
            target_var = solver.state.get_variable(scope, context, call.target)
            solver.state._add_var_points_flow(wrap_global, target_var)
            return True

        if len(call.args) != 1 or call.kwargs or (call.starred and call.starred[0]):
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
            on_empty_fallback=lambda: self._handle_function_call(
                solver, scope, context, call, func_obj, _skip_bare_decorator=True
            ),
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
            on_empty_fallback=lambda: self._handle_method_call(
                solver, scope, context, call, method_obj, _skip_bare_decorator=True
            ),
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
                if isinstance(stmt, (IRFunc, IRScopeGraph)):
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

        def forward_resolved_result(obj: AbstractObject) -> None:
            if target_ctx is None:
                return
            if isinstance(obj, GeneratorObject):
                yield_field = state.raw_field(scope, context, obj, elem())
                state._add_var_points_flow(yield_field, target_ctx)
            elif is_suspendable_object(obj):
                await_field = state.raw_field(scope, context, obj, attr(AWAIT_RESULT_FIELD))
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
            state.on_each_object(
                ("fastapi-depends-result", scope, context, call),
                raw_res_ctx,
                forward_resolved_result,
            )
        return True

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
        if not isinstance(func_ir, (IRFunc, IRScopeGraph)):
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
        if not isinstance(func_ir, (IRFunc, IRScopeGraph)):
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
