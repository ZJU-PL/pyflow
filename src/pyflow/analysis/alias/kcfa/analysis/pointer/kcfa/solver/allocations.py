"""Object/function/method/module allocations and closure/nonlocal resolution."""

from __future__ import annotations

import ast
import logging
from typing import Any, Optional, Set, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.ir.ir_statements import (
    IRAssign,
    IRClass,
    IRFunc,
    IRImport,
    IRModule,
    IRStoreSubscr,
)

from ..constraints import AllocConstraint
from ..context import AbstractContext, Ctx, Scope
from ..heap_model import key
from ..object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    BuiltinInstanceObject,
    ClassObject,
    ConstantObject,
    FunctionObject,
    MethodObject,
    ModuleObject,
    NativeModuleObject,
    ObjectFactory,
)
from ..points_to_set import PointsToSet
from ..stable_key import stable_token
from ..unknown_tracker import UnknownKind
from ..variable import Variable, VariableKind

logger = logging.getLogger(__name__)


class _SolverAllocationsMixin:
    """Object/function/method/module allocations and closure/nonlocal resolution."""

    def _apply_alloc(self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"):
        """Apply allocation constraint: target = new Object."""

        target = self.state.get_variable(scope, context, c.target)

        orig_obj = self.state._heap.get_obj(scope, context, c.alloc_site)
        if orig_obj is not None:
            self._bind_allocated_object(orig_obj, scope, target)
            return

        if self.processor.handle_allocation(self, target, scope, context, c):
            return

        if c.alloc_site.kind == AllocKind.FUNCTION:
            obj = self._alloc_function(scope, context, c)

        elif c.alloc_site.kind == AllocKind.METHOD:
            obj = self._alloc_method(scope, context, c)

        elif c.alloc_site.kind == AllocKind.CLASS:
            # complex class translation logic, for processing base classes
            if self.config.debug_inheritance:
                logger.info(f"[ALLOC] Allocating class: {c.target.name}")
            obj = self._alloc_class(scope, context, c)

        elif c.alloc_site.kind == AllocKind.MODULE:
            obj = self._alloc_module(scope, context, c)

        elif c.alloc_site.kind == AllocKind.NATIVE:
            obj = self._alloc_native_module(context, c)

        elif c.alloc_site.kind == AllocKind.CONSTANT and self.config.index_sensitive:
            obj = self._alloc_constant(scope, context, c)

        elif c.alloc_site.kind == AllocKind.SLICE:
            obj = BuiltinInstanceObject(
                context=context,
                alloc_site=c.alloc_site,
                builtin_type="slice",
            )

        elif c.alloc_site.kind == AllocKind.BUILTIN:
            builtin_name = (
                c.alloc_site.stmt
                if isinstance(c.alloc_site.stmt, str)
                else getattr(
                    (
                        c.alloc_site.stmt.get_rval()
                        if isinstance(c.alloc_site.stmt, IRAssign)
                        else None
                    ),
                    "id",
                    None,
                )
            )
            if isinstance(builtin_name, str):
                obj = ObjectFactory.create_builtin_function(builtin_name, context)
            else:
                obj = AbstractObject(alloc_site=c.alloc_site, context=context)

        elif c.alloc_site.kind == AllocKind.OBJECT and False:
            # logic for instance allocation is located in _apply_call
            obj = None
        elif not self.config.index_sensitive:
            obj = AbstractObject(alloc_site=c.alloc_site, context=context)

        else:
            obj = AbstractObject(alloc_site=c.alloc_site, context=context)

        if obj is not None:
            self.state._heap.set_obj(scope, context, c.alloc_site, obj)
            pts = PointsToSet.singleton(obj, arena=self.state.arena)
            target = self.state.get_variable(scope, context, c.target)

            if self.config.debug_inheritance and c.alloc_site.kind == AllocKind.CLASS:
                logger.info(
                    f"[ALLOC] Adding class object to variable: {c.target.name} = {obj.alloc_site.stmt.name if hasattr(obj.alloc_site.stmt, 'name') else obj}"
                )
                logger.info(f"  Target variable: {target}")

            # Debug monitoring: record object allocation
            if (
                self._debug_monitor
                and self._debug_monitor.enabled
                and self._debug_monitor.track_object_flow
            ):
                obj_id = f"{c.alloc_site.kind.value}:{stable_token(obj)}"
                location = str(c.alloc_site)
                self._debug_monitor.record_object_allocated(
                    obj_id=obj_id,
                    obj_kind=c.alloc_site.kind.value,
                    location=location,
                    target_var=str(c.target),
                )
            self.state.obj_scope[obj] = scope
            self._bind_allocated_object(obj, scope, target)
            if c.alloc_site.kind in {AllocKind.MODULE, AllocKind.NATIVE} and isinstance(
                c.alloc_site.stmt, IRImport
            ):
                stmt = c.alloc_site.stmt
                sys_mod_name = stmt.module or stmt.name
                if (
                    isinstance(stmt.stmt, ast.ImportFrom)
                    and stmt.module
                    and stmt.name
                    and stmt.name != "*"
                    and c.target.name in {stmt.name, stmt.asname}
                ):
                    self._subscribe_sys_modules(
                        scope, context, target, f"{stmt.module}.{stmt.name}"
                    )
                if sys_mod_name:
                    self._subscribe_sys_modules(scope, context, target, sys_mod_name)

    def _bind_allocated_object(
        self,
        obj: "AbstractObject",
        scope: "Scope",
        target: "Ctx[Any]",
    ) -> None:
        pts = PointsToSet.singleton(obj, arena=self.state.arena)
        if isinstance(obj, ClassObject) and self._is_enum_class(obj):
            # ``Enum``/``Flag`` members are installed from the class body
            # below.  The stub metaclass is not modeled well enough to make
            # the class binding feasible, so bind the raw class object.
            self._bind_enum_class(obj, scope, target, pts)
        elif isinstance(obj, ClassObject) and (obj.base_variables or obj.metaclass_variables):
            self._watch_enum_bases(obj, scope, target, pts)
            self.state.defer_class_binding(obj, scope, target)
            self.state.release_class_binding_if_feasible(obj)
        else:
            self.handle_new_points_to(target, scope, pts)

    def _subscribe_sys_modules(
        self,
        scope: "Scope",
        context: "AbstractContext",
        target: "Ctx[Any]",
        module_name: str,
    ) -> None:
        """Forward dynamic ``sys.modules[module_name]`` overrides into import targets."""
        if not module_name:
            return
        sys_ir = self.state.scope_manager.get_module("sys")
        if sys_ir is None:
            return
        mod_scope = self.state.get_internal_scope(self._module_objects.get(sys_ir))
        if mod_scope is None:
            for candidate_obj in self._module_objects.values():
                if getattr(candidate_obj, "ir", None) == sys_ir:
                    mod_scope = self.state.get_internal_scope(candidate_obj)
                    break
        if mod_scope is None:
            pending = (scope, context, target, module_name)
            if pending not in self._pending_sys_modules_subs:
                self._pending_sys_modules_subs.append(pending)
            return
        modules_var = self.state.get_variable(
            mod_scope, mod_scope.context, Variable("modules", VariableKind.GLOBAL)
        )
        watch_key = (target, module_name)
        if watch_key in self._sys_modules_watched:
            return
        self._sys_modules_watched.add(watch_key)
        seen_dicts: Set["AbstractObject"] = set()

        def wire_sys_modules() -> None:
            for dict_obj in self.state.get_points_to(modules_var):
                if dict_obj in seen_dicts:
                    continue
                seen_dicts.add(dict_obj)
                cell = self.state.get_field(
                    mod_scope, mod_scope.context, dict_obj, key(module_name)
                )
                self.state._add_var_points_flow(cell, target)

        self.state.dependencies.subscribe(
            ("sys-modules-import", target, module_name),
            (modules_var,),
            wire_sys_modules,
            run_initial=True,
        )

    def _flush_pending_sys_modules(self) -> None:
        """Install any sys.modules import subscriptions queued before ``sys`` was initialized."""
        if not self._pending_sys_modules_subs:
            return
        pending = list(self._pending_sys_modules_subs)
        self._pending_sys_modules_subs.clear()
        for scope, context, target, module_name in pending:
            self._subscribe_sys_modules(scope, context, target, module_name)

    @staticmethod
    def _native_import_path(stmt) -> str:
        module = getattr(stmt, "module", None)
        name = getattr(stmt, "name", "")
        if module is None:
            return name
        return module or name

    def _alloc_native_module(
        self,
        context: "AbstractContext",
        c: "AllocConstraint",
    ) -> "NativeModuleObject":
        return NativeModuleObject(
            context=context,
            alloc_site=c.alloc_site,
            access_path=self._native_import_path(c.alloc_site.stmt),
        )

    def _alloc_constant(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "ConstantObject":
        stmt: "IRAssign" = c.alloc_site.stmt
        assert isinstance(
            stmt, IRAssign
        ), f"alloc_site.stmt must be an IRAssign, but got {type(stmt)}"
        obj = ConstantObject(
            self.context_selector.empty_context(), c.alloc_site, stmt.get_rval().value
        )
        return obj

    def _infer_free_vars(self, ir_func: "IRFunc") -> Set[str]:
        ir = self.state.scope_manager.get_ir(ir_func, "ir")
        if ir is None:
            return set()
        loads = set()
        stores = set()
        for stmt in ir:
            loads.update(stmt.get_loads())
            stores.update(stmt.get_stores())
            if isinstance(stmt, IRStoreSubscr):
                subslice = stmt.get_slice()
                if isinstance(subslice, ast.Name):
                    loads.add(subslice.id)
        free_vars = loads - stores - ir_func.get_arg_names()
        free_vars.difference_update(ir_func.get_global_vars())
        free_vars.difference_update(ir_func.get_nonlocal_vars())
        return {name for name in free_vars if name and name.isidentifier()}

    def _function_binders(self, ir_func: "IRFunc") -> Set[str]:
        binders = set(ir_func.get_arg_names())
        ir = self.state.scope_manager.get_ir(ir_func, "ir") or ()
        for stmt in ir:
            if isinstance(stmt, IRFunc):
                binders.add(stmt.name)
                if stmt.name.startswith("$func_"):
                    binders.update(stmt.get_nonlocal_vars())
            elif isinstance(stmt, IRClass):
                binders.add(stmt.name)
            elif isinstance(stmt, IRImport):
                bound = stmt.asname if stmt.asname is not None else stmt.name.split(".", 1)[0]
                if bound and bound != "*":
                    binders.add(bound)
            else:
                binders.update(stmt.get_stores())
        binders.difference_update(ir_func.get_global_vars())
        binders.difference_update(ir_func.get_nonlocal_vars())
        return {name for name in binders if name and name.isidentifier()}

    def _resolve_outer_var_kind(self, scope: "Scope", var_name: str) -> VariableKind:
        stmt = getattr(scope, "stmt", None)
        if isinstance(stmt, IRModule):
            return VariableKind.GLOBAL
        if isinstance(stmt, IRFunc):
            if var_name in stmt.get_global_vars():
                return VariableKind.GLOBAL
            if var_name in stmt.get_nonlocal_vars():
                return VariableKind.NONLOCAL
            if var_name in self._function_binders(stmt):
                return VariableKind.LOCAL
            if var_name in stmt.get_cell_vars():
                return VariableKind.CELL
            return VariableKind.GLOBAL
        return VariableKind.LOCAL

    def _resolve_nonlocal_binding(
        self,
        scope: "Scope",
        var_name: str,
    ) -> Optional["Ctx[Variable]"]:
        """Resolve ``nonlocal`` to the nearest enclosing function binding."""
        current = scope
        visited = set()
        first_func: Optional["Scope"] = None
        while current is not None and current not in visited:
            visited.add(current)
            if isinstance(current.stmt, IRFunc):
                if first_func is None:
                    first_func = current
                func_obj = getattr(current, "obj", None)
                if isinstance(func_obj, FunctionObject):
                    captured = self.state.get_nonlocal_var(func_obj, var_name)
                    if captured is not None:
                        return captured
                    cell_captured = self.state.get_cell_var(func_obj, var_name)
                    if cell_captured is not None and var_name not in self._function_binders(
                        current.stmt
                    ):
                        return cell_captured
                if var_name in self._function_binders(current.stmt):
                    for kind in (VariableKind.CELL, VariableKind.LOCAL, VariableKind.PARAMETER):
                        binding = self.state._get_variable_direct(
                            current, current.context, var_name, kind
                        )
                        if binding is not None:
                            return binding
                    return self.state.get_variable(
                        current,
                        current.context,
                        self.variable_factory.make_variable(var_name, VariableKind.LOCAL),
                    )
            parent = current.parent
            if parent is current:
                break
            current = parent
        if first_func is not None:
            return self.state.get_variable(
                first_func,
                first_func.context,
                self.variable_factory.make_variable(var_name, VariableKind.LOCAL),
            )
        return None

    def _alloc_method(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "MethodObject":
        ir_func = c.alloc_site.stmt
        assert isinstance(
            ir_func, IRFunc
        ), f"AllocSite to be allocated as function {c.alloc_site} should be IRFunc, {type(ir_func)} got!"

        lexical_scope = scope.parent if isinstance(scope.stmt, IRClass) else scope
        obj = MethodObject(
            context,
            c.alloc_site,
            lexical_scope,
            c.alloc_site.stmt,
            scope.obj,
            None,
            scope.obj if isinstance(scope.obj, ClassObject) else None,
        )

        # process cell vars into the closure
        cell_vars = {}
        cell_var_names = set(ir_func.get_cell_vars())
        if not cell_var_names:
            cell_var_names = self._infer_free_vars(ir_func)
        cell_var_names.difference_update(self._function_binders(ir_func))
        closure_scope = scope.parent or scope
        for var_name in cell_var_names:
            var_kind = self._resolve_outer_var_kind(closure_scope, var_name)
            var = self.variable_factory.make_variable(var_name, var_kind)
            cell_vars[var_name] = self.state.get_variable(closure_scope, context, var)
        self.state.set_cell_vars(obj, cell_vars)

        # collect global vars into the closure
        global_vars = {}
        for var_name in ir_func.get_global_vars():
            var = self.variable_factory.make_variable(var_name, VariableKind.GLOBAL)
            global_vars[var_name] = self.state.get_variable(scope.parent, context, var)
        self.state.set_global_vars(obj, global_vars)

        # collect nonlocal vars into the closure
        nonlocal_vars = {}
        for var_name in ir_func.get_nonlocal_vars():
            binding = self._resolve_nonlocal_binding(scope, var_name)
            if binding is not None:
                nonlocal_vars[var_name] = binding
        self.state.set_nonlocal_vars(obj, nonlocal_vars)
        return obj

    def _alloc_function(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "FunctionObject":
        ir_func = c.alloc_site.stmt
        # logger.info(f"alloc function {c}")
        assert isinstance(
            ir_func, IRFunc
        ), f"AllocSite to be allocated as function {c.alloc_site} should be IRFunc, {type(ir_func)} got!"

        lexical_scope = scope.parent if isinstance(scope.stmt, IRClass) else scope
        obj = FunctionObject(
            context,
            c.alloc_site,
            lexical_scope,
            c.alloc_site.stmt,
        )

        # process cell vars into the closure
        cell_vars = {}
        cell_var_names = set(ir_func.get_cell_vars())
        if not cell_var_names:
            cell_var_names = self._infer_free_vars(ir_func)
        cell_var_names.difference_update(self._function_binders(ir_func))
        for var_name in cell_var_names:
            var_kind = self._resolve_outer_var_kind(scope, var_name)
            var = self.variable_factory.make_variable(var_name, var_kind)
            cell_vars[var_name] = self.state.get_variable(scope, context, var)
        self.state.set_cell_vars(obj, cell_vars)

        # collect global vars into the closure
        global_vars = {}
        for var_name in ir_func.get_global_vars():
            var = self.variable_factory.make_variable(var_name, VariableKind.GLOBAL)
            global_vars[var_name] = self.state.get_variable(scope, context, var)
        self.state.set_global_vars(obj, global_vars)

        # collect nonlocal vars into the closure
        nonlocal_vars = {}
        for var_name in ir_func.get_nonlocal_vars():
            binding = self._resolve_nonlocal_binding(scope, var_name)
            if binding is not None:
                nonlocal_vars[var_name] = binding
        self.state.set_nonlocal_vars(obj, nonlocal_vars)
        return obj

    def _alloc_module(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "ModuleObject":
        assert (
            c.alloc_site.kind == AllocKind.MODULE
        ), "AllocSite kind in module allocation should be Module"
        assert c.alloc_site.stmt is not None, "AllocSite should have IRImport as stmt"

        module_ir = self.state.scope_manager.module_graph.get_succ_module(
            scope.module.stmt, c.alloc_site.stmt
        )

        if module_ir is None:
            self._unknown_tracker.record(
                UnknownKind.CALLEE_NON_CALLABLE,
                str(c.alloc_site),
                f"Attempting to import unknown module: {c.alloc_site.stmt}",
                context=str(context),
            )

            if self.config.verbose:
                logger.warning(f"[UNKNOWN] Module not found at {c.alloc_site}")

            unknown_obj = AbstractObject(c.alloc_site, scope.context)
            return unknown_obj

        return self.materialize_module(scope, context, module_ir, c.alloc_site)
