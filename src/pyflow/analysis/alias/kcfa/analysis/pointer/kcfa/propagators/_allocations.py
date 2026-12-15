"""Object/function/method/module allocations and closure/nonlocal resolution."""

from __future__ import annotations

import logging
from typing import Any, Optional, Set, TYPE_CHECKING

from pyflow.ir.canonical import IRScopeGraph, ImportModule, Reg, StorageKind

from ..constraints import AllocConstraint, LoadConstraint
from ..context import AbstractContext, Ctx, Scope
from ..heap_model import attr, elem, key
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


class _AllocationsMixin:
    """Object/function/method/module allocations and closure/nonlocal resolution."""

    def _apply_alloc(self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"):
        """Apply allocation constraint: target = new Object."""

        target = self.state.get_variable(scope, context, c.target)

        orig_obj = self.state._heap.get_obj(scope, context, c.alloc_site)
        if orig_obj is not None:
            self._bind_allocated_object(orig_obj, scope, target)
            return

        if self.processor.handle_allocation(self.solver, target, scope, context, c):
            return
        if self.solver._custom_processor and self.solver._kernel_chain.handle_allocation(
            self.solver, target, scope, context, c
        ):
            return

        if c.alloc_site.kind == AllocKind.FUNCTION:
            obj = self.calls._alloc_function(scope, context, c)

        elif c.alloc_site.kind == AllocKind.METHOD:
            obj = self.calls._alloc_method(scope, context, c)

        elif c.alloc_site.kind == AllocKind.CLASS:
            # complex class translation logic, for processing base classes
            if self.config.debug_inheritance:
                logger.info(f"[ALLOC] Allocating class: {c.target.name}")
            obj = self.classes._alloc_class(scope, context, c)

        elif c.alloc_site.kind == AllocKind.MODULE:
            obj = self._alloc_module(scope, context, c)

        elif c.alloc_site.kind == AllocKind.NATIVE:
            obj = self._alloc_native_module(context, c)

        elif c.alloc_site.kind == AllocKind.CONSTANT and self.config.index_sensitive:
            obj = self._alloc_constant(scope, context, c)

        elif c.alloc_site.kind in (AllocKind.SLICE, AllocKind.ITERATOR):
            obj = BuiltinInstanceObject(
                context=context,
                alloc_site=c.alloc_site,
                builtin_type=c.alloc_site.kind.value,
            )

        elif c.alloc_site.kind == AllocKind.BUILTIN:
            builtin_name = c.alloc_site.builtin_name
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
                c.alloc_site.stmt, ImportModule
            ):
                stmt = c.alloc_site.stmt
                sys_mod_name = stmt.module or stmt.name
                is_from_import = stmt.module is not None or stmt.level > 0
                is_direct_target = c.target.name in {
                    stmt.name,
                    stmt.asname,
                } or not c.target.name.startswith("$import_module@")
                if (
                    is_from_import
                    and stmt.module
                    and stmt.name
                    and stmt.name != "*"
                    and is_direct_target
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
        if isinstance(obj, ClassObject) and self.classes._is_enum_class(obj):
            # ``Enum``/``Flag`` members are installed from the class body
            # below.  The stub metaclass is not modeled well enough to make
            # the class binding feasible, so bind the raw class object.
            self.classes._bind_enum_class(obj, scope, target, pts)
        elif isinstance(obj, ClassObject) and (obj.base_variables or obj.metaclass_variables):
            self.classes._watch_enum_bases(obj, scope, target, pts)
            self.state.defer_class_binding(obj, scope, target)
            self.state.release_class_binding_if_feasible(obj)
        else:
            self.solver.handle_new_points_to(target, scope, pts)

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
        return ConstantObject(
            self.context_selector.empty_context(),
            c.alloc_site,
            c.alloc_site.constant_value,
        )

    def _watch_star_exports(self, scope, context, c):
        """Supplement static public names with names reaching the module's __all__."""
        exports = Variable(f"$exports@{c.target.name}", VariableKind.TEMPORARY)
        names = Variable(f"$export_names@{c.target.name}", VariableKind.TEMPORARY)
        self.add_constraint(scope, context, LoadConstraint(c.target, attr("__all__"), exports))
        self.add_constraint(scope, context, LoadConstraint(exports, elem(), names))

        def publish(item):
            if (
                isinstance(item, ConstantObject)
                and isinstance(item.value, str)
                and item.value.isidentifier()
            ):
                target = Variable(item.value, VariableKind.GLOBAL)
                self.add_constraint(
                    scope, context, LoadConstraint(c.target, attr(item.value), target)
                )

        self.state.on_each_object(
            ("star-exports", scope, context, c),
            self.state.get_variable(scope, context, names),
            publish,
        )

    def _alloc_module(
        self, scope: "Scope", context: "AbstractContext", c: "AllocConstraint"
    ) -> "ModuleObject | NativeModuleObject":
        assert (
            c.alloc_site.kind == AllocKind.MODULE
        ), "AllocSite kind in module allocation should be Module"
        assert c.alloc_site.stmt is not None, "AllocSite should have ImportModule as stmt"

        module_ir = self.state.scope_manager.module_graph.get_succ_module(
            scope.module.stmt, c.alloc_site.stmt
        )

        if module_ir is None:
            message = f"Import has no module graph entry: {c.alloc_site.stmt}"
            self._unknown_tracker.record(
                UnknownKind.IMPORT_NOT_FOUND,
                str(c.alloc_site),
                message,
                context=str(context),
            )
            self.solver.mark_semantic_incomplete(
                variables=(self.state.get_variable(scope, context, c.target),),
                scopes=(scope,) if getattr(c.alloc_site.stmt, "is_star", False) else (),
                kind=UnknownKind.IMPORT_NOT_FOUND.value,
                message=message,
            )
            return self._alloc_native_module(context, c)

        if isinstance(c.alloc_site.stmt, ImportModule) and c.alloc_site.stmt.is_star:
            self._watch_star_exports(scope, context, c)
        return self.materialize_module(scope, context, module_ir, c.alloc_site)
