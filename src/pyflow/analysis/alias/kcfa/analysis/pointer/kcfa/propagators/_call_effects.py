"""Call constraint dispatch, native summary return effects, and builtin/object/type calls."""

from __future__ import annotations

import logging
from dataclasses import replace
from fnmatch import fnmatchcase
from typing import Tuple, TYPE_CHECKING

from pyflow.ir.canonical import ConstOperand

from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..constraints import (
    AllocConstraint,
    AttrWriteConstraint,
    CallConstraint,
    LoadConstraint,
    StoreConstraint,
)
from ..context import AbstractContext, CallSite, Ctx, Scope
from ..events import PointerEvent, PointerEventKind
from ..heap_model import attr, dict_keys, elem, elem_only, key, unknown
from ..object import (
    AbstractObject,
    AllocKind,
    AllocSite,
    BuiltinClassObject,
    BuiltinFunctionObject,
    BuiltinMethodObject,
    ClassObject,
    ConstantObject,
    DictObject,
    FunctionObject,
    InstanceObject,
    MethodObject,
    NativeObject,
    SuperObject,
    TupleObject,
    TypeNewObject,
    canonicalize_native_access_path,
)
from ..points_to_set import PointsToSet
from ..processor.calls.frame_channels import (
    AWAIT_RESULT_FIELD,
    RAISED_EXC_FIELD,
    connect_awaitable_variable,
    exception_arguments,
)
from ..stable_key import stable_token
from ..unknown_tracker import UnknownKind
from ..variable import Variable, VariableKind

logger = logging.getLogger(__name__)


class _CallEffectsMixin:
    """Call constraint dispatch, native return effects, and special-call hooks."""

    _SOLVER_SPECIAL_FUNCTION_HANDLERS = {
        "dataclasses.asdict": "_handle_dataclass_conversion",
        "dataclasses.astuple": "_handle_dataclass_conversion",
        "pydantic._initialize_fields": "_handle_pydantic_fields",
        "sys.exc_info": "_handle_sys_exc_query",
        "sys.exception": "_handle_sys_exc_query",
        "inspect.signature": "_handle_inspect_signature",
    }
    """Call constraint dispatch, native summary return effects, and builtin/object/type calls."""

    def _apply_call(
        self,
        scope: "Scope",
        variable: "Ctx",
        c: "CallConstraint",
        pts: "PointsToSet",
        *,
        allow_empty_guard_args: bool = False,
    ) -> bool:
        """Apply call constraint: target = callee(args...)."""
        context = scope.context
        if not allow_empty_guard_args:
            starred = c.starred
            plain_guard_args = []
            for arg_var in c.args:
                if starred is not None and arg_var == starred:
                    continue
                ctx_arg = self.state.get_variable(scope, context, arg_var)
                if (
                    arg_var.name.startswith("$guard@") or ctx_arg in self._guard_target_sources
                ) and self.state.get_points_to(ctx_arg).is_empty():
                    plain_guard_args.append(ctx_arg)
            for kw_name, kw_var in c.kwargs:
                if kw_name is None:
                    continue
                ctx_arg = self.state.get_variable(scope, context, kw_var)
                if (
                    kw_var.name.startswith("$guard@") or ctx_arg in self._guard_target_sources
                ) and self.state.get_points_to(ctx_arg).is_empty():
                    plain_guard_args.append(ctx_arg)
            if plain_guard_args:
                guard_arg_key = (scope, variable, c)

                def flush_guard_arg_call(sc=scope, vr=variable, cc=c) -> bool:
                    if (sc, vr, cc) in self._summarized_constraints:
                        return False
                    ctx = sc.context
                    guard_vars = [
                        a for a in cc.args if not (cc.starred is not None and a == cc.starred)
                    ] + [kv for kn, kv in cc.kwargs if kn is not None]
                    for av in guard_vars:
                        ctx_av = self.state.get_variable(sc, ctx, av)
                        if (
                            not av.name.startswith("$guard@")
                            and ctx_av not in self._guard_target_sources
                        ):
                            continue
                        if not self.state.get_points_to(ctx_av).is_empty():
                            continue
                        if ctx_av in self._dead_guarded_vars:
                            return False
                        src_av = self._guard_target_sources.get(ctx_av)
                        if src_av is not None and not self.state.get_points_to(src_av).is_empty():
                            return False
                    pts = self.state.get_points_to(vr)
                    if pts.is_empty():
                        return False
                    return bool(self._apply_call(sc, vr, cc, pts, allow_empty_guard_args=True))

                if self.schedule_fallback(guard_arg_key, flush_guard_arg_call, stratum=2):
                    uniq_guards = tuple(dict.fromkeys(plain_guard_args))
                    self.state.dependencies.subscribe(
                        ("guard-arg-call", scope, variable, c),
                        uniq_guards,
                        lambda sc=scope, vr=variable, cc=c, ugs=uniq_guards: (
                            self._apply_call(sc, vr, cc, self.state.get_points_to(vr))
                            if all(not self.state.get_points_to(ga).is_empty() for ga in ugs)
                            else False
                        ),
                        run_initial=False,
                    )
                return False
        # logger.info(f"Applying call constraint: {c.call_site} -> {pts}")

        # Debug monitoring: record call constraint processing
        if self._debug_monitor and self._debug_monitor.enabled:
            self._debug_monitor.record_call_constraint_processed(
                call_site=str(c.call_site), callee_var=str(variable), callee_pts_size=len(pts)
            )

        # Check for empty callee
        if len(pts) == 0:
            if self._debug_monitor and self._debug_monitor.enabled:
                self._debug_monitor.record_call_failed(
                    call_site=str(c.call_site),
                    reason="empty_callee",
                    details="Callee points-to set is empty",
                )
            return False

        self.solver._mark_call_resolved(scope, c, pts)
        changed = False
        for callee_obj in pts:
            self.state.record_semantic_event(
                PointerEvent(PointerEventKind.CALL, scope, context, c, callee_obj)
            )
            self._apply_configured_return_effects(scope, context, c, callee_obj)
            if isinstance(callee_obj, FunctionObject):
                special_handler_name = self._SOLVER_SPECIAL_FUNCTION_HANDLERS.get(
                    callee_obj.ir.get_qualname()
                )
                if special_handler_name is not None and getattr(self, special_handler_name)(
                    scope, context, c, callee_obj
                ):
                    changed = True
                    continue
            # logger.info(f"Handling function call: {c.call_site} -> {callee_obj.alloc_site.stmt}\n    {type(callee_obj)} {type(callee_obj.alloc_site.stmt)}")
            if isinstance(callee_obj, NativeObject):
                changed = self._handle_native_call(scope, context, c, callee_obj)
            elif self.processor.handle_call(self.solver, variable, scope, c, callee_obj):
                changed = True
            elif self.solver._custom_processor and self.handle_call(
                self.solver, variable, scope, c, callee_obj
            ):
                changed = True
            else:
                self._unknown_tracker.record(
                    UnknownKind.CALLEE_NON_CALLABLE,
                    str(c.call_site),
                    f"Attempting to call non-callable: {callee_obj.kind.value}",
                    context=str(callee_obj),
                )

                # Debug monitoring: record non-callable
                if self._debug_monitor and self._debug_monitor.enabled:
                    self._debug_monitor.record_call_failed(
                        call_site=str(c.call_site),
                        reason="non_callable",
                        details=f"Object kind: {callee_obj.kind.value}",
                    )

                if self.config.verbose:
                    logger.warning(f"[UNKNOWN] Non-callable at {c.call_site}: {callee_obj}")

        return changed

    def _handle_pydantic_fields(self, scope, context, call, callee):
        """Populate defaults on the model instance, not on every descriptor read."""
        if (
            len(call.args) != 2
            or self._configured_access_path(callee) != "pydantic._initialize_fields"
        ):
            return False
        instance, data = call.args
        state = self.state

        def is_missing(obj):
            return (
                isinstance(obj, InstanceObject)
                and self._configured_access_path(obj.class_obj) == "pydantic._MissingSentinel"
            )

        def arguments(obj):
            ir = None
            bound = 0
            if isinstance(obj, FunctionObject):
                ir = obj.ir
                bound = int(
                    isinstance(obj, MethodObject)
                    and (obj.instance_obj is not None or ir.is_class_method)
                )
            elif isinstance(obj, (InstanceObject, ClassObject)):
                cls = obj.class_obj if isinstance(obj, InstanceObject) else obj
                method = "__call__" if isinstance(obj, InstanceObject) else "__init__"
                for ref in self.state.types.mro(self.state.types.ref(cls)):
                    if not isinstance(ref.target, ClassObject):
                        continue
                    ir = next(
                        (
                            fn
                            for fn in ref.target.ir.subscopes
                            if fn.lexical.kind == "function" and fn.name == method
                        ),
                        None,
                    )
                    if ir is not None:
                        bound = int(not ir.is_static_method)
                        break
            if ir is not None:
                args = ir.args
                if len(args.posonlyargs) + len(args.args) - bound == 1 and not (
                    args.defaults or args.kwonlyargs or args.vararg or args.kwarg
                ):
                    return (data,)
            return ()

        def bind_field(model, spec, field):
            dst = state.raw_field(scope, context, model, attr(spec.name))
            site = ("pydantic-field", scope, context, call, model, spec.name, field)
            state.register_named_attr_writer(model, dst)
            field_name = ConstantObject(
                context, AllocSite.constant(spec.name, token=("pydantic", spec.name)), spec.name
            )
            self.solver.handle_new_points_to(
                state.raw_field(scope, context, model, dict_keys()),
                scope,
                PointsToSet.singleton(field_name, arena=state.arena),
            )

            def store(obj):
                if not is_missing(obj):
                    self.solver.handle_new_points_to(
                        dst, scope, PointsToSet.singleton(obj, arena=state.arena)
                    )

            if not isinstance(field, InstanceObject) or self._configured_access_path(
                field.class_obj
            ) not in {"pydantic.FieldInfo", "pydantic.Field", "pydantic.PrivateAttr"}:
                if spec.has_annotation:
                    store(field)
                return
            state.on_each_object(
                ("pydantic-default", site),
                state.raw_field(scope, context, field, attr("default")),
                store,
            )
            result = Variable(f"$field_factory@{stable_token(site)}", VariableKind.TEMPORARY)
            state._add_var_points_flow(state.get_variable(scope, context, result), dst)
            self.solver.special_methods.schedule(
                scope,
                context,
                state.raw_field(scope, context, field, attr("default_factory")),
                site,
                arguments,
                (),
                result,
                CallSite(
                    statement=field.alloc_site.stmt,
                    scope_name=model.class_obj.ir.get_qualname(),
                    index=41,
                ),
                callee_filter=lambda obj: not is_missing(obj)
                and not (isinstance(obj, ConstantObject) and obj.value is None),
            )

        def bind_model(model):
            state.dependencies.subscribe(
                ("pydantic-bases", scope, context, call, model),
                (("class-variants", model.class_obj),),
                lambda: bind_model(model),
            )
            for ref in state.types.mro(state.types.ref(model.class_obj)):
                owner = ref.target
                if not isinstance(owner, ClassObject) or owner.ir.class_meta is None:
                    continue
                for spec in owner.ir.class_meta.fields:
                    if spec.is_classvar or not spec.has_default:
                        continue
                    state.on_each_object(
                        ("pydantic-model", scope, context, call, model, owner, spec.name),
                        state.raw_field(scope, context, owner, attr(spec.name)),
                        lambda field, spec=spec: bind_field(model, spec, field),
                    )

        state.on_each_object(
            ("pydantic-init", scope, context, call),
            state.get_variable(scope, context, instance),
            bind_model,
            obj_types=InstanceObject,
        )
        return True

    def _handle_sys_exc_query(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        callee: "FunctionObject",
    ) -> bool:
        """Model ``sys.exc_info()`` and ``sys.exception()`` from active caught exceptions."""
        if not call.target:
            return True
        qualname = callee.ir.get_qualname()
        target_ctx = self.state.get_variable(scope, context, call.target)
        caught_ctx = self.state.get_variable(
            scope, context, Variable("$caught_exception", VariableKind.TEMPORARY)
        )
        active_ctx = self.state.get_variable(
            scope, context, Variable("$active_exception", VariableKind.TEMPORARY)
        )
        none_obj = ConstantObject(
            context, AllocSite(call.call_site.statement, AllocKind.CONSTANT), None
        )
        none_pts = PointsToSet.singleton(none_obj, arena=self.state.arena)
        if qualname == "sys.exception":
            self.state._add_var_points_flow(caught_ctx, target_ctx)
            self.state._add_var_points_flow(active_ctx, target_ctx)
            self.solver.handle_new_points_to(target_ctx, scope, none_pts)
            return True

        tup_obj = TupleObject(context, AllocSite(call.call_site.statement, AllocKind.TUPLE))
        self.state._precise_container_objects.add(tup_obj)
        self.solver.handle_new_points_to(
            target_ctx, scope, PointsToSet.singleton(tup_obj, arena=self.state.arena)
        )
        k0 = self.state.raw_field(scope, context, tup_obj, key(0))
        k1 = self.state.raw_field(scope, context, tup_obj, key(1))
        k2 = self.state.raw_field(scope, context, tup_obj, key(2))
        all_elem = self.state.raw_field(scope, context, tup_obj, elem())
        for slot in (k0, k1, k2, all_elem):
            self.solver.handle_new_points_to(slot, scope, none_pts)
        traceback = Variable(f"$exc_info_tb@{call.call_site.short_id()}", VariableKind.TEMPORARY)
        exc_type = Variable(f"$exc_info_type@{call.call_site.short_id()}", VariableKind.TEMPORARY)
        for exc_ctx in (caught_ctx, active_ctx):
            self.state._add_var_points_flow(exc_ctx, k1)
            self.state._add_var_points_flow(exc_ctx, all_elem)
            self.add_constraint(
                scope,
                context,
                LoadConstraint(base=exc_ctx.content, field=attr("__class__"), target=exc_type),
            )
            self.add_constraint(
                scope,
                context,
                LoadConstraint(base=exc_ctx.content, field=attr("__traceback__"), target=traceback),
            )
        type_ctx = self.state.get_variable(scope, context, exc_type)
        self.state._add_var_points_flow(type_ctx, k0)
        self.state._add_var_points_flow(type_ctx, all_elem)
        trace_ctx = self.state.get_variable(scope, context, traceback)
        self.state._add_var_points_flow(trace_ctx, k2)
        self.state._add_var_points_flow(trace_ctx, all_elem)

        def sync_exc_types() -> None:
            types = [
                obj.class_obj
                for exc_src in (caught_ctx, active_ctx)
                for obj in self.state.get_points_to(exc_src)
                if isinstance(obj, InstanceObject) and getattr(obj, "class_obj", None) is not None
            ]
            if types:
                pts = PointsToSet.from_objects(types, arena=self.state.arena)
                self.solver.handle_new_points_to(k0, scope, pts)
                self.solver.handle_new_points_to(all_elem, scope, pts)

        self.state.dependencies.subscribe(
            ("sys-exc-info-types", scope, context, call, tup_obj),
            (caught_ctx, active_ctx),
            sync_exc_types,
            run_initial=True,
        )
        return True

    def _handle_inspect_signature(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        callee: "FunctionObject",
    ) -> bool:
        """Model ``inspect.signature(fn).parameters[name].default`` from callable defaults."""
        if not call.target or not call.args:
            return False
        mod_scope = callee.container_scope
        if mod_scope is None:
            return False
        sig_cls_ctx = self.state.get_variable(
            mod_scope, mod_scope.context, Variable("Signature", VariableKind.GLOBAL)
        )
        param_cls_ctx = self.state.get_variable(
            mod_scope, mod_scope.context, Variable("Parameter", VariableKind.GLOBAL)
        )
        sig_cls = next(
            (o for o in self.state.get_points_to(sig_cls_ctx) if isinstance(o, ClassObject)), None
        )
        param_cls = next(
            (o for o in self.state.get_points_to(param_cls_ctx) if isinstance(o, ClassObject)),
            None,
        )
        if sig_cls is None or param_cls is None:
            return False

        call_service = getattr(self, "call_service", None) or next(
            (
                getattr(p, "call_service", p)
                for p in getattr(self.processor, "processors", ())
                if hasattr(p, "_materialize_default")
                or hasattr(getattr(p, "call_service", None), "_materialize_default")
            ),
            None,
        )
        target_ctx = self.state.get_variable(scope, context, call.target)
        sig_obj = InstanceObject(
            context, AllocSite(call.call_site.statement, AllocKind.INSTANCE), sig_cls
        )
        params_dict = DictObject(context, AllocSite(call.call_site.statement, AllocKind.DICT))
        self.state._precise_container_objects.add(params_dict)
        self.solver.handle_new_points_to(
            target_ctx, scope, PointsToSet.singleton(sig_obj, arena=self.state.arena)
        )
        self.solver.handle_new_points_to(
            self.state.raw_field(scope, context, sig_obj, attr("parameters")),
            scope,
            PointsToSet.singleton(params_dict, arena=self.state.arena),
        )
        empty_ctx = self.state.raw_field(mod_scope, mod_scope.context, param_cls, attr("empty"))
        self.state._add_var_points_flow(
            empty_ctx, self.state.raw_field(scope, context, sig_obj, attr("return_annotation"))
        )

        dict_elem = self.state.raw_field(scope, context, params_dict, elem())
        dict_keys_field = self.state.raw_field(scope, context, params_dict, dict_keys())
        arg0_ctx = self.state.get_variable(scope, context, call.args[0])
        seen_funcs = set()
        seen_params = {}

        def emit_func(func_obj: "FunctionObject | MethodObject") -> None:
            if func_obj in seen_funcs:
                return
            seen_funcs.add(func_obj)
            func_ir = getattr(func_obj, "ir", None)
            func_args = getattr(func_ir, "args", None) if func_ir is not None else None
            if func_args is None:
                return
            def_scope = func_obj.container_scope
            def_context = def_scope.context
            pos_params = list(getattr(func_args, "posonlyargs", ()) or ()) + list(
                getattr(func_args, "args", ()) or ()
            )
            defaults = tuple(getattr(func_args, "defaults", ()) or ())
            first_default_idx = len(pos_params) - len(defaults)
            skip_self = isinstance(func_obj, MethodObject) and (
                func_obj.instance_obj is not None or getattr(func_ir, "is_class_method", False)
            )
            start_idx = 1 if (skip_self and pos_params) else 0

            def record_param(param_name: str, default_expr, default_index: int | None) -> None:
                p_obj = seen_params.get(param_name)
                if p_obj is None:
                    p_obj = InstanceObject(
                        context,
                        AllocSite(
                            f"<inspect-param:{stable_token(call.call_site.statement)}:{param_name}>",
                            AllocKind.INSTANCE,
                        ),
                        param_cls,
                    )
                    seen_params[param_name] = p_obj
                    name_const = ConstantObject(
                        context,
                        AllocSite(
                            f"<inspect-param-name:{stable_token(call.call_site.statement)}:{param_name}>",
                            AllocKind.CONSTANT,
                        ),
                        param_name,
                    )
                    name_pts = PointsToSet.singleton(name_const, arena=self.state.arena)
                    self.solver.handle_new_points_to(
                        self.state.raw_field(scope, context, p_obj, attr("name")),
                        scope,
                        name_pts,
                    )
                    self.solver.handle_new_points_to(dict_keys_field, scope, name_pts)
                    p_pts = PointsToSet.singleton(p_obj, arena=self.state.arena)
                    self.solver.handle_new_points_to(
                        self.state.raw_field(scope, context, params_dict, key(param_name)),
                        scope,
                        p_pts,
                    )
                    self.solver.handle_new_points_to(dict_elem, scope, p_pts)

                p_default = self.state.raw_field(scope, context, p_obj, attr("default"))
                if (
                    default_expr is not None
                    and call_service is not None
                    and default_index is not None
                ):
                    default_ctx = call_service._materialize_default(
                        solver=self,
                        func_ir=func_ir,
                        def_scope=def_scope,
                        def_context=def_context,
                        param_name=param_name,
                        default_index=default_index,
                        default_expr=default_expr,
                        callee_obj=func_obj,
                    )
                    self.state._add_var_points_flow(default_ctx, p_default)
                else:
                    self.state._add_var_points_flow(empty_ctx, p_default)

            for idx in range(start_idx, len(pos_params)):
                param = pos_params[idx]
                has_def = idx >= first_default_idx
                record_param(
                    param.arg,
                    defaults[idx - first_default_idx] if has_def else None,
                    idx if has_def else None,
                )
            kwonlyargs = tuple(getattr(func_args, "kwonlyargs", ()) or ())
            kw_defaults = tuple(getattr(func_args, "kw_defaults", ()) or ())
            for kw_idx, param in enumerate(kwonlyargs):
                kw_expr = kw_defaults[kw_idx] if kw_idx < len(kw_defaults) else None
                record_param(param.arg, kw_expr, kw_idx if kw_expr is not None else None)

        self.state.on_each_reachable_object(
            ("inspect-signature", scope, context, call, arg0_ctx),
            arg0_ctx,
            lambda obj: (
                (self.state.raw_field(scope, context, obj, attr("__wrapped__")),)
                if isinstance(obj, (FunctionObject, MethodObject, InstanceObject))
                else ()
            ),
            emit_func,
            obj_types=(FunctionObject, MethodObject),
        )
        return True

    def _handle_native_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        callee_obj: "NativeObject",
    ) -> bool:
        """Model an unanalyzed native call while preserving its result flow."""
        exhaustive = self._has_exhaustive_native_summary(callee_obj)
        if not exhaustive:
            affected = [self.state.get_variable(scope, context, argument) for argument in call.args]
            affected.extend(
                self.state.get_variable(scope, context, argument) for _, argument in call.kwargs
            )
            if call.target is not None:
                affected.append(self.state.get_variable(scope, context, call.target))
            self.mark_semantic_incomplete(
                variables=affected,
                scopes=(scope,) if call.target is None else (),
                kind="native_effect",
                message="native call has no exhaustive effect summary",
            )
        if call.target is None or exhaustive:
            return True
        target = self.state.get_variable(scope, context, call.target)
        result_path = f"{callee_obj.access_path}.<return>"
        # Native helper chains such as ``im = im.convert(mode)`` would
        # otherwise grow ``...convert.<return>.convert.<return>...`` on every
        # worklist visit.  Collapse repeated identical method/return cycles;
        # the abstract object identity is stable for the same method chain.
        method = callee_obj.access_path.rsplit(".", 1)[-1]
        cycle = f".{method}.<return>"
        while result_path.endswith(cycle + cycle):
            result_path = result_path[: -len(cycle)]
        result_path = canonicalize_native_access_path(result_path)
        result = NativeObject(
            context=context,
            alloc_site=AllocSite(f"<native:{result_path}>", AllocKind.NATIVE),
            access_path=result_path,
        )
        self.state._worklist.add(
            (
                scope,
                self.state.normal_node(target),
                PointsToSet.singleton(result, arena=self.state.arena),
            )
        )
        return True

    def _matching_native_effects(self, access_path: str):
        effects = self.config.native_effects or ()
        if not effects:
            return ()
        if effects is not self._native_effects_ref:
            self._native_effects_ref = effects
            self._native_effect_match_cache.clear()
            self._native_exhaustive_cache.clear()
        cached = self._native_effect_match_cache.get(access_path)
        if cached is not None:
            return cached
        matched = tuple(
            effect for effect in effects if fnmatchcase(access_path, effect.get("access_path", ""))
        )
        self._native_effect_match_cache[access_path] = matched
        return matched

    def _has_exhaustive_native_summary(self, callee_obj: "NativeObject") -> bool:
        effects = self.config.native_effects or ()
        if not effects:
            return False
        access_path = callee_obj.access_path
        if effects is not self._native_effects_ref:
            self._native_effects_ref = effects
            self._native_effect_match_cache.clear()
            self._native_exhaustive_cache.clear()
        cached = self._native_exhaustive_cache.get(access_path)
        if cached is not None:
            return cached
        from pyflow.analysis.alias.kcfa.stubs.generator import _SOLVER_NATIVE_EFFECT_KINDS

        effects_for_path = self._matching_native_effects(access_path)
        result = any(effect.get("exhaustive", False) for effect in effects_for_path) and all(
            effect.get("kind") in _SOLVER_NATIVE_EFFECT_KINDS for effect in effects_for_path
        )
        self._native_exhaustive_cache[access_path] = result
        return result

    def _collect_gather_exceptions(self, scope, context, call: CallConstraint) -> None:
        """Include child exceptions in the awaited list for both stub and native gather."""
        if not any(name in (None, "return_exceptions") for name, _ in call.kwargs):
            return
        # A dynamic flag or **mapping can enable collection. Keep the exception
        # channel intact as well; the flag may be false and gather can be cancelled.
        flag = dict(getattr(call.stmt, "kw_args", ())).get("return_exceptions")
        if isinstance(flag, ConstOperand) and flag.value is False:
            return
        results = self.variable_factory.make_variable(
            f"$gather_results@{call.call_site.short_id()}", VariableKind.TEMPORARY
        )
        error = self.variable_factory.make_variable(
            f"$gather_error@{call.call_site.short_id()}", VariableKind.TEMPORARY
        )
        for field, target in ((AWAIT_RESULT_FIELD, results), (RAISED_EXC_FIELD, error)):
            self.add_constraint(
                scope, context, LoadConstraint(base=call.target, field=attr(field), target=target)
            )
        # The list allocated by the stub uses elem_only for indexed reads.
        for field in (elem(), elem_only()):
            self.add_constraint(
                scope, context, StoreConstraint(base=results, field=field, source=error)
            )

    def _apply_configured_return_effects(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        callee_obj: "AbstractObject",
    ) -> None:
        effects = self.config.native_effects or ()
        if not effects:
            return
        access_path = self._configured_access_path(callee_obj)
        if access_path is None:
            return
        if access_path in {"copy.copy", "copy.deepcopy"} and call.args:
            arg_ctx = self.state.get_variable(scope, context, call.args[0])
            hook_name = "__copy__" if access_path == "copy.copy" else "__deepcopy__"
            memo_var = None
            if hook_name == "__deepcopy__":
                memo_var = self.variable_factory.make_variable(
                    f"$deepcopy_memo@{call.call_site.short_id()}", VariableKind.TEMPORARY
                )
                self.add_constraint(
                    scope,
                    context,
                    AllocConstraint(
                        target=memo_var,
                        alloc_site=AllocSite(call.call_site.statement, AllocKind.DICT),
                    ),
                )

            def install_copy_hook(obj: "InstanceObject") -> None:
                self.solver.special_methods.optional(
                    scope,
                    context,
                    owner=obj,
                    field=attr(hook_name),
                    key_=("copy-protocol", scope, context, hook_name, obj, call),
                    args_factory=(lambda _callee, mv=memo_var: (mv,) if mv is not None else ()),
                    kwargs=(),
                    target=call.target,
                    call_site=call.call_site,
                )

            self.state.on_each_object(
                ("copy-protocol-arg", scope, context, call, access_path),
                arg_ctx,
                install_copy_hook,
                obj_types=InstanceObject,
            )

        if access_path in {"pickle.dumps", "pickle.dump"} and call.args:
            arg_ctx = self.state.get_variable(scope, context, call.args[0])
            proto_var = self.variable_factory.make_variable(
                f"$pickle_proto@{call.call_site.short_id()}", VariableKind.TEMPORARY
            )
            proto_ctx = self.state.get_variable(scope, context, proto_var)
            self.solver.handle_new_points_to(
                proto_ctx,
                scope,
                PointsToSet.singleton(
                    ConstantObject(
                        context,
                        AllocSite(call.call_site.statement, AllocKind.CONSTANT),
                        4,
                    ),
                    arena=self.state.arena,
                ),
            )

            def install_pickle_hook(obj: "InstanceObject") -> None:
                for dunder, args_f in (
                    ("__getstate__", lambda _c: ()),
                    ("__reduce__", lambda _c: ()),
                    ("__reduce_ex__", lambda _c, pv=proto_var: (pv,)),
                ):
                    self.solver.special_methods.optional(
                        scope,
                        context,
                        owner=obj,
                        field=attr(dunder),
                        key_=("pickle-protocol", scope, context, dunder, obj, call),
                        args_factory=args_f,
                        kwargs=(),
                        target=None,
                        call_site=call.call_site,
                    )

            self.state.on_each_object(
                ("pickle-protocol-arg", scope, context, call, access_path),
                arg_ctx,
                install_pickle_hook,
                obj_types=InstanceObject,
            )

        if access_path in ("asyncio.gather", "asyncio.tasks.gather") and call.target is not None:
            self._collect_gather_exceptions(scope, context, call)

        matched_effects = self._matching_native_effects(access_path)
        if not matched_effects:
            return
        target = (
            self.state.get_variable(scope, context, call.target)
            if call.target is not None
            else None
        )
        for effect in matched_effects:
            if effect.get("native_only") and not isinstance(callee_obj, NativeObject):
                continue
            kind = effect.get("kind")
            if kind == "return_argument" and target is not None:
                for argument in self._effect_variables(
                    scope, context, call, effect.get("arguments", ())
                ):
                    source = self.state.get_variable(scope, context, argument)
                    self.state._add_var_points_flow(source, target)
            elif kind == "await_sequence" and call.target is not None:
                # ``asyncio.gather(*coros)`` awaits every coroutine and
                # produces a sequence of their results.  Model the target as
                # an awaitable whose ``$await_result`` is a list of results.
                self.add_constraint(
                    scope,
                    context,
                    AllocConstraint(
                        target=call.target,
                        alloc_site=AllocSite(call.call_site.statement, AllocKind.COROUTINE),
                    ),
                )
                results_var = self.variable_factory.make_variable(
                    f"$await_seq_results@{call.call_site.short_id()}",
                    VariableKind.TEMPORARY,
                )
                self.add_constraint(
                    scope,
                    context,
                    AllocConstraint(
                        target=results_var,
                        alloc_site=AllocSite(call.call_site.statement, AllocKind.LIST),
                    ),
                )
                seq_args = []
                selectors = effect.get("arguments", ())
                if "*" in selectors:
                    seq_args.extend(call.iter_args())
                    if access_path != "asyncio.gather":
                        seq_args.extend(
                            (variable, kw_name is None) for kw_name, variable in call.kwargs
                        )
                else:
                    seq_args.extend(
                        (arg, False)
                        for arg in self._effect_variables(
                            scope, context, call, effect.get("arguments", ())
                        )
                    )
                for index, (argument, is_starred) in enumerate(seq_args):
                    elem_var = self.variable_factory.make_variable(
                        f"$await_seq@{call.call_site.short_id()}@{index}",
                        VariableKind.TEMPORARY,
                    )
                    if is_starred:
                        star_item_var = self.variable_factory.make_variable(
                            f"$await_star@{call.call_site.short_id()}@{index}",
                            VariableKind.TEMPORARY,
                        )
                        self.add_constraint(
                            scope,
                            context,
                            LoadConstraint(base=argument, field=elem(), target=star_item_var),
                        )
                        connect_awaitable_variable(
                            self,
                            scope,
                            context,
                            star_item_var,
                            target=elem_var,
                            site=call.call_site.statement,
                            key_prefix=f"await-seq-star-{index}",
                            allow_user_protocol=False,
                            exc_target_var=call.target,
                        )
                    else:
                        connect_awaitable_variable(
                            self,
                            scope,
                            context,
                            argument,
                            target=elem_var,
                            site=call.call_site.statement,
                            key_prefix=f"await-seq-item-{index}",
                            allow_user_protocol=False,
                            exc_target_var=call.target,
                        )
                    self.add_constraint(
                        scope,
                        context,
                        StoreConstraint(base=results_var, field=elem(), source=elem_var),
                    )
                self.add_constraint(
                    scope,
                    context,
                    StoreConstraint(
                        base=call.target,
                        field=attr(AWAIT_RESULT_FIELD),
                        source=results_var,
                    ),
                )
            elif kind == "wrap_await_argument" and call.target is not None:
                self.add_constraint(
                    scope,
                    context,
                    AllocConstraint(
                        target=call.target,
                        alloc_site=AllocSite(call.call_site.statement, AllocKind.COROUTINE),
                    ),
                )
                for index, argument in enumerate(
                    self._effect_variables(scope, context, call, effect.get("arguments", ()))
                ):
                    wrapped_var = self.variable_factory.make_variable(
                        f"$wrap_await@{call.call_site.short_id()}@{index}",
                        VariableKind.TEMPORARY,
                    )
                    connect_awaitable_variable(
                        self,
                        scope,
                        context,
                        argument,
                        target=wrapped_var,
                        site=call.call_site.statement,
                        key_prefix=f"wrap-await-{index}",
                        allow_user_protocol=False,
                        exc_target_var=call.target,
                    )
                    self.add_constraint(
                        scope,
                        context,
                        StoreConstraint(
                            base=call.target,
                            field=attr(AWAIT_RESULT_FIELD),
                            source=wrapped_var,
                        ),
                    )
            elif kind == "call_in_awaitable" and call.args:
                func_var = call.args[0]
                is_first_starred = bool(call.starred and call.starred[0])
                forwarded_args = call.args[1:] if not is_first_starred else ()
                forwarded_starred = call.starred[1:] if not is_first_starred else ()
                result_var = (
                    self.variable_factory.make_variable(
                        f"$to_thread_res@{call.call_site.short_id()}",
                        VariableKind.TEMPORARY,
                    )
                    if call.target is not None
                    else None
                )
                if is_first_starred:
                    callee_elem = self.variable_factory.make_variable(
                        f"$to_thread_callee@{call.call_site.short_id()}",
                        VariableKind.TEMPORARY,
                    )
                    self.add_constraint(
                        scope,
                        context,
                        LoadConstraint(base=func_var, field=elem(), target=callee_elem),
                    )
                    func_var = callee_elem
                    forwarded_args = call.args
                    forwarded_starred = call.starred
                self.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=func_var,
                        args=forwarded_args,
                        kwargs=call.kwargs,
                        target=result_var,
                        call_site=call.call_site,
                        starred=forwarded_starred,
                    ),
                )
                if call.target is not None and result_var is not None:
                    self.add_constraint(
                        scope,
                        context,
                        AllocConstraint(
                            target=call.target,
                            alloc_site=AllocSite(call.call_site.statement, AllocKind.COROUTINE),
                        ),
                    )
                    self.add_constraint(
                        scope,
                        context,
                        StoreConstraint(
                            base=call.target,
                            field=attr("$await_result"),
                            source=result_var,
                        ),
                    )
            elif kind == "await_argument" and target is not None:
                # ``asyncio.run(coro)`` returns the awaited coroutine value.
                for argument in self._effect_variables(
                    scope, context, call, effect.get("arguments", ())
                ):
                    self.add_constraint(
                        scope,
                        context,
                        LoadConstraint(
                            base=argument,
                            field=attr("$await_result"),
                            target=call.target,
                        ),
                    )
                    self.add_constraint(
                        scope,
                        context,
                        LoadConstraint(base=argument, field=elem(), target=call.target),
                    )
            elif kind == "return_receiver" and target is not None:
                receiver = self._configured_receiver(callee_obj, context)
                if receiver is not None:
                    self.state._worklist.add(
                        (
                            scope,
                            self.state.normal_node(target),
                            PointsToSet.singleton(receiver, arena=self.state.arena),
                        )
                    )
            elif kind == "return_fresh" and target is not None:
                fresh_kind_name = str(effect.get("alloc_kind", "unknown")).upper()
                fresh_kind = getattr(AllocKind, fresh_kind_name, AllocKind.UNKNOWN)
                if fresh_kind in (AllocKind.LIST, AllocKind.TUPLE, AllocKind.DICT, AllocKind.SET):
                    self.add_constraint(
                        scope,
                        context,
                        AllocConstraint(
                            target=call.target, alloc_site=AllocSite(call.stmt, fresh_kind)
                        ),
                    )
                else:
                    fresh = AbstractObject(
                        context=context, alloc_site=AllocSite(call.stmt, fresh_kind)
                    )
                    self.solver.handle_new_points_to(
                        target, scope, PointsToSet.singleton(fresh, arena=self.state.arena)
                    )
            elif kind == "return_native" and call.target is not None:
                result_path = canonicalize_native_access_path(f"{access_path}.<return>")
                result = NativeObject(
                    context=context,
                    alloc_site=AllocSite(stmt=f"<native:{result_path}>", kind=AllocKind.NATIVE),
                    access_path=result_path,
                )
                self.state._worklist.add(
                    (
                        scope,
                        self.state.normal_node(target),
                        PointsToSet.singleton(result, arena=self.state.arena),
                    )
                )
            elif kind == "return_sequence" and call.target is not None:
                self.add_constraint(
                    scope,
                    context,
                    AllocConstraint(
                        target=call.target,
                        alloc_site=AllocSite(call.call_site.statement, AllocKind.LIST),
                    ),
                )
                for index, argument in enumerate(
                    self._effect_variables(scope, context, call, effect.get("arguments", ()))
                ):
                    elem_var = self.call_service._expanded_argument(
                        self.solver, scope, context, call, argument, f"sequence:{index}", elem()
                    ).content
                    self.add_constraint(
                        scope,
                        context,
                        StoreConstraint(
                            base=call.target,
                            field=elem(),
                            source=elem_var,
                        ),
                    )

        for effect in matched_effects:
            if effect.get("native_only") and not isinstance(callee_obj, NativeObject):
                continue
            kind = effect.get("kind")
            if kind == "write_argument_field":
                receivers = self._effect_variables(
                    scope, context, call, effect.get("arguments", ())
                )
                values = self._effect_variables(scope, context, call, effect.get("values", ("*",)))
                field_name = effect.get("field")
                for receiver in receivers:
                    for value_var in values:
                        self.add_constraint(
                            scope,
                            context,
                            AttrWriteConstraint(
                                base=receiver,
                                attr=(
                                    field_name
                                    if isinstance(field_name, str) and field_name != "*"
                                    else unknown()
                                ),
                                source=value_var,
                                call_site=call.call_site,
                            ),
                        )
            elif kind == "escape_argument":
                for argument in self._effect_variables(
                    scope, context, call, effect.get("arguments", ("*",))
                ):
                    argument_ctx = self.state.get_variable(scope, context, argument)
                    self.state.dependencies.subscribe(
                        ("native-escape", call, effect.get("access_path"), argument_ctx),
                        (argument_ctx,),
                        lambda argument_ctx=argument_ctx: self.state.mark_escaped(
                            self.state.get_points_to(argument_ctx)
                        ),
                        run_initial=True,
                    )

    @staticmethod
    def _configured_access_path(callee_obj: "AbstractObject") -> str | None:
        if isinstance(callee_obj, NativeObject):
            return callee_obj.access_path
        if isinstance(callee_obj, (FunctionObject, ClassObject)):
            module = getattr(callee_obj.container_scope, "module", None)
            filename = str(getattr(getattr(module, "stmt", None), "filename", ""))
            if "/stubs/" in filename or "\\stubs\\" in filename:
                return callee_obj.ir.get_qualname()
        return None

    @staticmethod
    def _configured_receiver(callee_obj, context):
        if isinstance(callee_obj, MethodObject) and callee_obj.instance_obj is not None:
            return callee_obj.instance_obj
        if isinstance(callee_obj, NativeObject) and "." in callee_obj.access_path:
            receiver_path = callee_obj.access_path.rsplit(".", 1)[0]
            return NativeObject(
                context=context,
                alloc_site=AllocSite(f"<native:{receiver_path}>", AllocKind.NATIVE),
                access_path=receiver_path,
            )
        return None

    def _effect_mapping_values(self, scope, context, call, source, index):
        values = self.variable_factory.make_variable(
            f"$native_values@{call.call_site.short_id()}:{index}", VariableKind.TEMPORARY
        )
        self.add_constraint(scope, context, LoadConstraint(source, elem(), values))
        handler = self.builtin_manager.get_handler() if self.builtin_manager else None
        if handler is not None:

            def custom_mapping(obj):
                if self.state.builtin_base_name(
                    obj.class_obj
                ) == "dict" and not handler._instance_has_mapping_keys(obj):
                    return
                _, value = handler._install_custom_mapping_kv(
                    scope, context, call, source, tag=f"native-dstar-{index}"
                )
                self.state._add_var_points_flow(
                    self.state.get_variable(scope, context, value),
                    self.state.get_variable(scope, context, values),
                )

            self.state.on_each_object(
                ("native-dstar", scope, context, call, index),
                self.state.get_variable(scope, context, source),
                custom_mapping,
                obj_types=InstanceObject,
            )
        return values

    def _effect_variables(self, scope, context, call, selectors):
        """Select actual values after unpacking, not the *args/**kwargs containers."""
        selected = []
        keyword_map = {name: variable for name, variable in call.kwargs if name is not None}
        handler = self.builtin_manager.get_handler() if self.builtin_manager else None
        for selector in selectors:
            if selector == "*":
                for index, (arg, starred) in enumerate(call.iter_args()):
                    if starred:
                        arg = self.call_service._expanded_argument(
                            self.solver, scope, context, call, arg, f"native:{index}", elem()
                        ).content
                    selected.append(arg)
                for index, (name, arg) in enumerate(call.kwargs):
                    if name is None:
                        arg = self._effect_mapping_values(scope, context, call, arg, index)
                    selected.append(arg)
            elif isinstance(selector, int) and selector >= 0:
                if any(call.starred[: selector + 1]):
                    selected.append(self._effect_positional(scope, context, call, selector))
                elif selector < len(call.args):
                    selected.append(call.args[selector])
            elif isinstance(selector, str):
                if selector in keyword_map:
                    selected.append(keyword_map[selector])
                elif handler is not None:
                    arg, _, reads = handler._extract_keyword_arg(
                        scope, context, call, selector, "native"
                    )
                    for read in reads:
                        self.add_constraint(scope, context, read)
                    if arg is not None:
                        selected.append(arg)
        return tuple(selected)

    def _effect_positional(self, scope, context, call, index):
        target = self.variable_factory.make_variable(
            f"$native_arg@{call.call_site.short_id()}:{index}", VariableKind.TEMPORARY
        )
        target_ctx = self.state.get_variable(scope, context, target)
        stars = tuple(
            self.state.get_variable(scope, context, arg)
            for arg, starred in call.iter_args()
            if starred
        )

        def bind():
            if any(self.state.get_points_to(source).is_empty() for source in stars):
                return
            slots, _, _ = self.call_service._positional_sources(
                self.solver, scope, context, call, None, index + 1, 0, True
            )
            for source in slots[index]:
                self.state._add_var_points_flow(source, target_ctx)

        self.state.dependencies.subscribe(
            ("native-arg", scope, context, call, index), stars, bind, run_initial=True
        )
        return target

    def _handle_builtin_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        builtin_obj: "AbstractObject",
        *,
        allow_empty_attr_name: bool = False,
    ) -> bool:
        """Handle builtin call: use builtin API handler to generate constraints.

        This method delegates to the BuiltinAPIHandler which creates appropriate
        constraints and PFG edges for builtin operations.
        """
        if not self.builtin_manager:
            logger.debug("Cannot handle builtin call: no builtin manager")
            return False

        # Get the builtin API handler
        handler = self.builtin_manager.get_handler()
        if not handler:
            logger.debug("Builtin handler not initialized")
            return False

        if isinstance(builtin_obj, BuiltinMethodObject) and not isinstance(
            builtin_obj.receiver, (BuiltinFunctionObject, BuiltinClassObject, ClassObject)
        ):
            # A bound method may escape the scope where its attribute was read.
            # Its original receiver variable is not a binding in the caller.
            receiver = builtin_obj.receiver
            var = builtin_obj.receiver_var
            if var is None or receiver not in self.state.get_points_to(
                self.state.get_variable(scope, context, var)
            ):
                holder = self.variable_factory.make_variable(
                    f"$bound_receiver@{stable_token(receiver)}", VariableKind.TEMPORARY
                )
                self.solver.handle_new_points_to(
                    self.state.get_variable(scope, context, holder),
                    scope,
                    PointsToSet.singleton(receiver, arena=self.state.arena),
                )
                builtin_obj = replace(builtin_obj, receiver_var=holder)

        if (
            isinstance(builtin_obj, BuiltinMethodObject)
            and builtin_obj.method_name == "__get__"
            and isinstance(getattr(builtin_obj, "receiver", None), SuperObject)
        ):
            super_recv = builtin_obj.receiver
            if call.target is None:
                return True
            target = self.state.get_variable(scope, context, call.target)
            inst_ctx = (
                self.state.get_variable(scope, context, call.args[0])
                if len(call.args) >= 1
                else None
            )
            owner_ctx = (
                self.state.get_variable(scope, context, call.args[1])
                if len(call.args) >= 2
                else None
            )

            def bind_super() -> None:
                cand_objs = []
                if inst_ctx is not None:
                    inst_pts = self.state.get_points_to(inst_ctx)
                    if inst_pts.is_empty():
                        return
                    cand_objs.extend(
                        o
                        for o in inst_pts
                        if not (isinstance(o, ConstantObject) and o.value is None)
                    )
                    if (
                        any(isinstance(o, ConstantObject) and o.value is None for o in inst_pts)
                        and owner_ctx is not None
                    ):
                        cand_objs.extend(self.state.get_points_to(owner_ctx))
                elif owner_ctx is not None:
                    cand_objs.extend(self.state.get_points_to(owner_ctx))
                bound_super_objects = [
                    SuperObject(
                        context=super_recv.context,
                        alloc_site=AllocSite(call.call_site.statement, AllocKind.OBJECT),
                        start_type=super_recv.start_type,
                        receiver=recv_obj,
                        receiver_type=self.state.types.instance_type(recv_obj),
                    )
                    for recv_obj in cand_objs
                ]
                if bound_super_objects:
                    self.solver.handle_new_points_to(
                        target,
                        scope,
                        PointsToSet.from_objects(bound_super_objects, self.state.arena),
                    )

            deps = tuple(d for d in (inst_ctx, owner_ctx) if d is not None)
            if deps:
                self.state.dependencies.subscribe(
                    ("super-get", scope, context, call, super_recv), deps, bind_super
                )
            bind_super()
            return True

        if (
            isinstance(builtin_obj, BuiltinMethodObject)
            and builtin_obj.method_name == "__class_getitem__"
        ):
            receiver = getattr(builtin_obj, "receiver", None)
            if (
                isinstance(receiver, (ClassObject, BuiltinClassObject, BuiltinFunctionObject))
                and call.target is not None
            ):
                target = self.state.get_variable(scope, context, call.target)
                self.solver.handle_new_points_to(
                    target, scope, PointsToSet.singleton(receiver, arena=self.state.arena)
                )
                return True

        if isinstance(builtin_obj, BuiltinMethodObject) and builtin_obj.method_name in {
            "__new__",
            "__init__",
            "__init_subclass__",
        }:
            receiver = getattr(builtin_obj, "receiver", None)
            recv_builtin_name = (
                receiver.function_name
                if isinstance(receiver, BuiltinFunctionObject)
                else (receiver.builtin_name if isinstance(receiver, BuiltinClassObject) else None)
            )
            if recv_builtin_name is not None:
                if recv_builtin_name in (
                    {"object"}
                    | self.state.BUILTIN_METHOD_BASES
                    | {"int", "float", "bool"}
                    | BUILTIN_EXCEPTION_NAMES
                ):
                    if builtin_obj.method_name == "__new__":
                        handled = self._handle_object_new_call(scope, context, call)
                        if recv_builtin_name in BUILTIN_EXCEPTION_NAMES and call.target is not None:
                            self._populate_exception_args(
                                scope, context, call, call.target, recv_builtin_name, 1
                            )
                        if (
                            recv_builtin_name in {"list", "dict", "set", "frozenset", "tuple"}
                            and len(call.args) >= 2
                            and call.target is not None
                        ):
                            elem_var = self.variable_factory.make_variable(
                                f"$builtin_new_elem@{call.call_site.short_id()}"
                            )
                            self.add_constraint(
                                scope,
                                context,
                                LoadConstraint(base=call.args[1], field=elem(), target=elem_var),
                            )
                            self.add_constraint(
                                scope,
                                context,
                                StoreConstraint(base=call.target, field=elem(), source=elem_var),
                            )
                            if recv_builtin_name == "dict":
                                keys_var = self.variable_factory.make_variable(
                                    f"$builtin_new_keys@{call.call_site.short_id()}"
                                )
                                self.add_constraint(
                                    scope,
                                    context,
                                    LoadConstraint(
                                        base=call.args[1], field=dict_keys(), target=keys_var
                                    ),
                                )
                                self.add_constraint(
                                    scope,
                                    context,
                                    StoreConstraint(
                                        base=call.target, field=dict_keys(), source=keys_var
                                    ),
                                )
                        return handled
                    if recv_builtin_name in BUILTIN_EXCEPTION_NAMES:
                        recv_var = getattr(builtin_obj, "receiver_var", None)
                        # The synthetic receiver is already bound, even when its
                        # instance has not reached the worklist yet (LIFO).
                        is_bound_self = recv_var is not None and recv_var.name.startswith(
                            "$super_exc_self@"
                        )
                        if is_bound_self:
                            self._populate_exception_args(
                                scope, context, call, recv_var, recv_builtin_name, 0
                            )
                        elif call.args:
                            self._populate_exception_args(
                                scope, context, call, call.args[0], recv_builtin_name, 1
                            )
                    return True
                if recv_builtin_name == "type" and builtin_obj.method_name == "__new__":
                    return self._handle_type_new_call(scope, context, call)

        builtin_name = getattr(builtin_obj, "function_name", None) or getattr(
            builtin_obj, "builtin_name", None
        )
        if call.target is not None and (
            builtin_name in BUILTIN_EXCEPTION_NAMES
            or builtin_name in {"object", "complex", "range", "enumerate", "map", "filter", "zip"}
        ):
            # These constructors share opaque/iterator heap representations.
            # Retain the constructor identity for type(x) and x.__class__.
            self.add_constraint(
                scope, context, StoreConstraint(call.target, attr("__class__"), call.callee)
            )
        if builtin_name in {"exec", "eval", "compile"}:
            return self.dynamic._handle_dynamic_code_builtin(scope, context, call, builtin_name)
        if builtin_name == "type" and len(call.args) >= 3:
            return self.dynamic._handle_dynamic_type_call(scope, context, call)
        if builtin_name in {"getattr", "setattr", "delattr", "hasattr"} and len(call.args) >= 2:
            name_ctx = self.state.get_variable(scope, context, call.args[1])
            self.state.dependencies.subscribe(
                ("builtin-attribute-name", scope, context, call, builtin_obj),
                (name_ctx,),
                lambda: self._handle_builtin_call(scope, context, call, builtin_obj),
            )
            if not allow_empty_attr_name and self.state.get_points_to(name_ctx).is_empty():
                self.schedule_fallback(
                    ("empty-attr-builtin", scope, context, call, builtin_obj),
                    lambda sc=scope, ctx=context, cc=call, bo=builtin_obj, nc=name_ctx: (
                        bool(self._handle_builtin_call(sc, ctx, cc, bo, allow_empty_attr_name=True))
                        if self.state.get_points_to(nc).is_empty()
                        else False
                    ),
                    stratum=1,
                )
                return True

        # Delegate to handler to generate constraints
        try:
            constraints = handler.handle_builtin_call(scope, context, call, builtin_obj)

            # Add all generated constraints to the solver
            for constraint in constraints:
                self.add_constraint(scope, context, constraint)

            return len(constraints) > 0 or handler.is_precise_builtin(builtin_obj)
        finally:
            ...

    def _populate_exception_args(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        exc_var: "Variable",
        exception_name: str,
        skip: int,
    ) -> None:
        """Use the same argument and attribute flows for explicit base calls."""
        bound = replace(call, target=exc_var, args=call.args[skip:], starred=call.starred[skip:])
        handler = self.builtin_manager.get_handler() if self.builtin_manager else None
        for constraint in exception_arguments(
            scope, context, bound, handler, exception_types=(exception_name,)
        ):
            self.add_constraint(scope, context, constraint)

    def _handle_object_new_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
    ) -> bool:
        """Model ``object.__new__(cls, *args)`` as an instance of ``cls``."""
        if not call.args or call.target is None:
            return True
        cls_var = self.state.get_variable(scope, context, call.args[0])
        target = self.state.get_variable(scope, context, call.target)

        def allocate(obj: ClassObject) -> None:
            alloc_site = AllocSite(call.call_site.statement, AllocKind.INSTANCE)
            alloc_context = context
            if self.context_selector:
                alloc_context = self.context_selector.select_alloc_context(context, alloc_site, obj)
            instance = InstanceObject(alloc_context, alloc_site, obj)
            self.state.instance_origins.add((scope, instance))
            self.solver.handle_new_points_to(
                target, scope, PointsToSet.singleton(instance, arena=self.state.arena)
            )

        self.state.on_each_object(
            ("object-new", call.call_site, cls_var),
            cls_var,
            allocate,
            obj_types=ClassObject,
            immediate=True,
        )
        return True

    def _handle_type_new_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
    ) -> bool:
        """Model ``type.__new__(mcls, name, bases, ns)``.

        Inside a metaclass ``__new__`` (where ``mcls`` is a user metaclass
        ``ClassObject``), the concrete class is owned by class construction, so
        publish a ``TypeNewObject`` marker.  When called directly as
        ``type.__new__(type, name, bases, ns)`` outside metaclass construction,
        delegate to ``_handle_dynamic_type_call`` so the dynamically created
        class is materialized with its bases and namespace.
        """
        if call.target is None:
            return True
        target = self.state.get_variable(scope, context, call.target)
        in_dunder_new = getattr(scope.stmt, "name", None) == "__new__"
        if len(call.args) >= 4 and not (call.starred and call.starred[0]):
            mcls_ctx = self.state.get_variable(scope, context, call.args[0])
            shifted_call = CallConstraint(
                callee=call.callee,
                args=call.args[1:],
                kwargs=call.kwargs,
                target=call.target,
                call_site=call.call_site,
                starred=call.starred[1:] if call.starred else (),
            )
            emitted_marker = False
            dispatched_dynamic = False

            def on_mcls(obj: "AbstractObject") -> None:
                nonlocal emitted_marker, dispatched_dynamic
                is_type_builtin = (
                    isinstance(obj, BuiltinFunctionObject) and obj.function_name == "type"
                ) or (isinstance(obj, BuiltinClassObject) and obj.builtin_name == "type")
                if is_type_builtin and not in_dunder_new and not dispatched_dynamic:
                    dispatched_dynamic = True
                    self.dynamic._handle_dynamic_type_call(scope, context, shifted_call)
                if (isinstance(obj, ClassObject) or in_dunder_new) and not emitted_marker:
                    emitted_marker = True
                    marker = TypeNewObject(
                        context=context,
                        alloc_site=AllocSite(call.call_site.statement, AllocKind.CLASS),
                        namespace_ctx=self.state.get_variable(scope, context, call.args[3]),
                    )
                    self.solver.handle_new_points_to(
                        target, scope, PointsToSet.singleton(marker, arena=self.state.arena)
                    )

            self.state.on_each_object(
                ("type-new-dispatch", scope, context, call),
                mcls_ctx,
                on_mcls,
            )
            return True
        marker = TypeNewObject(
            context=context,
            alloc_site=AllocSite(call.call_site.statement, AllocKind.CLASS),
        )
        self.solver.handle_new_points_to(
            target, scope, PointsToSet.singleton(marker, arena=self.state.arena)
        )
        return True
