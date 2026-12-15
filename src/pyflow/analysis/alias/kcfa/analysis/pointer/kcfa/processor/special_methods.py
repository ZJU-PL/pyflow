"""Python protocol dispatch for implicit operations and optional hooks.

Instance protocols use type-only descriptor lookup. A class receiver instead
looks up the method on its metaclass and passes the class explicitly. Ordinary
attribute hooks (including __getattr__ itself) use the low-level field reader
so resolving a hook does not recursively invoke it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from ..constraints import AttrReadConstraint, CallConstraint
from ..context import CallSite
from ..heap_model import attr
from ..object import ClassObject, InstanceObject
from ..points_to_set import PointsToSet
from ..stable_key import stable_token
from ..type_ref import TypeRefKind
from ..variable import Variable, VariableKind

if TYPE_CHECKING:
    from ..solver import PointerSolver


class SpecialMethods:
    def __init__(self, solver: "PointerSolver"):
        self.solver = solver
        self.state = solver.state

    def _read_field(self, scope, context, owner, field, target):
        solver = self.solver
        if solver.processor.handle_field_read(solver, scope, context, owner, field, target):
            return
        if solver._custom_processor and solver.attributes.handle_field_read(
            solver, scope, context, owner, field, target
        ):
            return
        owner_scope = self.state.get_internal_scope(owner) or scope
        raw = self.state.raw_field(owner_scope, owner.context, owner, field)
        self.state._add_var_points_flow(raw, self.state.get_variable(scope, context, target))

    def invoke(self, scope, context, obj, receiver, name, call: CallConstraint):
        """Bind one receiver to a call, retaining all argument and return channels."""
        solver = self.solver
        if isinstance(obj, (InstanceObject, ClassObject)) and not solver._custom_processor:
            solver.attributes.resolver.resolve_special(
                solver,
                scope,
                obj,
                AttrReadConstraint(receiver, name, call.callee, call.call_site, type_only=True),
            )
        elif not (
            isinstance(obj, InstanceObject)
            and solver.processor.handle_dunder_read(
                solver, scope, context, obj, attr(name), call.callee
            )
        ):
            self._read_field(scope, context, obj, attr(name), call.callee)
        solver.add_constraint(scope, context, call)

    def probe(self, scope, obj, receiver, name, site):
        """Call a zero-argument implicit hook for its effects, if present."""
        call_site = CallSite(
            statement=site or obj.class_obj.ir, scope_name=scope.stmt.get_qualname()
        )
        token = stable_token(receiver, call_site, name)
        callee = Variable(f"$optional_callee@protocol_{name}_{token}", VariableKind.TEMPORARY)
        call = CallConstraint(callee=callee, args=(), kwargs=(), target=None, call_site=call_site)
        self.invoke(scope, scope.context, obj, receiver, name, call)

    def call_object(self, scope, context, obj, call: CallConstraint):
        # Alternatives of the same call share a target. Nested callable
        # objects key by receiver so cycles reuse the first constraint.
        key = obj if call.callee.name.startswith("$call@") else call.callee
        token = stable_token(key, call.args, call.kwargs, call.target, call.starred)
        target = self.solver.variable_factory.make_variable(
            f"$call@{call.call_site.short_id()}@{token}"
        )
        self.invoke(scope, context, obj, call.callee, "__call__", replace(call, callee=target))

    def _defines_bool(self, cls):
        variants = self.state.class_variants(cls)
        return bool(variants) and all(
            not variant.widened
            and any(
                ref.kind is TypeRefKind.USER
                and isinstance(ref.target, ClassObject)
                and "__bool__" in ref.target.ir.get_definitely_declared_names()
                for ref in variant.mro
            )
            for variant in variants
        )

    def _protocol_target(self, scope, context, call, receiver, name, forward_result):
        if name != "__len__":
            return call.target if forward_result else None
        # The length may itself require __index__. Preserve this dependency
        # across summaries without returning the length object from bool().
        token = stable_token(receiver, call.call_site)
        length = Variable(f"$length_result@{token}", VariableKind.TEMPORARY)
        index = Variable(f"$optional_callee@protocol_index@{token}", VariableKind.TEMPORARY)
        self.solver.add_constraint(
            scope,
            context,
            AttrReadConstraint(length, "__index__", index, call.call_site, type_only=True),
        )
        self.solver.add_constraint(
            scope,
            context,
            CallConstraint(callee=index, args=(), kwargs=(), target=None, call_site=call.call_site),
        )
        return length

    def watch(
        self,
        scope,
        context,
        call,
        receiver,
        name,
        args=(),
        forward_result=False,
        *,
        truth_fallback=False,
    ):
        """Call a builtin operation's user-defined protocol on current and future receivers."""
        state = self.state
        source = state.get_variable(scope, context, receiver)
        key = (
            "builtin-user-protocol",
            scope,
            context,
            call,
            receiver,
            name,
            args,
            forward_result,
            truth_fallback,
        )
        invocation = None

        def dispatch(obj):
            nonlocal invocation
            if truth_fallback and isinstance(obj, ClassObject):
                variants = state.class_variants(obj)
                if variants and all(
                    not variant.widened
                    and isinstance(variant.metaclass.target, ClassObject)
                    and self._defines_bool(variant.metaclass.target)
                    for variant in variants
                ):
                    return
            if (
                truth_fallback
                and isinstance(obj, InstanceObject)
                and self._defines_bool(obj.class_obj)
            ):
                assigned = state.raw_field(scope, context, obj, attr("__class__"))
                if not state.get_points_to(assigned):
                    state.dependencies.subscribe_once_nonempty(
                        ("truth-reassigned", key, obj), (assigned,), lambda: dispatch(obj)
                    )
                    return

            if invocation is None:
                callee = Variable(
                    f"$optional_callee@protocol_{name}_{stable_token(receiver)}@{call.call_site.short_id()}",
                    VariableKind.TEMPORARY,
                )
                invocation = CallConstraint(
                    callee=callee,
                    args=args,
                    kwargs=(),
                    target=self._protocol_target(
                        scope, context, call, receiver, name, forward_result
                    ),
                    call_site=call.call_site,
                )
            self.invoke(scope, context, obj, receiver, name, invocation)

        state.on_each_object(
            key, source, dispatch, obj_types=(InstanceObject, ClassObject), immediate=True
        )

    def optional(
        self,
        scope,
        context,
        *,
        owner,
        field,
        key_,
        args_factory,
        kwargs,
        target,
        call_site,
    ) -> None:
        method_var = Variable(
            name=f"$optional_method@{stable_token(key_)}",
            kind=VariableKind.TEMPORARY,
        )
        method_ctx = self.state.get_variable(scope, context, method_var)
        self._read_field(scope, context, owner, field, method_var)
        self.schedule(
            scope,
            context,
            method_ctx,
            key_,
            args_factory,
            kwargs,
            target,
            call_site,
        )

    def schedule(
        self,
        scope,
        context,
        callee_ctx,
        key_,
        args_factory,
        kwargs,
        target,
        call_site,
        *,
        callee_filter=None,
    ) -> None:
        def dispatch_callee(callee) -> None:
            if callee_filter is not None and not callee_filter(callee):
                return
            isolated = Variable(
                name=f"$optional_callee@{stable_token(key_)}@{stable_token(callee)}",
                kind=VariableKind.TEMPORARY,
            )
            isolated_ctx = self.state.get_variable(scope, context, isolated)
            self.solver.handle_new_points_to(
                isolated_ctx, scope, PointsToSet.singleton(callee, arena=self.state.arena)
            )
            self.solver.add_constraint(
                scope,
                context,
                CallConstraint(
                    callee=isolated,
                    args=tuple(args_factory(callee)),
                    kwargs=tuple(kwargs),
                    target=target,
                    call_site=call_site,
                ),
            )

        self.state.on_each_object(("optional-call", key_), callee_ctx, dispatch_callee)
