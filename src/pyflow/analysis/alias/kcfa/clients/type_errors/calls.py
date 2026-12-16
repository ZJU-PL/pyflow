"""Check call shapes and runtime values against declarations and stubs."""

from __future__ import annotations

from collections import defaultdict

from pyflow.ir.canonical import Call, Return, LoadAttr
from pyflow.language.modules.type_stubs import StubResolver

from ...analysis.pointer.kcfa.call_binding import BindingStatus, bind_arguments, mapping_key_hints
from ...analysis.pointer.kcfa.events import PointerEventKind
from ...analysis.pointer.kcfa.object import (
    BuiltinFunctionObject,
    FunctionObject,
    MethodObject,
    ModuleObject,
    NativeObject,
)
from ...derived.operation_support import compatible
from ...derived.runtime_types import TypeSet, annotation_types
from .operations import check_builtin


def _accepts(actual, expected):
    decisions = {compatible(actual, t) for t in expected.names}
    if True in decisions:
        return True
    if None in decisions or expected.reasons or not decisions:
        return None
    return False


def _check_annotation(checks, values, site, code, name, value, expected, *, hints=()):
    if not expected.names:
        return
    checks.add(
        values.scope,
        site,
        code,
        name,
        (value, expected),
        outcomes={_accepts(t, expected) for t in value.names},
        hints=hints,
    )


def check_return(checks, values, site):
    meta = values.graph.func_meta
    if (
        not meta
        or not meta.return_annotation_text
        or meta.is_generator
        or meta.is_stub_body
        or not isinstance(site, Return)
    ):
        return
    value = values(site.value) if site.value is not None else TypeSet.known("NoneType")
    _check_annotation(
        checks,
        values,
        site,
        "invalid-return-type",
        "return",
        value,
        annotation_types(meta.return_annotation_text),
    )


def _arguments(site, params):
    positional = [(n, t) for n, t, k in params if k in {"posonly", "pos_or_kw"}]
    for (operand, starred), (name, annotation) in zip(site.pos_args, positional):
        if starred:
            break
        yield name, operand, annotation
    by_name = {n: t for n, t, k in params if k in {"pos_or_kw", "kwonly"}}
    for key, operand in site.kw_args:
        if key in by_name:
            yield key, operand, by_name[key]


class Calls:
    def __init__(self, facts, stub_resolver):
        self.facts = facts
        self.calls = defaultdict(dict)
        self.resolver = stub_resolver or StubResolver(enable_cache=False)
        self.stubs = {}
        for e in facts.result.relations.events():
            if e.kind == PointerEventKind.CALL:
                site = e.constraint.call_site.statement
                if isinstance(site, Call) and not site.is_optional and not site.is_synthetic:
                    self.calls[e.scope, site][e.abstract_object] = e.constraint

    def signatures(self, qualified):
        if qualified not in self.stubs:
            module, _, name = qualified.rpartition(".")
            stub = self.resolver.resolve(module) if module and not module.startswith("<") else None
            signatures = [s for s in stub.info.functions if s.name == name] if stub else []
            if stub and not signatures:
                # Standard modules re-export some functions from C extensions.
                for imp in stub.info.imports:
                    for original, alias in imp.names:
                        if imp.module and (alias or original) == name:
                            source = self.resolver.resolve(imp.module)
                            if source:
                                signatures.extend(
                                    s for s in source.info.functions if s.name == original
                                )
            self.stubs[qualified] = signatures
        return self.stubs[qualified]

    def check_stub(self, checks, values, site, qualified, reasons):
        stubs = self.signatures(qualified)
        if not stubs:
            return
        # A supported overload suffices. Do not reject if an
        # alternative's signature cannot be interpreted.
        params = defaultdict(list)
        for stub in stubs:
            signature = [(n, t, stub.param_kinds.get(n, "pos_or_kw")) for n, t in stub.params]
            for name, operand, annotation in _arguments(site, signature):
                params[name, operand].append(annotation_types(annotation))
        for (name, operand), alternatives in params.items():
            if len(alternatives) != len(stubs):
                continue
            expected = TypeSet()
            for types in alternatives:
                expected = expected.join(types)
            _check_annotation(
                checks,
                values,
                site,
                "invalid-argument-type",
                f"{qualified}:{name}",
                values(operand),
                expected,
                hints=reasons,
            )
        if site.target is not None:
            returns = TypeSet()
            for stub in stubs:
                returns = returns.join(annotation_types(stub.returns))
            if returns.names:
                values.hints[site.target] = returns.suggested(f"stub:{qualified}")

    def check(self, checks, values, site):
        scope = values.scope
        targets = self.calls.get((scope, site), {})
        if not targets:
            member = values.defs.get(site.callee)
            if isinstance(member, LoadAttr):
                for owner in self.facts.modref.register_objects(scope, member.base):
                    if isinstance(
                        owner, ModuleObject
                    ) and "/kcfa/stubs/" in owner.ir.filename.replace("\\", "/"):
                        self.check_stub(
                            checks,
                            values,
                            site,
                            owner.ir.get_qualname() + "." + member.attr,
                            ("stub-only-callee",),
                        )
            return
        reasons = ("multiple-callees",) if len(targets) > 1 else ()
        state = self.facts.result.state
        for obj, call in targets.items():
            if isinstance(obj, BuiltinFunctionObject):
                if len(targets) == 1:
                    check_builtin(checks, values, site, obj.function_name)
                continue
            if isinstance(obj, NativeObject):
                qualified = obj.access_path
                external = True
            elif isinstance(obj, FunctionObject):
                qualified = obj.ir.qualname
                external = "/kcfa/stubs/" in obj.ir.filename.replace("\\", "/")
            else:
                continue
            if external:
                self.check_stub(checks, values, site, qualified, reasons)
                continue

            meta = obj.ir.func_meta
            if not meta:
                continue
            leading = int(
                isinstance(obj, MethodObject)
                and not obj.ir.is_static_method
                and (obj.instance_obj is not None or obj.ir.is_class_method)
            )
            bound = bind_arguments(
                state, scope, scope.context, obj.ir.args, call, leading_positional=leading
            )
            outcome = {
                BindingStatus.VALID: True,
                BindingStatus.DEFINITELY_INVALID: False,
                BindingStatus.MAYBE_VALID: None,
            }[bound.status]
            detail = "; ".join(bound.diagnostics)
            if bound.missing:
                # Runtime changes to defaults can repair a missing argument.
                if any(
                    callee.stmt == obj.ir and pos == site
                    for pos, callee in self.facts.modref.calls.get(scope, ())
                ):
                    outcome = None
            params = [(p.name, p.annotation_text, p.kind) for p in meta.params[leading:]]
            outcomes = {outcome}
            if not obj.ir.args.kwarg:
                accepted = {n for n, _, kind in params if kind in {"pos_or_kw", "kwonly"}}
                for key, source in call.kwargs:
                    if key is not None:
                        continue
                    var = self.facts.result.relations.resolve(scope, scope.context, source)
                    alternatives = mapping_key_hints(state, var)
                    if not alternatives:
                        continue
                    unexpected = set.union(*(set(keys) - accepted for keys in alternatives))
                    if unexpected:
                        detail = "unexpected unpacked keyword(s): " + ", ".join(sorted(unexpected))
                        # A mutable dictionary may have changed since its allocation.
                        outcomes.add(False)
                        outcomes.add(None)
            checks.add(
                scope,
                site,
                "invalid-argument-binding",
                qualified + (": " + detail if detail else ""),
                (values(site.callee),),
                outcomes=outcomes,
                hints=reasons,
            )
            for name, operand, annotation in _arguments(site, params):
                if annotation:
                    _check_annotation(
                        checks,
                        values,
                        site,
                        "invalid-argument-type",
                        f"{qualified}:{name}",
                        values(operand),
                        annotation_types(annotation),
                        hints=reasons,
                    )
            if meta.return_annotation_text and site.target is not None and not meta.is_async:
                values.hints[site.target] = annotation_types(meta.return_annotation_text).suggested(
                    f"return-annotation:{qualified}"
                )
