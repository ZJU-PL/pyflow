"""Supplement missing facts without inserting guessed objects into the solver."""

from __future__ import annotations

from collections import defaultdict
from pyflow.ir.canonical import (
    AllocDict,
    AllocSequence,
    Call,
    CompareOp,
    CompareOpKind,
    ConstOperand,
    Copy,
    GuardNarrow,
    LoadAttr,
    Phi,
    Reg,
    Return,
    StorageKind,
    StoreAttr,
)
from ...derived.runtime_types import TypeSet, annotation_types


def _literal(value, defs):
    if isinstance(value, ConstOperand):
        return TypeSet.known(type(value.value).__name__)
    ins = defs.get(value)
    if isinstance(ins, AllocSequence):
        return TypeSet.known(ins.kind.value)
    if isinstance(ins, AllocDict):
        return TypeSet.known("dict")
    return TypeSet()


def _return_hint(graph):
    annotation = graph.func_meta.return_annotation_text
    if annotation:
        return annotation_types(annotation)
    defs = {getattr(i, "target", None): i for _, i in graph.iter_instrs()}
    result = TypeSet()
    for block in graph.blocks:
        if isinstance(block.terminator, Return):
            result = result.join(_literal(block.terminator.value, defs))
    return result


def _usages(graph, defs):
    calls = defaultdict(list)
    for _, site in graph.iter_instrs():
        if isinstance(site, Call):
            load = defs.get(site.callee)
            if (
                isinstance(load, LoadAttr)
                and isinstance(load.base, Reg)
                and load.base.storage is StorageKind.PARAM
            ):
                calls[load.base].append((load.attr, site))
    return calls


def _score(methods, uses):
    score = 0
    for name, call in uses:
        if name not in methods:
            return None
        params = methods[name].func_meta.params
        keys = {p.name for p in params if p.kind in ("kwonly", "pos_or_kw")}
        for key, _ in call.kw_args:
            if key in keys:
                score += 3
            elif key and not any(p.kind == "varkw" for p in params):
                return None
        positional = sum(p.kind in ("posonly", "pos_or_kw") for p in params)
        supplied = len(call.pos_args) + int(not methods[name].is_static_method)
        if supplied > positional and not any(p.kind == "vararg" for p in params):
            return None
        score += 1 + (supplied == positional)
    return score


class Evidence:
    """Index declarations, likely receivers, and simple dominating field writes."""

    def __init__(self, facts, *, infer_usage, refine_members):
        self.facts = facts
        self.q = facts.modref
        self.runtime = facts.runtime_types
        self.classes = {}
        self.infer_usage = infer_usage
        self.refine_members = refine_members
        self.callers = defaultdict(set)
        self.member_hints = defaultdict(lambda: defaultdict(TypeSet))
        self.method_index = defaultdict(set)
        for caller, edges in self.q.calls.items():
            for site, callee in edges:
                self.callers[callee].add((caller, site))
        for scope in self.q.scopes:
            if scope != scope.module:
                continue
            graph = self.q.graph(scope)
            if graph is None:
                continue
            for cls in graph.iter_all_scopes():
                if cls.lexical.kind != "class":
                    continue
                methods = {m.name: m for m in cls.subscopes if m.func_meta}
                self.classes[cls.qualname] = methods
                for name, method in methods.items():
                    self.method_index[name].add(cls.qualname)
                    self._member_defaults(cls.qualname, method)

    def _member_defaults(self, cls, graph):
        meta = graph.func_meta
        if not meta.params or not graph.is_instance_method:
            return
        params = {p.name: p for p in meta.params}
        defs = {getattr(i, "target", None): i for _, i in graph.iter_instrs()}
        for _, i in graph.iter_instrs():
            if (
                not isinstance(i, StoreAttr)
                or not isinstance(i.base, Reg)
                or i.base.name != meta.params[0].name
            ):
                continue
            value = _literal(i.value, defs)
            if isinstance(i.value, Reg) and i.value.storage is StorageKind.PARAM:
                param = params.get(i.value.name)
                if param and param.has_default:
                    value = value.join(_literal(param.default, defs))
                if param and param.annotation_text:
                    value = value.join(annotation_types(param.annotation_text))
            if value.names:
                fields = self.member_hints[cls]
                fields[i.attr] = fields[i.attr].join(value)

    def usage(self, scope, graph, defs):
        hints = {}
        if not self.infer_usage or not graph.func_meta:
            return hints
        for param, uses in _usages(graph, defs).items():
            if self.q.register_objects(scope, param):
                continue
            candidates = set.intersection(*(self.method_index[name] for name, _ in uses))
            scores = {name: _score(self.classes[name], uses) for name in candidates}
            scores = {name: v for name, v in scores.items() if v is not None}
            if not scores:
                continue
            best = max(scores.values())
            winners = [name for name, v in scores.items() if v == best]
            if len(winners) != 1:
                continue
            winner = winners[0]
            for method, call in uses:
                types = _return_hint(self.classes[winner][method])
                if types.names:
                    hints[call.target] = types.suggested(f"usage:{winner}.{method}")
        return hints

    def latest_write(self, scope, load):
        """Only narrow single-receiver, single-caller, straight-line histories."""
        callers = self.callers.get(scope, ())
        if not self.refine_members or len(callers) != 1:
            return None
        caller, call = next(iter(callers))
        graph = self.q.graph(caller)
        owners = self.q.register_objects(scope, load.base)
        if (
            not graph
            or len(graph.blocks) != 1
            or len(owners) != 1
            or len(self.q.graph(scope).blocks) != 1
        ):
            return None
        for earlier in self.q.graph(scope).blocks[0].instrs:
            if earlier == load:
                break
            if isinstance(earlier, (Call, StoreAttr)):
                return None
        latest = None
        for site in graph.blocks[0].instrs:
            if site == call:
                return latest
            if isinstance(site, StoreAttr) and site.attr == load.attr:
                targets = self.q.register_objects(caller, site.base)
                if targets & owners:
                    latest = self.runtime.operand(caller, site.value) if targets == owners else None
            if not isinstance(site, Call):
                continue
            callees = [s for pos, s in self.q.calls.get(caller, ()) if pos == site]
            if len(callees) != 1:
                latest = None
                continue
            callee = callees[0]
            body = self.q.graph(callee)
            if not body or len(body.blocks) != 1:
                latest = None
                continue
            for ins in body.blocks[0].instrs:
                if isinstance(ins, Call):
                    latest = None
                if isinstance(ins, StoreAttr) and ins.attr == load.attr:
                    targets = self.q.register_objects(callee, ins.base)
                    if targets & owners:
                        latest = (
                            self.runtime.operand(callee, ins.value) if targets == owners else None
                        )
        return None


class Operands:
    """Type evidence at an instruction, with a separate speculative overlay."""

    def __init__(self, evidence, scope):
        self.evidence = evidence
        self.scope = scope
        self.graph = evidence.q.graph(scope)
        self.defs = {
            i.target: i
            for _, i in self.graph.iter_instrs()
            if isinstance(getattr(i, "target", None), Reg)
        }
        self.params = (
            {p.name: p for p in self.graph.func_meta.params} if self.graph.func_meta else {}
        )
        self.hints = evidence.usage(scope, self.graph, self.defs)
        self.block = None
        self._none_paths = defaultdict(list)
        self._member_tests = defaultdict(list)
        for block in self.graph.blocks:
            cond = self.defs.get(getattr(block.terminator, "cond", None))
            if not isinstance(cond, CompareOp) or cond.op not in (
                CompareOpKind.IS,
                CompareOpKind.IS_NOT,
            ):
                continue
            if not isinstance(cond.right, ConstOperand) or cond.right.value is not None:
                continue
            start = (
                block.terminator.true_target
                if cond.op == CompareOpKind.IS
                else block.terminator.false_target
            )
            self._none_paths[cond.left].append(start)
            tested = self.defs.get(cond.left)
            if isinstance(tested, LoadAttr):
                self._member_tests[tested.base, tested.attr].append(
                    (block.block_id, cond.span.lineno, start)
                )
        self._reachable = {}

    def _can_reach(self, start, target=None):
        if start not in self._reachable:
            todo = [start]
            seen = set()
            while todo:
                bid = todo.pop()
                if bid not in seen:
                    seen.add(bid)
                    todo.extend(self.graph.normal_successors(bid))
            self._reachable[start] = seen
        return (self.block if target is None else target) in self._reachable[start]

    def __call__(self, operand):
        runtime = self.evidence.runtime
        types = runtime.operand(self.scope, operand)
        if not isinstance(operand, Reg):
            return types
        seen = set()
        while operand not in seen:
            seen.add(operand)
            site = self.defs.get(operand)
            if isinstance(site, Copy):
                operand = site.src
                continue
            if isinstance(site, Phi):
                # Only consider a tested SSA value if it survived on an
                # incoming edge reachable from the None branch.
                for pred, source in site.incoming:
                    incoming = runtime.operand(self.scope, source)
                    if not incoming.names:
                        types = types.join(TypeSet(reasons=frozenset({"unknown-branch"})))
                    if not incoming.names and any(
                        self._can_reach(start, pred) for start in self._none_paths.get(source, ())
                    ):
                        types = types.join(TypeSet.known("NoneType").suggested("none-branch"))
            if isinstance(site, GuardNarrow) and site.guard.exclude_none:
                return types
            if isinstance(site, LoadAttr):
                if len(types.names) > 1:
                    latest = self.evidence.latest_write(self.scope, site)
                    if (
                        latest
                        and latest.names
                        and latest.names < types.names
                        and not latest.reasons
                    ):
                        return latest.suggested("straight-line-member-write")
                if (
                    not types.names
                    and self.graph.is_instance_method
                    and isinstance(site.base, Reg)
                    and site.base.storage is StorageKind.PARAM
                    and site.base.name == self.graph.func_meta.params[0].name
                ):
                    # A later check of this same member is evidence of
                    # optionality, not a proof of a value at the earlier read.
                    for block, line, branch in self._member_tests[site.base, site.attr]:
                        if (
                            site.span.lineno < line and self._can_reach(self.block, block)
                        ) or self._can_reach(branch):
                            return types.join(
                                TypeSet.known("NoneType").suggested("optional-member")
                            )
                    cls = self.graph.qualname.rsplit(".", 1)[0]
                    hints = self.evidence.member_hints[cls].get(site.attr)
                    if hints:
                        return types.join(hints.suggested("member-default"))
            if not types.names and operand in self.hints:
                return types.join(self.hints[operand])
            if operand.storage is StorageKind.PARAM and not types.names:
                param = self.params.get(operand.name)
                if param and param.annotation_text:
                    types = types.join(
                        annotation_types(param.annotation_text).suggested("parameter-annotation")
                    )
                if param and param.has_default and isinstance(param.default, ConstOperand):
                    types = types.join(
                        TypeSet.known(type(param.default.value).__name__).suggested("default")
                    )
            if not types.names and any(
                self._can_reach(start) for start in self._none_paths.get(operand, ())
            ):
                types = types.join(TypeSet.known("NoneType").suggested("none-branch"))
            break
        return types
