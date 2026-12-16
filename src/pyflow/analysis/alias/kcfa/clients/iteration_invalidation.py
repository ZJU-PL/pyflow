"""Find size-changing writes on paths back to a for-loop header."""

from collections import defaultdict
from pyflow.ir.canonical import AllocDict, Branch, Call, ConstOperand, Copy, StoreSubscr

from ..analysis.pointer.kcfa.object import DictObject, ListObject, SetObject
from ..derived import DerivedFacts
from ..derived.modref import RESIZERS
from .reports import WriteChecks, WriteReport, _location


def _loop_body(graph, site):
    """Match the synthetic next to iter. Only include blocks on a path
    back to the header, excluding break/return, loop-else and following code.
    """
    blocks = graph.block_map()
    for header in graph.blocks:
        if header.label != "for_hdr" or not isinstance(header.terminator, Branch):
            continue
        step = next(
            (
                i
                for i in header.instrs
                if isinstance(i, Call)
                and i.is_synthetic
                and i.pos_args
                and i.pos_args[0][0] == site.target
            ),
            None,
        )
        if step is None:
            continue
        successors = {}
        todo = [header.terminator.true_target]
        while todo:
            bid = todo.pop()
            if bid in successors or bid in (header.block_id, header.terminator.false_target):
                continue
            block = blocks[bid]
            # A break can re-enter this loop through an enclosing loop.
            if block.label == "for_after" and block.terminator.span == site.span:
                continue
            successors[bid] = graph.normal_successors(bid) + graph.exception_successors(bid)
            todo.extend(successors[bid])
        incoming = defaultdict(set)
        for bid, succs in successors.items():
            for succ in succs:
                incoming[succ].add(bid)
        todo = [header.block_id]
        body = set()
        while todo:
            for bid in incoming[todo.pop()] - body:
                body.add(bid)
                todo.append(bid)
        sites = {
            i
            for bid in body
            for i in (*blocks[bid].instrs, blocks[bid].terminator)
            if site.span.lineno <= i.span.lineno <= site.span.end_lineno
        }
        keys = {i.target for i in sites if isinstance(i, Copy) and i.src == step.target}
        return sites, keys
    return None


def _resize(access, scope, keys):
    obj = access.target
    if not any(
        isinstance(obj, cls) and access.operation in methods for cls, methods in RESIZERS.items()
    ):
        return False
    if isinstance(obj, DictObject) and isinstance(access.site, StoreSubscr):
        index = access.site.index
        if access.scope == scope and index in keys:
            return False
        # An update of a literal key already present in the dictionary
        # initializer is normally a replacement. Don't use final heap keys:
        # those include the very insertion under review.
        initial = obj.alloc_site.stmt
        if isinstance(index, ConstOperand) and isinstance(initial, AllocDict):
            if any(key == index for key, _ in initial.entries):
                return False
    return True


def check_iteration_invalidation(facts: DerivedFacts) -> WriteReport:
    query = facts.modref
    checks = WriteChecks(query)
    for scope, site, objects in query.loops:
        graph = query.graph(scope)
        loop = _loop_body(graph, site) if graph else None
        owners = set()
        for obj in objects:
            if isinstance(obj, (DictObject, ListObject, SetObject)):
                owners.add(obj)
            owners.update(query.views.get(obj, ()))
        if objects and not owners:
            continue
        key = checks.check(
            "iteration_invalidation",
            _location(scope, site),
            known=bool(owners and loop),
            objects=owners,
            scopes=(scope,),
            sites=({site} | loop[0]) if loop else {site},
        )
        if not loop:
            continue
        sites, keys = loop
        if not all(isinstance(o, DictObject) or o in query.key_views for o in objects):
            keys = set()
        for access in query.effects(scope, sites=sites):
            if access.write and access.target in owners and _resize(access, scope, keys):
                checks.report(key, access, origin_scope=scope)

    return checks.finish()
