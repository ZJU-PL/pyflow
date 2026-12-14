"""Iterative Nuutila strongly connected components algorithm."""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Dict, Hashable, Iterable, List, Optional, Set, Tuple, TypeVar

T = TypeVar("T", bound=Hashable)


def nuutila_sccs(
    nodes: Iterable[T],
    succ: Callable[[T], Optional[Iterable[T]]],
) -> Tuple[List[T], Dict[T, T]]:
    """Compute SCCs reachable from ``nodes`` in reverse topological order.

    Uses an iterative implementation of Nuutila and Soisalon-Soininen's
    algorithm so deep pointer-flow chains never hit Python's recursion limit.

    Returns:
        ``(reps_rev_topo, node_to_rep)`` where ``reps_rev_topo`` lists each
        component's representative in reverse topological order and
        ``node_to_rep`` maps every visited node to its component representative.
    """
    visit_order: Dict[T, int] = {}
    rep: Dict[T, T] = {}
    in_component: Set[T] = set()
    scc_stack: List[T] = []
    reps_rev_topo: List[T] = []
    dfs_stack: List[List[object]] = []
    next_index = 1

    for start in nodes:
        if start in visit_order:
            continue
        visit_order[start] = next_index
        next_index += 1
        rep[start] = start
        dfs_stack.append([start, iter(succ(start) or ()), None])

        while dfs_stack:
            frame = dfs_stack[-1]
            v: T = frame[0]  # type: ignore[assignment]
            it = frame[1]
            pending_child: Optional[T] = frame[2]  # type: ignore[assignment]
            if pending_child is not None:
                frame[2] = None
                if pending_child not in in_component:
                    rv = rep[v]
                    rw = rep[pending_child]
                    if visit_order[rw] < visit_order[rv]:
                        rep[v] = rw

            try:
                w: T = next(it)  # type: ignore[arg-type]
            except StopIteration:
                dfs_stack.pop()
                if rep[v] == v:
                    in_component.add(v)
                    dv = visit_order[v]
                    while scc_stack and visit_order[scc_stack[-1]] > dv:
                        w = scc_stack.pop()
                        in_component.add(w)
                        rep[w] = v
                    reps_rev_topo.append(v)
                else:
                    scc_stack.append(v)
                continue

            if w not in visit_order:
                frame[2] = w
                visit_order[w] = next_index
                next_index += 1
                rep[w] = w
                dfs_stack.append([w, iter(succ(w) or ()), None])
            elif w not in in_component:
                rv = rep[v]
                rw = rep[w]
                if visit_order[rw] < visit_order[rv]:
                    rep[v] = rw

    return reps_rev_topo, rep


def extract_nontrivial_sccs(
    reps_rev_topo: Iterable[T],
    node_to_rep: Dict[T, T],
) -> List[Tuple[T, List[T]]]:
    """Group visited nodes by representative and return SCCs with >= 2 nodes."""
    groups: Dict[T, List[T]] = defaultdict(list)
    for node, comp_rep in node_to_rep.items():
        groups[comp_rep].append(node)
    result: List[Tuple[T, List[T]]] = []
    for comp_rep in reps_rev_topo:
        members = groups.get(comp_rep)
        if members and len(members) > 1:
            result.append((comp_rep, members))
    return result
