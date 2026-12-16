"""Read-only query interface over PointerSolver state."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Dict, List, Tuple, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.graph.call_graph import AbstractCallGraph

from ..constraints import (
    AttrReadConstraint,
    AwaitConstraint,
    CallConstraint,
    LoadConstraint,
    LoadSubscrConstraint,
)
from ..heap_model import Field
from ..object import AbstractObject, BuiltinClassObject, BuiltinFunctionObject, BuiltinMethodObject
from ..pointer_flow_graph import NormalNode
from ..points_to_set import PointsToSet
from ..solver_interface import ISolverQuery
from ..state import PointerAnalysisState
from ..unknown_tracker import UnknownKind, UnknownTracker
from ..variable import Variable


class SolverQuery(ISolverQuery):
    """Expose points-to, alias, call-graph, and diagnostic solver results."""

    def __init__(
        self,
        state: "PointerAnalysisState",
        stats: Dict[str, int],
        unknown_tracker: "UnknownTracker",
        fixpoint_complete: bool,
        frontend_complete: bool,
        semantic_complete: bool,
        incomplete_variables,
        incomplete_scopes,
        global_incomplete_reasons,
    ):
        self._state = state
        self._stats = stats
        self._unknown_tracker = unknown_tracker
        self._fixpoint_complete = fixpoint_complete
        self._frontend_complete = frontend_complete
        self._semantic_complete = semantic_complete
        self._incomplete_variables = incomplete_variables
        self._incomplete_scopes = incomplete_scopes
        self._global_incomplete_reasons = global_incomplete_reasons
        self._complete = fixpoint_complete and frontend_complete and semantic_complete
        self._statistics_cache: Dict[str, Any] | None = None
        self._completeness_predecessors = None

    def points_to(self, var: "Variable") -> "PointsToSet":
        return self._state.get_points_to(var)

    def get_field(self, obj: "AbstractObject", field: "Field") -> "PointsToSet":
        return self._state.raw_field_points_to(obj, field)

    def may_alias(self, v1: "Variable", v2: "Variable") -> bool:
        pts1 = self._state.get_points_to(v1)
        pts2 = self._state.get_points_to(v2)

        if not pts1.intersection(pts2).is_empty():
            return True
        # An unrelated unresolved call need not invalidate these bindings.
        if not all(hasattr(v, "scope") for v in (v1, v2)):
            return not self._complete
        complete, _ = self.completeness_for((v1, v2))
        return not complete

    def call_graph(self) -> "AbstractCallGraph":
        return self._state.call_graph

    def get_statistics(self) -> Dict[str, Any]:
        if self._statistics_cache is None:
            state_stats = self._state.get_statistics()
            unknown_stats = self._unknown_tracker.get_summary()
            stop_reason = "fixpoint" if self._fixpoint_complete else "solver_budget"
            if self._complete:
                incomplete_reason = None
            elif not self._fixpoint_complete:
                incomplete_reason = "solver_budget"
            elif not self._frontend_complete:
                incomplete_reason = "frontend_incomplete"
            else:
                incomplete_reason = "semantic_incomplete"
            self._statistics_cache = {
                **state_stats,
                **self._stats,
                "fixpoint_complete": self._fixpoint_complete,
                "frontend_complete": self._frontend_complete,
                "semantic_complete": self._semantic_complete,
                "complete": self._complete,
                "stop_reason": stop_reason,
                "incomplete_reason": incomplete_reason,
                **unknown_stats,
            }
        return dict(self._statistics_cache)

    def get_unknown_summary(self) -> Dict[str, int]:
        return self._unknown_tracker.get_summary()

    def get_unknown_details(self) -> List[Dict]:
        return self._unknown_tracker.get_detailed_report()

    def _load_completeness_predecessors(self):
        """Index dependencies backwards, including unresolved reads and calls."""
        if self._completeness_predecessors is not None:
            return self._completeness_predecessors
        graph = self._state.pointer_flow_graph
        predecessors = defaultdict(set)
        # Non-normal edges can still point to a node redirected during cycle
        # elimination. Normalize both ends before walking backwards.
        for source, edges in graph.succs.items():
            origin = graph.representative(source)
            for edge in edges:
                predecessors[graph.representative(edge.target)].add(origin)

        for scope, context, constraint in self._state.constraint_definitions:
            if isinstance(constraint, (LoadConstraint, AttrReadConstraint)):
                bases = (constraint.base,)
                target = constraint.target
            elif isinstance(constraint, LoadSubscrConstraint):
                bases = (constraint.base, constraint.index)
                target = constraint.target
            elif isinstance(constraint, CallConstraint) and constraint.target is not None:
                # A known alternative installs return edges only for that
                # callee. Missing alternatives may return additional aliases.
                bases = (constraint.callee,)
                # Builtin summaries can inspect an argument without installing
                # a copy edge (e.g. getattr's name or list's iterable). Missing
                # input facts then affect the result even if a fallback ran.
                callee = self._state.lookup_variable(scope, context, constraint.callee)
                if any(
                    isinstance(
                        obj, (BuiltinClassObject, BuiltinFunctionObject, BuiltinMethodObject)
                    )
                    for obj in self._state.get_points_to(callee)
                ):
                    bases += constraint.args + tuple(arg for _, arg in constraint.kwargs)
                target = constraint.target
            elif isinstance(constraint, AwaitConstraint) and constraint.target is not None:
                bases = (constraint.awaitable,)
                target = constraint.target
            else:
                continue
            target_node = graph.representative(
                NormalNode(self._state.lookup_variable(scope, context, target))
            )
            for base in bases:
                base_node = graph.representative(
                    NormalNode(self._state.lookup_variable(scope, context, base))
                )
                predecessors[target_node].add(base_node)
        self._completeness_predecessors = predecessors
        return predecessors

    def completeness_for(self, variables, *, scopes=()) -> Tuple[bool, Tuple[Dict, ...]]:
        """Return completeness for the dataflow region reaching variables."""
        reasons = list(self._global_incomplete_reasons)
        if not self._fixpoint_complete:
            reasons.append(
                {
                    "kind": UnknownKind.SOLVER_BUDGET.value,
                    "message": "solver did not reach a fixed point",
                }
            )
        if not self._frontend_complete:
            reasons.append(
                {
                    "kind": UnknownKind.TRANSLATION_ERROR.value,
                    "message": "frontend translation was incomplete",
                }
            )

        if not self._incomplete_scopes and not self._incomplete_variables:
            return not reasons, tuple(reasons)

        graph = self._state.pointer_flow_graph
        predecessors = self._load_completeness_predecessors()
        targets = set(variables)
        reaching = {graph.representative(NormalNode(target)) for target in targets}
        queue = deque(reaching)
        while queue:
            for source in predecessors.get(queue.popleft(), ()):
                if source not in reaching:
                    reaching.add(source)
                    queue.append(source)

        if self._incomplete_scopes:
            scopes = set(scopes) | {target.scope for target in targets}
            for node in self._state._normal_nodes.values():
                if (
                    node.var.scope in self._incomplete_scopes
                    and graph.representative(node) in reaching
                ):
                    scopes.add(node.var.scope)
            for scope, scope_reasons in self._incomplete_scopes.items():
                if scope in scopes:
                    reasons.extend(scope_reasons)

        for source, source_reasons in self._incomplete_variables.items():
            if graph.representative(NormalNode(source)) in reaching:
                reasons.extend(source_reasons)

        unique = []
        for reason in reasons:
            if reason not in unique:
                unique.append(reason)
        return not unique, tuple(unique)
