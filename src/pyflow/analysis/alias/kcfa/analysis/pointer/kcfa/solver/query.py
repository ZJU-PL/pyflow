"""Read-only query interface over PointerSolver state."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Dict, List, Tuple, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.graph.call_graph import AbstractCallGraph

from ..constraints import AttrReadConstraint, LoadConstraint, LoadSubscrConstraint
from ..heap_model import Field
from ..object import AbstractObject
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
        self._completeness_transfer_succs = None

    def points_to(self, var: "Variable") -> "PointsToSet":
        return self._state.get_points_to(var)

    def get_field(self, obj: "AbstractObject", field: "Field") -> "PointsToSet":
        return self._state.raw_field_points_to(obj, field)

    def may_alias(self, v1: "Variable", v2: "Variable") -> bool:
        pts1 = self._state.get_points_to(v1)
        pts2 = self._state.get_points_to(v2)

        if not pts1.intersection(pts2).is_empty():
            return True
        # A negative answer from a partial fixed point is not sound.
        return not self._complete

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

    def _load_completeness_successors(self):
        """Build conservative base-to-result edges for reads absent from the PFG."""
        if self._completeness_transfer_succs is not None:
            return self._completeness_transfer_succs
        graph = self._state.pointer_flow_graph
        successors = defaultdict(set)
        for scope, context, constraint in self._state.constraint_definitions:
            if isinstance(constraint, (LoadConstraint, AttrReadConstraint)):
                bases = (constraint.base,)
                target = constraint.target
            elif isinstance(constraint, LoadSubscrConstraint):
                bases = (constraint.base, constraint.index)
                target = constraint.target
            else:
                continue
            target_node = graph.get_representative(
                NormalNode(self._state.get_variable(scope, context, target))
            )
            for base in bases:
                base_node = graph.get_representative(
                    NormalNode(self._state.get_variable(scope, context, base))
                )
                successors[base_node].add(target_node)
        self._completeness_transfer_succs = successors
        return successors

    def completeness_for(self, variables) -> Tuple[bool, Tuple[Dict, ...]]:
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

        graph = self._state.pointer_flow_graph
        transfer_succs = self._load_completeness_successors()
        targets = set(variables)
        target_nodes = {graph.get_representative(NormalNode(target)) for target in targets}

        def reaches_any_target(start_nodes) -> bool:
            queue = deque(graph.get_representative(node) for node in start_nodes)
            seen = set(queue)
            while queue:
                node = queue.popleft()
                if node in target_nodes:
                    return True
                successors = [
                    graph.get_representative(edge.target) for edge in graph.succs.get(node, ())
                ]
                successors.extend(graph.get_representative(s) for s in transfer_succs.get(node, ()))
                for successor in successors:
                    if successor not in seen:
                        seen.add(successor)
                        queue.append(successor)
            return False

        for incomplete_scope, scope_reasons in self._incomplete_scopes.items():
            starts = [
                graph.get_representative(node)
                for node in self._state._normal_nodes.values()
                if node.var.scope == incomplete_scope
            ]
            if any(target.scope == incomplete_scope for target in targets) or reaches_any_target(
                starts
            ):
                reasons.extend(scope_reasons)

        for source, source_reasons in self._incomplete_variables.items():
            if reaches_any_target((graph.get_representative(NormalNode(source)),)):
                reasons.extend(source_reasons)

        unique = []
        for reason in reasons:
            if reason not in unique:
                unique.append(reason)
        return not unique, tuple(unique)
