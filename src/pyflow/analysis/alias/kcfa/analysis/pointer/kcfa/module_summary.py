"""Module and SCC summaries for compositional k-CFA pointer analysis."""

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Optional, Set, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .object import AllocSite
    from .state import PointsToSet

__all__ = ["FunctionSummary", "ClassSummary", "SCCSummaryPayload", "ModuleSummary"]


@dataclass(frozen=True)
class FunctionSummary:
    """Function summary for cross-module and closed-function optimization."""

    name: str
    params: Tuple[str, ...] = field(default_factory=tuple)
    context_returns: Dict[str, "PointsToSet"] = field(default_factory=dict)
    param_effects: Dict[str, "PointsToSet"] = field(default_factory=dict)
    func_ir: Optional[Any] = None
    summary_closed: bool = False
    param_to_return: FrozenSet[int] = field(default_factory=frozenset)
    return_objects: Optional["PointsToSet"] = None

    def merge(self, other: "FunctionSummary") -> "FunctionSummary":
        """Merge with another summary for same function."""
        if self.name != other.name:
            raise ValueError(
                f"Cannot merge summaries for different functions: {self.name} vs {other.name}"
            )

        merged_ctx_returns = dict(self.context_returns)
        for ctx, pts in other.context_returns.items():
            if ctx in merged_ctx_returns:
                merged_ctx_returns[ctx] = merged_ctx_returns[ctx].union(pts)
            else:
                merged_ctx_returns[ctx] = pts

        merged_param_effects = dict(self.param_effects)
        for param, pts in other.param_effects.items():
            if param in merged_param_effects:
                merged_param_effects[param] = merged_param_effects[param].union(pts)
            else:
                merged_param_effects[param] = pts

        merged_return_objects = self.return_objects
        if other.return_objects is not None:
            if merged_return_objects is None:
                merged_return_objects = other.return_objects
            else:
                merged_return_objects = merged_return_objects.union(other.return_objects)

        return FunctionSummary(
            name=self.name,
            params=self.params or other.params,
            context_returns=merged_ctx_returns,
            param_effects=merged_param_effects,
            func_ir=self.func_ir or other.func_ir,
            summary_closed=self.summary_closed and other.summary_closed,
            param_to_return=self.param_to_return | other.param_to_return,
            return_objects=merged_return_objects,
        )


@dataclass(frozen=True)
class ClassSummary:
    """Class summary for inheritance and attribute resolution."""

    name: str
    alloc_site: "AllocSite"
    bases: Tuple[str, ...] = field(default_factory=tuple)
    methods: Dict[str, FunctionSummary] = field(default_factory=dict)
    attributes: Dict[str, "PointsToSet"] = field(default_factory=dict)

    def merge(self, other: "ClassSummary") -> "ClassSummary":
        """Merge with another summary for same class."""
        if self.name != other.name:
            raise ValueError(
                f"Cannot merge summaries for different classes: {self.name} vs {other.name}"
            )

        merged_methods = dict(self.methods)
        for method_name, method_summary in other.methods.items():
            if method_name in merged_methods:
                merged_methods[method_name] = merged_methods[method_name].merge(method_summary)
            else:
                merged_methods[method_name] = method_summary

        merged_attributes = dict(self.attributes)
        for attr_name, pts in other.attributes.items():
            if attr_name in merged_attributes:
                merged_attributes[attr_name] = merged_attributes[attr_name].union(pts)
            else:
                merged_attributes[attr_name] = pts

        return ClassSummary(
            name=self.name,
            alloc_site=self.alloc_site,
            bases=self.bases,
            methods=merged_methods,
            attributes=merged_attributes,
        )


@dataclass(frozen=True)
class SCCSummaryPayload:
    """Shared solver state delta produced by solving one dependency SCC."""

    scc_uid: Any
    imported_modules: Tuple[Any, ...] = field(default_factory=tuple)
    scope_vars: Dict[Any, "PointsToSet"] = field(default_factory=dict)
    query_scope_vars: Dict[Any, "PointsToSet"] = field(default_factory=dict)
    heap_fields: Dict[Any, "PointsToSet"] = field(default_factory=dict)
    heap_objects: Dict[Tuple[Any, Any, Any], Any] = field(default_factory=dict)
    field_accesses: Dict[Tuple[Any, Any], Any] = field(default_factory=dict)
    field_presence: Dict[Tuple[Any, Any], Tuple[bool, bool]] = field(default_factory=dict)
    dynamic_attr_written: FrozenSet[Any] = field(default_factory=frozenset)
    populated_protocol_fields: FrozenSet[Tuple[Any, Any]] = field(default_factory=frozenset)
    precise_container_objects: FrozenSet[Any] = field(default_factory=frozenset)
    length_mutated_lists: FrozenSet[Any] = field(default_factory=frozenset)
    internal_scopes: Dict[Any, Any] = field(default_factory=dict)
    obj_scopes: Dict[Any, Any] = field(default_factory=dict)
    cell_vars: Dict[Any, Dict[str, Any]] = field(default_factory=dict)
    global_vars: Dict[Any, Dict[str, Any]] = field(default_factory=dict)
    nonlocal_vars: Dict[Any, Dict[str, Any]] = field(default_factory=dict)
    class_variants: Dict[Any, FrozenSet[Any]] = field(default_factory=dict)
    invalid_class_variants: Dict[Any, FrozenSet[Any]] = field(default_factory=dict)
    effective_base_sequences: Dict[Tuple[Any, int], FrozenSet[Any]] = field(default_factory=dict)
    class_slots: Dict[Any, FrozenSet[str]] = field(default_factory=dict)
    class_hierarchy_bases: Tuple[Tuple[Any, Tuple[Any, ...]], ...] = field(default_factory=tuple)
    class_inheritance_lookups: Dict[Any, FrozenSet[Tuple[Any, Any]]] = field(default_factory=dict)
    dynamic_attr_readers: Tuple[Tuple[Any, Any, Any, Any], ...] = field(default_factory=tuple)
    enum_member_names: Dict[Any, FrozenSet[str]] = field(default_factory=dict)
    enum_members_installed: FrozenSet[Any] = field(default_factory=frozenset)
    enum_bound_classes: FrozenSet[Any] = field(default_factory=frozenset)
    installed_slot_descriptors: FrozenSet[Tuple[Any, str]] = field(default_factory=frozenset)
    dataclass_field_names: Dict[Any, FrozenSet[str]] = field(default_factory=dict)
    ssa_live_bindings: Dict[Tuple[Any, str], FrozenSet[Any]] = field(default_factory=dict)
    closed_functions: Dict[Any, FunctionSummary] = field(default_factory=dict)
    call_edges: Tuple[Any, ...] = field(default_factory=tuple)
    pfg_edges: Tuple[Any, ...] = field(default_factory=tuple)
    pfg_node_pts: Dict[Any, "PointsToSet"] = field(default_factory=dict)
    semantic_events: Tuple[Any, ...] = field(default_factory=tuple)
    constraint_definitions: Tuple[Tuple[Any, Any, Any], ...] = field(default_factory=tuple)
    guard_constraints: Tuple[Tuple[Any, Any, Any], ...] = field(default_factory=tuple)
    constraints: Tuple[Tuple[Any, Any, Any], ...] = field(default_factory=tuple)
    escaped_objects: FrozenSet[Any] = field(default_factory=frozenset)
    unknown_records: Tuple[Tuple[Any, str, str, Optional[str]], ...] = field(default_factory=tuple)
    incomplete_scopes: Dict[Any, Tuple[Dict[str, str], ...]] = field(default_factory=dict)
    incomplete_variables: Dict[Any, Tuple[Dict[str, str], ...]] = field(default_factory=dict)
    global_incomplete_reasons: Tuple[Dict[str, str], ...] = field(default_factory=tuple)
    all_scopes: FrozenSet[Any] = field(default_factory=frozenset)
    incomplete_budget_vars: FrozenSet[Any] = field(default_factory=frozenset)
    fixpoint_complete: bool = True
    frontend_complete: bool = True
    semantic_complete: bool = True
    arena: Any = None
    var_reg_buckets: Tuple[Tuple[Any, Dict[Any, Any]], ...] = field(default_factory=tuple)
    query_var_reg_buckets: Tuple[Tuple[Any, Dict[Any, Any]], ...] = field(default_factory=tuple)
    field_ctx_cache_entries: Dict[Any, Any] = field(default_factory=dict)
    super_vars: FrozenSet[Any] = field(default_factory=frozenset)
    sequence_copy_sources: Dict[Any, Tuple[Any, Any, Any, Any]] = field(default_factory=dict)
    sequence_copy_indices: Dict[Any, FrozenSet[int]] = field(default_factory=dict)


@dataclass(frozen=True)
class ModuleSummary:
    """Complete module analysis summary."""

    module_name: str
    exports: Dict[str, "PointsToSet"] = field(default_factory=dict)
    functions: Dict[str, FunctionSummary] = field(default_factory=dict)
    classes: Dict[str, ClassSummary] = field(default_factory=dict)
    context_map: Dict[str, str] = field(default_factory=dict)
    visible_allocs: FrozenSet["AllocSite"] = field(default_factory=frozenset)
    external_calls: FrozenSet[Tuple[str, str]] = field(default_factory=frozenset)
    module_ir: Optional[Any] = None
    canonical_module_obj: Optional[Any] = None
    module_scope: Optional[Any] = None
    scc_payload: Optional[SCCSummaryPayload] = None

    @staticmethod
    def empty(module_name: str) -> "ModuleSummary":
        """Create empty summary for module."""
        return ModuleSummary(module_name=module_name)

    def merge(self, other: "ModuleSummary") -> "ModuleSummary":
        """Merge with another summary for same module."""
        if self.module_name != other.module_name:
            raise ValueError(
                f"Cannot merge summaries for different modules: {self.module_name} vs {other.module_name}"
            )

        merged_exports = dict(self.exports)
        for var_name, pts in other.exports.items():
            if var_name in merged_exports:
                merged_exports[var_name] = merged_exports[var_name].union(pts)
            else:
                merged_exports[var_name] = pts

        merged_functions = dict(self.functions)
        for func_name, func_summary in other.functions.items():
            if func_name in merged_functions:
                merged_functions[func_name] = merged_functions[func_name].merge(func_summary)
            else:
                merged_functions[func_name] = func_summary

        merged_classes = dict(self.classes)
        for class_name, class_summary in other.classes.items():
            if class_name in merged_classes:
                merged_classes[class_name] = merged_classes[class_name].merge(class_summary)
            else:
                merged_classes[class_name] = class_summary

        merged_context_map = {**self.context_map, **other.context_map}
        merged_visible_allocs = self.visible_allocs | other.visible_allocs
        merged_external_calls = self.external_calls | other.external_calls

        return ModuleSummary(
            module_name=self.module_name,
            exports=merged_exports,
            functions=merged_functions,
            classes=merged_classes,
            context_map=merged_context_map,
            visible_allocs=merged_visible_allocs,
            external_calls=merged_external_calls,
            module_ir=self.module_ir or other.module_ir,
            canonical_module_obj=self.canonical_module_obj or other.canonical_module_obj,
            module_scope=self.module_scope or other.module_scope,
            scc_payload=self.scc_payload or other.scc_payload,
        )

    def get_export_names(self) -> Set[str]:
        """Get all exported names."""
        names = set(self.exports.keys())
        names.update(self.functions.keys())
        names.update(self.classes.keys())
        return names
