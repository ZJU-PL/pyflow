"""Configuration for pointer analysis.

This module defines the configuration options for k-CFA pointer analysis.
"""

from dataclasses import asdict, dataclass, fields
from .heap_policy import AllocationPolicy, HeapAbstraction, heap_depth
import json
import re
from typing import Optional, List, Dict

DEFAULT_MAX_ITERATIONS = 10_000_000
DEFAULT_SUMMARY_MAX_ITERATIONS = 2_000_000

__all__ = ["Config", "DEFAULT_MAX_ITERATIONS", "DEFAULT_SUMMARY_MAX_ITERATIONS"]


@dataclass(frozen=True)
class Config:
    """Analysis configuration.

    Attributes:
        context_policy: Context sensitivity policy string
        max_iterations: Maximum solver iterations
        max_points_to_size: Widening threshold for points-to sets
        verbose: Enable verbose logging
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        enable_instrumentation: Enable performance instrumentation
        entry_points: Entry point functions
        build_class_hierarchy: Build class hierarchy and compute MRO
        use_mro_resolution: Use MRO for attribute resolution
        project_path: Project root path for module resolution
        library_paths: External library paths for import resolution
        max_import_depth: Maximum depth for transitive import analysis (0 = no imports, -1 = unlimited)
        track_unknowns: Enable tracking of unknown/unresolved calls and allocations
        log_unknown_details: If True, logs each unknown immediately (verbose mode required)
        enable_debug_monitor: Enable comprehensive debug monitoring
        debug_log_interval: Log snapshot every N iterations
        track_object_flow: Track object creation and propagation
        track_pfg_activation: Track PFG edge activation
        export_debug_data: Export debug data to files
        debug_output_dir: Directory for debug output files
    """

    context_policy: str = "2-cfa"
    heap_context_policy: Optional[str] = None
    h: Optional[int] = None
    heap_abstraction: HeapAbstraction = HeapAbstraction()
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    max_points_to_size: Optional[int] = None
    verbose: bool = False
    log_level: str = "WARNING"
    enable_instrumentation: bool = False
    entry_points: Optional[List[str]] = None
    build_class_hierarchy: bool = True
    use_mro_resolution: bool = True
    project_path: Optional[str] = None
    library_paths: Optional[List[str]] = None
    max_import_depth: int = -1
    analyze_all_scopes: bool = False
    audit_scope_paths: Optional[List[str]] = None
    audit_scope_names: Optional[List[str]] = None
    track_unknowns: bool = True
    log_unknown_details: bool = False
    type: str = "pointer analysis"
    index_sensitive: bool = False
    merge_subscript_reads: bool = False
    native_effects: Optional[List[Dict]] = None
    worklist_policy: str = "fifo"
    worklist_seed: int = 0
    flow_sensitive_ssa: bool = True
    modular_summaries: bool = True
    summary_max_iterations: int = DEFAULT_SUMMARY_MAX_ITERATIONS
    lazy_builtins: bool = True
    enable_cycle_elimination: bool = True
    cycle_elimination_min_edges: int = 100
    cycle_elimination_factor: float = 1.2

    # Debug monitoring options
    enable_debug_monitor: bool = False
    debug_log_interval: int = 1000
    track_object_flow: bool = False
    track_pfg_activation: bool = False
    export_debug_data: bool = False
    debug_output_dir: str = "debug_output"
    debug_inheritance: bool = False  # Debug class field inheritance

    @classmethod
    def from_dict(cls, config_dict: Dict):
        defaults = cls()
        values = {
            field.name: config_dict.get(field.name, getattr(defaults, field.name))
            for field in fields(cls)
        }
        if "k" in config_dict:
            k = config_dict["k"]
            if not isinstance(k, int) or isinstance(k, bool) or k < 0:
                raise ValueError("k must be a non-negative integer")
            if "context_policy" not in config_dict:
                values["context_policy"] = f"{k}-cfa"
            else:
                match = re.fullmatch(r"(\d+)-cfa", str(values["context_policy"]))
                if match is not None and int(match.group(1)) != k:
                    raise ValueError(
                        "conflicting context depth: "
                        f"k={k} but context_policy={values['context_policy']!r}"
                    )
        if isinstance(values["heap_abstraction"], dict):
            values["heap_abstraction"] = HeapAbstraction(**values["heap_abstraction"])
        return cls(**values)

    @property
    def allocation_policy(self):
        return AllocationPolicy(
            heap_depth(self.context_policy, self.heap_context_policy, self.h), self.heap_abstraction
        )

    def to_dict(self) -> Dict:
        return {
            "context_policy": self.context_policy,
            "heap_context_policy": self.heap_context_policy,
            "h": self.h,
            "heap_abstraction": asdict(self.heap_abstraction),
            "max_iterations": self.max_iterations,
            "max_points_to_size": self.max_points_to_size,
            "verbose": self.verbose,
            "log_level": self.log_level,
            "enable_instrumentation": self.enable_instrumentation,
            "entry_points": self.entry_points,
            "build_class_hierarchy": self.build_class_hierarchy,
            "use_mro_resolution": self.use_mro_resolution,
            "project_path": self.project_path,
            "library_paths": self.library_paths,
            "max_import_depth": self.max_import_depth,
            "analyze_all_scopes": self.analyze_all_scopes,
            "audit_scope_paths": self.audit_scope_paths,
            "audit_scope_names": self.audit_scope_names,
            "track_unknowns": self.track_unknowns,
            "log_unknown_details": self.log_unknown_details,
            "index_sensitive": self.index_sensitive,
            "merge_subscript_reads": self.merge_subscript_reads,
            "native_effects": self.native_effects,
            "worklist_policy": self.worklist_policy,
            "worklist_seed": self.worklist_seed,
            "flow_sensitive_ssa": self.flow_sensitive_ssa,
            "modular_summaries": self.modular_summaries,
            "summary_max_iterations": self.summary_max_iterations,
            "lazy_builtins": self.lazy_builtins,
            "enable_cycle_elimination": self.enable_cycle_elimination,
            "cycle_elimination_min_edges": self.cycle_elimination_min_edges,
            "cycle_elimination_factor": self.cycle_elimination_factor,
            "enable_debug_monitor": self.enable_debug_monitor,
            "debug_log_interval": self.debug_log_interval,
            "track_object_flow": self.track_object_flow,
            "track_pfg_activation": self.track_pfg_activation,
            "export_debug_data": self.export_debug_data,
            "debug_output_dir": self.debug_output_dir,
            "debug_inheritance": self.debug_inheritance,
            "type": self.type,
        }

    def __post_init__(self):
        """Validate configuration."""
        if not isinstance(self.heap_abstraction, HeapAbstraction):
            raise ValueError("heap_abstraction must be a HeapAbstraction")
        heap_depth(self.context_policy, self.heap_context_policy, self.h)
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive")

        if self.summary_max_iterations <= 0:
            raise ValueError("summary_max_iterations must be positive")

        if self.log_level not in ("DEBUG", "INFO", "WARNING", "ERROR"):
            raise ValueError(f"Invalid log level: {self.log_level}")

        if self.max_points_to_size is not None and self.max_points_to_size <= 0:
            raise ValueError("max_points_to_size must be positive if set")

        if self.max_import_depth < -1:
            raise ValueError("max_import_depth must be >= -1 (-1 = unlimited, 0 = no imports)")

        if self.worklist_policy not in ("fifo", "lifo", "random"):
            raise ValueError("worklist_policy must be one of: fifo, lifo, random")

        if self.cycle_elimination_min_edges < 0:
            raise ValueError("cycle_elimination_min_edges must be non-negative")

        if self.cycle_elimination_factor < 1.0:
            raise ValueError("cycle_elimination_factor must be >= 1.0")

    def __str__(self):
        return f"""Pointer Analysis Config: {json.dumps(self.to_dict(), indent=4)}"""

    def __repr__(self):
        return self.__str__()
