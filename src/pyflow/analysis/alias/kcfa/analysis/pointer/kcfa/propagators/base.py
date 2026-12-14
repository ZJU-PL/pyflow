"""Semantic propagator abstractions and composer for the minimal PointerSolver kernel."""

from __future__ import annotations

from typing import Any, List, Optional, TYPE_CHECKING

from ..processor.compose_processor import ComposeProcessor
from ..processor.processor import Processor

if TYPE_CHECKING:
    from ..constraints import Constraint
    from ..context import AbstractContext, Ctx, Scope
    from ..points_to_set import PointsToSet
    from ..solver import PointerSolver

__all__ = [
    "SemanticPropagator",
    "PropagatorChain",
    "build_default_propagators",
]


class SemanticPropagator(Processor):
    """Cohesive Python-semantics propagator attached to a ``PointerSolver`` kernel."""

    domain: str = "generic"

    def __init__(self) -> None:
        self._solver: Optional["PointerSolver"] = None

    def attach(self, solver: "PointerSolver") -> None:
        """Bind this propagator to its owning ``PointerSolver`` kernel."""
        self._solver = solver

    def on_fixpoint_complete(self, solver: "PointerSolver") -> None:
        """Run optional post-fixpoint checks once the solver worklist drains."""
        pass

    def on_new_constraint(
        self,
        solver: "PointerSolver",
        scope: Optional["Scope"],
        context: "AbstractContext",
        constraint: "Constraint",
    ) -> bool:
        """Handle registration of a new constraint with explicit defining ``context``."""
        return False

    @property
    def solver(self) -> "PointerSolver":
        if self._solver is None:
            raise RuntimeError(f"{type(self).__name__} is not attached to a PointerSolver")
        return self._solver

    @property
    def state(self):
        return self.solver.state

    @property
    def config(self):
        return self.solver.config

    @property
    def context_selector(self):
        return self.solver.context_selector

    @property
    def class_hierarchy(self):
        return self.solver.class_hierarchy

    @property
    def builtin_manager(self):
        return self.solver.builtin_manager

    @property
    def ir_translator(self):
        return self.solver.ir_translator

    @property
    def variable_factory(self):
        return self.solver.variable_factory

    @property
    def processor(self):
        return self.solver.processor

    @property
    def _unknown_tracker(self):
        return self.solver._unknown_tracker

    @property
    def _debug_monitor(self):
        return self.solver._debug_monitor

    @property
    def _summarized_constraints(self):
        return self.solver._summarized_constraints

    @property
    def _module_objects(self):
        return self.solver._module_objects

    @property
    def BUILTIN_FUNCTIONS(self):
        return self.solver.BUILTIN_FUNCTIONS

    @property
    def _DYNAMIC_ATTR_FIELD(self):
        return self.solver._DYNAMIC_ATTR_FIELD

    @property
    def _dead_guarded_vars(self):
        return self.solver._dead_guarded_vars

    @property
    def _guard_target_sources(self):
        return self.solver._guard_target_sources

    @property
    def _module_path_lists(self):
        return self.solver._module_path_lists

    @property
    def _module_for_path_list(self):
        return self.solver._module_for_path_list

    @property
    def _dispatched_class_factories(self):
        return self.solver._dispatched_class_factories

    @property
    def _class_original_bases(self):
        return self.solver._class_original_bases

    @property
    def _class_namespaces(self):
        return self.solver._class_namespaces

    @property
    def _class_name_variables(self):
        return self.solver._class_name_variables

    @property
    def _class_object_variables(self):
        return self.solver._class_object_variables

    @property
    def _installed_class_variant_hooks(self):
        return self.solver._installed_class_variant_hooks

    @property
    def _installed_class_owner_hooks(self):
        return self.solver._installed_class_owner_hooks

    @property
    def _published_type_new(self):
        return self.solver._published_type_new

    @property
    def _scheduled_optional_calls(self):
        return self.solver._scheduled_optional_calls

    @property
    def _installed_slot_descriptors(self):
        return self.solver._installed_slot_descriptors

    @property
    def _dynamic_type_irs(self):
        return self.solver._dynamic_type_irs

    @property
    def _dynamic_type_classes(self):
        return self.solver._dynamic_type_classes

    @property
    def _expanded_dynamic_code(self):
        return self.solver._expanded_dynamic_code

    @property
    def _compiled_code_sources(self):
        return self.solver._compiled_code_sources

    @property
    def _sys_modules_watched(self):
        return self.solver._sys_modules_watched

    @property
    def _pending_sys_modules_subs(self):
        return self.solver._pending_sys_modules_subs

    @property
    def _enum_members_installed(self):
        return self.solver._enum_members_installed

    @property
    def _enum_bound_classes(self):
        return self.solver._enum_bound_classes

    @property
    def _opaque_isinstance_classes(self):
        return self.solver._opaque_isinstance_classes

    @property
    def _enum_member_names(self):
        return self.solver._enum_member_names

    @property
    def _dataclass_field_names(self):
        return self.solver._dataclass_field_names

    @property
    def attributes(self):
        return self.solver.attributes

    @property
    def classes(self):
        return self.solver.classes

    @property
    def containers(self):
        return self.solver.containers

    @property
    def calls(self):
        return self.solver.calls

    @property
    def dynamic(self):
        return self.solver.dynamic

    def add_constraint(
        self, scope: "Scope", context: "AbstractContext", constraint: "Constraint"
    ) -> None:
        self.solver.add_constraint(scope, context, constraint)

    def schedule_fallback(self, key: Any, callback: Any, *, stratum: int = 1) -> bool:
        return self.solver.schedule_fallback(key, callback, stratum=stratum)

    def mark_semantic_incomplete(self, **kwargs: Any) -> None:
        self.solver.mark_semantic_incomplete(**kwargs)

    def materialize_module(
        self, scope: "Scope", context: "AbstractContext", module_ir: Any, alloc_site: Any
    ):
        return self.solver.materialize_module(scope, context, module_ir, alloc_site)


class PropagatorChain(ComposeProcessor):
    """Compose the five cohesive semantic propagators into an ordered kernel hook chain."""

    def __init__(
        self,
        *,
        calls: Any,
        attributes: Any,
        classes: Any,
        containers: Any,
        dynamic: Any,
    ) -> None:
        self.calls = calls
        self.attributes = attributes
        self.classes = classes
        self.containers = containers
        self.dynamic = dynamic
        self.semantic_propagators: tuple[SemanticPropagator, ...] = (
            calls,
            attributes,
            classes,
            containers,
            dynamic,
        )
        # Keep dispatch precedence identical to PythonCallService / Generator /
        # AttributeResolver / BaseResolution / Container / SuperResolve.
        ordered: List[Processor] = [
            calls,
            attributes,
            classes,
            containers,
            dynamic,
        ]
        super().__init__(ordered)

    def attach(self, solver: "PointerSolver") -> None:
        for prop in self.semantic_propagators:
            prop.attach(solver)

    def on_fixpoint_complete(self, solver: "PointerSolver") -> None:
        for prop in self.semantic_propagators:
            prop.on_fixpoint_complete(solver)

    def dispatch_new_constraint(
        self,
        solver: "PointerSolver",
        scope: Optional["Scope"],
        context: "AbstractContext",
        constraint: "Constraint",
    ) -> bool:
        for prop in self.semantic_propagators:
            if prop.on_new_constraint(solver, scope, context, constraint):
                return True
        return False


def build_default_propagators(*, index_sensitive: bool = True) -> PropagatorChain:
    """Construct the default five-propagator semantic suite for ``PointerSolver``."""
    from .attributes import AttributeAndDescriptorPropagator
    from .calls import CallAndCoroutinePropagator
    from .classes import ClassAndMetaclassPropagator
    from .containers import ContainerAndSlicePropagator
    from .dynamic import DynamicAndSuperPropagator

    return PropagatorChain(
        calls=CallAndCoroutinePropagator(),
        attributes=AttributeAndDescriptorPropagator(),
        classes=ClassAndMetaclassPropagator(),
        containers=ContainerAndSlicePropagator(index_sensitive=index_sensitive),
        dynamic=DynamicAndSuperPropagator(),
    )
