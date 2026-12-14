"""Cohesive semantic propagators plugged into the minimal ``PointerSolver`` kernel."""

from .attributes import AttributeAndDescriptorPropagator
from .base import PropagatorChain, SemanticPropagator, build_default_propagators
from .calls import CallAndCoroutinePropagator
from .classes import ClassAndMetaclassPropagator
from .containers import ContainerAndSlicePropagator
from .dynamic import DynamicAndSuperPropagator

__all__ = [
    "AttributeAndDescriptorPropagator",
    "CallAndCoroutinePropagator",
    "ClassAndMetaclassPropagator",
    "ContainerAndSlicePropagator",
    "DynamicAndSuperPropagator",
    "PropagatorChain",
    "SemanticPropagator",
    "build_default_propagators",
]
