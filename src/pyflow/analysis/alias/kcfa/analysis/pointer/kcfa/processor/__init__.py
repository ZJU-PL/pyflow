"""Extension processors used by the k-CFA constraint solver.

Processors isolate Python-specific semantics that do not fit the solver's
generic allocation and propagation rules, including containers, calls,
``super()``, generators, and attribute descriptors.
"""

from .processor import Processor
from .compose_processor import ComposeProcessor
from .container import ContainerProcessor
from .super_resolve import SuperResolveProcessor
from .calls import PythonCallService
from .generator import GeneratorProcessor
from .attributes import AttributeResolver
from .base_resolution import BaseResolutionProcessor
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..config import Config

__all__ = [
    "Processor",
    "ComposeProcessor",
    "ContainerProcessor",
    "SuperResolveProcessor",
    "PythonCallService",
    "GeneratorProcessor",
    "AttributeResolver",
    "BaseResolutionProcessor",
]
