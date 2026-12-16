"""Public type-information query API.

Implementation modules are grouped by responsibility under ``core``, ``query``,
``resolution``, ``inference``, and ``generation``.  Only the stable query and
resolution entry points are exported from this package.
"""

from . import config
from .query.evidence import (
    TypeEvidence,
    TypeEvidenceIndex,
    collect_pyflow_type_info,
    collect_python_type_info,
)
from .query.models import ClassTypeInfo, FunctionTypeInfo, TypeFact
from .query.service import TypeInfoService
from .publication import (
    TypeFactBridge,
    publish_typeinfo_facts,
    type_fact_from_abstract_value,
    type_fact_from_proper_type,
)
from .inference.engine import InferenceOptions, StaticTypeInferenceEngine
from .query.operands import OperandEvidence
from .inference.call_models import (
    CallModelProvider,
    CallModelRegistry,
    MappingCallModelProvider,
    register_call_model_provider,
    unregister_call_model_provider,
)
from .inference.diagnostics import DIAGNOSTICS, DiagnosticSpec, diagnostic_spec
from .inference.models import (
    FunctionSpecialization,
    FunctionSummary,
    InferenceDiagnostic,
    ModuleInferenceResult,
    ProjectInferenceResult,
    SourceSpan,
)
from .inference.cache import ProjectInferenceCache
from .inference.project import ProjectTypeInferenceEngine
from .inference.validation import (
    ObservedType,
    SoundnessViolation,
    validate_observed_types,
)
from .resolution.annotations import (
    BuiltinTypeLookup,
    TypeLookup,
    resolve_annotation,
    resolve_forward_reference,
)
from pyflow.language.modules.type_stubs import (
    ResolvedStub,
    StubClassInfo,
    StubDiagnostic,
    StubFunctionInfo,
    StubImportInfo,
    StubInfo,
    StubResolver,
    build_stub_map,
    parse_stub_file,
    parse_stub_source,
)

__all__ = [
    "BuiltinTypeLookup",
    "ClassTypeInfo",
    "CallModelProvider",
    "FunctionTypeInfo",
    "FunctionSpecialization",
    "FunctionSummary",
    "InferenceDiagnostic",
    "InferenceOptions",
    "ResolvedStub",
    "StubClassInfo",
    "StubDiagnostic",
    "StubFunctionInfo",
    "StubImportInfo",
    "StubInfo",
    "StubResolver",
    "ModuleInferenceResult",
    "MappingCallModelProvider",
    "ObservedType",
    "OperandEvidence",
    "ProjectInferenceResult",
    "ProjectTypeInferenceEngine",
    "SourceSpan",
    "StaticTypeInferenceEngine",
    "SoundnessViolation",
    "TypeEvidence",
    "TypeEvidenceIndex",
    "TypeFact",
    "TypeFactBridge",
    "TypeInfoService",
    "TypeLookup",
    "build_stub_map",
    "collect_pyflow_type_info",
    "collect_python_type_info",
    "config",
    "parse_stub_file",
    "parse_stub_source",
    "publish_typeinfo_facts",
    "resolve_annotation",
    "resolve_forward_reference",
    "type_fact_from_abstract_value",
    "type_fact_from_proper_type",
    "validate_observed_types",
]
