"""Application checks consuming the shared, policy-free derived facts."""

from .effect_contracts import ContractCheck, check_effect_contracts
from .iteration_invalidation import check_iteration_invalidation
from .protected_object_writes import check_protected_object_writes
from .shared_state_writes import check_shared_state_writes
from .type_errors import check_type_errors, TypeCheck, TypeErrorReport, Verdict
from .reports import WriteFinding, WriteReport

__all__ = [
    "check_type_errors",
    "TypeCheck",
    "TypeErrorReport",
    "Verdict",
    "ContractCheck",
    "check_effect_contracts",
    "check_iteration_invalidation",
    "check_protected_object_writes",
    "check_shared_state_writes",
    "WriteFinding",
    "WriteReport",
]
