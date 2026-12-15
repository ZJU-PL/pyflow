"""Canonical internal frame, exception, and suspendable slot identifiers.

Shared across IR lowering, SSA construction, IR-to-constraint translation,
and solver frame-channel wiring so special runtime channels cannot drift.
"""

RETURN_VAR = "$return"
GENERATOR_VAR = "$generator"
COROUTINE_VAR = "$coroutine"
RAISED_EXC_VAR = "$raised_exception"
CAUGHT_EXC_VAR = "$caught_exception"
ACTIVE_EXC_VAR = "$active_exception"
CAUGHT_EXCEPT_SENTINEL = "@caught_except"
CLASS_CLOSURE_VAR = "__class__"
NONE_LITERAL_VAR = "None"

RAISED_EXC_FIELD = "$raised_exception"
AWAIT_RESULT_FIELD = "$await_result"
YIELD_FROM_RETURN_FIELD = "$yield_from_return"
YIELD_FROM_DELEGATE_FIELD = "$yield_from_delegate"
SENT_FIELD = "$sent"

ALL_FRAME_TEMP_SLOTS = frozenset(
    {
        RETURN_VAR,
        GENERATOR_VAR,
        COROUTINE_VAR,
        RAISED_EXC_VAR,
        CAUGHT_EXC_VAR,
    }
)

NEVER_SSA_NAMES = frozenset(
    {
        CLASS_CLOSURE_VAR,
        RETURN_VAR,
        GENERATOR_VAR,
        COROUTINE_VAR,
        RAISED_EXC_VAR,
        CAUGHT_EXC_VAR,
        NONE_LITERAL_VAR,
    }
)

__all__ = [
    "ACTIVE_EXC_VAR",
    "ALL_FRAME_TEMP_SLOTS",
    "AWAIT_RESULT_FIELD",
    "CAUGHT_EXCEPT_SENTINEL",
    "CAUGHT_EXC_VAR",
    "CLASS_CLOSURE_VAR",
    "COROUTINE_VAR",
    "GENERATOR_VAR",
    "NEVER_SSA_NAMES",
    "NONE_LITERAL_VAR",
    "RAISED_EXC_FIELD",
    "RAISED_EXC_VAR",
    "RETURN_VAR",
    "SENT_FIELD",
    "YIELD_FROM_DELEGATE_FIELD",
    "YIELD_FROM_RETURN_FIELD",
]
