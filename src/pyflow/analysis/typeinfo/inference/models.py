"""Public result models for standalone static type inference."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field

from pyflow.analysis.typeinfo.core.typesystem import CallableType, ProperType
from pyflow.analysis.typeinfo.inference.domain import AbstractTypeValue
from pyflow.language.diagnostics import Diagnostic, Provenance, SourceSpan


@dataclass(frozen=True)
class InferenceProvenance(Provenance):
    """Why an inferred fact is believed to hold."""


@dataclass(frozen=True)
class InferenceDiagnostic:
    """A non-fatal precision or consistency problem found by inference."""

    code: str
    message: str
    severity: str = "warning"
    span: SourceSpan | None = None
    affects_completeness: bool = False

    def to_diagnostic(
        self,
        *,
        module_name: str | None = None,
        filename: str | None = None,
    ) -> Diagnostic:
        """Convert to a unified :class:`pyflow.language.diagnostics.Diagnostic`."""
        return Diagnostic.from_inference_diagnostic(
            self,
            module_name=module_name,
            filename=filename,
        )


@dataclass(frozen=True)
class InferredSymbol:
    """The final inferred value and provenance for a qualified symbol."""

    name: str
    value: AbstractTypeValue
    provenance: tuple[InferenceProvenance, ...] = ()

    @property
    def typ(self) -> ProperType | None:
        """Return the public type projection."""
        return self.value.runtime_type()

    @property
    def is_complete(self) -> bool:
        """Whether ``typ`` describes all possible inferred alternatives."""
        return self.value.is_complete

    @property
    def has_unknown_alternatives(self) -> bool:
        """Whether alternatives beyond ``typ`` may still be possible."""
        return self.value.has_unknown_alternatives


@dataclass(frozen=True)
class FunctionSpecialization:
    """Argument-sensitive result for one normalized callable context."""

    parameters: tuple[tuple[str, AbstractTypeValue], ...]
    return_value: AbstractTypeValue
    yield_value: AbstractTypeValue = field(default_factory=AbstractTypeValue.bottom)
    widened: bool = False
    mutated_parameters: tuple[tuple[str, AbstractTypeValue], ...] = ()

    @property
    def parameter_map(self) -> dict[str, AbstractTypeValue]:
        """Return the normalized call arguments as a convenient mapping."""
        return dict(self.parameters)

    @property
    def return_type(self) -> ProperType | None:
        """Return the public return-type projection."""
        return self.return_value.runtime_type()


@dataclass(frozen=True)
class FunctionSummary:
    """Monotone interprocedural summary for one callable."""

    qualified_name: str
    parameters: dict[str, AbstractTypeValue]
    return_value: AbstractTypeValue
    yield_value: AbstractTypeValue = field(default_factory=AbstractTypeValue.bottom)
    return_dependencies: frozenset[str] = field(default_factory=frozenset)
    is_async: bool = False
    is_generator: bool = False
    method_kind: str = "instance"
    declared_return: bool = False
    specializations: tuple[FunctionSpecialization, ...] = ()
    overloads: tuple[CallableType, ...] = ()

    @property
    def return_type(self) -> ProperType | None:
        """Return the public return-type projection."""
        return self.return_value.runtime_type()


@dataclass
class ModuleInferenceResult:
    """Complete queryable result of analysing one source module."""

    module_name: str
    symbols: dict[str, InferredSymbol] = field(default_factory=dict)
    functions: dict[str, FunctionSummary] = field(default_factory=dict)
    expressions: dict[SourceSpan, AbstractTypeValue] = field(default_factory=dict)
    expression_kinds: dict[SourceSpan, type] = field(default_factory=dict, repr=False)
    diagnostics: list[InferenceDiagnostic] = field(default_factory=list)
    iterations: int = 0
    converged: bool = True

    @property
    def status(self) -> str:
        """Distinguish a usable partial result from a complete analysis."""
        if not self.converged or any(
            item.severity == "error" or item.affects_completeness for item in self.diagnostics
        ):
            return "partial"
        return "complete"

    def type_of(self, name: str) -> ProperType | None:
        """Return the inferred type of a module or qualified symbol."""
        symbol = self.symbols.get(name)
        if symbol is None and "." not in name:
            symbol = self.symbols.get(f"{self.module_name}.{name}")
        return None if symbol is None else symbol.typ

    def known_type_of(self, name: str) -> ProperType | None:
        """Return only the known projection, without implying completeness."""
        return self.type_of(name)

    def value_of(self, name: str) -> AbstractTypeValue | None:
        """Return the full abstract value of a symbol."""
        symbol = self.symbols.get(name)
        if symbol is None and "." not in name:
            symbol = self.symbols.get(f"{self.module_name}.{name}")
        return None if symbol is None else symbol.value

    def is_call_expression(self, span: SourceSpan) -> bool:
        """Return True when *span* was recorded for a call expression."""
        return self.expression_kinds.get(span) is ast.Call

    def expression_type(
        self,
        lineno: int,
        col_offset: int,
    ) -> ProperType | None:
        """Return the type of the expression covering a source position."""
        value = self.expression_value(lineno, col_offset)
        return None if value is None else value.runtime_type()

    def expression_value(
        self,
        lineno: int,
        col_offset: int,
    ) -> AbstractTypeValue | None:
        """Return the full abstract value at a source expression position."""
        matches = [
            (span, value)
            for span, value in self.expressions.items()
            if span.lineno == lineno and span.col_offset == col_offset
        ]
        if not matches:
            matches = [
                (span, value)
                for span, value in self.expressions.items()
                if (span.lineno, span.col_offset)
                <= (lineno, col_offset)
                < (
                    span.end_lineno or span.lineno,
                    span.end_col_offset if span.end_col_offset is not None else span.col_offset + 1,
                )
            ]
            if not matches:
                return None
            return min(
                matches,
                key=lambda item: (
                    (item[0].end_lineno if item[0].end_lineno is not None else item[0].lineno)
                    - item[0].lineno,
                    (
                        item[0].end_col_offset
                        if item[0].end_col_offset is not None
                        else item[0].col_offset
                    )
                    - item[0].col_offset,
                ),
            )[1]
        # A call and its callee commonly start at the same position.  Prefer
        # the widest expression, which is the user-visible outer expression.
        with_type = [item for item in matches if item[1].runtime_type() is not None]
        if with_type:
            matches = with_type
        widest = max(
            matches,
            key=lambda item: (
                item[0].end_lineno if item[0].end_lineno is not None else item[0].lineno,
                (
                    item[0].end_col_offset
                    if item[0].end_col_offset is not None
                    else item[0].col_offset
                ),
            ),
        )
        if len(matches) > 1 and self.expression_kinds.get(widest[0]) is not ast.Call:
            # At the start of ``a.x`` or ``x + 1`` the identifier and the
            # enclosing expression share a position.  Prefer the identifier;
            # keep call-result behavior for ``f(...)``.
            return min(
                matches,
                key=lambda item: (
                    item[0].end_lineno if item[0].end_lineno is not None else item[0].lineno,
                    (
                        item[0].end_col_offset
                        if item[0].end_col_offset is not None
                        else item[0].col_offset
                    ),
                ),
            )[1]
        return widest[1]


@dataclass
class ProjectInferenceResult:
    """Fixed-point results for a set of mutually importing modules."""

    modules: dict[str, ModuleInferenceResult] = field(default_factory=dict)
    diagnostics: list[InferenceDiagnostic] = field(default_factory=list)
    iterations: int = 0
    converged: bool = True

    @property
    def status(self) -> str:
        """Aggregate completeness across the project's modules."""
        if not self.converged or any(
            module.status == "partial" for module in self.modules.values()
        ):
            return "partial"
        return "complete"

    def module(self, module_name: str) -> ModuleInferenceResult | None:
        """Return one module result, if it was resolved and analysed."""
        return self.modules.get(module_name)

    def type_of(self, qualified_name: str) -> ProperType | None:
        """Resolve a fully qualified symbol across project results."""
        for module_name in sorted(self.modules, key=len, reverse=True):
            prefix = f"{module_name}."
            if qualified_name.startswith(prefix):
                return self.modules[module_name].type_of(qualified_name.removeprefix(prefix))
        return None
