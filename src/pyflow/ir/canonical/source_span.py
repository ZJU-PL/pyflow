"""Immutable source location descriptors independent of backing ``ast.AST`` trees."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any, Optional, Tuple

__all__ = ["SourceSpan"]


@dataclass(frozen=True, eq=False)
class SourceSpan:
    """Compact source location metadata carried by IR nodes, sites, and diagnostics."""

    filename: str = "<unknown>"
    lineno: int = 0
    col_offset: int = 0
    end_lineno: int = 0
    end_col_offset: int = 0
    label: str = ""
    qualname: str = ""
    _cached_hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_cached_hash",
            hash(
                (
                    self.filename,
                    self.lineno,
                    self.col_offset,
                    self.end_lineno,
                    self.end_col_offset,
                    self.label,
                    self.qualname,
                )
            ),
        )

    def __hash__(self) -> int:
        return self._cached_hash

    def __eq__(self, other: Any) -> bool:
        if self is other:
            return True
        if type(other) is not SourceSpan:
            return False
        return (
            self._cached_hash == other._cached_hash
            and self.filename == other.filename
            and self.lineno == other.lineno
            and self.col_offset == other.col_offset
            and self.end_lineno == other.end_lineno
            and self.end_col_offset == other.end_col_offset
            and self.label == other.label
            and self.qualname == other.qualname
        )

    @classmethod
    def from_node(
        cls,
        node: Any,
        *,
        filename: Optional[str] = None,
        label: Optional[str] = None,
        qualname: Optional[str] = None,
    ) -> "SourceSpan":
        """Extract a ``SourceSpan`` from an IR node, ``ast.AST``, or existing span."""
        if isinstance(node, cls):
            if filename is None and label is None and qualname is None:
                return node
            return cls(
                filename=filename if filename is not None else node.filename,
                lineno=node.lineno,
                col_offset=node.col_offset,
                end_lineno=node.end_lineno,
                end_col_offset=node.end_col_offset,
                label=label if label is not None else node.label,
                qualname=qualname if qualname is not None else node.qualname,
            )

        existing = getattr(node, "span", None)
        if existing is None and hasattr(node, "lexical"):
            existing = getattr(node.lexical, "span", None)
        if isinstance(existing, cls):
            return cls.from_node(
                existing,
                filename=filename,
                label=label,
                qualname=qualname,
            )

        resolved_filename = filename
        if resolved_filename is None:
            raw_filename = getattr(node, "filename", None)
            if isinstance(raw_filename, str) and raw_filename:
                resolved_filename = raw_filename
            else:
                resolved_filename = "<unknown>"

        resolved_qualname = qualname
        if resolved_qualname is None:
            getter = getattr(node, "get_qualname", None)
            if callable(getter):
                try:
                    resolved_qualname = str(getter())
                except Exception:
                    resolved_qualname = ""
            else:
                resolved_qualname = ""

        ast_node = None
        if isinstance(node, ast.AST):
            ast_node = node
        else:
            get_ast = getattr(node, "get_ast", None)
            if callable(get_ast):
                try:
                    ast_node = get_ast()
                except Exception:
                    ast_node = None
            call = getattr(node, "call", None)
            call_func = getattr(call, "func", None)
            if getattr(call_func, "lineno", 0):
                ast_node = call_func

        lineno = int(getattr(ast_node, "lineno", 0) or 0)
        col_offset = int(getattr(ast_node, "col_offset", 0) or 0)
        end_lineno = int(getattr(ast_node, "end_lineno", lineno) or lineno)
        end_col_offset = int(getattr(ast_node, "end_col_offset", col_offset) or col_offset)
        if label is not None:
            resolved_label = label
        elif isinstance(node, ast.AST):
            resolved_label = ""
        elif node is not None:
            resolved_label = str(node)
        else:
            resolved_label = ""
        return cls(
            filename=resolved_filename,
            lineno=lineno,
            col_offset=col_offset,
            end_lineno=end_lineno,
            end_col_offset=end_col_offset,
            label=resolved_label,
            qualname=resolved_qualname,
        )

    def location_tuple(self) -> Tuple[Optional[int], Optional[int]]:
        """Return ``(lineno, col_offset)`` or ``(None, None)`` when unset."""
        if self.lineno <= 0:
            return None, None
        return self.lineno, self.col_offset

    def __str__(self) -> str:
        if self.label:
            return self.label
        if self.lineno > 0:
            return f"{self.filename}:{self.lineno}:{self.col_offset}"
        return self.qualname or self.filename
