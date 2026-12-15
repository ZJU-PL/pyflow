"""Lightweight source module descriptor used by k-CFA workspace management."""

from __future__ import annotations

from ast import Module
from typing import Optional

from pyflow.frontend.source import read_python_source
from pyflow.language.source_compat import parse_python_source

__all__ = ["IRModule"]


class IRModule:
    """Top-level scope descriptor representing a parsed Python module."""

    qualname: str
    name: str
    filename: str
    stmt: Module

    def __init__(
        self, qualname: str, module: Module, name: str = "", filename: Optional[str] = None
    ) -> None:
        """Store parsed module metadata for downstream lowering passes."""
        self.qualname = qualname
        self.name = name
        self.filename = "None" if filename is None else filename
        self.stmt = module

    def get_qualname(self) -> str:
        return self.qualname

    def get_name(self) -> str:
        """Return the import-style string shown in dumps."""
        return f"<module '{self.name}' from '{self.filename}'>"

    def get_filename(self) -> str:
        """Return the module's filesystem path when available."""
        return self.filename

    def get_ast(self) -> Module:
        """Return the module AST."""
        return self.stmt

    def __lt__(self, other: object) -> bool:
        return str(self) < str(other)

    def __str__(self) -> str:
        return self.get_name()

    def __repr__(self) -> str:
        return self.get_name()

    @classmethod
    def empty(cls, qualname: str, name: str = "", filename: Optional[str] = None) -> "IRModule":
        """Construct an empty module descriptor without reading source."""
        return cls(qualname, Module(body=[], type_ignores=[]), name=name, filename=filename)

    @classmethod
    def load_module(
        cls,
        name: str,
        filename: str,
        content: Optional[str] = None,
        *,
        qualname: Optional[str] = None,
    ) -> "IRModule":
        """Parse raw source and wrap it in an ``IRModule``."""
        if content is None:
            content = read_python_source(filename)
        mod_ast = parse_python_source(content, filename)
        mod_qualname = name if qualname is None else qualname
        return cls(mod_qualname, mod_ast, name=name, filename=filename)
