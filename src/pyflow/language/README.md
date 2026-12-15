# Language

Python language infrastructure layered beneath PyFlow's frontends:

- `source_compat.py`, `environment.py`, `annotations.py`, `diagnostics.py`: pure
  CPython-AST syntax repairs, dotted-name/annotation helpers, `TYPE_CHECKING` /
  platform evaluation, and diagnostics shared across both IR stacks and `typeinfo`.
- `modules/`: shared `Workspace` / `SourceStore`, bounded read-only AST caches
  (`parse_source_cached`, `parse_expr_cached`), `ModuleGraph`, project/import
  resolution (`project_resolution.py`), and `.pyi` `StubResolver`.
- `python/`: PyFlow's mutable classic compiler AST definitions (`pyflow.language.python.ast`),
  used only by the classic `Extractor` / `CFG` / `IRCatalog` / optimization stack
  (not by `ir.canonical`).
- `asttools/`: AST visitors (`contains_yield`, complexity, decorators, origin metadata).