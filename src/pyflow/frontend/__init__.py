"""Python source frontend for PyFlow.

PyFlow parses Python modules once and exposes two intentional lowering paths:

- **Compiler AST / Program extractor** (:mod:`pyflow.frontend.extractor`,
  :mod:`pyflow.frontend.conversion`) producing :class:`Code` objects and
  :class:`pyflow.application.program.Program` instances for the classic CFG/PDG/CPG/IFDS
  stack.
- **Canonical SSA frontend** (:mod:`pyflow.frontend.canonical`) producing
  :class:`pyflow.ir.canonical.IRScopeGraph` / :class:`IRModule` representations
  with lazy per-function lowering for k-CFA, callgraph, capability, and
  legacy_dataflow analyses.

Shared resolution, dependency, stub, and parsed module source metadata live under
:mod:`pyflow.frontend.resolution` and :mod:`pyflow.ir.core`.
"""
