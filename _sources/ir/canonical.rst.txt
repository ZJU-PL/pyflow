Canonical SSA IR
================

The ``pyflow.ir.canonical`` package defines PyFlow's AST-free, immutable
three-address basic-block IR (:class:`~pyflow.ir.canonical.IRScopeGraph`,
:class:`~pyflow.ir.canonical.BasicBlock`, and explicit instruction/terminator
dataclasses).

Overview
--------

Unlike the classic compiler AST/CFG stack (:doc:`cfg`), canonical graphs keep
lowering self-contained without retaining CPython AST nodes inside instructions:

- **Explicit Registers & Storage**: Symbolic registers carry lexical name,
  optional SSA version, and ``StorageKind`` (``LOCAL_SSA``, ``PARAM``,
  ``TEMPORARY``, ``GLOBAL_SLOT``, ``CELL_SLOT``, ``CLASS_SLOT``).
- **Explicit Operations**: Attributes, subscripts, calls, closures, classes,
  imports, exceptions, and path-sensitivity guards (``GuardNarrow``) map to
  uniform instruction nodes.
- **Lazy Per-Function Lowering**: ``pyflow.frontend.canonical`` exposes
  ``CanonicalLoweringSession`` and ``lower_function_to_graph`` so whole-module
  analyses lower scopes on demand (with either ``flow_sensitive_ssa=True`` for
  pointer analysis or ``flow_sensitive_ssa=False`` for block-level dataflow).

Consumers
---------

- **k-CFA Pointer Analysis** (``pyflow.analysis.alias.kcfa``)
- **Constraint Call Graph** (``pyflow.analysis.callgraph.constraint_based``)
- **Capability Checker** (``pyflow.checker.capability``)
- **AST-Dataflow Taint Checker** (``pyflow.checker.ast_dataflow``)

See Also
--------

- :doc:`/lang/frontend` — Frontend lowering paths (classic extractor vs canonical SSA)
- :doc:`cfg` — Classic compiler CFG and SSA pass infrastructure
