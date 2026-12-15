Canonical SSA IR
================

The ``pyflow.ir.canonical`` package defines PyFlow's AST-free, immutable
three-address basic-block IR (:class:`~pyflow.ir.canonical.IRScopeGraph`,
:class:`~pyflow.ir.canonical.BasicBlock`, explicit :class:`~pyflow.ir.canonical.Reg`
/ :class:`~pyflow.ir.canonical.StorageKind` operands, and instruction/terminator
dataclasses).

Overview
--------

Unlike the classic compiler AST/CFG stack (:doc:`cfg`), canonical graphs keep
lowering self-contained without retaining CPython AST nodes or runtime ``Object``
handles inside instructions:

- **Explicit Registers & Storage**: Symbolic registers carry lexical name,
  optional SSA version, and ``StorageKind`` (``LOCAL_SSA``, ``PARAM``,
  ``TEMPORARY``, ``GLOBAL_SLOT``, ``CELL_SLOT``, ``CLASS_SLOT``), separating
  SSA-versioned locals from shared/mutable module, closure, and class slots.
- **Explicit Operations**: Attributes (``LoadAttr``/``StoreAttr``/``DeleteAttr``),
  subscripts (``LoadSubscr``/``StoreSubscr``/``DeleteSubscr``), calls,
  closures (``MakeFunc``), classes (``MakeClass``), imports
  (``ImportModule``), generator/async suspensions (``Yield``/``Await``),
  exception edges (``ExceptionEdge``/``WrapExceptionGroup``), and
  path-sensitivity guards (``GuardNarrow``) map to uniform three-address nodes
  carrying ``SourceSpan`` metadata.
- **Two-Pass Lazy Per-Function Lowering**: ``pyflow.frontend.canonical`` runs
  single-pass lexical binding (``scope_binder.py``, Pass C1 producing
  ``BoundScope`` and ``ScopeLexicalInfo``) followed by lazy on-demand
  Braun-SSA lowering (``lower.py``, Pass C2 exposing
  ``prepare_module_lowering``, ``CanonicalLoweringSession``,
  ``lower_module_to_graph``, ``lower_function_to_graph``, and
  ``lower_code_string_to_graph``).
- **Lowering Modes & Verification**: ``flow_sensitive_ssa=True`` builds Braun
  SSA versions (``Phi`` and ``GuardNarrow``) for pointer and call-graph solvers;
  ``flow_sensitive_ssa=False`` emits non-SSA block registers for monotone CFG
  dataflow. ``verify_scope_graph`` and ``verify_canonical_ir`` check structural
  CFG/dominance/SSA invariants.

Consumers
---------

- **k-CFA Pointer Analysis** (``pyflow.analysis.alias.kcfa``)
- **Constraint Call Graph** (``pyflow.analysis.callgraph.constraint_based`` and
  ``pyflow.analysis.callgraph.ast_based``)
- **Taint Policy Classification** (``pyflow.analysis.taint_policy``)
- **Capability Checker** (``pyflow.checker.capability``, layered over k-CFA)
- **Legacy-Dataflow Taint Checker** (``pyflow.checker.legacy_dataflow``, using
  ``flow_sensitive_ssa=False``)

Relationship & Limitations vs. Classic Compiler IR
--------------------------------------------------

Canonical IR and the classic ``Extractor`` / ``language.python.ast`` / ``ir.cfg``
stack (:doc:`index`, :doc:`cfg`) are complementary rather than interchangeable:

- **No optimization or rewriting pipeline**: ``IRScopeGraph`` and its blocks
  are frozen dataclasses with no mutation transactions, constant folding, DCE,
  function cloning, or inlining passes. All optimization passes
  (``pyflow.optimization``) require the classic ``Code`` / ``ir.cfg`` stack.
- **No dependence or property graphs**: ``pyflow.ir.{cdg,ddg,pdg,cpg,storegraph,gir}``
  and ``IRCatalog`` (``Capabilities.*`` / ``FactSnapshot`` / ``IFDS`` supergraph
  adaptation) operate only on the classic IR stack. Cross-stack consumers rely
  on span/name publication bridges such as ``pyflow.analysis.callgraph.publication``.
- **Deferred and dynamic scopes**: Lazy placeholders with ``deferred=True``
  bypass dominance/SSA checks in ``verify_canonical_ir`` until lowered;
  dynamic code strings (``eval``/``exec``) only enter canonical IR when a
  client explicitly lowers snippets via ``lower_code_string_to_graph``.
- **Dual lowering maintenance**: Python semantic lowering (decorators,
  comprehensions, pattern matching, ``try/except/finally``, closures, ``async``)
  is implemented separately from ``frontend/conversion``; fixes in one
  frontend do not automatically propagate to the other.

See Also
--------

- :doc:`index` — Dual-stack architecture summary, bridges, and trade-offs
- :doc:`/lang/frontend` — Frontend lowering paths (classic extractor vs canonical SSA)
- :doc:`cfg` — Classic compiler CFG and SSA pass infrastructure
