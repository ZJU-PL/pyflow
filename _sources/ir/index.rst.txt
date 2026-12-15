Intermediate Representations
============================

The ``pyflow.ir`` package contains PyFlow's shared program representations and
graph infrastructure.  Analysis and optimization engines consume these
structures; keeping representations decoupled from solver passes avoids mixing
program syntax/semantics with client state.

Two IR Stacks
=============

PyFlow intentionally maintains **two Python IR stacks** downstream of a shared
lexical, source, and module-resolution base
(:mod:`pyflow.language.source_compat`, :mod:`pyflow.language.modules`, and
:mod:`pyflow.frontend.resolution`):

1. **Classic Compiler AST / CFG / Dependence / Catalog Stack**
   (:doc:`cfg`, :doc:`cdg`, :doc:`ddg`, :doc:`pdg`, :doc:`cpg`,
   :doc:`storegraph`, :doc:`gir`, :doc:`revision`):

   - **Frontend**: :mod:`pyflow.frontend.extractor` and
     :mod:`pyflow.frontend.conversion` (``ASTConverter``,
     ``FunctionExtractor``, ``DependencyResolver``, ``ObjectManager``,
     ``IntrinsicManager``).
   - **Core Representation**: Mutable PyFlow AST
     (:class:`pyflow.language.python.ast.Code`) paired with
     :class:`~pyflow.ir.core.IRCatalog` deterministic identities,
     ``SourceMap``, ``IRSemantics``, and revisioned ``FactSnapshot`` storage,
     which then lowers into ``ir.cfg`` (with optional SSA renaming), ``cdg``,
     ``ddg``, ``pdg``, ``cpg``, ``storegraph``, and ``gir``.
   - **Consumers**: ``pyflow.optimization.*``, ``ipa``, ``cpa``, ``shape``,
     ``lifetimeanalysis``, ``alias.flow_sensitive``, ``ifds`` /
     ``checker.ifds``, ``checker.cpg``, ``application.cpg``,
     ``api.queries``, and ``pyflow ir`` / ``pyflow optimize``.

2. **Canonical Immutable SSA Scope-Graph Stack** (:doc:`canonical`):

   - **Frontend**: :mod:`pyflow.frontend.canonical` (``scope_binder.py`` Pass
     C1 + ``lower.py`` lazy Braun-SSA Pass C2).
   - **Core Representation**: AST-free, immutable three-address basic-block
     graphs (:class:`~pyflow.ir.canonical.IRScopeGraph`,
     :class:`~pyflow.ir.canonical.BasicBlock`, explicit ``Reg`` operands
     tagged by ``StorageKind``, explicit instructions and terminators).
   - **Consumers**: ``alias.kcfa``, ``callgraph.constraint_based`` (and
     ``callgraph.ast_based``), ``taint_policy``, ``checker.capability``, and
     ``checker.legacy_dataflow``.

*(Standalone AST/manifest clients such as* ``typeinfo``\ *,* ``checker.ast_rules``\ *,*
``checker.supply_chain``\ *,* ``concolic``\ *, and* ``lsp`` *operate primarily on
CPython ASTs or metadata rather than either lowered IR, though several consume
or publish facts through* ``IRCatalog`` *.)*

Relationship, Bridges, and Limitations
======================================

- **No direct IR-to-IR converter**: There is no translator from
  ``ir.canonical`` to ``language.python.ast`` / ``ir.cfg`` or vice versa. Both
  stacks lower independently from CPython ASTs parsed via ``parse_source_cached``.
- **Fact publication bridges**: Cross-stack integration happens through
  revisioned publication into :class:`~pyflow.ir.core.IRCatalog` rather than
  shared AST/block objects:

  - ``pyflow.analysis.callgraph.publication`` matches
    ``callgraph.constraint_based`` results (solved over ``ir.canonical``) to
    classic ``IRCatalog`` operations by normalized file path, ``SourceSpan``,
    scope name, and call ordinal, publishing ``CALL_TARGETS`` /
    ``CALL_TARGET_CODES`` for ``ifds`` and ``api.queries``.
  - ``pyflow.analysis.typeinfo.publication`` publishes ``PublishedTypeFact``
    records into ``IRCatalog``, while ``constraint_based`` queries type hints
    via ``TypeFactBridge``.
  - ``pyflow.checker.legacy_dataflow`` lowers scopes onto ``ir.canonical``
    (``flow_sensitive_ssa=False``) and can optionally consult ``flow_sensitive``
    heap refinement for singleton-receiver strong writes.

- **Key trade-offs and limitations**:

  - **Why canonical cannot yet replace classic IR**: ``ir.canonical`` graphs are
    immutable and read-only. They have no AST/CFG rewriting, decompilation,
    inlining, constant-folding, or clone passes (``pyflow.optimization``), and
    do not provide ``CDG``, ``DDG``, ``PDG``, ``CPG``, ``StoreGraph``, or
    ``IRCatalog`` operation-level provenance/fact storage.
  - **Why classic IR cannot yet replace canonical**: Classic lowering relies on
    ``Extractor`` / ``ObjectManager`` / ``Program`` machinery, keeps structured
    expression trees inside ``ir.cfg`` ``Suite.ops`` (such as embedded
    ``NamedExpr``), and lacks ``ir.canonical``'s lightweight per-scope lazy
    Braun-SSA lowering without runtime object-model coupling.
  - **Cost of dual stacks**: Hybrid pipelines (such as ``ifds`` with constraint
    call graphs) parse once via ``parse_source_cached`` but still lower
    functions twice; span-based publication falls back to coarser scope/line
    matching if source spans differ; and Python lowering semantics (decorators,
    generators, descriptors, dynamic calls, exception cleanup) must be kept
    aligned across both frontends.

Package Layout
==============

* :doc:`canonical` — Canonical AST-free SSA scope-graph IR
* :doc:`cfg` — Control Flow Graph construction, dominance, and SSA support
* :doc:`cdg` — Control Dependence Graphs
* :doc:`ddg` — Data Dependence Graphs
* :doc:`pdg` — Program Dependence Graphs
* :doc:`cpg` — Code Property Graphs and CPG-backed taint infrastructure
* :doc:`storegraph` — Shared heap and points-to representation
* :doc:`gir` — Graph IR (Lian-compatible intermediate representation)
* :doc:`revision` — IR revision summary (completed)

The corresponding source and test trees mirror this organization under
``src/pyflow/ir`` and ``tests/ir``.

.. toctree::
   :maxdepth: 2
   :caption: Intermediate Representations

   canonical
   cfg
   cdg
   ddg
   pdg
   cpg
   storegraph
   gir
   revision
