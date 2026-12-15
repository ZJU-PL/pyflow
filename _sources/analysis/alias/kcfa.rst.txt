k-CFA Alias Analysis
====================

The ``pyflow.analysis.alias.kcfa`` package provides k-CFA
(k-Context-Free Analysis) alias analysis for Python programs. It tracks how
object references flow through
a program, answering questions like "what objects can this variable point to?"

Key Features
------------

- **k-CFA Algorithm**: Configurable context sensitivity via the *k* parameter
- **Constraint-Based**: Uses set constraints to model pointer relationships
- **Monotone Semantics**: Static constraints, semantic dependencies, and
  pointer-flow deltas converge to a schedule-independent may-analysis result
- **Unified Type Model**: ``TypeUniverse`` applies MRO, metaclass, subtype,
  and raw-member operations uniformly to user and builtin type references
- **Explicit Class State**: Class construction exposes one of ``Pending``,
  ``Feasible``, ``Invalid``, or ``Unknown`` to call resolution
- **Flow-Sensitive SSA Strong Updates**: Exception-aware Braun SSA over
  local variables and non-escaped module globals kills dead overwrites before
  branch/loop joins while keeping loops, ``try``/``except``/``finally``, and
  closure/``global``/``nonlocal`` captures sound (``flow_sensitive_ssa``)
- **Compositional SCC Module Summaries**: Analyzes non-entry strongly
  connected components in the static import graph in isolated per-SCC
  fixpoints (bounded by ``summary_max_iterations``) with O(1) closed-function
  fast paths for pure helpers (``modular_summaries``) and canonical lexical-metadata
  lazy builtin initialization (``lazy_builtins``) over :class:`~pyflow.ir.canonical.IRScopeGraph`
- **Points-To Queries**: Answer what objects a variable or expression may
  reference
- **Read-Only Result Facade**: Fixed-point field queries never allocate heap
  cells or otherwise mutate analysis state
- **Self-Contained**: Operates independently of other pyflow analysis modules

Quick Start
-----------

.. code-block:: python

   from pyflow.analysis.alias.kcfa import PointerAnalysis

   analysis = PointerAnalysis('''
   x = [1, 2, 3]
   y = x
   z = y[0]
   ''')
   results = analysis.run()
   print(results.points_to("z"))

For project analysis, solver and import-graph budgets are configurable and
completion is explicit on the returned result:

.. code-block:: python

   analysis = PointerAnalysis.from_project(
       "package/__main__.py",
       k=1,
       max_iterations=10_000_000,
       max_import_depth=3,
   )
   results = analysis.run()
   if not results.complete:
       print(
           results.stop_reason,
           results.incomplete_reason,
           results.statistics(),
       )

Modelled patterns
-----------------

* ``importlib.import_module("pkg.mod")`` resolves through the namespace
  manager. Modules already present in the static import graph are bound
  directly; others are parsed and lowered on demand (bounded by
  ``MAX_LAZY_MODULES``). An unresolvable name keeps the conservative stub
  result and marks the analysis incomplete.
* ``super().__call__(...)`` inside a metaclass ``__call__`` resolves to
  ``type.__call__`` and performs the default instantiation of the receiver
  class, including ``__init__`` dispatch.
* Class attributes rebound to a plain function (``A.m = f``) are rebound as
  methods on lookup; functions stored in an instance ``__dict__`` stay
  unbound, matching Python.

See Also
--------

- :doc:`flow_sensitive` - Flow-sensitive alias and escape analysis
- :doc:`../ipa` - Inter-procedural analysis for cross-function tracking
