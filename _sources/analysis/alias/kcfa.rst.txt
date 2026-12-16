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
- **Starred Arguments**: Calls with multiple ``*iterable`` arguments track
  possible positional shifts. Variable lengths can introduce extra aliases
  in later parameters and ``*args``, including possible keyword and default
  bindings for parameters left open by shorter expansions.
  Builtin summaries expand known tuple arguments and track alternative
  arities for operations such as ``getattr``, ``next`` and ``dict.get``.
  Forwarding ``**obj.__dict__`` preserves named attributes. Calls can also
  observe changes to ``__defaults__``, ``__kwdefaults__`` and closure cells.
  This includes defaults set from another module on functions and on
  constructor methods (``__new__`` and ``__init__``).
  As with other mutable state, older and newer values may both appear.
- **Attribute dictionaries**: Function attributes are visible through
  bound methods, ``vars(fn)`` and ``fn.__dict__``. Assigning a dictionary to
  an instance's or function's ``__dict__`` preserves flows in both directions.
  The ``.mapping`` proxies on keys, values and items views of an attribute
  dictionary track new attributes, including writes from other modules.
- **Bounded sequence positions**: Lists and tuples retain individual
  positions 0 through 31 when known. Higher positions read the shared
  element set, which may include earlier elements. This also applies to
  normalized negative indices and sequence copies. Dictionary keys are
  independent of this limit. Slice objects preserve their original
  ``start``, ``stop`` and ``step`` for user-defined subscription methods.
- **Command-line dispatch**: The bundled ``argparse`` model propagates
  defaults and callbacks from parent parsers and nested subcommands to
  parsed namespaces. It joins possible subcommands without selecting a
  particular argument vector. Constant and repeated options can contribute
  values alongside defaults and converter results.
- **Generated Constructors**: Dataclasses and named tuples track unpacked
  arguments, including dataclass ``InitVar`` values passed to ``__post_init__``.
  The ``dataclasses.replace`` model invokes the constructor on the new object.
  Named tuples expose their field names and defaults. The class form of
  ``typing.NamedTuple`` tracks individual fields through ``_asdict()`` and
  ``_replace()``; the functional form accepts name/type pairs.
- **Monotone Semantics**: Static constraints, semantic dependencies, and
  pointer-flow deltas converge to a schedule-independent may-analysis result
- **Native Effects**: Argument selectors operate on unpacked values. A
  wildcard field write can reach later named reads. Fresh container effects
  support container operations, and unsupported effects cannot establish
  that a native call is fully modeled.
- **Unified Type Model**: ``TypeUniverse`` applies MRO, metaclass, subtype,
  and raw-member operations uniformly to user and builtin type references
- **Runtime Types**: ``type(value)`` and builtin ``value.__class__`` reads
  use the same abstract identities as builtin constructor names. Type
  guards account for class reassignment and proxy ``__class__`` properties.
- **Explicit Class State**: Class construction exposes one of ``Pending``,
  ``Feasible``, ``Invalid``, or ``Unknown`` to call resolution
- **Computed Attributes**: Dynamic lookups include class and inherited
  attributes, bound methods and properties. Writes with an unknown name
  can reach declared slots and reads on subclasses.
  Direct calls to the builtin attribute accessors retain descriptor
  behavior without recursively re-entering instance interceptors.
  Implicit calls such as ``obj()`` can reach descriptors and nested
  callable objects stored in ``__call__``. For calls, arithmetic and
  comparisons, implicit special methods are looked up on the type,
  even if the instance has an attribute with the same name.
- **Exception propagation**: A handler does not by itself prove that a
  callee's exception cannot escape. Explicit raises propagate through
  enclosing calls, including causes constructed by ``raise ... from Type``.
  The analysis tracks builtin exception fields, notes, and traceback
  frames exposed by ``__traceback__`` and ``sys.exc_info()``. Tracebacks
  summarize possible frames without preserving their exact stack order.
  Context manager exit hooks receive both the normal ``None`` arguments
  and possible exception types, values and tracebacks. Suppression can
  invoke truth hooks on the exit result, after awaiting an async exit.
- **Implicit truth tests**: Conditions use the type's truth protocol even
  when the name ``bool`` is shadowed. The analysis tracks inherited and
  dynamically supplied methods, including ``__index__`` on a length result.
- **Flow-Sensitive SSA Strong Updates**: Exception-aware Braun SSA over
  local variables and non-escaped module globals kills dead overwrites before
  branch/loop joins while keeping loops, ``try``/``except``/``finally``, and
  closure/``global``/``nonlocal`` captures sound (``flow_sensitive_ssa``)
- **Compositional SCC Module Summaries**: Analyzes non-entry strongly
  connected components in the static import graph in isolated per-SCC
  fixpoints (bounded by ``summary_max_iterations``) with closed-function
  fast paths for pure helpers (``modular_summaries``) and canonical lexical-metadata
  lazy builtin initialization (``lazy_builtins``) over :class:`~pyflow.ir.canonical.IRScopeGraph`
- **Cross-module Updates**: Imported summaries reconnect dynamic attribute
  reads, keyword mappings, awaitables and class bindings to writes from
  other modules. Parameter bindings remain queryable for summarized
  helpers; helpers assigning to named locals use ordinary propagation.
  Empty call targets
  are rechecked after those writes. A truncated dependency can leave reads
  of shared imports incomplete even when the entry solver reaches a fixed point.
- **Module Namespaces**: ``globals()``, module-level ``locals()``,
  ``vars(module)`` and ``module.__dict__`` share a live mapping. Dynamic
  writes may reach both attribute reads and bare global loads.
- **Points-To Queries**: Answer what objects a variable or expression may
  reference. An incomplete callee or awaitable also makes its result
  incomplete, even when a known alternative supplies some return values.
  Builtin summaries propagate input uncertainty to their results. Deferred
  fallback batches count toward the solver budget, and a fixed point requires
  all such batches to finish.
- **File Objects**: Builtin ``open`` models path conversion and custom opener
  callbacks. Reading or iterating a file yields text or bytes according to
  literal mode flags; computed modes conservatively allow both.
- **Binary Buffers**: ``bytes`` conversions preserve possible aliases returned
  by ``__bytes__``. Bytearray slices copy elements, while memoryview slices
  keep the original buffer and share element writes across views.
- **Dictionary Views**: The ``.mapping`` proxy on keys, items and values
  sees later dictionary writes. Proxy reads may include other keys' values.
  ``ChainMap.new_child`` includes supplied keyword arguments.
- **Escaping Methods and Imports**: Bound builtin callbacks retain their
  receivers across scopes. Star imports include string names that flow
  into ``__all__``, including private names. Named imports from builtin
  modules such as ``itertools`` use the bundled function models.
- **Iterators**: Explicit ``__next__()`` calls on builtin iterators read
  the same elements as ``next()``. Bound iterator methods can also supply
  dataclass defaults.
- **Context Managers**: Context decorators retain wrapped return values.
  Both exit stack variants track registered callbacks across ``pop_all()``,
  and ``aclosing`` invokes the asynchronous cleanup method.
- **User Interface Callbacks**: Gradio component values can reach event
  handlers and their outputs. Streamlit models widget selections, callback
  arguments and shared session state. These are possible flows, independent
  of event order or whether a user interacts with a widget.
- **Datetime**: Arithmetic with timedeltas and conversions such as ``combine``
  and ``timetz`` retain timezone objects without evaluating calendar values.
- **JSON and Regular Expressions**: Decoder hooks can supply top-level or
  nested JSON values, and encoder callbacks can see nested objects. The JSON
  model merges possible elements across nesting depths. Regex matches track
  indexed captures and defaults for unmatched groups.
- **Formatting**: Single-field formatting can preserve a string subclass
  returned by user code. Explicit print streams receive ``write`` calls and
  possible ``flush`` calls.
- **Logging**: Log records carry ``extra`` values through adapters, filters,
  handlers and formatters. The model includes custom record factories,
  stream writes and flushes, and handlers registered on the root logger
  via ``basicConfig``.
- **Pydantic**: Model copies track updated values separately from the source
  model. Field factories run at construction, even for unread fields.
  Single-argument factories receive a view of the model's field data.
  This can include later fields; the model does not enforce validation order.
  Updates and exports may retain extra values.
- **Suspended frames**: ``yield from`` delegates to the iterator produced by
  ``iter()``, including its ``send``, ``throw`` and ``close`` hooks. Completion
  values from user iterators flow through ``StopIteration.value`` to
  ``yield from`` and ``await``. Reads of ``gi_frame``, ``ag_frame`` and
  ``cr_frame`` expose the frame's globals and locals. Local values may
  include bindings from multiple suspension points and writes through
  Python 3.13's frame locals proxy. Coroutine and async generator
  delegation is visible via ``cr_await`` and ``ag_await``. Exceptions raised
  while resuming an async generator propagate to the awaiting caller.
- **Async Results**: With ``asyncio.gather(..., return_exceptions=True)``,
  exceptions raised by child coroutines can flow to the awaited result list.
  A dynamic flag or ``**kwargs`` can also enable this flow.
  The bundled ``asyncio.create_task`` model keeps a task distinct from its
  coroutine and forwards results and exceptions through both ``await task``
  and ``task.result()``. Tasks may appear in either set returned by
  ``asyncio.wait`` when a timeout or early completion is possible.
  The model also tracks ``task.exception()`` and the possible task or
  existing future returned by ``asyncio.ensure_future()``.
- **Read-Only Result Facade**: Fixed-point field queries never allocate heap
  cells or otherwise mutate analysis state
- **Self-Contained**: Operates independently of other pyflow analysis modules

Extending protocol and summary handling
---------------------------------------

For an implicit operation, use a type-only attribute read or the
``SpecialMethods`` dispatcher in ``processor/special_methods.py``. Both use
``AttributeResolver.resolve_special``: instances look up methods on their
type, while classes look on their metaclass. For example, ``C[key]`` can
invoke the metaclass's ``__getitem__`` or fall back to ``C.__class_getitem__``.
An explicit ``C.__getitem__`` remains an ordinary attribute lookup.

When a model watches mutable state beyond the identities of its arguments,
register the call with ``SummaryDependencies.watch_call``. For a dependency
that cannot be restored by replaying the call, pair its registration with
a restore function in ``processor/summary_dependencies.py``. Store the
arguments in the summary, never a callback bound to the source solver.
Test both import orders and compare with ``modular_summaries=False``.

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

Read-only relations and validation
----------------------------------

Every result exposes typed relations over the solved identities. Keep
context-qualified objects for joins: printable object labels may omit
receiver or heap identity.

.. code-block:: python

   from pyflow.analysis.alias.kcfa import PointerAnalysis, validate_analysis

   result = PointerAnalysis("def identity(x): return x\na = identity([])").run()
   relations = result.relations
   for row in relations.argument_bindings():
       print(row.source, row.formal, row.destination)
   assert any(row.callee.stmt.name == "identity" for row in relations.return_flows())
   audit = validate_analysis(result)
   assert audit.valid and not audit.skipped

* ``bindings()`` groups variables with immutable points-to sets.
  ``var_points_to()`` and ``field_points_to()`` yield individual
  (variable, object) and (owner, field, object) rows.
* ``allocations()`` provides allocation sites and objects.
  ``reachable_contexts()`` and ``call_edges()`` expose the resolved scopes
  and calls. ``argument_bindings()`` records the actual source, formal and
  destination (a field for packed arguments). ``return_flows()`` includes
  direct argument-to-result shortcuts from closed summaries.
* ``attribute_reads()`` and ``attribute_writes()`` resolve modeled
  attribute constraints to receivers. Writes include deletes.
* ``relations.export(directory)`` writes nine sorted TSV relations with
  column headers and returns the row counts. Use the object and scope
  columns as join keys. Check the result's completeness before interpreting
  missing rows.

Validation checks ownership of bitsets, allocation and context identities,
field owners, graph indexes, propagation through calls and returns,
collapsed cycles, hydrated summaries, uncertainty and query immutability.
Guard outputs are checked without replaying callbacks. ``valid`` means
the executed checks passed; ``skipped`` identifies exclusions for partial
fixpoints and widening. It does not certify semantic completeness.

Local completeness
~~~~~~~~~~~~~~~~~~

``result.complete`` applies to the program. Use ``result.completeness``
to ask about a smaller region. Each query returns ``complete`` and
``reasons``. Global solver budgets and failed frontend translation affect
all queries. Otherwise the analysis follows dependencies, including
reachable fields, call arguments and bound receivers. A missing call
can make a write check inconclusive even when its argument's identity
is known.

.. code-block:: python

   from pyflow.analysis.alias.kcfa import PointerAnalysis
   from pyflow.analysis.alias.kcfa.derived import DerivedFacts

   result = PointerAnalysis("items = []\nother = {}\nmissing(items)").run()
   facts = DerivedFacts(result)
   (items,) = facts.modref.objects("items")
   (other,) = facts.modref.objects("other")
   coverage = result.completeness
   assert not result.complete
   assert coverage.for_variable("items").complete
   assert not coverage.for_object(items).complete
   assert coverage.for_object(other).complete

``for_function(scope)`` accepts a scope or fully qualified function name.
``for_effect(access)`` accepts an object access from Mod/Ref.
``for_client_query(objects=..., variables=..., scopes=..., sites=...)``
combines these dependencies. Site selection restricts the initial scopes;
resolved callees contribute their full bodies.

Independent heap sensitivity
----------------------------

Set ``k`` (or ``context_policy``) to select calling contexts and ``h``
(or ``heap_context_policy``) for the suffix retained on data allocations.
Omitting both heap options preserves the original policy. Zero merges
contexts at each allocation site. Depth must not exceed the available
history. For example, ``context_policy="2-obj", heap_context_policy="1-obj"``
uses two levels for calls and one for heap objects. For a hybrid policy,
numeric ``h`` caps each component. Positive named policies must use the
same context family; the solver cannot reconstruct discarded history.

.. code-block:: python

   from pyflow.analysis.alias.kcfa import AliasStatus, HeapAbstraction, PointerAnalysis

   source = """
   def make(x): return [x]
   def relay(arg): return make(arg)
   a = relay(1)
   b = relay(2)
   """
   merged = PointerAnalysis(source, k=2, h=1).run()
   split = PointerAnalysis(source, k=2, heap_context_policy="2-cfa").run()
   assert len(merged.binding_ids_for_name("x")) == 2
   assert merged.alias_status("a", "b") == AliasStatus.ALIASES
   assert split.alias_status("a", "b") == AliasStatus.DOES_NOT_ALIAS

   heap = HeapAbstraction(containers="call-context", integers="type")
   custom = PointerAnalysis(source, k=2, h=0, heap_abstraction=heap).run()
   assert custom.alias_status("a", "b") == AliasStatus.DOES_NOT_ALIAS

Both source and project analysis accept ``heap_abstraction``:

* ``instances``, ``containers`` and ``immutable_containers`` default to
  ``context-sensitive`` (follow the heap policy). Choose
  ``allocation-site`` to discard history, or ``call-context`` to keep
  the calling context even if the heap depth is smaller.
* ``strings`` and ``integers`` support ``allocation-site`` (default),
  ``value`` and ``type``. Structural integer keys and literal indexes
  retain their values. For strings, ``selective-constant`` keeps
  identifiers, direct literal keys and indexes, and ``keep_strings``
  entries; other strings are merged by type. Booleans and None stay distinct.
* ``functions="definition-site"`` merges closed function definitions.
  Functions with captured bindings, defaults or decorators retain their
  lexical environment. ``closures="capture-context"`` preserves cells.
  ``native_objects="access-path"`` merges native objects with the same
  access path. Classes and suspended frames retain their dispatch contexts.

Derived facts, clients and statistics
--------------------------------------

The solver produces points-to sets, heap fields and resolved calls.
``kcfa.derived`` derives reusable facts from one solved result.
``kcfa.clients`` checks specific properties of the program.
``kcfa.statistics`` measures analysis precision and summarizes results.
Each layer can be used without running the other downstream analyses.

Derived facts
~~~~~~~~~~~~~

``DerivedFacts`` lazily builds one Mod/Ref index and one set of function
summaries. A new dictionary can share a mutable list with its input:

.. code-block:: python

   from pyflow.analysis.alias.kcfa import PointerAnalysis
   from pyflow.analysis.alias.kcfa.derived import DerivedFacts

   result = PointerAnalysis("""
   def normalize(config):
       local = config.copy()
       local["options"].sort()
       return local

   original = {"options": [2, 1]}
   output = normalize(original)
   """).run()
   facts = DerivedFacts(result)
   query = facts.modref
   original = query.objects("original")
   output = query.objects("output")
   assert original.isdisjoint(output)
   shared = query.shared_mutable_objects(original, output)
   assert shared & query.modified_objects("__main__.normalize")

   (summary,) = facts.functions.for_function("__main__.normalize")
   assert summary.modified_arguments == ("config",)
   assert "argument:config['options']" in summary.writes
   assert summary.returns_fresh and summary.shares_input
   assert summary.side_effect_free is False

Pass a ``BindingId`` from ``result.binding_ids_for_name()`` to select a
single binding instead of joining names. ``reachable_objects(roots)``
includes the roots; ``explain_reachability(root, obj)`` returns a shortest
field path or ``None``. ``read_objects(scope)`` and ``modified_objects(scope)``
include resolved callees unless ``transitive=False``. Pass a scope from
``query.scopes`` to select a context. ``may_modify(scope, obj)`` returns
``None`` for an unknown scope or inconclusive negative.

Each reached function has one summary per context. ``summary.effects``
records the operation, location, context and path relative to the
summarized function. An initializer may write its receiver while its caller
only writes a new local. Other roots include referenced globals, captured
variables and defaults retained by callees.

* ``readonly`` describes whether the call avoids writes to arguments,
  receivers and shared state. ``side_effect_free`` additionally accounts
  for selected external operations such as printing and opening files.
  Neither is a proof of determinism or full I/O coverage.
* ``return_aliases`` describes return targets reachable from the roots.
  ``returns_fresh`` identifies modeled containers and instances allocated
  in the call tree. Mixed or unclassified returns yield ``None``.
  ``shares_input`` checks sharing of mutable descendants.
* Inspect ``summary.unknown`` for inconclusive results, including incomplete
  solving, excluded callees, deferred execution and potential exception escape.

Application checks
~~~~~~~~~~~~~~~~~~

Select checks independently using the same facts:

.. code-block:: python

   from pyflow.analysis.alias.kcfa.clients import (
       check_effect_contracts, check_iteration_invalidation,
       check_protected_object_writes, check_shared_state_writes,
   )

   protected = check_protected_object_writes(facts, roots=("original",))
   shared_writes = check_shared_state_writes(facts)
   assert protected.findings[0].path == ("['options']",)
   assert shared_writes.findings[0].kind == "shallow_copy"
   assert not check_iteration_invalidation(facts).findings
   assert not check_effect_contracts(facts)  # No declared contracts.

* **Iteration invalidation** checks size-changing writes on paths back
  to a synchronous loop header, including helper calls and dictionary
  views. It distinguishes snapshots and common value replacements.
* **Shared state writes** checks shallow copies, repeated list elements,
  mutable defaults and returned fields. Pass ``pairs=(("original", "output"),)``
  to check additional pairs.
* **Protected object writes** checks each configured root and its fields.
  Exempt writers or initialization lines using
  ``allowed_scopes=("app.initialize",)`` or ``allowed_sites=(("app", 12),)``.
* **Effect contracts** interprets decorators named ``readonly`` or ``pure``
  and reports ``may_violate``, ``no_match`` or ``unknown`` with evidence.
  The facts themselves do not interpret decorators as policies.

A finding represents a possible effect. Heap fields may join writes from
different times; custom iterators and unmodeled native effects may be
missed. Check ``report.unknown`` before interpreting negative results.

Runtime type-error checks
~~~~~~~~~~~~~~~~~~~~~~~~~

``check_type_errors`` checks canonical operations separately in each reached
calling context. It reports the operation, source location, operand type
sets and any missing or inferred evidence. For example, the same function
can contain an invalid addition for one caller and a valid one for another:

.. code-block:: python

   from pyflow.analysis.alias.kcfa import PointerAnalysis
   from pyflow.analysis.alias.kcfa.clients import check_type_errors, Verdict
   from pyflow.analysis.alias.kcfa.derived import DerivedFacts

   result = PointerAnalysis("""
   def append_suffix(value):
       return value + "!"
   items = [42, "ok"]
   bad = append_suffix(items[0])
   good = append_suffix(items[1])
   """, k=1).run()
   facts = DerivedFacts(result)
   report = check_type_errors(facts)
   (issue,) = report.findings
   assert issue.verdict == Verdict.DEFINITELY_INVALID
   assert issue.operands == (("int",), ("str",))
   print(issue.function, issue.line, issue.context, issue.code)

``report.checks`` includes all four verdicts:

* ``definitely_invalid``: every modeled type combination at this operation
  fails the check, with no missing or speculative operand evidence.
* ``possibly_invalid``: at least one combination fails but the evidence
  is mixed, incomplete or speculative. Independent type sets can include
  combinations that never occur together.
* ``valid``: all modeled combinations pass this check.
* ``unknown``: insufficient evidence. Empty points-to sets, opaque objects
  and unmodeled protocols cannot establish validity.

A verdict is about type compatibility **if the operation is reached**.
It does not establish path feasibility or exclude value errors. A mismatch
with a Python annotation is a contract violation and need not raise at
runtime. ``report.findings`` contains only the two invalid verdicts.
``report.to_dict()`` includes the findings, statistics and solver status.

The checker covers builtin arithmetic, ordering, membership, unary
operators, subscriptions and writes, hashability, iteration, callability,
selected builtin arguments, context managers and awaiting. It checks
Python call binding, explicit argument and return annotations, and
supported external signatures from the stub resolver. Annotation checks
compare runtime classes, not all generic parameters. Unrecognized custom
operators, including possible reflected methods, remain unknown.
A literal ``**kwargs`` mapping can support a possible binding diagnostic
even if the analysis cannot rule out intervening changes.

``facts.runtime_types.operand(scope, operand)`` provides the underlying
type projection. The checker keeps the following hints separate from
these facts:

* With ``analyze_all_scopes=True``, the entry module's uncalled functions
  are also analyzed. Unbound parameters can obtain hints from defaults,
  annotations, surviving None branches or method use. Usage scoring
  prefers a unique class matching method names, positional arity and
  named keywords. Ties remain unresolved.
* Class member defaults and None checks supply tentative types. When
  the caller and receiver are unique, simple straight-line setter calls
  can narrow a field read. This is not general temporal heap analysis.

Use ``infer_usage=False`` or ``refine_members=False`` to disable receiver
scoring or call-order refinement, respectively. The hints never change
the solver or establish a definite verdict.

Analysis statistics
~~~~~~~~~~~~~~~~~~~

Use ``kcfa.statistics.collect_statistics(result)`` for call graph, cast,
points-to, alias and escape metrics. ``effect_statistics(facts)`` counts
function contexts separately from distinct functions. ``compare_statistics``
compares two labeled statistics objects. ``compare_checks(before, after)``
compares complete, common checks from two write reports. Fewer matches
alone do not establish that false positives decreased.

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
