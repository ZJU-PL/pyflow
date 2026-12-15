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
