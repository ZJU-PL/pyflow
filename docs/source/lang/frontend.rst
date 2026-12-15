Frontend Module
================

The Frontend module extracts Python source code and converts it into PyFlow's internal AST representation. It handles parsing, dependency resolution, and conversion for static analysis.

===============
Overview
===============

The Frontend module (`src/pyflow/frontend/`) bridges Python source code and PyFlow's analysis pipeline:

- **Parsing**: Converting Python source to AST
- **Dependency Resolution**: Handling imports and missing dependencies
- **AST Conversion**: Transforming Python AST to PyFlow AST
- **Function Extraction**: Extracting functions and classes
- **Object Management**: Managing Python objects and representations
- **Intrinsic Models**: Providing IR models for built-in interpreter operations

The implementation is grouped into shared source/resolution utilities plus two
intentional lowering stacks:

- **Shared source & resolution base**:
  ``pyflow.frontend.source`` / ``pyflow.language.modules.workspace`` provide
  PEP 263 source loading (``read_python_source``) and digest-keyed read-only
  AST/expression caching (``parse_source_cached``, ``parse_expr_cached``);
  ``pyflow.frontend.file_selection``, ``pyflow.frontend.entry_discovery``,
  ``pyflow.frontend.resolution``, and ``pyflow.language.modules`` coordinate
  file/entry discovery, project-root inference, import graphs, and ``.pyi`` stubs.
- **Canonical SSA stack** (``pyflow.frontend.canonical``): lowers CPython ASTs
  lazily into immutable, AST-free :class:`~pyflow.ir.canonical.IRScopeGraph`
  graphs for k-CFA pointer analysis, constraint call graphs, capability checks,
  taint-policy classification, and ``pyflow.checker.legacy_dataflow``.
- **Classic compiler stack** (``pyflow.frontend.extractor``,
  ``pyflow.frontend.conversion``, and ``pyflow.frontend.runtime``): lowers
  Python sources into mutable compiler AST ``Code`` objects and ``IRCatalog``
  entries (with parsed-once ``SourceModuleMetadata``) for
  ``cfg``/``ddg``/``pdg``/``cpg``, ``ifds``, ``ipa``/``cpa``/``shape``,
  ``alias.flow_sensitive``, and optimization passes.
- ``pyflow.frontend.interface_builder`` discovers analysis entry points from paths.

Dual-Stack Limitations
----------------------

Both frontends share AST parsing and module/stub resolution, but emit distinct
IRs with no direct IR-to-IR converter. Hybrid workflows (for example,
running ``ifds`` or API queries with constraint call graphs) therefore lower
modules into both stacks and correlate call sites through ``IRCatalog``
source-span publication (``pyflow.analysis.callgraph.publication``). See
:doc:`../ir/index` and :doc:`../ir/canonical` for details.

New code should import supported classes from ``pyflow.frontend``. The package
does not retain forwarding modules for its previous flat layout; imports
should use the canonical locations shown below.

Canonical SSA Frontend
----------------------

``pyflow.frontend.canonical`` lowers Python source modules lazily into AST-free
:class:`~pyflow.ir.canonical.IRScopeGraph` graphs for k-CFA pointer analysis,
constraint call graphs, capability checks, and ``pyflow.checker.legacy_dataflow``.

**Usage:**

.. code-block:: python

   from pyflow.frontend.canonical import lower_module_to_ir

   ir_module = lower_module_to_ir("def f(x): return x + 1", module_name="mod")
   entry = ir_module.module_graph

===============
Key Components
===============

AST Converter
-------------

The ``ASTConverter`` class converts Python's standard AST to PyFlow's internal AST.

**Features:**
  - Handles all major Python constructs (functions, classes, control flow, expressions)
  - Preserves semantic information and creates proper annotations
  - Supports Python 3.x syntax

**Example:**

.. code-block:: python

   from pyflow.frontend.conversion.ast import ASTConverter
   import ast as python_ast
   
   source = "def add(x, y): return x + y"
   tree = python_ast.parse(source)
   converter = ASTConverter()
   pyflow_ast = converter.convert_python_ast_to_pyflow(tree.body)

Program Extractor
-----------------

The ``Extractor`` class orchestrates program extraction from Python source.

**Usage:**

.. code-block:: python

   from pyflow.frontend.extractor import Extractor
   from pyflow.application.context import CompilerContext
   
   compiler = CompilerContext()
   extractor = Extractor(compiler, verbose=True)
   
   # Extract from source, file, or multiple files
   program = extractor.extract_from_source(source_code, "example.py")
   program = extractor.extract_from_file("example.py")
   program = extractor.extract_from_multiple_files({"file1.py": source1})

**Key Methods:**
  - ``extract_from_source()``, ``extract_from_file()``, ``extract_from_multiple_files()``
  - ``convertFunction()`` - Convert Python function to PyFlow AST
  - ``getObject()`` - Get or create object representation

Function Extractor
------------------

The ``FunctionExtractor`` class extracts and converts individual Python functions.

**Usage:**

.. code-block:: python

   from pyflow.frontend.conversion.functions import FunctionExtractor
   
   extractor = FunctionExtractor(verbose=True)
   pyflow_code = extractor.convert_function(
       my_function,
       source_code="def my_function(x, y): return x + y"
   )

Dependency Resolver
-------------------

The ``DependencyResolver`` class handles import dependencies with multiple strategies:

**AUTO** (default): AST-only extraction (side-effect free)
**STUBS**: Creates stub modules for missing dependencies
**AST_ONLY**: Only uses AST parsing (safe for untrusted code)
**STRICT**: Fails if dependencies can't be resolved
**NOOP**: Treats external dependencies as no-ops

Runtime extraction (``STRICT``, ``STUBS``, ``NOOP`` with
``allow_runtime_execution=True``) executes in an isolated subprocess to avoid
polluting analyzer process state (for example, ``sys.modules`` mutations).

For CI and production hardening, the dependency resolver also supports quality
gates:

- ``fail_on_diagnostics``: fail when any resolver diagnostic is recorded
- ``max_diagnostics``: fail when diagnostic count exceeds a threshold
- ``max_runtime_fallback_ratio``: fail when runtime-to-AST fallback ratio exceeds a threshold

**Usage:**

.. code-block:: python

   from pyflow.frontend.resolution.dependencies import DependencyResolver
   
   resolver = DependencyResolver(strategy="auto", verbose=True)
   functions = resolver.extract_functions(source_code, "example.py")

Object Manager
---------------

The ``ObjectManager`` class manages Python objects and their PyFlow representations.

**Usage:**

.. code-block:: python

   from pyflow.frontend.runtime.objects import ObjectManager
   
   manager = ObjectManager(verbose=True)
   obj = manager.get_object(some_python_object)
   func_obj, code_obj = manager.get_object_call(my_function)
   manager.ensure_loaded(obj)

**Key Methods:**
  - ``get_object()``, ``get_object_call()``, ``make_imaginary()``, ``ensure_loaded()``

Intrinsic Manager
-----------------

The ``IntrinsicManager`` class manages IR models for built-in Python operations
such as arithmetic, comparison, attribute access, and function calls.

**Usage:**

.. code-block:: python

   from pyflow.frontend.runtime.intrinsics import IntrinsicManager
   
   manager = IntrinsicManager(compiler)
   add_stub = manager.stubs.exports["interpreter__add__"]

===============
Workflow
===============

Typical workflow:

1. Create Extractor with compiler context
2. Provide source (single file, multiple files, or source strings)
3. Extract program (functions and classes)
4. Convert functions to PyFlow AST as needed
5. Pass to analysis pipeline

**Example:**

.. code-block:: python

   from pyflow.frontend.extractor import Extractor
   from pyflow.application.context import CompilerContext
   
   compiler = CompilerContext()
   extractor = Extractor(compiler, verbose=True)
   
   source = """
   def add(x, y):
       return x + y
   """
   
   program = extractor.extract_from_source(source, "example.py")
   code = extractor.convertFunction(add_func)

========================================
Integration with Analysis
========================================

The frontend integrates with PyFlow's analysis pipeline:

- **Program Object**: Extracted functions added to ``program.liveCode``
- **AST Conversion**: Functions converted to PyFlow AST on demand with annotations
- **Dependency Handling**: Missing dependencies handled via stubs or AST fallback

===============
Error Handling
===============

The frontend handles:
- **Syntax Errors**: Caught during parsing, reported with file location
- **Import Errors**: Handled by dependency resolver based on strategy
- **Missing Source**: Minimal code stubs created, signatures preserved
- **Type Errors**: Object creation errors caught, fallback objects provided

===============
See Also
===============

- :doc:`../ir/canonical` - Canonical AST-free SSA IR
- :doc:`ast` - PyFlow AST node definitions
- :doc:`index` - Language module overview
- :doc:`../analysis/index` - Analysis modules
- :doc:`../overview` - PyFlow architecture
