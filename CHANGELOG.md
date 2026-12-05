# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.3] - 2026-12-05

### Fixed

- Fixed call graph engine issues investigated from repository sweeps:
  - k-CFA internal instance attribute reads preserve plain functions instead
    of incorrectly binding a receiver, and repeated attribute lookups reuse
    pointer-flow edges while continuing to observe later field writes.
  - k-CFA unresolved-call diagnostics index resolved call sites once instead
    of repeatedly scanning every constraint.
  - Ordinary, generator, and coroutine method bodies share analysis according
    to the selected context policy instead of duplicating bodies for each
    bound receiver or suspended object. Generator/coroutine classmethods
    receive their class argument and honor receiver-sensitive policies.
  - Duplicate k-CFA constraints and already-propagated points-to facts no
    longer consume solver work. Class/MRO and receiver-binding flows are
    shared; optional attribute hooks activate only when a target is found,
    including targets discovered after the initial lookup.
    Immutable abstract objects cache their full identity hash, including
    subclass fields, instead of repeatedly hashing nested receiver trees.
  - Constraint-engine change detection retains closure definition contexts;
    repeated annotation resolution caches syntax while reevaluating bindings.
  - Widened constraint-engine bindings retain bounded representatives instead
    of repeatedly replacing them on further non-callable joins, while still
    admitting late callable targets. Priority scheduling gives less-visited
    states a turn within each import/entry tier, and calls bind unions of
    equivalent method receivers once.

- Fixed TypeInfo precision, annotation resolution, and CallGraph/TypeInfo
  project-scale performance issues uncovered across all 100 `top100`
  repositories (`Comfy-Org--ComfyUI`, `pytorch--pytorch`, `fastapi--fastapi`,
  `ansible--ansible`, `unclecode--crawl4ai`, `yt-dlp--yt-dlp`, `django--django`,
  `pandas`, Wave 5):
  - Resolved `os.environ.copy()`, `urllib.parse.parse_qs`, `re.Match.group`
    multi-key calls, `array.array` creation/indexing/slicing/iteration, and
    `collections.defaultdict(list)` subscripting/iteration without leaking
    unbound `AnyStr` or `_T` TypeVars.
  - Handled `@classmethod` `cls: type[Self]` calls, `@classproperty`
    descriptors, aliased `Self`/`TypeAlias` definitions in class bodies,
    module-level bare type aliases and `TypeVar(...)`/`ParamSpec(...)`
    declarations in `TypeInfoService`, qualified builtin class objects
    (`builtins.int`/`float`/`tuple`), lowercase `any`/`list` annotations, and
    uninstalled external container element annotations without false positives.
  - Added `%`-formatting support for `NotImplementedError`, `NamedTuple`, and
    numeric `%d`/`%f` float coercions; tolerated untyped overrides and
    zero-arg `BaseSettings` subclasses cleanly.
  - Eliminated TypeInfo cache/re-refresh ping-pong bottlenecks (`_facts_epoch`
    now bumps only on actual signature/fact changes with bounded 3-pass refresh
    and safe nested `_external_project_type_cache` caching; `ProjectContext`
    directory cache invalidates via directory mtime), and replaced the full-AST
    walk in constraint-based CallGraph `_shadowed_class_names_in_module` with
    a statement-block walk, bringing all 10 previously timing-out repos under
    budget with zero crashes across all 100 `top100` repositories.

- Fixed false-positive TypeInfo diagnostics, missing cross-module subtype
  edges, union method TypeVar leaks, model subclass field inheritance, and CLI
  directory-scan resilience across `top100` repositories (`pallets--flask`,
  `scrapy--scrapy`, `apache--superset`, `fastapi--fastapi`,
  `ultralytics--ultralytics`, `ZhuLinsen--daily_stock_analysis`,
  `fighting41love--funNLP`, Wave 4):
  - Marked synthetic placeholder classes in `BuiltinTypeLookup` and rejected
    synthetic and non-stdlib external classes when checking `attr-defined`
    diagnostics; also skipped `attr-defined` for `types.SimpleNamespace` and
    stdlib classes defining stub `__getattr__`.
  - Registered subclass edges, `is_protocol`, and `has_unresolved_bases` on
    `TypeSystem` when collecting classes from source and `.pyi` stubs so
    cross-module subclass assignability holds without bogus
    `annotation-mismatch` errors.
  - Enabled runtime class narrowing in `isinstance(other, self.__class__)` and
    added membership narrowing for typed container variables (`set`, `frozenset`,
    `list`, `tuple`, `dict`).
  - Propagated `is_model_class` across Pydantic/Struct subclasses (`UserInDB(User)`)
    so inherited models include their own annotated constructor fields.
  - Ordered `_UNION_JOIN_METHODS` (including `pop`, `popitem`, `setdefault`) and
    native container dispatch ahead of raw stub `CallableType` signatures so
    dict union `.pop(...)` calls join values without leaking unbound `_T`.
  - Updated directory-wide `pyflow typeinfo` scans to warn and skip individual
    unparseable files instead of aborting the whole project report.

- Fixed case-alias module duplication, try/except MRO self-cycles, and
  unbounded TypeInfo transitive collection / single-file runtime budgets
  uncovered across `top100` repositories (`xtekky--gpt4free`, `keras`,
  `transformers`, `unsloth`, `daily_stock_analysis`, `hermes-agent`, Wave 3):
  - Pruned shadowed self-bases in `ConstraintCallGraphBuilder` when a class
    shadows an imported or conditional fallback class in the same module
    (e.g., `except ImportError: class BaseModel: ...; class BaseModel(BaseModel):`).
  - Enforced PEP 235 exact-case filename matching in `ProjectContext.find_module`
    (with positive-only directory entry caching) and added inode-based module
    deduplication in `ConstraintCallGraphBuilder._load_modules` so case-insensitive
    filesystems and symlink aliases map to a single canonical module.
  - Added `InferenceOptions.max_seconds` per-file deadline checks with the
    `inference-time-budget-exceeded` diagnostic and propagated remaining
    `ProjectTypeInferenceEngine` time budgets into each module inference pass.
  - Added `max_transitive_collected_modules` and `max_transitive_inference_seconds`
    budgets to `TypeInfoService` and `TypeFactBridge` (bounded to `48` inside
    `ConstraintCallGraphBuilder`), skipped star-import expansion and eager
    third-party re-collection past budget, avoided clearing `_reexport_cache`
    on nested collection exits, and restricted `_fill_missing_attribute_joins`
    to valid identifier keys so subscript assignments like `box.items['k'] = 1`
    do not trigger bogus external attribute lookups.

- Fixed PEP 560 `typing.Generic` MRO conflicts, TypeInfo hot-path overhead,
  unbounded `ProjectTypeInferenceEngine` discovery, and CLI file-encoding
  handling (Wave 2 `top100` audit):
  - Pruned redundant `typing.Generic` / `typing_extensions.Generic` bases in
    `ConstraintCallGraphBuilder` when another resolved base already inherits
    `Generic` or `Protocol` (matching PEP 560 `Generic.__mro_entries__` and
    eliminating false `Inconsistent MRO` warnings on `microsoft--autogen`), and
    applied self-shadowed base filtering inside `_update_runtime_class_bases`.
  - Added singleton `_BOTTOM_VALUE` / `_UNRESOLVED_VALUE` domain instances,
    atomic-type `_bound_type_depth` fast paths, identical-expression
    short-circuits in `_record_expression`, and external lookup memoization plus
    optional `max_modules` / `time_budget_seconds` limits in
    `ProjectTypeInferenceEngine`.
  - Updated `pyflow typeinfo` (`_collect`) to read Python source via
    `tokenize.open` instead of hardcoded UTF-8 so PEP 263 encoded files succeed.

- Fixed transitive TypeInfo & CallGraph performance bottlenecks and false MRO
  self-cycles uncovered across real-world `top100` repositories (`keras`,
  `MemPalace`, `scikit-learn`, `learn-claude-code`):
  - Eliminated cascading transitive deferred inferences in `TypeInfoService`
    with a depth guard and bounded transitive inference budget, tracked module
    defined names to skip `infer_source` lookups for absent attributes,
    replaced whole-cache clears with targeted `_invalidate_external_symbol_cache`,
    gated import-refresh re-inference to modules whose imports actually changed,
    and extracted PEP 695/annotated `TypeAlias` definitions during source collection.
  - Memoized parameter-to-return dependency scans on `_FunctionInfo` in
    `CallInference._return_dependencies`.
  - Configured `ConstraintCallGraphBuilder`'s lazy `TypeFactBridge` with
    `enable_static_inference=False` and gated fallback queries to loaded project
    classes/modules with remaining fixpoint budget.
  - Pruned spurious self-cycles in `_resolve_class_bases` when a class shadows
    an imported base with the same name (`from _impl import Base; class Base(Base):`).

- Fixed an $O(N^3)$ performance cliff in `TypeInfoService` when collecting large
  transitive dependency graphs with partial modules (discovered during
  real-world profiling of `MiroFish`): replaced linear list scans over
  `_collection_diagnostics` with $O(1)$ set/per-module indexing, memoized
  `_summary_type` and `collect_missing=False` re-export lookups, and made
  `_refresh_import_facts` cache shared targets and skip unchanged resolved
  imports across passes.

### Added

- Unified user-friendly bug report rendering across `ifds`, `ast-dataflow`, and
  `cpg` (`pyflow security --format text|screen|markdown|html|sarif`):
  - Added `pyflow.checker.formatters.report_render` producing numbered findings
    with source code context snippets, `^~~~` highlights, indented
    Source -> Sink dataflow traces with inline source lines, CWE references,
    and remediation suggestions, while moving verbose solver statistics behind
    `--verbose`.
  - Added `--format markdown` (GitHub-Flavored Markdown) and enabled
    `--format screen` (ANSI-colored terminal) and `--format html`
    (self-contained interactive HTML5 with severity filtering and expandable
    traces) for all engines.
  - Upgraded IFDS `code_flow` witnesses with real call-stack `nesting_level`
    and human-readable step descriptions, and added `explain_path` traces,
    CWEs, and remediation suggestions to IFDS nullness and typestate findings.
  - Unified CPG SARIF adapters (`formatters/cpg.py` and `formatters/security.py`)
    to anchor primary locations at the sink, added `partialFingerprints` and
    column support to `ast-dataflow` and `cpg` SARIF output, and preserved
    `suggestion` and normalized `code_flow` in `--json-schema unified`.

- Added engine-agnostic `PublishedTypeFact` / `PublishedProcedureTypes` records
  and `Capabilities.TYPE_SYMBOL_TYPES`, `TYPE_CALL_RETURNS`, and
  `TYPE_PROCEDURE_SUMMARIES` in `pyflow.ir.core`, backed by
  `pyflow.analysis.typeinfo.publication` (`TypeFactBridge` and
  `publish_typeinfo_facts`).  Downstream analyses now consume published
  TypeInfo facts in a closed loop:
  - Constraint-based CallGraph (`AnalysisOptions.use_typeinfo_facts=True`) uses
    lazy TypeInfo fallbacks for `TypeAlias` / `TYPE_CHECKING` annotations,
    opaque factory returns, and annotated class attributes, and resolves
    post-import module-level `AnnAssign` bindings.
  - IFDS (`load_analysis_session`, `CFGSupergraphAdapter`, and
    `InterproceduralNullnessProblem`) publishes TypeInfo facts into `IRCatalog`
    to qualify typed receivers and chained factory calls and detect nullable
    `Optional[T]` external returns.
  - Flow-sensitive Alias (`HeapAnalysis` / `PointsToGraph`) projects published
    `inferred_types` metadata onto `PointsToEntry` (`inferred_types_for(...)`)
    and weakly attaches known local classes to typed opaque call returns while
    preserving conservative parameter may-alias soundness.
- Refactored `pyflow.analysis.typeinfo.core.typesystem` into cohesive
  `types.py`, `descriptors.py`, `visitors.py`, `signatures.py`, and
  `typesystem.py` modules (with variance-aware generic subtyping, canonical
  `make_union` / `normalize_generic_args`, consistent `ClassDescriptor.refresh`,
  and `Annotated`/`Final`/`ClassVar`/`Literal` conversion) and decomposed
  `pyflow.analysis.typeinfo.query.service` into `_helpers.py`, `_stubs.py`,
  `_source.py`, `_lookup.py`, and `service.py` while keeping all existing
  imports and APIs compatible.
- Synchronized CallGraph architecture and usage documentation
  (`constraint_based/DESIGN_NOTE.md`, `callgraph/README.md`, and
  `docs/source/analysis/callgraph.rst`) with the 9-mixin constraint-based
  architecture, semi-naive presolver, budgets, publication bridge, and TypeInfo
  enrichment.

- Added a standalone `pyflow typeinfo` command.  It runs `TypeInfoService`
  directly with `--mode signatures` (default), `types`, `summary`, and
  `diagnostics`, plus symbol lookup, expression lookup by 1-based line /
  0-based column, and complete JSON output.  It does not
  start LSP or MCP and does not add a separate type-checking command.

- `pyflow capabilities` now audits every function and method scope in the
  entry module by default, so uncalled library functions and framework
  handlers are reported.  `--reachable-only` restores call-graph reachability.
  `-r` defaults to `--import-depth 0`, and package-directory targets use their
  parent as the import root.
- Capability models now cover additional stdlib and ecosystem file APIs,
  including `os.chdir`/`link`/`symlink`/`utime`, `os.fdopen`, path link and
  metadata methods, `PIL.Image.open`, `pandas.read_*`, `numpy.load`,
  `aiofiles.open`, `openpyxl.load_workbook`, `boto3.client`, and
  `yaml.load_all`.
- `pyflow supply-chain audit --reachability-source` separates application code
  from an installed package tree during vulnerability reachability annotation.

- Type inference now ships and uses mypy's bundled typeshed snapshot under
  `pyflow/stubs/typeshed` by default.  Stdlib functions, classes, attributes,
  and overloads that PyFlow previously left unknown (`hashlib`, `base64`,
  `struct`, `sqlite3`, `urllib.parse`, `random`, `csv`, `os.read`, ...) now
  resolve from stubs in `TypeInfoService`, `StaticTypeInferenceEngine`, and
  `ProjectTypeInferenceEngine`.  The stub parser handles version-gated
  declarations, `TypeVar`/`ParamSpec`, type and value aliases, `__all__`,
  overloads, `Self`, and generic stub classes.  A small receiver-aware
  call/member layer overrides typeshed only where declarations cannot express
  the result (`Counter.copy()`, `TaskGroup.create_task()`, `Queue[int].get()`,
  `Path.open()`, `os.environ`).  The legacy `pyflow/stubs/std` generators were
  removed; executable intrinsic semantics live in
  `pyflow.frontend.runtime.intrinsics`.
- `pyflow stubgen` wraps mypy's stub generator as an optional CLI tool
  (install with `pyflow-analysis[stubs]`) so projects can generate `.pyi`
  files for third-party dependencies before type inference.
- Type inference now solves constrained type variables and binds type
  variables through structural protocols such as
  `_typeshed.SupportsLenAndGetItem`, fixing `random.choice([1, 2]) -> int`,
  `random.choices(...) -> list[int]`, and similar generic stdlib calls.
- Parsed stubs are cached in SQLite keyed by path, mtime, size, target Python
  version, and parser format, avoiding repeated typeshed parsing across runs.
- TypedDict reads, writes, deletions, and constructor calls now validate
  literal keys and required keys; NamedTuple constructors reject extra
  positional and unknown keyword arguments.
- Match statements subtract previously matched alternatives, so
  `case None` followed by a wildcard no longer reports the exhausted `None`
  alternative, and `case int()` followed by a capture binds the remaining
  branch type.

- `pyflow stubtest` wraps mypy's stub/runtime comparison as an optional CLI
  tool, complementing `pyflow stubgen`.
- Dataclass, attrs, pydantic-style, and msgspec ``Struct`` constructor
  semantics now include field defaults, ``init=False`` fields, ``kw_only``
  fields, missing/extra arguments, and field type checks.
- Literal equality guards narrow to the concrete value, and printf-style
  format strings report conversion/arity mismatches through
  ``format-string-mismatch`` diagnostics.
- Overload selection accepts generic expected parameter types instead of
  rejecting them before substitution, reducing false overload mismatches.

- Type inference models `NewType` as a distinct nominal type instead of an
  alias of the wrapped class, so `UserId(1)` keeps the `UserId` identity while
  still flowing to `int`, and annotated assignments report the mismatch mypy
  reports.
- `tools/typeinfo_mypy_diff.py --diagnostics` compares PyFlow diagnostics with
  mypy errors per module (C3 false positives, C4 false negatives).

- Installed PEP 561 packages (`py.typed`) are now a type source, following
  mypy's module finder: `click`, `jinja2`, and `pydantic` re-exports resolve,
  while packages without `py.typed` behave like `Any`.  Annotations inside
  `if TYPE_CHECKING:` blocks are collected, so lazy public APIs such as
  `pydantic.BaseModel` are visible.
- Type inference reports `index` for an invalid subscript type
  (`list[int]["x"]`, `dict[str, int][1]`) and `name-defined` for an
  unresolvable bare annotation name.
- `union-attr`/`attr-defined` checks run after the inference fixed point by
  default (`InferenceOptions.check_member_access`).  Only declared receivers
  (`self`, annotated parameters, `x: T`) are checked, so inferred over-specific
  types do not produce false positives; the differential harness can disable
  them with `--no-member-checks`.
- Stub type variables keep their constraints and bounds, generic base classes
  contribute their type parameters, and `@overload` declarations from typed
  source packages are collected.

- Type inference reports `list-item`/`dict-item` when a value is assigned into
  an annotated list/dict through a subscript (`values[0] = "x"`), matching
  mypy.  Inferred containers keep the widening behaviour.
- `union-attr`/`attr-defined` also cover annotated `self.attr` receivers,
  chains rooted at declared variables (`tags.classifier_tags.multi_label`), and
  values whose type comes from a callee's declared return annotation
  (`tags = get_tags()`, `get_tags(x).classifier_tags.multi_class`).
- `InferenceOptions.disabled_diagnostics` and `diagnostic_severity` implement
  mypy's `--disable-error-code` and severity overrides; `TypeInfoService`
  forwards them to the inference engine.

- Type inference reports `override` for incompatible same-module method
  overrides (parameter arity and contravariance, return covariance), matching
  mypy's `override` code.  Only declared signatures are compared: inferred
  parameter/return types are not an override contract.
- Indexing an empty container literal (`{}["key"]`, `list[Never]`) no longer
  reports `index`; unknown element types stay gradual.

- Type inference reads repository configuration from `[tool.pyflow.typeinfo]`
  in `pyproject.toml` (or `[typeinfo]` in `pyflow.toml`): strictness, member
  and override checks, `disabled_diagnostics`, `diagnostic_severity`, and the
  iteration/union limits.  Explicit `InferenceOptions` still win over the file.

- Inference diagnostic codes are declared in a registry
  (`pyflow.analysis.typeinfo.DIAGNOSTICS`) with category, description and
  default severity; an invariant test keeps every emitted code registered.
- Call-model providers can be registered process-wide with
  `register_call_model_provider`, so libraries and applications extend
  inference without threading providers through every engine constructor.

- `union-attr`/`attr-defined` also treat elements read from a declared
  container as declared receivers (`item = items[0]; item.missing`).

- `attr-defined` treats a declared member as present even when its inferred
  value is unresolved (unannotated properties, attributes assigned from
  untyped calls), and functional `namedtuple` bases expose their fields.

- New `assignment` diagnostic for scalar rebindings in the same statement
  block (`x = 1; x = "text"`), mirroring mypy's first-assignment inference.
  Generic containers, `None`, and gradual values are skipped so the check does
  not report on PyFlow's joined or over-specific inferred types.

- Callable overload sets survive environment joins.  Branch merges used to
  rebuild the callable without its `overloads`, so an overloaded call such as
  `urlparse(uri)` fell back to the union of every overload's return type
  (`ParseResult | ParseResultBytes`) and produced false
  `annotation-mismatch` errors.

- `Self` in a method inherited from another module binds to the receiver's
  class when the call is resolved cross-module (`value.copy()` on a `Sub`
  returns `Sub`, not the defining `Base`), removing false
  `annotation-mismatch` reports.

- Empty dict literals keep the empty structural shape, so an early `return {}`
  no longer discards the TypedDict shape of later returns.
- TypedDict structural checks apply when the annotation is a union such as
  `None | FileInfo`, not only to a bare TypedDict type.

- Joining a shaped dict with a non-mapping alternative keeps the mapping
  shape, and union annotations such as `None | FileInfo` accept a joined
  `None | dict` return structurally.

- The `index` check stays gradual for containers whose type arguments are
  `Any`/`Never` (`list[Any]` from untyped code), matching mypy.

- `union-attr`/`attr-defined` treat a union containing `Any` (`Any | None`) as
  gradual, matching mypy; the gradual member absorbs the check.

- Module ASTs are parsed once per process (keyed by source and filename);
  fixed-point iterations and repeated analyses of the same module reuse the
  tree.  Inference never mutates the AST.

- `ProjectInferenceCache` reuses per-module inference results across runs,
  keyed by a Merkle fingerprint of each module source plus its transitive
  imports (import cycles are condensed).  A warm `rich.console` run drops from
  11.9 s to 4.1 s with 69/69 modules served from the cache.

- Calls to functions without a return annotation are gradual at the call site
  (mypy returns `Any` there), and annotation checks skip inferred values that
  still have unknown alternatives.  sklearn sample: matched mypy errors 9 ->
  13, missed 9 -> 5.

- Calls to unannotated external functions now yield `Any` at the call site
  (not only an "unknown" version of the inferred type), so attribute
  projections keep mypy's gradual behaviour.  yt-dlp sample: `bytes|None`
  false positives removed.

- `types.ModuleType` resolves to the runtime `module` class, so stub-derived
  annotations compare with objects read from `sys.modules` (no more false
  `ModuleType` mismatches when passing a module object around).

- The `assignment` checker walks each function's statements in source order
  (including branches), matching mypy's first-assignment rule for scalar
  rebindings.

- New opt-in `untyped-decorator` check
  (`InferenceOptions.check_untyped_decorators`, also configurable in
  `[tool.pyflow.typeinfo]`).  It is off by default: PyFlow cannot always see
  that an external decorator is typed, and the naive test produced false
  positives on real projects (sklearn).

- `name-defined` only reports names that are not bound anywhere in the module
  (TYPE_CHECKING imports, type variables and `P.args`/`P.kwargs` no longer
  produce false positives).
- `index` stays gradual when the container's element/key type contains `Any`
  anywhere (`list[dict[Any, Any]]`).
- New `tools/typeinfo_corpus_eval.py` runs the differential diagnostics
  harness over a whole corpus in parallel and merges the results.

- A member missing from one member of a union is reported as `union-attr`
  naming that member (`Item "str" of "pathlib.Path | str" has no attribute
  "name"`), matching mypy instead of an `attr-defined` on an arbitrary
  instance from the union.

- A branch whose narrowed environment contains a `Never` variable is no
  longer treated as entirely dead: the variable is dropped and the block is
  analysed.  Previously a single uninhabited variable erased every following
  statement, losing attribute evidence (Django's `Func.__init__` never
  recorded `self.extra`).

### Changed

- Annotations that refer to an unavailable third-party dependency now degrade
  to `Any` and emit the warning `missing-external-type` instead of marking the
  whole module `partial`.  `unresolved-annotation` (which still affects
  completeness) is reserved for project or stdlib symbols that exist but could
  not be resolved.
- Type variables render by name (`T`) rather than `T: <bound>`, matching mypy
  and pyright output.

### Removed

- Removed the seven-instruction MIR subsystem (`pyflow.ir.mir`), the native
  MIR-based PyCG call-graph backend (`pyflow.analysis.callgraph.pycg_mir`),
  the `pyflow callgraph --algorithm pycg-mir` / `--mir-*` flags, and the
  `pyflow ir --dump-mir` / `--mir-*` flags. Relocated the shared package-root
  resolution helpers (`default_import_root` and `module_name_for_root`) into
  `pyflow.language.modules.project_resolution`.

### Fixed

- IFDS taint analysis now resolves receivers returned by simple local factory
  wrappers, including database connections, and preserves receiver types after
  attribute assignments such as `conn.row_factory = ...`. This restores SQL
  injection findings for aliased cursors such as `c.execute(query)`.
- `pyflow optimize --analysis lifetime` now prepares the standard pipeline
  first, so lifetime analysis receives the CPA context facts it consumes
  instead of failing with `analysis.contexts: missing analysis.contexts`.
  `--dump` also refreshes lifetime facts when an earlier
  `--analysis cpa`/`--analysis ipa` run left them missing, so the report is
  written instead of skipped with a warning. `pyflow optimize --analysis shape`
  no longer claims that shape analysis ran: it reports that shape analysis is
  not part of the standard pipeline.
- Type inference now respects gradual and container semantics in several
  corpus-wide failure modes: `typing.Dict`/`typing.List` member lookup uses the
  typeshed signature instead of leaking `_T`, indexing a declared `list[T]`
  returns `T` rather than `T | list[T]`, writes to `dict[str, Any]` stay
  gradual, and starred tuple unpacking keeps exact literals while widening
  unknown iterables to `tuple[T, ...]`.
- Calls through a union receiver now dispatch each member with that member as
  `self`, and explicit calls such as `Base.method(self, ...)` no longer insert
  a second implicit receiver.  This removes the large `attr-defined` /
  `call-arity-mismatch` false-positive clusters in Ultralytics and Django.
- Member checks no longer treat `self.unannotated_attr.member` as a declared
  chain, so optional `None` sentinels that subclasses replace with mappings
  no longer produce `union-attr`. Overrides may add optional parameters, enum
  `_name_`/`_value_` resolve as members, and slices stored in variables are
  valid sequence indices.
- The mypy differential harness now canonicalizes nested unions, callable
  default markers, TypeVar ids, class constructors, and unsupported reveal
  forms, so reported mismatches reflect real type differences rather than
  spelling differences.

- `pyflow alias --engine kcfa` now defaults `--import-depth` to 1 instead of
  unlimited, so analyses of large projects no longer hang on the full import
  graph; `--import-depth -1` explicitly requests unlimited depth.
- k-CFA no longer crashes when instantiating a class object whose body was
  never lowered (`class_body_unavailable` is reported instead).
- Starred unpacking in list, tuple, and set displays is preserved: `[*a, b]`
  used to lower to `BuildList([a, b])`, which made the iterable itself an
  element and lost the spread.  Displays with a spread now lower to the
  `interpreter_build_list` / `interpreter_build_tuple` /
  `interpreter_build_set` tagged-item helpers, matching the protocol already
  used for `{**mapping}` displays.
- SSA construction resolves phi arguments that reference the placeholder of
  a merge whose phi was dropped, so `--dump-ssa` no longer fails with
  "phi argument has no SSA value" (for example on
  `tests/test_xpu.py` in pytorch).
- `verify_ssa` treats `AnnAssign.target` as a definition, so two
  structurally identical annotated assignments no longer make it report
  "definition ... does not dominate its use" for unrelated blocks in
  module bodies.
- k-CFA now resolves `super().__new__(cls)` and metaclass `type.__new__`
  delegation, so `abc.ABC` subclasses, singleton `__new__` patterns, and
  metaclasses with a custom `__new__` publish their classes and instances
  instead of silently disappearing.  `*args/**kwargs` forwarding preserves
  keyword values, `obj.__dict__`/`vars(obj)` are live attribute views,
  `sum(list_of_lists, [])` keeps its elements, builtin container subclasses
  keep their constructor contents, and `exec(code, ns)` is reported
  incomplete.  Native access paths are collapsed to a short prefix, so a
  12-line native-branch program no longer takes minutes, and `pyflow alias`
  exposes `--max-iterations`/`--max-points-to-size`.
- Type inference now preserves mutable alias invariance inside fresh container
  literals and comprehensions, while still contextually typing nested literals.
- k-CFA now handles starred class bases (`class C(*bases)`), `yield from`,
  advanced dataclass fields (`InitVar`, `field(init=False)`, `__post_init__`,
  `asdict`/`astuple`), `a.__class__`/`type(a)`, and `typing.NewType`; boolean
  and integer constants no longer collide in the constant pool, and unresolved
  native call chains are bounded while preserving capability access paths.
  `functools.singledispatch` registered implementations now contribute return
  values instead of silently falling back to the base function alone.
- Type inference no longer crashes on `pathlib.Path.walk()`, keeps property
  setters from replacing the getter's member type, and models file-object
  iteration, `io.open`, text/binary `tempfile` modes, and `io.IOBase.read`
  without narrowing it to text.  Positional `match` patterns honor
  `__match_args__`, abstract/stub method bodies no longer infer `None`, and
  nested typing aliases such as `dict[str, Union[int, str]]` no longer emit
  spurious unsupported-expression diagnostics.
- k-CFA pointer analysis no longer diverges on same-name imports
  (`from datetime import datetime`), grows unbounded native access paths, or
  loses positional-only/default argument flow.  It now models dataclass and
  NamedTuple fields, enum members, property getters, starred/sliced/mutated
  containers, in-place operators, star imports, `typing.cast`, `copy.*`,
  `itertools.chain`, and `globals()`/`locals()` more precisely.  Constant
  container indices remain precise for literals, and `pyflow alias --engine
  kcfa` now resolves project imports with `--project-root` / `--import-depth`.
- Capability analysis no longer treats `pathlib.Path` values as resource
  handles, no longer reports method-chain aliases such as
  `sys.argv.__getitem__.<return>` as environment reads, and no longer reports
  return-only calls (`copy.copy`, `typing.cast`) as unanalysed escape
  boundaries.  Handle methods returned by `Path.open()` and
  `tempfile.NamedTemporaryFile()` are now reported.
- Single-file capability audits retry with project imports when the fast
  entry-only pass finds nothing but the file imports project-local modules;
  findings are scoped to the requested file unless ``--include-imports`` is
  passed.  This avoids both empty reports for local clients and dependency
  finding floods in small files.
- Capability registry path matching and solver statistics are cached.  Large
  heaps previously rescanned every registry pattern for the same object path
  and recomputed full points-to statistics several times per report.
- Class-heavy modules no longer spend most of their time dumping complete AST
  bodies for every synthesized solver identity; stable tokens use source spans
  when available.  Incomplete-variable reasons are also deduplicated with a
  set, avoiding quadratic list scans in native-call-heavy analyses.
- Runtime auditing no longer classifies importlib's own source/pyc reads,
  compilation, or bytecode unmarshalling as user `file.read`, `code.execute`,
  or `deserialization.unsafe` operations; only user code executed during an
  import is attributed to the importer.  `capability-run` disables bytecode
  cache writes for the guarded run.
- Runtime allow-lists treat static `network.io` as covering the underlying
  `network.socket`/`network.dns` audit events, so policies derived from static
  findings can permit HTTP requests without separately allowing socket events.
- Runtime auditing now records and enforces every capability required by an
  operation; `r+`/`w+` and `os.O_RDWR` require both `file.read` and
  `file.write`, rather than being recorded as write-only.
- Environment item access no longer emits duplicate read and call findings for
  `os.environ.__getitem__`/`__setitem__`.
- Path-method findings now canonicalize synthetic `pathlib.Path.<return>`
  access paths, matching direct `pathlib.Path.exists`/`read_text` findings.
- Single-file fast paths now cover any absolute-import module with no
  registry capability call and no capability-module import, not only
  re-export-only files; relative imports remain fully analyzed.
- Re-export-only modules with no calls and no capability-module imports skip
  the full local import graph, avoiding multi-second scans for package
  `__init__` files.
- Single-file audits of large modules with no registry-relevant calls use an
  entry-only, reachable-only fast path instead of resolving the entire local
  package graph; explicit `--include-imports` retains the deeper scan.
- Uncalled-scope auditing matches registry names exactly (or by explicit
  wildcard prefix) instead of seeding every function containing a name such as
  `get_start`, and generic method names (`items`, `get`, `read`, ...) require
  a full registry-path match.  This stops ordinary `dict.items()` calls from
  triggering expensive scope audits in ML modules.
- Native helper chains such as `im = im.convert(...)` now collapse repeated
  `method.<return>` cycles instead of growing an unbounded access path and
  exhausting the solver budget.  This restores findings for files that
  previously spent the whole budget without producing a result.
- Network response-data filtering now keys off response extraction methods
  rather than the number of native-return hops, so chained client methods such
  as `client.with_options().get()` keep their `network.io` finding.
- Capability findings no longer split one async context-manager request into
  `$await_result`/`__aenter__`/wildcard aliases, and response parsing
  (`post(...).json()`, `resp["token"]`, chained `.json().get()`) or derived
  environment strings (`os.environ.get(...).split(...)`) are no longer
  reported as fresh capability transfers.  Uncalled functions with annotated `Path` parameters now resolve
  path methods.
- Capability source reading honors UTF-8 BOM and PEP 263 coding cookies, and a
  `RecursionError` on deeply nested expressions is reported as an unsupported
  entry instead of crashing the CLI.  Recursive diagnostics are deduplicated.
- Typeinfo fixed-point iteration now guards `*args` and `**kwargs` against
  recursive container re-wrapping on unresolved annotations, propagates walrus
  `:=` bindings across non-first `BoolOp` operands and comprehensions, invalidates
  stale `is_subtype` LRU caches across fixed-point iterations and member assignments,
  treats `.pyi` declarations and docstring-only functions as stubs rather than
  implicit `None` returns, resolves re-exported package classes without synthesizing
  incompatible nominal types, accepts `TupleType` in `list[tuple]` container checks,
  chains generic type parameter substitutions for inherited methods and constructors,
  resolves TypedDict subscripts with literal key variables, indexes expressions
  inside f-strings, fixes subtype distance for virtual ABCs, checks
  `issubclass(observed, Callable)` in `validate_observed_types`, honors
  `# type: ignore` across all type-checking diagnostics, resolves common standard
  library namespaces (`argparse`, `decimal`, `enum`, `urllib.parse`, `ssl`, `socket`,
  `hashlib`, etc.) in type annotations, enables covariant tuple subtyping in generic
  containers, enables the numeric tower on `TypeInfoService`, and
  validates nested `TypedDict` literal shapes against inner `TypedDict` annotations,
  suppresses `unmodeled-context-manager` diagnostics when no `as` target variable is
  bound, recognizes Click CLI entrypoint functions invoked without arguments,
  inspects routine and method descriptor members on builtin class descriptors,
  permits empty dictionary literals in union yields to satisfy optional Mapping
  annotations, admits empty dictionary literals for mapping protocols,
  and tracks local variables initialized from fresh collections across returns
  while preserving the invariance of parameter aliases.
- Typeinfo now preserves `Any` through operators, keeps unresolved external
  annotation alternatives instead of replacing them with parameter defaults,
  treats `AnyStr` as a constrained type variable, and models `Literal` values
  through display, container checks, `TypedDict` fields, and overload
  selection.  This removes several false `annotation-mismatch` diagnostics on
  Flask, Rich, and FastAPI-style code.
- Typeinfo builtin and container models now handle `dict.copy()`, `dict(mapping)`,
  `list.sort()`/`reverse()`, `frozenset` methods, `max`/`min(default=)`,
  `sum(start=)`, `round(ndigits=)`, `dict.fromkeys(value=)`, negative powers,
  complex `abs`, and `pathlib.Path` division/home/cwd without losing types or
  truncating following statements.
- Typeinfo query results now record assignment/parameter targets, prefer the
  identifier at the start of attribute/operator expressions, honor `type:
  ignore` on return statements, and accept character columns for `pyflow query
  --get-type`.  `--include-diagnostics` is filtered to the queried module.
- Project-level type inference now reads files using PEP 263 encodings and
  isolates per-module failures such as `RecursionError` instead of aborting the
  whole project.
- Typeinfo stub loading now follows the standard typeshed third-party layout,
  resolves stub re-exports and star imports, and substitutes type arguments for
  generic stub methods.  Walrus, match-pattern, starred-unpacking, and nested
  class bindings are also narrowed or registered correctly.
- Additional typeinfo regressions found across Home Assistant, Scrapy, yt-dlp,
  scikit-learn, and other corpus projects are fixed: key-specific TypedDict
  methods and copies, dataclass `KW_ONLY`/`InitVar` pseudo-fields, NamedTuple
  helper members, enum subscription and literal overloads, `ParamSpec`
  forwarding, method-call argument locations for `type: ignore`, and loop
  `break`/`continue` environments.  Common stdlib models now cover datetime,
  regex, pathlib, os.path, itertools, functools.partial, queue,
  concurrent.futures, asyncio, contextlib, subprocess, shutil, logging,
  tempfile, contextvars, threading, and abstract containers.

- Deeply nested expressions no longer exhaust the Python stack while generating
  IR: the scope/name collectors, source-span scan, nested-code discovery,
  yield probe, comprehension capture probe, semantic-fact builders, catalog
  indexing, CFG fingerprint, flow analysis, and SSA scans now use explicit
  worklists, and binary/unary/attribute/subscript/call chains are lowered
  iteratively.  A 6,400-term `a + b + ...` expression now builds a CFG
  (previously ~450); SSA renaming is still bounded by the generic AST rebuild.
- Walrus bindings inside comprehensions and generator expressions now bind in
  the containing function (PEP 572): the comprehension writes a closure cell and
  the enclosing statement refreshes its local from it, so a later read no longer
  observes an undefined value.  The class-pollution analysis follows the same
  cell, keeping its comprehension getter summary intact.
- Whole-program IR dumps (`pyflow ir --dump-* '*' --dump-output DIR`) no longer
  overwrite artifacts when distinct procedures share a function name (for
  example `__getattr__` in several modules); colliding labels get a stable
  numeric suffix.
- SSA construction now records walrus targets embedded in `switch` conditions,
  `for` iterables, and type-switch cases, so a definition can no longer leak
  past the join where it should have a phi (for example `if (x := g()): break`
  inside a loop).  `verify_ssa` also recognizes expression-level definitions,
  including the synthetic walrus introduced by chained comparisons, so
  `pyflow ir --dump-ssa` no longer rejects valid functions.
- Per-function CFG/SSA work is now scoped to the procedure being rewritten:
  catalog semantics, symbol/value indexes, block/edge indexes, and catalog
  verification are no longer recomputed over the whole program.  Dumping SSA
  for 100 trivial functions dropped from ~20 s to ~0.5 s and now scales
  linearly.  The CFG/SSA dumper also stops deep-copying the program catalog
  through nested `Code.ir_catalog` references.
- Augmented assignment evaluates its receiver and subscript once: `f().attr += 1`
  and `a[i()] += 1` no longer duplicate the call in the read and write halves.
- The dataflow IR (and therefore the DDG) binds the names of local `def` and
  `class` statements, so a factory returning a nested class/function no longer
  models the result as undefined.
- Class bodies resolve names from enclosing-function cells (CPython
  `LOAD_CLASSDEREF`) instead of lowering them to global reads.
- `try`/`except*` lowers each clause independently, so every matching handler is
  reachable from one exception group instead of only the first match.
- CPG construction now materializes non-leaf AST nodes and connects the full
  source parent/child relation, so `ast_children()` is usable for expressions
  instead of being limited to the few AST nodes that happened to have PDGs.
- Nested functions, lambdas, comprehensions, and lambdas/comprehensions in
  default arguments are now registered as IR code objects, so `pyflow ir` and
  CPG construction no longer silently omit nested code.
- DDG memory dependences now include attribute, subscript, and closure-cell
  reads/writes nested inside compound expressions (for example `y = obj.attr + 1`),
  reflect lowered `getattr`/`setattr`/`getitem`/`setitem`/`delitem` intrinsics,
  and use a wildcard location for dynamic subscript keys.  Unhashable literal
  keys no longer abort semantic construction.
- Fixed cyclic AST alias resolution in DDG memory keys (`a = b.x` followed by
  `b = a.y`) that previously raised `RecursionError` on real projects such as
  Hugging Face Transformers.
- DDG stable IDs/JSON node identities are now unique when several value versions
  share one catalog symbol or AST operation.
- CPG call edges now resolve method calls and direct calls to comprehensions,
  and no longer map `self.method()` in one class to a same-named method of an
  unrelated class.  `callees()` also accepts a function name, mirroring
  `callers()`.
- Predicate/control slots are no longer projected as CPG data dependences, and
  predicate-only control operations are pruned from the DDG.
- Reconciled documentation across Sphinx sources, CLI references, and tutorials with actual CLI options, default parameters, query APIs, and output schemas.
- Fixed DDG memory dependencies for lowered IR: slot keys now identify storage
  locations rather than individual value versions, so field reads/writes produce
  RAW, WAR, and WAW edges instead of dropping WAR/WAW and mislabeling WAW as RAW.
- Prevented stores from emitting spurious RAW edges through their implicit
  pseudo-read, and made memory-dependence propagation sparse and near-linear on
  large modules (for example, Rich's `examples/table_movie.py` dropped from
  roughly 12s to about 1s).
- Constraint call-graph presolve no longer treats an async or generator call
  as executing the callee body's `return`, so values like a coroutine's return
  are not attributed to the caller before the coroutine is awaited.
- DDG alias indexing and def-use edge labels now reuse per-shared-local-name
  work, keeping construction linear when copy propagation merges many locals
  into one node.
- Fixed a DCE/DDG crash (`'NoneType' object has no attribute 'canonical'`) when
  `Split.optimize()` removed an output slot but left a dangling split definition.
- CPG `defs` and `uses` indexes now expose source variables only, omit internal
  dataflow labels and compiler temporaries, and do not return duplicate nodes.
- CPG construction now reports `cpg-pdg-data-dependence-fallback` when DDG-derived
  data dependences are unavailable and only semantic def/use edges are used.
- Resolved Graphviz DOT generation syntax errors in `pydot.py` by properly quoting attribute values and node identifiers containing colons and special characters.
- Modeled the PEP 572 walrus operator (`:=`, `ast.NamedExpr`) during DataflowGraph and DDG construction to ensure local targets are defined and def-use chains are preserved.
- Handled `ast.Delete` in CFG SSA so that variable deletion unbinds locals and introduces `None` (undefined) into downstream control-flow joins and Phi nodes.
- Preserved generator function bodies in Dataflow DCE by recognizing yield expressions as observable live roots.
- Optimized DDG memory dependency fixed-point analysis to skip read-only and single-write memory locations and seed worklists with accessing operations.
- Enriched CFG clang-style text and JSON exports with loop index, iterator, and condition details for `ForIter`, `TypeSwitch`, and `State` blocks.
- Fixed GIR emission for `For`/`AsyncFor` loops with attribute or subscript targets (such as `for opt.weights in weights:`) and unpacked comprehension tuple targets into declared local variables.
- Preserved default argument expressions in `MakeFunction` for lambdas during AST conversion so def-use analysis and dataflow solvers track default value references.
- Optimized CFG transformation transaction AST node collection (`_ast_nodes`) with O(1) set lookups to eliminate quadratic scaling on large functions.
- Resolved a `RecursionError` during DataflowGraph construction on deeply nested context manager and exception blocks by traversing `State` parent chains iteratively with path compression.

- Supply-chain scans now report empty inventories, follow explicitly targeted
  virtualenvs and symlinked manifests, resolve setup.py requirements across
  platform files with bounded reads, and model Poetry/uv/Pipfile metadata,
  scopes, extras, markers, and indexes.
- Installed-tree audits ignore optional bytecode caches, shared namespace
  packages, data files, and metadata dependencies instead of emitting thousands
  of false positives; editable/VCS installs and unlisted startup hooks are now
  reported.
- Supply-chain SBOM and policy output preserves direct URLs and multiple
  markers, avoids conflicting requirement pins and wheel self-dependencies,
  records environment/completeness metadata, emits valid SPDX license values,
  and uses stable finding fingerprints and redacted requirement details.
- Bind static-method calls without injecting a receiver, and bound recursive return
  structures so recursive collection analyses converge.
- Accept wider annotated collection element types for fresh list, set, and dict
  expressions while preserving invariant checking for existing mutable values.
- Propagate dictionary key shapes through calls and returns for structural
  TypedDict validation, and resolve PEP 484/613 aliases.
- Resolve common standard-library annotation types from `itertools`, `pathlib`,
  `datetime`, `re`, `uuid`, `types`, and `contextvars`.
- Bound automatic project type-inference discovery to project and workspace roots,
  avoiding recursive interpretation of standard-library and external packages.
- Model generic constructor specialization, Self, PEP 695 declarations, cast,
  NewType identity constructors, TypedDict fields, structural protocols, class
  constants, enums, NamedTuple sequences, and generator context managers.
- Validate annotated call arguments and preserve explicit return contracts,
  distinct numeric return alternatives, empty tuple annotations, and async
  iteration element types.
- Combine observed string prefixes and suffixes as regex alternatives and resolve
  built-in PyFlow string subtype annotations.

## [0.1.2] - 2026-10-08

### Added

- Seven-instruction MIR and native PyCG-style call graph analysis.

### Changed

- Reorganized checker infrastructure and analysis architecture.
- Improved frontend and call graph construction performance.
- Updated pass scheduling to rerun invalidated analyses before consumers and
  record execution order, cache hits, timings, and IR versions.
- Standardized Python source and test formatting with a pinned Black version.

## [0.1.0]

### Added

- Initial alpha release of PyFlow, a program analysis framework for Python.
- CFG, call graph, IFDS/dataflow, IPA, CPA, shape, and lifetime analysis
  infrastructure.
- Optimization pipeline with modular passes (simplify, method-call optimization,
  cloning, argument normalization, load/store elimination).
- Pattern-based and semantic security analysis.
- Supply-chain analysis (SBOM generation, distribution integrity auditing,
  dependency metadata extraction).
- CLI tools for optimization, call graph, IR dumps, security, supply-chain,
  and alias analysis.
- Comprehensive test suite with unit, integration, and API regression tests.
