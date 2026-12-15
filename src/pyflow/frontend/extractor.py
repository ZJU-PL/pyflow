"""Program extractor for static analysis.

This module provides functionality to extract program information
from Python source code for static analysis purposes.

The Extractor class processes Python source code and builds internal
representations suitable for static analysis, including function and
class extraction, AST processing, and object management.

NOTE: This extractor is intentionally source/AST-based (no bytecode decompilation).
    It is designed to be conservative and side-effect free.
"""

import ast
import gc
import os
import re
import traceback
from dataclasses import asdict, dataclass
from time import monotonic
from typing import Any, Dict, List, Optional, Set

from pyflow.application.program import Program
from pyflow.application.context import CompilerContext
from pyflow.language.python.program import Object
from pyflow.language.python.program import ImaginaryObject, AbstractObject
from pyflow.language.python import ast as pyflow_ast
from pyflow.frontend.source import read_python_source
from pyflow.language.source_compat import parse_python_source
from pyflow.language.modules.imports import (
    base_name_from_expr as _base_name_from_expr,
    build_module_source_map,
    discover_module_exports,
    infer_analysis_root as _infer_analysis_root,
    iter_import_nodes_in_scope as _iter_import_nodes_in_scope,
)

from .conversion.functions import FunctionExtractor
from .conversion.source import best_source_for_callable
from .resolution.cross_module import CrossModuleResolver
from .resolution.hierarchy import ClassHierarchy
from .runtime.intrinsics import IntrinsicManager
from .runtime.objects import ObjectManager

# Cap for the per-instance filename normalization cache.  A run touches at most
# one entry per distinct source path, so this only guards long-lived processes.
_MAX_NORMALIZED_FILENAMES = 8192


@dataclass(frozen=True)
class FileExtractionDiagnostic:
    """Structured details for one file that could not be extracted."""

    filename: str
    stage: str
    exception_type: str
    message: str
    line: Optional[int] = None
    column: Optional[int] = None
    traceback: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_diagnostic(self):
        """Convert to a unified :class:`pyflow.language.diagnostics.Diagnostic`."""
        from pyflow.language.diagnostics import Diagnostic

        return Diagnostic.from_extraction_diagnostic(self)


def _is_synthetic_entry_code(code: Any) -> bool:
    annotation = getattr(code, "annotation", None)
    origin = getattr(annotation, "origin", ()) or ()
    for item in origin:
        if isinstance(item, str) and item.startswith("synthetic_module("):
            return True
    return False


class Extractor:
    """Extracts program information from Python code for static analysis.

    The Extractor class is responsible for processing Python source code and
    building internal representations suitable for static analysis. It handles
    function and class extraction, AST processing, and object management.

    Attributes:
        compiler: CompilerContext for compilation state.
        verbose: Whether to output verbose information during extraction.
        source_code: Source code to process (string or dict of filename->source).
        functions: List of extracted functions.
        builtin: Count of builtin functions encountered.
        errors: Count of errors during extraction.
        failures: Count of failures during extraction.
        _source_files: Dictionary tracking source files for error reporting.
        desc: ProgramDescription object for program metadata.
        intrinsic_manager: Manager holding interpreter intrinsic models.
        function_extractor: Extractor for functions and classes.
        object_manager: Manager for object representations.
        class_hierarchy: ClassHierarchy for MRO and cross-module resolution.
        cross_module_resolver: CrossModuleResolver for resolving across modules.
        _module_imports: Cache of imports per module for base class resolution.
    """

    def __init__(
        self,
        compiler: CompilerContext,
        verbose: bool = True,
        source_code: str = None,
        analysis_root: Optional[str] = None,
        defer_semantics: bool = True,
        retain_source_syntax: bool = False,
    ):
        """Initialize the program extractor.

        Args:
            compiler: CompilerContext for compilation state.
            verbose: Whether to output verbose information during extraction.
            source_code: Source code to process. Can be a single string or
                        dict mapping filenames to source code.
            defer_semantics: Build IR semantics lazily on first access. Disable
                        only when eager semantics construction is required.
            retain_source_syntax: Retain full CPython AST nodes for GIR emission.
                        Compact source spans remain available when disabled.
        """
        self.compiler = compiler
        self.verbose = verbose
        self.defer_semantics = defer_semantics
        self.retain_source_syntax = retain_source_syntax
        self.source_code = source_code  # Can be a single string or dict of {filename: source}
        self.analysis_root = os.path.realpath(analysis_root) if analysis_root else None
        if self.analysis_root is None and isinstance(source_code, dict):
            self.analysis_root = _infer_analysis_root(list(source_code.keys()))
        self.functions = []
        self.builtin = 0
        self.errors = 0
        self.failures = 0
        self.diagnostics: List[FileExtractionDiagnostic] = []
        self._source_files = {}  # Track source files for better error reporting
        self._module_imports: Dict[str, Dict[str, str]] = {}  # module -> {name -> qualified}
        self._current_file_path: Optional[str] = None  # Current file being processed
        self._batch_extraction = False  # Batch mode defers per-file IR indexing
        self._code_by_source: Dict[tuple[str, str, int], pyflow_ast.Code] = {}
        self._normalized_filename_cache: Dict[str, str] = {}
        self._module_source_map_cache: Optional[Dict[str, str]] = None
        self._module_source_map_cache_source: object = None
        self._star_exports_cache: Dict[str, List[str]] = {}
        self._unresolved_base_classes: Set[str] = set()

        # Initialize desc attribute (program description)
        from pyflow.language.python.program import ProgramDescription

        self.desc = ProgramDescription()

        # Initialize component managers
        self.intrinsic_manager = IntrinsicManager(compiler)
        self.function_extractor = FunctionExtractor(
            verbose, retain_source_syntax=retain_source_syntax
        )
        self.object_manager = ObjectManager(
            verbose, self.function_extractor, self.intrinsic_manager
        )

        # Initialize class hierarchy for cross-module analysis
        self.class_hierarchy = ClassHierarchy(verbose=verbose)
        self.cross_module_resolver = CrossModuleResolver(self.class_hierarchy, verbose=verbose)

    def _record_file_diagnostic(
        self, filename: str, stage: str, error: BaseException
    ) -> FileExtractionDiagnostic:
        diagnostic = FileExtractionDiagnostic(
            filename=filename,
            stage=stage,
            exception_type=type(error).__name__,
            message=str(error),
            line=getattr(error, "lineno", None),
            column=getattr(error, "offset", None),
            traceback="".join(traceback.format_exception(type(error), error, error.__traceback__)),
        )
        self.diagnostics.append(diagnostic)
        return diagnostic

    def get_diagnostics(self) -> List[FileExtractionDiagnostic]:
        """Return a snapshot of file-level extraction failures."""
        return list(self.diagnostics)

    def extract_from_source(
        self, source: str, filename: str = "<string>", *, reset_telemetry: bool = True
    ) -> Program:
        """Extract program information from Python source code.

        Args:
            source: Python source code as a string.
            filename: Name of the source file (for error reporting).

        Returns:
            Program: Program object containing extracted information.
        """
        diagnostic_start = len(self.diagnostics)
        try:
            if reset_telemetry:
                self.function_extractor.ast_converter.reset_telemetry()
            self._current_file_path = filename  # Store for relative import resolution
            tree = parse_python_source(source, filename)
            program = self._extract_from_ast(tree, filename)
        except SyntaxError as e:
            if self.verbose:
                print(f"Syntax error in {filename}: {e}")
            self.errors += 1
            self._record_file_diagnostic(filename, "parse", e)
            program = Program()
        finally:
            self.function_extractor.ast_converter.clear_scope_caches()
        program.frontend_diagnostics = tuple(self.diagnostics[diagnostic_start:])
        return program

    def extract_from_file(self, filename: str) -> Program:
        """Extract program information from a Python file.

        Args:
            filename: Path to the Python file to process.

        Returns:
            Program: Program object containing extracted information.
        """
        diagnostic_start = len(self.diagnostics)
        try:
            source = read_python_source(filename)
        except FileNotFoundError as e:
            if self.verbose:
                print(f"File not found: {filename}")
            self.errors += 1
            self._record_file_diagnostic(filename, "read", e)
            program = Program()
        except Exception as e:
            if self.verbose:
                print(f"Error reading {filename}: {e}")
            self.errors += 1
            self._record_file_diagnostic(filename, "read", e)
            program = Program()
        else:
            return self.extract_from_source(source, filename)
        program.frontend_diagnostics = tuple(self.diagnostics[diagnostic_start:])
        return program

    def extract_from_multiple_files(
        self, source_files: dict, *, deadline: float | None = None
    ) -> Program:
        """Extract program information from multiple Python files.

        When *deadline* is provided, stop between files once the monotonic
        deadline is reached.  A single file remains atomic, but large directory
        scans no longer ignore an expired construction budget for the rest of
        the batch.
        """
        combined_program = Program()
        diagnostic_start = len(self.diagnostics)
        self._source_files = source_files
        self.function_extractor.ast_converter.reset_telemetry()

        # Per-file IR indexing and semantics are throwaway here: the per-file
        # programs are merged and re-indexed as a whole by the caller, so
        # deferring them avoids re-walking every procedure once per file.
        previous_batch = self._batch_extraction
        self._batch_extraction = True
        previous_gc_threshold = None
        if len(source_files) > 32 and gc.isenabled():
            # Batch extraction accumulates millions of long-lived IR nodes; raising
            # GC thresholds avoids O(N^2) Gen-2 rescans while keeping Gen-0/1 active
            # so temporary ASTs are reclaimed without a post-batch GC pause.
            previous_gc_threshold = gc.get_threshold()
            gc.set_threshold(
                max(previous_gc_threshold[0], 5000),
                max(previous_gc_threshold[1], 20),
                max(previous_gc_threshold[2], 50),
            )
        try:
            for filename, source in source_files.items():
                if deadline is not None and monotonic() >= deadline:
                    break
                if self.verbose:
                    print(f"Processing file: {filename}")

                try:
                    file_program = self.extract_from_source(source, filename, reset_telemetry=False)
                    # Add extracted functions to combined program
                    if getattr(file_program, "ir", None) is not None:
                        combined_program.ir.import_source_metadata_from(file_program.ir)
                    if hasattr(file_program, "liveCode") and file_program.liveCode:
                        if (
                            not hasattr(combined_program, "liveCode")
                            or combined_program.liveCode is None
                        ):
                            combined_program.liveCode = set()
                        combined_program.liveCode.update(file_program.liveCode)
                except Exception as e:
                    if self.verbose:
                        print(f"Error processing {filename}: {e}")
                    self.errors += 1
                    self._record_file_diagnostic(filename, "extract", e)
        finally:
            self._batch_extraction = previous_batch
            if previous_gc_threshold is not None:
                gc.set_threshold(*previous_gc_threshold)

        self._retry_unresolved_bases()

        combined_program.frontend_telemetry = self.function_extractor.ast_converter.get_telemetry()
        combined_program.frontend_diagnostics = tuple(self.diagnostics[diagnostic_start:])
        combined_program.class_hierarchy = self.class_hierarchy
        combined_program.cross_module_resolver = self.cross_module_resolver
        return combined_program

    def _extract_from_ast(self, tree: ast.AST, filename: str) -> Program:
        """Extract program information from an AST."""
        program = Program()

        if self.verbose:
            print(f"DEBUG: Extracting from AST for {filename}")

        module_name = self._get_module_name(filename)
        self._current_file_path = filename  # Store for relative import resolution

        from pyflow.frontend.source_metadata import extract_module_source_metadata

        is_package = bool(
            filename and os.path.basename(filename) in ("__init__.py", "__init__.pyi")
        )
        program.ir.register_source_metadata(
            extract_module_source_metadata(
                tree,
                filename=filename,
                module_name=module_name,
                is_package=is_package,
            )
        )

        self._extract_imports(tree, module_name, filename=filename)
        _module_code, definitions = self.function_extractor.extract_module_body(
            getattr(tree, "body", []) or [],
            program,
            module_name=module_name,
            filename=filename,
        )
        for code, qualname, lineno in definitions:
            self._register_extracted_code(code, filename, qualname, lineno)

        class_definitions = []
        for node in getattr(tree, "body", []) or []:
            if isinstance(node, ast.ClassDef):
                class_definitions.append(node)

        # Register classes in hierarchy first (needed for base class resolution)
        for node in class_definitions:
            self._register_class_in_hierarchy(node, module_name)

        # Register module with cross-module resolver (classes are already registered above)
        if self.cross_module_resolver:
            self.cross_module_resolver.register_module(
                module_name=module_name,
                classes=self.class_hierarchy.get_classes_for_module(module_name),
                imports=self._module_imports.get(module_name, {}),
                register_in_hierarchy=False,
            )

        program.class_hierarchy = self.class_hierarchy
        program.cross_module_resolver = self.cross_module_resolver
        program.frontend_telemetry = self.function_extractor.ast_converter.get_telemetry()

        from pyflow.ir.core import index_program

        if not self._batch_extraction:
            index_program(program, module=module_name, filename=filename)
        if not self.defer_semantics and not self._batch_extraction:
            from pyflow.ir.core import build_program_semantics

            build_program_semantics(program)

        if self.verbose:
            print(f"DEBUG: Extraction complete, liveCode has {len(program.liveCode)} functions")
            print(f"DEBUG: Class hierarchy has {len(self.class_hierarchy.classes)} classes")

        return program

    def _get_module_name(self, filename: str) -> str:
        """Convert a filename to a qualified module name.

        Uses the path relative to the current working directory so that two
        files with the same basename in different packages produce distinct
        module names (e.g. ``pkg.utils`` vs ``other.utils`` instead of both
        being ``utils``). Package ``__init__.py`` files are canonicalized to
        their package name so imports like ``from pkg import Base`` resolve to
        the same namespace that class registration uses.
        """
        if filename in ("<string>", "") or filename.startswith("<"):
            return "__main__"
        # Python 3.13 no longer considers a single leading slash absolute on
        # Windows. Source maps may still contain POSIX-style absolute paths,
        # so recognize that form independently of the host path module.
        is_absolute = os.path.isabs(filename) or filename.startswith("/")
        root: Optional[str] = self.analysis_root
        if not is_absolute:
            rel = filename
        else:
            try:
                abs_path = os.path.realpath(filename)
                root = self.analysis_root or _infer_analysis_root([filename])
                if root is None:
                    root = os.path.dirname(abs_path)
                rel = os.path.relpath(abs_path, root)
            except ValueError:
                # On Windows, relpath can fail across drives.
                rel = os.path.basename(filename)
        # Strip .py extension
        if rel.endswith(".py"):
            rel = rel[:-3]
        # Source maps commonly use POSIX-style paths even when analysis runs
        # on Windows. Accept both separator styles instead of only the host
        # separator so module identities remain platform-independent.
        parts = re.split(r"[\\/]+", rel)
        parts = [p for p in parts if p and p != ".."]
        if (
            len(parts) > 1
            and parts[0] == "src"
            and root is not None
            and os.path.isdir(os.path.join(root, "src"))
            and not os.path.isfile(os.path.join(root, "src", "__init__.py"))
        ):
            parts = parts[1:]
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        if not parts:
            # Absolute path fallback: just use the stem of the filename.
            stem = os.path.splitext(os.path.basename(filename))[0]
            return stem or "__main__"
        return ".".join(parts)

    def _extract_imports(
        self,
        tree: ast.AST,
        module_name: str,
        filename: Optional[str] = None,
    ) -> None:
        """Extract import statements and build import mapping for the module.

        Handles:
        - Regular absolute imports
        - ``from module import name`` (including aliases)
        - ``from module import *`` — recorded as a sentinel entry so that
          downstream analyses know the entire namespace of *module* is visible
          in this scope
        - Relative imports (``from . import ...``)
        """
        imports: Dict[str, str] = {}

        # Sentinel key used to record star imports in the imports dict.
        # Value is a list of the star-imported module names.
        STAR_KEY = "<star_imports>"
        is_package = bool(
            filename and os.path.basename(filename) in ("__init__.py", "__init__.pyi")
        )

        for node in _iter_import_nodes_in_scope(getattr(tree, "body", ()) or ()):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    local_name = alias.asname or alias.name.split(".")[-1]
                    imports[local_name] = alias.name

            elif isinstance(node, ast.ImportFrom):
                source_module = node.module or ""
                level = node.level or 0

                # Resolve relative imports against the current module.
                effective_module = self._resolve_import_from_module(
                    module_name,
                    source_module,
                    int(level),
                    is_package=is_package,
                )

                for alias in node.names:
                    if alias.name == "*":
                        # Record the star import so cross-module resolvers can
                        # widen this scope with all exported names from the module.
                        star_list = imports.setdefault(STAR_KEY, [])
                        star_list.append(effective_module)
                        for exported in self._expand_star_import_names(effective_module):
                            imports.setdefault(exported, f"{effective_module}.{exported}")
                        continue
                    local_name = alias.asname or alias.name
                    if effective_module:
                        qualified = f"{effective_module}.{alias.name}"
                    else:
                        qualified = alias.name
                    imports[local_name] = qualified

        self._module_imports[module_name] = imports

        # Register imports with cross-module resolver
        if self.cross_module_resolver:
            self.cross_module_resolver.imports[module_name] = imports

    def _resolve_import_from_module(
        self,
        current_module: str,
        source_module: str,
        level: int,
        *,
        is_package: bool = False,
    ) -> str:
        """Resolve ``from ... import ...`` source to a dotted module name."""
        from pyflow.language.modules.module_graph import resolve_relative_module

        effective_module = current_module
        effective_pkg = is_package
        if effective_module.endswith(".__init__"):
            effective_module = effective_module[: -len(".__init__")]
            effective_pkg = True
        return resolve_relative_module(
            effective_module,
            source_module or None,
            level,
            is_package=effective_pkg,
        )

    def _expand_star_import_names(self, module_name: str) -> List[str]:
        """Expand ``from module import *`` names when source is available."""
        source_map = self._build_module_source_map()
        cached = self._star_exports_cache.get(module_name)
        if cached is not None:
            return cached
        module_source = source_map.get(module_name)
        if module_source is None:
            init_name = f"{module_name}.__init__"
            module_source = source_map.get(init_name)
        if module_source is None:
            exports: List[str] = []
        else:
            exports = discover_module_exports(module_source)
        self._star_exports_cache[module_name] = exports
        return exports

    def _build_module_source_map(self) -> Dict[str, str]:
        """Build module-name -> source mapping from in-memory source_code dict."""
        if not isinstance(self.source_code, dict):
            return {}
        if (
            self._module_source_map_cache is not None
            and self._module_source_map_cache_source is self.source_code
        ):
            return self._module_source_map_cache
        mapping = build_module_source_map(self.source_code, self._get_module_name)
        self._module_source_map_cache = mapping
        self._module_source_map_cache_source = self.source_code
        self._star_exports_cache.clear()
        return mapping

    def _register_class_in_hierarchy(self, node: ast.ClassDef, module_name: str) -> None:
        """Register a class in the class hierarchy with enhanced MRO support."""
        class_name = node.name
        qualified_name = f"{module_name}.{class_name}"

        base_names = []
        for base in node.bases:
            base_name = _base_name_from_expr(base)
            if base_name:
                base_names.append(base_name)

        methods: Set[str] = set()
        attributes: Set[str] = set()

        # Extract more detailed information
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                methods.add(item.name)
            elif isinstance(item, ast.Assign):
                for target in item.targets:
                    if isinstance(target, ast.Name):
                        attributes.add(target.id)
                    elif isinstance(target, ast.Attribute):
                        # Handle class attributes like cls.attr
                        if isinstance(target.value, ast.Name) and target.value.id == class_name:
                            attributes.add(target.attr)

        imported_names = self._module_imports.get(module_name, {})

        existing_before = self.class_hierarchy.get_class_info(qualified_name)
        prior_resolved_bases = list(existing_before.resolved_bases) if existing_before else []

        # Enhanced base class resolution with better error reporting
        resolved_bases = []
        unresolved_bases = []
        for base_name in base_names:
            resolved = self.class_hierarchy.resolve_base_class(
                base_name, module_name, imported_names
            )
            if resolved == qualified_name:
                # Re-definition inheriting from its prior binding in the same module
                # (e.g. `class C(Base): ...; class C(C): ...`) inherits the prior
                # class's bases rather than forming a self-cycle.
                for prior_base in prior_resolved_bases:
                    if prior_base != qualified_name and prior_base not in resolved_bases:
                        resolved_bases.append(prior_base)
            elif resolved:
                resolved_bases.append(resolved)
            else:
                unresolved_bases.append(base_name)
                if self.verbose:
                    print(
                        f"WARNING: Could not resolve base class '{base_name}' "
                        f"for class '{qualified_name}'"
                    )

        self.class_hierarchy.register_class(
            name=class_name,
            bases=base_names,
            module=module_name,
            methods=methods,
            attributes=attributes,
            ast_node=node if self.retain_source_syntax else None,
        )

        cls_info = self.class_hierarchy.get_class_info(qualified_name)
        if cls_info:
            cls_info.resolved_bases = resolved_bases
            # Store unresolved bases for post-batch retry once all modules are registered.
            if unresolved_bases:
                cls_info.bases = base_names
                self._unresolved_base_classes.add(qualified_name)

    def _retry_unresolved_bases(self) -> None:
        """Resolve bases whose target modules were extracted later in the batch."""
        if not self._unresolved_base_classes:
            return
        pending = list(self._unresolved_base_classes)
        self._unresolved_base_classes.clear()
        for qualified_name in pending:
            cls_info = self.class_hierarchy.get_class_info(qualified_name)
            if cls_info is None:
                continue
            imported_names = self._module_imports.get(cls_info.module, {})
            resolved_bases = []
            still_unresolved = False
            for base_name in cls_info.bases:
                resolved = self.class_hierarchy.resolve_base_class(
                    base_name, cls_info.module, imported_names
                )
                if resolved:
                    resolved_bases.append(resolved)
                else:
                    still_unresolved = True
            if resolved_bases != cls_info.resolved_bases:
                cls_info.resolved_bases = resolved_bases
                self.class_hierarchy._invalidate_cache(qualified_name)
            if still_unresolved:
                self._unresolved_base_classes.add(qualified_name)

    def getObject(self, obj: Any) -> Object:
        """Get or create an object representation for static analysis."""
        return self.object_manager.get_object(obj)

    def getObjectCall(self, func: Any) -> tuple:
        """Get object call information for a function."""
        code = self._find_extracted_code(func)
        if code is not None:
            return func, code
        # Provide source_code mapping so downstream conversion can resolve bodies
        return self.object_manager.get_object_call(func, self.source_code)

    def _normalize_source_filename(self, filename: str) -> str:
        if not filename or filename.startswith("<"):
            return filename
        cached = self._normalized_filename_cache.get(filename)
        if cached is not None:
            return cached
        resolved = os.path.realpath(filename)
        if len(self._normalized_filename_cache) >= _MAX_NORMALIZED_FILENAMES:
            self._normalized_filename_cache.clear()
        self._normalized_filename_cache[filename] = resolved
        return resolved

    def _register_extracted_code(
        self,
        code: pyflow_ast.Code,
        filename: str,
        qualname: str,
        lineno: Optional[int],
    ) -> None:
        if not isinstance(lineno, int):
            return
        key = (
            self._normalize_source_filename(filename),
            qualname.replace(".<locals>", ""),
            lineno,
        )
        self._code_by_source[key] = code

    def _find_extracted_code(self, func: Any) -> Optional[pyflow_ast.Code]:
        code_object = getattr(func, "__code__", None)
        filename = getattr(code_object, "co_filename", None)
        lineno = getattr(code_object, "co_firstlineno", None)
        qualname = getattr(func, "__qualname__", None)
        if not filename or not isinstance(lineno, int) or not qualname:
            return None
        key = (
            self._normalize_source_filename(filename),
            qualname.replace(".<locals>", ""),
            lineno,
        )
        return self._code_by_source.get(key)

    def makeImaginary(self, name: str, t: AbstractObject, preexisting: bool) -> ImaginaryObject:
        return self.object_manager.make_imaginary(name, t, preexisting)

    def ensureLoaded(self, obj: AbstractObject) -> None:
        """Ensure an abstract object is loaded. Initialize typeinfo for type objects."""
        return self.object_manager.ensure_loaded(obj)

    def getCall(self, obj):
        """Get call information for an object."""
        # Bug #20 fix: the original code had unconditional print() calls here
        # (not guarded by self.verbose) that would pollute stdout during every
        # analysis run.  The debug information is now only emitted when
        # self.verbose is True, consistent with the rest of the class.
        if self.verbose:
            print(f"DEBUG: getCall called for {obj}, source_code type: {type(self.source_code)}")
            if isinstance(self.source_code, dict):
                print(f"DEBUG: source_code keys: {list(self.source_code.keys())}")
        return self.object_manager.get_call(obj, self.source_code)

    def getInstance(self, typeobj: type) -> Any:
        """Get an abstract instance object for a given type.

        Args:
            typeobj: A Python type object (e.g., int, str, MyClass)

        Returns:
            AbstractObject: The abstract instance representing instances of the type
        """
        return self.object_manager.get_instance(typeobj)

    def resolve_method(self, class_name: str, method_name: str) -> Optional[str]:
        """Resolve a method through the class hierarchy using MRO.

        Args:
            class_name: The qualified or simple class name
            method_name: The method name to resolve

        Returns:
            The qualified name of the class that defines the method, or None
        """
        qualified_name = self._resolve_class_name(class_name)
        if qualified_name:
            return self.class_hierarchy.resolve_method(qualified_name, method_name)
        return None

    def resolve_attribute(self, class_name: str, attr_name: str) -> Optional[str]:
        """Resolve an attribute through the class hierarchy using MRO.

        Args:
            class_name: The qualified or simple class name
            attr_name: The attribute name to resolve

        Returns:
            The qualified name of the class that defines the attribute, or None
        """
        qualified_name = self._resolve_class_name(class_name)
        if qualified_name:
            return self.class_hierarchy.resolve_attribute(qualified_name, attr_name)
        return None

    def get_mro(self, class_name: str) -> List[str]:
        """Get the Method Resolution Order for a class.

        Args:
            class_name: The qualified or simple class name

        Returns:
            List of qualified class names in MRO order
        """
        qualified_name = self._resolve_class_name(class_name)
        if qualified_name:
            return self.class_hierarchy.get_mro(qualified_name)
        return []

    def get_all_subclasses(self, class_name: str) -> Set[str]:
        """Get all subclasses of a class.

        Args:
            class_name: The qualified or simple class name

        Returns:
            Set of qualified names of all subclasses
        """
        qualified_name = self._resolve_class_name(class_name)
        if qualified_name:
            return self.class_hierarchy.get_all_subclasses(qualified_name)
        return set()

    def _resolve_class_name(self, class_name: str) -> Optional[str]:
        """Resolve a class name to its qualified name.

        When the same simple name is defined in multiple modules the old
        implementation returned whichever module happened to come first in
        the dict iteration order (non-deterministic in Python < 3.7, and
        still arbitrary in 3.7+ when multiple modules define the same name).

        The new implementation:
        1. Returns immediately if the name is already fully qualified.
        2. Collects *all* matches and returns the unique one if there is
           exactly one, or None (with a warning) if there are multiple
           candidates so that callers can handle the ambiguity explicitly.
        """
        if class_name in self.class_hierarchy.classes:
            return class_name

        matches = []
        for module_name, name_map in sorted(self.class_hierarchy.name_to_qualified.items()):
            if class_name in name_map:
                matches.append(name_map[class_name])

        if len(matches) == 1:
            return matches[0]
        elif len(matches) > 1:
            # Ambiguous: the same simple name exists in multiple modules.
            # Prefer the non-builtin match if there is exactly one such match.
            non_builtin = [m for m in matches if not m.startswith("builtins.")]
            if len(non_builtin) == 1:
                return non_builtin[0]
            # Truly ambiguous — return None so callers can handle it.
            return None

        return None

    def convertFunction(
        self,
        func: Any,
        trace: bool = False,
        ssa: bool = True,
        descriptive: bool = False,
    ) -> Any:
        """Convert a Python function to PyFlow AST for static analysis."""
        # Get source code from the extractor's source_code first
        source = None
        if hasattr(self, "source_code") and self.source_code:
            if isinstance(self.source_code, dict):
                source = best_source_for_callable(func, self.source_code)
                if source is None:
                    # Fallback: search for function name in source files.
                    # Use a more sophisticated approach to avoid false matches.
                    for filename, file_source in self.source_code.items():
                        pattern = rf"\bdef\s+{re.escape(func.__name__)}\s*\("
                        if re.search(pattern, file_source):
                            source = file_source
                            break
            else:
                # Single source file
                source = self.source_code

        return self.function_extractor.convert_function(
            func, source_code=source, trace=trace, ssa=ssa, descriptive=descriptive
        )


def extract_program(compiler: CompilerContext, program: Program) -> None:
    """
    Extract program information for static analysis.

    This extractor focuses on static analysis from source/AST (no decompilation).
    """
    if not hasattr(compiler, "extractor") or compiler.extractor is None:
        compiler.extractor = Extractor(compiler)

    # If we have multiple source files, extract from all of them
    if hasattr(compiler.extractor, "source_code") and isinstance(
        compiler.extractor.source_code, dict
    ):
        if compiler.console:
            compiler.console.output(
                f"Extracting from {len(compiler.extractor.source_code)} source files"
            )

        # Extract from multiple files
        extracted_program = compiler.extractor.extract_from_multiple_files(
            compiler.extractor.source_code
        )
        program.class_hierarchy = extracted_program.class_hierarchy
        program.cross_module_resolver = extracted_program.cross_module_resolver
        program.frontend_telemetry = extracted_program.frontend_telemetry
        program.frontend_diagnostics = extracted_program.frontend_diagnostics
        program.ir.import_source_metadata_from(getattr(extracted_program, "ir", None))

        # Add extracted functions to program's liveCode
        if hasattr(extracted_program, "liveCode") and extracted_program.liveCode:
            if not hasattr(program, "liveCode") or program.liveCode is None:
                program.liveCode = set()
            program.liveCode.update(extracted_program.liveCode)
            # Bug #20 fix: these were unconditional print() calls (not guarded
            # by self.verbose / compiler.console) that polluted stdout on every
            # analysis run.  Route through the compiler console instead.
            if compiler.console:
                compiler.console.output(
                    f"Added {len(extracted_program.liveCode)} functions to program.liveCode"
                )
        else:
            if compiler.console:
                compiler.console.output("No liveCode found in extracted_program")
    else:
        source = getattr(compiler.extractor, "source_code", None)
        if isinstance(source, str):
            extracted_program = compiler.extractor.extract_from_source(source)
            program.class_hierarchy = extracted_program.class_hierarchy
            program.cross_module_resolver = extracted_program.cross_module_resolver
            program.frontend_telemetry = extracted_program.frontend_telemetry
            program.frontend_diagnostics = extracted_program.frontend_diagnostics
            program.ir.import_source_metadata_from(getattr(extracted_program, "ir", None))
            if extracted_program.liveCode:
                program.liveCode.update(extracted_program.liveCode)
        if compiler.console:
            compiler.console.output("Program extraction complete")

    # Process the interface declarations (functions and classes)
    if hasattr(program, "interface") and program.interface is not None:
        if not program.interface.translated:
            program.interface.translate(compiler.extractor)

        from pyflow.model.entrypoints import nullWrapper

        existing_codes = set(program.interface.entryCode())
        synthetic_codes = sorted(
            (
                code
                for code in getattr(program, "liveCode", ()) or ()
                if _is_synthetic_entry_code(code)
            ),
            key=lambda code: code.codeName(),
        )
        for code in synthetic_codes:
            if code in existing_codes:
                continue
            program.interface.createEntryPoint(
                code,
                nullWrapper,
                (),
                [],
                nullWrapper,
                nullWrapper,
                None,
            )
            existing_codes.add(code)

        # Set entry points from the interface
        program.entryPoints = program.interface.entryPoint

    # ``extract_from_*`` may build an intermediate Program and then merge its
    # code objects into the caller-owned Program.  Register stable procedure
    # identities now; node/symbol indexing remains lazy until an analysis asks
    # for a concrete procedure.
    if compiler.extractor.defer_semantics:
        from pyflow.ir.core import register_program_procedures

        register_program_procedures(program)
    else:
        from pyflow.ir.core import index_program

        index_program(program)
        from pyflow.ir.core import build_program_semantics

        # index_program just registered every reachable node, so the closure
        # pass over the catalog's child relation is redundant here.
        build_program_semantics(program, register_missing_nodes=False)
