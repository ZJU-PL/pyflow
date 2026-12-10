"""Config-driven model and Python stub generator for third-party frameworks.

Reads declarative pointer/alias specifications from ``src/pyflow/config/alias/``
and harvests complementary API surfaces, resource lifecycle protocols, and
dataflow propagations from sibling ``taint``, ``typestate``, ``nullness``, and
``capability`` rule packs under ``src/pyflow/config/``.

Generates:
1. Lightweight Python stub packages under ``stubs/frameworks/`` for ``kcfa``
   module resolution when the real library is absent from the workspace.
2. Consolidated ``native_effects`` rules consumable by ``PointerAnalysis``.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

DEFAULT_CONFIG_ROOT = Path(__file__).resolve().parents[4] / "config"
DEFAULT_STUBS_SOURCE_ROOT = Path(__file__).resolve().parents[4] / "stubs"
DEFAULT_FRAMEWORKS_STUB_ROOT = Path(__file__).resolve().parent / "frameworks"

_BUILTIN_NAMES = frozenset(dir(builtins)) | {
    "None",
    "True",
    "False",
    "super",
    "object",
    "__name__",
}

_ASYNC_CLASS_HINTS = ("Async", "aiohttp", "tortoise", "websockets")


@dataclass
class ModuleSpec:
    """Mutable intermediate representation for one generated Python stub module."""

    imports: List[str] = field(default_factory=list)
    prelude: List[str] = field(default_factory=list)
    reexports: Dict[str, str] = field(default_factory=dict)
    globals: Dict[str, str] = field(default_factory=dict)
    classes: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    functions: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    explicit_all: Optional[List[str]] = None


def _iter_spec_files(directory: Path) -> List[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path for path in directory.glob("*.json") if not path.name.endswith(".schema.json")
    )


def load_alias_specs(config_root: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load all framework alias model JSON specifications."""
    root = Path(config_root) if config_root is not None else DEFAULT_CONFIG_ROOT
    specs: List[Dict[str, Any]] = []
    for path in _iter_spec_files(root / "alias"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1:
            raise ValueError(f"Unsupported alias framework spec version in {path}")
        specs.append(payload)
    return specs


def _load_sibling_pack(config_root: Path, ref: str) -> Optional[Dict[str, Any]]:
    if ":" not in ref:
        return None
    family, name = ref.split(":", 1)
    candidate = config_root / family / f"{name}.json"
    if not candidate.is_file():
        return None
    return json.loads(candidate.read_text(encoding="utf-8"))


def _resolve_sibling_packs(
    config_root: Path, specs: Sequence[Dict[str, Any]]
) -> List[Tuple[str, Dict[str, Any]]]:
    """Load referenced sibling packs plus any remaining taint/typestate/nullness packs."""
    loaded: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for spec in specs:
        for ref in spec.get("derive_from_configs", ()):
            if ":" not in ref:
                continue
            family, name = ref.split(":", 1)
            key = (family, name)
            if key not in loaded:
                pack = _load_sibling_packs_safe(config_root, family, name)
                if pack is not None:
                    loaded[key] = pack
    for family in ("taint", "typestate", "nullness"):
        for path in _iter_spec_files(config_root / family):
            key = (family, path.stem)
            if key not in loaded and path.stem != "stdlib":
                loaded[key] = json.loads(path.read_text(encoding="utf-8"))
    return [(f"{family}:{name}", payload) for (family, name), payload in sorted(loaded.items())]


def _load_sibling_packs_safe(config_root: Path, family: str, name: str) -> Optional[Dict[str, Any]]:
    candidate = config_root / family / f"{name}.json"
    if not candidate.is_file():
        return None
    return json.loads(candidate.read_text(encoding="utf-8"))


def _dedupe_effects(effects: Iterable[Dict[str, Any]]) -> Tuple[Dict[str, Any], ...]:
    seen: Set[Tuple[str, str, Tuple[Any, ...], bool]] = set()
    ordered: List[Dict[str, Any]] = []
    for effect in effects:
        access_path = str(effect["access_path"])
        kind = str(effect["kind"])
        arguments = tuple(effect.get("arguments", ()))
        exhaustive = bool(effect.get("exhaustive", False))
        key = (access_path, kind, arguments, exhaustive)
        if key in seen:
            continue
        seen.add(key)
        entry: Dict[str, Any] = {
            "access_path": access_path,
            "kind": kind,
        }
        if arguments:
            entry["arguments"] = list(arguments)
        if "values" in effect:
            entry["values"] = list(effect["values"])
        if "field" in effect:
            entry["field"] = effect["field"]
        if "alloc_kind" in effect:
            entry["alloc_kind"] = effect["alloc_kind"]
        if effect.get("native_only"):
            entry["native_only"] = True
        if exhaustive:
            entry["exhaustive"] = True
        ordered.append(entry)
    return tuple(ordered)


def _effects_from_taint_pack(pack: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Translate ``taint`` propagation contracts into non-exhaustive pointer effects."""
    derived: List[Dict[str, Any]] = []
    for model in pack.get("models", ()):
        call_name = model.get("call")
        if not call_name:
            continue
        targets = [call_name, *(model.get("aliases") or ())]
        for prop in model.get("propagations", ()):
            target_port = prop.get("to")
            if target_port != "return":
                continue
            source_port = prop.get("from")
            if source_port == "receiver":
                for target in targets:
                    derived.append(
                        {
                            "access_path": target,
                            "kind": "return_receiver",
                            "exhaustive": False,
                            "native_only": True,
                        }
                    )
            elif source_port == "all":
                for target in targets:
                    derived.append(
                        {
                            "access_path": target,
                            "kind": "return_argument",
                            "arguments": ["*"],
                            "exhaustive": False,
                            "native_only": True,
                        }
                    )
            elif isinstance(source_port, dict) and "parameter" in source_port:
                idx = source_port["parameter"]
                for target in targets:
                    derived.append(
                        {
                            "access_path": target,
                            "kind": "return_argument",
                            "arguments": [idx],
                            "exhaustive": False,
                            "native_only": True,
                        }
                    )
    return derived


_SOLVER_NATIVE_EFFECT_KINDS = frozenset(
    {
        "return_argument",
        "return_receiver",
        "return_fresh",
        "return_native",
        "return_sequence",
        "await_argument",
        "await_sequence",
        "wrap_await_argument",
        "call_in_awaitable",
        "write_argument_field",
        "escape_argument",
    }
)


def compile_native_effects(config_root: Optional[Path] = None) -> Tuple[Dict[str, Any], ...]:
    """Compile pointer ``native_effects`` from alias, capability, and taint specs."""
    root = Path(config_root) if config_root is not None else DEFAULT_CONFIG_ROOT
    specs = load_alias_specs(root)
    collected: List[Dict[str, Any]] = []

    for spec in specs:
        for effect in spec.get("native_effects", ()):
            if effect.get("kind") in _SOLVER_NATIVE_EFFECT_KINDS:
                collected.append(dict(effect))

    for cap_path in _iter_spec_files(root / "capability"):
        cap_payload = json.loads(cap_path.read_text(encoding="utf-8"))
        for entry in cap_payload.get("effects", ()):
            kind = entry.get("kind")
            if kind not in _SOLVER_NATIVE_EFFECT_KINDS:
                continue
            arguments = list(entry.get("arguments", ()))
            for access_path in entry.get("access_paths", ()):
                collected.append(
                    {
                        "access_path": access_path,
                        "kind": kind,
                        "arguments": arguments,
                        "exhaustive": False,
                    }
                )

    for taint_path in _iter_spec_files(root / "taint"):
        pack = json.loads(taint_path.read_text(encoding="utf-8"))
        if pack.get("type") == "taint":
            collected.extend(_effects_from_taint_pack(pack))

    return _dedupe_effects(collected)


def _merge_module_spec(target: ModuleSpec, raw: Dict[str, Any]) -> None:
    for imp in raw.get("imports", ()):
        if imp not in target.imports:
            target.imports.append(imp)
    for line in raw.get("prelude", ()):
        target.prelude.append(line)
    target.reexports.update(raw.get("reexports", {}))
    target.globals.update(raw.get("globals", {}))
    for cls_name, cls_raw in raw.get("classes", {}).items():
        if cls_name not in target.classes:
            target.classes[cls_name] = json.loads(json.dumps(cls_raw))
        else:
            existing = target.classes[cls_name]
            for section in ("attributes", "properties", "methods", "classmethods", "staticmethods"):
                if section in cls_raw:
                    existing.setdefault(section, {}).update(cls_raw[section])
            for scalar in (
                "bases",
                "init",
                "init_attrs_from_kwargs",
                "context_manager",
                "call_forward",
                "iterable",
                "class_getitem",
            ):
                if scalar in cls_raw:
                    existing[scalar] = cls_raw[scalar]
    target.functions.update(raw.get("functions", {}))
    if "all" in raw:
        target.explicit_all = list(raw["all"])


def _is_class_segment(segment: str) -> bool:
    clean = segment.lstrip("_")
    return bool(clean) and clean[0].isupper() and not clean.isupper()


def _callable_member_exists(mod_spec: ModuleSpec, member: str) -> bool:
    return (
        member in mod_spec.functions
        or member in mod_spec.classes
        or member in mod_spec.globals
        or member in mod_spec.reexports
    )


def _register_parent_reexports(modules: Dict[str, ModuleSpec]) -> None:
    for mod_name in sorted(list(modules.keys())):
        parts = mod_name.split(".")
        for idx in range(1, len(parts)):
            parent_name = ".".join(parts[:idx])
            child_attr = parts[idx]
            child_mod = ".".join(parts[: idx + 1])
            parent_spec = modules.setdefault(parent_name, ModuleSpec())
            if (
                child_attr not in parent_spec.reexports
                and child_attr not in parent_spec.classes
                and child_attr not in parent_spec.functions
            ):
                parent_spec.reexports[child_attr] = child_mod


def _apply_sibling_call(
    modules: Dict[str, ModuleSpec],
    known_packages: Set[str],
    call_name: str,
    typestate_action: Optional[str] = None,
) -> None:
    if "." not in call_name:
        return
    parts = call_name.split(".")
    root_pkg = parts[0]
    if root_pkg not in known_packages:
        return
    if any(not part.isidentifier() for part in parts):
        return

    # Never split across an already-declared function or global attribute
    # (for example ``boto3.client.s3.upload_file``).
    for idx in range(1, len(parts)):
        prefix_mod = ".".join(parts[:idx])
        member = parts[idx]
        existing_mod = modules.get(prefix_mod)
        if existing_mod is not None and (
            member in existing_mod.functions or member in existing_mod.globals
        ):
            return

    class_idx = next((idx for idx in range(1, len(parts)) if _is_class_segment(parts[idx])), None)
    if class_idx is not None:
        mod_name = ".".join(parts[:class_idx])
        cls_name = parts[class_idx]
        mod_spec = modules.setdefault(mod_name, ModuleSpec())
        cls_spec = mod_spec.classes.setdefault(cls_name, {})
        if typestate_action == "open" and "context_manager" not in cls_spec:
            is_async = any(hint in call_name for hint in _ASYNC_CLASS_HINTS)
            cls_spec["context_manager"] = "async_self" if is_async else "self"
        if class_idx + 1 == len(parts) - 1:
            method_name = parts[-1]
            if method_name not in {"__init__", "__new__"}:
                methods = cls_spec.setdefault("methods", {})
                if method_name not in methods:
                    methods[method_name] = {
                        "params": "self, *args, **kwargs",
                        "behavior": "return_fresh",
                    }
        elif class_idx + 1 < len(parts) - 1:
            # Attribute chain on an instance such as ``Request.query_params.get``.
            attr_name = parts[class_idx + 1]
            attrs = cls_spec.setdefault("attributes", {})
            attrs.setdefault(attr_name, "{}")
        return

    mod_name = ".".join(parts[:-1])
    func_name = parts[-1]
    mod_spec = modules.setdefault(mod_name, ModuleSpec())
    if not _callable_member_exists(mod_spec, func_name):
        mod_spec.functions[func_name] = {"params": "*args, **kwargs", "behavior": "return_fresh"}


_PYI_RETURN_TYPE_BEHAVIORS = {
    "Self": "return_self",
    "None": "return_none",
    "bool": "return_bool",
    "int": "return_int",
    "float": "return_float",
    "str": "return_str",
    "bytes": "return_bytes",
    "dict": "return_dict",
    "Dict": "return_dict",
    "Mapping": "return_dict",
    "MutableMapping": "return_dict",
    "list": "return_list",
    "List": "return_list",
    "Sequence": "return_list",
    "Iterable": "return_list",
    "Iterator": "return_list",
    "tuple": "return_tuple",
    "Tuple": "return_tuple",
}


def _strip_annotations_to_params(
    args_node: ast.arguments, *, default_missing: bool = False, preserve_receiver: bool = False
) -> str:
    """Format an AST arguments node into plain untyped Python parameters."""
    parts: List[str] = []

    def format_arg(
        arg: ast.arg, default: Optional[ast.expr] = None, *, is_receiver: bool = False
    ) -> str:
        if default is None:
            if default_missing and not is_receiver:
                return f"{arg.arg}=None"
            return arg.arg
        if isinstance(default, ast.Constant):
            return f"{arg.arg}={default.value!r}"
        return f"{arg.arg}=None"

    all_pos = [*args_node.posonlyargs, *args_node.args]
    num_pos = len(all_pos)
    pos_defaults: List[Optional[ast.expr]] = [None] * (num_pos - len(args_node.defaults)) + list(
        args_node.defaults
    )
    for idx, (arg, default) in enumerate(zip(all_pos, pos_defaults)):
        is_receiver = preserve_receiver and idx == 0 and arg.arg in {"self", "cls"}
        parts.append(format_arg(arg, default, is_receiver=is_receiver))
        if args_node.posonlyargs and idx + 1 == len(args_node.posonlyargs):
            parts.append("/")

    if args_node.vararg is not None:
        parts.append(f"*{args_node.vararg.arg}")
    elif args_node.kwonlyargs:
        parts.append("*")

    for arg, default in zip(args_node.kwonlyargs, args_node.kw_defaults):
        parts.append(format_arg(arg, default))

    if args_node.kwarg is not None:
        parts.append(f"**{args_node.kwarg.arg}")

    return ", ".join(parts)


_PYI_BUILTIN_BASES = frozenset(
    {
        "object",
        "dict",
        "list",
        "tuple",
        "set",
        "str",
        "bytes",
        "int",
        "float",
        "bool",
        "Exception",
        "ValueError",
        "TypeError",
        "RuntimeError",
        "KeyError",
        "AttributeError",
        "LookupError",
        "OSError",
        "IOError",
        "BaseException",
    }
)
_PYI_SKIP_IMPORT_ROOTS = frozenset(
    {"typing", "typing_extensions", "_typeshed", "collections", "abc", "sys"}
)


_PYI_LIST_CONTAINERS = frozenset(
    {"list", "List", "Sequence", "Iterable", "Iterator", "Collection", "MutableSequence"}
)
_PYI_SET_CONTAINERS = frozenset({"set", "Set", "frozenset", "AbstractSet", "MutableSet"})
_PYI_DICT_CONTAINERS = frozenset({"dict", "Dict", "Mapping", "MutableMapping"})
_PYI_TUPLE_CONTAINERS = frozenset({"tuple", "Tuple"})


def _unwrap_annotation_expr(expr: Optional[ast.expr]) -> Optional[ast.expr]:
    """Unwrap ``Optional[T]``, ``Annotated[T, ...]``, and ``T | None``."""
    cur = expr
    while cur is not None:
        if isinstance(cur, ast.Subscript) and isinstance(cur.value, ast.Name):
            base = cur.value.id
            if base == "Optional":
                cur = cur.slice
                continue
            if base == "Annotated" and isinstance(cur.slice, ast.Tuple) and cur.slice.elts:
                cur = cur.slice.elts[0]
                continue
            if base == "Union" and isinstance(cur.slice, ast.Tuple):
                non_none = [
                    elt
                    for elt in cur.slice.elts
                    if not (isinstance(elt, ast.Constant) and elt.value is None)
                ]
                if len(non_none) == 1:
                    cur = non_none[0]
                    continue
        elif isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.BitOr):
            left_none = isinstance(cur.left, ast.Constant) and cur.left.value is None
            right_none = isinstance(cur.right, ast.Constant) and cur.right.value is None
            if left_none and not right_none:
                cur = cur.right
                continue
            if right_none and not left_none:
                cur = cur.left
                continue
        break
    return cur


def _infer_behavior_from_return_annotation(
    returns: Optional[ast.expr],
    known_classes: Set[str],
    *,
    first_param_annotation: Optional[ast.expr] = None,
) -> Dict[str, Any]:
    if returns is None:
        return {"behavior": "return_fresh"}
    if isinstance(returns, ast.Constant) and returns.value is None:
        return {"behavior": "return_none"}
    unwrapped = _unwrap_annotation_expr(returns)
    if unwrapped is None:
        return {"behavior": "return_fresh"}
    if isinstance(unwrapped, ast.Constant) and unwrapped.value is None:
        return {"behavior": "return_none"}
    if (
        first_param_annotation is not None
        and ast.dump(unwrapped) == ast.dump(first_param_annotation)
        and isinstance(unwrapped, ast.Name)
        and unwrapped.id not in _PYI_RETURN_TYPE_BEHAVIORS
        and unwrapped.id not in known_classes
    ):
        return {"behavior": "return_arg", "arg_index": 0}
    if isinstance(unwrapped, ast.Name):
        if unwrapped.id in _PYI_RETURN_TYPE_BEHAVIORS:
            return {"behavior": _PYI_RETURN_TYPE_BEHAVIORS[unwrapped.id]}
        if unwrapped.id == "IdentityFunction":
            return {"behavior": "return_arg", "arg_index": 0}
        if unwrapped.id in known_classes:
            return {"behavior": "return_fresh", "target_class": unwrapped.id}
    if isinstance(unwrapped, ast.Subscript) and isinstance(unwrapped.value, ast.Name):
        base_name = unwrapped.value.id
        slc = unwrapped.slice
        if base_name in _PYI_LIST_CONTAINERS:
            elem_expr = _unwrap_annotation_expr(slc)
            if isinstance(elem_expr, ast.Name) and elem_expr.id in known_classes:
                return {"behavior": "custom", "body": [f"return [{elem_expr.id}()]"]}
        elif base_name in _PYI_SET_CONTAINERS:
            elem_expr = _unwrap_annotation_expr(slc)
            if isinstance(elem_expr, ast.Name) and elem_expr.id in known_classes:
                return {"behavior": "custom", "body": [f"return {{{elem_expr.id}()}}"]}
        elif (
            base_name in _PYI_DICT_CONTAINERS and isinstance(slc, ast.Tuple) and len(slc.elts) == 2
        ):
            val_expr = _unwrap_annotation_expr(slc.elts[1])
            if isinstance(val_expr, ast.Name) and val_expr.id in known_classes:
                return {"behavior": "custom", "body": [f"return {{'k': {val_expr.id}()}}"]}
        elif base_name in _PYI_TUPLE_CONTAINERS:
            if isinstance(slc, ast.Tuple) and slc.elts:
                if (
                    len(slc.elts) == 2
                    and isinstance(slc.elts[1], ast.Constant)
                    and slc.elts[1].value is Ellipsis
                ):
                    elem_expr = _unwrap_annotation_expr(slc.elts[0])
                    if isinstance(elem_expr, ast.Name) and elem_expr.id in known_classes:
                        return {"behavior": "custom", "body": [f"return ({elem_expr.id}(),)"]}
                else:
                    rendered_elts: List[str] = []
                    for elt in slc.elts:
                        unw = _unwrap_annotation_expr(elt)
                        if isinstance(unw, ast.Name) and unw.id in known_classes:
                            rendered_elts.append(f"{unw.id}()")
                        elif isinstance(unw, ast.Name) and unw.id in {
                            "str",
                            "int",
                            "float",
                            "bool",
                        }:
                            rendered_elts.append(
                                {"str": "''", "int": "0", "float": "0.0", "bool": "False"}[unw.id]
                            )
                        else:
                            rendered_elts = []
                            break
                    if rendered_elts:
                        return {
                            "behavior": "custom",
                            "body": [f"return ({', '.join(rendered_elts)},)"],
                        }
        if base_name in _PYI_RETURN_TYPE_BEHAVIORS:
            return {"behavior": _PYI_RETURN_TYPE_BEHAVIORS[base_name]}
        if base_name in {"Callable", "collections.abc.Callable"}:
            return {"behavior": "decorator_wrapper"}
    return {"behavior": "return_fresh"}


def _pyi_func_spec(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    known_classes: Set[str],
    *,
    is_method: bool = False,
) -> Dict[str, Any]:
    all_pos = [*fn_node.args.posonlyargs, *fn_node.args.args]
    first_param_ann: Optional[ast.expr] = None
    if is_method and len(all_pos) > 1:
        first_param_ann = all_pos[1].annotation
    elif not is_method and all_pos:
        first_param_ann = all_pos[0].annotation

    spec: Dict[str, Any] = {
        "params": _strip_annotations_to_params(
            fn_node.args,
            default_missing=True,
            preserve_receiver=is_method,
        ),
    }
    if isinstance(fn_node, ast.AsyncFunctionDef):
        spec["is_async"] = True
    spec.update(
        _infer_behavior_from_return_annotation(
            fn_node.returns,
            known_classes,
            first_param_annotation=first_param_ann,
        )
    )
    return spec


def _resolve_relative_import_module(
    module_name: str,
    is_package_init: bool,
    import_module: Optional[str],
    level: int,
) -> Optional[str]:
    if level <= 0:
        return import_module
    parts = module_name.split(".")
    anchor = parts if is_package_init else parts[:-1]
    climb = level - 1
    if climb > len(anchor):
        return None
    base = anchor[: len(anchor) - climb] if climb else anchor
    if import_module:
        base = [*base, *import_module.split(".")]
    return ".".join(p for p in base if p) or None


def load_pyi_module_spec(
    pyi_path: Path,
    module_name: str,
    *,
    available_modules: Optional[Set[str]] = None,
) -> ModuleSpec:
    """Parse a PEP 484 ``.pyi`` stub file into a pointer ``ModuleSpec``."""
    tree = ast.parse(pyi_path.read_text(encoding="utf-8"), filename=str(pyi_path))
    is_pkg_init = pyi_path.stem == "__init__"
    imported_names: Set[str] = set()
    kept_imports: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            resolved_mod = _resolve_relative_import_module(
                module_name, is_pkg_init, node.module, node.level
            )
            if not resolved_mod:
                continue
            root = resolved_mod.split(".")[0]
            if root in _PYI_SKIP_IMPORT_ROOTS or any(
                part.startswith("_") for part in resolved_mod.split(".")
            ):
                continue
            if (
                node.level > 0
                and available_modules is not None
                and resolved_mod not in available_modules
            ):
                continue
            names = [a for a in node.names if a.name != "*"]
            if not names:
                continue
            for a in names:
                imported_names.add(a.asname or a.name)
            rendered_names = ", ".join(
                f"{a.name} as {a.asname}" if a.asname else a.name for a in names
            )
            kept_imports.append(f"from {resolved_mod} import {rendered_names}")

    known_classes = {
        node.name
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and "type_check_only" not in {d.id for d in node.decorator_list if isinstance(d, ast.Name)}
    }
    allowed_bases = known_classes | imported_names | _PYI_BUILTIN_BASES
    instantiable_classes = known_classes | {name for name in imported_names if name[:1].isupper()}
    mod_spec = ModuleSpec(imports=kept_imports)
    overload_counts: Dict[str, int] = {}

    def record_func(target_map: Dict[str, Dict[str, Any]], fn_node, *, is_method: bool) -> None:
        key_name = fn_node.name
        fspec = _pyi_func_spec(fn_node, instantiable_classes, is_method=is_method)
        overload_counts[key_name] = overload_counts.get(key_name, 0) + 1
        if key_name not in target_map:
            target_map[key_name] = fspec
        else:
            # Multiple @overload signatures: widen parameters to preserve all arities.
            target_map[key_name]["params"] = (
                "self, *args, **kwargs" if is_method else "*args, **kwargs"
            )

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            dec_names = {d.id for d in node.decorator_list if isinstance(d, ast.Name)}
            if "type_check_only" in dec_names:
                continue
            bases: List[str] = []
            needs_class_getitem = False
            for base in node.bases:
                if isinstance(base, ast.Name) and base.id in allowed_bases:
                    bases.append(base.id)
                elif isinstance(base, ast.Subscript) and isinstance(base.value, ast.Name):
                    if base.value.id in {"Generic", "Protocol"}:
                        needs_class_getitem = True
                    elif base.value.id in allowed_bases:
                        bases.append(base.value.id)
            cls_spec: Dict[str, Any] = {}
            if bases:
                cls_spec["bases"] = bases
            if needs_class_getitem:
                cls_spec["class_getitem"] = True
            attrs: Dict[str, str] = {}
            props: Dict[str, Dict[str, Any]] = {}
            methods: Dict[str, Dict[str, Any]] = {}
            classmethods: Dict[str, Dict[str, Any]] = {}
            staticmethods: Dict[str, Dict[str, Any]] = {}
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    ann_name = item.annotation.id if isinstance(item.annotation, ast.Name) else ""
                    attrs[item.target.id] = (
                        "{}"
                        if ann_name in {"dict", "Dict"}
                        else "[]" if ann_name in {"list", "List"} else "None"
                    )
                elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    item_decs = {d.id for d in item.decorator_list if isinstance(d, ast.Name)}
                    if item.name == "__init__":
                        init_params = _strip_annotations_to_params(
                            item.args, default_missing=True, preserve_receiver=True
                        )
                        methods["__init__"] = {"params": init_params, "behavior": "noop"}
                    elif item.name == "__new__":
                        ret_name = item.returns.id if isinstance(item.returns, ast.Name) else ""
                        if ret_name in {node.name, "Self"} or item.returns is None:
                            init_params = _strip_annotations_to_params(
                                item.args, default_missing=True, preserve_receiver=True
                            )
                            methods.setdefault(
                                "__init__", {"params": init_params, "behavior": "noop"}
                            )
                        else:
                            record_func(methods, item, is_method=True)
                    elif "property" in item_decs:
                        record_func(props, item, is_method=True)
                    elif "classmethod" in item_decs:
                        record_func(classmethods, item, is_method=True)
                    elif "staticmethod" in item_decs:
                        record_func(staticmethods, item, is_method=False)
                    else:
                        record_func(methods, item, is_method=True)
            if attrs:
                cls_spec["attributes"] = attrs
            if props:
                cls_spec["properties"] = props
            if methods:
                cls_spec["methods"] = methods
            if classmethods:
                cls_spec["classmethods"] = classmethods
            if staticmethods:
                cls_spec["staticmethods"] = staticmethods
            mod_spec.classes[node.name] = cls_spec
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            record_func(mod_spec.functions, node, is_method=False)

    return mod_spec


def _merge_pyi_spec_additive(target: ModuleSpec, pyi_spec: ModuleSpec) -> None:
    """Fill missing classes, methods, and functions from a ``.pyi`` spec."""
    for cls_name, cls_raw in pyi_spec.classes.items():
        if cls_name not in target.classes:
            target.classes[cls_name] = cls_raw
        else:
            existing = target.classes[cls_name]
            for section in ("attributes", "properties", "methods", "classmethods", "staticmethods"):
                if section in cls_raw:
                    dest = existing.setdefault(section, {})
                    for key, val in cls_raw[section].items():
                        if section == "methods" and key == "__init__" and "init" in existing:
                            continue
                        dest.setdefault(key, val)
    for func_name, func_raw in pyi_spec.functions.items():
        if not _callable_member_exists(target, func_name):
            target.functions[func_name] = func_raw
    for imp in pyi_spec.imports:
        if imp not in target.imports:
            target.imports.append(imp)


def synthesize_framework_modules(
    config_root: Optional[Path] = None,
    *,
    include_sibling_configs: bool = True,
    pyi_roots: Optional[Sequence[Path]] = None,
) -> Dict[str, ModuleSpec]:
    """Build merged ``ModuleSpec`` definitions from alias, sibling, and ``.pyi`` specs."""
    root = Path(config_root) if config_root is not None else DEFAULT_CONFIG_ROOT
    specs = load_alias_specs(root)
    modules: Dict[str, ModuleSpec] = {}
    known_packages: Set[str] = set()

    for spec in specs:
        known_packages.update(spec.get("packages", ()))
        for mod_name, mod_raw in spec.get("modules", {}).items():
            known_packages.add(mod_name.split(".")[0])
            target = modules.setdefault(mod_name, ModuleSpec())
            _merge_module_spec(target, mod_raw)

    # Ingest explicit .pyi stub mappings from alias specs and optional PEP 561 / stubgen dirs.
    pyi_entries: List[Tuple[Path, str]] = []
    pyi_available_modules: Set[str] = set(modules.keys())
    for spec in specs:
        for entry in spec.get("derive_from_pyi", ()):
            rel = Path(entry["path"])
            candidate = rel if rel.is_absolute() else DEFAULT_STUBS_SOURCE_ROOT / rel
            base_mod = entry["module"]
            if candidate.is_file():
                pyi_available_modules.add(base_mod)
                pyi_entries.append((candidate, base_mod))
            elif candidate.is_dir():
                for pyi_file in sorted(candidate.rglob("*.pyi")):
                    rel_parts = pyi_file.relative_to(candidate).with_suffix("").parts
                    if rel_parts and rel_parts[-1] == "__init__":
                        rel_parts = rel_parts[:-1]
                    if any(not part.isidentifier() or part.startswith("_") for part in rel_parts):
                        continue
                    mod_name = ".".join((base_mod, *rel_parts)) if rel_parts else base_mod
                    pyi_available_modules.add(mod_name)
                    pyi_entries.append((pyi_file, mod_name))

    for pyi_root in pyi_roots or ():
        pyi_base = Path(pyi_root)
        if not pyi_base.is_dir():
            continue
        for pyi_file in sorted(pyi_base.rglob("*.pyi")):
            rel_parts = pyi_file.relative_to(pyi_base).with_suffix("").parts
            if rel_parts and rel_parts[-1] == "__init__":
                rel_parts = rel_parts[:-1]
            if not rel_parts or any(not part.isidentifier() for part in rel_parts):
                continue
            mod_name = ".".join(rel_parts)
            pyi_available_modules.add(mod_name)
            pyi_entries.append((pyi_file, mod_name))

    for pyi_file, mod_name in pyi_entries:
        known_packages.add(mod_name.split(".")[0])
        pyi_spec = load_pyi_module_spec(pyi_file, mod_name, available_modules=pyi_available_modules)
        _merge_pyi_spec_additive(modules.setdefault(mod_name, ModuleSpec()), pyi_spec)

    if include_sibling_configs:
        for _ref, pack in _resolve_sibling_packs(root, specs):
            for imp in pack.get("detection", {}).get("imports", ()):
                token = imp.replace("from ", "").replace("import ", "").strip()
                if "(" in token or "@" in token or not token:
                    continue
                candidate = token.split()[0].split(".")[0]
                if candidate.isidentifier() and candidate in known_packages:
                    known_packages.add(candidate)
            for model in pack.get("models", ()):
                ts_action = model.get("typestate_action")
                for target_call in (model.get("call"), *(model.get("aliases") or ())):
                    if target_call:
                        _apply_sibling_call(modules, known_packages, target_call, ts_action)

    _register_parent_reexports(modules)
    return modules


def _extract_init_signature_and_body(cls_spec: Dict[str, Any]) -> Optional[Tuple[str, List[str]]]:
    methods = cls_spec.get("methods", {})
    if "__init__" in methods:
        return None
    raw_init = cls_spec.get("init")
    attrs_from_kwargs = bool(cls_spec.get("init_attrs_from_kwargs", False))
    if raw_init is None and not attrs_from_kwargs:
        return None

    if raw_init is None:
        raw_init = "*args, **kwargs"

    stripped = raw_init.strip()
    is_signature_only = (
        "\n" not in stripped
        and "=" not in stripped.split(",")[0]
        and not stripped.startswith(("self.", "super("))
        and ("*" in stripped or "(" not in stripped)
    )
    if is_signature_only:
        try:
            ast.parse(f"def __init__(self, {stripped}): pass")
            body = ["self.__dict__.update(kwargs)"] if attrs_from_kwargs else ["pass"]
            return stripped, body
        except SyntaxError:
            pass

    body_lines = [line.rstrip() for line in raw_init.splitlines() if line.strip()]
    if attrs_from_kwargs and "self.__dict__.update(kwargs)" not in body_lines:
        body_lines.append("self.__dict__.update(kwargs)")

    tree = ast.parse("\n".join(body_lines))
    assigned_locals: Set[str] = {"self"}
    referenced_names: List[str] = []
    seen_names: Set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                assigned_locals.add(node.id)
            elif node.id not in seen_names:
                seen_names.add(node.id)
                referenced_names.append(node.id)

    needs_star_args = False
    needs_kwargs = False
    params: List[str] = []
    for name in referenced_names:
        if name in assigned_locals or name in _BUILTIN_NAMES:
            continue
        if name.startswith("_") or (
            name[:1].isupper() and name not in {"Filename", "Bucket", "Key", "Loader"}
        ):
            continue
        if name == "args":
            needs_star_args = True
            continue
        if name == "kwargs":
            needs_kwargs = True
            continue
        params.append(f"{name}=None")

    if needs_star_args or True:
        params.append("*args")
    if needs_kwargs or True:
        params.append("**kwargs")

    return ", ".join(params), body_lines


def _first_positional_param(params_str: str, *, skip_self: bool) -> Optional[str]:
    try:
        fn_ast = ast.parse(f"def _f({params_str}): pass").body[0]
    except SyntaxError:
        return None
    positional = [arg.arg for arg in (*fn_ast.args.posonlyargs, *fn_ast.args.args)]
    if skip_self and positional and positional[0] in {"self", "cls"}:
        positional = positional[1:]
    return positional[0] if positional else None


def _nth_positional_param(params_str: str, index: int, *, skip_self: bool) -> Optional[str]:
    try:
        fn_ast = ast.parse(f"def _f({params_str}): pass").body[0]
    except SyntaxError:
        return None
    positional = [arg.arg for arg in (*fn_ast.args.posonlyargs, *fn_ast.args.args)]
    if skip_self and positional and positional[0] in {"self", "cls"}:
        positional = positional[1:]
    if 0 <= index < len(positional):
        return positional[index]
    return None


def _render_function_lines(
    name: str,
    spec: Dict[str, Any],
    *,
    indent: str,
    method_kind: Optional[str] = None,
) -> List[str]:
    params = spec.get("params") or (
        "self, *args, **kwargs"
        if method_kind == "instance"
        else "cls, *args, **kwargs" if method_kind == "classmethod" else "*args, **kwargs"
    )
    is_async = bool(spec.get("is_async", False))
    behavior = spec.get("behavior", "return_none")
    body = list(spec.get("body", ()))

    lines: List[str] = []
    if method_kind == "property":
        lines.append(f"{indent}@property")
    elif method_kind == "classmethod":
        lines.append(f"{indent}@classmethod")
    elif method_kind == "staticmethod":
        lines.append(f"{indent}@staticmethod")

    prefix = "async def" if is_async else "def"
    lines.append(f"{indent}{prefix} {name}({params}):")
    inner_indent = indent + "    "

    if body:
        for line in body:
            lines.append(f"{inner_indent}{line}")
        return lines

    skip_self = method_kind in {"instance", "classmethod", "property"}
    if behavior in {"noop", "return_none"}:
        lines.append(f"{inner_indent}pass" if name == "__init__" else f"{inner_indent}return None")
    elif behavior == "return_self":
        lines.append(f"{inner_indent}return self")
    elif behavior in {"identity", "return_arg"}:
        idx = int(spec.get("arg_index", 0))
        param_name = _nth_positional_param(params, idx, skip_self=skip_self)
        lines.append(
            f"{inner_indent}return {param_name}" if param_name else f"{inner_indent}return None"
        )
    elif behavior == "return_fresh":
        target_cls = spec.get("target_class")
        lines.append(
            f"{inner_indent}return {target_cls}()"
            if target_cls
            else f"{inner_indent}return object()"
        )
    elif behavior == "return_dict":
        lines.append(f"{inner_indent}return {{}}")
    elif behavior == "return_list":
        lines.append(f"{inner_indent}return []")
    elif behavior == "return_tuple":
        lines.append(f"{inner_indent}return ()")
    elif behavior == "return_str":
        lines.append(f"{inner_indent}return ''")
    elif behavior == "return_bool":
        lines.append(f"{inner_indent}return False")
    elif behavior == "return_int":
        lines.append(f"{inner_indent}return 0")
    elif behavior == "return_float":
        lines.append(f"{inner_indent}return 0.0")
    elif behavior == "return_bytes":
        lines.append(f"{inner_indent}return b''")
    elif behavior == "yield_arg_items":
        idx = int(spec.get("arg_index", 0))
        param_name = _nth_positional_param(params, idx, skip_self=skip_self)
        if param_name:
            lines.append(f"{inner_indent}if {param_name} is not None:")
            lines.append(f"{inner_indent}    for _item in {param_name}:")
            lines.append(f"{inner_indent}        yield _item")
        else:
            lines.append(f"{inner_indent}return iter(())")
    elif behavior == "decorator_passthrough":
        param_name = _first_positional_param(params, skip_self=skip_self)
        lines.append(
            f"{inner_indent}return {param_name}" if param_name else f"{inner_indent}return None"
        )
    elif behavior == "decorator_wrapper":
        lines.extend(
            [
                f"{inner_indent}def _decorator(func):",
                f"{inner_indent}    return func",
                f"{inner_indent}return _decorator",
            ]
        )
    elif behavior == "decorator_validator":
        lines.extend(
            [
                f"{inner_indent}def _decorator(func):",
                f"{inner_indent}    return func",
                f"{inner_indent}return _decorator",
            ]
        )
    elif behavior == "decorator_route":
        target_cls = spec.get("target_class")
        arg_expr = f"[{target_cls}()]" if target_cls else "[]"
        lines.extend(
            [
                f"{inner_indent}def _decorator(func):",
                f"{inner_indent}    _route_args = {arg_expr}",
                f"{inner_indent}    _route_kwargs = {{}}",
                f"{inner_indent}    func(*_route_args, **_route_kwargs)",
                f"{inner_indent}    return func",
                f"{inner_indent}return _decorator",
            ]
        )
    elif behavior in {"call_arg", "async_call_arg"}:
        idx = int(spec.get("arg_index", 0))
        param_name = _nth_positional_param(params, idx, skip_self=skip_self)
        if param_name:
            call_expr = (
                f"await {param_name}(*args, **kwargs)"
                if is_async or behavior == "async_call_arg"
                else f"{param_name}(*args, **kwargs)"
            )
            if "*args" not in params:
                call_expr = call_expr.replace("*args, **kwargs", "")
            lines.append(f"{inner_indent}return {call_expr}")
        else:
            lines.append(f"{inner_indent}return None")
    elif behavior == "decorator_callable_class":
        wrapper_cls = spec.get("wrapper_class", "Command")
        lines.extend(
            [
                f"{inner_indent}def _decorator(func):",
                f"{inner_indent}    return {wrapper_cls}(callback=func)",
                f"{inner_indent}return _decorator",
            ]
        )
    elif behavior == "depends":
        param_name = _first_positional_param(params, skip_self=skip_self) or "dependency"
        lines.extend(
            [
                f"{inner_indent}if {param_name} is not None:",
                f"{inner_indent}    return {param_name}()",
                f"{inner_indent}return None",
            ]
        )
    else:
        lines.append(f"{inner_indent}return None")

    return lines


def _render_class_lines(cls_name: str, cls_spec: Dict[str, Any]) -> List[str]:
    bases = cls_spec.get("bases", ())
    base_str = f"({', '.join(bases)})" if bases else ""
    lines = [f"class {cls_name}{base_str}:"]
    body_started = False

    for attr_name, attr_expr in cls_spec.get("attributes", {}).items():
        lines.append(f"    {attr_name} = {attr_expr}")
        body_started = True

    if cls_spec.get("class_getitem"):
        lines.extend(
            [
                "    def __class_getitem__(cls, item):",
                "        return cls",
            ]
        )
        body_started = True

    init_extracted = _extract_init_signature_and_body(cls_spec)
    if init_extracted is not None:
        init_params, init_body = init_extracted
        lines.append(f"    def __init__(self, {init_params}):")
        for line in init_body:
            lines.append(f"        {line}")
        body_started = True

    cm_mode = cls_spec.get("context_manager")
    if cm_mode in {"self", "both"} and "__enter__" not in cls_spec.get("methods", {}):
        lines.extend(
            [
                "    def __enter__(self):",
                "        return self",
                "    def __exit__(self, exc_type=None, exc_val=None, exc_tb=None):",
                "        return False",
            ]
        )
        body_started = True
    if cm_mode in {"async_self", "both"} and "__aenter__" not in cls_spec.get("methods", {}):
        lines.extend(
            [
                "    async def __aenter__(self):",
                "        return self",
                "    async def __aexit__(self, exc_type=None, exc_val=None, exc_tb=None):",
                "        return False",
            ]
        )
        body_started = True

    call_forward = cls_spec.get("call_forward")
    if call_forward and "__call__" not in cls_spec.get("methods", {}):
        lines.extend(
            [
                "    def __call__(self, *args, **kwargs):",
                f"        return self.{call_forward}(*args, **kwargs)",
            ]
        )
        body_started = True

    iterable_expr = cls_spec.get("iterable")
    if iterable_expr and "__iter__" not in cls_spec.get("methods", {}):
        lines.extend(
            [
                "    def __iter__(self):",
                (
                    f"        return iter({iterable_expr})"
                    if iterable_expr != "self"
                    else "        return self"
                ),
                "    def __next__(self):",
                "        return object()",
            ]
        )
        body_started = True

    for prop_name, prop_spec in cls_spec.get("properties", {}).items():
        lines.extend(
            _render_function_lines(prop_name, prop_spec, indent="    ", method_kind="property")
        )
        body_started = True
    for method_name, method_spec in cls_spec.get("methods", {}).items():
        lines.extend(
            _render_function_lines(method_name, method_spec, indent="    ", method_kind="instance")
        )
        body_started = True
    for method_name, method_spec in cls_spec.get("classmethods", {}).items():
        lines.extend(
            _render_function_lines(
                method_name, method_spec, indent="    ", method_kind="classmethod"
            )
        )
        body_started = True
    for method_name, method_spec in cls_spec.get("staticmethods", {}).items():
        lines.extend(
            _render_function_lines(
                method_name, method_spec, indent="    ", method_kind="staticmethod"
            )
        )
        body_started = True

    if not body_started:
        lines.append("    pass")
    return lines


def render_module_stub(module_name: str, spec: ModuleSpec) -> str:
    """Render one Python stub module and validate its syntax with ``ast.parse``."""
    lines: List[str] = [
        '"""Auto-generated third-party framework pointer stub.',
        "",
        f"Module: ``{module_name}``",
        "Generated by ``pyflow.analysis.alias.kcfa.stubs.generator``.",
        '"""',
        "",
    ]

    for imp in spec.imports:
        lines.append(imp)
    if spec.imports:
        lines.append("")

    for local_name, target_mod in sorted(spec.reexports.items()):
        if target_mod == f"{module_name}.{local_name}":
            lines.append(f"from {module_name} import {local_name} as {local_name}")
        elif "." in target_mod:
            pkg, mod = target_mod.rsplit(".", 1)
            lines.append(f"from {pkg} import {mod} as {local_name}")
        else:
            lines.append(f"import {target_mod} as {local_name}")
    if spec.reexports:
        lines.append("")

    for pre in spec.prelude:
        lines.append(pre)
    if spec.prelude:
        lines.append("")

    for cls_name, cls_spec in spec.classes.items():
        lines.extend(_render_class_lines(cls_name, cls_spec))
        lines.append("")

    for func_name, func_spec in spec.functions.items():
        lines.extend(_render_function_lines(func_name, func_spec, indent="", method_kind=None))
        lines.append("")

    for global_name, expr in spec.globals.items():
        lines.append(f"{global_name} = {expr}")
    if spec.globals:
        lines.append("")

    if spec.explicit_all is not None:
        exports = list(spec.explicit_all)
    else:
        exports = [
            *spec.reexports.keys(),
            *(name for name in spec.classes if not name.startswith("_")),
            *(name for name in spec.functions if not name.startswith("_")),
            *(name for name in spec.globals if not name.startswith("_")),
        ]
    seen_exports: Set[str] = set()
    unique_exports = [
        item for item in exports if not (item in seen_exports or seen_exports.add(item))
    ]
    lines.append(f"__all__ = {unique_exports!r}")
    lines.append("")

    source = "\n".join(lines)
    ast.parse(source, filename=f"<{module_name}>")
    try:
        import black

        mode = black.Mode(
            target_versions={black.TargetVersion.PY310},
            line_length=100,
        )
        source = black.format_str(source, mode=mode)
    except ImportError:
        pass
    return source


def _module_target_path(output_dir: Path, mod_name: str, all_modules: Set[str]) -> Path:
    parts = mod_name.split(".")
    is_package = any(other.startswith(f"{mod_name}.") for other in all_modules)
    if is_package:
        return output_dir.joinpath(*parts, "__init__.py")
    return output_dir.joinpath(*parts[:-1], f"{parts[-1]}.py")


def compute_config_digest(config_root: Optional[Path] = None) -> str:
    """Return a deterministic SHA-256 digest of generator, config, and referenced ``.pyi`` inputs."""
    root = Path(config_root) if config_root is not None else DEFAULT_CONFIG_ROOT
    hasher = hashlib.sha256()
    hasher.update(Path(__file__).read_bytes())
    pyi_files: Set[Path] = set()
    for family in ("alias", "taint", "typestate", "nullness", "capability"):
        for path in _iter_spec_files(root / family):
            hasher.update(path.relative_to(root).as_posix().encode("utf-8"))
            raw_bytes = path.read_bytes()
            hasher.update(raw_bytes)
            if family == "alias":
                payload = json.loads(raw_bytes.decode("utf-8"))
                for entry in payload.get("derive_from_pyi", ()):
                    rel = Path(entry["path"])
                    candidate = rel if rel.is_absolute() else DEFAULT_STUBS_SOURCE_ROOT / rel
                    if candidate.is_file():
                        pyi_files.add(candidate)
                    elif candidate.is_dir():
                        pyi_files.update(candidate.rglob("*.pyi"))
    for pyi_path in sorted(pyi_files):
        hasher.update(pyi_path.name.encode("utf-8"))
        hasher.update(pyi_path.read_bytes())
    return hasher.hexdigest()


def generate_framework_stubs(
    output_dir: Optional[Path] = None,
    *,
    config_root: Optional[Path] = None,
    include_sibling_configs: bool = True,
    pyi_roots: Optional[Sequence[Path]] = None,
    clean: bool = True,
) -> Dict[str, Any]:
    """Generate framework Python stubs into ``output_dir`` and write a manifest."""
    target_dir = Path(output_dir) if output_dir is not None else DEFAULT_FRAMEWORKS_STUB_ROOT
    root = Path(config_root) if config_root is not None else DEFAULT_CONFIG_ROOT

    modules = synthesize_framework_modules(
        root,
        include_sibling_configs=include_sibling_configs,
        pyi_roots=pyi_roots,
    )
    all_names = set(modules.keys())

    if clean and target_dir.exists():
        import shutil

        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    written: Dict[str, str] = {}
    for mod_name in sorted(modules):
        rel_target = _module_target_path(target_dir, mod_name, all_names)
        rel_target.parent.mkdir(parents=True, exist_ok=True)
        rendered = render_module_stub(mod_name, modules[mod_name])
        rel_target.write_text(rendered, encoding="utf-8")
        written[mod_name] = rel_target.relative_to(target_dir).as_posix()

    manifest = {
        "schema_version": 1,
        "config_digest": compute_config_digest(root),
        "module_count": len(written),
        "modules": written,
    }
    (target_dir / ".manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def check_framework_stubs_up_to_date(
    output_dir: Optional[Path] = None,
    *,
    config_root: Optional[Path] = None,
) -> bool:
    """Return True when generated stubs on disk match current configs."""
    target_dir = Path(output_dir) if output_dir is not None else DEFAULT_FRAMEWORKS_STUB_ROOT
    manifest_path = target_dir / ".manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if manifest.get("config_digest") != compute_config_digest(config_root):
        return False
    for rel_path in manifest.get("modules", {}).values():
        if not (target_dir / rel_path).is_file():
            return False
    return True


def extract_alias_spec_from_package(
    package_dir: Path,
    package_name: str,
    *,
    include_private: bool = False,
) -> Dict[str, Any]:
    """Extract a draft declarative alias JSON specification from a source/stub tree."""
    pkg_root = Path(package_dir)
    if not pkg_root.is_dir():
        raise FileNotFoundError(f"Package directory not found: {pkg_root}")

    src_entries: List[Tuple[Path, str]] = []
    seen_mods: Set[str] = set()
    for pattern in ("*.pyi", "*.py"):
        for src_file in sorted(pkg_root.rglob(pattern)):
            rel_parts = src_file.relative_to(pkg_root).with_suffix("").parts
            if rel_parts and rel_parts[-1] == "__init__":
                rel_parts = rel_parts[:-1]
            if any(
                not part.isidentifier() or (not include_private and part.startswith("_"))
                for part in rel_parts
            ):
                continue
            mod_name = ".".join((package_name, *rel_parts)) if rel_parts else package_name
            if mod_name in seen_mods:
                continue
            seen_mods.add(mod_name)
            src_entries.append((src_file, mod_name))

    modules_out: Dict[str, Dict[str, Any]] = {}
    for src_file, mod_name in src_entries:
        try:
            spec = load_pyi_module_spec(src_file, mod_name, available_modules=seen_mods)
        except SyntaxError:
            continue
        entry: Dict[str, Any] = {}
        if spec.imports:
            entry["imports"] = spec.imports
        if spec.classes:
            classes_filtered: Dict[str, Any] = {}
            for cname, cdata in spec.classes.items():
                if not include_private and cname.startswith("_"):
                    continue
                methods = cdata.get("methods", {})
                if "__aenter__" in methods:
                    cdata["context_manager"] = "async_self"
                elif "__enter__" in methods:
                    cdata["context_manager"] = "self"
                classes_filtered[cname] = cdata
            if classes_filtered:
                entry["classes"] = classes_filtered
        if spec.functions:
            funcs_filtered = {
                fn: fdata
                for fn, fdata in spec.functions.items()
                if include_private or not fn.startswith("_")
            }
            if funcs_filtered:
                entry["functions"] = funcs_filtered
        modules_out[mod_name] = entry

    return {
        "schema_version": 1,
        "framework": package_name,
        "version": "1.0",
        "description": f"Auto-extracted pointer model draft for {package_name}.",
        "packages": [package_name],
        "derive_from_configs": [],
        "modules": modules_out,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify k-CFA third-party framework stubs."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_FRAMEWORKS_STUB_ROOT)
    parser.add_argument("--config-root", type=Path, default=DEFAULT_CONFIG_ROOT)
    parser.add_argument(
        "--pyi-root",
        action="append",
        dest="pyi_roots",
        type=Path,
        default=None,
        help="Optional .pyi stub directory to synthesize additional modules from.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that generated stubs match the current config specs.",
    )
    parser.add_argument(
        "--extract",
        type=Path,
        default=None,
        help="Optional Python package directory to extract a draft alias JSON spec from.",
    )
    parser.add_argument(
        "--extract-name",
        type=str,
        default=None,
        help="Root package name for --extract (defaults to the directory name).",
    )
    args = parser.parse_args(argv)
    if args.extract is not None:
        pkg_name = args.extract_name or args.extract.name
        payload = extract_alias_spec_from_package(args.extract, pkg_name)
        text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
        if args.output != DEFAULT_FRAMEWORKS_STUB_ROOT:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text)
        return 0
    if args.check:
        ok = check_framework_stubs_up_to_date(args.output, config_root=args.config_root)
        return 0 if ok else 1
    manifest = generate_framework_stubs(
        args.output,
        config_root=args.config_root,
        pyi_roots=args.pyi_roots,
    )
    print(f"Generated {manifest['module_count']} framework stub modules into {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
