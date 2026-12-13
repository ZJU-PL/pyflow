"""Function definitions, class definitions, annotations, decorators, and imports."""

from __future__ import annotations

import ast
import copy
import logging
from typing import List, Optional, Set, Tuple, TYPE_CHECKING

from pyflow.analysis.alias.kcfa.ir.ir_statements import (
    IRAssign,
    IRClass,
    IRFunc,
    IRImport,
    IRModule,
)

from ..constraints import (
    AllocConstraint,
    CallConstraint,
    Constraint,
    CopyConstraint,
    LoadConstraint,
    SemanticGapConstraint,
    StoreConstraint,
)
from ..context import CallSite
from ..heap_model import attr, dict_keys, elem, key
from ..object import AllocKind, AllocSite
from ..stable_key import stable_token
from ..variable import Variable

logger = logging.getLogger(__name__)


class _DefinitionsTranslationMixin:
    """Function definitions, class definitions, annotations, decorators, and imports."""

    _DESCRIPTOR_DECORATORS = frozenset({"staticmethod", "classmethod", "property"})

    def _translate_function_def(self, stmt: IRFunc) -> Tuple[Variable, List["Constraint"]]:
        """Translate function definition: allocate function object."""
        constraints = []
        self._local_vars.setdefault(stmt, set()).update(stmt.get_arg_names())
        if isinstance(self._current_scope, IRClass):
            self._local_vars.setdefault(self._current_scope, set()).add(stmt.name)
        elif isinstance(self._current_scope, IRFunc) and (
            stmt.name not in self._current_scope.get_global_vars()
            and stmt.name not in self._current_scope.get_nonlocal_vars()
        ):
            self._register_local_var(stmt.name)

        func_var = self._make_variable(stmt.name, for_store=True)
        non_descriptor_decorators = [
            expr
            for expr in (getattr(stmt, "decorator_list", ()) or ())
            if not (isinstance(expr, ast.Name) and expr.id in self._DESCRIPTOR_DECORATORS)
            and not (
                isinstance(expr, ast.Attribute) and expr.attr in {"setter", "getter", "deleter"}
            )
        ]
        if (
            isinstance(self._current_scope, IRClass)
            and (not stmt.is_static_method)
            and not non_descriptor_decorators
        ):
            func_alloc = AllocSite.from_ir_node(stmt, AllocKind.METHOD)
        else:
            func_alloc = AllocSite.from_ir_node(stmt, AllocKind.FUNCTION)
        target_alloc_var = (
            self._make_variable(f"$func_raw@{stable_token(stmt)}")
            if non_descriptor_decorators
            else func_var
        )
        constraints.append(AllocConstraint(target=target_alloc_var, alloc_site=func_alloc))
        constraints.extend(self._function_annotations(stmt, target_alloc_var))

        type_params = getattr(getattr(stmt, "stmt", None), "type_params", ())
        if type_params:
            type_params_var = self._make_variable(f"$function_type_params@{stable_token(stmt)}")
            type_params_site = IRAssign(
                ast.Assign(
                    targets=[ast.Name(id=type_params_var.name, ctx=ast.Store())],
                    value=ast.Constant(value=None),
                )
            )
            constraints.append(
                AllocConstraint(
                    target=type_params_var,
                    alloc_site=AllocSite.from_ir_node(type_params_site, AllocKind.TUPLE),
                )
            )
            type_parameter_variables = {}

            def type_parameter_value(expression, suffix):
                if isinstance(expression, ast.Name):
                    return type_parameter_variables.get(expression.id) or self._make_variable(
                        expression.id
                    )
                variable = self._make_variable(
                    f"$function_type_metadata@{stable_token(stmt)}_{suffix}"
                )
                assign = IRAssign(
                    ast.Assign(
                        targets=[ast.Name(id=variable.name, ctx=ast.Store())],
                        value=copy.deepcopy(expression),
                    )
                )
                kind = (
                    AllocKind.CONSTANT if isinstance(expression, ast.Constant) else AllocKind.OBJECT
                )
                constraints.append(
                    AllocConstraint(
                        target=variable,
                        alloc_site=AllocSite.from_ir_node(assign, kind),
                    )
                )
                return variable

            for index, parameter in enumerate(type_params):
                parameter_var = self._make_variable(
                    f"$function_type_param@{stable_token(stmt)}_{index}"
                )
                parameter_site = IRAssign(
                    ast.Assign(
                        targets=[ast.Name(id=parameter_var.name, ctx=ast.Store())],
                        value=ast.Constant(value=None),
                    )
                )
                constraints.append(
                    AllocConstraint(
                        target=parameter_var,
                        alloc_site=AllocSite.from_ir_node(parameter_site, AllocKind.OBJECT),
                    )
                )
                type_parameter_variables[parameter.name] = parameter_var
                constraints.extend(
                    [
                        StoreConstraint(
                            base=type_params_var,
                            field=key(index),
                            source=parameter_var,
                        ),
                        StoreConstraint(
                            base=type_params_var,
                            field=elem(),
                            source=parameter_var,
                        ),
                    ]
                )
                bound = getattr(parameter, "bound", None)
                if isinstance(bound, ast.Tuple):
                    constraints_var = self._make_variable(
                        f"$function_type_constraints@{stable_token(stmt)}_{index}"
                    )
                    constraints_site = IRAssign(
                        ast.Assign(
                            targets=[ast.Name(id=constraints_var.name, ctx=ast.Store())],
                            value=ast.Constant(value=None),
                        )
                    )
                    constraints.append(
                        AllocConstraint(
                            target=constraints_var,
                            alloc_site=AllocSite.from_ir_node(constraints_site, AllocKind.TUPLE),
                        )
                    )
                    for constraint_index, expression in enumerate(bound.elts):
                        value_var = type_parameter_value(expression, f"{index}_{constraint_index}")
                        constraints.extend(
                            [
                                StoreConstraint(
                                    base=constraints_var,
                                    field=key(constraint_index),
                                    source=value_var,
                                ),
                                StoreConstraint(
                                    base=constraints_var,
                                    field=elem(),
                                    source=value_var,
                                ),
                            ]
                        )
                    constraints.append(
                        StoreConstraint(
                            base=parameter_var,
                            field=attr("__constraints__"),
                            source=constraints_var,
                        )
                    )
                elif bound is not None:
                    constraints.append(
                        StoreConstraint(
                            base=parameter_var,
                            field=attr("__bound__"),
                            source=type_parameter_value(bound, f"{index}_bound"),
                        )
                    )
                default_value = getattr(parameter, "default_value", None)
                if default_value is not None:
                    constraints.append(
                        StoreConstraint(
                            base=parameter_var,
                            field=attr("__default__"),
                            source=type_parameter_value(default_value, f"{index}_default"),
                        )
                    )
            constraints.append(
                StoreConstraint(
                    base=target_alloc_var,
                    field=attr("__type_params__"),
                    source=type_params_var,
                )
            )

        if hasattr(stmt, "decorator_list") and stmt.decorator_list:
            current_var = self._apply_decorators(
                stmt.decorator_list,
                target_alloc_var,
                stmt.name,
                stmt,
                constraints,
                skip_descriptors=not non_descriptor_decorators,
            )
            # Rebind function name to final decorated result
            constraints.append(CopyConstraint(source=current_var, target=func_var))

        # for fields of class, we need to store the value to the class
        if (
            isinstance(self._current_scope, IRClass) and not func_var.is_temporary
        ):  # only store the field if it is not a temporary variable
            self.used_variables.append(func_var)

        return func_var, constraints

    def _annotation_value_var(
        self,
        annotation: Optional[ast.expr],
        token: str,
        index: int,
        constraints: List["Constraint"],
    ) -> "Variable":
        """Resolve an annotation expression to its variable or synthetic allocation."""
        if isinstance(annotation, ast.Name):
            return self._make_variable(annotation.id)
        value_name = f"$annotation_value@{token}@{index}"
        value_var = self._make_variable(value_name)
        if isinstance(annotation, ast.Constant):
            value_stmt = IRAssign(
                ast.Assign(
                    targets=[ast.Name(id=value_name, ctx=ast.Store())],
                    value=annotation,
                )
            )
            constraints.append(
                AllocConstraint(
                    target=value_var,
                    alloc_site=AllocSite.from_ir_node(value_stmt, AllocKind.CONSTANT),
                )
            )
            return value_var
        value_stmt = IRAssign(
            ast.Assign(
                targets=[ast.Name(id=value_name, ctx=ast.Store())],
                value=ast.Constant(value=None),
            )
        )
        constraints.append(
            AllocConstraint(
                target=value_var,
                alloc_site=AllocSite.from_ir_node(value_stmt, AllocKind.UNKNOWN),
            )
        )
        return value_var

    def _function_annotations(self, ir_fn: "IRFunc", func_var: "Variable") -> List["Constraint"]:
        """Expose a function's parameter and return annotations through ``__annotations__``."""
        fn_ast = getattr(ir_fn, "stmt", None)
        if not isinstance(fn_ast, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return []
        entries: List[Tuple[str, ast.expr]] = []
        args_node = fn_ast.args
        for arg in (
            *(getattr(args_node, "posonlyargs", ()) or ()),
            *args_node.args,
            *args_node.kwonlyargs,
        ):
            if arg.annotation is not None:
                entries.append((arg.arg, arg.annotation))
        if args_node.vararg is not None and args_node.vararg.annotation is not None:
            entries.append((args_node.vararg.arg, args_node.vararg.annotation))
        if args_node.kwarg is not None and args_node.kwarg.annotation is not None:
            entries.append((args_node.kwarg.arg, args_node.kwarg.annotation))
        if fn_ast.returns is not None:
            entries.append(("return", fn_ast.returns))
        if not entries:
            return []
        constraints: List["Constraint"] = []
        token = f"fn_{stable_token(ir_fn)}"
        annotations_var = self._make_variable(f"$func_annotations@{token}")
        ann_site = IRAssign(
            ast.Assign(
                targets=[ast.Name(id=annotations_var.name, ctx=ast.Store())],
                value=ast.Dict(keys=[], values=[]),
            )
        )
        constraints.append(
            AllocConstraint(
                target=annotations_var,
                alloc_site=AllocSite.from_ir_node(ann_site, AllocKind.DICT),
            )
        )
        for index, (name, ann_expr) in enumerate(entries):
            key_name = f"$annotation_key@{token}@{index}"
            key_var = self._make_variable(key_name)
            key_stmt = IRAssign(
                ast.Assign(
                    targets=[ast.Name(id=key_name, ctx=ast.Store())],
                    value=ast.Constant(value=name),
                )
            )
            constraints.append(
                AllocConstraint(
                    target=key_var,
                    alloc_site=AllocSite.from_ir_node(key_stmt, AllocKind.CONSTANT),
                )
            )
            constraints.append(
                StoreConstraint(base=annotations_var, field=dict_keys(), source=key_var)
            )
            value_var = self._annotation_value_var(ann_expr, token, index, constraints)
            constraints.append(
                StoreConstraint(base=annotations_var, field=key(name), source=value_var)
            )
            constraints.append(
                StoreConstraint(base=annotations_var, field=elem(), source=value_var)
            )
        constraints.append(
            StoreConstraint(base=func_var, field=attr("__annotations__"), source=annotations_var)
        )
        return constraints

    def _class_annotations(self, ir_cls: "IRClass", class_var: "Variable") -> List["Constraint"]:
        """Expose a class's annotated field names and values through ``__annotations__``.

        ``dataclasses``, ``attrs`` and friends read ``cls.__annotations__`` to
        discover fields; without it the dataclass stub generated an empty
        ``__init__`` and every user dataclass lost its attributes.
        """
        body = getattr(getattr(ir_cls, "stmt", None), "body", ()) or ()
        entries = [
            (node.target.id, node.annotation)
            for node in body
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        ]
        if not entries:
            return []
        constraints: List["Constraint"] = []
        token = stable_token(ir_cls)
        annotations_var = self._make_variable(f"$class_annotations@{token}")
        constraints.append(
            AllocConstraint(
                target=annotations_var,
                alloc_site=AllocSite(stmt=ir_cls, kind=AllocKind.DICT),
            )
        )
        for index, (name, ann_expr) in enumerate(entries):
            key_name = f"$annotation_key@{token}@{index}"
            key_var = self._make_variable(key_name)
            key_stmt = IRAssign(
                ast.Assign(
                    targets=[ast.Name(id=key_name, ctx=ast.Store())],
                    value=ast.Constant(value=name),
                )
            )
            constraints.append(
                AllocConstraint(
                    target=key_var,
                    alloc_site=AllocSite.from_ir_node(key_stmt, AllocKind.CONSTANT),
                )
            )
            constraints.append(
                StoreConstraint(base=annotations_var, field=dict_keys(), source=key_var)
            )
            value_var = self._annotation_value_var(ann_expr, token, index, constraints)
            constraints.append(
                StoreConstraint(base=annotations_var, field=key(name), source=value_var)
            )
            constraints.append(
                StoreConstraint(base=annotations_var, field=elem(), source=value_var)
            )
        constraints.append(
            StoreConstraint(base=class_var, field=attr("__annotations__"), source=annotations_var)
        )
        return constraints

    def _apply_decorators(
        self,
        decorators,
        current_var: "Variable",
        owner_name: str,
        site_stmt,
        constraints: List["Constraint"],
        *,
        skip_descriptors: bool,
    ) -> "Variable":
        """Bind ``name`` to ``decorator_n(...decorator_0(name))``.

        Handles bare decorators, attribute decorators (``@obj.hook``) and
        decorator *factories* (``@dataclass(slots=True)``, ``@app.route("/")``)
        for both functions and classes.  Keyword arguments are forwarded: they
        were previously dropped, so ``@dataclass(slots=True)`` called the
        factory with no arguments.
        """
        for index, decorator_expr in enumerate(reversed(list(decorators))):
            if isinstance(decorator_expr, ast.Attribute) and decorator_expr.attr in {
                "setter",
                "getter",
                "deleter",
            }:
                # The property object is not a first-class abstract object in
                # the heap model.  The class namespace already joins the getter
                # and setter functions under the same name; treating
                # ``@v.setter`` as a call only produced an unresolved callee.
                continue
            if (
                skip_descriptors
                and isinstance(decorator_expr, ast.Name)
                and decorator_expr.id in self._DESCRIPTOR_DECORATORS
            ):
                # IRFunc records these descriptor semantics explicitly.
                # Reapplying them as unresolved global calls loses the method.
                continue
            call = decorator_expr if isinstance(decorator_expr, ast.Call) else None
            callee_expr = call.func if call is not None else decorator_expr
            decorator_var = self._decorator_callee(callee_expr, owner_name, index, constraints)
            if call is not None:
                args = tuple(
                    self._decorator_argument(
                        value, owner_name, index, position, constraints, site_stmt=site_stmt
                    )
                    for position, value in enumerate(call.args)
                )
                kwargs = tuple(
                    (
                        keyword.arg,
                        self._decorator_argument(
                            keyword.value,
                            owner_name,
                            index,
                            position,
                            constraints,
                            site_stmt=site_stmt,
                        ),
                    )
                    for position, keyword in enumerate(call.keywords)
                    if keyword.arg is not None
                )
                factory_var = self._make_variable(
                    f"$decorator_{owner_name}@{stable_token(site_stmt)}_{index}"
                )
                constraints.append(
                    CallConstraint(
                        callee=decorator_var,
                        args=args,
                        kwargs=kwargs,
                        target=factory_var,
                        call_site=CallSite(
                            statement=site_stmt,
                            scope_name=self._get_current_scope_label(),
                            index=index * 2,
                        ),
                    )
                )
                decorator_var = factory_var
            tag = "decorated" if call is not None else "bare_decorated"
            result_var = self._make_variable(
                f"${owner_name}_{tag}@{stable_token(site_stmt)}_{index}"
            )
            constraints.append(
                CallConstraint(
                    callee=decorator_var,
                    args=(current_var,),
                    kwargs=(),
                    target=result_var,
                    call_site=CallSite(
                        statement=site_stmt,
                        scope_name=self._get_current_scope_label(),
                        index=index * 2 + 1,
                    ),
                )
            )
            current_var = result_var
        return current_var

    def _decorator_callee(
        self, expr, owner_name: str, index: int, constraints: List["Constraint"], depth: int = 0
    ) -> "Variable":
        """Resolve the callable part of a decorator expression."""
        if isinstance(expr, ast.Name):
            return self._make_variable(expr.id)
        suffix = f"_{depth}" if depth else ""
        target = self._make_variable(f"$decorator_factory_{owner_name}_{index}{suffix}")
        if isinstance(expr, ast.Attribute):
            obj_var = self._decorator_callee(
                expr.value, owner_name, index, constraints, depth=depth + 1
            )
            constraints.append(LoadConstraint(base=obj_var, field=attr(expr.attr), target=target))
        return target

    def _decorator_argument(
        self,
        expr,
        owner_name: str,
        index: int,
        position: int,
        constraints: List["Constraint"],
        depth: int = 0,
        *,
        site_stmt=None,
    ) -> "Variable":
        """Resolve one decorator-factory argument."""
        if isinstance(expr, ast.Name):
            return self._make_variable(expr.id)
        suffix = f"_{depth}" if depth else ""
        stmt_tok = f"@{stable_token(site_stmt)}" if site_stmt is not None else ""
        name = f"$decorator_arg_{owner_name}{stmt_tok}_{index}_{position}{suffix}"
        var = self._make_variable(name)
        if isinstance(expr, ast.Constant):
            assignment = ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=expr)
            const_alloc = AllocSite.from_ir_node(IRAssign(assignment), AllocKind.CONSTANT)
            constraints.append(AllocConstraint(target=var, alloc_site=const_alloc))
        elif isinstance(expr, ast.Attribute):
            obj_var = self._decorator_argument(
                expr.value,
                owner_name,
                index,
                position,
                constraints,
                depth=depth + 1,
                site_stmt=site_stmt,
            )
            constraints.append(LoadConstraint(base=obj_var, field=attr(expr.attr), target=var))
        elif isinstance(expr, ast.Call):
            callee_var = self._decorator_argument(
                expr.func,
                owner_name,
                index,
                position,
                constraints,
                depth=depth + 1,
                site_stmt=site_stmt,
            )
            sub_args = tuple(
                self._decorator_argument(
                    arg,
                    owner_name,
                    index,
                    position * 16 + sub_i + 1,
                    constraints,
                    depth=depth + 1,
                    site_stmt=site_stmt,
                )
                for sub_i, arg in enumerate(expr.args)
            )
            sub_kwargs = tuple(
                (
                    kw.arg,
                    self._decorator_argument(
                        kw.value,
                        owner_name,
                        index,
                        position * 16 + len(expr.args) + kw_i + 1,
                        constraints,
                        depth=depth + 1,
                        site_stmt=site_stmt,
                    ),
                )
                for kw_i, kw in enumerate(expr.keywords)
            )
            call_stmt = site_stmt if site_stmt is not None else self._current_scope
            constraints.append(
                CallConstraint(
                    callee=callee_var,
                    args=sub_args,
                    kwargs=sub_kwargs,
                    target=var,
                    call_site=CallSite(
                        statement=call_stmt,
                        scope_name=self._get_current_scope_label(),
                        index=100 + index * 32 + position * 4 + depth,
                    ),
                )
            )
        elif isinstance(expr, (ast.List, ast.Tuple)):
            alloc_kind = AllocKind.LIST if isinstance(expr, ast.List) else AllocKind.TUPLE
            assign = IRAssign(
                ast.Assign(
                    targets=[ast.Name(id=name, ctx=ast.Store())],
                    value=ast.Constant(value=None),
                )
            )
            constraints.append(
                AllocConstraint(target=var, alloc_site=AllocSite.from_ir_node(assign, alloc_kind))
            )
            for elt_i, elt in enumerate(expr.elts):
                elt_var = self._decorator_argument(
                    elt,
                    owner_name,
                    index,
                    position * 16 + elt_i + 1,
                    constraints,
                    depth=depth + 1,
                    site_stmt=site_stmt,
                )
                constraints.append(StoreConstraint(base=var, field=key(elt_i), source=elt_var))
                constraints.append(StoreConstraint(base=var, field=elem(), source=elt_var))
        return var

    def _is_dataclass_decorator(self, expr: ast.expr) -> bool:
        """Recognize the class-preserving ``dataclasses.dataclass`` decorator."""
        if isinstance(expr, ast.Call):
            expr = expr.func
        if isinstance(expr, ast.Name):
            return (
                expr.id == "dataclass"
                or self._import_aliases.get(expr.id) == "dataclasses.dataclass"
            )
        if isinstance(expr, ast.Attribute):
            return expr.attr == "dataclass"
        return False

    def _translate_class_def(self, ir_cls: IRClass) -> Tuple[Variable, List["Constraint"]]:
        """Translate class definition: allocate class object and bind methods."""
        constraints = []

        # A class statement binds its name in the surrounding lexical scope.
        # Register it before resolving the class variable so nested classes use
        # local/cell bindings rather than being forced into module globals.
        self._register_local_var(ir_cls.name)

        base_variables = []
        for base in ir_cls.get_bases():
            if isinstance(base, ast.Name):
                base_variables.append(self._make_variable(base.id))
            elif isinstance(base, ast.Starred):
                if isinstance(base.value, ast.Name):
                    elem_var = self._make_variable(
                        f"$class_base_elem@{stable_token(ir_cls)}@{len(base_variables)}"
                    )
                    constraints.append(
                        LoadConstraint(
                            base=self._make_variable(base.value.id),
                            field=elem(),
                            target=elem_var,
                        )
                    )
                    base_variables.append(elem_var)
                constraints.append(
                    SemanticGapConstraint(
                        kind="starred_class_base",
                        message=("starred class base was not expanded: " f"{ast.unparse(base)}"),
                    )
                )
        self._class_base_variables[ir_cls] = tuple(base_variables)

        metaclass_variables = []
        class_keyword_variables = []
        for keyword in ir_cls.keywords:
            if isinstance(keyword.value, ast.Name):
                keyword_var = self._make_variable(keyword.value.id)
            elif isinstance(keyword.value, ast.Constant):
                keyword_name = f"$class_keyword@{stable_token(ir_cls)}@{keyword.arg}"
                keyword_var = self._make_variable(keyword_name)
                assignment = ast.Assign(
                    targets=[ast.Name(id=keyword_name, ctx=ast.Store())],
                    value=keyword.value,
                )
                constraints.append(
                    AllocConstraint(
                        target=keyword_var,
                        alloc_site=AllocSite.from_ir_node(IRAssign(assignment), AllocKind.CONSTANT),
                    )
                )
            else:
                continue
            if keyword.arg == "metaclass":
                metaclass_variables.append(keyword_var)
            else:
                class_keyword_variables.append((keyword.arg, keyword_var))
        self._class_metaclass_variables[ir_cls] = tuple(metaclass_variables)
        self._class_keyword_variables[ir_cls] = tuple(class_keyword_variables)

        class_alloc = AllocSite.from_ir_node(ir_cls, AllocKind.CLASS)
        class_var = self._make_variable(ir_cls.name, for_store=True)
        raw_class_var = self._make_variable(f"$class_result@{stable_token(ir_cls)}")
        constraints.append(AllocConstraint(target=raw_class_var, alloc_site=class_alloc))

        # ``@dataclass`` is a class-preserving decorator.  The stub models it
        # with a conditional return (``wrap(cls) if cls is not None else wrap``),
        # and the flow-insensitive IR merges both branches.  The class binding
        # therefore also acquired the ``wrap`` function, so ``D(a)`` could call
        # ``wrap`` and leak constructor arguments into the class-call result.
        # Run the decorator for its side effects on the class object, but keep
        # the original class as the bound value.
        decorators = list(ir_cls.decorator_list)
        dataclass_decorators = [d for d in decorators if self._is_dataclass_decorator(d)]
        other_decorators = [d for d in decorators if d not in dataclass_decorators]
        current_var = raw_class_var
        constraints.extend(self._class_annotations(ir_cls, raw_class_var))
        for decorator in dataclass_decorators:
            self._apply_decorators(
                [decorator],
                current_var,
                ir_cls.name,
                ir_cls,
                constraints,
                skip_descriptors=False,
            )
        current_var = self._apply_decorators(
            other_decorators,
            current_var,
            ir_cls.name,
            ir_cls,
            constraints,
            skip_descriptors=False,
        )
        constraints.append(CopyConstraint(source=current_var, target=class_var))

        # TODO [CRITICAL] the method of treating inheritances is totally wrong, we should use the class hierarchy manager to handle this.
        """
        for base_name in ir_cls.get_bases():
            if not isinstance(base_name, ast.Name):
                continue # TODO resolve the base name in detail
            
            base_var = self._make_variable(base_name.id)
            constraints.append(StoreConstraint(
                base=class_var,
                field=attr("__bases__"),
                source=base_var
            ))
        """

        # for fields of class, we need to store the value to the class
        if (
            isinstance(self._current_scope, IRClass) and not class_var.is_temporary
        ):  # only store the field if it is not a temporary variable
            self.used_variables.append(class_var)

        return class_var, constraints

    def _enclosing_module(self) -> Optional["IRModule"]:
        """Return the module containing the scope currently being translated."""
        scope = self._current_scope
        seen = set()
        while scope is not None and not isinstance(scope, IRModule):
            if scope in seen:
                return None
            seen.add(scope)
            scope = getattr(self.scope_manager, "father", {}).get(scope)
        return scope

    def _collect_star_export_names(
        self, module_ir: "IRModule", visited: Optional[Set["IRModule"]] = None
    ) -> Set[str]:
        """Collect public export names from ``module_ir`` including transitive ``*`` re-exports."""
        if visited is None:
            visited = set()
        if module_ir in visited:
            return set()
        visited.add(module_ir)
        exported: Set[str] = set()
        graph = self.scope_manager.get_module_graph() if self.scope_manager is not None else None
        for statement in self.scope_manager.get_ir(module_ir, "ir") or ():
            if isinstance(statement, (IRClass, IRFunc)):
                exported.add(statement.name)
            elif isinstance(statement, IRImport):
                if getattr(statement, "name", None) == "*":
                    if graph is not None:
                        sub_mod = graph.get_succ_module(module_ir, statement)
                        if sub_mod is not None:
                            exported.update(self._collect_star_export_names(sub_mod, visited))
                else:
                    exported.update(name for name in statement.get_stores() if name and name != "*")
            else:
                exported.update(statement.get_stores())
        return {
            name for name in exported if name and name.isidentifier() and not name.startswith("_")
        }

    def _translate_import(self, stmt: IRImport) -> List["Constraint"]:
        """Translate import statement with transitive analysis."""
        constraints = []
        import_node = stmt.stmt
        if isinstance(import_node, ast.ImportFrom):
            prefix = import_node.module or ""
            for alias in import_node.names:
                local = alias.asname or alias.name
                self._import_aliases[local] = f"{prefix}.{alias.name}".lstrip(".")
        elif isinstance(import_node, ast.Import):
            for alias in import_node.names:
                local = alias.asname or alias.name.split(".", 1)[0]
                self._import_aliases[local] = alias.name

        # Import resolution always happens in the namespace of the containing
        # module, even when the statement itself appears inside a function or
        # class body.
        module_scope = self._enclosing_module() or self._current_scope
        module_ir = self.scope_manager.get_module_graph().get_succ_module(module_scope, stmt)
        if module_ir is None:
            # Preserve the import's canonical identity even when source is not
            # available. Anonymous UNKNOWN objects make external APIs vanish
            # after aliases and field loads.
            alloc_site = AllocSite.from_ir_node(stmt, AllocKind.NATIVE)
        else:
            alloc_site = AllocSite.from_ir_node(stmt, AllocKind.MODULE)

        if isinstance(stmt.stmt, ast.ImportFrom) and stmt.name == "*":
            module_var = self._make_variable(f"$import_module@{stable_token(stmt)}")
            constraints.append(AllocConstraint(target=module_var, alloc_site=alloc_site))
            if module_ir is None:
                constraints.append(
                    SemanticGapConstraint(
                        kind="import_star",
                        message=(
                            "star import from an unresolved module was not expanded: "
                            f"{stmt.module or ''}"
                        ),
                    )
                )
            else:
                exported = self._collect_star_export_names(module_ir)
                for exported_name in sorted(exported):
                    local_var = self._make_variable(exported_name, for_store=True)
                    constraints.append(
                        LoadConstraint(
                            base=module_var,
                            field=attr(exported_name),
                            target=local_var,
                        )
                    )
            return constraints

        # ``from pkg import submodule`` and ``from . import views`` resolve to
        # the submodule itself.  Binding that module directly avoids looking
        # up an attribute that only exists as a file on disk.
        if (
            module_ir is not None
            and isinstance(stmt.stmt, ast.ImportFrom)
            and stmt.name
            and module_ir.get_qualname() != (stmt.module or "")
            and module_ir.get_qualname().rsplit(".", 1)[-1] == stmt.name
        ):
            local_var = self._make_variable(stmt.asname or stmt.name, for_store=True)
            constraints.append(AllocConstraint(target=local_var, alloc_site=alloc_site))
            if (
                isinstance(self._current_scope, IRClass) and not local_var.is_temporary
            ):  # only store the field to the class if it is not a temporary variable
                self.used_variables.append(local_var)
            return constraints

        # allocate the module variable
        if stmt.module is None:
            if stmt.asname is None:
                local_var = self._make_variable(stmt.name, for_store=True)
            else:
                local_var = self._make_variable(stmt.asname, for_store=True)
            constraints.append(AllocConstraint(target=local_var, alloc_site=alloc_site))
        elif stmt.asname is None:
            module_name = stmt.module or ""
            # ``from pkg import pkg`` (and relative forms such as
            # ``from ._impl import _impl``) otherwise bind the module object to
            # the very variable used as the attribute-load base.  Every load
            # then feeds its own result back into the base, and unresolved
            # native access paths grow without bound.  Use a synthetic base so
            # the imported name cannot alias the module binding.
            if (
                not module_name
                or module_name == stmt.name
                or module_name in self._active_ssa_eligible
            ):
                module_var = self._make_variable(f"$import_module@{stable_token(stmt)}")
            else:
                module_var = self._make_variable(module_name)
            constraints.append(AllocConstraint(target=module_var, alloc_site=alloc_site))
            local_var = self._make_variable(stmt.name, for_store=True)
            constraints.append(
                LoadConstraint(base=module_var, field=attr(stmt.name), target=local_var)
            )
        else:
            module_name = stmt.module or ""
            if module_name in self._active_ssa_eligible:
                module_var = self._make_variable(f"$import_module@{stable_token(stmt)}")
            else:
                module_var = self._make_variable(stmt.module)
            constraints.append(AllocConstraint(target=module_var, alloc_site=alloc_site))
            local_var = self._make_variable(stmt.asname, for_store=True)
            constraints.append(
                LoadConstraint(base=module_var, field=attr(stmt.name), target=local_var)
            )

        # for fields of class, we need to store the value to the class
        if (
            isinstance(self._current_scope, IRClass) and not local_var.is_temporary
        ):  # only store the field to the class if it is not a temporary variable
            self.used_variables.append(local_var)

        return constraints
