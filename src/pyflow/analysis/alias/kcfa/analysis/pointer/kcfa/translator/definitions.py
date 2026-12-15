"""AST-free canonical function, class, annotation, decorator, and import translation (Phase D)."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Set, Tuple

from pyflow.ir.canonical import (
    Annotate,
    ConstOperand,
    IRScopeGraph,
    ImportModule,
    MakeClass,
    MakeFunc,
    Operand,
    Reg,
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
    """AST-free canonical translation for ``MakeFunc``, ``MakeClass``, and ``ImportModule``."""

    def _translate_make_func(self, instr: MakeFunc) -> List[Constraint]:
        constraints: List[Constraint] = []
        sub_graph = self._subscope_graphs.get(instr.scope_qualname)
        if sub_graph is None:
            return constraints

        g = self._current_graph
        target_var = self._var_from_reg(instr.target)
        self._register_local_var(target_var)
        self._local_vars.setdefault(sub_graph, set()).update(sub_graph.lexical.arg_names)

        is_method = (
            g is not None
            and g.lexical.kind == "class"
            and not (sub_graph.func_meta and sub_graph.func_meta.is_lambda)
            and not sub_graph.is_static_method
            and not instr.decorators
        )
        alloc_kind = AllocKind.METHOD if is_method else AllocKind.FUNCTION
        func_alloc = AllocSite.from_ir_node(sub_graph, alloc_kind)
        raw_var = (
            self._make_variable(f"$func_raw@{stable_token(instr)}")
            if instr.decorators
            else target_var
        )
        constraints.append(AllocConstraint(target=raw_var, alloc_site=func_alloc))
        constraints.extend(self._function_annotations(sub_graph, raw_var, instr))

        if instr.type_param_values:
            constraints.extend(
                self._emit_type_params_attr(
                    instr.type_param_values,
                    raw_var,
                    instr,
                    f"$function_type_params@{stable_token(instr)}",
                    "func-type-params",
                )
            )

        if instr.decorators:
            decorated_var = self._apply_decorators(
                instr.decorators,
                raw_var,
                sub_graph.name,
                instr,
                constraints,
                site_node=sub_graph,
            )
            constraints.append(CopyConstraint(source=decorated_var, target=target_var))

        self._record_class_member_var(target_var)
        return constraints

    def _emit_type_params_attr(
        self,
        tp_operands: Tuple[Operand, ...],
        owner_var: Variable,
        site_instr: object,
        var_name: str,
        alloc_tag: str,
    ) -> List[Constraint]:
        constraints: List[Constraint] = []
        type_params_var = self._make_variable(var_name)
        constraints.append(
            AllocConstraint(
                target=type_params_var,
                alloc_site=AllocSite.synthetic(
                    AllocKind.TUPLE,
                    (alloc_tag, stable_token(site_instr)),
                    site=site_instr,
                    literal_length=len(tp_operands),
                    positions_complete=True,
                ),
            )
        )
        for index, tp_op in enumerate(tp_operands):
            tp_var = self._operand_var(tp_op, constraints, site_instr, f"tp{index}")
            constraints.extend(
                [
                    StoreConstraint(base=type_params_var, field=key(index), source=tp_var),
                    StoreConstraint(base=type_params_var, field=elem(), source=tp_var),
                ]
            )
        constraints.append(
            StoreConstraint(base=owner_var, field=attr("__type_params__"), source=type_params_var)
        )
        return constraints

    def _function_annotations(
        self, sub_graph: IRScopeGraph, func_var: Variable, site_instr: MakeFunc
    ) -> List[Constraint]:
        meta = sub_graph.func_meta
        if meta is None:
            return []
        entries: List[Tuple[str, Operand]] = [
            (param.name, param.annotation) for param in meta.params if param.annotation is not None
        ]
        if meta.return_annotation is not None:
            entries.append(("return", meta.return_annotation))
        if not entries:
            return []

        constraints: List[Constraint] = []
        token = f"fn_{stable_token(sub_graph)}"
        annotations_var = self._make_variable(f"$func_annotations@{token}")
        constraints.append(
            AllocConstraint(
                target=annotations_var,
                alloc_site=AllocSite.synthetic(
                    AllocKind.DICT,
                    ("func-annotations", token),
                    site=sub_graph,
                    positions_complete=True,
                    literal_keys=tuple(name for name, _ in entries),
                ),
            )
        )
        for index, (name, ann_op) in enumerate(entries):
            key_name = f"$annotation_key@{token}@{index}"
            key_var = self._make_variable(key_name)
            constraints.extend(
                [
                    AllocConstraint(
                        target=key_var,
                        alloc_site=AllocSite.constant(name, token=key_name, site=sub_graph),
                    ),
                    StoreConstraint(base=annotations_var, field=dict_keys(), source=key_var),
                ]
            )
            value_var = self._operand_var(ann_op, constraints, site_instr, f"fann{index}")
            constraints.extend(
                [
                    StoreConstraint(base=annotations_var, field=key(name), source=value_var),
                    StoreConstraint(base=annotations_var, field=elem(), source=value_var),
                ]
            )
        constraints.append(
            StoreConstraint(base=func_var, field=attr("__annotations__"), source=annotations_var)
        )
        return constraints

    def _annotation_value_in_enclosing_scope(
        self,
        ann_op: Optional[Operand],
        token: str,
        index: int,
        constraints: List[Constraint],
        sub_graph: IRScopeGraph,
    ) -> Variable:
        if isinstance(ann_op, Reg) and ann_op.name.isidentifier():
            return self._make_variable(ann_op.name)
        value_name = f"$annotation_value@{token}@{index}"
        value_var = self._make_variable(value_name)
        if isinstance(ann_op, ConstOperand):
            constraints.append(
                AllocConstraint(
                    target=value_var,
                    alloc_site=AllocSite.constant(ann_op.value, token=value_name, site=sub_graph),
                )
            )
            return value_var
        constraints.append(
            AllocConstraint(
                target=value_var,
                alloc_site=AllocSite.synthetic(
                    AllocKind.UNKNOWN, ("annotation-unknown", value_name), site=sub_graph
                ),
            )
        )
        return value_var

    def _class_annotations(self, sub_graph: IRScopeGraph, class_var: Variable) -> List[Constraint]:
        annotated_ops: Dict[str, Optional[Operand]] = {}
        order: List[str] = []
        for _, ins in sub_graph.iter_instrs():
            if isinstance(ins, Annotate) and ins.target.name:
                if ins.target.name not in annotated_ops:
                    order.append(ins.target.name)
                annotated_ops[ins.target.name] = ins.annotation
        if sub_graph.class_meta is not None:
            for spec in sub_graph.class_meta.fields:
                if spec.has_annotation and spec.name not in annotated_ops:
                    order.append(spec.name)
                    annotated_ops[spec.name] = None
        if not order:
            return []

        constraints: List[Constraint] = []
        token = stable_token(sub_graph)
        annotations_var = self._make_variable(f"$class_annotations@{token}")
        constraints.append(
            AllocConstraint(
                target=annotations_var,
                alloc_site=AllocSite.from_ir_node(
                    sub_graph,
                    AllocKind.DICT,
                    positions_complete=True,
                    literal_keys=tuple(order),
                ),
            )
        )
        for index, name in enumerate(order):
            key_name = f"$annotation_key@{token}@{index}"
            key_var = self._make_variable(key_name)
            constraints.extend(
                [
                    AllocConstraint(
                        target=key_var,
                        alloc_site=AllocSite.constant(name, token=key_name, site=sub_graph),
                    ),
                    StoreConstraint(base=annotations_var, field=dict_keys(), source=key_var),
                ]
            )
            value_var = self._annotation_value_in_enclosing_scope(
                annotated_ops[name], token, index, constraints, sub_graph
            )
            constraints.extend(
                [
                    StoreConstraint(base=annotations_var, field=key(name), source=value_var),
                    StoreConstraint(base=annotations_var, field=elem(), source=value_var),
                ]
            )
        constraints.append(
            StoreConstraint(base=class_var, field=attr("__annotations__"), source=annotations_var)
        )
        return constraints

    def _apply_decorators(
        self,
        decorators: Sequence[Operand],
        current_var: Variable,
        owner_name: str,
        site_instr: object,
        constraints: List[Constraint],
        *,
        chain_result: bool = True,
        index_offset: int = 0,
        site_node: Optional[object] = None,
    ) -> Variable:
        tok = stable_token(site_instr)
        scope_label = self._get_current_scope_label()
        call_stmt = site_node if site_node is not None else site_instr
        for raw_index, dec_op in enumerate(reversed(list(decorators))):
            index = raw_index + index_offset
            dec_var = self._operand_var(dec_op, constraints, site_instr, f"dec{index}")
            result_var = self._make_variable(f"${owner_name}_bare_decorated@{tok}_{index}")
            constraints.append(
                CallConstraint(
                    callee=dec_var,
                    args=(current_var,),
                    kwargs=(),
                    target=result_var,
                    call_site=CallSite(
                        statement=call_stmt, scope_name=scope_label, index=index * 2 + 1
                    ),
                )
            )
            if chain_result:
                current_var = result_var
        return current_var

    def _translate_make_class(self, instr: MakeClass) -> List[Constraint]:
        constraints: List[Constraint] = []
        sub_graph = self._subscope_graphs.get(instr.scope_qualname)
        if sub_graph is None:
            return constraints

        target_var = self._var_from_reg(instr.target)
        self._register_local_var(target_var)
        tok = stable_token(sub_graph)

        base_variables: List[Variable] = []
        for idx, (base_op, is_starred) in enumerate(instr.bases):
            if not is_starred:
                base_variables.append(self._operand_var(base_op, constraints, instr, f"base{idx}"))
            else:
                src_var = self._operand_var(base_op, constraints, instr, f"base_star{idx}")
                elem_var = self._make_variable(f"$class_base_elem@{tok}@{len(base_variables)}")
                constraints.append(LoadConstraint(base=src_var, field=elem(), target=elem_var))
                base_variables.append(elem_var)
                constraints.append(
                    SemanticGapConstraint(
                        kind="starred_class_base",
                        message=f"starred class base in {sub_graph.qualname} was not expanded",
                    )
                )
        self._class_base_variables[sub_graph] = tuple(base_variables)

        metaclass_variables: List[Variable] = []
        class_keyword_variables: List[Tuple[Optional[str], Variable]] = []
        for idx, (kw_name, kw_op) in enumerate(instr.keywords):
            kw_var = self._operand_var(kw_op, constraints, instr, f"kw{idx}")
            if kw_name == "metaclass":
                metaclass_variables.append(kw_var)
            else:
                class_keyword_variables.append((kw_name, kw_var))
        self._class_metaclass_variables[sub_graph] = tuple(metaclass_variables)
        self._class_keyword_variables[sub_graph] = tuple(class_keyword_variables)

        class_alloc = AllocSite.from_ir_node(sub_graph, AllocKind.CLASS)
        raw_class_var = self._make_variable(f"$class_result@{stable_token(instr)}")
        constraints.append(AllocConstraint(target=raw_class_var, alloc_site=class_alloc))
        constraints.extend(self._class_annotations(sub_graph, raw_class_var))

        if instr.type_param_values:
            constraints.extend(
                self._emit_type_params_attr(
                    instr.type_param_values,
                    raw_class_var,
                    instr,
                    f"$class_type_params@{stable_token(instr)}",
                    "class-type-params",
                )
            )

        dc_mask = sub_graph.class_meta.dataclass_decorator_mask if sub_graph.class_meta else ()
        dataclass_decorators: List[Operand] = []
        other_decorators: List[Operand] = []
        for idx, dec_op in enumerate(instr.decorators):
            if idx < len(dc_mask) and dc_mask[idx]:
                dataclass_decorators.append(dec_op)
            else:
                other_decorators.append(dec_op)

        current_var = raw_class_var
        for dc_idx, dec_op in enumerate(dataclass_decorators):
            self._apply_decorators(
                [dec_op],
                current_var,
                sub_graph.name,
                instr,
                constraints,
                chain_result=False,
                index_offset=len(other_decorators) + dc_idx,
                site_node=sub_graph,
            )
        current_var = self._apply_decorators(
            other_decorators,
            current_var,
            sub_graph.name,
            instr,
            constraints,
            chain_result=True,
            site_node=sub_graph,
        )
        constraints.append(CopyConstraint(source=current_var, target=target_var))
        self._record_class_member_var(target_var)
        return constraints

    def _enclosing_module(self) -> Optional[object]:
        scope: Optional[object] = (
            self._current_scope if self._current_scope is not None else self._current_graph
        )
        seen: Set[object] = set()
        while scope is not None:
            g = self._get_canonical_graph(scope)
            if g is not None and g.lexical.kind == "module":
                if not isinstance(scope, IRScopeGraph):
                    return scope
                if self._current_module is not None:
                    cur_g = self._get_canonical_graph(self._current_module)
                    if cur_g is g or getattr(self._current_module, "qualname", None) == g.qualname:
                        return self._current_module
                return scope
            if scope in seen:
                return None
            seen.add(scope)
            parent = self._parent_of_scope(scope)
            if parent is None and scope is self._current_scope and self._current_graph is not None:
                parent = self._subscope_parents.get(self._current_graph)
            scope = parent
        return self._current_module

    def _collect_star_export_names(
        self, module_ir: object, visited: Optional[Set[object]] = None
    ) -> Set[str]:
        if visited is None:
            visited = set()
        if module_ir in visited:
            return set()
        visited.add(module_ir)
        exported: Set[str] = set()
        mod_graph = self._get_canonical_graph(module_ir)
        mod_graph_mgr = (
            self.scope_manager.get_module_graph() if self.scope_manager is not None else None
        )
        if mod_graph is not None:
            exported.update(mod_graph.lexical.definitely_declared_names)
            exported.update(mod_graph.lexical.locals)
            for _, ins in mod_graph.iter_instrs():
                if isinstance(ins, ImportModule) and ins.is_star and mod_graph_mgr is not None:
                    sub_mod = mod_graph_mgr.get_succ_module(module_ir, ins)
                    if sub_mod is not None:
                        exported.update(self._collect_star_export_names(sub_mod, visited))
        return {
            name for name in exported if name and name.isidentifier() and not name.startswith("_")
        }

    def _translate_import(self, instr: ImportModule) -> List[Constraint]:
        constraints: List[Constraint] = []
        is_from_import = instr.module is not None or instr.level > 0
        if is_from_import:
            prefix = instr.module or ""
            for imp_name, asname in instr.names:
                local = asname or imp_name
                self._import_aliases[local] = f"{prefix}.{imp_name}".lstrip(".")
        else:
            for imp_name, asname in instr.names:
                local = asname or imp_name.split(".", 1)[0]
                self._import_aliases[local] = imp_name

        module_scope = self._enclosing_module() or self._current_scope
        module_graph = self.scope_manager.get_module_graph()
        module_ir = module_graph.get_succ_module(module_scope, instr)
        if module_ir is None and module_scope is not None:
            pipeline = getattr(self.world, "pipeline", None)
            if pipeline is not None:
                module_ir = pipeline.resolve_static_import(module_scope, instr)
        alloc_site = AllocSite.from_ir_node(
            instr, AllocKind.NATIVE if module_ir is None else AllocKind.MODULE
        )

        if is_from_import and (instr.is_star or instr.name == "*"):
            module_var = self._make_variable(f"$import_module@{stable_token(instr)}")
            constraints.append(AllocConstraint(target=module_var, alloc_site=alloc_site))
            if module_ir is None:
                constraints.append(
                    SemanticGapConstraint(
                        kind="import_star",
                        message=(
                            "star import from an unresolved module was not expanded: "
                            f"{instr.module or ''}"
                        ),
                    )
                )
            else:
                for exported_name in sorted(self._collect_star_export_names(module_ir)):
                    local_var = self._make_variable(exported_name, for_store=True)
                    constraints.append(
                        LoadConstraint(base=module_var, field=attr(exported_name), target=local_var)
                    )
            return constraints

        if instr.target is None:
            return constraints
        target_var = self._var_from_reg(instr.target)
        self._register_local_var(target_var)
        self._record_class_member_var(target_var)

        is_submodule_direct = (
            module_ir is not None
            and is_from_import
            and bool(instr.name)
            and module_ir.get_qualname() != (instr.module or "")
            and module_ir.get_qualname().rsplit(".", 1)[-1] == instr.name
        )
        if not is_from_import or is_submodule_direct:
            constraints.append(AllocConstraint(target=target_var, alloc_site=alloc_site))
            return constraints

        module_var = self._make_variable(f"$import_module@{stable_token(instr)}")
        constraints.extend(
            [
                AllocConstraint(target=module_var, alloc_site=alloc_site),
                LoadConstraint(base=module_var, field=attr(instr.name), target=target_var),
            ]
        )
        return constraints
