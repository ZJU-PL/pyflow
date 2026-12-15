"""Class slots, variants, MRO/inheritance refresh, and effective base tracking."""

from __future__ import annotations

from itertools import product
from typing import FrozenSet, Iterable, Optional, Set, Tuple, TYPE_CHECKING


from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..context import Ctx, Scope
from ..heap_model import Field, FieldKind, attr, dynamic_attr, key
from ..object import AbstractObject, ClassObject
from ..pointer_flow_graph import NormalNode, PointerFlowEdge, PointerFlowKind, SelectorNode
from ..points_to_set import PointsToSet
from ..type_ref import (
    ClassConstructionState,
    ClassVariant,
    InvalidClassVariant,
    TypeRef,
    TypeRefKind,
)
from ..variable import Variable

if TYPE_CHECKING:
    from pyflow.analysis.alias.kcfa.world.scope_manager import ScopeManager

from .structures import _MISSING_CACHE


class _ClassStateMixin:
    """Class slots, variants, MRO/inheritance refresh, and effective base tracking."""

    MAX_BASE_COMBINATIONS = 64

    #: Builtin bases whose method tables the solver models.
    BUILTIN_METHOD_BASES = BUILTIN_EXCEPTION_NAMES | frozenset(
        {"list", "dict", "set", "frozenset", "tuple", "str", "bytes", "bytearray", "int", "bool"}
    )

    def record_class_slots(self, class_obj: "ClassObject", names: Iterable[str]) -> None:
        """Record a resolved fixed slot layout for a class."""
        self._class_slots[class_obj] = frozenset(names)

    def class_slots(self, class_obj: "ClassObject") -> Optional[FrozenSet[str]]:
        return self._class_slots.get(class_obj)

    def instance_field_allowed(self, class_obj: "ClassObject", field: "Field") -> bool:
        """Whether an ordinary instance-dict cell may exist for ``field``."""
        if field.kind is not FieldKind.ATTRIBUTE or not field.name:
            return True
        slots = self.class_slots(class_obj)
        if slots is None or "__dict__" in slots:
            return True
        if field == dynamic_attr():
            # Unknown names can match any of the declared slots.
            return bool(slots) or bool(class_obj.base_variables)
        # A base without a fixed slot-only layout supplies an instance dict.
        # Keep inherited layouts conservative until every alternative is
        # proven slot-only.
        if class_obj.base_variables:
            return True
        return field.name in slots

    def _type_ref(self, obj: "AbstractObject") -> TypeRef:
        """Compatibility shim; new semantic code uses ``state.types``."""
        return self.types.ref(obj)

    def _metaclass_refs_for_class(
        self,
        class_obj: "ClassObject",
        seen: Optional[Set["ClassObject"]] = None,
    ) -> Tuple[TypeRef, ...]:
        return self.classes.metaclass_refs_for_class(class_obj, seen)

    def _select_metaclass(
        self,
        candidates: Iterable[TypeRef],
    ) -> Tuple[Optional[TypeRef], Optional[str]]:
        return self.classes.select_metaclass(candidates)

    def refresh_class_variants(self, owner: "ClassObject") -> None:
        """Compatibility facade for the extracted class service."""
        self.classes.refresh_variants(owner)

    def notify_class_variants_growth(self, owner: "ClassObject") -> None:
        """Notify owner-specific and global class-hierarchy subscribers."""
        self.types._user_mro_cache.pop(owner, None)
        self._builtin_base_name_cache.pop(owner, None)
        self.dependencies.notify_growth(("class-variants", owner))
        self.dependencies.notify_growth(("class-variants-any",))

    def class_variants(self, owner: "ClassObject") -> FrozenSet[ClassVariant]:
        """Compatibility facade; semantic clients should use ``classes``."""
        return self.classes.variants(owner)

    def invalid_class_variants(self, owner: "ClassObject") -> FrozenSet[InvalidClassVariant]:
        return self.classes.invalid_variants(owner)

    def class_construction_state(self, owner: "ClassObject") -> ClassConstructionState:
        """Return the single construction state consumed by call semantics."""
        return self.classes.construction_state(owner)

    def refresh_class_inheritance(
        self,
        owner: "ClassObject",
        field: "Field",
        selector: "SelectorNode",
    ) -> None:
        """Add field flows for every currently known concrete base tuple."""
        variants = self.class_variants(owner)
        if variants:
            for variant in variants:
                index = 0
                for type_ref in variant.mro[1:]:
                    if type_ref.kind is not TypeRefKind.USER or not isinstance(
                        type_ref.target, ClassObject
                    ):
                        continue
                    base_obj = type_ref.target
                    self._add_inherited_field_candidate(base_obj, field, selector, index)
                    index += 1
                    if self.get_attribute_presence(base_obj, field).must_exist:
                        break
            return

        sequence_options = []
        for position, base_var in enumerate(owner.base_variables):
            base_ctx = self.get_variable(
                owner.container_scope,
                owner.container_scope.context,
                base_var,
            )
            options = {
                (self.types.ref(obj),)
                for obj in self.get_points_to(base_ctx)
                if self.types.is_subclassable(self.types.ref(obj)) is True
            }
            options.update(self._effective_base_sequences.get((owner, position), set()))
            if not options:
                return
            sequence_options.append(tuple(options))

        combination_count = 1
        for options in sequence_options:
            combination_count *= len(options)

        if combination_count > self.MAX_BASE_COMBINATIONS:
            index = 0
            for options in sequence_options:
                for sequence in options:
                    for base_ref in sequence:
                        if base_ref.kind is not TypeRefKind.USER or not isinstance(
                            base_ref.target, ClassObject
                        ):
                            continue
                        self._add_inherited_field_candidate(base_ref.target, field, selector, index)
                        index += 1
            return

        from ..class_hierarchy import MROError

        for selected_sequences in product(*sequence_options):
            concrete_bases = tuple(
                base_ref for sequence in selected_sequences for base_ref in sequence
            )
            try:
                mro_bases = self.types.c3_mro_for_bases(concrete_bases)
            except MROError:
                continue

            for index, base_ref in enumerate(mro_bases):
                if base_ref.kind is not TypeRefKind.USER or not isinstance(
                    base_ref.target, ClassObject
                ):
                    continue
                base_obj = base_ref.target
                self._add_inherited_field_candidate(base_obj, field, selector, index)
                if self.get_attribute_presence(base_obj, field).must_exist:
                    break

    def register_class_inheritance_lookup(
        self,
        owner: "ClassObject",
        field: "Field",
        selector: "SelectorNode",
    ) -> None:
        """Remember a lookup that depends on the owner's effective bases."""
        self._class_inheritance_lookups[owner].add((field, selector))

    def record_effective_base_sequence(
        self,
        owner: "ClassObject",
        position: int,
        sequence: Tuple[TypeRef, ...],
    ) -> bool:
        """Record one monotone ``__mro_entries__`` expansion alternative."""
        key = (owner, position)
        if sequence in self._effective_base_sequences[key]:
            return False
        self._effective_base_sequences[key].add(sequence)
        self._builtin_base_name_cache.clear()

        self._update_singleton_class_hierarchy(owner)
        self.refresh_class_variants(owner)
        self.notify_class_variants_growth(owner)

        if position < len(owner.effective_base_variables):
            effective_var = owner.effective_base_variables[position]
            effective_ctx = self.get_variable(
                owner.container_scope,
                owner.container_scope.context,
                effective_var,
            )
            if sequence:
                targets = tuple(ref.target for ref in sequence if ref.target is not None)
                self._worklist.add(
                    (
                        owner.container_scope,
                        NormalNode(effective_ctx),
                        PointsToSet.from_objects(targets, arena=self.arena),
                    )
                )

        for field, selector in self._class_inheritance_lookups.get(owner, ()):
            self.refresh_class_inheritance(owner, field, selector)
        self.release_class_binding_if_feasible(owner)
        return True

    def defer_class_binding(
        self,
        owner: "ClassObject",
        scope: "Scope",
        target: "Ctx[Variable]",
    ) -> None:
        """Delay publishing a class name until some base tuple is feasible."""
        binding = (scope, target)
        if binding not in self._pending_class_bindings[owner]:
            self._pending_class_bindings[owner].append(binding)

    def release_class_binding_if_feasible(
        self,
        owner: "ClassObject",
    ) -> bool:
        """Publish a deferred class object after effective-base validation."""
        self.refresh_class_variants(owner)
        variants = self.class_variants(owner)
        if not variants:
            return False
        if all(self.classes.variant_has_custom_metaclass_new(v) for v in variants):
            # A definitely selected user-defined metaclass ``__new__`` owns
            # the class statement's result.  Its arbitrary return value flows
            # to the deferred target through the construction call instead of
            # leaking this provisional ClassObject.
            return False
        bindings = self._pending_class_bindings.pop(owner, ())
        for scope, target in bindings:
            self._worklist.add(
                (
                    scope,
                    self.normal_node(target),
                    PointsToSet.singleton(owner, arena=self.arena),
                )
            )
        return bool(bindings)

    def _variant_has_custom_metaclass_new(self, variant: ClassVariant) -> bool:
        return self.classes.variant_has_custom_metaclass_new(variant)

    def _update_singleton_class_hierarchy(
        self,
        owner: "ClassObject",
    ) -> None:
        """Publish hierarchy edges once every base position is unambiguous."""
        if self.class_hierarchy is None:
            return
        selected = []
        for position in range(len(owner.base_variables)):
            options = self._effective_base_sequences.get((owner, position), set())
            if len(options) != 1:
                return
            selected.extend(next(iter(options)))
        if any(
            ref.kind is not TypeRefKind.USER or not isinstance(ref.target, ClassObject)
            for ref in selected
        ):
            return
        bases = [ref.target for ref in selected]
        if self.class_hierarchy.has_class(owner):
            self.class_hierarchy.update_bases(owner, bases)
        else:
            self.class_hierarchy.add_class(owner, bases)
        pending = [owner]
        seen = set()
        while pending:
            cls_obj = pending.pop()
            if cls_obj in seen:
                continue
            seen.add(cls_obj)
            self.dependencies.notify_growth(("class-hierarchy", cls_obj))
            pending.extend(self.class_hierarchy.get_subclasses(cls_obj))

    def builtin_base_name(self, class_obj) -> Optional[str]:
        """Return the modelled builtin base of a user class, if any.

        ``class B(list)`` instances expose the list method table; without this
        lookup ``b.append(...)`` on the subclass was an unresolved call.
        """
        if class_obj is None:
            return None
        cached = self._builtin_base_name_cache.get(class_obj, _MISSING_CACHE)
        if cached is not _MISSING_CACHE:
            return cached
        result: Optional[str] = None
        for type_ref in self.types.mro(self.types.ref(class_obj)):
            if getattr(type_ref, "kind", None) is TypeRefKind.BUILTIN and (
                type_ref.name in self.BUILTIN_METHOD_BASES
            ):
                result = type_ref.name
                break
        if result is None:
            pending = [class_obj]
            seen = set()
            while pending:
                cur = pending.pop(0)
                if cur in seen:
                    continue
                seen.add(cur)
                for position in range(len(getattr(cur, "base_variables", ()) or ())):
                    for sequence in self._effective_base_sequences.get((cur, position), ()):
                        for ref in sequence:
                            if getattr(ref, "kind", None) is TypeRefKind.BUILTIN and (
                                ref.name in self.BUILTIN_METHOD_BASES
                            ):
                                result = ref.name
                                break
                            if getattr(ref, "kind", None) is TypeRefKind.USER and isinstance(
                                ref.target, ClassObject
                            ):
                                pending.append(ref.target)
                        if result is not None:
                            break
                    if result is not None:
                        break
                if result is not None:
                    break
        self._builtin_base_name_cache[class_obj] = result
        return result

    def class_base_validity(
        self,
        owner: "ClassObject",
    ) -> Optional[bool]:
        """Return True/False for feasible/invalid, or None while unresolved."""
        self.refresh_class_variants(owner)
        if self.class_variants(owner):
            return True
        if not owner.base_variables:
            return False if self.invalid_class_variants(owner) else None
        sequence_options = []
        for position in range(len(owner.base_variables)):
            options = tuple(self._effective_base_sequences.get((owner, position), set()))
            if not options:
                return None
            sequence_options.append(options)

        count = 1
        for options in sequence_options:
            count *= len(options)
        if count > self.MAX_BASE_COMBINATIONS:
            return True

        from ..class_hierarchy import MROError

        for selected_sequences in product(*sequence_options):
            concrete_bases = tuple(
                base_ref for sequence in selected_sequences for base_ref in sequence
            )
            try:
                self.types.c3_mro_for_bases(concrete_bases)
                return True
            except MROError:
                continue
        return False

    def connect_dynamic_class_candidates(self, owner, field, selector, index):
        """Join computed names with class fields *before* descriptor binding."""
        if field.kind is not FieldKind.ATTRIBUTE:
            return

        if field == dynamic_attr():
            self._dynamic_class_readers.add(owner, (selector, index))
        else:
            self._connect_class_field(owner, dynamic_attr(), selector, index)

    def _connect_class_field(self, owner, field, selector, index):
        cell = self.raw_field(owner.container_scope, owner.context, owner, field)
        edge = PointerFlowEdge(self.normal_node(cell), selector, PointerFlowKind.NORMAL)
        selector.add_edge(edge, index)
        self._add_points_flow_edge(edge)

    def _watch_dynamic_class_readers(self, added):
        for owner, readers in added.items():
            for selector, index in readers:
                self._watch_class_fields(owner, selector, index)

    def _watch_class_fields(self, owner, selector, index):
        # Do not merge these fields into the dynamic *write* cell: merely
        # reading getattr(obj, name) must not pollute subsequent exact reads.
        seen = set()

        def sync():
            for name in tuple(self._object_attr_fields.get(owner, ())):
                if name not in seen:
                    seen.add(name)
                    self._connect_class_field(owner, attr(name), selector, index)

        self.dependencies.subscribe(
            ("dynamic-class-lookup", owner, selector),
            (("object-attr-fields", owner),),
            sync,
            run_initial=True,
        )

    def _add_inherited_field_candidate(
        self,
        base_obj: "ClassObject",
        field: "Field",
        selector: "SelectorNode",
        index: int,
    ) -> None:
        base_scope = self.get_internal_scope(base_obj)
        if base_scope is None:
            return
        base_field = self.get_field(base_scope, base_obj.context, base_obj, field)
        edge = PointerFlowEdge(NormalNode(base_field), selector, PointerFlowKind.NORMAL)
        selector.add_edge(edge, index)
        self._add_points_flow_edge(edge)
        self.connect_dynamic_class_candidates(base_obj, field, selector, index)
