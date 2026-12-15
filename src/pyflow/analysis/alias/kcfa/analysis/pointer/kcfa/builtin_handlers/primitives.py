"""Scalar, numeric, buffer, string, exception, and generic builtin handlers."""

from __future__ import annotations

import _string
import logging
import re
import string
from dataclasses import replace
from typing import TYPE_CHECKING, Any, List, Optional, Set, Tuple

from ..builtin_types import BUILTIN_EXCEPTION_NAMES
from ..constraints import (
    AllocConstraint,
    AttrReadConstraint,
    CallConstraint,
    CopyConstraint,
    LoadConstraint,
    LoadSubscrConstraint,
    StoreConstraint,
)
from ..heap_model import attr, elem, elem_only, key
from ..object import (
    AllocKind,
    AllocSite,
    BuiltinInstanceObject,
    BuiltinMethodObject,
    ClassObject,
    ConstantObject,
    FunctionObject,
    InstanceObject,
    ByteArrayObject,
    ListObject,
    MethodObject,
    ObjectFactory,
    SlotDescriptorObject,
    TupleObject,
)
from ..pointer_flow_graph import NormalNode
from ..points_to_set import PointsToSet
from pyflow.ir.canonical import AllocSequence, ConstOperand, ContainerKind

from ..stable_key import stable_token
from ..variable import Variable, VariableKind

if TYPE_CHECKING:
    from ..config import Config
    from ..constraints import Constraint
    from ..context import AbstractContext, Ctx, Scope
    from ..object import AbstractObject
    from ..solver import PointerSolver
    from ..state import PointerAnalysisState
    from ..variable import FieldAccess

logger = logging.getLogger(__name__)
EXCEPTION_BUILTINS = BUILTIN_EXCEPTION_NAMES


class _PrimitiveBuiltinsMixin:
    """Scalar, numeric, buffer, string, exception, and generic builtin handlers."""

    def _handle_open(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle open() by returning a modeled file instance."""
        if call.target:
            target_ctx = self.state.get_variable(scope, context, call.target)
            file_obj = ObjectFactory.create_builtin_instance("file", context, call.stmt)
            # Only literal modes are stable. An unpacked or computed mode
            # may yield either a binary stream or a text stream.
            types = ("str", "bytes")
            positional = getattr(call.stmt, "pos_args", ())
            keywords = dict(getattr(call.stmt, "kw_args", ()))
            if not any(call.starred) and None not in keywords:
                mode = positional[1][0] if len(positional) > 1 else keywords.get("mode")
                if len(call.args) < 2 and not any(k in (None, "mode") for k, _ in call.kwargs):
                    types = ("str",)
                elif isinstance(mode, ConstOperand) and isinstance(mode.value, str):
                    types = ("bytes" if "b" in mode.value else "str",)
            contents = self.state.raw_field(scope, context, file_obj, elem())
            for name in types:
                item = ObjectFactory.create_builtin_instance(name, context, call.stmt)
                self.state._worklist.add(
                    (
                        scope,
                        self.state.normal_node(contents),
                        PointsToSet.singleton(item, arena=self.state.arena),
                    )
                )
            self.state._worklist.add(
                (
                    scope,
                    self.state.normal_node(target_ctx),
                    PointsToSet.singleton(file_obj, arena=self.state.arena),
                )
            )
        return self._open_hooks(scope, context, call)

    def _read_star_slot(self, scope, context, call, index, target, label):
        """Join sources that can occupy a positional slot after unpacking."""
        constraints = []
        plain = 0
        shifted = False
        for arg, starred in call.iter_args():
            if plain > index:
                break
            if starred:
                shifted = True
                constraints.extend(
                    self._emit_iterable_elem_reads(scope, context, call, arg, target, label)
                )
            else:
                if shifted or plain == index:
                    constraints.append(CopyConstraint(source=arg, target=target))
                plain += 1
        return constraints

    def _open_hooks(self, scope, context, call):
        """A path object and a custom opener can execute user code even for a discarded file."""
        constraints = []

        def argument(index, name):
            kw, _, reads = self._extract_keyword_arg(scope, context, call, name, "open")
            constraints.extend(reads)
            if not any(call.starred[: index + 1]):
                return call.args[index] if len(call.args) > index else kw
            possible = self._make_temp_var(f"open_{name}", call)
            if kw is not None:
                constraints.append(CopyConstraint(source=kw, target=possible))
            constraints.extend(
                self._read_star_slot(scope, context, call, index, possible, f"open_{name}")
            )
            return possible

        path = argument(0, "file")
        if path is None:
            return constraints
        resolved = self._make_temp_var("open_path", call)
        self._install_user_special_method_call(
            scope, context, replace(call, target=resolved), path, "__fspath__", forward_result=True
        )
        opener = argument(7, "opener")
        if opener is None:
            return constraints
        callback = self._make_temp_var("optional_callee@open_opener", call)
        flags = self._make_temp_var("open_flags", call)
        callback_ctx = self.state.get_variable(scope, context, callback)

        def forward(obj):
            if isinstance(obj, ConstantObject) and obj.value is None:
                return
            self._solver.handle_new_points_to(
                callback_ctx, scope, PointsToSet.singleton(obj, arena=self.state.arena)
            )

        self.state.on_each_object(
            ("open-opener", scope, context, call),
            self.state.get_variable(scope, context, opener),
            forward,
        )
        constraints.extend(
            [
                CopyConstraint(source=path, target=resolved),
                AllocConstraint(target=flags, alloc_site=AllocSite(call.stmt, AllocKind.INTEGER)),
                CallConstraint(
                    callee=callback,
                    args=(resolved, flags),
                    kwargs=(),
                    target=None,
                    call_site=call.call_site,
                ),
            ]
        )
        return constraints

    def _handle_file_read(self, scope, context, call, method_obj):
        """File iteration and read methods share the stream's text/binary type."""
        if call.target is None:
            return []
        lines = method_obj.method_name == "readlines"
        item = self._make_temp_var("file_line", call) if lines else call.target
        self.state._add_var_points_flow(
            self.state.raw_field(scope, context, method_obj.receiver, elem()),
            self.state.get_variable(scope, context, item),
        )
        if not lines:
            return []
        return [
            AllocConstraint(target=call.target, alloc_site=AllocSite(call.stmt, AllocKind.LIST)),
            StoreConstraint(base=call.target, field=elem(), source=item),
            StoreConstraint(base=call.target, field=elem_only(), source=item),
        ]

    def _handle_enter_method(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Handle ``__enter__`` on a builtin context manager.

        Native context managers such as file objects return themselves from
        ``__enter__``.  Propagating the receiver keeps their members visible
        inside the ``with`` body instead of replacing them with an opaque
        summary object.
        """
        if call.target:
            target_ctx = self.state.get_variable(scope, context, call.target)
            self.state._worklist.add(
                (
                    scope,
                    self.state.normal_node(target_ctx),
                    PointsToSet.singleton(method_obj.receiver, arena=self.state.arena),
                )
            )
        return []

    def _handle_format(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle format(value, format_spec)."""
        if call.args:
            spec_var = call.args[1] if len(call.args) > 1 else None
            self._emit_user_format_hooks(
                scope,
                context,
                call,
                call.args[0],
                include_format=True,
                spec_var=spec_var,
                forward_result=True,
            )
        if call.target is None:
            return []
        return [
            AllocConstraint(target=call.target, alloc_site=AllocSite(call.stmt, AllocKind.STRING))
        ]

    def _handle_slice(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Retain raw bounds so custom __getitem__ implementations see their arguments."""
        for arg in call.args:
            self._install_user_special_method_call(scope, context, call, arg, "__index__")
        if not call.target:
            return []
        target_var = self.state.get_variable(scope, context, call.target)
        slice_obj = BuiltinInstanceObject(
            context=context,
            alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT),
            builtin_type="slice",
        )
        self.state._worklist.add(
            (
                scope,
                NormalNode(target_var),
                PointsToSet.singleton(slice_obj, arena=self.state.arena),
            )
        )
        names = ("stop",) if len(call.args) == 1 else ("start", "stop", "step")
        bounds = dict(zip(names, call.args))
        missing = self._make_temp_var("slice_none", call)
        constraints = []
        if len(bounds) < 3:
            constraints.append(
                AllocConstraint(
                    target=missing,
                    alloc_site=AllocSite.constant(None, token=missing.name, site=call.stmt),
                )
            )
        for name in ("start", "stop", "step"):
            constraints.append(
                StoreConstraint(
                    base=call.target, field=attr(name), source=bounds.get(name, missing)
                )
            )
        return constraints

    def _handle_slice_indices(self, scope, context, call, method_obj):
        if call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")
        if call.target is None:
            return []
        item = self._make_temp_var("slice_index", call)
        return [
            AllocConstraint(
                target=call.target,
                alloc_site=AllocSite(call.stmt, AllocKind.TUPLE, literal_length=3),
            ),
            AllocConstraint(target=item, alloc_site=AllocSite(call.stmt, AllocKind.INTEGER)),
            StoreConstraint(base=call.target, field=elem(), source=item),
            *(StoreConstraint(base=call.target, field=key(i), source=item) for i in range(3)),
        ]

    @staticmethod
    def _binary_type(obj):
        if isinstance(obj, ByteArrayObject):
            return "bytearray"
        if isinstance(obj, ConstantObject) and isinstance(obj.value, bytes):
            return "bytes"
        for attr_name in ("builtin_type", "function_name", "builtin_name"):
            name = getattr(obj, attr_name, None)
            if name in ("bytes", "bytearray"):
                return name
        return None

    def _emit_binary_value(self, scope, context, call, target, kind):
        if not target or self._solver is None:
            return
        if kind == "bytearray":
            obj = ByteArrayObject(context, AllocSite(call.stmt, AllocKind.LIST))
        else:
            obj = ObjectFactory.create_builtin_instance("bytes", context, call.stmt)
        self._solver.handle_new_points_to(
            self.state.get_variable(scope, context, target),
            scope,
            PointsToSet.singleton(obj, arena=self.state.arena),
        )
        # Nonliteral buffers also supply integer elements to iteration and views.
        self._seed_byte_elements(scope, context, call, obj)

    def _seed_byte_elements(self, scope, context, call, obj):
        byte = ObjectFactory.create_builtin_instance("int", context, call.stmt)
        for field in (elem(), elem_only()):
            self._solver.handle_new_points_to(
                self.state.raw_field(scope, context, obj, field),
                scope,
                PointsToSet.singleton(byte, arena=self.state.arena),
            )

    def _handle_binary_result(self, scope, context, call, method_obj):
        kind = self._binary_type(method_obj.receiver) or "bytes"
        self._emit_binary_value(scope, context, call, call.target, kind)
        return []

    def _handle_int_conversion(self, scope, context, call, method_obj):
        constraints = []
        kwargs = dict(call.kwargs)
        if "signed" in kwargs:
            self._install_user_truth_protocol(scope, context, call, kwargs["signed"])
        if method_obj.method_name == "to_bytes":
            length = call.args[0] if call.args else kwargs.get("length")
            if length is not None:
                self._install_user_special_method_call(scope, context, call, length, "__index__")
            self._emit_binary_value(scope, context, call, call.target, "bytes")
            return constraints

        if method_obj.method_name == "from_bytes":
            source = call.args[0] if call.args else kwargs.get("bytes")
            if source is not None:
                self._install_user_special_method_call(scope, context, call, source, "__bytes__")
                item = self._make_temp_var("int_from_bytes_item", call)
                constraints.extend(
                    self._emit_iterable_elem_reads(
                        scope, context, call, source, item, "int_from_bytes"
                    )
                )
                self._install_user_special_method_call(scope, context, call, item, "__index__")
            # A subclass constructor can return a different object and can
            # run arbitrary __new__ and __init__ hooks, even for unused results.
            cls = method_obj.receiver
            if isinstance(cls, InstanceObject):
                cls = cls.class_obj
            if isinstance(cls, ClassObject) and self._solver is not None:
                constructor = self._make_temp_var("from_bytes_cls", call)
                value = self._make_temp_var("from_bytes_int", call)
                self._solver.handle_new_points_to(
                    self.state.get_variable(scope, context, constructor),
                    scope,
                    PointsToSet.singleton(cls, arena=self.state.arena),
                )
                constraints.extend(
                    [
                        AllocConstraint(
                            target=value, alloc_site=AllocSite(call.stmt, AllocKind.INTEGER)
                        ),
                        CallConstraint(
                            callee=constructor,
                            args=(value,),
                            kwargs=(),
                            target=call.target,
                            call_site=call.call_site,
                        ),
                    ]
                )
                return constraints
        if call.target:
            kind = AllocKind.INTEGER
            if method_obj.method_name == "from_bytes":
                receiver = method_obj.receiver
                if (
                    any(
                        getattr(receiver, name, None) == "bool"
                        for name in ("builtin_type", "function_name", "builtin_name")
                    )
                    or isinstance(receiver, ConstantObject)
                    and isinstance(receiver.value, bool)
                    or receiver.alloc_site.kind is AllocKind.BOOLEAN
                ):
                    kind = AllocKind.BOOLEAN
            constraints.append(
                AllocConstraint(target=call.target, alloc_site=AllocSite(call.stmt, kind))
            )
        return constraints

    def _handle_bytes(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle bytes(obj)."""
        constraints: List["Constraint"] = []
        if call.args:
            self._install_user_special_method_call(
                scope, context, call, call.args[0], "__bytes__", forward_result=True
            )
            if call.target and self._solver is not None:
                source = self.state.get_variable(scope, context, call.args[0])
                target = self.state.get_variable(scope, context, call.target)

                def forward_bytes(obj):
                    if self._binary_type(obj) == "bytes" and isinstance(
                        obj, (ConstantObject, BuiltinInstanceObject)
                    ):
                        self._solver.handle_new_points_to(
                            target, scope, PointsToSet.singleton(obj, arena=self.state.arena)
                        )

                self.state.on_each_object(
                    ("bytes-identity", scope, context, call), source, forward_bytes
                )
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")
            elem_var = self._make_temp_var("bytes_elem", call)
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope, context, call, call.args[0], elem_var, "bytes"
                )
            )
            self._install_user_special_method_call(scope, context, call, elem_var, "__index__")
        self._emit_binary_value(scope, context, call, call.target, "bytes")
        return constraints

    def _handle_bytearray(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle mutable bytearray(...) buffers as mutable containers."""
        constraints: List["Constraint"] = []
        if call.args:
            self._install_user_special_method_call(scope, context, call, call.args[0], "__bytes__")
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")
            elem_var = self._make_temp_var("bytearray_elem", call)
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope, context, call, call.args[0], elem_var, "bytearray"
                )
            )
            self._install_user_special_method_call(scope, context, call, elem_var, "__index__")
        if call.target and self._solver is not None:
            ba_obj = ByteArrayObject(context, AllocSite(stmt=call.stmt, kind=AllocKind.LIST))
            if call.args:
                self._seed_byte_elements(scope, context, call, ba_obj)
            constraints.extend(
                self._populate_sequence_from_iterable(
                    scope, context, call, ba_obj, "bytearray_ctor"
                )
            )
        else:
            constraints.extend(self._handle_list_constructor(scope, context, call))
        return constraints

    def _handle_memoryview(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle ``memoryview(obj)`` with bidirectional element aliasing to ``obj``."""
        if not call.target:
            return []
        solver = self._solver
        if solver is None:
            return []
        mv_obj = BuiltinInstanceObject(
            context=context,
            alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT),
            builtin_type="memoryview",
        )
        target_ctx = self.state.get_variable(scope, context, call.target)
        solver.handle_new_points_to(
            target_ctx, scope, PointsToSet.singleton(mv_obj, arena=self.state.arena)
        )
        if call.args:
            buf_var = call.args[0]
            owner = self.state.raw_field(scope, context, mv_obj, attr("obj"))
            mv_elem = self.state.get_field(scope, context, mv_obj, elem())
            wired_buffers: Set["AbstractObject"] = set()

            def link_buffer() -> None:
                buf_ctx = self.state.get_variable(scope, context, buf_var)
                for buf_obj in self.state.get_points_to(buf_ctx):
                    if buf_obj in wired_buffers:
                        continue
                    wired_buffers.add(buf_obj)
                    if (
                        isinstance(buf_obj, BuiltinInstanceObject)
                        and buf_obj.builtin_type == "memoryview"
                    ):
                        self.state._add_var_points_flow(
                            self.state.raw_field(scope, context, buf_obj, attr("obj")), owner
                        )
                    else:
                        solver.handle_new_points_to(
                            owner, scope, PointsToSet.singleton(buf_obj, arena=self.state.arena)
                        )
                    if self._binary_type(buf_obj):
                        self._seed_byte_elements(scope, context, call, mv_obj)
                    buf_elem = self.state.get_field(scope, context, buf_obj, elem())
                    self.state._add_var_points_flow(buf_elem, mv_elem)
                    self.state._add_var_points_flow(mv_elem, buf_elem)
                    if isinstance(buf_obj, ListObject):
                        buf_only = self.state.get_field(scope, context, buf_obj, elem_only())
                        self.state._add_var_points_flow(mv_elem, buf_only)

            self._defer_on_source(
                ("memoryview-buffer", scope, context, call),
                scope,
                context,
                buf_var,
                link_buffer,
            )
        return []

    def _handle_memoryview_tolist(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Return a list containing elements from ``memoryview.tolist()``."""
        if not call.target:
            return []
        constraints: List["Constraint"] = [
            AllocConstraint(
                target=call.target, alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.LIST)
            )
        ]
        if method_obj.receiver_var is not None:
            elem_var = self._make_temp_var("mv_tolist_elem", call)
            constraints.extend(
                [
                    LoadConstraint(base=method_obj.receiver_var, field=elem(), target=elem_var),
                    StoreConstraint(base=call.target, field=elem(), source=elem_var),
                ]
            )
        return constraints

    def _handle_memoryview_view(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Forward ``memoryview.toreadonly()`` / ``memoryview.cast(...)`` to alias receiver."""
        if call.target and method_obj.receiver_var is not None:
            return [CopyConstraint(source=method_obj.receiver_var, target=call.target)]
        return []

    def _handle_divmod(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle ``divmod(a, b)`` with tuple return and user ``__divmod__``/``__rdivmod__``."""
        if len(call.args) >= 2:
            self._install_user_special_method_call(
                scope,
                context,
                call,
                call.args[0],
                "__divmod__",
                call_args=(call.args[1],),
                forward_result=True,
            )
            self._install_user_special_method_call(
                scope,
                context,
                call,
                call.args[1],
                "__rdivmod__",
                call_args=(call.args[0],),
                forward_result=True,
            )
        if not call.target:
            return []
        scalar_var = self._make_temp_var("divmod_scalar", call)
        return [
            AllocConstraint(
                target=call.target, alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.TUPLE)
            ),
            AllocConstraint(
                target=scalar_var,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.INTEGER),
            ),
            StoreConstraint(base=call.target, field=key(0), source=scalar_var),
            StoreConstraint(base=call.target, field=key(1), source=scalar_var),
            StoreConstraint(base=call.target, field=elem(), source=scalar_var),
        ]

    def _handle_all_any(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle ``all(iterable)`` and ``any(iterable)``."""
        constraints: List["Constraint"] = []
        if call.args:
            elem_var = self._make_temp_var("bool_iter_elem", call)
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope, context, call, call.args[0], elem_var, "all_any", note_target=call.target
                )
            )
            self._install_user_truth_protocol(scope, context, call, elem_var)
        if call.target:
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.BOOLEAN)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))
        return constraints

    def _handle_print(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Handle ``print(*args, ...)`` invoking ``__str__`` on printed values."""
        stream, _, constraints = self._extract_keyword_arg(scope, context, call, "file", "print")
        text = self._make_temp_var("print_text", call)
        conversion = replace(call, target=text) if stream is not None else call
        for idx, (arg_var, is_starred) in enumerate(call.iter_args()):
            if is_starred:
                item = self._make_temp_var(f"print_star_{idx}", call)
                constraints.extend(
                    self._emit_iterable_elem_reads(
                        scope, context, call, arg_var, item, f"print_star_{idx}"
                    )
                )
                arg_var = item
            self._emit_user_format_hooks(
                scope,
                context,
                conversion,
                arg_var,
                include_format=False,
                forward_result=stream is not None,
            )
        if stream is not None:
            constraints.append(
                AllocConstraint(target=text, alloc_site=AllocSite(call.stmt, AllocKind.STRING))
            )
            for name in ("sep", "end"):
                delimiter, _, reads = self._extract_keyword_arg(scope, context, call, name, "print")
                constraints.extend(reads)
                if delimiter is not None:
                    constraints.append(CopyConstraint(source=delimiter, target=text))
            methods = [("write", (text,))]
            flush, _, reads = self._extract_keyword_arg(scope, context, call, "flush", "print")
            constraints.extend(reads)
            if flush is not None:
                self._install_user_truth_protocol(scope, context, call, flush)
                methods.append(("flush", ()))
            for name, args in methods:
                fn = self._make_temp_var(f"optional_callee@print_{name}", call)
                constraints.extend(
                    [
                        AttrReadConstraint(
                            base=stream, attr=name, target=fn, call_site=call.call_site
                        ),
                        CallConstraint(
                            callee=fn, args=args, kwargs=(), target=None, call_site=call.call_site
                        ),
                    ]
                )
        if call.target:
            constraints.append(
                AllocConstraint(
                    target=call.target,
                    alloc_site=AllocSite.constant(
                        None, token=("print", stable_token(call)), site=call.stmt
                    ),
                )
            )
        return constraints

    def _install_str_percent_mapping_reads(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
        arg_var: "Variable",
        elem_var: "Variable",
    ) -> None:
        """Invoke ``mapping.__getitem__(k)`` for ``'%(k)s' % mapping`` format templates."""
        solver = self._solver
        if solver is None:
            return
        state = self.state
        receiver_ctx = (
            state.get_variable(scope, context, method_obj.receiver_var)
            if getattr(method_obj, "receiver_var", None) is not None
            else None
        )
        emitted_keys: Set[Any] = set()

        def emit_for_template(template: Any) -> None:
            matches = (
                re.findall(rb"%\(([^)]+)\)", template)
                if isinstance(template, bytes)
                else re.findall(r"%\(([^)]+)\)", template)
            )
            for match_key in matches:
                if match_key in emitted_keys:
                    continue
                emitted_keys.add(match_key)
                tag = stable_token((template, match_key))
                key_var = self._make_temp_var(f"str_pct_key_{tag}", call)
                key_ctx = state.get_variable(scope, context, key_var)
                key_const = ConstantObject(
                    context,
                    AllocSite(stmt=call.stmt, kind=AllocKind.CONSTANT),
                    match_key,
                )
                solver.handle_new_points_to(
                    key_ctx, scope, PointsToSet.singleton(key_const, arena=state.arena)
                )
                gi_var = self._make_temp_var(f"optional_callee@str_pct_gi_{tag}", call)
                solver.add_constraint(
                    scope,
                    context,
                    AttrReadConstraint(
                        base=arg_var,
                        attr="__getitem__",
                        target=gi_var,
                        call_site=call.call_site,
                    ),
                )
                solver.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=gi_var,
                        args=(key_var,),
                        kwargs=(),
                        target=elem_var,
                        call_site=call.call_site,
                    ),
                )

        def sync_templates() -> None:
            recv = getattr(method_obj, "receiver", None)
            if isinstance(recv, ConstantObject) and isinstance(recv.value, (str, bytes)):
                emit_for_template(recv.value)
            if receiver_ctx is not None:
                for obj in state.get_points_to(receiver_ctx):
                    if isinstance(obj, ConstantObject) and isinstance(obj.value, (str, bytes)):
                        emit_for_template(obj.value)

        if receiver_ctx is not None:
            state.dependencies.subscribe(
                ("str-pct-mapping", scope, context, call, method_obj),
                (receiver_ctx,),
                sync_templates,
                run_initial=True,
            )
        else:
            sync_templates()

    def _handle_generic_constructor(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint", builtin_name: str
    ) -> List["Constraint"]:
        """Handle generic builtin constructor."""
        constraints = []

        if call.target:
            logger.debug(f"Generic constructor: {builtin_name}")
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        return constraints

    def _handle_exception_constructor(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        *,
        exception_name,
    ) -> List["Constraint"]:
        """Allocate an exception and retain its constructor arguments in ``args``."""
        if not call.target:
            return []

        from ..processor.calls.frame_channels import exception_arguments

        return [
            AllocConstraint(
                target=call.target,
                alloc_site=AllocSite(
                    call.stmt, AllocKind.OBJECT, site_name=exception_name, value=exception_name
                ),
            ),
            *exception_arguments(scope, context, call, self, exception_types=(exception_name,)),
        ]

    def _handle_exception_method(self, scope, context, call, method_obj):
        receiver = method_obj.receiver_var
        if receiver is None or not call.args:
            return []
        if method_obj.method_name == "with_traceback":
            constraints = [
                StoreConstraint(base=receiver, field=attr("__traceback__"), source=call.args[0])
            ]
            if call.target:
                constraints.append(CopyConstraint(source=receiver, target=call.target))
            return constraints
        notes = self._make_temp_var("exception_notes", call)
        constraints = [
            AllocConstraint(target=notes, alloc_site=AllocSite(call.stmt, AllocKind.LIST)),
            LoadConstraint(base=receiver, field=attr("__notes__"), target=notes),
            StoreConstraint(base=receiver, field=attr("__notes__"), source=notes),
            StoreConstraint(base=notes, field=elem(), source=call.args[0]),
            StoreConstraint(base=notes, field=elem_only(), source=call.args[0]),
        ]
        if call.target:
            constraints.append(
                AllocConstraint(
                    target=call.target,
                    alloc_site=AllocSite.constant(
                        None, token=("add_note", call.call_site), site=call.stmt
                    ),
                )
            )
        return constraints

    def _handle_exception_group_constructor(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint"
    ) -> List["Constraint"]:
        """Model ``ExceptionGroup.exceptions`` as a tuple of its members."""
        constraints = self._handle_exception_constructor(
            scope, context, call, exception_name="ExceptionGroup"
        )
        if not call.target:
            return constraints
        if self._solver is not None:
            eg_obj = BuiltinInstanceObject(
                context=context,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT),
                builtin_type="ExceptionGroup",
            )
            target_ctx = self.state.get_variable(scope, context, call.target)
            self._solver.handle_new_points_to(
                target_ctx, scope, PointsToSet.singleton(eg_obj, arena=self.state.arena)
            )
        if len(call.args) < 2:
            return constraints

        exceptions_var = self._make_temp_var("exception_group_members", call)
        members_var = self._make_temp_var("exception_group_member", call)
        constraints.extend(
            [
                AllocConstraint(
                    target=exceptions_var,
                    # ``args`` already allocates a tuple at ``call.stmt``;
                    # this distinct synthetic site avoids reusing that object.
                    alloc_site=AllocSite.synthetic(
                        AllocKind.TUPLE,
                        ("exception-group-members", call.call_site.short_id()),
                        site=call.stmt,
                        positions_complete=False,
                    ),
                ),
                LoadConstraint(base=call.args[1], field=elem(), target=members_var),
                StoreConstraint(
                    base=exceptions_var,
                    field=elem(),
                    source=members_var,
                ),
                StoreConstraint(
                    base=call.target,
                    field=attr("exceptions"),
                    source=exceptions_var,
                ),
            ]
        )
        return constraints

    def _emit_exception_group_condition_call(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """If ``split``/``subgroup`` receives a callable predicate, invoke it on members."""
        if not call.args or method_obj.receiver_var is None or self._solver is None:
            return []
        cond_var = call.args[0]
        cond_ctx = self.state.get_variable(scope, context, cond_var)
        excs_var = self._make_temp_var("eg_cond_excs", call)
        member_var = self._make_temp_var("eg_cond_member", call)
        installed = False

        def emit_pred() -> None:
            nonlocal installed
            if installed:
                return
            pts = self.state.get_points_to(cond_ctx)
            if not any(
                getattr(obj, "alloc_site", None) is not None
                and obj.alloc_site.kind in {AllocKind.FUNCTION, AllocKind.METHOD}
                for obj in pts
            ):
                return
            installed = True
            self._solver.add_constraint(
                scope,
                context,
                LoadConstraint(
                    base=method_obj.receiver_var, field=attr("exceptions"), target=excs_var
                ),
            )
            self._solver.add_constraint(
                scope,
                context,
                LoadConstraint(base=excs_var, field=elem(), target=member_var),
            )
            self._solver.add_constraint(
                scope,
                context,
                CallConstraint(
                    callee=cond_var,
                    args=(member_var,),
                    kwargs=(),
                    target=None,
                    call_site=call.call_site,
                ),
            )

        self.state.dependencies.subscribe(
            ("eg-cond-pred", scope, context, call), (cond_ctx,), emit_pred, run_initial=True
        )
        return []

    def _handle_exception_group_split(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``ExceptionGroup.split(condition)`` returning ``(matched, rest)``."""
        constraints = self._emit_exception_group_condition_call(scope, context, call, method_obj)
        if not call.target or method_obj.receiver_var is None:
            return constraints
        constraints.extend(
            [
                AllocConstraint(
                    target=call.target,
                    alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.TUPLE),
                ),
                StoreConstraint(base=call.target, field=key(0), source=method_obj.receiver_var),
                StoreConstraint(base=call.target, field=key(1), source=method_obj.receiver_var),
                StoreConstraint(base=call.target, field=elem(), source=method_obj.receiver_var),
            ]
        )
        return constraints

    def _handle_exception_group_subgroup(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``ExceptionGroup.subgroup(condition)`` and ``derive(excs)``."""
        constraints = self._emit_exception_group_condition_call(scope, context, call, method_obj)
        if call.target and method_obj.receiver_var is not None:
            constraints.append(CopyConstraint(source=method_obj.receiver_var, target=call.target))
        return constraints

    def _handle_slot_descriptor_get(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``__get__(inst, owner=None)`` on slot, function, classmethod, and staticmethod descriptors."""
        recv = method_obj.receiver
        if isinstance(recv, (FunctionObject, MethodObject)):
            if not call.target or self._solver is None:
                return []
            solver = self._solver
            state = self.state
            target_ctx = state.get_variable(scope, context, call.target)
            raw_fn = FunctionObject(
                context=recv.context,
                alloc_site=recv.alloc_site,
                ir=recv.ir,
                container_scope=recv.container_scope,
            )
            if getattr(recv.ir, "is_static_method", False):
                solver.handle_new_points_to(
                    target_ctx, scope, PointsToSet.singleton(raw_fn, arena=state.arena)
                )
                return []
            if not call.args:
                solver.handle_new_points_to(
                    target_ctx, scope, PointsToSet.singleton(recv, arena=state.arena)
                )
                return []
            inst_ctx = state.get_variable(scope, context, call.args[0])
            owner_ctx = (
                state.get_variable(scope, context, call.args[1]) if len(call.args) > 1 else None
            )
            watched = (inst_ctx, owner_ctx) if owner_ctx is not None else (inst_ctx,)
            is_cm = getattr(recv.ir, "is_class_method", False)
            is_prop = getattr(recv.ir, "is_getter", False)
            emitted: Set["AbstractObject"] = set()
            prop_getter_ctx = None
            if is_prop:
                getter_var = self._make_temp_var("prop_dunder_getter", call)
                prop_getter_ctx = state.get_variable(scope, context, getter_var)
                solver.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=getter_var,
                        args=(),
                        kwargs=(),
                        target=call.target,
                        call_site=call.call_site,
                    ),
                )

            def sync_bind() -> None:
                if is_cm:
                    owners = []
                    if owner_ctx is not None:
                        for o in state.get_points_to(owner_ctx):
                            if isinstance(o, ClassObject):
                                owners.append(o)
                    for i_obj in state.get_points_to(inst_ctx):
                        if isinstance(i_obj, InstanceObject):
                            owners.append(i_obj.class_obj)
                        elif isinstance(i_obj, ClassObject):
                            owners.append(i_obj)
                    for owner_cls in owners:
                        bound = MethodObject(
                            recv.context,
                            recv.alloc_site,
                            recv.container_scope,
                            recv.ir,
                            owner_cls,
                            None,
                        )
                        if bound not in emitted:
                            emitted.add(bound)
                            solver.handle_new_points_to(
                                target_ctx, scope, PointsToSet.singleton(bound, arena=state.arena)
                            )
                    return

                for i_obj in state.get_points_to(inst_ctx):
                    if isinstance(i_obj, ConstantObject) and i_obj.value is None:
                        bound_obj: "AbstractObject" = recv if is_prop else raw_fn
                    elif isinstance(i_obj, InstanceObject):
                        bound_obj = MethodObject(
                            recv.context,
                            recv.alloc_site,
                            recv.container_scope,
                            recv.ir,
                            i_obj.class_obj,
                            i_obj,
                        )
                        if is_prop and prop_getter_ctx is not None:
                            if bound_obj not in emitted:
                                emitted.add(bound_obj)
                                solver.handle_new_points_to(
                                    prop_getter_ctx,
                                    scope,
                                    PointsToSet.singleton(bound_obj, arena=state.arena),
                                )
                            continue
                    elif isinstance(i_obj, ClassObject):
                        bound_obj = MethodObject(
                            recv.context,
                            recv.alloc_site,
                            recv.container_scope,
                            recv.ir,
                            i_obj,
                            i_obj,
                        )
                    else:
                        bound_obj = raw_fn
                    if bound_obj not in emitted:
                        emitted.add(bound_obj)
                        solver.handle_new_points_to(
                            target_ctx,
                            scope,
                            PointsToSet.singleton(bound_obj, arena=state.arena),
                        )

            state.dependencies.subscribe(
                ("fn-descriptor-get", scope, context, call, recv),
                watched,
                sync_bind,
                run_initial=True,
            )
            return []
        if not isinstance(recv, SlotDescriptorObject):
            return self._handle_generic_method(scope, context, call, method_obj)
        if not call.target or not call.args:
            return []
        return [
            LoadConstraint(
                base=call.args[0],
                field=attr(recv.slot_name),
                target=call.target,
            )
        ]

    def _handle_slot_descriptor_set(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``Cls.slot.__set__(inst, value)``."""
        recv = method_obj.receiver
        if not isinstance(recv, SlotDescriptorObject):
            return self._handle_generic_method(scope, context, call, method_obj)
        if len(call.args) < 2:
            return []
        return [
            StoreConstraint(
                base=call.args[0],
                field=attr(recv.slot_name),
                source=call.args[1],
            )
        ]

    def _handle_slot_descriptor_delete(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``Cls.slot.__delete__(inst)``."""
        if not isinstance(method_obj.receiver, SlotDescriptorObject):
            return self._handle_generic_method(scope, context, call, method_obj)
        return []

    def _handle_generic_builtin(
        self, scope: "Scope", context: "AbstractContext", call: "CallConstraint", function_name: str
    ) -> List["Constraint"]:
        """Handle generic builtin function."""
        constraints = []

        if call.target:
            logger.debug(f"Generic builtin function: {function_name}")
            alloc_site = AllocSite(stmt=call.stmt, kind=AllocKind.OBJECT)
            constraints.append(AllocConstraint(target=call.target, alloc_site=alloc_site))

        return constraints

    def _handle_string_join(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``sep.join(iterable)`` producing exact constant strings for short positional sequences."""
        constraints: List["Constraint"] = []
        if call.args:
            join_elem = self._make_temp_var("str_join_elem", call)
            constraints.extend(
                self._emit_iterable_elem_reads(
                    scope, context, call, call.args[0], join_elem, "str_join"
                )
            )
        if not call.target:
            return constraints
        if self._binary_type(method_obj.receiver):
            return constraints + self._handle_binary_result(scope, context, call, method_obj)
        constraints.append(
            AllocConstraint(
                target=call.target,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.STRING),
            )
        )
        solver = self._solver
        if solver is None or not call.args:
            return constraints

        state = self.state
        target_ctx = state.get_variable(scope, context, call.target)
        items_ctx = state.get_variable(scope, context, call.args[0])
        receiver_ctx = (
            state.get_variable(scope, context, method_obj.receiver_var)
            if getattr(method_obj, "receiver_var", None) is not None
            else None
        )
        dep_key = ("str-join", scope, context, call, method_obj)
        watched: Set[Any] = {items_ctx}
        if receiver_ctx is not None:
            watched.add(receiver_ctx)
        emitted_values: Set[str] = set()

        def emit_joined() -> None:
            seps: Set[str] = set()
            recv = getattr(method_obj, "receiver", None)
            if isinstance(recv, ConstantObject) and isinstance(recv.value, str):
                seps.add(recv.value)
            if receiver_ctx is not None:
                for obj in state.get_points_to(receiver_ctx):
                    if isinstance(obj, ConstantObject) and isinstance(obj.value, str):
                        seps.add(obj.value)
            if not seps:
                return

            new_watchers: List[Any] = []
            produced: List[str] = []
            for seq_obj in state.get_points_to(items_ctx):
                if not isinstance(seq_obj, (ListObject, TupleObject)):
                    continue
                seq_elem_ctx = state.raw_field(scope, context, seq_obj, elem())
                if seq_elem_ctx not in watched:
                    watched.add(seq_elem_ctx)
                    new_watchers.append(seq_elem_ctx)
                alloc_site = seq_obj.alloc_site
                literal_len = getattr(alloc_site, "literal_length", None)
                if getattr(alloc_site, "positions_complete", None) is False:
                    literal_len = None
                elif literal_len is None:
                    seq_stmt = getattr(alloc_site, "stmt", None)
                    if (
                        isinstance(seq_stmt, AllocSequence)
                        and seq_stmt.kind in (ContainerKind.LIST, ContainerKind.TUPLE)
                        and not any(starred for _, starred in seq_stmt.elements)
                    ):
                        literal_len = len(seq_stmt.elements)
                pos_choices: List[List[str]] = []
                valid_seq = True
                max_idx = min(6, literal_len) if literal_len is not None else 6
                for idx in range(max_idx):
                    if literal_len is not None:
                        f_ctx = state.raw_field(scope, context, seq_obj, key(idx))
                    else:
                        f_ctx = state._field_ctx_cache.get((seq_obj, key(idx)))
                        if f_ctx is None:
                            fa = state._field_accesses.get((seq_obj, key(idx)))
                            if fa is not None:
                                f_ctx = state.raw_field(scope, context, seq_obj, key(idx))
                        if f_ctx is None:
                            break
                    if f_ctx not in watched:
                        watched.add(f_ctx)
                        new_watchers.append(f_ctx)
                    consts = sorted(
                        {
                            obj.value
                            for obj in state.get_points_to(f_ctx)
                            if isinstance(obj, ConstantObject) and isinstance(obj.value, str)
                        }
                    )
                    if not consts:
                        valid_seq = False
                        continue
                    pos_choices.append(consts)
                if not valid_seq or not pos_choices:
                    continue
                total = len(seps)
                for choices in pos_choices:
                    total *= len(choices)
                    if total > 128:
                        break
                if total > 128:
                    continue
                from itertools import product

                for sep in seps:
                    for combo in product(*pos_choices):
                        val = sep.join(combo)
                        if val not in emitted_values:
                            emitted_values.add(val)
                            produced.append(val)

            if new_watchers:
                state.dependencies.subscribe(
                    ("str-join-fields", scope, context, call, method_obj, len(watched)),
                    tuple(watched),
                    emit_joined,
                )
            if produced:
                const_objs = [
                    ConstantObject(
                        context,
                        AllocSite(f"<str-join:{val}>", AllocKind.CONSTANT),
                        val,
                    )
                    for val in produced
                ]
                solver.handle_new_points_to(
                    target_ctx, scope, PointsToSet.from_objects(const_objs, arena=state.arena)
                )

        state.dependencies.subscribe(dep_key, tuple(watched), emit_joined)
        emit_joined()
        return constraints

    def _handle_string_result(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model a ``str`` method that returns another string.

        Keeping the result typed as a string is what makes chains such as
        ``name.strip().lower().split(",")`` resolve; the previous generic
        handler returned an untyped object that broke the chain.
        """
        constraints: List["Constraint"] = []
        if method_obj.method_name == "format":
            for idx, (arg_var, is_starred) in enumerate(call.iter_args()):
                if is_starred:
                    elem_var = self._make_temp_var(f"str_fmt_star_{idx}", call)
                    constraints.append(LoadConstraint(base=arg_var, field=elem(), target=elem_var))
                    self._emit_user_format_hooks(
                        scope, context, call, elem_var, include_format=True
                    )
                else:
                    self._emit_user_format_hooks(scope, context, call, arg_var, include_format=True)
            for idx, (kw_name, kw_var) in enumerate(call.kwargs):
                if kw_name is None:
                    elem_var = self._make_temp_var(f"str_fmt_kw_{idx}", call)
                    constraints.append(LoadConstraint(base=kw_var, field=elem(), target=elem_var))
                    self._emit_user_format_hooks(
                        scope, context, call, elem_var, include_format=True
                    )
                else:
                    self._emit_user_format_hooks(scope, context, call, kw_var, include_format=True)
            self._install_str_format_field_accesses(
                scope, context, call, method_obj, is_format_map=False
            )
        elif method_obj.method_name == "format_map" and call.args:
            elem_var = self._make_temp_var("str_fmt_map_val", call)
            constraints.append(LoadConstraint(base=call.args[0], field=elem(), target=elem_var))
            self._emit_user_format_hooks(scope, context, call, elem_var, include_format=True)
            self._install_str_format_field_accesses(
                scope, context, call, method_obj, is_format_map=True
            )
        elif method_obj.method_name == "translate" and call.args:
            if self._solver is not None:
                key_var = self._make_temp_var("str_translate_ord", call)
                key_ctx = self.state.get_variable(scope, context, key_var)
                key_const = ConstantObject(
                    context, AllocSite(stmt=call.stmt, kind=AllocKind.CONSTANT), 97
                )
                self._solver.handle_new_points_to(
                    key_ctx, scope, PointsToSet.singleton(key_const, arena=self.state.arena)
                )
                gi_var = self._make_temp_var("optional_callee@str_translate_gi", call)
                constraints.append(
                    AttrReadConstraint(
                        base=call.args[0],
                        attr="__getitem__",
                        target=gi_var,
                        call_site=call.call_site,
                    )
                )
                constraints.append(
                    CallConstraint(
                        callee=gi_var,
                        args=(key_var,),
                        kwargs=(),
                        target=None,
                        call_site=call.call_site,
                    )
                )
        elif method_obj.method_name == "replace" and len(call.args) > 2:
            self._install_user_special_method_call(scope, context, call, call.args[2], "__index__")
        elif (
            method_obj.method_name in {"ljust", "rjust", "center", "zfill", "expandtabs"}
            and call.args
        ):
            self._install_user_special_method_call(scope, context, call, call.args[0], "__index__")
        if method_obj.method_name not in {"decode", "hex"} and self._binary_type(
            method_obj.receiver
        ):
            return constraints + self._handle_binary_result(scope, context, call, method_obj)
        if call.target:
            constraints.append(
                AllocConstraint(
                    target=call.target,
                    alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.STRING),
                )
            )
        return constraints

    def _install_str_format_field_accesses(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
        *,
        is_format_map: bool,
    ) -> None:
        """Emit attribute/subscript reads implied by constant ``str.format`` templates.

        Templates such as ``"{0.a}".format(obj)`` or ``"{x.a[0].b}".format(x=obj)``
        perform live attribute and subscript lookups on the formatted arguments
        (triggering properties, descriptors, ``__getattr__``, and ``__getitem__``).
        """
        solver = self._solver
        if solver is None:
            return
        state = self.state
        receiver_ctx = (
            state.get_variable(scope, context, method_obj.receiver_var)
            if getattr(method_obj, "receiver_var", None) is not None
            else None
        )
        emitted_templates: Set[str] = set()
        kw_map = {k: v for k, v in call.kwargs if k is not None}
        has_starred = any(call.starred)
        has_double_star = any(k is None for k, _ in call.kwargs)

        def resolve_root(first: Any, auto_idx: int, tag: str) -> Optional[Variable]:
            if is_format_map:
                if not call.args:
                    return None
                root_var = self._make_temp_var(f"str_fmt_map_root_{tag}", call)
                solver.add_constraint(
                    scope,
                    context,
                    LoadConstraint(base=call.args[0], field=key(first), target=root_var),
                )
                solver.add_constraint(
                    scope, context, LoadConstraint(base=call.args[0], field=elem(), target=root_var)
                )
                key_var = self._make_temp_var(f"str_fmt_map_key_{tag}", call)
                key_ctx = state.get_variable(scope, context, key_var)
                key_const = ConstantObject(
                    context,
                    AllocSite(stmt=call.stmt, kind=AllocKind.CONSTANT),
                    first,
                )
                solver.handle_new_points_to(
                    key_ctx, scope, PointsToSet.singleton(key_const, arena=state.arena)
                )
                gi_var = self._make_temp_var(f"optional_callee@str_fmt_map_gi_{tag}", call)
                solver.add_constraint(
                    scope,
                    context,
                    AttrReadConstraint(
                        base=call.args[0],
                        attr="__getitem__",
                        target=gi_var,
                        call_site=call.call_site,
                    ),
                )
                solver.add_constraint(
                    scope,
                    context,
                    CallConstraint(
                        callee=gi_var,
                        args=(key_var,),
                        kwargs=(),
                        target=root_var,
                        call_site=call.call_site,
                    ),
                )
                return root_var
            if first == "":
                idx = auto_idx
            elif isinstance(first, int):
                idx = first
            elif isinstance(first, str):
                if first in kw_map:
                    return kw_map[first]
                if has_double_star:
                    root_var = self._make_temp_var(f"str_fmt_kwroot_{tag}", call)
                    for k_name, k_var in call.kwargs:
                        if k_name is None:
                            solver.add_constraint(
                                scope,
                                context,
                                LoadConstraint(base=k_var, field=key(first), target=root_var),
                            )
                            solver.add_constraint(
                                scope,
                                context,
                                LoadConstraint(base=k_var, field=elem(), target=root_var),
                            )
                    return root_var
                return None
            else:
                return None
            if not has_starred:
                if 0 <= idx < len(call.args):
                    return call.args[idx]
                return None
            root_var = self._make_temp_var(f"str_fmt_posroot_{tag}", call)
            for constraint in self._read_star_slot(
                scope, context, call, idx, root_var, f"str_fmt_{tag}"
            ):
                solver.add_constraint(scope, context, constraint)
            return root_var

        def process_template(template: str) -> None:
            if template in emitted_templates:
                return
            emitted_templates.add(template)
            try:
                parsed = list(string.Formatter().parse(template))
            except (ValueError, KeyError, IndexError):
                return
            auto_idx = 0
            single_field = len(parsed) == 1 and not parsed[0][0]
            field_specs: List[str] = []
            for _, field_name, format_spec, _ in parsed:
                if field_name is not None:
                    field_specs.append(field_name)
                if format_spec and "{" in format_spec:
                    try:
                        for _, nested_name, _, _ in string.Formatter().parse(format_spec):
                            if nested_name is not None:
                                field_specs.append(nested_name)
                    except (ValueError, KeyError, IndexError):
                        pass
            for f_pos, field_name in enumerate(field_specs):
                try:
                    first, rest_iter = _string.formatter_field_name_split(field_name)
                    rest = list(rest_iter)
                except (ValueError, KeyError, IndexError):
                    continue
                cur_auto = auto_idx
                if first == "":
                    auto_idx += 1
                if not rest and not is_format_map and not single_field:
                    continue
                tag = stable_token((template, f_pos, field_name))
                cur_var = resolve_root(first, cur_auto, tag)
                if cur_var is None:
                    continue
                for step_idx, (is_attr, seg) in enumerate(rest):
                    next_var = self._make_temp_var(f"str_fmt_step_{tag}_{step_idx}", call)
                    if is_attr:
                        solver.add_constraint(
                            scope,
                            context,
                            AttrReadConstraint(
                                base=cur_var,
                                attr=str(seg),
                                target=next_var,
                                call_site=call.call_site,
                            ),
                        )
                    else:
                        idx_var = self._make_temp_var(f"str_fmt_idx_{tag}_{step_idx}", call)
                        idx_ctx = state.get_variable(scope, context, idx_var)
                        idx_obj = ConstantObject(
                            context,
                            AllocSite(f"<str-fmt-idx:{tag}:{step_idx}>", AllocKind.CONSTANT),
                            seg,
                        )
                        solver.handle_new_points_to(
                            idx_ctx, scope, PointsToSet.singleton(idx_obj, arena=state.arena)
                        )
                        solver.add_constraint(
                            scope,
                            context,
                            LoadSubscrConstraint(
                                target=next_var,
                                base=cur_var,
                                index=idx_var,
                                site=call.call_site.statement,
                            ),
                        )
                    cur_var = next_var
                self._emit_user_format_hooks(
                    scope,
                    context,
                    call,
                    cur_var,
                    include_format=True,
                    forward_result=single_field and f_pos == 0,
                )

        def sync_templates() -> None:
            recv = getattr(method_obj, "receiver", None)
            if isinstance(recv, ConstantObject) and isinstance(recv.value, str):
                process_template(recv.value)
            if receiver_ctx is not None:
                for obj in state.get_points_to(receiver_ctx):
                    if isinstance(obj, ConstantObject) and isinstance(obj.value, str):
                        process_template(obj.value)

        if receiver_ctx is not None:
            state.dependencies.subscribe(
                ("str-format-fields", scope, context, call, method_obj),
                (receiver_ctx,),
                sync_templates,
                run_initial=True,
            )
        else:
            sync_templates()

    def _handle_string_split(
        self,
        scope: "Scope",
        context: "AbstractContext",
        call: "CallConstraint",
        method_obj: "BuiltinMethodObject",
    ) -> List["Constraint"]:
        """Model ``split``/``splitlines``/``partition`` (and ``ExceptionGroup.split``)."""
        if (
            method_obj.method_name == "split"
            and isinstance(method_obj.receiver, BuiltinInstanceObject)
            and method_obj.receiver.builtin_type in {"ExceptionGroup", "BaseExceptionGroup"}
        ):
            return self._handle_exception_group_split(scope, context, call, method_obj)
        if method_obj.method_name in {"split", "rsplit"}:
            if len(call.args) > 1:
                self._install_user_special_method_call(
                    scope, context, call, call.args[1], "__index__"
                )
            ms_var = next((v for k, v in call.kwargs if k == "maxsplit"), None)
            if ms_var is not None:
                self._install_user_special_method_call(scope, context, call, ms_var, "__index__")
        constraints: List["Constraint"] = []
        if not call.target:
            return constraints
        constraints.append(
            AllocConstraint(
                target=call.target,
                alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.LIST),
            )
        )
        solver = self._solver
        binary = self._binary_type(method_obj.receiver)
        if binary:
            item = self._make_temp_var("binary_split_elem", call)
            self._emit_binary_value(scope, context, call, item, binary)
            constraints.extend(
                [
                    StoreConstraint(base=call.target, field=elem(), source=item),
                    StoreConstraint(base=call.target, field=elem_only(), source=item),
                ]
            )
            return constraints
        if solver is None or method_obj.method_name != "split" or len(call.args) > 1 or call.kwargs:
            element_var = self._make_temp_var("str_split_elem", call)
            constraints.append(
                AllocConstraint(
                    target=element_var,
                    alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.STRING),
                )
            )
            constraints.append(StoreConstraint(base=call.target, field=key(0), source=element_var))
            constraints.append(StoreConstraint(base=call.target, field=elem(), source=element_var))
            return constraints

        state = self.state
        receiver_ctx = (
            state.get_variable(scope, context, method_obj.receiver_var)
            if getattr(method_obj, "receiver_var", None) is not None
            else None
        )
        sep_ctx = state.get_variable(scope, context, call.args[0]) if call.args else None
        watched = [ctx for ctx in (receiver_ctx, sep_ctx) if ctx is not None]
        emitted_parts: Set[Tuple[int, str]] = set()
        emitted_fallback = False

        def emit_fallback() -> None:
            nonlocal emitted_fallback
            if emitted_fallback:
                return
            emitted_fallback = True
            element_var = self._make_temp_var("str_split_elem", call)
            solver.add_constraint(
                scope,
                context,
                AllocConstraint(
                    target=element_var,
                    alloc_site=AllocSite(stmt=call.stmt, kind=AllocKind.STRING),
                ),
            )
            solver.add_constraint(
                scope, context, StoreConstraint(base=call.target, field=key(0), source=element_var)
            )
            solver.add_constraint(
                scope, context, StoreConstraint(base=call.target, field=elem(), source=element_var)
            )

        def emit_split() -> None:
            recv_objs = []
            recv = getattr(method_obj, "receiver", None)
            if isinstance(recv, ConstantObject) and isinstance(recv.value, str):
                recv_objs.append(recv)
            if receiver_ctx is not None:
                recv_objs.extend(state.get_points_to(receiver_ctx))
            if not recv_objs:
                return

            if sep_ctx is not None:
                sep_objs = list(state.get_points_to(sep_ctx))
                if not sep_objs:
                    return
            else:
                sep_objs = [None]

            const_strings = []
            for obj in recv_objs:
                if isinstance(obj, ConstantObject) and isinstance(obj.value, str):
                    const_strings.append(obj.value)
                else:
                    emit_fallback()

            const_seps: List[Optional[str]] = []
            for sep_obj in sep_objs:
                if sep_obj is None:
                    const_seps.append(None)
                elif isinstance(sep_obj, ConstantObject) and (
                    isinstance(sep_obj.value, str) or sep_obj.value is None
                ):
                    const_seps.append(sep_obj.value)
                else:
                    emit_fallback()

            for text in dict.fromkeys(const_strings):
                for sep in dict.fromkeys(const_seps):
                    if sep == "":
                        continue
                    parts = text.split(sep)
                    if len(parts) > 32:
                        emit_fallback()
                        continue
                    for idx, part in enumerate(parts):
                        if (idx, part) in emitted_parts:
                            continue
                        emitted_parts.add((idx, part))
                        part_var = self._make_temp_var(f"str_split_part_{idx}", call)
                        part_ctx = state.get_variable(scope, context, part_var)
                        part_obj = ConstantObject(
                            context,
                            AllocSite(stmt=call.stmt, kind=AllocKind.CONSTANT),
                            part,
                        )
                        solver.handle_new_points_to(
                            part_ctx, scope, PointsToSet.singleton(part_obj, arena=state.arena)
                        )
                        solver.add_constraint(
                            scope,
                            context,
                            StoreConstraint(base=call.target, field=key(idx), source=part_var),
                        )
                        solver.add_constraint(
                            scope,
                            context,
                            StoreConstraint(base=call.target, field=elem(), source=part_var),
                        )

        if watched:
            state.dependencies.subscribe(
                ("str-split", scope, context, call, method_obj),
                tuple(watched),
                emit_split,
                run_initial=True,
            )
        else:
            emit_split()
        return constraints
