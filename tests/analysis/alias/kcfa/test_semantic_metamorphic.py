"""Differential and metamorphic checks for the Python semantic layer."""

from __future__ import annotations

import re

import pytest

from pyflow.analysis.alias.kcfa import PointerAnalysis
from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.object import (
    ClassObject,
)


def _concrete_namespace(source: str) -> dict:
    namespace: dict = {}
    exec(compile(source, "<differential>", "exec"), namespace, namespace)
    return namespace


@pytest.mark.parametrize(
    "source",
    (
        """
sentinel = object()

class Descriptor:
    def __get__(self, instance, owner):
        return sentinel

class A:
    field = Descriptor()

result = A().field
""",
        """
sentinel = object()

def make_class(name, bases, namespace):
    return sentinel

class A(metaclass=make_class):
    pass

result = A
""",
        """
sentinel = object()

class Base:
    field = sentinel

class Child(Base):
    field: int

result = Child.field
""",
    ),
)
def test_identity_results_agree_with_cpython(source: str) -> None:
    concrete = _concrete_namespace(source)
    assert concrete["result"] is concrete["sentinel"]

    schedules = (("fifo", 0), ("lifo", 0), *(("random", seed) for seed in range(10)))
    results = [
        PointerAnalysis(
            source,
            k=1,
            worklist_policy=policy,
            worklist_seed=seed,
        ).run()
        for policy, seed in schedules
    ]
    # Differential oracle checks may-soundness: the concrete identity must be
    # represented even where descriptor/plain-value joins deliberately retain
    # additional conservative targets.
    assert all(result.points_to("sentinel") <= result.points_to("result") for result in results)
    assert all(
        result.points_to("result") == results[0].points_to("result") for result in results[1:]
    )


def _allocation_kinds(values: set[str]) -> set[str]:
    return {
        match.group(1) for value in values if (match := re.search(r"AllocKind\.([A-Z_]+)", value))
    }


def test_alpha_renaming_preserves_points_to_result() -> None:
    original = """
seed = object()

def identity(argument):
    local = argument
    return local

result = identity(seed)
"""
    renamed = """
source_value = object()

def identity(parameter):
    temporary = parameter
    return temporary

answer = identity(source_value)
"""
    left = PointerAnalysis(original, k=1).run()
    right = PointerAnalysis(renamed, k=1).run()

    assert _allocation_kinds(left.points_to("result")) == {"OBJECT"}
    assert _allocation_kinds(right.points_to("answer")) == {"OBJECT"}


def test_reordering_independent_statements_preserves_result_kinds() -> None:
    first = """
left = object()
right = []
result = (left, right)
"""
    second = """
right = []
left = object()
result = (left, right)
"""
    first_result = PointerAnalysis(first, k=1).run()
    second_result = PointerAnalysis(second, k=1).run()

    assert _allocation_kinds(first_result.points_to("left")) == {"OBJECT"}
    assert _allocation_kinds(second_result.points_to("left")) == {"OBJECT"}
    assert _allocation_kinds(first_result.points_to("right")) == {"LIST"}
    assert _allocation_kinds(second_result.points_to("right")) == {"LIST"}


def test_base_combination_widening_retains_reachable_attribute_facts() -> None:
    declarations = []
    assignments = []
    base_names = []
    for position in range(7):
        left = f"Base{position}Left"
        right = f"Base{position}Right"
        marker = "\n    marker = sentinel" if position == 6 else ""
        declarations.extend(
            (
                f"class {left}:\n    pass",
                f"class {right}:{marker or chr(10) + '    pass'}",
            )
        )
        variable = f"Choice{position}"
        assignments.append(
            f"if object():\n    {variable} = {left}\nelse:\n    {variable} = {right}"
        )
        base_names.append(variable)

    source = "\n\n".join(
        (
            "sentinel = object()",
            *declarations,
            "\n".join(assignments),
            f"class Combined({', '.join(base_names)}):\n    pass",
            "result = Combined.marker",
        )
    )

    results = [
        PointerAnalysis(
            source,
            k=1,
            worklist_policy="random",
            worklist_seed=seed,
        ).run()
        for seed in range(10)
    ]

    for result in results:
        assert result.points_to("sentinel") <= result.points_to("result")
        combined = next(
            obj
            for obj in result.state._heap.objects.values()
            if isinstance(obj, ClassObject) and obj.ir.name == "Combined"
        )
        variants = result.state.class_variants(combined)
        assert variants
        assert any(variant.widened for variant in variants)

    assert all(
        result.points_to("result") == results[0].points_to("result") for result in results[1:]
    )


def test_converged_architecture_schedule_parity() -> None:
    source = """
import asyncio
import dataclasses
import functools

class TokenA:
    pass

class TokenB:
    pass

class CustomError(Exception):
    def __init__(self, payload):
        self.payload = payload

@functools.lru_cache
def cached_identity(x):
    return x

@dataclasses.dataclass
class Box:
    item: object

class ProtocolNum:
    def __init__(self, marker):
        self.marker = marker

    def __abs__(self):
        return self.marker

    def __pow__(self, other):
        return other

async def worker(val):
    if object():
        raise CustomError(val)
    return val

async def main(a, b):
    b_res = await asyncio.wait_for(worker(a), timeout=1.0)
    gathered = await asyncio.gather(worker(a), worker(b))
    return (b_res, gathered[0], gathered[1])

ta = TokenA()
tb = TokenB()
c1 = c2 = cached_identity((x := Box(ta)))
box_item = c1.item
p = ProtocolNum(ta)
abs_res = abs(p)
pow_res = pow(p, tb)

caught = None
try:
    coro_res = asyncio.run(main(ta, tb))
except CustomError as exc:
    caught = exc.payload
"""
    schedules = (("fifo", 0), ("lifo", 0), *(("random", seed) for seed in range(5)))
    results = [
        PointerAnalysis(
            source,
            k=1,
            worklist_policy=policy,
            worklist_seed=seed,
        ).run()
        for policy, seed in schedules
    ]
    baseline = results[0]
    ta_pts = baseline.points_to("ta")
    tb_pts = baseline.points_to("tb")
    assert ta_pts <= baseline.points_to("box_item")
    assert ta_pts <= baseline.points_to("abs_res")
    assert tb_pts <= baseline.points_to("pow_res")
    assert ta_pts <= baseline.points_to("caught")
    assert tb_pts <= baseline.points_to("caught")
    for res in results:
        assert res.fixpoint_complete is True
        assert res.complete == baseline.complete
        for name in ("c1", "c2", "box_item", "abs_res", "pow_res", "caught", "coro_res"):
            assert res.points_to(name) == baseline.points_to(name)
