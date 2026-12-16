"""Measure one Python entry point without executing the target program."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from pyflow.analysis.alias.kcfa import HeapAbstraction, PointerAnalysis, validate_analysis
from pyflow.analysis.alias.kcfa.clients import (
    check_effect_contracts,
    check_iteration_invalidation,
    check_protected_object_writes,
    check_shared_state_writes,
)
from pyflow.analysis.alias.kcfa.derived import DerivedFacts
from pyflow.analysis.alias.kcfa.statistics import collect_statistics, effect_statistics


def measure(
    entry,
    policy,
    *,
    project_path=None,
    stats="basic",
    functions=False,
    modref=False,
    clients=(),
    protected_roots=(),
    heap_depth=None,
    heap_abstraction=HeapAbstraction(),
    validate=False,
    relations_dir=None,
):
    start = perf_counter()
    result = PointerAnalysis.from_project(
        entry,
        project_path=project_path,
        context_policy=policy,
        h=heap_depth,
        heap_abstraction=heap_abstraction,
    ).run()
    solved = perf_counter()
    facts = DerivedFacts(result)
    metrics = {}
    if stats != "none":
        metrics = collect_statistics(result).to_dict()
    if stats == "full":
        metrics["effects"] = effect_statistics(facts)
    relations = {"functions": facts.functions.to_dict()} if functions else {}
    if modref:
        rows = [
            {
                "scope": scope.stmt.get_qualname(),
                "context": str(scope.context),
                "line": access.site.span.lineno,
                "column": access.site.span.col_offset,
                "mode": "write" if access.write else "read",
                "operation": access.operation,
                "object": str(access.target),
            }
            for scope, accesses in facts.modref.accesses.items()
            for access in accesses
        ]
        relations["modref"] = sorted(rows, key=lambda row: tuple(row.values()))
    reports = {}
    if "effect_contracts" in clients:
        reports["effect_contracts"] = [check.to_dict() for check in check_effect_contracts(facts)]
    if "iteration_invalidation" in clients:
        reports["iteration_invalidation"] = check_iteration_invalidation(facts).to_dict()
    if "shared_state_writes" in clients:
        reports["shared_state_writes"] = check_shared_state_writes(facts).to_dict()
    if protected_roots:
        reports["protected_object_writes"] = check_protected_object_writes(
            facts, roots=tuple(protected_roots)
        ).to_dict()
    validation = validate_analysis(result).to_dict() if validate else None
    if relations_dir:
        directory = (
            relations_dir / f"{policy}-h{heap_depth if heap_depth is not None else 'default'}"
        )
        relations["export"] = {
            "directory": str(directory),
            "counts": result.relations.export(directory),
        }
    return {
        "policy": policy,
        "heap_depth": heap_depth,
        "heap_abstraction": asdict(heap_abstraction),
        "validation": validation,
        "complete": result.complete,
        "stop_reason": result.stop_reason,
        "incomplete_reasons": result.incomplete_reasons(),
        "statistics": metrics,
        "facts": relations,
        "clients": reports,
        "solve_seconds": solved - start,
        "postprocess_seconds": perf_counter() - solved,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    parser.add_argument("--project-path", type=Path)
    parser.add_argument(
        "--heap-depth",
        type=int,
        action="append",
        help="Heap suffix depth; repeat to compare depths for each policy",
    )
    parser.add_argument(
        "--heap-abstraction",
        type=json.loads,
        default={},
        metavar="JSON",
        help="HeapAbstraction options as a JSON object",
    )
    parser.add_argument("--validate", action="store_true", help="Check fixed-point invariants")
    parser.add_argument("--relations-dir", type=Path, help="Write TSV facts per configuration")
    parser.add_argument(
        "--policy", action="append", help="Context policy; repeat to compare (default: 1-cfa)"
    )
    parser.add_argument(
        "--stats",
        choices=("none", "basic", "full"),
        default="basic",
        help="Basic precision metrics, plus derived effect counts in full mode",
    )
    parser.add_argument(
        "--functions", action="store_true", help="Export per-context function facts"
    )
    parser.add_argument(
        "--modref", action="store_true", help="Export direct object reads and writes"
    )
    parser.add_argument(
        "--client",
        action="append",
        choices=(
            "effect_contracts",
            "iteration_invalidation",
            "shared_state_writes",
            "protected_object_writes",
        ),
        default=[],
    )
    parser.add_argument(
        "--protected-root",
        action="append",
        default=[],
        help="Name to protect; enables protected_object_writes",
    )
    args = parser.parse_args()
    try:
        abstraction = HeapAbstraction(**args.heap_abstraction)
        from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.heap_policy import heap_depth
        from pyflow.analysis.alias.kcfa.analysis.pointer.kcfa.context_selector import parse_policy

        for policy in args.policy or ["1-cfa"]:
            parse_policy(policy)
            for depth in args.heap_depth or [None]:
                heap_depth(policy, None, depth)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    if "protected_object_writes" in args.client and not args.protected_root:
        parser.error("protected_object_writes requires at least one --protected-root")
    runs = [
        measure(
            args.entry,
            policy,
            project_path=args.project_path,
            stats=args.stats,
            functions=args.functions,
            modref=args.modref,
            clients=args.client,
            protected_roots=args.protected_root,
            heap_depth=depth,
            heap_abstraction=abstraction,
            validate=args.validate,
            relations_dir=args.relations_dir,
        )
        for policy in args.policy or ["1-cfa"]
        for depth in args.heap_depth or [None]
    ]
    print(json.dumps({"entry": str(args.entry), "runs": runs}, indent=2))
    if args.validate and any(not row["validation"]["valid"] for row in runs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
